// ============================================================================
// Module: bnn_l1
// First-layer unit of the BNN accelerator: the first layer of a BNN, whose
// inputs are not binary (8-bit image pixels), in one job:
//
//   s[c](y,x) = sum over the 3x3 neighbourhood k of (w[c][k] ? +p : -p)
//               (stride 1, pixels outside the image count as 0)
//   pool = 0:  out[c](y,x)   = s[c](y,x) > T[c]
//   pool = 1:  out[c](py,px) = max of s[c] over the 2x2 window at (2py,2px) > T[c]
//
// p: pixel, 8 bits unsigned; w[c][k]: weight +1 (bit 1) or -1 (bit 0);
// T[c]: 16-bit signed threshold. With pooling, an odd last row or column is
// dropped (floor). Limits: 1 <= width <= W_MAX, 1 <= height <= 1023 (pool:
// width, height >= 2), 1 <= channels <= 64.
//
// Memory and streams:
//   parameters (p_addr_i, first read DMA, s_*): one descriptor; 32 bits per channel, two
//     channels per 64-bit word (channel 2j in bits 31:0 of word j):
//       bits 8:0   w[c][k], k = 3*kh + kw (kh, kw: row and column, 0..2)
//       bits 31:16 T[c]
//   image (x_addr_i, second read DMA, sx_*): pixels row by row, 8 per word
//     (pixel 8j+b in bits 8b+7:8b of word j), ceil(width*height/8) words.
//     Requested in pieces (up to 32 words per descriptor): only words the
//     ring buffer can take now. So the read DMA never holds a burst that the
//     unit cannot accept, and the SRAM stays free for the write DMA (the
//     result may be in the same SRAM as the image).
//   output (m_*): one 64-bit word per output pixel (pool: per window), in
//     raster order; bit c = channel c, bits >= channels are 0. m_last on the
//     last word, which is held back until the whole image stream is taken:
//     when the write DMA has the last word, the job is over (done_o in the
//     cycle the last word is accepted, busy_o low after it), as for a layer
//     job of the core. Image words after the last fetch are discarded at once.
//
// Structure:
//   parameter loader -> weights and thresholds in registers
//   image loader     -> ring buffer of 4 rows (one byte per cycle)
//   fetch stage      -> 3x3 window of one output position (registered)
//   compute stage    -> M lanes: 9-input sum, maximum over the pool window,
//                       threshold, bit into the output word
// Order of the work: for every output pixel (window): for every pass of M
// channels: for every position of the window (4 with pooling, else 1).
// The fetch stage waits until the rows of the current band (output row) are
// loaded; the loader only overwrites a row the fetch stage no longer needs.
// ============================================================================

module bnn_l1 #(
   parameter int unsigned M      = 16,   // lanes: channels per pass
   parameter int unsigned W_MAX  = 32    // maximum image width
) (
   input  logic        clk_i,
   input  logic        rst_ni,

   input  logic        start_i,         // one-cycle pulse: start a job
   input  logic [5:0]  cfg_width_i,     // image width  (1 .. W_MAX)
   input  logic [9:0]  cfg_height_i,    // image height (1 .. 1023)
   input  logic [6:0]  cfg_chan_i,      // channels     (1 .. 64)
   input  logic        cfg_pool_i,      // 1: 2x2 max-pool
   input  logic [31:0] p_addr_i,        // parameters
   input  logic [31:0] x_addr_i,        // image

   // read-DMA descriptors: parameters, image
   output logic [31:0] desc_p_addr_o,
   output logic [19:0] desc_p_len_o,
   output logic        desc_p_valid_o,
   input  logic        desc_p_ready_i,
   output logic [31:0] desc_x_addr_o,
   output logic [19:0] desc_x_len_o,
   output logic        desc_x_valid_o,
   input  logic        desc_x_ready_i,

   // parameter stream, image stream
   input  logic [63:0] s_data_i,
   input  logic        s_valid_i,
   output logic        s_ready_o,
   input  logic [63:0] sx_data_i,
   input  logic        sx_valid_i,
   output logic        sx_ready_o,

   // output words to the write DMA
   output logic [63:0] m_data_o,
   output logic        m_valid_o,
   input  logic        m_ready_i,
   output logic        m_last_o,

   output logic        busy_o,          // job running
   output logic        desc_busy_o,     // descriptors still to issue (read side of the job)
   output logic        done_o           // one-cycle pulse: job finished
);

   localparam int unsigned CH_MAX = 64;
   localparam int unsigned NP_MAX = (CH_MAX + M - 1) / M;   // passes
   localparam int unsigned CPW    = (NP_MAX > 1) ? $clog2(NP_MAX) : 1;
   localparam int unsigned XW     = $clog2(W_MAX);

   initial begin
      if (!(M inside {1, 2, 4, 8, 16, 32, 64}))
        $error("bnn_l1: M = %0d, must be 1, 2, 4, 8, 16, 32 or 64", M);
      if (W_MAX < 2 || W_MAX > 63 || (W_MAX & (W_MAX - 1)) != 0)
        $error("bnn_l1: W_MAX = %0d, must be a power of 2 from 2 to 32", W_MAX);
   end

   // ------------------------------------------------------------------------
   // Job configuration (latched at the start)
   // ------------------------------------------------------------------------
   logic          run_q;
   logic [5:0]    width_q;
   logic [9:0]    height_q;
   logic [6:0]    chan_q;
   logic          pool_q;
   logic [5:0]    wout_q;       // output pixels per row
   logic [9:0]    hout_q;       // output rows (bands)
   logic [CPW-1:0] np_last_q;   // passes - 1
   logic [5:0]    p_words_q;    // parameter words - 1
   logic [11:0]   x_words_q;    // image words

   logic [6:0]    chan_p1;
   logic [14:0]   npix;
   assign chan_p1 = cfg_chan_i + 7'd1;
   assign npix    = 15'(cfg_width_i) * 15'(cfg_height_i);

   logic          start;
   assign start = start_i && !run_q;

   // ------------------------------------------------------------------------
   // Descriptors: one for the parameters, one for the image
   // ------------------------------------------------------------------------
   logic        dp_valid_q, dx_valid_q;
   logic [31:0] dp_addr_q, dx_addr_q;
   logic [19:0] dp_len_q, dx_len_q;

   assign desc_p_addr_o  = dp_addr_q;
   assign desc_p_len_o   = dp_len_q;
   assign desc_p_valid_o = dp_valid_q;
   assign desc_x_addr_o  = dx_addr_q;
   assign desc_x_len_o   = dx_len_q;
   assign desc_x_valid_o = dx_valid_q;

   // ------------------------------------------------------------------------
   // Parameter loader
   // ------------------------------------------------------------------------
   logic [8:0]        wgt_q [CH_MAX];
   logic signed [15:0] thr_q [CH_MAX];
   logic [5:0]        pw_q;        // next parameter word
   logic              p_done_q;    // all parameters loaded

   assign s_ready_o = run_q && !p_done_q;

   // ------------------------------------------------------------------------
   // Image loader: ring buffer of 4 rows, row y in slot y mod 4
   // ------------------------------------------------------------------------
   logic [7:0]  ring_q [4][W_MAX];
   logic [63:0] xw_q;          // current image word (next byte in bits 7:0)
   logic [3:0]  xb_q;          // bytes left in xw_q
   logic [11:0] xn_q;          // image words taken
   logic [9:0]  ly_q;          // row being loaded (= rows complete)
   logic [5:0]  lx_q;          // column being loaded
   logic        x_all;         // all image words taken
   logic [11:0] xr_q;          // image words requested (descriptors issued)
   logic [31:0] x_base_q;      // image address

   // fetch position (also limits the loader)
   logic [9:0]  band_q;        // output row
   logic [5:0]  wx_q;          // output column
   logic [CPW-1:0] cp_q;       // pass
   logic [1:0]  q_q;           // position in the pool window
   logic        f_done_q;      // all positions fetched
   logic [10:0] y0;            // first image row of the band
   logic [10:0] need;          // last image row the band reads

   assign y0    = pool_q ? {band_q, 1'b0} : {1'b0, band_q};
   assign need  = y0 + (pool_q ? 11'd2 : 11'd1);
   assign x_all = (xn_q == x_words_q);

   // image words that may be requested: word j is taken from the stream once
   // word j-1 is used up, i.e. when pixel 8j may be written. Pixels up to
   // row y0+2 may be written (all after the last fetch)
   logic [16:0] x_end;         // pixels that may be written
   logic [11:0] x_allow;       // image words that may be requested
   logic [11:0] x_req;         // words of the next descriptor
   assign x_end   = 17'(y0 + 11'd3) * 17'(width_q);
   assign x_allow = (f_done_q || (y0 + 11'd3 >= 11'(height_q)) || ((x_end >> 3) + 17'd1 >= 17'(x_words_q)))
                    ? x_words_q : 12'((x_end >> 3) + 17'd1);
   assign x_req   = (x_allow - xr_q > 12'd32) ? 12'd32 : (x_allow - xr_q);

   // a byte is taken if its row may be written: the ring holds rows y0-1 ..
   // y0+2; after the last fetch (or past the image) the rest is drained
   logic take_byte;
   assign take_byte  = run_q && (xb_q != 0) &&
                       (f_done_q || (ly_q >= height_q) || (11'(ly_q) <= y0 + 11'd2));
   assign sx_ready_o = run_q && (xb_q == 0) && !x_all;

   // ------------------------------------------------------------------------
   // Fetch stage: 3x3 window of position (yy, xx), pixels outside = 0
   // ------------------------------------------------------------------------
   logic        en;            // pipeline advances (output not blocked)
   logic        rows_ok;       // rows of the band loaded
   logic        f_go;          // fetch this cycle
   logic [10:0] yy;
   logic [6:0]  xx;
   logic        q_last, cp_last, wx_last, band_last;

   assign rows_ok   = (11'(ly_q) > need) || (ly_q >= height_q);
   assign f_go      = run_q && en && p_done_q && !f_done_q && rows_ok;
   assign yy        = y0 + ((pool_q && q_q[1]) ? 11'd1 : 11'd0);
   assign xx        = pool_q ? {wx_q, q_q[0]} : {1'b0, wx_q};
   assign q_last    = pool_q ? (q_q == 2'd3) : 1'b1;
   assign cp_last   = (cp_q == np_last_q);
   assign wx_last   = (wx_q == wout_q - 6'd1);
   assign band_last = (band_q == hout_q - 10'd1);

   logic [7:0] win [9];
   always_comb begin
      for (int k = 0; k < 9; k++) begin
         logic signed [11:0] ry, rx;
         ry = $signed({1'b0, yy}) + 12'(k / 3) - 12'sd1;
         rx = $signed({5'b0, xx}) + 12'(k % 3) - 12'sd1;
         if (ry < 0 || ry >= $signed({2'b0, height_q}) || rx < 0 || rx >= $signed({6'b0, width_q}))
           win[k] = 8'd0;
         else
           win[k] = ring_q[ry[1:0]][rx[XW-1:0]];
      end
   end

   // fetch -> compute registers
   logic [7:0]     b_win_q [9];
   logic           b_valid_q, b_first_q, b_lastq_q, b_lastcp_q, b_lastout_q;
   logic [CPW-1:0] b_cp_q;

   // ------------------------------------------------------------------------
   // Compute stage: M lanes
   // ------------------------------------------------------------------------
   logic signed [12:0] mx_q [M];                 // maximum over the window
   logic [CH_MAX-1:0]  acc_q;                    // bits of the output word
   logic [CH_MAX-1:0]  word_bits;
   logic signed [12:0] s_lane [M], mx_lane [M];
   logic [M-1:0]       bit_lane;

   always_comb begin
      word_bits = acc_q;
      for (int i = 0; i < M; i++) begin
         int unsigned c;
         logic [8:0] w;
         c = 32'(b_cp_q) * M + i;
         w = (c < CH_MAX) ? wgt_q[c[5:0]] : 9'd0;
         s_lane[i] = '0;
         for (int k = 0; k < 9; k++)
           s_lane[i] = w[k] ? s_lane[i] + $signed({5'b0, b_win_q[k]})
                            : s_lane[i] - $signed({5'b0, b_win_q[k]});
         mx_lane[i]  = (b_first_q || s_lane[i] > mx_q[i]) ? s_lane[i] : mx_q[i];
         bit_lane[i] = (c < 32'(chan_q)) && ($signed({{3{mx_lane[i][12]}}, mx_lane[i]}) > thr_q[c[5:0]]);
         if (c < CH_MAX) word_bits[c] = bit_lane[i];
      end
   end

   // output register
   logic [63:0] m_data_q;
   logic        m_valid_q, m_last_q;
   logic        drained;       // whole image stream taken
   logic        m_take;        // output word accepted

   assign drained   = x_all && (xb_q == 0);
   assign m_valid_o = m_valid_q && (!m_last_q || drained);
   assign m_take    = m_valid_o && m_ready_i;
   assign en        = !m_valid_q || m_take;
   assign m_data_o  = m_data_q;
   assign m_last_o  = m_last_q;
   assign busy_o      = run_q;
   assign desc_busy_o = run_q && (dp_valid_q || dx_valid_q || (xr_q != x_words_q));

   // ------------------------------------------------------------------------
   // Sequential logic
   // ------------------------------------------------------------------------
   always_ff @(posedge clk_i or negedge rst_ni) begin
      if (!rst_ni) begin
         run_q <= 1'b0;  width_q <= '0;  height_q <= '0;  chan_q <= '0;  pool_q <= 1'b0;
         wout_q <= '0;  hout_q <= '0;  np_last_q <= '0;  p_words_q <= '0;  x_words_q <= '0;
         xr_q <= '0;  x_base_q <= '0;
         dp_valid_q <= 1'b0;  dx_valid_q <= 1'b0;
         dp_addr_q <= '0;  dx_addr_q <= '0;  dp_len_q <= '0;  dx_len_q <= '0;
         pw_q <= '0;  p_done_q <= 1'b0;
         xw_q <= '0;  xb_q <= '0;  xn_q <= '0;  ly_q <= '0;  lx_q <= '0;
         band_q <= '0;  wx_q <= '0;  cp_q <= '0;  q_q <= '0;  f_done_q <= 1'b0;
         b_valid_q <= 1'b0;  b_first_q <= 1'b0;  b_lastq_q <= 1'b0;  b_lastcp_q <= 1'b0;
         b_lastout_q <= 1'b0;  b_cp_q <= '0;
         acc_q <= '0;
         m_data_q <= '0;  m_valid_q <= 1'b0;  m_last_q <= 1'b0;
         done_o <= 1'b0;
         for (int k = 0; k < 9; k++) b_win_q[k] <= '0;
         for (int i = 0; i < M; i++) mx_q[i] <= '0;
      end else begin
         done_o <= 1'b0;

         // ---- start: latch the job, issue the descriptors ----
         if (start) begin
            run_q     <= 1'b1;
            width_q   <= cfg_width_i;
            height_q  <= cfg_height_i;
            chan_q    <= cfg_chan_i;
            pool_q    <= cfg_pool_i;
            wout_q    <= cfg_pool_i ? (cfg_width_i >> 1)  : cfg_width_i;
            hout_q    <= cfg_pool_i ? (cfg_height_i >> 1) : cfg_height_i;
            np_last_q <= CPW'((32'(cfg_chan_i) + M - 1) / M - 1);
            p_words_q <= 6'(chan_p1[6:1] - 6'd1);
            x_words_q <= 12'((npix + 15'd7) >> 3);
            dp_addr_q <= p_addr_i;
            dp_len_q  <= 20'(chan_p1[6:1]) << 3;
            x_base_q  <= x_addr_i;
            dp_valid_q <= 1'b1;
            xr_q       <= '0;
            pw_q <= '0;  p_done_q <= 1'b0;
            xb_q <= '0;  xn_q <= '0;  ly_q <= '0;  lx_q <= '0;
            band_q <= '0;  wx_q <= '0;  cp_q <= '0;  q_q <= '0;  f_done_q <= 1'b0;
            b_valid_q <= 1'b0;  acc_q <= '0;
         end
         if (dp_valid_q && desc_p_ready_i) dp_valid_q <= 1'b0;
         if (dx_valid_q && desc_x_ready_i) dx_valid_q <= 1'b0;
         // next piece of the image, once the previous descriptor was taken
         if (run_q && (!dx_valid_q || desc_x_ready_i) && (xr_q != x_allow)) begin
            dx_valid_q <= 1'b1;
            dx_addr_q  <= x_base_q + (32'(xr_q) << 3);
            dx_len_q   <= 20'(x_req) << 3;
            xr_q       <= xr_q + x_req;
         end

         // ---- parameter loader ----
         if (s_valid_i && s_ready_o) begin
            wgt_q[{pw_q, 1'b0}] <= s_data_i[8:0];
            thr_q[{pw_q, 1'b0}] <= s_data_i[31:16];
            wgt_q[{pw_q, 1'b1}] <= s_data_i[40:32];
            thr_q[{pw_q, 1'b1}] <= s_data_i[63:48];
            pw_q <= pw_q + 6'd1;
            if (pw_q == p_words_q) p_done_q <= 1'b1;
         end

         // ---- image loader ----
         if (sx_valid_i && sx_ready_o) begin
            xw_q <= sx_data_i;
            xb_q <= f_done_q ? 4'd0 : 4'd8;      // after the last fetch: not needed
            xn_q <= xn_q + 12'd1;
         end else if (f_done_q && xb_q != 0) begin
            xb_q <= '0;                           // rest of the word: not needed
         end else if (take_byte) begin
            xw_q <= xw_q >> 8;
            xb_q <= xb_q - 4'd1;
            if (ly_q < height_q) begin
               ring_q[ly_q[1:0]][lx_q[XW-1:0]] <= xw_q[7:0];
               if (lx_q == width_q - 6'd1) begin
                  lx_q <= '0;
                  ly_q <= ly_q + 10'd1;
               end else begin
                  lx_q <= lx_q + 6'd1;
               end
            end
         end

         // ---- fetch stage ----
         if (en) begin
            b_valid_q <= f_go;
            if (f_go) begin
               for (int k = 0; k < 9; k++) b_win_q[k] <= win[k];
               b_cp_q      <= cp_q;
               b_first_q   <= (q_q == 2'd0);
               b_lastq_q   <= q_last;
               b_lastcp_q  <= cp_last;
               b_lastout_q <= q_last && cp_last && wx_last && band_last;
               if (!q_last) q_q <= q_q + 2'd1;
               else begin
                  q_q <= '0;
                  if (!cp_last) cp_q <= cp_q + 1'b1;
                  else begin
                     cp_q <= '0;
                     if (!wx_last) wx_q <= wx_q + 6'd1;
                     else begin
                        wx_q <= '0;
                        if (!band_last) band_q <= band_q + 10'd1;
                        else            f_done_q <= 1'b1;
                     end
                  end
               end
            end
         end

         // ---- compute stage and output word ----
         if (m_take) m_valid_q <= 1'b0;
         if (en && b_valid_q) begin
            for (int i = 0; i < M; i++) mx_q[i] <= mx_lane[i];
            if (b_lastq_q) begin
               if (b_lastcp_q) begin
                  m_data_q  <= word_bits;
                  m_valid_q <= 1'b1;
                  m_last_q  <= b_lastout_q;
                  acc_q     <= '0;
               end else begin
                  acc_q <= word_bits;
               end
            end
         end

         // ---- end of the job: the last word accepted (the image stream is
         //      drained by then, so all descriptors were taken) ----
         if (run_q && m_take && m_last_q) begin
            run_q  <= 1'b0;
            done_o <= 1'b1;
         end
      end
   end

`ifndef SYNTHESIS
   // the configuration of a started job must be within the limits
   always @(posedge clk_i)
     if (rst_ni && start)
       assert (cfg_width_i >= 1 && cfg_width_i <= W_MAX && cfg_height_i >= 1 &&
               cfg_chan_i >= 1 && cfg_chan_i <= 64 &&
               (!cfg_pool_i || (cfg_width_i >= 2 && cfg_height_i >= 2)))
       else $error("bnn_l1: job outside the limits: width %0d, height %0d, channels %0d, pool %0d",
                   cfg_width_i, cfg_height_i, cfg_chan_i, cfg_pool_i);
`endif

endmodule
