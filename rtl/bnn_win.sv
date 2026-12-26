// ============================================================================
// Module: bnn_win
// Sliding-window unit of the BNN accelerator: the input stream of a layer
// job of bnn_core for a binary convolution, generated from a feature map in
// memory (instead of inputs packed by the CPU).
//
// Feature map (x_addr_i): Wi x Hi pixels, CG words of 64 bits per pixel,
// pixel (y, x) at word (y*Wi + x)*CG (the format of bnn_ostage and bnn_l1).
//
// Columns of the job: D conv pixels, visited window by window: pooled pixel
// (oy, ox) in raster order (width WO) from (oy0, ox0), and in every pooled
// pixel the Z*Z conv pixels (oy*Z+qy, ox*Z+qx), qy, qx < Z. Conv pixel
// (cy, cx) reads the kernel window at rows cy*S - PT + ky, columns
// cx*S - PL + kx (ky < KH, kx < KW). Z = 1: the pixels in raster order.
//
// Input vector of a column (patch): P = KH*KW*CG words, word
// pw = (ky*KW + kx)*CG + cg = word cg of the pixel at (ky, kx), then zero
// words up to a whole number of chunks (N bits = WPC words). A pixel outside
// the feature map (padding) is a missing neighbour:
//   dbl = 0: its words are all padv (0 or all ones): "value padding"
//   dbl = 1: "skip padding": every chunk of the patch is sent twice (chunk c
//            of the job is chunk c/2 of the patch, copy c%2): a word inside
//            the map as x, x; a missing word as 0 in copy 0, all ones in
//            copy 1. With the same weights in both copies (bnn_desc_gen
//            reads every weight chunk twice), an inside word counts twice,
//            a missing word exactly half of its bits: in the +-1 arithmetic
//            it contributes 0, as if it were not there. C = 2 * ceil(P/WPC).
//
// Stream to the core (m_*): for c in C: for d in D: chunk c of column d
// (the input order of a WS job, chunk-major), WPC words per chunk.
//
// Structure: at the start, a table of the D window origins (one per cycle);
// then a generator walks the words of the stream (one per cycle) and merges
// them into runs: words read from consecutive addresses (one read-DMA
// descriptor) or the same constant. The runs go through a queue to the
// output, which passes the words of the read DMA or inserts the constants.
// Every descriptor asks only for words the output will take in order, so
// the read DMA is never blocked by other words.
// ============================================================================

module bnn_win #(
   parameter int unsigned N     = 128,   // bits per chunk (64 .. 512)
   parameter int unsigned D_MAX = 64     // columns per job (R of the core)
) (
   input  logic        clk_i,
   input  logic        rst_ni,

   input  logic        start_i,         // one-cycle pulse: start a job
   input  logic [31:0] x_addr_i,        // feature map
   input  logic [11:0] cfg_width_i,     // Wi
   input  logic [11:0] cfg_height_i,    // Hi
   input  logic [4:0]  cfg_cg_i,        // CG: words per pixel (0 = 1), 1 .. 16
   input  logic [2:0]  cfg_kh_i,        // KH (0 = 1), 1 .. 7
   input  logic [2:0]  cfg_kw_i,        // KW (0 = 1), 1 .. 7
   input  logic [2:0]  cfg_stride_i,    // S  (0 = 1), 1 .. 4
   input  logic [2:0]  cfg_pad_t_i,     // PT, 0 .. 7
   input  logic [2:0]  cfg_pad_l_i,     // PL, 0 .. 7
   input  logic [2:0]  cfg_pool_i,      // Z  (0 = 1), 1 .. 4
   input  logic [11:0] cfg_wout_i,      // WO: pooled pixels per row
   input  logic [11:0] cfg_oy0_i,       // first pooled pixel of the job
   input  logic [11:0] cfg_ox0_i,
   input  logic        cfg_dbl_i,       // skip padding (chunks twice)
   input  logic        cfg_padv_i,      // value padding: missing words all ones
   input  logic [15:0] cfg_chunks_i,    // C
   input  logic [15:0] cfg_cols_i,      // D

   // read-DMA descriptors (second read DMA)
   output logic [31:0] desc_addr_o,
   output logic [19:0] desc_len_o,
   output logic        desc_valid_o,
   input  logic        desc_ready_i,
   // words of the read DMA
   input  logic [63:0] s_data_i,
   input  logic        s_valid_i,
   output logic        s_ready_o,
   // input stream of the core
   output logic [63:0] m_data_o,
   output logic        m_valid_o,
   input  logic        m_ready_i,

   output logic        busy_o,
   output logic        desc_busy_o
);

   localparam int unsigned WPC  = N / 64;                     // words per chunk
   localparam int unsigned JW   = (WPC > 1) ? $clog2(WPC) : 1;
   localparam int unsigned DW   = $clog2(D_MAX);
   localparam int unsigned RMAX = 32;                         // words per run
   localparam int unsigned QD   = 8;                          // run queue

   initial begin
      if (!(N inside {64, 128, 256, 512}))
        $error("bnn_win: N = %0d, must be 64, 128, 256 or 512", N);
   end

   function automatic logic [2:0] one_min3(logic [2:0] v);
      return (v == 3'd0) ? 3'd1 : v;
   endfunction

   // ------------------------------------------------------------------------
   // Job (latched at the start)
   // ------------------------------------------------------------------------
   logic        run_q;
   logic [31:0] base_q;
   logic [11:0] wi_q, hi_q, wo_q;
   logic [4:0]  cg_q;
   logic [2:0]  kh_q, kw_q, s_q, z_q, pt_q, pl_q;
   logic        dbl_q, padv_q;
   logic [15:0] cl_q, dl_q;          // C - 1, D - 1
   logic [9:0]  p_q;                 // words of the patch

   // ------------------------------------------------------------------------
   // Table of the window origins (iy0, ix0) of the columns
   // ------------------------------------------------------------------------
   logic signed [17:0] ty_q [D_MAX], tx_q [D_MAX];
   logic               t_done_q;
   logic [DW-1:0]      td_q;         // column being entered
   logic [11:0]        toy_q, tox_q; // its pooled pixel
   logic [2:0]         tqy_q, tqx_q; // position in the pool window

   // ------------------------------------------------------------------------
   // Generator: (c, d, j) and the patch position (ky, kx, cg) of the word
   // ------------------------------------------------------------------------
   logic          g_done_q;
   logic [15:0]   c_q;
   logic [DW-1:0] d_q;
   logic [JW-1:0] j_q;
   // patch position of the first word of the current chunk
   logic [2:0]    sky_q, skx_q;
   logic [4:0]    scg_q;
   logic [9:0]    spw_q;
   // patch position of the current word
   logic [2:0]    wky_q, wkx_q;
   logic [4:0]    wcg_q;
   logic [9:0]    wpw_q;

   // current run
   logic          r_valid_q, r_fetch_q, r_val_q;
   logic [31:0]   r_addr_q;
   logic [5:0]    r_len_q;

   // run queue: {fetch, value, len}
   logic [7:0]    q_mem [QD];
   logic [$clog2(QD):0] q_wp_q, q_rp_q;
   logic          q_full, q_empty;
   assign q_full  = (q_wp_q - q_rp_q) == ($clog2(QD)+1)'(QD);
   assign q_empty = (q_wp_q == q_rp_q);

   // descriptor register
   logic          dv_q;
   logic [31:0]   da_q;
   logic [19:0]   dl20_q;
   assign desc_valid_o = dv_q;
   assign desc_addr_o  = da_q;
   assign desc_len_o   = dl20_q;

   // ---- the current word ----
   logic               w_valid, w_in;
   logic signed [18:0] iy, ix;
   logic [31:0]        w_addr;
   logic               w_fetch, w_val;
   logic               copy1;
   assign copy1   = dbl_q && c_q[0];
   assign w_valid = (wpw_q < p_q);
   assign iy      = 19'(ty_q[d_q]) + 19'(wky_q);
   assign ix      = 19'(tx_q[d_q]) + 19'(wkx_q);
   assign w_in    = w_valid && (iy >= 19'sd0) && (iy < $signed({7'b0, hi_q})) &&
                    (ix >= 19'sd0) && (ix < $signed({7'b0, wi_q}));
   assign w_addr  = base_q + ((32'(iy) * 32'(wi_q) + 32'(ix)) * 32'(cg_q) + 32'(wcg_q)) * 32'd8;
   assign w_fetch = w_in;
   assign w_val   = !w_valid ? 1'b0 : dbl_q ? copy1 : padv_q;

   // can the word join the current run?
   logic join_run, push_run, g_step;
   assign join_run = r_valid_q && (r_fetch_q == w_fetch) && (r_len_q != 6'(RMAX)) &&
                     (w_fetch ? (w_addr == r_addr_q + 32'(r_len_q) * 32'd8) : (r_val_q == w_val));
   // a run leaves the generator into the queue (and its descriptor) when
   // the next word does not join it, or after the last word
   logic run_out;
   assign run_out = r_valid_q && (g_done_q || !join_run);
   assign push_run = run_out && !q_full && (!r_fetch_q || !dv_q || desc_ready_i);
   assign g_step   = run_q && t_done_q && !g_done_q && (!run_out || push_run);

   // last word of the chunk / column / job
   logic j_last, d_last, c_last;
   assign j_last = (j_q == JW'(WPC - 1));
   assign d_last = (d_q == DW'(dl_q));
   assign c_last = (c_q == cl_q);

   // next patch position (one word on)
   logic [2:0] nky, nkx;
   logic [4:0] ncg;
   always_comb begin
      nky = wky_q;  nkx = wkx_q;  ncg = wcg_q + 5'd1;
      if (ncg == cg_q) begin
         ncg = '0;
         nkx = wkx_q + 3'd1;
         if (nkx == kw_q) begin
            nkx = '0;
            nky = wky_q + 3'd1;
         end
      end
   end

   // ------------------------------------------------------------------------
   // Output: the runs of the queue, in order
   // ------------------------------------------------------------------------
   logic [7:0]  head;
   logic [5:0]  o_cnt_q;         // words of the head run sent
   logic        o_fetch, o_last;
   assign head      = q_mem[q_rp_q[$clog2(QD)-1:0]];
   assign o_fetch   = head[7];
   assign o_last    = (o_cnt_q + 6'd1 == head[5:0]);
   assign m_valid_o = !q_empty && (!o_fetch || s_valid_i);
   assign m_data_o  = o_fetch ? s_data_i : {64{head[6]}};
   assign s_ready_o = !q_empty && o_fetch && m_ready_i;

   assign busy_o      = run_q;
   assign desc_busy_o = run_q && (!g_done_q || r_valid_q || dv_q);

   always_ff @(posedge clk_i or negedge rst_ni) begin
      if (!rst_ni) begin
         run_q <= 1'b0;  base_q <= '0;  wi_q <= '0;  hi_q <= '0;  wo_q <= '0;
         cg_q <= 5'd1;  kh_q <= 3'd1;  kw_q <= 3'd1;  s_q <= 3'd1;  z_q <= 3'd1;
         pt_q <= '0;  pl_q <= '0;  dbl_q <= 1'b0;  padv_q <= 1'b0;
         cl_q <= '0;  dl_q <= '0;  p_q <= '0;
         t_done_q <= 1'b0;  td_q <= '0;  toy_q <= '0;  tox_q <= '0;  tqy_q <= '0;  tqx_q <= '0;
         g_done_q <= 1'b0;  c_q <= '0;  d_q <= '0;  j_q <= '0;
         sky_q <= '0;  skx_q <= '0;  scg_q <= '0;  spw_q <= '0;
         wky_q <= '0;  wkx_q <= '0;  wcg_q <= '0;  wpw_q <= '0;
         r_valid_q <= 1'b0;  r_fetch_q <= 1'b0;  r_val_q <= 1'b0;  r_addr_q <= '0;  r_len_q <= '0;
         q_wp_q <= '0;  q_rp_q <= '0;
         dv_q <= 1'b0;  da_q <= '0;  dl20_q <= '0;
         o_cnt_q <= '0;
      end else begin
         // ---- start ----
         if (start_i && !run_q) begin
            run_q  <= 1'b1;
            base_q <= x_addr_i;
            wi_q   <= cfg_width_i;
            hi_q   <= cfg_height_i;
            wo_q   <= cfg_wout_i;
            cg_q   <= (cfg_cg_i == '0) ? 5'd1 : cfg_cg_i;
            kh_q   <= one_min3(cfg_kh_i);
            kw_q   <= one_min3(cfg_kw_i);
            s_q    <= one_min3(cfg_stride_i);
            z_q    <= one_min3(cfg_pool_i);
            pt_q   <= cfg_pad_t_i;
            pl_q   <= cfg_pad_l_i;
            dbl_q  <= cfg_dbl_i;
            padv_q <= cfg_padv_i;
            cl_q   <= cfg_chunks_i - 16'd1;
            dl_q   <= cfg_cols_i - 16'd1;
            p_q    <= 10'(one_min3(cfg_kh_i)) * 10'(one_min3(cfg_kw_i)) *
                      10'((cfg_cg_i == '0) ? 5'd1 : cfg_cg_i);
            t_done_q <= 1'b0;  td_q <= '0;
            toy_q <= cfg_oy0_i;  tox_q <= cfg_ox0_i;  tqy_q <= '0;  tqx_q <= '0;
            g_done_q <= 1'b0;  c_q <= '0;  d_q <= '0;  j_q <= '0;
            sky_q <= '0;  skx_q <= '0;  scg_q <= '0;  spw_q <= '0;
            wky_q <= '0;  wkx_q <= '0;  wcg_q <= '0;  wpw_q <= '0;
            r_valid_q <= 1'b0;
            o_cnt_q <= '0;
         end

         // ---- table: one column per cycle ----
         if (run_q && !t_done_q) begin
            ty_q[td_q] <= $signed((18'(toy_q) * 18'(z_q) + 18'(tqy_q)) * 18'(s_q)) - $signed(18'(pt_q));
            tx_q[td_q] <= $signed((18'(tox_q) * 18'(z_q) + 18'(tqx_q)) * 18'(s_q)) - $signed(18'(pl_q));
            if (td_q == DW'(dl_q)) t_done_q <= 1'b1;
            td_q <= td_q + 1'b1;
            if (tqx_q != z_q - 3'd1) tqx_q <= tqx_q + 3'd1;
            else begin
               tqx_q <= '0;
               if (tqy_q != z_q - 3'd1) tqy_q <= tqy_q + 3'd1;
               else begin
                  tqy_q <= '0;
                  if (tox_q != wo_q - 12'd1) tox_q <= tox_q + 12'd1;
                  else begin
                     tox_q <= '0;
                     toy_q <= toy_q + 12'd1;
                  end
               end
            end
         end

         // ---- descriptor register ----
         if (dv_q && desc_ready_i) dv_q <= 1'b0;

         // ---- a run into the queue ----
         if (push_run) begin
            q_mem[q_wp_q[$clog2(QD)-1:0]] <= {r_fetch_q, r_val_q, r_len_q};
            q_wp_q <= q_wp_q + 1'b1;
            if (r_fetch_q) begin
               dv_q   <= 1'b1;
               da_q   <= r_addr_q;
               dl20_q <= 20'(r_len_q) << 3;
            end
            r_valid_q <= 1'b0;
         end

         // ---- generator: one word ----
         if (g_step) begin
            // the word joins the run or starts a new one
            if (join_run) begin
               r_len_q <= r_len_q + 6'd1;
            end else begin
               r_valid_q <= 1'b1;
               r_fetch_q <= w_fetch;
               r_val_q   <= w_val;
               r_addr_q  <= w_addr;
               r_len_q   <= 6'd1;
            end
            // next word
            if (!j_last) begin
               j_q   <= j_q + 1'b1;
               wky_q <= nky;  wkx_q <= nkx;  wcg_q <= ncg;  wpw_q <= wpw_q + 10'd1;
            end else begin
               j_q <= '0;
               if (!d_last) begin
                  d_q   <= d_q + 1'b1;                       // same chunk, next column
                  wky_q <= sky_q;  wkx_q <= skx_q;  wcg_q <= scg_q;  wpw_q <= spw_q;
               end else begin
                  d_q <= '0;
                  if (c_last) begin
                     g_done_q <= 1'b1;
                  end else begin
                     c_q <= c_q + 16'd1;
                     // next chunk of the patch, or the second copy of this one
                     if (dbl_q && !c_q[0]) begin
                        wky_q <= sky_q;  wkx_q <= skx_q;  wcg_q <= scg_q;  wpw_q <= spw_q;
                     end else begin
                        wky_q <= nky;  wkx_q <= nkx;  wcg_q <= ncg;  wpw_q <= wpw_q + 10'd1;
                        sky_q <= nky;  skx_q <= nkx;  scg_q <= ncg;  spw_q <= wpw_q + 10'd1;
                     end
                  end
               end
            end
         end

         // ---- output ----
         if (m_valid_o && m_ready_i) begin
            if (o_last) begin
               o_cnt_q <= '0;
               q_rp_q  <= q_rp_q + 1'b1;
            end else begin
               o_cnt_q <= o_cnt_q + 6'd1;
            end
         end

         // ---- end: all runs sent ----
         if (run_q && g_done_q && !r_valid_q && q_empty && !dv_q && !push_run)
           run_q <= 1'b0;
      end
   end

`ifndef SYNTHESIS
   always @(posedge clk_i)
     if (rst_ni && start_i && !run_q)
       assert (cfg_cols_i >= 1 && cfg_cols_i <= D_MAX && cfg_chunks_i >= 1 &&
               (!cfg_dbl_i || !cfg_chunks_i[0]) && cfg_cg_i <= 16 && cfg_stride_i <= 4 &&
               cfg_pool_i <= 4)
       else $error("bnn_win: job outside the limits: C %0d D %0d CG %0d dbl %0d",
                   cfg_chunks_i, cfg_cols_i, cfg_cg_i, cfg_dbl_i);
`endif

endmodule
