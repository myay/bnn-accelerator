// ============================================================================
// Module: bnn_l1
// First-layer unit of the BNN accelerator: the first layer of a BNN, whose
// inputs are not binary (8-bit pixels with up to CIN_MAX channels), in one job:
//
//   s[c](cy,cx) = sum over ky < KH, kx < KW, ch < CIN of
//                    (w[c][ky][kx][ch] ? +p : -p),  p = x(iy, ix, ch),
//                    iy = cy*S + ky - PT,  ix = cx*S + kx - PL
//                 (pixels outside the image count as 0)
//   out[c](oy,ox) = inv[c] XOR ( max of s[c](oy*Z+qy, ox*Z+qx) over qy, qx < Z  >  T[c] )
//
// p: 8 bits, unsigned (0..255) or signed (-128..127, cfg_sgn_i); w: +1 (bit 1)
// or -1 (bit 0); T[c]: 24-bit signed threshold; inv[c]: invert the output bit
// (e.g. a negative batch-norm scale after a max-pool); Z: max-pool window
// and stride (1 = no pooling); S: stride of the convolution; PT, PL: zero
// padding at the top and the left. The output size WO x HO is given (the
// software computes it, e.g. floor((floor((W + 2*PL - KW)/S) + 1)/Z)), so
// any padding at the bottom and the right is just the zero outside the image.
//
// Limits: CIN 1..4, KH, KW 1..7, S 1..4, Z 1..4, PT, PL 0..7, COUT 1..256,
// W, H, WO, HO 1..4095, and
//   line buffer:  ((Z-1)*S + KH) * W * CIN <= LB_BYTES - 8   (rows of a band)
//   parameters:   ceil(COUT/M) * KH * ceil(KW*CIN/8) <= PB_BYTES / M
//
// Memory and streams:
//   parameters (p_addr_i, first read DMA, s_*): one descriptor:
//     thresholds: 32 bits per channel, two channels per 64-bit word (channel
//       2j in bits 31:0 of word j): bits 23:0 = T[c] (signed), bit 31 = inv[c]
//     weights (after the thresholds, from the next word): KH * GPR bytes per
//       channel, GPR = ceil(KW*CIN/8), bytes of all channels one after the
//       other (byte b in bits 8*(b%8)+7.. of word b/8): byte ky*GPR+g of
//       channel c holds the taps t = 8g .. 8g+7 of kernel row ky in bits 0..7,
//       tap t = kx*CIN + ch (unused bits 0)
//   image (x_addr_i, second read DMA, sx_*): pixels row by row, the CIN
//     channels of a pixel one after the other, 8 bytes per word
//     (byte b = (y*W + x)*CIN + ch in bits 8*(b%8)+7.. of word b/8).
//     Requested in pieces (up to 32 words per descriptor): only words the
//     line buffer can take now. So the read DMA never holds a burst that the
//     unit cannot accept, and the SRAM stays free for the write DMA.
//   output (m_*): feature map, CG = ceil(COUT/64) words per output pixel,
//     pixels in raster order: channel c in bit c%64 of word c/64 of the
//     pixel, bits >= COUT are 0. m_last on the last word, which is held back
//     until the whole image stream is taken: when the write DMA has the last
//     word, the job is over (done_o in the cycle it is accepted).
//
// Structure:
//   parameter loader -> per lane: weight RAM (8 bits) and threshold RAM
//   image loader     -> line buffer: ring of LB_BYTES bytes in 8 byte banks,
//                       one image word per cycle
//   issue (S0)       -> address of 8 consecutive bytes of one kernel row,
//                       tap mask; reads line buffer, weights, threshold
//   S1               -> M lanes: sum of the 8 taps (+-p)
//   S2               -> M lanes: accumulate over the taps, maximum over the
//                       pool window, threshold, bit into the output word
// Order of the work: for every output pixel: for every pass of M channels:
// for every position of the pool window: for every kernel row: for every
// group of 8 taps of the row (one cycle each).
// The issue stage waits until the rows of the current band (output row) are
// loaded; the loader only overwrites bytes the band no longer needs.
// ============================================================================

module bnn_l1 #(
   parameter int unsigned M        = 16,     // lanes: channels per pass
   parameter int unsigned LB_BYTES = 8192,   // line buffer (power of 2)
   parameter int unsigned PB_BYTES = 4096    // weight RAM of all lanes (bytes)
) (
   input  logic        clk_i,
   input  logic        rst_ni,

   input  logic        start_i,         // one-cycle pulse: start a job
   input  logic [11:0] cfg_width_i,     // image width W
   input  logic [11:0] cfg_height_i,    // image height H
   input  logic [2:0]  cfg_cin_i,       // input channels (0 = 1)
   input  logic        cfg_sgn_i,       // pixels signed
   input  logic [2:0]  cfg_kh_i,        // kernel height (0 = 1)
   input  logic [2:0]  cfg_kw_i,        // kernel width (0 = 1)
   input  logic [2:0]  cfg_stride_i,    // stride S (0 = 1)
   input  logic [2:0]  cfg_pad_t_i,     // zero padding at the top
   input  logic [2:0]  cfg_pad_l_i,     // zero padding at the left
   input  logic [2:0]  cfg_pool_i,      // max-pool window Z (0 = 1: none)
   input  logic [11:0] cfg_wout_i,      // output width WO
   input  logic [11:0] cfg_hout_i,      // output height HO
   input  logic [8:0]  cfg_cout_i,      // output channels COUT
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

   localparam int unsigned CO_MAX = 256;
   localparam int unsigned NP_MAX = (CO_MAX + M - 1) / M;     // passes
   localparam int unsigned PW     = (NP_MAX > 1) ? $clog2(NP_MAX) : 1;
   localparam int unsigned PD     = PB_BYTES / M;             // weight RAM depth per lane
   localparam int unsigned PDW    = $clog2(PD);
   localparam int unsigned LBL    = LB_BYTES / 8;             // lines of a bank
   localparam int unsigned LBW    = $clog2(LB_BYTES);         // byte address in the ring
   localparam int unsigned LLW    = LBW - 3;                  // line address

   initial begin
      if (!(M inside {1, 2, 4, 8, 16, 32, 64}))
        $error("bnn_l1: M = %0d, must be 1, 2, 4, 8, 16, 32 or 64", M);
      if (LB_BYTES < 64 || (LB_BYTES & (LB_BYTES - 1)) != 0)
        $error("bnn_l1: LB_BYTES = %0d, must be a power of 2 >= 64", LB_BYTES);
      if (PB_BYTES < 64 * 28 / 8 || (PB_BYTES & (PB_BYTES - 1)) != 0 || PB_BYTES / M < 4)
        $error("bnn_l1: PB_BYTES = %0d, must be a power of 2, >= 224 and >= 4*M", PB_BYTES);
   end

   // tap t of a kernel row -> column kx (t / CIN)
   function automatic logic [4:0] tap_kx(logic [4:0] t, logic [2:0] cin);
      case (cin)
        3'd2:    return t >> 1;
        3'd3:    return 5'(t / 3);
        3'd4:    return t >> 2;
        default: return t;
      endcase
   endfunction

   // ------------------------------------------------------------------------
   // Job configuration (latched at the start)
   // ------------------------------------------------------------------------
   logic          run_q;
   logic [11:0]   width_q, height_q, wout_q, hout_q;
   logic [2:0]    cin_q, kh_q, kw_q, s_q, z_q;
   logic [2:0]    pt_q, pl_q;
   logic          sgn_q;
   logic [8:0]    cout_q;
   logic [4:0]    rowtaps_q;    // KW*CIN
   logic [2:0]    gpr_q;        // groups of 8 taps per kernel row
   logic [4:0]    tg_q;         // KH*GPR: tap groups (weight bytes) per channel
   logic [PW-1:0] np_last_q;    // passes - 1
   logic [13:0]   rb_q;         // bytes per image row
   logic [4:0]    span_q;       // rows of a band: (Z-1)*S + KH
   logic [4:0]    zs_q;         // Z*S
   logic [23:0]   x_words_q;    // image words
   logic [31:0]   x_base_q;
   logic [7:0]    pt_words_q;   // threshold words
   logic [13:0]   pw_words_q;   // weight words

   function automatic logic [2:0] one_min(logic [2:0] v);
      return (v == 3'd0) ? 3'd1 : v;
   endfunction

   logic [2:0]  c_cin, c_kh, c_kw, c_s, c_z;
   logic [4:0]  c_rowtaps, c_tg;
   logic [2:0]  c_gpr;
   logic [8:0]  c_cout;
   logic [8:0]  c_ptw;          // threshold words: ceil(COUT/2)
   logic [13:0] c_pww;          // weight words: ceil(COUT*TG/8)
   logic [35:0] c_bytes;
   assign c_cin     = one_min(cfg_cin_i);
   assign c_kh      = one_min(cfg_kh_i);
   assign c_kw      = one_min(cfg_kw_i);
   assign c_s       = one_min(cfg_stride_i);
   assign c_z       = one_min(cfg_pool_i);
   assign c_cout    = (cfg_cout_i == '0) ? 9'd1 : cfg_cout_i;
   assign c_rowtaps = 5'(c_kw) * 5'(c_cin);
   assign c_gpr     = 3'((6'(c_rowtaps) + 6'd7) >> 3);
   assign c_tg      = 5'(c_kh) * 5'(c_gpr);
   assign c_ptw     = (c_cout + 9'd1) >> 1;
   assign c_pww     = 14'((18'(c_cout) * 18'(c_tg) + 18'd7) >> 3);
   assign c_bytes   = 36'(cfg_width_i) * 36'(cfg_height_i) * 36'(c_cin);

   logic start;
   assign start = start_i && !run_q;

   // ------------------------------------------------------------------------
   // Descriptors: one for the parameters, the image in pieces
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
   // Parameter loader: thresholds (one channel per cycle), then weights (one
   // byte per cycle), into the RAMs of the lanes (channel c: lane c % M,
   // pass c / M)
   // ------------------------------------------------------------------------
   logic [63:0] pword_q;        // current parameter word
   logic [3:0]  pleft_q;        // items left in pword_q (thresholds 2, weights 8)
   logic        pthr_q;         // loading thresholds (else weights)
   logic [8:0]  pc_q;           // channel being loaded
   logic [4:0]  ptg_q;          // weight byte of the channel
   logic [13:0] pn_q;           // parameter words taken
   logic        p_done_q;       // all parameters loaded
   logic [13:0] p_total_q;      // parameter words

   assign s_ready_o = run_q && (pleft_q == 0) && (pn_q != p_total_q);

   // write ports of the lane RAMs
   logic             pwe_w, pwe_t;
   logic [PDW-1:0]   pw_addr;
   logic [PW-1:0]    pt_addr;
   logic [$clog2(M > 1 ? M : 2)-1:0] p_lane;
   logic [7:0]       pw_data;
   logic [24:0]      pt_data;   // {inv, T[23:0]}

   assign p_lane  = (M > 1) ? pc_q[$clog2(M > 1 ? M : 2)-1:0] : '0;
   assign pt_addr = PW'(pc_q / M);
   assign pw_addr = PDW'(32'(pc_q / M) * tg_q + ptg_q);
   assign pw_data = pword_q[7:0];
   assign pt_data = {pword_q[31], pword_q[23:0]};
   assign pwe_t   = run_q && (pleft_q != 0) && pthr_q && (pc_q < cout_q);
   assign pwe_w   = run_q && (pleft_q != 0) && !pthr_q && (pc_q < cout_q);

   // ------------------------------------------------------------------------
   // Image loader and line buffer: image byte b in byte b % LB_BYTES of the
   // ring, bank b % 8, line (b / 8) % LBL; one word per cycle (all 8 banks)
   // ------------------------------------------------------------------------
   logic [23:0] xn_q;           // image words taken
   logic [23:0] xr_q;           // image words requested
   logic        x_all;
   assign x_all      = (xn_q == x_words_q);
   assign sx_ready_o = run_q && (xn_q != xr_q);     // a requested word always fits

   // ------------------------------------------------------------------------
   // Issue position
   // ------------------------------------------------------------------------
   logic [11:0]        oy_q, ox_q;     // output pixel
   logic [PW-1:0]      p_q;            // pass
   logic [2:0]         qy_q, qx_q;     // position in the pool window
   logic [2:0]         ky_q;           // kernel row
   logic [2:0]         g_q;            // tap group of the row
   logic signed [17:0] r0_q;           // first image row of the band: oy*Z*S - PT
   logic signed [17:0] c0_q;           // first image column of the window: ox*Z*S - PL
   logic               f_done_q;       // all positions issued

   // rows of the band: r0 .. r0+span-1 (clipped to the image)
   logic signed [18:0] r_end;          // r0 + span
   logic [11:0]        need_rows, keep_row;
   logic [25:0]        need_bytes, keep_bytes;
   logic [23:0]        need_words, x_allow;
   logic [23:0]        x_req;
   assign r_end      = 19'(r0_q) + 19'(span_q);
   assign need_rows  = (r_end <= 19'sd0) ? 12'd0 : (r_end >= $signed({7'b0, height_q})) ? height_q : 12'(r_end);
   assign keep_row   = (r0_q <= 18'sd0) ? 12'd0 : (r0_q >= $signed({6'b0, height_q})) ? height_q : 12'(r0_q);
   assign need_bytes = 26'(need_rows) * 26'(rb_q);
   assign keep_bytes = 26'(keep_row) * 26'(rb_q);
   assign need_words = 24'((need_bytes + 26'd7) >> 3);
   // word j may be written once byte 8j+7 - LB_BYTES is no longer needed
   assign x_allow    = (f_done_q || ((keep_bytes + 26'(LB_BYTES)) >> 3) >= 26'(x_words_q))
                       ? x_words_q : 24'((keep_bytes + 26'(LB_BYTES)) >> 3);
   assign x_req      = (x_allow - xr_q > 24'd32) ? 24'd32 : (x_allow - xr_q);

   // ------------------------------------------------------------------------
   // S0: issue one group of 8 taps
   // ------------------------------------------------------------------------
   logic        en;             // pipeline advances (output not blocked)
   logic        rows_ok, go;
   logic        g_last, ky_last, qx_last, qy_last, p_last, ox_last, oy_last;
   logic signed [17:0] iy, ix0;
   logic [LBW-1:0]     a;       // byte address in the ring (mod LB_BYTES)
   logic [7:0]         tmask;   // taps inside the row and the image

   assign rows_ok = x_all || (xn_q >= need_words);
   assign go      = run_q && en && p_done_q && !f_done_q && rows_ok;
   assign g_last  = (g_q  == gpr_q - 3'd1);
   assign ky_last = (ky_q == kh_q - 3'd1);
   assign qx_last = (qx_q == z_q - 3'd1);
   assign qy_last = (qy_q == z_q - 3'd1);
   assign p_last  = (p_q  == np_last_q);
   assign ox_last = (ox_q == wout_q - 12'd1);
   assign oy_last = (oy_q == hout_q - 12'd1);

   assign iy  = r0_q + 18'(qy_q) * 18'(s_q) + 18'(ky_q);
   assign ix0 = c0_q + 18'(qx_q) * 18'(s_q);
   // (iy*W + ix0)*CIN + 8g, modulo the ring
   assign a   = LBW'(32'(iy) * 32'(rb_q) + 32'(ix0) * 32'(cin_q) + 32'({g_q, 3'b000}));

   always_comb begin
      for (int j = 0; j < 8; j++) begin
         logic [4:0]         t;
         logic signed [17:0] ix;
         t  = 5'({g_q, 3'b000}) + 5'(j);
         ix = ix0 + 18'(tap_kx(t, cin_q));
         tmask[j] = (t < rowtaps_q) && (iy >= 18'sd0) && (iy < $signed({6'b0, height_q})) &&
                    (ix >= 18'sd0) && (ix < $signed({6'b0, width_q}));
      end
   end

   // line-buffer banks: bank b holds the byte of the window that is at
   // ring address a + ((b - a) % 8)
   logic [LLW-1:0] lb_raddr [8];
   logic [7:0]     lb_rdata [8];
   always_comb
     for (int b = 0; b < 8; b++)
       lb_raddr[b] = LLW'((32'(a) + ((32'(b) - 32'(a[2:0])) & 32'd7)) >> 3);

   for (genvar b = 0; b < 8; b++) begin : g_bank
      logic [7:0] mem [LBL];
      always_ff @(posedge clk_i) begin
         if (sx_valid_i && sx_ready_o) mem[xn_q[LLW-1:0]] <= sx_data_i[8*b +: 8];
         if (en) lb_rdata[b] <= mem[lb_raddr[b]];
      end
   end

   // lane RAMs: weights (8 taps per entry) and thresholds
   logic [PDW-1:0] w_raddr;
   assign w_raddr = PDW'(32'(p_q) * tg_q + 32'(ky_q) * gpr_q + g_q);

   logic [7:0]  wl_rdata [M];
   logic [24:0] tl_rdata [M];
   for (genvar i = 0; i < M; i++) begin : g_lane_mem
      logic [7:0]  wmem [PD];
      logic [24:0] tmem [NP_MAX];
      always_ff @(posedge clk_i) begin
         if (pwe_w && p_lane == i) wmem[pw_addr] <= pw_data;
         if (pwe_t && p_lane == i) tmem[pt_addr] <= pt_data;
         if (en) begin
            wl_rdata[i] <= wmem[w_raddr];
            tl_rdata[i] <= tmem[p_q];
         end
      end
   end

   // S0 -> S1 control
   logic          s1_valid_q, s1_first_tg_q, s1_last_tg_q, s1_first_q_q, s1_last_q_q;
   logic          s1_wend_q, s1_last_q;
   logic [PW-1:0] s1_p_q;
   logic [2:0]    s1_a0_q;
   logic [7:0]    s1_mask_q;

   // ------------------------------------------------------------------------
   // S1: sum of the 8 taps per lane
   // ------------------------------------------------------------------------
   logic [7:0] tap [8];
   always_comb
     for (int j = 0; j < 8; j++) tap[j] = lb_rdata[(32'(s1_a0_q) + j) & 7];

   logic signed [11:0] sum8 [M];
   always_comb
     for (int i = 0; i < M; i++) begin
        sum8[i] = '0;
        for (int j = 0; j < 8; j++) begin
           logic signed [11:0] pv;
           pv = sgn_q ? 12'($signed(tap[j])) : 12'({1'b0, tap[j]});
           if (s1_mask_q[j]) sum8[i] = wl_rdata[i][j] ? sum8[i] + pv : sum8[i] - pv;
        end
     end

   // S1 -> S2
   logic signed [11:0] s2_sum_q [M];
   logic [24:0]        s2_thr_q [M];
   logic               s2_valid_q, s2_first_tg_q, s2_last_tg_q, s2_first_q_q, s2_last_q_q;
   logic               s2_wend_q, s2_last_q;
   logic [PW-1:0]      s2_p_q;

   // ------------------------------------------------------------------------
   // S2: accumulate, maximum over the pool window, threshold
   // ------------------------------------------------------------------------
   logic signed [18:0] acc_q [M], mx_q [M];
   logic signed [18:0] acc_n [M], mx_n [M];
   logic [63:0]        wbits_q, wbits_n;
   always_comb begin
      wbits_n = wbits_q;
      for (int i = 0; i < M; i++) begin
         int unsigned c, bp;
         logic        bitv;
         c        = 32'(s2_p_q) * M + i;
         bp       = c % 64;
         acc_n[i] = (s2_first_tg_q ? 19'sd0 : acc_q[i]) + 19'(s2_sum_q[i]);
         mx_n[i]  = (s2_first_q_q || acc_n[i] > mx_q[i]) ? acc_n[i] : mx_q[i];
         bitv     = s2_thr_q[i][24] ^ ($signed({{6{mx_n[i][18]}}, mx_n[i]}) > $signed({s2_thr_q[i][23], s2_thr_q[i][23:0]}));
         if (s2_last_q_q) wbits_n[bp] = (c < 32'(cout_q)) && bitv;
      end
   end

   // output register
   logic [63:0] m_data_q;
   logic        m_valid_q, m_last_q;
   logic        m_take;

   assign m_valid_o   = m_valid_q && (!m_last_q || x_all);
   assign m_take      = m_valid_o && m_ready_i;
   assign en          = !m_valid_q || m_take;
   assign m_data_o    = m_data_q;
   assign m_last_o    = m_last_q;
   assign busy_o      = run_q;
   assign desc_busy_o = run_q && (dp_valid_q || dx_valid_q || (xr_q != x_words_q));

   // ------------------------------------------------------------------------
   // Sequential logic
   // ------------------------------------------------------------------------
   always_ff @(posedge clk_i or negedge rst_ni) begin
      if (!rst_ni) begin
         run_q <= 1'b0;
         width_q <= '0;  height_q <= '0;  wout_q <= '0;  hout_q <= '0;
         cin_q <= 3'd1;  kh_q <= 3'd1;  kw_q <= 3'd1;  s_q <= 3'd1;  z_q <= 3'd1;
         pt_q <= '0;  pl_q <= '0;  sgn_q <= 1'b0;  cout_q <= 9'd1;
         rowtaps_q <= 5'd1;  gpr_q <= 3'd1;  tg_q <= 5'd1;  np_last_q <= '0;
         rb_q <= '0;  span_q <= '0;  zs_q <= '0;  x_words_q <= '0;  x_base_q <= '0;
         pt_words_q <= '0;  pw_words_q <= '0;  p_total_q <= '0;
         dp_valid_q <= 1'b0;  dx_valid_q <= 1'b0;
         dp_addr_q <= '0;  dx_addr_q <= '0;  dp_len_q <= '0;  dx_len_q <= '0;
         pword_q <= '0;  pleft_q <= '0;  pthr_q <= 1'b1;  pc_q <= '0;  ptg_q <= '0;
         pn_q <= '0;  p_done_q <= 1'b0;
         xn_q <= '0;  xr_q <= '0;
         oy_q <= '0;  ox_q <= '0;  p_q <= '0;  qy_q <= '0;  qx_q <= '0;  ky_q <= '0;  g_q <= '0;
         r0_q <= '0;  c0_q <= '0;  f_done_q <= 1'b0;
         s1_valid_q <= 1'b0;  s1_first_tg_q <= 1'b0;  s1_last_tg_q <= 1'b0;
         s1_first_q_q <= 1'b0;  s1_last_q_q <= 1'b0;  s1_wend_q <= 1'b0;  s1_last_q <= 1'b0;
         s1_p_q <= '0;  s1_a0_q <= '0;  s1_mask_q <= '0;
         s2_valid_q <= 1'b0;  s2_first_tg_q <= 1'b0;  s2_last_tg_q <= 1'b0;
         s2_first_q_q <= 1'b0;  s2_last_q_q <= 1'b0;  s2_wend_q <= 1'b0;  s2_last_q <= 1'b0;
         s2_p_q <= '0;
         for (int i = 0; i < M; i++) begin
            s2_sum_q[i] <= '0;  s2_thr_q[i] <= '0;  acc_q[i] <= '0;  mx_q[i] <= '0;
         end
         wbits_q <= '0;
         m_data_q <= '0;  m_valid_q <= 1'b0;  m_last_q <= 1'b0;
         done_o <= 1'b0;
      end else begin
         done_o <= 1'b0;

         // ---- start: latch the job, issue the parameter descriptor ----
         if (start) begin
            run_q      <= 1'b1;
            width_q    <= cfg_width_i;
            height_q   <= cfg_height_i;
            wout_q     <= cfg_wout_i;
            hout_q     <= cfg_hout_i;
            cin_q      <= c_cin;
            kh_q       <= c_kh;
            kw_q       <= c_kw;
            s_q        <= c_s;
            z_q        <= c_z;
            pt_q       <= cfg_pad_t_i;
            pl_q       <= cfg_pad_l_i;
            sgn_q      <= cfg_sgn_i;
            cout_q     <= c_cout;
            rowtaps_q  <= c_rowtaps;
            gpr_q      <= c_gpr;
            tg_q       <= c_tg;
            np_last_q  <= PW'((32'(c_cout) + M - 1) / M - 1);
            rb_q       <= 14'(cfg_width_i) * 14'(c_cin);
            span_q     <= 5'(c_z - 3'd1) * 5'(c_s) + 5'(c_kh);
            zs_q       <= 5'(c_z) * 5'(c_s);
            x_words_q  <= 24'((c_bytes + 36'd7) >> 3);
            x_base_q   <= x_addr_i;
            pt_words_q <= 8'(c_ptw);
            pw_words_q <= c_pww;
            p_total_q  <= 14'(c_ptw) + c_pww;
            dp_addr_q  <= p_addr_i;
            dp_len_q   <= 20'((14'(c_ptw) + c_pww)) << 3;
            dp_valid_q <= 1'b1;
            xr_q       <= '0;
            pleft_q <= '0;  pthr_q <= 1'b1;  pc_q <= '0;  ptg_q <= '0;  pn_q <= '0;  p_done_q <= 1'b0;
            xn_q <= '0;
            oy_q <= '0;  ox_q <= '0;  p_q <= '0;  qy_q <= '0;  qx_q <= '0;  ky_q <= '0;  g_q <= '0;
            r0_q <= -18'(cfg_pad_t_i);
            c0_q <= -18'(cfg_pad_l_i);
            f_done_q <= 1'b0;
            s1_valid_q <= 1'b0;  s2_valid_q <= 1'b0;  wbits_q <= '0;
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
            pword_q <= s_data_i;
            pleft_q <= pthr_q ? 4'd2 : 4'd8;
            pn_q    <= pn_q + 14'd1;
         end else if (pleft_q != 0) begin
            pleft_q <= pleft_q - 4'd1;
            if (pthr_q) begin
               pword_q <= pword_q >> 32;
               if (pc_q == 9'(2 * pt_words_q) - 9'd1) begin
                  pthr_q  <= 1'b0;             // rest of the word: padding
                  pleft_q <= '0;
                  pc_q    <= '0;
                  ptg_q   <= '0;
               end else begin
                  pc_q <= pc_q + 9'd1;
               end
            end else begin
               pword_q <= pword_q >> 8;
               if (ptg_q == tg_q - 5'd1) begin
                  ptg_q <= '0;
                  pc_q  <= pc_q + 9'd1;
               end else begin
                  ptg_q <= ptg_q + 5'd1;
               end
            end
         end
         if (run_q && !p_done_q && pn_q == p_total_q && pleft_q == 0 && !(s_valid_i && s_ready_o))
           p_done_q <= 1'b1;

         // ---- image loader ----
         if (sx_valid_i && sx_ready_o) xn_q <= xn_q + 24'd1;

         // ---- S0: issue ----
         if (en) begin
            s1_valid_q <= go;
            if (go) begin
               s1_first_tg_q <= (ky_q == 0) && (g_q == 0);
               s1_last_tg_q  <= ky_last && g_last;
               s1_first_q_q  <= (qy_q == 0) && (qx_q == 0);
               s1_last_q_q   <= qy_last && qx_last;
               // output word complete after this pass
               s1_wend_q     <= p_last || ((32'(p_q) * M + M) % 64 == 0);
               s1_last_q     <= p_last && ox_last && oy_last;
               s1_p_q        <= p_q;
               s1_a0_q       <= a[2:0];
               s1_mask_q     <= tmask;
               // next position
               if (!g_last) g_q <= g_q + 3'd1;
               else begin
                  g_q <= '0;
                  if (!ky_last) ky_q <= ky_q + 3'd1;
                  else begin
                     ky_q <= '0;
                     if (!qx_last) qx_q <= qx_q + 3'd1;
                     else begin
                        qx_q <= '0;
                        if (!qy_last) qy_q <= qy_q + 3'd1;
                        else begin
                           qy_q <= '0;
                           if (!p_last) p_q <= p_q + 1'b1;
                           else begin
                              p_q <= '0;
                              if (!ox_last) begin
                                 ox_q <= ox_q + 12'd1;
                                 c0_q <= c0_q + 18'(zs_q);
                              end else begin
                                 ox_q <= '0;
                                 c0_q <= -18'(pl_q);
                                 if (!oy_last) begin
                                    oy_q <= oy_q + 12'd1;
                                    r0_q <= r0_q + 18'(zs_q);
                                 end else begin
                                    f_done_q <= 1'b1;
                                 end
                              end
                           end
                        end
                     end
                  end
               end
            end
         end

         // ---- S1 ----
         if (en) begin
            s2_valid_q <= s1_valid_q;
            if (s1_valid_q) begin
               s2_first_tg_q <= s1_first_tg_q;
               s2_last_tg_q  <= s1_last_tg_q;
               s2_first_q_q  <= s1_first_q_q;
               s2_last_q_q   <= s1_last_q_q;
               s2_wend_q     <= s1_wend_q;
               s2_last_q     <= s1_last_q;
               s2_p_q        <= s1_p_q;
               for (int i = 0; i < M; i++) begin
                  s2_sum_q[i] <= sum8[i];
                  s2_thr_q[i] <= tl_rdata[i];
               end
            end
         end

         // ---- S2 and output word ----
         if (m_take) m_valid_q <= 1'b0;
         if (en && s2_valid_q) begin
            for (int i = 0; i < M; i++) begin
               acc_q[i] <= acc_n[i];
               if (s2_last_tg_q) mx_q[i] <= mx_n[i];
            end
            if (s2_last_tg_q && s2_last_q_q) begin
               if (s2_wend_q) begin
                  m_data_q  <= wbits_n;
                  m_valid_q <= 1'b1;
                  m_last_q  <= s2_last_q;
                  wbits_q   <= '0;
               end else begin
                  wbits_q <= wbits_n;
               end
            end
         end

         // ---- end of the job: the last word accepted ----
         if (run_q && m_take && m_last_q) begin
            run_q  <= 1'b0;
            done_o <= 1'b1;
         end
      end
   end

`ifndef SYNTHESIS
   // the configuration of a started job must be within the limits
   always @(posedge clk_i)
     if (rst_ni && start) begin
        assert (cfg_width_i >= 1 && cfg_height_i >= 1 && cfg_wout_i >= 1 && cfg_hout_i >= 1 &&
                c_cin <= 4 && c_s <= 4 && c_z <= 4 && c_cout <= CO_MAX &&
                (32'(c_z - 1) * 32'(c_s) + 32'(c_kh)) * 32'(cfg_width_i) * 32'(c_cin) <= LB_BYTES - 8 &&
                ((32'(c_cout) + M - 1) / M) * c_tg <= PD)
        else $error("bnn_l1: job outside the limits: W %0d H %0d CIN %0d K %0dx%0d S %0d Z %0d out %0dx%0d COUT %0d",
                    cfg_width_i, cfg_height_i, c_cin, c_kh, c_kw, c_s, c_z, cfg_wout_i, cfg_hout_i, c_cout);
     end
`endif

endmodule
