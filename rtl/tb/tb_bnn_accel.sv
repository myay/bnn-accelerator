// ============================================================================
// Testbench: tb_bnn_accel
// Description:
//   Self-checking unit test of bnn_accel (bnn_core and both descriptor
//   generators in the fixed configuration of the IP, the max-pooling unit
//   bnn_pool and the first-layer unit bnn_l1), with a golden model.
//   P_FMAP percent of the layer jobs go through the output stage (feature
//   map; random pool window K, also 0, 1 and K >= D; higher thresholds, so
//   that the OR is not always 1). P_WIN percent of the layer jobs are binary
//   convolutions with the sliding-window unit: a random feature map (size,
//   words per pixel), kernel, stride, padding, pool order, skip padding
//   (doubled chunks and weights) or value padding, a random part of the
//   output pixels; the golden model builds the input stream the core must
//   see from the feature map. P_L1 percent of the jobs are
//   first-layer jobs (mode 1, random size, channels, pooling, weights,
//   thresholds and image), the others layer jobs of the core, in random
//   order (the job kind switches between jobs).
//   Every job draws a random layer (C chunks per neuron, G neuron groups,
//   D input columns, within the limits of one job), random weights, inputs
//   and thresholds, and stores them ONCE in a memory model in the layout of
//   the IP: the weight block at W_BASE, the inputs (chunk-major) at X_BASE.
//   Two read-DMA models take the descriptors of the generators and stream
//   the addressed words, with random gaps (P_VALID) and random descriptor
//   back-pressure (P_DESC). The output is checked bit by bit (including the
//   padding bits and m_last) under random back-pressure (P_READY); done_o
//   and busy_o are checked at the end of every job. First-layer jobs: an
//   image word must be accepted within 20 cycles (no blocked read DMA).
//
//   Parameters (Verilator -G...): M, N, JOBS, MAXC, MAXG, MAXD, P_VALID,
//   P_READY, P_DESC, P_L1, P_FMAP, P_WIN (percent), L1_MAXH (image height)
// ============================================================================

`timescale 1ns/1ps

module tb_bnn_accel #(
   parameter int unsigned M       = 16,
   parameter int unsigned N       = 128,
   parameter int unsigned JOBS    = 50,
   parameter int unsigned MAXC    = 8,
   parameter int unsigned MAXG    = 4,
   parameter int unsigned MAXD    = 64,
   parameter int unsigned P_VALID = 80,
   parameter int unsigned P_READY = 70,
   parameter int unsigned P_DESC  = 70,
   parameter int unsigned P_L1    = 30,
   parameter int unsigned P_FMAP  = 40,
   parameter int unsigned P_WIN   = 40,
   parameter int unsigned L1_MAXH = 40
);

   // limits of one job (bnn_accel: R = 64, XB_DEPTH = 256)
   localparam int unsigned R        = 64;
   localparam int unsigned XB_DEPTH = 256;
   localparam int unsigned WPC      = N / 64;                 // words per chunk
   localparam int unsigned TC       = (16 * M + N - 1) / N;   // threshold chunks per group
   localparam bit [31:0]   W_BASE   = 32'h1000_0000;
   localparam bit [31:0]   X_BASE   = 32'h2000_0000;
   localparam int unsigned L1_LB    = 8192;                    // bnn_accel: line buffer
   localparam int unsigned L1_PB    = 4096;                    // bnn_accel: weight RAM

   logic clk = 0, rst_n = 0;
   always #5 clk = ~clk;

   logic        start;
   logic [15:0] cfg_c, cfg_g, cfg_d;
   logic [31:0] w_addr, x_addr;
   logic [31:0] dw_addr, dx_addr;
   logic [19:0] dw_len, dx_len;
   logic        dw_valid, dw_ready, dx_valid, dx_ready;
   logic [63:0] s_data;  logic s_valid, s_ready;
   logic [63:0] sx_data; logic sx_valid, sx_ready;
   logic [63:0] m_data;  logic m_valid, m_ready, m_last;
   logic        busy, done;
   logic        cfg_mode, cfg_fmap, cfg_win, cfg_dbl, cfg_padv;
   logic [6:0]  cfg_pk;
   logic [11:0] cfg_ww, cfg_wh, cfg_wwo, cfg_woy, cfg_wox;
   logic [4:0]  cfg_wcg;
   logic [2:0]  cfg_wkh, cfg_wkw, cfg_wst, cfg_wpt, cfg_wpl, cfg_wz;
   logic [11:0] cfg_w, cfg_h, cfg_wo, cfg_ho;
   logic [2:0]  cfg_cin, cfg_kh, cfg_kw, cfg_st, cfg_pt, cfg_pl, cfg_lz;
   logic        cfg_sgn;
   logic [8:0]  cfg_co;

   bnn_accel #(.M(M), .N(N)) dut (
      .clk_i (clk), .rst_ni (rst_n),
      .start_i (start), .cfg_mode_i (cfg_mode), .cfg_fmap_i (cfg_fmap), .cfg_pool_k_i (cfg_pk),
      .cfg_win_i (cfg_win), .cfg_dbl_i (cfg_dbl), .cfg_padv_i (cfg_padv),
      .cfg_win_width_i (cfg_ww), .cfg_win_height_i (cfg_wh), .cfg_win_cg_i (cfg_wcg),
      .cfg_win_kh_i (cfg_wkh), .cfg_win_kw_i (cfg_wkw), .cfg_win_stride_i (cfg_wst),
      .cfg_win_pad_t_i (cfg_wpt), .cfg_win_pad_l_i (cfg_wpl), .cfg_win_pool_i (cfg_wz),
      .cfg_win_wout_i (cfg_wwo), .cfg_win_oy0_i (cfg_woy), .cfg_win_ox0_i (cfg_wox),
      .cfg_l1_width_i (cfg_w), .cfg_l1_height_i (cfg_h), .cfg_l1_cin_i (cfg_cin),
      .cfg_l1_sgn_i (cfg_sgn), .cfg_l1_kh_i (cfg_kh), .cfg_l1_kw_i (cfg_kw), .cfg_l1_stride_i (cfg_st),
      .cfg_l1_pad_t_i (cfg_pt), .cfg_l1_pad_l_i (cfg_pl), .cfg_l1_pool_i (cfg_lz),
      .cfg_l1_wout_i (cfg_wo), .cfg_l1_hout_i (cfg_ho), .cfg_l1_cout_i (cfg_co),
      .cfg_chunks_i (cfg_c), .cfg_groups_i (cfg_g), .cfg_cols_i (cfg_d),
      .w_addr_i (w_addr), .x_addr_i (x_addr),
      .desc_w_addr_o (dw_addr), .desc_w_len_o (dw_len), .desc_w_valid_o (dw_valid), .desc_w_ready_i (dw_ready),
      .desc_x_addr_o (dx_addr), .desc_x_len_o (dx_len), .desc_x_valid_o (dx_valid), .desc_x_ready_i (dx_ready),
      .s_data_i (s_data), .s_valid_i (s_valid), .s_ready_o (s_ready),
      .sx_data_i (sx_data), .sx_valid_i (sx_valid), .sx_ready_o (sx_ready),
      .m_data_o (m_data), .m_valid_o (m_valid), .m_ready_i (m_ready), .m_last_o (m_last),
      .busy_o (busy), .desc_busy_o (), .done_o (done)
   );

   // ------------------------------------------------------------------------
   // Job data and memory
   // ------------------------------------------------------------------------
   typedef logic [N-1:0] chunk_t;

   chunk_t      w [][];              // w[neuron][chunk]
   chunk_t      x [][];              // x[column][chunk]
   int          t [];                // threshold per neuron (on the popcount)
   logic [63:0] mem [bit [31:0]];    // memory model, 64-bit words
   bit          exp_bits [$];
   int          errors = 0, checked_bits = 0, done_pulses = 0;
   longint      cycles_busy = 0;

   function automatic chunk_t rand_chunk();
      chunk_t v;
      for (int i = 0; i < N; i += 32) v[i +: 32] = $urandom;
      return v;
   endfunction

   // weight chunk of chunk c of the job (skip padding: every chunk twice)
   bit wdbl = 0;
   function automatic bit golden(int a, int d, int C);
      int cnt = 0;
      for (int c = 0; c < C; c++) cnt += $countones(~(w[a][wdbl ? c / 2 : c] ^ x[d][c]));
      return cnt > t[a];
   endfunction

   // binary convolution with the sliding-window unit (see bnn_win.sv)
   typedef struct {
      int W, H, CG, KH, KW, S, PT, PL, Z, WO, OY0, OX0;
      bit DBL, PADV;
   } win_cfg_t;
   win_cfg_t wc;
   logic [63:0] fm [];                // feature map: word (y*W + x)*CG + cg

   // random convolution with C chunks per column and D columns (returned)
   task automatic rand_win(output int C, output int D);
      int P, CS, wo, ho, wpj, n, p0, ok;
      do begin
         wc.CG  = ($urandom % 6 == 0) ? 1 + $urandom % 16 : 1 + $urandom % 4;
         wc.KH  = ($urandom % 3 == 0) ? 1 + $urandom % 7 : 3;
         wc.KW  = ($urandom % 4 == 0) ? 1 + $urandom % 7 : wc.KH;
         wc.S   = ($urandom % 4 == 0) ? 1 + $urandom % 4 : 1;
         wc.Z   = ($urandom % 2 == 0) ? 1 + $urandom % 3 : 1;
         wc.PT  = ($urandom % 4 == 0) ? $urandom % 8 : wc.KH / 2;
         wc.PL  = ($urandom % 4 == 0) ? $urandom % 8 : wc.KW / 2;
         wc.W   = 1 + $urandom % 20;
         wc.H   = 1 + $urandom % 20;
         wc.DBL = $urandom % 2;
         wc.PADV = $urandom % 2;
         P  = wc.KH * wc.KW * wc.CG;
         CS = (P + WPC - 1) / WPC;
         C  = (wc.DBL ? 2 : 1) * CS;
         wo = ((wc.W + 2 * wc.PL - wc.KW) / wc.S + 1) / wc.Z;
         ho = ((wc.H + 2 * wc.PT - wc.KH) / wc.S + 1) / wc.Z;
         if (wc.W + 2 * wc.PL < wc.KW || wc.H + 2 * wc.PT < wc.KH) begin wo = 0; ho = 0; end
         wpj = ((R < XB_DEPTH / C) ? R : XB_DEPTH / C) / (wc.Z * wc.Z);
         ok = (C <= XB_DEPTH) && (wpj >= 1) && (wo >= 1) && (ho >= 1);
      end while (!ok);
      wc.WO = wo;
      // a random part of the output pixels (up to a full job)
      n  = 1 + $urandom % ((wpj < wo * ho) ? wpj : wo * ho);
      if ($urandom % 3 == 0) n = (wpj < wo * ho) ? wpj : wo * ho;
      p0 = $urandom % (wo * ho - n + 1);
      wc.OY0 = p0 / wo;  wc.OX0 = p0 % wo;
      D = n * wc.Z * wc.Z;
   endtask

   // the input chunks the core sees: x[d][c] from the feature map
   task automatic win_inputs(int C, int D);
      int P = wc.KH * wc.KW * wc.CG;
      fm = new[wc.W * wc.H * wc.CG];
      foreach (fm[k]) fm[k] = ($urandom % 5 == 0) ? {64{1'($urandom)}} : {$urandom, $urandom};
      for (int k = 0; k < wc.W * wc.H * wc.CG; k++) mem[X_BASE + 8*k] = fm[k];
      for (int d = 0; d < D; d++) begin
         int win = d / (wc.Z * wc.Z), q = d % (wc.Z * wc.Z);
         int p   = wc.OY0 * wc.WO + wc.OX0 + win;
         int cy  = (p / wc.WO) * wc.Z + q / wc.Z, cx = (p % wc.WO) * wc.Z + q % wc.Z;
         int iy0 = cy * wc.S - wc.PT, ix0 = cx * wc.S - wc.PL;
         for (int c = 0; c < C; c++) begin
            int co = wc.DBL ? c / 2 : c;
            bit cp = wc.DBL && (c % 2 == 1);
            for (int j = 0; j < WPC; j++) begin
               int pw = co * WPC + j;
               logic [63:0] v;
               if (pw >= P) v = '0;
               else begin
                  int t = pw / wc.CG, cg = pw % wc.CG;
                  int iy = iy0 + t / wc.KW, ix = ix0 + t % wc.KW;
                  if (iy >= 0 && iy < wc.H && ix >= 0 && ix < wc.W) v = fm[(iy * wc.W + ix) * wc.CG + cg];
                  else v = {64{wc.DBL ? cp : wc.PADV}};
               end
               x[d][c][j*64 +: 64] = v;
            end
         end
      end
   endtask

   // one chunk into memory at addr (N/64 words, lowest bits first)
   task automatic store_chunk(bit [31:0] addr, chunk_t c);
      for (int j = 0; j < WPC; j++) mem[addr + 8*j] = c[j*64 +: 64];
   endtask

   // layout of the IP (see bnn_desc_gen):
   //   weight block, group g at W_BASE + g*GB, GB = (TC + C*M) chunks:
   //     [TC threshold chunks][for c: for i: W[g*M+i][c]]
   //   inputs at X_BASE: for c: for d: X[d][c]
   //   window unit (win): the feature map at X_BASE (win_inputs), skip
   //   padding: C/2 chunks per neuron in the weight block
   //   fmap (output stage, K > 0; K = 1 for 0): output pixel q = OR of
   //   columns q*K .. min(q*K+K-1, D-1), the G*M channels of a pixel in
   //   ceil(G*M/64) words
   task automatic build_job(int C, int G, int D, bit fmap, int K, bit win);
      int A = G * M, CW;
      int sd = int'($sqrt(real'(C * N)) / 2.0);       // spread of the popcount
      int bias = (fmap && K != 1) ? $urandom % (3 * sd + 1) : 0;  // pool: fewer ones before the OR
      bit [31:0] a_ptr = W_BASE;
      wdbl = win && wc.DBL;
      CW = wdbl ? C / 2 : C;                          // chunks per neuron in the block
      w = new[A];  x = new[D];  t = new[A];
      foreach (w[a]) begin
         w[a] = new[CW];
         foreach (w[a][c]) w[a][c] = rand_chunk();
         t[a] = (C * N / 2) - 8 + ($urandom % 17) + bias;   // near the mean: both outcomes
      end
      mem.delete();  exp_bits.delete();
      foreach (x[d]) begin
         x[d] = new[C];
         foreach (x[d][c]) x[d][c] = rand_chunk();
      end
      if (win) win_inputs(C, D);
      for (int g = 0; g < G; g++) begin
         for (int k = 0; k < TC; k++) begin           // thresholds, N/16 per chunk
            chunk_t c = '0;
            for (int j = 0; j < N / 16; j++)
              if (k * (N / 16) + j < M) c[j*16 +: 16] = 16'(t[g*M + k * (N / 16) + j]);
            store_chunk(a_ptr, c);  a_ptr += N / 8;
         end
         for (int c = 0; c < CW; c++)
           for (int i = 0; i < M; i++) begin store_chunk(a_ptr, w[g*M+i][c]);  a_ptr += N / 8; end
      end
      if (!win)
        for (int c = 0; c < C; c++)
          for (int d = 0; d < D; d++) store_chunk(X_BASE + (c * D + d) * (N / 8), x[d][c]);
      // expected output: core order (WS) for g: for d: M bits; feature map:
      // for q: for channel a < G*M (padded to 64 per pixel)
      if (K == 0) K = 1;
      if (!fmap) begin
         for (int g = 0; g < G; g++)
           for (int d = 0; d < D; d++)
             for (int i = 0; i < M; i++) exp_bits.push_back(golden(g*M+i, d, C));
      end else begin
         for (int q = 0; q * K < D; q++)
           for (int a = 0; a < 64 * ((A + 63) / 64); a++) begin
              bit v = 0;
              if (a < A)
                for (int d = q * K; d < q * K + K && d < D; d++) v |= golden(a, d, C);
              exp_bits.push_back(v);
           end
      end
   endtask

   // first-layer job (bnn_l1, see bnn_l1.sv): parameters at W_BASE
   // (thresholds {inv, T[23:0]}, two channels per word, then the weight
   // bytes of all channels), image at X_BASE (bytes (y*W+x)*CIN+ch), expected
   // output: CG = ceil(COUT/64) words per output pixel, bit c%64 of word c/64
   typedef struct {
      int W, H, CIN, KH, KW, S, PT, PL, Z, WO, HO, COUT;
      bit SGN;
   } l1_cfg_t;
   l1_cfg_t l1c;

   // random first-layer job within the limits of the unit (and a bounded
   // simulation time)
   function automatic l1_cfg_t rand_l1_cfg();
      l1_cfg_t cf;
      int span, gpr, wmax, outw, outh;
      cf.CIN = 1 + $urandom % 4;
      cf.KH  = 1 + $urandom % 7;
      cf.KW  = 1 + $urandom % 7;
      cf.S   = 1 + (($urandom % 3 == 0) ? $urandom % 4 : 0);
      cf.Z   = 1 + (($urandom % 2 == 0) ? $urandom % 4 : 0);
      cf.PT  = ($urandom % 3 == 0) ? $urandom % 8 : cf.KH / 2;
      cf.PL  = ($urandom % 3 == 0) ? $urandom % 8 : cf.KW / 2;
      cf.SGN = $urandom % 2;
      span   = (cf.Z - 1) * cf.S + cf.KH;
      wmax   = (L1_LB - 8) / (span * cf.CIN);
      if (wmax > 4095) wmax = 4095;                              // 12-bit width
      cf.W   = 1 + $urandom % ((wmax < 40) ? wmax : 40);
      if ($urandom % 8 == 0) cf.W = wmax;                        // full line buffer
      cf.H   = 1 + $urandom % L1_MAXH;
      if (cf.W > 64) cf.H = 1 + $urandom % 4;                    // (simulation time)
      // output size as for "same"-style padding, sometimes other sizes
      outw = ((cf.W + 2 * cf.PL - cf.KW) / cf.S + 1) / cf.Z;
      outh = ((cf.H + 2 * cf.PT - cf.KH) / cf.S + 1) / cf.Z;
      cf.WO = (outw < 1 || $urandom % 6 == 0) ? 1 + $urandom % (outw < 1 ? 3 : outw + 1) : outw;
      cf.HO = (outh < 1 || $urandom % 6 == 0) ? 1 + $urandom % (outh < 1 ? 3 : outh + 1) : outh;
      if (cf.WO > 4095) cf.WO = 4095;                            // 12-bit fields
      if (cf.HO > 4095) cf.HO = 4095;
      gpr = (cf.KW * cf.CIN + 7) / 8;
      cf.COUT = 1 + $urandom % 256;
      if ($urandom % 4 == 0) cf.COUT = 64 * (1 + $urandom % 4);
      while (((cf.COUT + M - 1) / M) * cf.KH * gpr > L1_PB / M) cf.COUT--;   // weight RAM
      // (simulation time) about 200k cycles at most
      while (cf.COUT > 1 && longint'(cf.WO) * cf.HO * cf.Z * cf.Z * ((cf.COUT + M - 1) / M) * cf.KH * gpr > 200000)
        cf.COUT = cf.COUT / 2;
      while (longint'(cf.WO) * cf.HO * cf.Z * cf.Z * cf.KH * gpr > 200000 && cf.HO > 1) cf.HO--;
      return cf;
   endfunction

   task automatic build_l1_job(l1_cfg_t cf);
      int          gpr = (cf.KW * cf.CIN + 7) / 8, tg = cf.KH * gpr, cg = (cf.COUT + 63) / 64;
      int          npix = cf.W * cf.H * cf.CIN;
      int          sparse = $urandom % 4;          // 0: many zero pixels
      byte unsigned img [];
      bit [7:0]    wb [][];                         // wb[c][ky*gpr+g]
      int          tl [], best [][];                // threshold, best[c][pixel]
      bit          inv [];
      bit [31:0]   pbytes [$];
      img = new[npix];  wb = new[cf.COUT];  tl = new[cf.COUT];  inv = new[cf.COUT];
      best = new[cf.COUT];
      foreach (img[p]) img[p] = (sparse == 0 && ($urandom % 3) != 0) ? 0 : 8'($urandom);
      if (sparse == 1) foreach (img[p]) img[p] = cf.SGN ? 8'h80 : 8'hFF;   // extreme pixels
      for (int c = 0; c < cf.COUT; c++) begin
         wb[c] = new[tg];
         foreach (wb[c][k]) wb[c][k] = 8'($urandom);
         if ($urandom % 8 == 0) foreach (wb[c][k]) wb[c][k] = ($urandom % 2) ? 8'hFF : 8'h00;
         best[c] = new[cf.WO * cf.HO];
      end
      // golden sums: max over the pool window of the conv sums
      for (int oy = 0; oy < cf.HO; oy++)
        for (int ox = 0; ox < cf.WO; ox++)
          for (int c = 0; c < cf.COUT; c++) begin
             int bv = -(1 << 30);
             for (int qy = 0; qy < cf.Z; qy++)
               for (int qx = 0; qx < cf.Z; qx++) begin
                  int sum = 0;
                  for (int ky = 0; ky < cf.KH; ky++)
                    for (int t = 0; t < cf.KW * cf.CIN; t++) begin
                       int kx = t / cf.CIN, ch = t % cf.CIN;
                       int iy = (oy * cf.Z + qy) * cf.S + ky - cf.PT;
                       int ix = (ox * cf.Z + qx) * cf.S + kx - cf.PL;
                       if (iy >= 0 && iy < cf.H && ix >= 0 && ix < cf.W) begin
                          int pv = cf.SGN ? int'($signed(img[(iy * cf.W + ix) * cf.CIN + ch]))
                                          : int'(img[(iy * cf.W + ix) * cf.CIN + ch]);
                          sum += wb[c][ky * gpr + t / 8][t % 8] ? pv : -pv;
                       end
                    end
                  if (sum > bv) bv = sum;
               end
             best[c][oy * cf.WO + ox] = bv;
          end
      // thresholds near a value that occurs (both outcomes), some extremes
      for (int c = 0; c < cf.COUT; c++) begin
         tl[c]  = best[c][$urandom % (cf.WO * cf.HO)] + int'($urandom % 3) - 1;
         inv[c] = ($urandom % 4 == 0);
         case ($urandom % 16)
           0: tl[c] = (1 << 23) - 1;
           1: tl[c] = -(1 << 23);
           2: tl[c] = int'($urandom % 2001) - 1000;
           default: ;
         endcase
      end
      mem.delete();  exp_bits.delete();
      // parameters: thresholds, then weight bytes
      for (int c = 0; c < 2 * ((cf.COUT + 1) / 2); c++)
        pbytes.push_back((c < cf.COUT) ? {inv[c], 7'($urandom), 24'(tl[c])} : $urandom);
      for (int j = 0; j < pbytes.size() / 2; j++) mem[W_BASE + 8*j] = {pbytes[2*j+1], pbytes[2*j]};
      begin
         int nb = cf.COUT * tg, w0 = pbytes.size() / 2;
         for (int j = 0; j < (nb + 7) / 8; j++) begin
            logic [63:0] v;
            for (int b = 0; b < 8; b++) begin
               int k = 8*j + b;
               v[8*b +: 8] = (k < nb) ? wb[k / tg][k % tg] : 8'($urandom);   // tail: ignored
            end
            mem[W_BASE + 8*(w0 + j)] = v;
         end
      end
      // unused tap bits must not matter: they were random already
      for (int j = 0; j < (npix + 7) / 8; j++) begin
         logic [63:0] v = '0;
         for (int b = 0; b < 8; b++)
           v[8*b +: 8] = (8*j + b < npix) ? img[8*j + b] : 8'($urandom);   // tail: ignored
         mem[X_BASE + 8*j] = v;
      end
      for (int pix = 0; pix < cf.WO * cf.HO; pix++)
        for (int b = 0; b < 64 * cg; b++)
          exp_bits.push_back(b < cf.COUT && (inv[b] ^ (best[b][pix] > tl[b])));
   endtask

   // ------------------------------------------------------------------------
   // Read-DMA models: descriptor queue -> word stream from memory
   // ------------------------------------------------------------------------
   typedef struct { bit [31:0] addr; int unsigned len; } desc_t;
   desc_t dq_w [$], dq_x [$];
   int    rd_errors_w = 0, rd_errors_x = 0;

   always @(posedge clk) begin
      dw_ready <= ($urandom % 100) < P_DESC;
      dx_ready <= ($urandom % 100) < P_DESC;
      if (rst_n && dw_valid && dw_ready) dq_w.push_back('{dw_addr, dw_len});
      if (rst_n && dx_valid && dx_ready) dq_x.push_back('{dx_addr, dx_len});
   end

   // a word of the memory; a read of an address that was never written is
   // an error of the generator (outside the job data)
   function automatic logic [63:0] rd(bit [31:0] a, ref int err);
      if (!mem.exists(a)) begin
         err++;
         if (err <= 5) $display("ERROR: read of unwritten address 0x%08h", a);
         return 'x;
      end
      return mem[a];
   endfunction

   initial begin : dma_w
      s_valid = 0;  s_data = '0;
      forever begin
         @(negedge clk);
         if (dq_w.size() > 0) begin
            desc_t ds;
            ds = dq_w.pop_front();   // (an initializer in the declaration runs only once)
            for (int k = 0; k < ds.len / 8; k++) begin
               while (($urandom % 100) >= P_VALID) @(negedge clk);
               s_valid = 1;  s_data = rd(ds.addr + 8*k, rd_errors_w);
               do @(posedge clk); while (!s_ready);
               @(negedge clk);
               s_valid = 0;
            end
         end
      end
   end

   initial begin : dma_x
      sx_valid = 0;  sx_data = '0;
      forever begin
         @(negedge clk);
         if (dq_x.size() > 0) begin
            desc_t ds;
            ds = dq_x.pop_front();   // (an initializer in the declaration runs only once)
            for (int k = 0; k < ds.len / 8; k++) begin
               while (($urandom % 100) >= P_VALID) @(negedge clk);
               sx_valid = 1;  sx_data = rd(ds.addr + 8*k, rd_errors_x);
               do @(posedge clk); while (!sx_ready);
               @(negedge clk);
               sx_valid = 0;
            end
         end
      end
   end

   // ------------------------------------------------------------------------
   // Output checker
   // ------------------------------------------------------------------------
   int out_bit_idx;
   bit job_done_seen;

   always @(posedge clk) begin
      if (rst_n && m_valid && m_ready) begin
         for (int b = 0; b < 64; b++) begin
            if (out_bit_idx < exp_bits.size()) begin
               if (m_data[b] !== exp_bits[out_bit_idx]) begin
                  errors++;
                  if (errors <= 10)
                    $display("ERROR: output bit %0d: got %b, expected %b", out_bit_idx, m_data[b], exp_bits[out_bit_idx]);
               end
               checked_bits++;
            end else if (m_data[b] !== 1'b0) begin
               errors++;
               if (errors <= 10) $display("ERROR: padding bit %0d is not 0", out_bit_idx);
            end
            out_bit_idx++;
         end
         if (m_last !== (out_bit_idx >= exp_bits.size())) begin
            errors++;
            if (errors <= 10) $display("ERROR: m_last=%b at output bit %0d of %0d", m_last, out_bit_idx, exp_bits.size());
         end
         if (m_last) job_done_seen = 1;
      end
      if (rst_n && done) done_pulses++;
   end

   always @(posedge clk) m_ready <= ($urandom % 100) < P_READY;

   // first-layer job: the unit requests only image words it can take, so a
   // word of the image stream is accepted within a few cycles even while the
   // output is blocked (otherwise the read DMA would hold its SRAM, and a
   // result in the same SRAM would deadlock the job)
   int  sx_wait = 0;
   bit  l1_job = 0;
   always @(posedge clk) begin
      sx_wait <= (rst_n && l1_job && sx_valid && !sx_ready) ? sx_wait + 1 : 0;
      if (sx_wait == 20) begin
         errors++;
         $display("ERROR: first-layer job: image word not accepted for 20 cycles (read DMA blocked)");
      end
   end
   always @(posedge clk) if (busy) cycles_busy++;
   longint cycles_all = 0;
   always @(posedge clk) cycles_all++;

   initial begin
      int C, G, D;
      int l1_jobs = 0, fmap_jobs = 0, win_jobs = 0, K, err_job;
      longint t_start;
      bit l1, c_fmap, c_win;
      start = 0;  cfg_c = 1;  cfg_g = 1;  cfg_d = 1;
      cfg_mode = 0;  cfg_fmap = 0;  cfg_pk = 0;  cfg_win = 0;  cfg_dbl = 0;  cfg_padv = 0;
      cfg_ww = 1;  cfg_wh = 1;  cfg_wwo = 1;  cfg_woy = 0;  cfg_wox = 0;  cfg_wcg = 1;
      cfg_wkh = 1;  cfg_wkw = 1;  cfg_wst = 1;  cfg_wpt = 0;  cfg_wpl = 0;  cfg_wz = 1;
      c_fmap = 0;  c_win = 0;
      cfg_w = 1;  cfg_h = 1;  cfg_wo = 1;  cfg_ho = 1;  cfg_cin = 1;  cfg_sgn = 0;  cfg_kh = 1;  cfg_kw = 1;
      cfg_st = 1;  cfg_pt = 0;  cfg_pl = 0;  cfg_lz = 1;  cfg_co = 1;
      w_addr = W_BASE;  x_addr = X_BASE;
      repeat (5) @(posedge clk);
      rst_n = 1;
      for (int job = 0; job < JOBS; job++) begin
         C = 1 + $urandom % MAXC;
         G = 1 + $urandom % MAXG;
         D = 1 + $urandom % ((MAXD < R) ? MAXD : R);
         while (C * D > XB_DEPTH) D--;                       // inputs fit into the buffer
         if (job == 0) begin C = 1; G = 1; D = 1; end           // smallest job
         if (job == 1) begin C = MAXC; G = 1; D = XB_DEPTH / MAXC; if (D > R) D = R; end  // full buffer
         l1 = (job >= 2) && (($urandom % 100) < P_L1);
         if ((job == 2 || job == 3) && P_L1 > 0) l1 = 1;
         if (l1) begin
            l1c = rand_l1_cfg();
            if (job == 2) l1c = '{W: 28, H: 28, CIN: 1, KH: 3, KW: 3, S: 1, PT: 1, PL: 1, Z: 2,
                                  WO: 14, HO: 14, COUT: 64, SGN: 0};              // Fashion-MNIST
            if (job == 3) l1c = '{W: 32, H: 32, CIN: 3, KH: 3, KW: 3, S: 1, PT: 1, PL: 1, Z: 1,
                                  WO: 32, HO: 32, COUT: (M < 4) ? 16 : 128, SGN: 0};  // VGG7 (CIFAR-10)
            build_l1_job(l1c);
            l1_jobs++;
            C = l1c.W;  G = l1c.H;  D = l1c.COUT;     // (for the messages)
         end else begin
            // convolution with the window unit: the output stage pools
            // the Z*Z pixels of every window (mostly)
            c_win  = (job >= 4) && (($urandom % 100) < P_WIN);
            c_fmap = (job >= 4) && (($urandom % 100) < P_FMAP);
            if (c_win) begin
               rand_win(C, D);
               c_fmap = c_fmap || ($urandom % 2);
               K = ($urandom % 4 == 0) ? 1 : wc.Z * wc.Z;
            end else begin
               // pooling: the window of z x z pools (K = z*z), 0 and 1, the
               // whole job (K >= D) and any other length
               case ($urandom % 6)
                 0:       K = 4;
                 1:       K = 9;
                 2:       K = $urandom % 2;
                 3:       K = D + $urandom % (128 - D);
                 default: K = 1 + $urandom % D;
               endcase
               if (K > 127) K = 127;
            end
            if (c_fmap && G * D * M > 32768) G = 32768 / (D * M);     // output stage buffer
            if (c_fmap) fmap_jobs++;
            if (c_win)  win_jobs++;
            build_job(C, G, D, c_fmap, K, c_win);
         end
         @(negedge clk);
         cfg_c = 16'(C);  cfg_g = 16'(G);  cfg_d = 16'(D);
         l1_job = l1;
         cfg_mode = l1;
         cfg_fmap = l1 ? 1'($urandom) : c_fmap;         // layer-job options: not used by the
         cfg_win  = l1 ? 1'($urandom) : c_win;          // first-layer unit
         cfg_pk = l1 ? 7'($urandom) : 7'(K);
         if (!l1 && c_win) begin
            cfg_ww = 12'(wc.W);  cfg_wh = 12'(wc.H);  cfg_wcg = 5'(wc.CG);  cfg_wkh = 3'(wc.KH);
            cfg_wkw = 3'(wc.KW);  cfg_wst = 3'(wc.S);  cfg_wpt = 3'(wc.PT);  cfg_wpl = 3'(wc.PL);
            cfg_wz = 3'(wc.Z);  cfg_wwo = 12'(wc.WO);  cfg_woy = 12'(wc.OY0);  cfg_wox = 12'(wc.OX0);
            cfg_dbl = wc.DBL;  cfg_padv = wc.PADV;
         end
         if (l1) begin
            cfg_w = 12'(l1c.W);  cfg_h = 12'(l1c.H);  cfg_wo = 12'(l1c.WO);  cfg_ho = 12'(l1c.HO);
            cfg_cin = 3'(l1c.CIN);  cfg_sgn = l1c.SGN;  cfg_kh = 3'(l1c.KH);  cfg_kw = 3'(l1c.KW);
            cfg_st = 3'(l1c.S);  cfg_pt = 3'(l1c.PT);  cfg_pl = 3'(l1c.PL);  cfg_lz = 3'(l1c.Z);
            cfg_co = 9'(l1c.COUT);
         end
         out_bit_idx = 0;  job_done_seen = 0;  done_pulses = 0;  err_job = errors;
         start = 1;
         t_start = cycles_all;
         @(negedge clk);
         start = 0;
         cfg_mode = 1'($urandom);  cfg_fmap = 1'($urandom);     // latched at the start
         cfg_win = 1'($urandom);  cfg_dbl = 1'($urandom);  cfg_padv = 1'($urandom);  cfg_pk = 7'($urandom);
         cfg_ww = 12'($urandom);  cfg_wh = 12'($urandom);  cfg_wcg = 5'($urandom);  cfg_wkh = 3'($urandom);
         cfg_wkw = 3'($urandom);  cfg_wz = 3'($urandom);  cfg_woy = 12'($urandom);  cfg_wox = 12'($urandom);
         cfg_w = 12'($urandom);  cfg_h = 12'($urandom);  cfg_cin = 3'($urandom);  cfg_kh = 3'($urandom);
         cfg_kw = 3'($urandom);  cfg_lz = 3'($urandom);  cfg_co = 9'($urandom);  cfg_wo = 12'($urandom);
         fork
            begin wait (job_done_seen); end
            begin repeat (500000) @(posedge clk); $display("ERROR: job %0d (%s, %0d %0d %0d, fmap %0d win %0d K %0d) timeout", job, l1 ? "first layer: W H COUT" : "core: C G D", C, G, D, c_fmap, c_win, K); errors++; end
         join_any
         disable fork;
         if (job == 2 && l1)
           $display("first-layer job 28x28x1, 3x3, 64 channels, pool 2x2: %0d cycles (start to last output word)",
                    cycles_all - t_start);
         if (job == 3 && l1)
           $display("first-layer job 32x32x3, 3x3, 128 channels: %0d cycles (start to last output word)",
                    cycles_all - t_start);
         repeat (3) @(posedge clk);
         if (errors > err_job && !l1 && c_win)
           $display("       job %0d, window: C %0d G %0d D %0d map %0dx%0dx%0d K %0dx%0d S %0d P %0d,%0d Z %0d WO %0d at %0d,%0d dbl %0d padv %0d fmap %0d K %0d",
                    job, C, G, D, wc.W, wc.H, wc.CG, wc.KH, wc.KW, wc.S, wc.PT, wc.PL, wc.Z, wc.WO, wc.OY0, wc.OX0,
                    wc.DBL, wc.PADV, c_fmap, K);
         if (errors > err_job && l1)
           $display("       job %0d, first-layer: W %0d H %0d CIN %0d K %0dx%0d S %0d P %0d,%0d Z %0d out %0dx%0d COUT %0d SGN %0d",
                    job, l1c.W, l1c.H, l1c.CIN, l1c.KH, l1c.KW, l1c.S, l1c.PT, l1c.PL, l1c.Z, l1c.WO, l1c.HO, l1c.COUT, l1c.SGN);
         if (out_bit_idx < exp_bits.size()) begin
            errors++;
            $display("ERROR: job %0d: only %0d of %0d output bits", job, out_bit_idx, exp_bits.size());
            if (l1) $display("       first-layer job: W %0d H %0d CIN %0d K %0dx%0d S %0d P %0d,%0d Z %0d out %0dx%0d COUT %0d SGN %0d",
                             l1c.W, l1c.H, l1c.CIN, l1c.KH, l1c.KW, l1c.S, l1c.PT, l1c.PL, l1c.Z, l1c.WO, l1c.HO, l1c.COUT, l1c.SGN);
         end
         if (done_pulses != 1) begin
            errors++;
            $display("ERROR: job %0d (%s, %0d %0d %0d%s): %0d done pulses, expected 1", job,
                     l1 ? "first layer: W H COUT" : "core: C G D", C, G, D,
                     l1 ? $sformatf(", CIN %0d K %0dx%0d S %0d P %0d,%0d Z %0d out %0dx%0d", l1c.CIN, l1c.KH, l1c.KW, l1c.S, l1c.PT, l1c.PL, l1c.Z, l1c.WO, l1c.HO) : (!l1 && c_fmap) ? $sformatf(", fmap K=%0d win %0d", K, c_win) : "", done_pulses);
         end
         if (busy !== 1'b0) begin
            errors++;
            $display("ERROR: job %0d: busy still set after the end of the job", job);
         end
         if (dq_w.size() != 0 || dq_x.size() != 0) begin
            errors++;
            $display("ERROR: job %0d: descriptors left over (%0d weight, %0d input)", job, dq_w.size(), dq_x.size());
         end
      end
      errors += rd_errors_w + rd_errors_x;
      $display("bnn_accel M=%0d N=%0d: %0d jobs (%0d first-layer, %0d window, %0d feature map), %0d output bits checked, %0d busy cycles",
               M, N, JOBS, l1_jobs, win_jobs, fmap_jobs, checked_bits, cycles_busy);
      if (errors == 0) $display("PASS");
      else             $display("FAIL: %0d errors", errors);
      $finish;
   end

endmodule
