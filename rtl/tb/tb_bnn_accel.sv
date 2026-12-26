// ============================================================================
// Testbench: tb_bnn_accel
// Description:
//   Self-checking unit test of bnn_accel (bnn_core and both descriptor
//   generators in the fixed configuration of the IP, and the first-layer
//   unit bnn_l1), with a golden model. P_L1 percent of the jobs are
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
//   P_READY, P_DESC, P_L1 (percent), L1_MAXH (image height)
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
   parameter int unsigned L1_MAXH = 40
);

   // limits of one job (bnn_accel: R = 64, XB_DEPTH = 256)
   localparam int unsigned R        = 64;
   localparam int unsigned XB_DEPTH = 256;
   localparam int unsigned WPC      = N / 64;                 // words per chunk
   localparam int unsigned TC       = (16 * M + N - 1) / N;   // threshold chunks per group
   localparam bit [31:0]   W_BASE   = 32'h1000_0000;
   localparam bit [31:0]   X_BASE   = 32'h2000_0000;
   localparam int unsigned L1_W_MAX = 32;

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
   logic        cfg_mode, cfg_pool;
   logic [5:0]  cfg_w;
   logic [9:0]  cfg_h;
   logic [6:0]  cfg_ch;

   bnn_accel #(.M(M), .N(N)) dut (
      .clk_i (clk), .rst_ni (rst_n),
      .start_i (start), .cfg_mode_i (cfg_mode), .cfg_pool_i (cfg_pool),
      .cfg_l1_width_i (cfg_w), .cfg_l1_height_i (cfg_h), .cfg_l1_chan_i (cfg_ch),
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

   function automatic bit golden(int a, int d, int C);
      int cnt = 0;
      for (int c = 0; c < C; c++) cnt += $countones(~(w[a][c] ^ x[d][c]));
      return cnt > t[a];
   endfunction

   // one chunk into memory at addr (N/64 words, lowest bits first)
   task automatic store_chunk(bit [31:0] addr, chunk_t c);
      for (int j = 0; j < WPC; j++) mem[addr + 8*j] = c[j*64 +: 64];
   endtask

   // layout of the IP (see bnn_desc_gen):
   //   weight block, group g at W_BASE + g*GB, GB = (TC + C*M) chunks:
   //     [TC threshold chunks][for c: for i: W[g*M+i][c]]
   //   inputs at X_BASE: for c: for d: X[d][c]
   task automatic build_job(int C, int G, int D);
      int A = G * M;
      bit [31:0] a_ptr = W_BASE;
      w = new[A];  x = new[D];  t = new[A];
      foreach (w[a]) begin
         w[a] = new[C];
         foreach (w[a][c]) w[a][c] = rand_chunk();
         t[a] = (C * N / 2) - 8 + ($urandom % 17);   // near the mean: both outcomes
      end
      foreach (x[d]) begin
         x[d] = new[C];
         foreach (x[d][c]) x[d][c] = rand_chunk();
      end
      mem.delete();  exp_bits.delete();
      for (int g = 0; g < G; g++) begin
         for (int k = 0; k < TC; k++) begin           // thresholds, N/16 per chunk
            chunk_t c = '0;
            for (int j = 0; j < N / 16; j++)
              if (k * (N / 16) + j < M) c[j*16 +: 16] = 16'(t[g*M + k * (N / 16) + j]);
            store_chunk(a_ptr, c);  a_ptr += N / 8;
         end
         for (int c = 0; c < C; c++)
           for (int i = 0; i < M; i++) begin store_chunk(a_ptr, w[g*M+i][c]);  a_ptr += N / 8; end
      end
      for (int c = 0; c < C; c++)
        for (int d = 0; d < D; d++) store_chunk(X_BASE + (c * D + d) * (N / 8), x[d][c]);
      // expected output order (WS): for g: for d: M bits
      for (int g = 0; g < G; g++)
        for (int d = 0; d < D; d++)
          for (int i = 0; i < M; i++) exp_bits.push_back(golden(g*M+i, d, C));
   endtask

   // first-layer job (bnn_l1): parameters at W_BASE (two channels per word:
   // {T[15:0], 7'b0, w[8:0]}), image at X_BASE (8 pixels per word), expected
   // output: one 64-bit word per output pixel, bit c = channel c
   task automatic build_l1_job(int W, int H, int CH, bit pool);
      logic [8:0]  wl [64];
      int          tl [64];
      byte unsigned img [];
      int          wo = pool ? W / 2 : W, ho = pool ? H / 2 : H;
      int          sparse = $urandom % 4;          // 0: many zero pixels
      img = new[W * H];
      foreach (img[p]) img[p] = (sparse == 0 && ($urandom % 3) != 0) ? 0 : 8'($urandom);
      for (int c = 0; c < CH; c++) begin
         wl[c] = 9'($urandom);
         tl[c] = int'($urandom % 801) - 400;            // both outcomes
         if ($urandom % 16 == 0) tl[c] = ($urandom % 2) ? 32767 : -32768;   // extremes
      end
      mem.delete();  exp_bits.delete();
      for (int j = 0; j < (CH + 1) / 2; j++) begin
         logic [63:0] v = '0;
         for (int h = 0; h < 2; h++)
           if (2*j + h < CH) begin
              v[32*h +: 9]       = wl[2*j + h];
              v[32*h + 16 +: 16] = 16'(tl[2*j + h]);
              v[32*h + 9 +: 7]   = 7'($urandom);           // unused bits: ignored
           end else
              v[32*h +: 32] = $urandom;                    // unused channel: ignored
         mem[W_BASE + 8*j] = v;
      end
      for (int j = 0; j < (W * H + 7) / 8; j++) begin
         logic [63:0] v = '0;
         for (int b = 0; b < 8; b++)
           v[8*b +: 8] = (8*j + b < W * H) ? img[8*j + b] : 8'($urandom);   // tail: ignored
         mem[X_BASE + 8*j] = v;
      end
      for (int oy = 0; oy < ho; oy++)
        for (int ox = 0; ox < wo; ox++)
          for (int c = 0; c < 64; c++) begin
             int best = -100000;
             for (int q = 0; q < (pool ? 4 : 1); q++) begin
                int y = pool ? 2*oy + q / 2 : oy, x = pool ? 2*ox + q % 2 : ox, sum = 0;
                for (int k = 0; k < 9; k++) begin
                   int iy = y + k / 3 - 1, ix = x + k % 3 - 1;
                   if (iy >= 0 && iy < H && ix >= 0 && ix < W)
                     sum += wl[c][k] ? int'(img[iy*W + ix]) : -int'(img[iy*W + ix]);
                end
                if (sum > best) best = sum;
             end
             exp_bits.push_back(c < CH && best > tl[c]);
          end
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
      int l1_jobs = 0, l1_W, l1_H, l1_CH;
      longint t_start;
      bit l1, l1_pool;
      start = 0;  cfg_c = 1;  cfg_g = 1;  cfg_d = 1;
      cfg_mode = 0;  cfg_pool = 0;  cfg_w = 1;  cfg_h = 1;  cfg_ch = 1;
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
         if (job == 2 && P_L1 > 0) l1 = 1;
         if (l1) begin
            l1_pool = $urandom % 2;
            l1_W = (l1_pool ? 2 : 1) + $urandom % (L1_W_MAX - (l1_pool ? 1 : 0));
            l1_H = (l1_pool ? 2 : 1) + $urandom % (L1_MAXH - (l1_pool ? 1 : 0));
            l1_CH = 1 + $urandom % 64;
            if ($urandom % 4 == 0) l1_CH = 64;
            if (job == 2) begin l1_W = 28; l1_H = 28; l1_CH = 64; l1_pool = 1; end   // Fashion-MNIST
            if ($urandom % 8 == 0) l1_W = L1_W_MAX;                                  // full width
            build_l1_job(l1_W, l1_H, l1_CH, l1_pool);
            l1_jobs++;
            C = l1_W;  G = l1_H;  D = l1_CH;          // (for the messages)
         end else
            build_job(C, G, D);
         @(negedge clk);
         cfg_c = 16'(C);  cfg_g = 16'(G);  cfg_d = 16'(D);
         l1_job = l1;
         cfg_mode = l1;  cfg_pool = l1 ? l1_pool : 1'($urandom);   // pool: ignored by the core
         cfg_w = 6'(l1_W);  cfg_h = 10'(l1_H);  cfg_ch = 7'(l1_CH);
         out_bit_idx = 0;  job_done_seen = 0;  done_pulses = 0;
         start = 1;
         t_start = cycles_all;
         @(negedge clk);
         start = 0;
         cfg_mode = 1'($urandom);  cfg_pool = 1'($urandom);     // latched at the start
         fork
            begin wait (job_done_seen); end
            begin repeat (500000) @(posedge clk); $display("ERROR: job %0d (%s, %0d %0d %0d) timeout", job, l1 ? "first layer: W H CH" : "core: C G D", C, G, D); errors++; end
         join_any
         disable fork;
         if (job == 2 && l1)
           $display("first-layer job 28x28, 64 channels, pool: %0d cycles (start to last output word)",
                    cycles_all - t_start);
         repeat (3) @(posedge clk);
         if (out_bit_idx < exp_bits.size()) begin
            errors++;
            $display("ERROR: job %0d: only %0d of %0d output bits", job, out_bit_idx, exp_bits.size());
         end
         if (done_pulses != 1) begin
            errors++;
            $display("ERROR: job %0d (%s, %0d %0d %0d%s): %0d done pulses, expected 1", job,
                     l1 ? "first layer: W H CH" : "core: C G D", C, G, D, (l1 && l1_pool) ? ", pool" : "", done_pulses);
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
      $display("bnn_accel M=%0d N=%0d: %0d jobs (%0d first-layer), %0d output bits checked, %0d busy cycles",
               M, N, JOBS, l1_jobs, checked_bits, cycles_busy);
      if (errors == 0) $display("PASS");
      else             $display("FAIL: %0d errors", errors);
      $finish;
   end

endmodule
