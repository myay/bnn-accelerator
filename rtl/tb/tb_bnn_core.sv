// ============================================================================
// Testbench: tb_bnn_core
// Description:
//   Self-checking unit test of bnn_core with a golden model.
//   Every job draws a random layer (C chunks per neuron, G neuron groups,
//   D input columns), random weights, inputs and thresholds, builds the input
//   stream in the order of the selected dataflow, drives it with random gaps
//   and checks every output bit (random back-pressure on the output).
//
//   Parameters can be set from the command line (Verilator -G...):
//     M, N, DATAFLOW (0 OS, 1 WS), R, PC_PIPE, JOBS, MAXC, MAXG, MAXD,
//     P_VALID, P_READY (percent), SPLIT (inputs on a second stream),
//     XBUF, XB_DEPTH (WS input buffer: inputs sent with group 0 only),
//     WPRE (WS + SPLIT: weight prefetch), WBUF, WB_DEPTH (OS weight buffer:
//     weight block sent with column 0 only)
// ============================================================================

`timescale 1ns/1ps

module tb_bnn_core #(
   parameter int unsigned M        = 4,
   parameter int unsigned N        = 64,
   parameter int unsigned DATAFLOW = 0,
   parameter int unsigned R        = 16,
   parameter int unsigned PC_PIPE  = 2,
   parameter int unsigned JOBS     = 50,
   parameter int unsigned MAXC     = 6,     // OS: also limited by BETA_MAX
   parameter int unsigned BETA_MAX = 1024,
   parameter int unsigned MAXG     = 4,
   parameter int unsigned MAXD     = 8,
   parameter int unsigned P_VALID  = 80,
   parameter int unsigned P_READY  = 70,
   parameter bit          SPLIT    = 0,
   parameter bit          XBUF     = 0,
   parameter int unsigned XB_DEPTH = 256,
   parameter bit          WPRE     = 0,
   parameter bit          WBUF     = 0,
   parameter int unsigned WB_DEPTH = 256
);

   localparam bit WS = (DATAFLOW == 1);

   logic clk = 0, rst_n = 0;
   always #5 clk = ~clk;

   logic [15:0] cfg_c, cfg_g, cfg_d;
   logic [63:0] s_data;  logic s_valid, s_ready;
   logic [63:0] sx_data; logic sx_valid, sx_ready;
   logic [63:0] m_data;  logic m_valid, m_ready, m_last;
   logic        busy, done;

   bnn_core #(.M(M), .N(N), .DATAFLOW(DATAFLOW), .R(R), .PC_PIPE(PC_PIPE), .BETA_MAX(BETA_MAX),
              .SPLIT(SPLIT), .XBUF(XBUF), .XB_DEPTH(XB_DEPTH), .WPRE(WPRE),
              .WBUF(WBUF), .WB_DEPTH(WB_DEPTH)) dut (
      .clk_i (clk), .rst_ni (rst_n),
      .cfg_chunks_i (cfg_c), .cfg_groups_i (cfg_g), .cfg_cols_i (cfg_d),
      .s_data_i (s_data), .s_valid_i (s_valid), .s_ready_o (s_ready),
      .sx_data_i (sx_data), .sx_valid_i (sx_valid), .sx_ready_o (sx_ready),
      .m_data_o (m_data), .m_valid_o (m_valid), .m_ready_i (m_ready), .m_last_o (m_last),
      .busy_o (busy), .done_o (done)
   );

   // ------------------------------------------------------------------------
   // Job data
   // ------------------------------------------------------------------------
   typedef logic [N-1:0] chunk_t;

   chunk_t  w [][];      // w[neuron][chunk]
   chunk_t  x [][];      // x[column][chunk]
   int      t [];        // threshold per neuron (on the popcount)
   chunk_t  chunks [$];  // input stream in chunks
   chunk_t  xchunks [$]; // SPLIT: input chunks (second stream)
   logic [63:0] words [$], xwords [$];
   bit      exp_bits [$];
   int      errors = 0, checked_bits = 0;
   longint  cycles_busy = 0;

   function automatic chunk_t rand_chunk();
      chunk_t v;
      for (int i = 0; i < N; i += 32) v[i +: 32] = $urandom;
      return v;
   endfunction

   // thresholds of neurons a0 .. a0+M-1, N/16 per chunk
   task automatic push_thr(int a0);
      for (int k = 0; k < (M * 16 + N - 1) / N; k++) begin
         chunk_t c = '0;
         for (int j = 0; j < N / 16; j++)
           if (k * (N / 16) + j < M) c[j*16 +: 16] = 16'(t[a0 + k * (N / 16) + j]);
         chunks.push_back(c);
      end
   endtask

   function automatic bit golden(int a, int d, int C);
      int cnt = 0;
      for (int c = 0; c < C; c++) cnt += $countones(~(w[a][c] ^ x[d][c]));
      return cnt > t[a];
   endfunction

   // an input chunk: on the second stream (SPLIT), not at all (XBUF, group > 0)
   task automatic push_x(chunk_t c, int g);
      if (XBUF && g > 0) return;
      if (SPLIT) xchunks.push_back(c);
      else       chunks.push_back(c);
   endtask

   function automatic void to_words(ref chunk_t cq [$], ref logic [63:0] wq [$]);
      wq.delete();
      if (N < 64) begin
         for (int k = 0; k < cq.size(); k += 64 / N) begin
            logic [63:0] wd = '0;
            for (int j = 0; j < 64 / N && k + j < cq.size(); j++) wd[j*N +: N] = cq[k+j];
            wq.push_back(wd);
         end
      end else begin
         foreach (cq[k]) for (int j = 0; j < N / 64; j++) wq.push_back(cq[k][j*64 +: 64]);
      end
   endfunction

   task automatic build_job(int C, int G, int D);
      int A = G * M;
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
      chunks.delete();  xchunks.delete();  exp_bits.delete();
      if (!WS) begin
         for (int d = 0; d < D; d++) begin
            for (int c = 0; c < C; c++) push_x(x[d][c], 0);
            for (int g = 0; g < G; g++) begin
               if (!WBUF || d == 0) begin          // WBUF: weight block with column 0 only
                  push_thr(g*M);
                  for (int c = 0; c < C; c++)
                    for (int i = 0; i < M; i++) chunks.push_back(w[g*M+i][c]);
               end
               for (int i = 0; i < M; i++) exp_bits.push_back(golden(g*M+i, d, C));
            end
         end
      end else begin
         for (int g = 0; g < G; g++) begin
            push_thr(g*M);
            for (int c = 0; c < C; c++) begin
               for (int i = 0; i < M; i++) chunks.push_back(w[g*M+i][c]);
               for (int d = 0; d < D; d++) push_x(x[d][c], g);
            end
            for (int d = 0; d < D; d++)
              for (int i = 0; i < M; i++) exp_bits.push_back(golden(g*M+i, d, C));
         end
      end
      // chunks -> 64-bit words (last word padded)
      to_words(chunks, words);
      to_words(xchunks, xwords);
   endtask

   // ------------------------------------------------------------------------
   // Driver and checker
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
   end

   always @(posedge clk) m_ready <= ($urandom % 100) < P_READY;
   always @(posedge clk) if (busy) cycles_busy++;

   initial begin
      int C, G, D;
      s_valid = 0;  s_data = '0;  m_ready = 0;
      sx_valid = 0;  sx_data = '0;
      cfg_c = 1;  cfg_g = 1;  cfg_d = 1;
      repeat (5) @(posedge clk);
      rst_n = 1;
      for (int job = 0; job < JOBS; job++) begin
         C = 1 + $urandom % ((WS || MAXC * N <= BETA_MAX) ? MAXC : BETA_MAX / N);
         G = 1 + $urandom % MAXG;
         D = 1 + $urandom % (WS ? ((MAXD < R) ? MAXD : R) : MAXD);
         if (XBUF) while (C * D > XB_DEPTH) D--;              // inputs fit into the buffer
         if (WBUF) while (G * (C + 1) > WB_DEPTH) G--;        // weight block fits into the buffer
         if (job == 0) begin C = 1; G = 1; D = 1; end            // smallest job
         build_job(C, G, D);
         cfg_c = 16'(C);  cfg_g = 16'(G);  cfg_d = 16'(D);
         out_bit_idx = 0;  job_done_seen = 0;
         // drive on the falling edge: valid/data/ready are stable until the
         // rising edge where the handshake happens (no race with the DUT)
         @(negedge clk);
         fork
            foreach (words[k]) begin
               while (($urandom % 100) >= P_VALID) @(negedge clk);
               s_valid = 1;  s_data = words[k];
               while (!s_ready) @(negedge clk);
               @(negedge clk);
               s_valid = 0;
            end
            foreach (xwords[k]) begin
               while (($urandom % 100) >= P_VALID) @(negedge clk);
               sx_valid = 1;  sx_data = xwords[k];
               while (!sx_ready) @(negedge clk);
               @(negedge clk);
               sx_valid = 0;
            end
         join
         fork
            begin wait (job_done_seen); end
            begin repeat (20000) @(posedge clk); $display("ERROR: job %0d timeout", job); errors++; end
         join_any
         disable fork;
         if (out_bit_idx < exp_bits.size()) begin
            errors++;
            $display("ERROR: job %0d: only %0d of %0d output bits", job, out_bit_idx, exp_bits.size());
         end
         @(posedge clk);
      end
      $display("bnn_core M=%0d N=%0d %s R=%0d PC_PIPE=%0d SPLIT=%0d XBUF=%0d WPRE=%0d WBUF=%0d: %0d jobs, %0d output bits checked, %0d busy cycles",
               M, N, WS ? "WS" : "OS", R, PC_PIPE, SPLIT, XBUF, WPRE, WBUF, JOBS, checked_bits, cycles_busy);
      if (errors == 0) $display("PASS");
      else             $display("FAIL: %0d errors", errors);
      $finish;
   end

endmodule
