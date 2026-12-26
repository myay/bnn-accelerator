// ============================================================================
// Testbench: tb_bnn_ostage
// Unit test of the output stage bnn_ostage: random jobs (G groups, D
// columns, window K, also K = 0, 1 and K >= D) in the output format of the
// core (bit (g*D + d)*M + i, last word padded with random bits that must be
// ignored), random gaps on the input and back-pressure on the output. The
// output is checked word by word against the feature map (pixel q = OR of
// columns q*K .., channels g*M+i, ceil(G*M/64) words per pixel), with m_last,
// done_o and busy_o.
//   Parameters: M, JOBS, P_VALID, P_READY (percent)
// ============================================================================

`timescale 1ns/1ps

module tb_bnn_ostage #(
   parameter int unsigned M       = 16,
   parameter int unsigned JOBS    = 200,
   parameter int unsigned P_VALID = 70,
   parameter int unsigned P_READY = 60
);
   localparam int unsigned OB_BITS = 32768;
   localparam int unsigned DEPTH   = OB_BITS / M;

   logic clk = 0, rst_n = 0;
   always #5 clk = ~clk;

   logic        start;
   logic [6:0]  cfg_k;
   logic [15:0] cfg_g, cfg_d;
   logic [63:0] s_data, m_data;
   logic        s_valid, s_ready, s_last, m_valid, m_ready, m_last, busy, done;

   bnn_ostage #(.M(M), .OB_BITS(OB_BITS)) dut (
      .clk_i (clk), .rst_ni (rst_n), .start_i (start), .cfg_k_i (cfg_k),
      .cfg_groups_i (cfg_g), .cfg_cols_i (cfg_d),
      .s_data_i (s_data), .s_valid_i (s_valid), .s_ready_o (s_ready), .s_last_i (s_last),
      .m_data_o (m_data), .m_valid_o (m_valid), .m_ready_i (m_ready), .m_last_o (m_last),
      .busy_o (busy), .done_o (done));

   logic [63:0] in_words [$], exp_words [$];
   int errors = 0, nout = 0, dones = 0;
   bit got_last;

   always @(posedge clk) m_ready <= ($urandom % 100) < P_READY;
   always @(posedge clk) begin
      if (rst_n && m_valid && m_ready) begin
         if (nout >= exp_words.size()) begin
            errors++;  $display("ERROR: extra output word %0d", nout);
         end else if (m_data !== exp_words[nout]) begin
            errors++;
            if (errors < 10) $display("ERROR: word %0d: %016h, expected %016h", nout, m_data, exp_words[nout]);
         end
         if (m_last !== (nout == exp_words.size() - 1)) begin
            errors++;  $display("ERROR: m_last=%b at word %0d of %0d", m_last, nout, exp_words.size());
         end
         if (m_last) got_last = 1;
         nout++;
      end
      if (rst_n && done) dones++;
   end

   initial begin
      int G, D, K, Ke, cg;
      start = 0;  cfg_k = 0;  cfg_g = 1;  cfg_d = 1;  s_valid = 0;  s_data = 0;  s_last = 0;
      repeat (4) @(posedge clk);
      rst_n = 1;
      for (int job = 0; job < JOBS; job++) begin
         bit f [][];                                  // f[g*D+d][i]
         D = 1 + $urandom % 64;
         G = 1 + $urandom % (((DEPTH / D) < 40) ? DEPTH / D : 40);
         case ($urandom % 5)
           0: K = 4;  1: K = 9;  2: K = $urandom % 2;  3: K = D + $urandom % 10;
           default: K = 1 + $urandom % D;
         endcase
         if (job == 0) begin G = 1; D = 1; K = 1; end
         if (job == 1) begin G = DEPTH / 64; D = 64; K = 4; end          // full buffer
         Ke = (K == 0) ? 1 : K;
         cg = (G * M + 63) / 64;
         f = new[G * D];
         foreach (f[k]) begin
            f[k] = new[M];
            foreach (f[k][i]) f[k][i] = ($urandom % 4 == 0);           // sparse: OR not always 1
         end
         in_words.delete();  exp_words.delete();
         for (int w = 0; w < (G * D * M + 63) / 64; w++) begin
            logic [63:0] v;
            for (int b = 0; b < 64; b++) begin
               int k;
               k = 64 * w + b;
               v[b] = (k < G * D * M) ? f[k / M][k % M] : 1'($urandom);   // padding: ignored
            end
            in_words.push_back(v);
         end
         for (int q = 0; q * Ke < D; q++)
           for (int w = 0; w < cg; w++) begin
              logic [63:0] v;
              v = '0;                                 // (an initializer would run only once)
              for (int b = 0; b < 64; b++) begin
                 int ch;
                 ch = 64 * w + b;
                 if (ch < G * M)
                   for (int d = q * Ke; d < q * Ke + Ke && d < D; d++) v[b] |= f[(ch / M) * D + d][ch % M];
              end
              exp_words.push_back(v);
           end
         nout = 0;  got_last = 0;  dones = 0;
         @(negedge clk);
         cfg_k = 7'(K);  cfg_g = 16'(G);  cfg_d = 16'(D);
         start = 1;
         @(negedge clk);
         start = 0;
         cfg_k = 7'($urandom);  cfg_g = 16'($urandom);  cfg_d = 16'($urandom);   // latched
         foreach (in_words[w]) begin
            while (($urandom % 100) >= P_VALID) @(negedge clk);
            s_valid = 1;  s_data = in_words[w];  s_last = (w == in_words.size() - 1);
            do @(posedge clk); while (!s_ready);
            @(negedge clk);
            s_valid = 0;
         end
         fork
            wait (got_last);
            begin repeat (200000) @(posedge clk); errors++; $display("ERROR: job %0d timeout", job); end
         join_any
         disable fork;
         repeat (3) @(posedge clk);
         if (nout != exp_words.size()) begin errors++; $display("ERROR: job %0d: %0d of %0d words", job, nout, exp_words.size()); end
         if (dones != 1) begin errors++; $display("ERROR: job %0d: %0d done pulses", job, dones); end
         if (busy) begin errors++; $display("ERROR: job %0d: busy after the job", job); end
         if (errors > 0) begin $display("job %0d: G %0d D %0d K %0d", job, G, D, K); break; end
      end
      $display("bnn_ostage M=%0d: %0d jobs", M, JOBS);
      if (errors == 0) $display("PASS"); else $display("FAIL: %0d errors", errors);
      $finish;
   end
endmodule
