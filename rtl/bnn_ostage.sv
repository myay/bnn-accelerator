// ============================================================================
// Module: bnn_ostage
// Output stage of the BNN accelerator for layer jobs of a convolution: turns
// the output of bnn_core into a feature map, with an optional max-pool.
//
// The core writes, for every group g of G and every column d of D (the
// pixels of the job), one field of M output bits (neuron g*M+i in bit i),
// packed into 64-bit words from bit 0:  bit k = (g*D + d)*M + i.
// This unit collects the whole job in a buffer and writes it pixel by pixel:
//
//   out pixel q = OR of the columns d = q*K .. min(q*K+K-1, D-1)
//   for q in ceil(D/K) pixels: the G*M channels of the pixel, channel
//   g*M+i in bit (g*M+i) % 64 of word (g*M+i) / 64 of the pixel; the last
//   word of a pixel is padded with zeros (CG = ceil(G*M/64) words per pixel)
//
// That is the feature-map format of the accelerator (the input of the
// sliding-window unit and of a dense layer). The output bits are 0/1, so the
// OR is a max-pool (the OR of thresholded bits equals the threshold of the
// maximum). With a z x z pool, K = z*z and the z*z pixels of every window are
// consecutive columns (the sliding-window unit visits them in that order).
// K = 1: no pooling, only the reordering.
//
// Limits: G*D <= DEPTH = OB_BITS / M fields (the whole job in the buffer).
// Timing: phase 1 takes the core output (one field per cycle, the peak
// rate of the core); phase 2 reads the buffer (one field per cycle: D*G
// cycles) and writes the words. done_o pulses when the last word is
// accepted; busy_o from start_i until then. The configuration is latched at
// start_i.
// ============================================================================

module bnn_ostage #(
   parameter int unsigned M       = 16,      // bits per field: 1 .. 64
   parameter int unsigned OB_BITS = 32768    // buffer size in bits
) (
   input  logic        clk_i,
   input  logic        rst_ni,

   input  logic        start_i,       // one-cycle pulse, with the core job
   input  logic [6:0]  cfg_k_i,       // K: columns per output pixel (0 = 1)
   input  logic [15:0] cfg_groups_i,  // G (>= 1)
   input  logic [15:0] cfg_cols_i,    // D (>= 1)

   // output stream of the core
   input  logic [63:0] s_data_i,
   input  logic        s_valid_i,
   output logic        s_ready_o,
   input  logic        s_last_i,

   // feature map to the write DMA
   output logic [63:0] m_data_o,
   output logic        m_valid_o,
   input  logic        m_ready_i,
   output logic        m_last_o,

   output logic        busy_o,
   output logic        done_o
);

   localparam int unsigned F     = 64 / M;                  // fields per word
   localparam int unsigned FW    = (F > 1) ? $clog2(F) : 1;
   localparam int unsigned DEPTH = OB_BITS / M;
   localparam int unsigned AW    = $clog2(DEPTH);

   initial begin
      if (!(M inside {1, 2, 4, 8, 16, 32, 64}))
        $error("bnn_ostage: M = %0d, must be 1, 2, 4, 8, 16, 32 or 64", M);
   end

   // job (latched at start)
   logic        run_q, ph2_q;
   logic [6:0]  kl_q;               // K - 1
   logic [15:0] dl_q, gl_q;         // D - 1, G - 1

   // ------------------------------------------------------------------------
   // Phase 1: fields of the core into the buffer, entry g*D + d
   // ------------------------------------------------------------------------
   logic [63:0]   word_q;
   logic          full_q, last_q;
   logic [FW-1:0] idx_q;
   logic [15:0]   d1_q, g1_q;       // position of the next field
   logic [AW-1:0] wa_q;             // its buffer entry
   logic          wr, fin1, wend;

   assign wr        = run_q && !ph2_q && full_q;
   assign fin1      = (d1_q == dl_q) && (g1_q == gl_q);
   assign wend      = (idx_q == FW'(F - 1)) || fin1;
   assign s_ready_o = run_q && !ph2_q && (!full_q || wend);

   // ------------------------------------------------------------------------
   // Phase 2: for q: for g: OR of K entries, packed into words
   // ------------------------------------------------------------------------
   logic          en;               // output register free
   logic          rd_go;            // read issued this cycle
   logic [15:0]   q_q, g2_q, d2_q;  // pixel, group, column of the read
   logic [6:0]    k2_q;             // column in the window
   logic          r_done_q;         // all reads issued
   logic          k_last, g_last, q_last;
   logic [M-1:0]  rdata;

   // read stage (data one cycle after the address)
   logic          v1_q, first1_q, kend1_q, pend1_q, last1_q;
   logic [M-1:0]  acc_q, acc_n;
   logic [63:0]   pack_q, pack_n;
   logic [FW-1:0] pc_q;

   assign en     = !m_valid_o || m_ready_i;
   assign rd_go  = run_q && ph2_q && !r_done_q && en;
   assign k_last = (k2_q == kl_q) || (d2_q == dl_q);
   assign g_last = (g2_q == gl_q);
   assign q_last = (d2_q == dl_q);          // last column: last pixel

   assign acc_n  = (first1_q ? '0 : acc_q) | rdata;
   assign pack_n = pack_q | (64'(acc_n) << (pc_q * M));

   // buffer: one write port (phase 1), one read port (phase 2)
   logic [M-1:0]  mem [DEPTH];
   logic [AW-1:0] ra;
   assign ra = AW'(32'(g2_q) * (32'(dl_q) + 1) + d2_q);
   always_ff @(posedge clk_i) begin
      if (wr) mem[wa_q] <= word_q[idx_q*M +: M];
      if (en) rdata <= mem[ra];
   end

   assign busy_o = run_q;

   always_ff @(posedge clk_i or negedge rst_ni) begin
      if (!rst_ni) begin
         run_q <= 1'b0;  ph2_q <= 1'b0;
         kl_q <= '0;  dl_q <= '0;  gl_q <= '0;
         word_q <= '0;  full_q <= 1'b0;  last_q <= 1'b0;  idx_q <= '0;
         d1_q <= '0;  g1_q <= '0;  wa_q <= '0;
         q_q <= '0;  g2_q <= '0;  d2_q <= '0;  k2_q <= '0;  r_done_q <= 1'b0;
         v1_q <= 1'b0;  first1_q <= 1'b0;  kend1_q <= 1'b0;  pend1_q <= 1'b0;  last1_q <= 1'b0;
         acc_q <= '0;  pack_q <= '0;  pc_q <= '0;
         m_data_o <= '0;  m_valid_o <= 1'b0;  m_last_o <= 1'b0;
         done_o <= 1'b0;
      end else begin
         done_o <= 1'b0;

         if (start_i && !run_q) begin
            run_q  <= 1'b1;
            ph2_q  <= 1'b0;
            kl_q   <= (cfg_k_i == '0) ? '0 : cfg_k_i - 7'd1;
            dl_q   <= cfg_cols_i - 16'd1;
            gl_q   <= cfg_groups_i - 16'd1;
            full_q <= 1'b0;  idx_q <= '0;
            d1_q <= '0;  g1_q <= '0;  wa_q <= '0;
            q_q <= '0;  g2_q <= '0;  d2_q <= '0;  k2_q <= '0;  r_done_q <= 1'b0;
            v1_q <= 1'b0;  pack_q <= '0;  pc_q <= '0;
         end

         // ---- phase 1 ----
         if (wr) begin
            idx_q <= wend ? '0 : idx_q + 1'b1;
            if (wend) full_q <= 1'b0;
            wa_q <= wa_q + 1'b1;
            if (d1_q == dl_q) begin
               d1_q <= '0;
               g1_q <= g1_q + 16'd1;
            end else begin
               d1_q <= d1_q + 16'd1;
            end
            if (fin1) ph2_q <= 1'b1;
         end
         if (s_valid_i && s_ready_o) begin
            word_q <= s_data_i;
            last_q <= s_last_i;
            full_q <= 1'b1;
            idx_q  <= '0;
         end

         // ---- phase 2: reads ----
         if (en) begin
            v1_q <= rd_go;
            if (rd_go) begin
               first1_q <= (k2_q == '0);
               kend1_q  <= k_last;
               pend1_q  <= k_last && g_last;               // last field of the pixel
               last1_q  <= k_last && g_last && q_last;     // last field of the job
               if (!k_last) begin
                  k2_q <= k2_q + 7'd1;
                  d2_q <= d2_q + 16'd1;
               end else begin
                  k2_q <= '0;
                  if (!g_last) begin
                     g2_q <= g2_q + 16'd1;
                     d2_q <= d2_q - 16'(k2_q);               // first column of the window
                  end else begin
                     g2_q <= '0;
                     if (!q_last) begin
                        q_q  <= q_q + 16'd1;
                        d2_q <= d2_q + 16'd1;               // next window
                     end else begin
                        r_done_q <= 1'b1;
                     end
                  end
               end
            end
         end

         // ---- phase 2: OR, pack, output word ----
         if (m_valid_o && m_ready_i) begin
            m_valid_o <= 1'b0;
            m_last_o  <= 1'b0;
            if (m_last_o) begin
               run_q  <= 1'b0;
               ph2_q  <= 1'b0;
               done_o <= 1'b1;
            end
         end
         if (en && v1_q) begin
            acc_q <= acc_n;
            if (kend1_q) begin
               if (pc_q == FW'(F - 1) || pend1_q) begin
                  m_data_o  <= pack_n;
                  m_valid_o <= 1'b1;
                  m_last_o  <= last1_q;
                  pack_q    <= '0;
                  pc_q      <= '0;
               end else begin
                  pack_q <= pack_n;
                  pc_q   <= pc_q + 1'b1;
               end
            end
         end
      end
   end

`ifndef SYNTHESIS
   a_out_stable: assert property (@(posedge clk_i) disable iff (!rst_ni)
      m_valid_o && !m_ready_i |=> m_valid_o && $stable(m_data_o) && $stable(m_last_o));
   // the last field of the job is in the last word of the core
   a_last_word: assert property (@(posedge clk_i) disable iff (!rst_ni)
      wr && wend |-> (last_q == fin1));
   // the job fits into the buffer
   a_fit: assert property (@(posedge clk_i) disable iff (!rst_ni)
      start_i && !run_q |-> cfg_groups_i != '0 && cfg_cols_i != '0 &&
                            32'(cfg_groups_i) * cfg_cols_i <= DEPTH);
`endif

endmodule
