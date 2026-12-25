// ============================================================================
// Module: bnn_gearbox
// Description:
//   Width converter from the 64-bit AXI stream of the DMA to N-bit chunks
//   for the BNN core (valid/ready on both sides).
//     N <  64: every word carries 64/N chunks, chunk 0 = bits [N-1:0]
//     N == 64: one chunk per word (register stage)
//     N >  64: N/64 consecutive words form one chunk, word 0 = bits [63:0]
//   N must divide 64 or be a multiple of 64.
//   flush_i (with a chunk handshake): drop the rest of the current word
//   (end of a job in the middle of a word, N < 64).
// ============================================================================

module bnn_gearbox #(
   parameter int unsigned N = 64
) (
   input  logic         clk_i,
   input  logic         rst_ni,

   input  logic [63:0]  s_data_i,
   input  logic         s_valid_i,
   output logic         s_ready_o,

   output logic [N-1:0] m_data_o,
   output logic         m_valid_o,
   input  logic         m_ready_i,
   input  logic         flush_i
);

   initial begin
      if (!((N < 64 && 64 % N == 0) || (N >= 64 && N % 64 == 0)))
        $error("bnn_gearbox: N must divide 64 or be a multiple of 64");
   end

   if (N <= 64) begin : g_split
      // ---------------------------------------------------------------------
      // one word -> P chunks
      // ---------------------------------------------------------------------
      localparam int unsigned P  = 64 / N;
      localparam int unsigned IW = (P > 1) ? $clog2(P) : 1;

      logic [63:0]   word_q;
      logic          full_q;
      logic [IW-1:0] idx_q;
      logic          last_chunk;

      assign last_chunk = (P == 1) || (idx_q == IW'(P - 1));
      assign m_data_o   = word_q[idx_q*N +: N];
      assign m_valid_o  = full_q;
      assign s_ready_o  = !full_q || (m_ready_i && (last_chunk || flush_i));

      always_ff @(posedge clk_i or negedge rst_ni) begin
         if (!rst_ni) begin
            word_q <= '0;
            full_q <= 1'b0;
            idx_q  <= '0;
         end else begin
            if (full_q && m_ready_i) begin
               if (last_chunk || flush_i) begin
                  full_q <= 1'b0;
                  idx_q  <= '0;
               end else begin
                  idx_q <= idx_q + 1'b1;
               end
            end
            if (s_valid_i && s_ready_o) begin
               word_q <= s_data_i;
               full_q <= 1'b1;
               idx_q  <= '0;
            end
         end
      end

   end else begin : g_merge
      // ---------------------------------------------------------------------
      // K words -> one chunk
      // ---------------------------------------------------------------------
      localparam int unsigned K  = N / 64;
      localparam int unsigned CW = $clog2(K + 1);

      logic [N-1:0]  chunk_q;
      logic [CW-1:0] cnt_q;      // words collected (K = chunk complete)
      logic          full;

      assign full      = (cnt_q == CW'(K));
      assign m_data_o  = chunk_q;
      assign m_valid_o = full;
      assign s_ready_o = !full || m_ready_i;

      always_ff @(posedge clk_i or negedge rst_ni) begin
         if (!rst_ni) begin
            chunk_q <= '0;
            cnt_q   <= '0;
         end else begin
            if (full && m_ready_i) cnt_q <= '0;
            if (s_valid_i && s_ready_o) begin
               // word i lands in bits [64*i +: 64]
               chunk_q <= {s_data_i, chunk_q[N-1:64]};
               cnt_q   <= (full && m_ready_i) ? CW'(1) : cnt_q + 1'b1;
            end
         end
      end
   end

endmodule
