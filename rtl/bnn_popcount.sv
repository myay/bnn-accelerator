// ============================================================================
// Module: bnn_popcount
// Description:
//   Popcount of an N-bit vector as a balanced adder tree (log2(N) levels).
//   Optional pipeline registers: one register stage after every PIPE adder
//   levels (PIPE = 0: purely combinational). All registers share the enable
//   en_i, so the whole tree stalls together with the surrounding pipeline.
//
//   Latency (clock cycles) = LATENCY = (PIPE == 0) ? 0 : log2(N) / PIPE
//   (integer division; levels after the last register stay combinational).
// ============================================================================

module bnn_popcount #(
   parameter int unsigned N    = 64,   // input width, power of two, >= 2
   parameter int unsigned PIPE = 0,    // register after every PIPE levels (0 = none)
   localparam int unsigned LEVELS  = $clog2(N),
   localparam int unsigned CW      = LEVELS + 1,          // count width
   localparam int unsigned LATENCY = (PIPE == 0) ? 0 : LEVELS / PIPE
) (
   input  logic          clk_i,
   input  logic          en_i,
   input  logic [N-1:0]  bits_i,
   output logic [CW-1:0] count_o
);

   initial begin
      if (N < 2 || (1 << LEVELS) != N)
        $error("bnn_popcount: N must be a power of two >= 2");
   end

   // lvl[k][i]: partial sum i on level k (N >> k sums on level k)
   logic [CW-1:0] lvl [LEVELS+1][N];

   for (genvar i = 0; i < N; i++) begin : g_leaf
      assign lvl[0][i] = CW'(bits_i[i]);
   end

   for (genvar k = 1; k <= LEVELS; k++) begin : g_level
      for (genvar i = 0; i < (N >> k); i++) begin : g_node
         logic [CW-1:0] sum;
         assign sum = lvl[k-1][2*i] + lvl[k-1][2*i+1];
         if (PIPE != 0 && (k % PIPE) == 0 && (k / PIPE) <= LATENCY) begin : g_reg
            logic [CW-1:0] sum_q;
            always_ff @(posedge clk_i) if (en_i) sum_q <= sum;
            assign lvl[k][i] = sum_q;
         end else begin : g_comb
            assign lvl[k][i] = sum;
         end
      end
   end

   assign count_o = lvl[LEVELS][0];

endmodule
