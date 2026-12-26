// ============================================================================
// Module: bnn_desc_gen
// Description:
//   Read-DMA descriptor generator for a BNN layer job. Weights, thresholds
//   and inputs are stored ONCE in memory; the generator issues the read-DMA
//   transfers in the order of the dataflow, so the re-reads of the dataflow
//   (OS: weights for every input column, WS: inputs for every neuron group)
//   become bus traffic instead of memory.
//
//   Memory layout (CB = N/8 bytes per chunk, TC = ceil(16*M/N) threshold
//   chunks per group, see bnn_core):
//     weight block at w_addr_i, group g at w_addr_i + g*GB, GB = (TC + C*M)*CB:
//        [TC threshold chunks][for c in C: for i in M: W[g*M+i][c]]
//     inputs at x_addr_i:
//        OS: for d in D: for c in C: X[d][c]   (one column after the other)
//        WS: for c in C: for d in D: X[d][c]   (chunk-major)
//
//   Descriptors:
//     OS: for d: (X column d, C*CB) ; (whole weight block, G*GB)
//     WS: for g: for c: (W part of group g for chunk c, with the thresholds
//                        before c = 0) ; (X chunk c of all columns, D*CB)
//
//   STREAM = 1: only the weight descriptors (thresholds + weights), for the
//   read DMA of the weight stream; STREAM = 2: only the input descriptors
//   (second read DMA, SPLIT); STREAM = 0: both, in the order above.
//   XBUF = 1 (WS, input buffer in the core): inputs only for group 0.
//   WBUF = 1 (OS, weight buffer in the core): weight block only for column 0.
//
//   cfg_wdbl_i (WS, latched at the start): every weight chunk twice. The
//   weight block holds C/2 chunks per neuron; chunk c of the job is chunk
//   c/2 of the block (the skip padding of the sliding-window unit, which
//   sends every input chunk twice). C must be even.
//
//   All transfers must be multiples of 8 bytes (the DMA is aligned):
//   N >= 64, or M*N, C*N, D*N and the threshold part multiples of 64.
// ============================================================================

module bnn_desc_gen #(
   parameter int unsigned M        = 8,
   parameter int unsigned N        = 64,
   parameter int unsigned DATAFLOW = 0,
   parameter int unsigned STREAM   = 0,   // 0 all, 1 weights only, 2 inputs only
   parameter bit          XBUF     = 0,   // WS: inputs only with group 0
   parameter bit          WBUF     = 0    // OS: weight block only with column 0
) (
   input  logic        clk_i,
   input  logic        rst_ni,

   input  logic        start_i,       // one-cycle pulse: start a job
   input  logic [15:0] cfg_chunks_i,  // C
   input  logic [15:0] cfg_groups_i,  // G
   input  logic [15:0] cfg_cols_i,    // D
   input  logic        cfg_wdbl_i,    // WS: every weight chunk twice
   input  logic [31:0] w_addr_i,
   input  logic [31:0] x_addr_i,

   output logic [31:0] desc_addr_o,
   output logic [19:0] desc_len_o,
   output logic        desc_valid_o,
   input  logic        desc_ready_i,

   output logic        busy_o
);

   localparam bit          WS  = (DATAFLOW == 1);
   localparam int unsigned CB  = N / 8;                          // bytes per chunk
   localparam int unsigned TC  = (16 * M + N - 1) / N;           // threshold chunks per group
   localparam int unsigned TCB = TC * CB;

   logic [15:0] C, G, D;
   logic        wdbl_q;
   logic [31:0] w_base_q, x_base_q;
   logic [31:0] gb;              // bytes per group in the weight block
   assign gb = TCB + 32'(wdbl_q ? (C >> 1) : C) * M * CB;

   // loop state: OS (d, part), WS (g, c, part); part 0 = first, 1 = second
   logic        active_q;
   logic [15:0] i0_q, i1_q;      // OS: d, -   WS: g, c
   logic        part_q;

   // latch the layer at the start (the registers may change during the job)
   always_ff @(posedge clk_i or negedge rst_ni) begin
      if (!rst_ni) begin
         C <= '0;  G <= '0;  D <= '0;  wdbl_q <= 1'b0;
         w_base_q <= '0;  x_base_q <= '0;
      end else if (start_i && !active_q) begin
         C <= cfg_chunks_i;  G <= cfg_groups_i;  D <= cfg_cols_i;  wdbl_q <= WS && cfg_wdbl_i;
         w_base_q <= w_addr_i;  x_base_q <= x_addr_i;
      end
   end

   // descriptor for the current state
   logic [31:0] addr;
   logic [31:0] len;
   always_comb begin
      if (!WS) begin
         if (!part_q) begin            // X column d
            addr = x_base_q + 32'(i0_q) * C * CB;
            len  = 32'(C) * CB;
         end else begin                // whole weight block
            addr = w_base_q;
            len  = 32'(G) * gb;
         end
      end else begin
         if (!part_q) begin            // weights of group g, chunk c
            addr = w_base_q + 32'(i0_q) * gb +
                   ((i1_q == 0) ? 32'd0 : TCB + 32'(wdbl_q ? (i1_q >> 1) : i1_q) * M * CB);
            len  = ((i1_q == 0) ? TCB : 32'd0) + M * CB;
         end else begin                // inputs, chunk c of all columns
            addr = x_base_q + 32'(i1_q) * D * CB;
            len  = 32'(D) * CB;
         end
      end
   end

   // is the descriptor of the current state sent by this generator?
   logic part_is_w, emit;
   assign part_is_w = WS ? !part_q : part_q;
   always_comb begin
      unique case (STREAM)
        1:       emit = part_is_w;
        2:       emit = !part_is_w;
        default: emit = 1'b1;
      endcase
      if (XBUF && WS && !part_is_w && i0_q != 0) emit = 1'b0;   // inputs from the buffer
      if (WBUF && !WS && part_is_w && i0_q != 0) emit = 1'b0;   // weights from the buffer
   end

   logic adv;                    // go to the next state
   assign adv = !emit || desc_ready_i;

   assign desc_addr_o  = addr;
   assign desc_len_o   = len[19:0];
   assign desc_valid_o = active_q && emit;
   assign busy_o       = active_q;

   always_ff @(posedge clk_i or negedge rst_ni) begin
      if (!rst_ni) begin
         active_q <= 1'b0;
         i0_q     <= '0;
         i1_q     <= '0;
         part_q   <= 1'b0;
      end else if (!active_q) begin
         if (start_i) begin
            active_q <= 1'b1;
            i0_q     <= '0;
            i1_q     <= '0;
            part_q   <= 1'b0;
         end
      end else if (adv) begin
         part_q <= !part_q;
         if (part_q) begin
            if (!WS) begin
               if (i0_q == D - 1) active_q <= 1'b0;
               else               i0_q <= i0_q + 1'b1;
            end else if (i1_q != C - 1) begin
               i1_q <= i1_q + 1'b1;
            end else begin
               i1_q <= '0;
               if (i0_q == G - 1) active_q <= 1'b0;
               else               i0_q <= i0_q + 1'b1;
            end
         end
      end
   end

`ifndef SYNTHESIS
   // transfers are whole 64-bit words (aligned DMA)
   a_aligned: assert property (@(posedge clk_i) disable iff (!rst_ni)
      desc_valid_o |-> desc_addr_o[2:0] == 3'b000 && desc_len_o[2:0] == 3'b000);
`endif

endmodule
