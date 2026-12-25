// ============================================================================
// Module: bnn_buf_mem
// Description:
//   Single-port buffer memory of the BNN core (operand buffer), behaves like
//   an SRAM macro: one access per cycle (req_i), write if we_i, read data one
//   cycle after a read request, held until the next read.
//   The ASIC flow replaces this file by asic/ihp130/sram/bnn_buf_mem_ihp.sv
//   (IHP SRAM macros); on the FPGA it maps to block RAM.
// ============================================================================

module bnn_buf_mem #(
   parameter int unsigned WIDTH = 64,
   parameter int unsigned DEPTH = 256,
   parameter int unsigned AW    = (DEPTH > 1) ? $clog2(DEPTH) : 1
) (
   input  logic             clk_i,
   input  logic             req_i,
   input  logic             we_i,
   input  logic [AW-1:0]    addr_i,
   input  logic [WIDTH-1:0] wdata_i,
   output logic [WIDTH-1:0] rdata_o
);

   logic [WIDTH-1:0] mem [DEPTH];

   always_ff @(posedge clk_i) begin
      if (req_i) begin
         if (we_i) mem[addr_i] <= wdata_i;
         else      rdata_o     <= mem[addr_i];
      end
   end

endmodule
