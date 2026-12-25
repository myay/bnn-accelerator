// ============================================================================
// Test bench top: bnn_uvm_tb
// Description:
//   bnn_core with the UVM environment of bnn_pkg. The core parameters are
//   parameters of this module (Verilator -G...) and go into the environment
//   through bnn_cfg, so one environment checks every configuration.
//   Run: verification/uvm/core/run_bnn_uvm.sh  (+UVM_TESTNAME=bnn_full_test)
// ============================================================================

`timescale 1ns/1ps
`include "uvm_macros.svh"

module bnn_uvm_tb #(
   parameter int unsigned M        = 8,
   parameter int unsigned N        = 64,
   parameter int unsigned DATAFLOW = 0,
   parameter int unsigned R        = 16,
   parameter int unsigned PC_PIPE  = 2,
   parameter int unsigned BETA_MAX = 1024
);
   import uvm_pkg::*;
   import bnn_pkg::*;

   logic clk = 0, rst_n = 0;
   always #5 clk = ~clk;
   initial begin
      repeat (5) @(posedge clk);
      rst_n = 1;
   end

   bnn_if vif (.clk(clk), .rst_n(rst_n));

   bnn_core #(.M(M), .N(N), .DATAFLOW(DATAFLOW), .R(R), .PC_PIPE(PC_PIPE), .BETA_MAX(BETA_MAX)) dut (
      .clk_i (clk), .rst_ni (rst_n),
      .cfg_chunks_i (vif.cfg_chunks), .cfg_groups_i (vif.cfg_groups), .cfg_cols_i (vif.cfg_cols),
      .s_data_i (vif.s_data), .s_valid_i (vif.s_valid), .s_ready_o (vif.s_ready),
      .m_data_o (vif.m_data), .m_valid_o (vif.m_valid), .m_ready_i (vif.m_ready), .m_last_o (vif.m_last),
      .busy_o (vif.busy), .done_o (vif.done)
   );

   initial begin
      bnn_cfg cfg = new("cfg");
      cfg.M = M;  cfg.N = N;  cfg.WS = DATAFLOW;  cfg.R = R;  cfg.BETA_MAX = BETA_MAX;
      uvm_config_db#(bnn_cfg)::set(null, "*", "bnn_cfg", cfg);
      uvm_config_db#(virtual bnn_if)::set(null, "*", "vif", vif);
      $display("bnn_uvm_tb: M=%0d N=%0d %s R=%0d PC_PIPE=%0d", M, N, DATAFLOW ? "WS" : "OS", R, PC_PIPE);
      run_test("bnn_full_test");
   end

endmodule
