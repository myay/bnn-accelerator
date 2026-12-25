// ============================================================================
// OVERLAY of Edge-MPSoC verification/uvm/tests/test_pkg.sv @ 3e6960a
// (bnn-accelerator): the SoC package plus the BNN classes (accel/bnn) and
// the BNN tests
// ============================================================================
package test_pkg;
import uvm_pkg::*;
`include "uvm_macros.svh"
`include "axi_typedefs.svh"
// This package uses preprocessor `include statements to group all dynamic components into a single package scope
   
// Transaction
`include "axi_transaction.sv"

// AXI agent
`include "axi_driver.sv"
`include "axi_monitor.sv"
`include "axi_sequencer.sv"   
`include "axi_agent.sv"
`include "soc_write_read_seq.sv"
`include "npu_stub_smoke_seq.sv"

// Scoreboard and environment
`include "axi_scoreboard.sv"
`include "soc_env.sv"

 // NPU port monitoring
`include "axi_mon_item.sv"
`include "axi_port_monitor.sv"
`include "npu_job.sv"
`include "npu_workload.sv"
`include "npu_observer.sv"
`include "npu_ref_model.sv"
`include "npu_scoreboard.sv"
`include "npu_coverage.sv"

// Accelerator: stub
`include "npu_stub_ref_model.sv"

// NPU sequences (use npu_workload)
`include "cpu_reg_seq.sv"
`include "npu_reg_seq.sv"
`include "npu_job_seq.sv"
`include "npu_status_seq.sv"
`include "sampler_status_seq.sv"

// Accelerator: BNN core (accel/bnn)
`include "bnn_cfg.sv"
`include "bnn_workload.sv"
`include "bnn_ref_model.sv"
`include "bnn_observer.sv"
`include "bnn_scoreboard.sv"
`include "bnn_coverage.sv"
`include "bnn_job_seq.sv"
`include "bnn_status_seq.sv"
   
// Tests
`include "base_test.sv"
`include "soc_sram_read_write_test.sv"
`include "npu_base_test.sv"
`include "npu_stub_smoke_test.sv"
`include "npu_stub_rand_test.sv"
`include "npu_stub_corner_test.sv"
`include "npu_status_test.sv"
`include "sampler_status_test.sv"
`include "fw_test.sv"
`include "npu_bnn_base_test.sv"
`include "npu_bnn_smoke_test.sv"
`include "npu_bnn_rand_test.sv"
`include "npu_bnn_corner_test.sv"
`include "npu_bnn_status_test.sv"
endpackage
