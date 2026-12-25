// ============================================================================
// Test: npu_bnn_status_test
// Directed test of the BNN registers and of the NPU status registers during
// BNN layer jobs (bnn_status_seq): identification and configuration, reset
// values, busy, done, the job counter, a start while busy, and the error
// flag and code of the read side for an input and a weight DMA error.
// Based on base_test, without the NPU scoreboard: the error jobs get DECERR
// responses on purpose, which npu_sb would report as failures. The results
// of the good jobs are checked by the sequence.
//   scripts/run.sh uvm +UVM_TESTNAME=npu_bnn_status_test
// ============================================================================
class npu_bnn_status_test extends base_test;
   `uvm_component_utils(npu_bnn_status_test)

   function new(string name = "npu_bnn_status_test", uvm_component parent = null);
      super.new(name, parent);
   endfunction

   virtual function void build_phase(uvm_phase phase);
      bnn_cfg cfg = bnn_cfg::type_id::create("cfg");
      if (!cfg.load(this))
        `uvm_fatal(get_type_name(), "this test needs the BNN accelerator in the NPU wrapper (a build without stub)")
      uvm_config_db#(bnn_cfg)::set(null, "*", "bnn_cfg", cfg);
      super.build_phase(phase);
   endfunction

   virtual task run_phase(uvm_phase phase);
      bnn_status_seq seq;

      phase.raise_objection(this);
      `uvm_info(get_type_name(), "[TEST] BNN registers and status", UVM_LOW)
      seq = bnn_status_seq::type_id::create("bnn_status_seq");
      seq.sb = env.scoreboard;
      seq.start(env.axi_agent.sequencer);
      `uvm_info(get_type_name(), $sformatf("%0d status check(s), %0d failed",
                                           seq.n_checks, seq.n_errors), UVM_LOW)
      phase.drop_objection(this);
   endtask
endclass
