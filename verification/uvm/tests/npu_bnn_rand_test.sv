// ============================================================================
// Test: npu_bnn_rand_test
// NUM_JOBS random BNN jobs (default 10): random layer size, placement, data
// patterns and thresholds (bnn_workload); every job checked by npu_sb.
// L1_PCT percent of the jobs (default 30) are first-layer jobs.
//   ./run_soc_tb.sh uvm bnn +UVM_TESTNAME=npu_bnn_rand_test +NUM_JOBS=20 +verilator+seed+3
// ============================================================================
class npu_bnn_rand_test extends npu_bnn_base_test;
   `uvm_component_utils(npu_bnn_rand_test)

   int unsigned num_jobs = 10;

   function new(string name = "npu_bnn_rand_test", uvm_component parent = null);
      super.new(name, parent);
   endfunction

   virtual function void build_phase(uvm_phase phase);
      super.build_phase(phase);
      void'($value$plusargs("NUM_JOBS=%d", num_jobs));
   endfunction

   virtual task run_phase(uvm_phase phase);
      phase.raise_objection(this);
      `uvm_info(get_type_name(), $sformatf("[TEST] %0d random BNN jobs", num_jobs), UVM_LOW)
      for (int unsigned j = 0; j < num_jobs; j++)
        run_job($sformatf("bnn_seq%0d", j));
      `uvm_info(get_type_name(), "[TEST] all jobs done", UVM_LOW)
      phase.drop_objection(this);
   endtask
endclass
