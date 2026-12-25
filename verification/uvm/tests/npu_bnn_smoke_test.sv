// ============================================================================
// Test: npu_bnn_smoke_test
// One small fixed BNN job (C=3, G=2, D=3, as the BNN test of soc_tb):
// weight block in the data SRAM, inputs and result in the input SRAM.
//   ./run_soc_tb.sh uvm bnn +UVM_TESTNAME=npu_bnn_smoke_test
// ============================================================================
class npu_bnn_smoke_test extends npu_bnn_base_test;
   `uvm_component_utils(npu_bnn_smoke_test)

   function new(string name = "npu_bnn_smoke_test", uvm_component parent = null);
      super.new(name, parent);
   endfunction

   virtual task run_phase(uvm_phase phase);
      phase.raise_objection(this);
      `uvm_info(get_type_name(), "[TEST] one fixed BNN job", UVM_LOW)
      run_job("smoke_seq", make_job(3, 2, 3, 32'h1000_0800,
                                    cfg.SPLIT ? 32'h1001_0400 : 32'h1000_1400,
                                    cfg.SPLIT ? 32'h1001_1800 : 32'h1000_1C00));
      `uvm_info(get_type_name(), "[TEST] done", UVM_LOW)
      phase.drop_objection(this);
   endtask
endclass
