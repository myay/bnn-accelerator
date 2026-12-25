// ============================================================================
// Sequence: bnn_job_seq
// One BNN layer job through the CPU AXI agent, as firmware would do it
// (modules/bnn_core/README.md, "Registers"):
//   1. weight block and inputs into the SRAMs (bnn_workload memory images)
//   2. C, G, D, WADDR, XADDR, write DMA (result address, length, start),
//      then BNN_CTRL.start: the descriptor generator issues the reads
//   3. wait for completion (event of bnn_observer) or timeout
// Extends npu_job_seq: only prepare(), write_data() and program_job() differ.
// The workload is randomized here unless the test sets 'bwl' before start().
// ============================================================================
class bnn_job_seq extends npu_job_seq;
   `uvm_object_utils(bnn_job_seq)

   bnn_workload bwl;      // the job to run (null: randomize a new one)
   bnn_cfg      cfg;      // hardware configuration (from uvm_config_db if null)

   function new(string name = "bnn_job_seq");
      super.new(name);
      timeout = 500us;
   endfunction

   virtual function string describe();
      return bwl.convert2string();
   endfunction

   virtual function void prepare();
      if (cfg == null && !uvm_config_db#(bnn_cfg)::get(null, "", "bnn_cfg", cfg))
        `uvm_fatal(get_type_name(), "bnn_cfg not found in uvm_config_db")
      if (bwl == null) begin
         bwl = bnn_workload::type_id::create("bwl");
         bwl.set_cfg(cfg);
         if (!bwl.randomize())
           `uvm_fatal(get_type_name(), {get_name(), ": randomization of the BNN workload failed"})
      end
   endfunction

   virtual task write_data();
      foreach (bwl.wwords[k]) write(bwl.waddr + 8*k, bwl.wwords[k]);
      foreach (bwl.xwords[k]) write(bwl.xaddr + 8*k, bwl.xwords[k]);
   endtask

   virtual task program_job();
      write(NPU_BASE + 'h18, bwl.C);
      write(NPU_BASE + 'h1C, bwl.G);
      write(NPU_BASE + 'h20, bwl.D);
      write(NPU_BASE + 'h28, bwl.waddr);      // weight block
      write(NPU_BASE + 'h2C, bwl.xaddr);      // inputs
      write(NPU_BASE + 'h0C, bwl.dst);        // WDMA_ADDR
      write(NPU_BASE + 'h10, bwl.obytes);     // WDMA_LEN (bytes)
      write(NPU_BASE + 'h14, 1);              // WDMA start
      write(NPU_BASE + 'h30, 1);              // BNN start
   endtask
endclass
