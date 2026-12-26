// ============================================================================
// Sequence: bnn_job_seq
// One BNN layer job through the CPU AXI agent, as firmware would do it
// (rtl/README.md, "Registers"):
//   1. weight block and inputs into the SRAMs (bnn_workload memory images);
//      first-layer job: parameters and image, REG_BNN_MODE and _L1_*
//   2. C, G, D, WADDR, XADDR, write DMA (result address, length, start),
//      then BNN_CTRL.start: the descriptor generator issues the reads
//   3. poll REG_WDMA_STATUS until done, check both status registers, clear
//      done (npu_job_seq), cross-checked with the event of bnn_observer
// Extends npu_job_seq: only describe(), prepare(), write_data() and
// program_job() differ.
// The workload is randomized here unless the test sets 'bwl' before start().
// ============================================================================
class bnn_job_seq extends npu_job_seq;
   `uvm_object_utils(bnn_job_seq)

   bnn_workload bwl;      // the job to run (null: randomize a new one)
   bnn_cfg      cfg;      // hardware configuration (from uvm_config_db if null)
   int unsigned l1_pct;   // random workload: percentage of first-layer jobs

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
         bwl.l1_pct = l1_pct;
         if (!bwl.randomize())
           `uvm_fatal(get_type_name(), {get_name(), ": randomization of the BNN workload failed"})
      end
      // first-layer job: one cycle (10 ns) per 8 taps of M channels; four
      // times that, and at least the default
      if (bwl.l1) begin
         longint unsigned cyc = longint'(bwl.L.WO) * bwl.L.HO * bwl.L.Z * bwl.L.Z *
                                ((bwl.L.COUT + cfg.M - 1) / cfg.M) * bnn_cfg::l1_tg(bwl.L);
         if (cyc * 40ns > timeout) timeout = cyc * 40ns;
      end
   endfunction

   virtual task write_data();
      foreach (bwl.wwords[k]) write(bwl.waddr + 8*k, bwl.wwords[k]);
      foreach (bwl.xwords[k]) write(bwl.xaddr + 8*k, bwl.xwords[k]);
   endtask

   virtual task program_job();
      write(NPU_BASE + bnn_cfg::REG_MODE,  {31'b0, bwl.l1});   // kind of job
      if (bwl.l1) begin
         write(NPU_BASE + bnn_cfg::REG_L1_SIZE, bnn_cfg::l1_size(bwl.L));
         write(NPU_BASE + bnn_cfg::REG_L1_OUT,  bnn_cfg::l1_out(bwl.L));
         write(NPU_BASE + bnn_cfg::REG_L1_CONV, bnn_cfg::l1_conv(bwl.L));
         write(NPU_BASE + bnn_cfg::REG_L1_CHAN, bnn_cfg::l1_chan(bwl.L));
      end
      write(NPU_BASE + bnn_cfg::REG_C,     bwl.C);
      write(NPU_BASE + bnn_cfg::REG_G,     bwl.G);
      write(NPU_BASE + bnn_cfg::REG_D,     bwl.D);
      write(NPU_BASE + bnn_cfg::REG_WADDR, bwl.waddr);   // weight block
      write(NPU_BASE + bnn_cfg::REG_XADDR, bwl.xaddr);   // inputs
      write(WDMA_ADDR, bwl.dst);
      write(WDMA_LEN,  bwl.obytes);                      // bytes
      write(WDMA_CTRL, 1);                               // write DMA start
      write(NPU_BASE + bnn_cfg::REG_CTRL,  1);           // BNN start
   endtask
endclass
