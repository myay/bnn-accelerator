// ============================================================================
// OVERLAY of Edge-MPSoC verification/uvm/env/npu_observer.sv @ 3e6960a
// (bnn-accelerator): hooks for accelerators, see the class comment
// ============================================================================
// ============================================================================
// Class: npu_observer
// Builds and fills npu_job by listening to both monitors, only collects
// Packages an npu job so that the model can compute based on that an the scoreboard can compare results
//
// Combines the bursts of the two NPU port monitors into NPU jobs:
//   cfg_export <- cfg_mon (register writes)
//   dat_export <- dat_mon (DMA reads and writes)
//   ap         -> one npu_job per completed job
// A job opens with the first DMA start (write of 1 to RDMA_CTRL or WDMA_CTRL)
// and is complete when both DMAs were started and all beats were seen.
// One job at a time (the DMAs hold one descriptor each).
//
// Accelerators that start their jobs differently (e.g. a start register and
// a descriptor generator that issues the read transfers itself) extend this
// class and override the three hooks reg_written(), job_complete() and
// job_overrun(); the test selects the subclass with a factory override.
// ============================================================================

// Two analysis inputs of the same type in one class need two imp classes
// with different write methods: write_cfg() and write_dat().
`uvm_analysis_imp_decl(_cfg)
`uvm_analysis_imp_decl(_dat)

class npu_observer extends uvm_component;
   `uvm_component_utils(npu_observer)

   // register offsets of the NPU wrapper (npu_wrapper_regs.rdl)
   localparam bit [15:0] RDMA_ADDR = 16'h00;
   localparam bit [15:0] RDMA_LEN  = 16'h04;
   localparam bit [15:0] RDMA_CTRL = 16'h08;
   localparam bit [15:0] WDMA_ADDR = 16'h0C;
   localparam bit [15:0] WDMA_LEN  = 16'h10;
   localparam bit [15:0] WDMA_CTRL = 16'h14;

   // receive from monitors (axi_mon_item)
   uvm_analysis_imp_cfg #(axi_mon_item, npu_observer) cfg_export;
   uvm_analysis_imp_dat #(axi_mon_item, npu_observer) dat_export;
   // broadcasts npu_job objects (to reference model and scoreboard)
   uvm_analysis_port    #(npu_job)                    ap;

   logic [31:0]		 regs[bit [15:0]];   // shadow: last value written per register
   npu_job      job;                // open job (null: none)
   int unsigned		 num_jobs;

   function new(string name = "npu_observer", uvm_component parent = null);
      super.new(name, parent);
   endfunction

   virtual function void build_phase(uvm_phase phase);
      super.build_phase(phase);
      cfg_export = new("cfg_export", this);
      dat_export = new("dat_export", this);
      ap         = new("ap", this);
   endfunction

   // ---- configuration port ----
   function void write_cfg(axi_mon_item t);
      bit [15:0] off;
      logic [31:0] val;
      if (!t.is_write) return;          // register reads change nothing
      off       = t.addr[15:0];         // offset inside the 64 KiB window
      val       = reg_value(t);
      regs[off] = val;
      reg_written(off, val);
   endfunction

   // ---- hooks for accelerators (override in a subclass) ----
   // a register was written: here the CPU-programmed DMA starts
   virtual function void reg_written(bit [15:0] off, logic [31:0] val);
      if (off == RDMA_CTRL && val[0]) start_dma(1'b0);
      if (off == WDMA_CTRL && val[0]) start_dma(1'b1);
   endfunction

   // all data of the job seen?
   virtual function bit job_complete(npu_job j);
      return j.complete();
   endfunction

   // more beats than the job can have?
   virtual function bit job_overrun(npu_job j);
      return j.rd_beats() > j.exp_beats(j.rdma_len) ||
             j.wr_beats() > j.exp_beats(j.wdma_len);
   endfunction

   // the open job, created on its first start
   function npu_job open_job();
      if (job == null) begin
         job            = npu_job::type_id::create($sformatf("job%0d", num_jobs));
         job.num        = num_jobs++;
         job.start_time = $time;
      end
      return job;
   endfunction

   // 32-bit register value of a write. The register blocks of the SoC take
   // data[31:0] for every address (erratum E3 in the TRM); the observer
   // models that behaviour. Virtual, so a fixed wrapper can override it.
   virtual function logic [31:0] reg_value(axi_mon_item t);
      return t.data[0][31:0];
   endfunction

   function logic [31:0] get_reg(bit [15:0] off);
      if (!regs.exists(off)) begin
         `uvm_error(get_name(), $sformatf("register 0x%02h used by a DMA start before it was written", off))
         return 'x;
      end
      return regs[off];
   endfunction

   function void start_dma(bit is_wdma);
      void'(open_job());
      if (!is_wdma) begin
         if (job.rd_started)
           `uvm_error(get_name(), $sformatf("RDMA started again before job %0d finished", job.num))
         job.rd_started = 1'b1;
         job.rdma_addr  = get_reg(RDMA_ADDR);
         job.rdma_len   = get_reg(RDMA_LEN);
      end else begin
         if (job.wr_started)
           `uvm_error(get_name(), $sformatf("WDMA started again before job %0d finished", job.num))
         job.wr_started = 1'b1;
         job.wdma_addr  = get_reg(WDMA_ADDR);
         job.wdma_len   = get_reg(WDMA_LEN);
      end
      job.regs = regs;                  // snapshot (accelerator registers too)
   endfunction

   // ---- data port ----
   function void write_dat(axi_mon_item t);
      if (job == null) begin
         `uvm_error(get_name(), {"DMA traffic outside a job: ", t.convert2string()})
         return;
      end
      if (t.is_write) job.wr.push_back(t);
      else            job.rd.push_back(t);

      if (job_overrun(job))
        `uvm_error(get_name(), {"more DMA beats than programmed: ", job.convert2string()})

      if (job_complete(job)) begin
         job.end_time = $time;
         `uvm_info(get_name(), job.convert2string(), UVM_MEDIUM)
         ap.write(job);
	 // tell npu_job_seq that all beats were seen (cross-check of REG_WDMA_STATUS.done)
         uvm_event_pool::get_global("npu_job_done").trigger(job);

         job = null;
      end
   endfunction

   // end of test: no job may be left half done
   virtual function void check_phase(uvm_phase phase);
      super.check_phase(phase);
      if (job != null)
        `uvm_error(get_name(), {"job not finished at the end of the test: ", job.convert2string()})
      `uvm_info(get_name(), $sformatf("%0d job(s) observed", num_jobs), UVM_LOW)
   endfunction
endclass
