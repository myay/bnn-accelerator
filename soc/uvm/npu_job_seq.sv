// ============================================================================
// OVERLAY of Edge-MPSoC verification/uvm/agents/cpu_axi_agent/sequences/
// npu_job_seq.sv @ 3e6960a (bnn-accelerator): the same job flow, split into
// virtual steps, so that an accelerator with other data or registers extends
// this class and overrides only what differs (bnn_job_seq):
//   prepare() -> write_data() -> [status idle] -> program_job() ->
//   [poll REG_WDMA_STATUS, cross-check, both status registers, clear done]
// describe() gives the job description for the messages.
// ============================================================================
// Sequence: npu_job_seq
// Runs one NPU job through the CPU AXI agent, as firmware would:
//   1. write the input data into the data SRAM
//   2. program the read DMA and the write DMA (6 register writes)
//   3. poll REG_WDMA_STATUS until done = 1, check that both DMAs finished
//      without error, then clear done in both status registers (write 1)
// The workload is randomized here unless the test sets 'wl' before start().
// Cross-check: when the status register reports done, npu_observer must
// have seen all DMA beats of the job already (global event "npu_job_done").
// A done before that would mean the status lies about the end of the job.
// ============================================================================
class npu_job_seq extends npu_reg_seq;
   `uvm_object_utils(npu_job_seq)

   npu_workload wl;              // the job to run (null: randomize a new one)

   function new(string name = "npu_job_seq");
      super.new(name);
   endfunction

   // a short description of the job for messages
   virtual function string describe();
      return wl.convert2string();
   endfunction

   // 0. the workload: random unless the test set 'wl'
   virtual function void prepare();
      if (wl == null) begin
         wl = npu_workload::type_id::create("wl");
         if (!wl.randomize())
           `uvm_fatal(get_type_name(), {get_name(), ": randomization of the workload failed"})
      end
   endfunction

   // 1. input data into the data SRAM
   virtual task write_data();
      foreach (wl.data[i])
        write(wl.src_addr + 8*i, wl.data[i]);
   endtask

   // 2. registers: read DMA, then write DMA (as in the smoke test)
   virtual task program_job();
      write(RDMA_ADDR, wl.src_addr);
      write(RDMA_LEN,  wl.len);
      write(RDMA_CTRL, 1);
      write(WDMA_ADDR, wl.dst_addr);
      write(WDMA_LEN,  wl.len);
      write(WDMA_CTRL, 1);
   endtask

   virtual task body();
      uvm_event    done_ev = uvm_event_pool::get_global("npu_job_done");
      logic [31:0] st, rd_st;
      bit	   ok;

      prepare();
      `uvm_info(get_type_name(), {get_name(), ": ", describe()}, UVM_LOW)

      // 1. input data
      write_data();

      // the previous job must be finished before a new one starts
      status(RDMA_STATUS, rd_st);
      status(WDMA_STATUS, st);
      if (rd_st[ST_BUSY] !== 1'b0 || st[ST_BUSY] !== 1'b0)
        `uvm_error(get_type_name(), {get_name(), ": NPU busy before the start: RDMA ",
                                     status2string(rd_st), ", WDMA ", status2string(st)})

      // clear the event before the job can complete (for the cross-check)
      done_ev.reset();

      // 2. registers: start the job
      program_job();

      // 3. wait for done in REG_WDMA_STATUS
      wait_done(st, ok);
      if (!ok) begin
         `uvm_error(get_type_name(), $sformatf("%s: job did not complete within %0t (%s): %s",
                                               get_name(), timeout, status2string(st), describe()))
         return;
      end
      if (!done_ev.is_on())
        `uvm_error(get_type_name(), $sformatf("%s: status done, but the observer has not seen all DMA beats yet: %s",
                                              get_name(), describe()))
      // both DMAs: busy = 0, done = 1, error = 0, err_code = 0 (8'h02);
      // the RDMA finishes before the WDMA, so its done must be set already
      status(RDMA_STATUS, rd_st);
      if (rd_st[7:0] !== 8'h02)
        `uvm_error(get_type_name(), {get_name(), ": unexpected RDMA status after the job: ", status2string(rd_st)})
      if (st[7:0] !== 8'h02)
        `uvm_error(get_type_name(), {get_name(), ": unexpected WDMA status after the job: ", status2string(st)})

      // clear done for the next job (write 1 to clear)
      write(RDMA_STATUS, 1 << ST_DONE);
      write(WDMA_STATUS, 1 << ST_DONE);
   endtask
endclass
