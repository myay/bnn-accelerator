// ============================================================================
// Class: bnn_observer
// npu_observer for the BNN core. A BNN job is started by the CPU with
//   C, G, D, WADDR, XADDR, write DMA (WDMA_ADDR, WDMA_LEN, WDMA_CTRL), BNN_CTRL
// and the descriptor generator issues the read transfers itself, so the job
// rule differs from the CPU-programmed read DMA of the base class:
//   start:    WDMA_CTRL (base class) and the write of 1 to BNN_CTRL
//   complete: both started and all result beats written (the last result
//             word needs all inputs, so all reads are done by then)
//   overrun:  more result beats than WDMA_LEN
// The registers of the job are taken at the BNN start (job.regs).
// ============================================================================
class bnn_observer extends npu_observer;
   `uvm_component_utils(bnn_observer)

   localparam bit [15:0] BNN_CTRL = bnn_cfg::REG_CTRL;

   function new(string name = "bnn_observer", uvm_component parent = null);
      super.new(name, parent);
   endfunction

   virtual function void reg_written(bit [15:0] off, logic [31:0] val);
      npu_job j;
      if (off == RDMA_CTRL && val[0])
        `uvm_error(get_name(), "RDMA_CTRL written during a BNN test: the descriptor generator drives the read DMA")
      if (off == WDMA_CTRL && val[0]) start_dma(1'b1);
      if (off == BNN_CTRL && val[0]) begin
         j = open_job();
         if (j.rd_started)
           `uvm_error(get_name(), $sformatf("BNN started again before job %0d finished", j.num))
         j.rd_started = 1'b1;          // reads come from the descriptor generator
         j.rdma_addr  = 0;             // no CPU-programmed read transfer
         j.rdma_len   = 0;
         j.regs       = regs;          // snapshot: C, G, D, addresses
      end
   endfunction

   virtual function bit job_complete(npu_job j);
      return j.rd_started && j.wr_started && j.wr_beats() == j.exp_beats(j.wdma_len);
   endfunction

   virtual function bit job_overrun(npu_job j);
      return j.wr_beats() > j.exp_beats(j.wdma_len);
   endfunction
endclass
