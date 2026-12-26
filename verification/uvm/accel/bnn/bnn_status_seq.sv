// ============================================================================
// Sequence: bnn_status_seq
// Directed checks of the BNN registers and of the NPU status registers
// during BNN layer jobs (soc/regs/npu_wrapper_regs.rdl):
//   1. reset: REG_BNN_ID, _CONFIG (M, N, first-layer unit), _LIMITS (R,
//      XB_DEPTH), C/G/D = 1, _MODE = 0, _L1_* = the Fashion-MNIST first
//      layer (28 x 28, 3x3, pad 1, pool 2, 14 x 14 x 64), _L1_LIMITS,
//      REG_BNN_STATUS = 0, both DMA status registers 0
//   2. a job: right after the start, REG_BNN_STATUS.busy = 1 and the read
//      side busy (REG_RDMA_STATUS.busy); a second start while busy is
//      ignored; at the end both status registers done, busy 0, no error,
//      one more job in REG_BNN_STATUS.jobs, result correct
//   3. input DMA error: inputs in the Exec SRAM, which the NPU input port
//      cannot reach -> DECERR: REG_RDMA_STATUS error = 1, err_code = 5; the
//      write side has no error, the job still completes
//   4. weight DMA error: weight block in the Exec SRAM (not reachable for the
//      NPU data port) -> the same in REG_RDMA_STATUS
//   5. done left set by software is cleared by the next BNN start (read
//      side) and the next WDMA start (write side)
// Extends npu_status_seq (check and status helpers).
// ============================================================================
class bnn_status_seq extends npu_status_seq;
   `uvm_object_utils(bnn_status_seq)

   bnn_cfg        cfg;
   axi_scoreboard sb;       // set by the test: golden model of the SRAMs
   int unsigned   jobs;     // expected value of REG_BNN_STATUS.jobs

   function new(string name = "bnn_status_seq");
      super.new(name);
      timeout = 500us;
   endfunction

   // 32-bit register of the NPU wrapper
   task rd32(bit [15:0] off, output logic [31:0] v);
      logic [63:0] d;
      read(NPU_BASE + off, d);
      v = d[31:0];
   endtask

   function void check_val(string step, string what, logic [31:0] got, logic [31:0] exp);
      n_checks++;
      if (got !== exp) begin
         n_errors++;
         `uvm_error(get_type_name(), $sformatf("%s: %s = 0x%08h, expected 0x%08h", step, what, got, exp))
      end else
        `uvm_info(get_type_name(), $sformatf("%s: %s = 0x%08h (ok)", step, what, got), UVM_LOW)
   endfunction

   // a directed job with random data
   function bnn_workload make(int unsigned C, int unsigned G, int unsigned D,
                              bit [31:0] waddr, bit [31:0] xaddr, bit [31:0] dst);
      bnn_workload wl = bnn_workload::type_id::create("wl");
      wl.set_cfg(cfg);
      wl.C = C;  wl.G = G;  wl.D = D;
      wl.waddr = waddr;  wl.xaddr = xaddr;  wl.dst = dst;
      wl.wpat = BPAT_RANDOM;  wl.xpat = BPAT_RANDOM;  wl.thr_mode = THR_MEAN;
      wl.post_randomize();
      return wl;
   endfunction

   // data into the memories (only where a memory is: an error job places
   // weights or inputs in the Exec SRAM, the data are then not needed)
   task load(bnn_workload wl);
      if (wl.waddr >= bnn_cfg::DATA_SRAM) foreach (wl.wwords[k]) write(wl.waddr + 8*k, wl.wwords[k]);
      if (wl.xaddr >= bnn_cfg::DATA_SRAM) foreach (wl.xwords[k]) write(wl.xaddr + 8*k, wl.xwords[k]);
   endtask

   // layer, addresses, write DMA, start
   task start_bnn(bnn_workload wl);
      write(NPU_BASE + bnn_cfg::REG_C,     wl.C);
      write(NPU_BASE + bnn_cfg::REG_G,     wl.G);
      write(NPU_BASE + bnn_cfg::REG_D,     wl.D);
      write(NPU_BASE + bnn_cfg::REG_WADDR, wl.waddr);
      write(NPU_BASE + bnn_cfg::REG_XADDR, wl.xaddr);
      write(WDMA_ADDR, wl.dst);
      write(WDMA_LEN,  wl.obytes);
      write(WDMA_CTRL, 1);
      write(NPU_BASE + bnn_cfg::REG_CTRL,  1);
   endtask

   // the result in memory against the golden model (WS: for g: for d: M
   // bits, padding bits 0). The DMA wrote the result, so the SoC scoreboard
   // is told the expected words first (dma_write) and compares the reads too.
   task check_result(string step, bnn_workload wl);
      int unsigned nbits = wl.G * cfg.M * wl.D, bad = 0;
      logic [63:0] w, e;
      for (int unsigned k = 0; k < (nbits + 63) / 64; k++) begin
         for (int b = 0; b < 64; b++) begin
            int unsigned idx = 64 * k + b, g, d, i;
            e[b] = 1'b0;
            if (idx < nbits) begin
               g = idx / (cfg.M * wl.D);  d = (idx / cfg.M) % wl.D;  i = idx % cfg.M;
               e[b] = wl.popcnt(g * cfg.M + i, d) > wl.T[g * cfg.M + i];
            end
         end
         if (sb != null) sb.dma_write(wl.dst + 8*k, e);
         read(wl.dst + 8*k, w);
         for (int b = 0; b < 64; b++) if (w[b] !== e[b]) bad++;
      end
      check_val(step, "wrong result bits", bad, 0);
   endtask

   task check_jobs(string step);
      logic [31:0] st;
      rd32(bnn_cfg::REG_STATUS, st);
      check_val(step, "REG_BNN_STATUS", st, {16'(jobs), 15'h0, 1'b0});
   endtask

   virtual task body();
      logic [31:0] idle_st = exp_status(0, 0, 0, ERR_NONE);
      logic [31:0] done_st = exp_status(0, 1, 0, ERR_NONE);
      logic [31:0] v;
      bnn_workload wl;

      if (cfg == null && !uvm_config_db#(bnn_cfg)::get(null, "", "bnn_cfg", cfg))
        `uvm_fatal(get_type_name(), "bnn_cfg not found in uvm_config_db")
      jobs = 0;

      // 1. identification, configuration, reset values
      rd32(bnn_cfg::REG_ID, v);      check_val("1 reset", "REG_BNN_ID", v, 32'h0201_424E);
      rd32(bnn_cfg::REG_CONFIG, v);  check_val("1 reset", "REG_BNN_CONFIG", v, {4'h0, 8'd2, 12'(cfg.N), 8'(cfg.M)});
      rd32(bnn_cfg::REG_LIMITS, v);  check_val("1 reset", "REG_BNN_LIMITS", v, {12'h0, 12'(cfg.XB_DEPTH), 8'(cfg.R)});
      rd32(bnn_cfg::REG_C, v);       check_val("1 reset", "REG_BNN_CHUNKS", v, 1);
      rd32(bnn_cfg::REG_G, v);       check_val("1 reset", "REG_BNN_GROUPS", v, 1);
      rd32(bnn_cfg::REG_D, v);       check_val("1 reset", "REG_BNN_COLS", v, 1);
      rd32(bnn_cfg::REG_MODE, v);    check_val("1 reset", "REG_BNN_MODE", v, 0);
      begin
         bnn_cfg::l1_shape_t f = '{W: 28, H: 28, CIN: 1, KH: 3, KW: 3, S: 1, PT: 1, PL: 1, Z: 2,
                                   WO: 14, HO: 14, COUT: 64, SGN: 0};
         rd32(bnn_cfg::REG_L1_SIZE, v);   check_val("1 reset", "REG_BNN_L1_SIZE", v, bnn_cfg::l1_size(f));
         rd32(bnn_cfg::REG_L1_OUT, v);    check_val("1 reset", "REG_BNN_L1_OUT", v, bnn_cfg::l1_out(f));
         rd32(bnn_cfg::REG_L1_CONV, v);   check_val("1 reset", "REG_BNN_L1_CONV", v, bnn_cfg::l1_conv(f));
         rd32(bnn_cfg::REG_L1_CHAN, v);   check_val("1 reset", "REG_BNN_L1_CHAN", v, bnn_cfg::l1_chan(f));
         rd32(bnn_cfg::REG_L1_LIMITS, v); check_val("1 reset", "REG_BNN_L1_LIMITS", v,
                                                    {16'(bnn_cfg::L1_PB / cfg.M), 16'(bnn_cfg::L1_LB)});
      end
      check_jobs("1 reset");
      expect_status("1 reset", idle_st, idle_st);

      // 2. a job of several groups: busy during the job, second start ignored
      wl = make(4, 4, 16, bnn_cfg::DATA_SRAM + 'h1000, bnn_cfg::INPUT_SRAM, bnn_cfg::DATA_SRAM + 'h8_0000);
      load(wl);
      start_bnn(wl);
      rd32(bnn_cfg::REG_STATUS, v);   check_val("2 running", "REG_BNN_STATUS.busy", v[0], 1);
      status(RDMA_STATUS, v);         check_val("2 running", "REG_RDMA_STATUS.busy (read side)", v[ST_BUSY], 1);
      write(NPU_BASE + bnn_cfg::REG_CTRL, 1);           // ignored: a job is running
      finish_job("2 job done", done_st, done_st);
      jobs++;
      check_jobs("2 job done");
      check_result("2 job done", wl);
      clear(CLR);

      // 3. input DMA error: inputs not reachable for the input port
      wl = make(2, 2, 4, bnn_cfg::DATA_SRAM + 'h1000, EXEC, bnn_cfg::DATA_SRAM + 'h8_0000);
      load(wl);
      start_bnn(wl);
      finish_job("3 input DECERR", exp_status(0, 1, 1, ERR_RD_DECERR), done_st);
      jobs++;
      check_jobs("3 input DECERR");
      clear(CLR);
      expect_status("3 done and error cleared", exp_status(0, 0, 0, ERR_RD_DECERR), idle_st);

      // 4. weight DMA error: weight block not reachable for the data port
      wl = make(2, 2, 4, EXEC, bnn_cfg::INPUT_SRAM, bnn_cfg::DATA_SRAM + 'h8_0000);
      load(wl);
      start_bnn(wl);
      finish_job("4 weight DECERR", exp_status(0, 1, 1, ERR_RD_DECERR), done_st);
      jobs++;
      check_jobs("4 weight DECERR");
      clear(CLR);

      // 5. a good job, done left set; the next job clears it at its start
      wl = make(2, 2, 4, bnn_cfg::DATA_SRAM + 'h1000, bnn_cfg::INPUT_SRAM, bnn_cfg::DATA_SRAM + 'h8_0000);
      load(wl);
      start_bnn(wl);
      finish_job("5 job, done left set", done_st, done_st);
      jobs++;
      wl = make(8, 4, 32, bnn_cfg::DATA_SRAM + 'h1000, bnn_cfg::INPUT_SRAM, bnn_cfg::DATA_SRAM + 'h8_0000);
      load(wl);
      start_bnn(wl);
      expect_status("5 next start clears done", exp_status(1, 0, 0, ERR_NONE), exp_status(1, 0, 0, ERR_NONE));
      finish_job("5 long job done", done_st, done_st);
      jobs++;
      check_jobs("5 long job done");
      check_result("5 long job done", wl);
      clear(1 << ST_DONE);
   endtask
endclass
