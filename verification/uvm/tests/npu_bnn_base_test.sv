// ============================================================================
// Class: npu_bnn_base_test
// Common base of the BNN tests: the NPU checking path of npu_base_test with
// the BNN classes selected by factory overrides:
//   npu_ref_model  -> bnn_ref_model   (expected result from W, X, T)
//   npu_observer   -> bnn_observer    (BNN start register, generator reads)
//   npu_scoreboard -> bnn_scoreboard  (read side of the descriptor generator)
//   npu_coverage   -> bnn_coverage    (layer size, result, placement)
// A third AXI monitor (dx_mon) watches the second read port of the NPU (the
// input DMA) and feeds the observer like the data port.
// The hardware configuration comes from the testbench (bnn_cfg); the tests
// need a BNN build: scripts/run.sh uvm +UVM_TESTNAME=npu_bnn_..._test
// ============================================================================
class npu_bnn_base_test extends npu_base_test;
   `uvm_component_utils(npu_bnn_base_test)

   bnn_cfg          cfg;
   axi_port_monitor dx_mon;   // second read port of the NPU (input DMA)
   int unsigned     l1_pct = 30;   // random jobs: first-layer jobs in percent (+L1_PCT=)

   function new(string name = "npu_bnn_base_test", uvm_component parent = null);
      super.new(name, parent);
   endfunction

   virtual function void build_phase(uvm_phase phase);
      cfg = bnn_cfg::type_id::create("cfg");
      if (!cfg.load(this))
        `uvm_fatal(get_type_name(), "this test needs the BNN accelerator in the NPU wrapper (a build without stub)")
      if (cfg.N < 64)
        `uvm_fatal(get_type_name(), "the descriptor generator needs N >= 64")
      `uvm_info(get_type_name(), {"BNN core: ", cfg.name(), " (", cfg.convert2string(), ")"}, UVM_LOW)
      uvm_config_db#(bnn_cfg)::set(null, "*", "bnn_cfg", cfg);
      void'($value$plusargs("L1_PCT=%d", l1_pct));

      set_type_override_by_type(npu_ref_model::get_type(),  bnn_ref_model::get_type());
      set_type_override_by_type(npu_observer::get_type(),   bnn_observer::get_type());
      set_type_override_by_type(npu_scoreboard::get_type(), bnn_scoreboard::get_type());
      set_type_override_by_type(npu_coverage::get_type(),   bnn_coverage::get_type());
      super.build_phase(phase);

      begin
         virtual axi_mon_if dx_vif;
         if (!uvm_config_db#(virtual axi_mon_if)::get(this, "", "npu_dx_vif", dx_vif))
           `uvm_fatal(get_type_name(), "npu_dx_vif not found")
         uvm_config_db#(virtual axi_mon_if)::set(this, "dx_mon", "vif", dx_vif);
         dx_mon = axi_port_monitor::type_id::create("dx_mon", this);
      end
   endfunction

   virtual function void connect_phase(uvm_phase phase);
      super.connect_phase(phase);
      dx_mon.ap.connect(observer.dat_export);   // both data ports feed one job
   endfunction

   // one job: random (wl == null) or the given workload
   task run_job(string name, bnn_workload wl = null);
      bnn_job_seq seq = bnn_job_seq::type_id::create(name);
      seq.cfg = cfg;
      seq.bwl = wl;
      seq.l1_pct = l1_pct;
      seq.start(env.axi_agent.sequencer);
   endtask

   // a directed workload: size, placement, data kinds; data generated here
   function bnn_workload make_job(int unsigned C, int unsigned G, int unsigned D,
                                  bit [31:0] waddr, bit [31:0] xaddr, bit [31:0] dst,
                                  bnn_pattern_e wpat = BPAT_RANDOM, bnn_pattern_e xpat = BPAT_RANDOM,
                                  bnn_thr_e thr = THR_MEAN);
      bnn_workload wl = bnn_workload::type_id::create("wl");
      wl.set_cfg(cfg);
      wl.C = C;  wl.G = G;  wl.D = D;
      wl.waddr = waddr;  wl.xaddr = xaddr;  wl.dst = dst;
      wl.wpat = wpat;  wl.xpat = xpat;  wl.thr_mode = thr;
      wl.post_randomize();
      return wl;
   endfunction

   // a directed first-layer job: parameters at the start of the data SRAM,
   // image in the input SRAM (or after the parameters), result at +64 KiB.
   // WO/HO = 0: output size of the convolution ("same" padding with PT/PL)
   function bnn_workload make_l1_job(int unsigned W, int unsigned H, int unsigned CIN,
                                     int unsigned K, int unsigned S, int unsigned P,
                                     int unsigned Z, int unsigned COUT, bit SGN = 0,
                                     bnn_pattern_e wpat = BPAT_RANDOM, bnn_pattern_e xpat = BPAT_RANDOM,
                                     bnn_thr_e thr = THR_MEAN, int unsigned KW = 0,
                                     int unsigned WO = 0, int unsigned HO = 0);
      bnn_workload wl = bnn_workload::type_id::create("wl");
      wl.set_cfg(cfg);
      wl.l1 = 1;
      wl.L = '{W: W, H: H, CIN: CIN, KH: K, KW: (KW != 0) ? KW : K, S: S, PT: P, PL: P, Z: Z,
               WO: WO, HO: HO, COUT: COUT, SGN: SGN};
      if (WO == 0) wl.L.WO = bnn_cfg::l1_osize(W, wl.L.KW, S, P, Z);
      if (HO == 0) wl.L.HO = bnn_cfg::l1_osize(H, K, S, P, Z);
      if (!cfg.l1_ok(wl.L)) `uvm_fatal(get_type_name(), "directed first-layer job outside the limits of the unit")
      wl.C = 1;  wl.G = 1;  wl.D = 1;
      wl.waddr = cfg.DATA_SRAM;
      wl.xaddr = cfg.SPLIT ? cfg.INPUT_SRAM : cfg.DATA_SRAM + 'h4000;
      wl.dst   = cfg.DATA_SRAM + 'h1_0000;
      wl.wpat = wpat;  wl.xpat = xpat;  wl.thr_mode = thr;
      wl.post_randomize();
      return wl;
   endfunction

   // a directed workload placed automatically: weight block at the start of
   // the data SRAM (+ woff), inputs after it (split: at the start of the input
   // SRAM), result after the inputs, or after the weight block (dst_data = 1).
   // Stops the test if the job does not fit into the SRAMs.
   function bnn_workload place_job(int unsigned C, int unsigned G, int unsigned D,
                                   bnn_pattern_e wpat = BPAT_RANDOM, bnn_pattern_e xpat = BPAT_RANDOM,
                                   bnn_thr_e thr = THR_MEAN, bit [31:0] woff = 0, bit dst_data = 0);
      bit [31:0]   waddr, xaddr, dst, wend, xend, oend;
      int unsigned wb, xb, ob;
      wb = cfg.wchunks(C, G) * cfg.wpc() * 8;
      xb = cfg.xchunks(C, D) * cfg.wpc() * 8;
      ob = cfg.owords(G, D) * 8;
      waddr = cfg.DATA_SRAM + woff;
      xaddr = cfg.SPLIT ? cfg.INPUT_SRAM : waddr + wb;
      dst   = dst_data ? ((cfg.SPLIT ? waddr : xaddr) + (cfg.SPLIT ? wb : xb)) : xaddr + xb;
      wend  = cfg.DATA_SRAM + cfg.DATA_SIZE;
      xend  = cfg.SPLIT ? cfg.INPUT_SRAM + cfg.INPUT_SIZE : wend;
      oend  = (dst >= cfg.INPUT_SRAM) ? cfg.INPUT_SRAM + cfg.INPUT_SIZE : wend;
      if (waddr + wb > wend || xaddr + xb > xend || dst + ob > oend)
        `uvm_fatal(get_type_name(), $sformatf("corner job C=%0d G=%0d D=%0d does not fit into the SRAMs (%s)",
                                              C, G, D, cfg.name()))
      return make_job(C, G, D, waddr, xaddr, dst, wpat, xpat, thr);
   endfunction
endclass
