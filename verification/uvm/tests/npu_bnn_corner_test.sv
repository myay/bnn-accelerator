// ============================================================================
// Test: npu_bnn_corner_test
// Directed BNN jobs for the limits of the core and of the memory layout that
// random jobs reach rarely. The sizes follow the configuration (bnn_cfg),
// so the test runs on every layout candidate:
//   smallest job; largest weight block (C = cmax), across 4 KiB; largest D
//   (WS: all R accumulators; with the input buffer: C * D = XB_DEPTH);
//   8 groups with the result in the data SRAM; partial last result word;
//   thresholds at the decision boundary (popcount == T) and the extremes
//   (all results 1, all 0, popcount 0 with T = 0).
//   First-layer unit: the Fashion-MNIST layer (28x28, 64 channels, pool),
//   the smallest job, full width, odd size with pooling (last row and column
//   dropped), the tallest image, thresholds at the boundary and the extremes,
//   the largest and smallest sums (all pixels 255); then a core job again.
//   ./run_soc_tb.sh uvm bnn +UVM_TESTNAME=npu_bnn_corner_test
// ============================================================================
class npu_bnn_corner_test extends npu_bnn_base_test;
   `uvm_component_utils(npu_bnn_corner_test)

   function new(string name = "npu_bnn_corner_test", uvm_component parent = null);
      super.new(name, parent);
   endfunction

   virtual task run_phase(uvm_phase phase);
      int unsigned cm = cfg.cmax(), dm = cfg.dmax(), wb, woff, cfull;
      phase.raise_objection(this);
      `uvm_info(get_type_name(), {"[TEST] directed corner-case BNN jobs, ", cfg.name()}, UVM_LOW)

      // largest weight block, placed so that its middle lies on a 4 KiB
      // boundary (offset from the start of the data SRAM)
      wb = cfg.wchunks(cm, 1) * cfg.wpc() * 8;
      woff = (((wb / 2) + 32'hFFF) & ~32'hFFF) - wb / 2;
      // C for the largest D: input buffer full, or C = 2 without input buffer
      cfull = cfg.XBUF ? cfg.XB_DEPTH / dm : 2;

      run_job("smallest",  place_job(1,     1, 1));
      run_job("max_wblk",  place_job(cm,    1, 4, BPAT_RANDOM, BPAT_RANDOM, THR_MEAN, woff & ~32'h7));
      run_job("max_d",     place_job(cfull, 2, dm));
      run_job("groups8",   place_job(2,     8, 5, BPAT_RANDOM, BPAT_RANDOM, THR_MEAN, 0, 1));
      run_job("partial",   place_job(5,     1, 3));                       // M*3 result bits: < 64
      run_job("thr_exact", place_job(6,     4, 16, BPAT_RANDOM, BPAT_RANDOM, THR_EXACT)); // popcount == T -> 0
      run_job("all_one",   place_job(3,     2, 7,  BPAT_ZERO,   BPAT_ZERO,   THR_MIN));   // popcount = C*N > 0
      run_job("all_zero",  place_job(3,     2, 7,  BPAT_RANDOM, BPAT_RANDOM, THR_MAX));   // popcount <= C*N = T
      run_job("pc_zero",   place_job(2,     1, 4,  BPAT_ONES,   BPAT_ZERO,   THR_MIN));   // 0 > 0 is false
      // first-layer unit
      run_job("l1_fmnist", make_l1_job(28, 28, 64, 1));
      run_job("l1_tiny",   make_l1_job(1,  1,  1,  0));
      run_job("l1_full_w", make_l1_job(cfg.L1_W_MAX, 9, 64, 0));
      run_job("l1_odd",    make_l1_job(5,  7,  13, 1));
      run_job("l1_tall",   make_l1_job(cfg.L1_W_MAX, cfg.L1_H_MAX, cfg.M, 1));
      run_job("l1_exact",  make_l1_job(11, 6,  64, 0, BPAT_RANDOM, BPAT_RANDOM, THR_EXACT));
      run_job("l1_one",    make_l1_job(7,  4,  64, 1, BPAT_RANDOM, BPAT_RANDOM, THR_MIN));
      run_job("l1_zero",   make_l1_job(7,  4,  64, 1, BPAT_RANDOM, BPAT_RANDOM, THR_MAX));
      run_job("l1_maxsum", make_l1_job(6,  6,  64, 0, BPAT_ONES,   BPAT_ONES,   THR_EXACT));   // s up to +2295
      run_job("l1_minsum", make_l1_job(6,  6,  64, 0, BPAT_ZERO,   BPAT_ONES,   THR_EXACT));   // s down to -2295
      run_job("core_again", place_job(3,    2, 7));                       // core after the first layer
      `uvm_info(get_type_name(), "[TEST] all jobs done", UVM_LOW)
      phase.drop_objection(this);
   endtask
endclass
