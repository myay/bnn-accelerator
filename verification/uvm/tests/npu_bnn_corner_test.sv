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
//   First-layer unit: the Fashion-MNIST layer (28x28, 3x3, pool 2, 64
//   channels), the VGG7 layer (32x32 RGB, 3x3, 128 channels), the smallest
//   job, a 7x7 stride-2 stem, a 1x7 kernel, the full line buffer, pool 4 with
//   stride 4, 256 channels, signed pixels, padding 7 with a larger output,
//   thresholds at the boundary and the extremes, the largest and smallest
//   sums (7x7x4 taps, pixels 255); then a core job again.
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
      //                            W   H   CIN K  S  P  Z  COUT
      run_job("l1_fmnist", make_l1_job(28,  28, 1, 3, 1, 1, 2, 64));
      run_job("l1_vgg7",   make_l1_job(32,  32, 3, 3, 1, 1, 1, (cfg.M >= 8) ? 128 : 32));
      run_job("l1_tiny",   make_l1_job(1,   1,  1, 1, 1, 0, 1, 1));
      run_job("l1_k7s2",   make_l1_job(20,  14, 3, 7, 2, 3, 1, 64));       // ResNet-style stem
      run_job("l1_rect",   make_l1_job(13,  9,  2, 1, 1, 0, 2, 40, 0, BPAT_RANDOM, BPAT_RANDOM, THR_MEAN, 7));
      run_job("l1_full_lb", make_l1_job(292, 3, 4, 7, 1, 3, 1, 8));         // 7 rows x 292 x 4 = 8176 bytes
      run_job("l1_half_lb", make_l1_job(150, 2, 4, 7, 1, 3, 1, 5));         // 4200 bytes: more than half
      run_job("l1_z4s4",   make_l1_job(35,  33, 1, 5, 4, 2, 4, 17));
      run_job("l1_c256",   make_l1_job(6,   5,  1, 3, 1, 1, 1, 256));
      run_job("l1_signed", make_l1_job(9,   8,  3, 3, 1, 1, 2, 70, 1, BPAT_RANDOM, BPAT_ONES));
      run_job("l1_pad7",   make_l1_job(4,   4,  1, 7, 1, 7, 1, 9, 0, BPAT_RANDOM, BPAT_RANDOM, THR_MEAN, 0, 15, 12));
      run_job("l1_exact",  make_l1_job(11,  6,  3, 3, 1, 1, 1, 64, 0, BPAT_RANDOM, BPAT_RANDOM, THR_EXACT));
      run_job("l1_one",    make_l1_job(7,   4,  1, 3, 1, 1, 2, 64, 0, BPAT_RANDOM, BPAT_RANDOM, THR_MIN));
      run_job("l1_zero",   make_l1_job(7,   4,  1, 3, 1, 1, 2, 64, 0, BPAT_RANDOM, BPAT_RANDOM, THR_MAX));
      // sums up to +-196 * 255 = 49980 (7x7 kernel, 4 channels, pixels 255)
      run_job("l1_maxsum", make_l1_job(7,   7,  4, 7, 1, 3, 1, 16, 0, BPAT_ONES, BPAT_ONES, THR_EXACT));
      run_job("l1_minsum", make_l1_job(7,   7,  4, 7, 1, 3, 1, 16, 0, BPAT_ZERO, BPAT_ONES, THR_EXACT));
      run_job("core_again", place_job(3,    2, 7));                       // core after the first layer
      `uvm_info(get_type_name(), "[TEST] all jobs done", UVM_LOW)
      phase.drop_objection(this);
   endtask
endclass
