// ============================================================================
// Class: bnn_coverage
// Functional coverage of the BNN jobs, sampled from what the DUT did (the
// registers and bursts of the jobs of bnn_observer). The bins follow the
// limits of the configuration (bnn_cfg), so that every bin can be reached
// in every configuration:
//   bnn_job_cg   (all configurations): C, G, D (smallest, largest), result
//                all 0 / all 1 / mixed, partial last result word, weight
//                block across 4 KiB
//   bnn_xbuf_cg  (input buffer only): fill C*D of the input buffer
//   bnn_split_cg (split SRAMs only):  SRAM of the result
//   bnn_l1_cg    (first-layer jobs):  input channels, kernel, stride, pool,
//                padding, signed pixels, output channels, width, height,
//                line buffer use, invert bits, result all 0 / all 1 /
//                mixed, job kind of the previous job
// Core jobs sample bnn_job_cg (and the feature groups), first-layer jobs
// bnn_l1_cg.
// A covergroup of a feature the build does not have is not sampled, and
// cov_report.py does not count it. Replaces npu_coverage in the BNN tests
// (factory override); its DMA-level covergroup is not sampled either.
// ============================================================================
class bnn_coverage extends npu_coverage;
   `uvm_component_utils(bnn_coverage)

   localparam bit [15:0] REG_C = bnn_cfg::REG_C, REG_G = bnn_cfg::REG_G, REG_D = bnn_cfg::REG_D, REG_WADDR = bnn_cfg::REG_WADDR;
   localparam bit [15:0] REG_MODE = bnn_cfg::REG_MODE;

   bnn_cfg      cfg;
   int unsigned	C, G, D, cmax, dmax, xbd, out_kind, out_partial, dst_sram, w_4k;
   // classes relative to the limits of the configuration (set in write())
   int unsigned	c_cls, d_cls, x_cls;
   // first-layer job
   int unsigned	l_cin, l_k, l_s, l_z, l_pad, l_sgn, l_co, l_w, l_h, l_lb, l_out, l_prev, l_inv;
   int unsigned	prev_l1 = 2;           // kind of the previous job (2: none yet)

   covergroup bnn_l1_cg;
      cp_cin: coverpoint l_cin { bins grey = {1}; bins two = {2}; bins rgb = {3}; bins four = {4}; }
      cp_k: coverpoint l_k {                 // kernel
         bins k1x1   = {0};
         bins k3x3   = {1};
         bins k7x7   = {2};
         bins square = {3};                  // 2x2, 4x4 .. 6x6
         bins rect   = {4};                  // KH != KW
      }
      cp_s: coverpoint l_s { bins one = {1}; bins two = {2}; bins more = {[3:4]}; }
      cp_z: coverpoint l_z { bins none = {1}; bins two = {2}; bins more = {[3:4]}; }
      cp_pad: coverpoint l_pad {
         bins none  = {0};                   // PT = PL = 0
         bins same  = {1};                   // PT = KH/2, PL = KW/2
         bins other = {2};
      }
      cp_sgn: coverpoint l_sgn { bins unsigned_px = {0}; bins signed_px = {1}; }
      cp_co: coverpoint l_co {               // output channels
         bins one   = {1};
         bins below = {[2:63]};
         bins w64   = {64};
         bins mid   = {[65:255]};
         bins full  = {256};
      }
      cp_w: coverpoint l_w { bins one = {1}; bins narrow = {[2:7]}; bins mid = {[8:63]}; bins wide = {[64:4095]}; }
      cp_h: coverpoint l_h { bins one = {1}; bins low = {[2:7]}; bins tall = {[8:4095]}; }
      cp_lb: coverpoint l_lb {               // line buffer used by the rows of a band
         bins low  = {0};
         bins half = {1};                    // more than half
         bins full = {2};                    // the largest image row that fits
      }
      cp_inv: coverpoint l_inv { bins no_inv = {0}; bins some_inv = {1}; }
      cp_out: coverpoint l_out {
         bins all_zero = {0};
         bins all_one  = {1};
         bins mixed    = {2};
      }
      cp_prev: coverpoint l_prev {           // switch of the job kind
         bins after_core  = {0};
         bins after_first = {1};
      }
   endgroup

   covergroup bnn_job_cg;
      cp_C: coverpoint c_cls {
         bins one_chunk = {0};                 // C = 1: beta = N
         bins mid       = {1};
         bins max       = {2};                 // C = cmax: largest neuron of the tests
      }
      cp_G: coverpoint G {
         bins one_group = {1};
         bins few       = {[2:4]};
         bins many      = {[5:8]};
      }
      cp_D: coverpoint d_cls {
         bins one_col   = {0};                 // D = 1
         bins few       = {1};                 // 2..16
         bins many      = {2};                 // 17..dmax-1
         bins max       = {3};                 // D = dmax (WS: all R accumulators)
      }
      cp_out: coverpoint out_kind {
         bins all_zero  = {0};
         bins all_one   = {1};
         bins mixed     = {2};
      }
      cp_partial: coverpoint out_partial {
         bins full_last_word    = {0};
         bins partial_last_word = {1};
      }
      cp_w_4k: coverpoint w_4k {
         bins no_cross = {0};
         bins cross_4k = {1};
      }
   endgroup

   covergroup bnn_xbuf_cg;
      cp_xfill: coverpoint x_cls {             // C*D of XB_DEPTH chunks
         bins low       = {0};                 // up to a quarter
         bins high      = {1};
         bins full      = {2};                 // C*D = XB_DEPTH
      }
   endgroup

   covergroup bnn_split_cg;
      cp_dst: coverpoint dst_sram {
         bins data_sram  = {0};
         bins input_sram = {1};
      }
   endgroup

   function new(string name = "bnn_coverage", uvm_component parent = null);
      super.new(name, parent);
      bnn_job_cg   = new();
      bnn_xbuf_cg  = new();
      bnn_split_cg = new();
      bnn_l1_cg    = new();
   endfunction

   virtual function void build_phase(uvm_phase phase);
      super.build_phase(phase);
      if (!uvm_config_db#(bnn_cfg)::get(this, "", "bnn_cfg", cfg))
        `uvm_fatal(get_name(), "bnn_cfg not found in uvm_config_db")
      cmax = cfg.cmax();  dmax = cfg.dmax();  xbd = cfg.XB_DEPTH;
   endfunction

   // first-layer job: ceil(COUT/64) words per output pixel, bits 0 .. COUT-1
   function void sample_l1(npu_job t);
      bnn_cfg::l1_shape_t L = bnn_ref_model::l1_shape(t);
      int unsigned ones = 0, nbits = L.WO * L.HO * L.COUT, span = (L.Z - 1) * L.S + L.KH;
      int unsigned used = span * L.W * L.CIN, k;
      l_cin = L.CIN;  l_s = L.S;  l_z = L.Z;  l_sgn = L.SGN;  l_co = L.COUT;  l_w = L.W;  l_h = L.H;
      l_k   = (L.KH != L.KW) ? 4 : (L.KH == 1) ? 0 : (L.KH == 3) ? 1 : (L.KH == 7) ? 2 : 3;
      l_pad = (L.PT == 0 && L.PL == 0) ? 0 : (L.PT == L.KH / 2 && L.PL == L.KW / 2) ? 1 : 2;
      l_lb  = (used + span * L.CIN > bnn_cfg::L1_LB - 8) ? 2 : (2 * used > bnn_cfg::L1_LB) ? 1 : 0;
      l_inv = 0;
      foreach (t.rd[b])                        // invert bits of the thresholds
        foreach (t.rd[b].data[i])
          if (t.rd[b].addr + 8*i - t.regs[REG_WADDR] < 8 * ((L.COUT + 1) / 2) &&
              (t.rd[b].data[i][31] || (t.rd[b].data[i][63] &&
               2 * ((t.rd[b].addr + 8*i - t.regs[REG_WADDR]) / 8) + 1 < L.COUT)))
            l_inv = 1;
      foreach (t.wr[b])
        foreach (t.wr[b].data[i]) begin
           k = (t.wr[b].addr + 8*i - t.wdma_addr) / 8;           // output word
           for (int j = 0; j < 64; j++)
             if (64 * (k % bnn_cfg::l1_cg(L)) + j < L.COUT && t.wr[b].data[i][j]) ones++;
        end
      l_out = (ones == 0) ? 0 : (ones == nbits) ? 1 : 2;
      bnn_l1_cg.sample();
   endfunction

   virtual function void write(npu_job t);
      int unsigned nbits, ones = 0, k;
      bit [31:0]   waddr;
      bit          l1 = t.regs.exists(REG_MODE) && t.regs[REG_MODE][0];
      if (l1) begin
         l_prev = (prev_l1 == 2) ? 0 : prev_l1;      // the first job follows reset (core mode)
         sample_l1(t);
         prev_l1 = 1;
         n_jobs++;
         return;
      end
      prev_l1 = 0;
      C = t.regs[REG_C][15:0];  G = t.regs[REG_G][15:0];  D = t.regs[REG_D][15:0];
      c_cls       = (C == 1) ? 0 : (C >= cmax) ? 2 : 1;
      d_cls       = (D == 1) ? 0 : (D >= dmax) ? 3 : (D <= 16) ? 1 : 2;
      x_cls       = (C * D >= xbd) ? 2 : (4 * C * D <= xbd) ? 0 : 1;
      nbits       = cfg.obits(G, D);
      out_partial = (nbits % 64 != 0);
      dst_sram    = (t.wdma_addr >= cfg.INPUT_SRAM);
      waddr       = t.regs[REG_WADDR];
      w_4k        = crosses_4k(waddr, cfg.wchunks(C, G) * cfg.wpc() * 8);
      // result bits as written (only the nbits valid bits)
      foreach (t.wr[b])
        foreach (t.wr[b].data[i]) begin
           k = (t.wr[b].addr + 8*i - t.wdma_addr) / 8;   // result word index
           for (int j = 0; j < 64; j++)
             if (64 * k + j < nbits && t.wr[b].data[i][j]) ones++;
        end
      out_kind = (ones == 0) ? 0 : (ones == nbits) ? 1 : 2;
      bnn_job_cg.sample();
      if (cfg.XBUF)  bnn_xbuf_cg.sample();
      if (cfg.SPLIT) bnn_split_cg.sample();
      n_jobs++;
   endfunction

   virtual function void report_phase(uvm_phase phase);
      `uvm_info(get_name(), $sformatf("BNN functional coverage (%s): %0.1f %% of the bins of bnn_job_cg hit (%0d jobs sampled); per bin: python3 verification/uvm/scripts/cov_report.py",
                                      cfg.name(), bnn_job_cg.get_inst_coverage(), n_jobs), UVM_LOW)
   endfunction
endclass
