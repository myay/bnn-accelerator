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
// A covergroup of a feature the build does not have is not sampled, and
// cov_report.py does not count it. Replaces npu_coverage in the BNN tests
// (factory override); its DMA-level covergroup is not sampled either.
// ============================================================================
class bnn_coverage extends npu_coverage;
   `uvm_component_utils(bnn_coverage)

   localparam bit [15:0] REG_C = bnn_cfg::REG_C, REG_G = bnn_cfg::REG_G, REG_D = bnn_cfg::REG_D, REG_WADDR = bnn_cfg::REG_WADDR;

   bnn_cfg      cfg;
   int unsigned	C, G, D, cmax, dmax, xbd, out_kind, out_partial, dst_sram, w_4k;
   // classes relative to the limits of the configuration (set in write())
   int unsigned	c_cls, d_cls, x_cls;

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
   endfunction

   virtual function void build_phase(uvm_phase phase);
      super.build_phase(phase);
      if (!uvm_config_db#(bnn_cfg)::get(this, "", "bnn_cfg", cfg))
        `uvm_fatal(get_name(), "bnn_cfg not found in uvm_config_db")
      cmax = cfg.cmax();  dmax = cfg.dmax();  xbd = cfg.XB_DEPTH;
   endfunction

   virtual function void write(npu_job t);
      int unsigned nbits, ones = 0, k;
      bit [31:0]   waddr;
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
