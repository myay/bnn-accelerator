// ============================================================================
// Class: bnn_scoreboard
// npu_scoreboard with the read side of the BNN core: the descriptor
// generator reads the weight block (WADDR) and the inputs (XADDR) in the
// order of the dataflow, so a word can be read several times. Checks:
//   - every read burst: INCR, 8-byte beats, OKAY, aligned
//   - every word of the weight block and of the inputs was read, and no
//     other address
//   - a word read several times returned the same data every time
//   - the number of read beats matches the dataflow: weight block once per
//     job; inputs once per group, or once per job with the input buffer
//     (XBUF), i.e. the traffic of the paper's model
// The words of both ranges (weight block, then inputs) are the input of
// bnn_ref_model. First-layer job (REG_BNN_MODE.mode = 1): parameters at
// WADDR (ceil(channels/2) words) and image at XADDR (ceil(width*height/8)
// words), each read exactly once.
// Write side and comparison: unchanged from npu_scoreboard.
// ============================================================================
class bnn_scoreboard extends npu_scoreboard;
   `uvm_component_utils(bnn_scoreboard)

   localparam bit [15:0] REG_C = bnn_cfg::REG_C, REG_G = bnn_cfg::REG_G, REG_D = bnn_cfg::REG_D;
   localparam bit [15:0] REG_WADDR = bnn_cfg::REG_WADDR, REG_XADDR = bnn_cfg::REG_XADDR;
   localparam bit [15:0] REG_MODE = bnn_cfg::REG_MODE;

   bnn_cfg cfg;

   function new(string name = "bnn_scoreboard", uvm_component parent = null);
      super.new(name, parent);
   endfunction

   virtual function void build_phase(uvm_phase phase);
      super.build_phase(phase);
      if (!uvm_config_db#(bnn_cfg)::get(this, "", "bnn_cfg", cfg))
        `uvm_fatal(get_name(), "bnn_cfg not found in uvm_config_db")
   endfunction

   virtual function npu_words_t collect_inputs(npu_job job);
      logic [63:0] rd_mem[bit [31:0]];   // read data per beat address
      npu_words_t  in_words;
      int unsigned C, G, D, nw, nx, beats = 0, exp_beats;
      bit [31:0]   waddr, xaddr;
      bit          l1 = job.regs.exists(REG_MODE) && job.regs[REG_MODE][0];

      if (!(job.regs.exists(REG_C) && job.regs.exists(REG_G) && job.regs.exists(REG_D) &&
            job.regs.exists(REG_WADDR) && job.regs.exists(REG_XADDR))) begin
         fail("BNN job started before C, G, D, WADDR and XADDR were written");
         return in_words;
      end
      C = job.regs[REG_C][15:0];  G = job.regs[REG_G][15:0];  D = job.regs[REG_D][15:0];
      waddr = job.regs[REG_WADDR];  xaddr = job.regs[REG_XADDR];
      nw = cfg.wchunks(C, G) * cfg.wpc();             // words of the weight block
      nx = cfg.xchunks(C, D) * cfg.wpc();             // words of the inputs
      if (l1) begin
         bnn_cfg::l1_shape_t L;
         if (!(job.regs.exists(bnn_cfg::REG_L1_SIZE) && job.regs.exists(bnn_cfg::REG_L1_OUT) &&
               job.regs.exists(bnn_cfg::REG_L1_CONV) && job.regs.exists(bnn_cfg::REG_L1_CHAN))) begin
            fail("first-layer job started before REG_BNN_L1_SIZE, _OUT, _CONV and _CHAN were written");
            return in_words;
         end
         L  = bnn_ref_model::l1_shape(job);
         nw = bnn_cfg::l1_pwords(L);                  // parameters
         nx = bnn_cfg::l1_xwords(L);                  // image
      end

      foreach (job.rd[k]) begin
         axi_mon_item t = job.rd[k];
         check_burst(t);
         foreach (t.data[i]) begin
            bit [31:0] a = t.addr + 8*i;
            bit in_w = (a >= waddr) && (a < waddr + 8*nw);
            bit in_x = (a >= xaddr) && (a < xaddr + 8*nx);
            beats++;
            if (!in_w && !in_x)
              fail($sformatf("read beat 0x%08h outside weight block 0x%08h+%0d and inputs 0x%08h+%0d",
                             a, waddr, 8*nw, xaddr, 8*nx));
            else if (rd_mem.exists(a) && rd_mem[a] !== t.data[i])
              fail($sformatf("read beat 0x%08h: data %016h, earlier %016h (memory changed?)",
                             a, t.data[i], rd_mem[a]));
            rd_mem[a] = t.data[i];
         end
      end

      for (int unsigned i = 0; i < nw + nx; i++) begin
         bit [31:0] a = (i < nw) ? waddr + 8*i : xaddr + 8*(i - nw);
         if (rd_mem.exists(a)) in_words.push_back(rd_mem[a]);
         else begin
            fail($sformatf("read beat 0x%08h (%s) not read", a, (i < nw) ? "weight block" : "inputs"));
            in_words.push_back('x);
         end
      end

      // traffic of the dataflow (WS: weights once, inputs per group or once with XBUF;
      // OS without weight buffer: inputs once, weight block per column)
      if (l1)          exp_beats = nw + nx;     // first layer: each word once
      else if (cfg.WS) exp_beats = nw + (cfg.XBUF ? 1 : G) * nx;
      else             exp_beats = nx + D * nw;
      if (beats != exp_beats)
        fail($sformatf("%0d read beats, the dataflow needs %0d (weights %0d words, inputs %0d words)",
                       beats, exp_beats, nw, nx));
      return in_words;
   endfunction
endclass
