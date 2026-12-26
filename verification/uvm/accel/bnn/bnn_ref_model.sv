// ============================================================================
// Class: bnn_ref_model
// Reference model of the BNN core in the NPU wrapper, written from the
// specification (modules/bnn_core/README.md), not from the RTL:
//
//   out[a][d] = popcount(XNOR(W[a], X[d])) > T[a]
//
// Input: the words of the weight block followed by the words of the inputs,
// as read from memory (bnn_scoreboard::collect_inputs), and the layer size
// C, G, D from the registers of the job. Output: the result words the write
// DMA must write (output bits LSB first, zero padding in the last word).
//
// First-layer job (REG_BNN_MODE.mode = 1, rtl/bnn_l1.sv): input is the
// parameter words ({T[15:0], 7'b0, w[8:0]} per channel, two per word)
// followed by the image words (8 pixels per word); for every output pixel
// (with pooling: every 2x2 window) one word, bit c of channel c:
//   s = sum over the 3x3 neighbourhood of (w[k] ? +p : -p), outside = 0
//   bit = (max of s over the window) > T
// ============================================================================
class bnn_ref_model extends npu_ref_model;
   `uvm_object_utils(bnn_ref_model)

   // register offsets of the BNN core (npu_wrapper_regs.rdl)
   localparam bit [15:0] REG_C = bnn_cfg::REG_C, REG_G = bnn_cfg::REG_G, REG_D = bnn_cfg::REG_D;
   localparam bit [15:0] REG_MODE = bnn_cfg::REG_MODE, REG_L1_SIZE = bnn_cfg::REG_L1_SIZE;

   bnn_cfg cfg;

   function new(string name = "bnn_ref_model");
      super.new(name);
   endfunction

   // one N-bit chunk from the word queue, starting at chunk index k
   function bit [511:0] chunk(const ref npu_words_t q, input int unsigned base, input int unsigned k);
      bit [511:0] ch = '0;
      for (int unsigned j = 0; j < cfg.wpc(); j++) ch[j*64 +: 64] = q[base + k * cfg.wpc() + j];
      return ch;
   endfunction

   // first-layer job
   function npu_words_t predict_l1(npu_job job, npu_words_t in);
      npu_words_t  out;
      logic [31:0] sz   = job.regs[REG_L1_SIZE];
      bit          pool = job.regs[REG_MODE][1];
      int unsigned W = bnn_cfg::l1_w(sz), H = bnn_cfg::l1_h(sz), CH = bnn_cfg::l1_ch(sz);
      int unsigned np = cfg.l1_pwords(CH), wo = pool ? W / 2 : W, ho = pool ? H / 2 : H;
      if (in.size() != np + cfg.l1_xwords(W, H))
        `uvm_error("BNN_REF", $sformatf("first layer: %0d input words, expected %0d", in.size(),
                                        np + cfg.l1_xwords(W, H)))
      for (int unsigned oy = 0; oy < ho; oy++)
        for (int unsigned ox = 0; ox < wo; ox++) begin
           bit [63:0] word = '0;
           for (int unsigned c = 0; c < CH; c++) begin
              logic [31:0] p = in[c / 2][32 * (c % 2) +: 32];
              int best = -100000, thr = int'($signed(p[31:16]));
              for (int unsigned q = 0; q < (pool ? 4 : 1); q++) begin
                 int y = pool ? 2 * oy + q / 2 : oy, x = pool ? 2 * ox + q % 2 : ox, s = 0;
                 for (int k = 0; k < 9; k++) begin
                    int iy = y + k / 3 - 1, ix = x + k % 3 - 1;
                    if (iy >= 0 && iy < int'(H) && ix >= 0 && ix < int'(W)) begin
                       int unsigned pi = iy * W + ix;
                       int pix = int'(in[np + pi / 8][8 * (pi % 8) +: 8]);
                       s += p[k] ? pix : -pix;
                    end
                 end
                 if (s > best) best = s;
              end
              word[c] = (best > thr);
           end
           out.push_back(word);
        end
      return out;
   endfunction

   virtual function npu_words_t predict(npu_job job, npu_words_t in);
      npu_words_t  out;
      int unsigned C, G, D, M, N, tc, tpc, xbase, nbits;
      bit [511:0]  msk, w, x, tch;
      bit [63:0]   word;
      int	   thr, cnt;

      if (cfg == null && !uvm_config_db#(bnn_cfg)::get(null, "", "bnn_cfg", cfg))
        `uvm_fatal("BNN_REF", "bnn_cfg not found in uvm_config_db")
      if (job.regs.exists(REG_MODE) && job.regs[REG_MODE][0]) return predict_l1(job, in);
      C = job.regs[REG_C][15:0];  G = job.regs[REG_G][15:0];  D = job.regs[REG_D][15:0];
      M = cfg.M;  N = cfg.N;  tc = cfg.tc();  tpc = cfg.tpc();
      msk   = (N == 512) ? '1 : ((512'd1 << N) - 1);
      xbase = cfg.wchunks(C, G) * cfg.wpc();          // inputs follow the weight block
      if (in.size() != xbase + cfg.xchunks(C, D) * cfg.wpc())
        `uvm_error("BNN_REF", $sformatf("%0d input words, expected %0d", in.size(),
                                        xbase + cfg.xchunks(C, D) * cfg.wpc()))

      // output order, WS: for g: for d: M bits; OS: for d: for g: M bits
      word = '0;  nbits = 0;
      for (int unsigned o = 0; o < (cfg.WS ? G : D); o++)
        for (int unsigned p = 0; p < (cfg.WS ? D : G); p++) begin
           int unsigned g = cfg.WS ? o : p;
           int unsigned d = cfg.WS ? p : o;
           int unsigned gbase = g * (tc + C * M);    // first chunk of group g
           for (int unsigned i = 0; i < M; i++) begin
              // threshold: 16-bit field i of the threshold chunks of the group
              tch = chunk(in, 0, gbase + i / tpc);
              thr = int'($signed(tch[(i % tpc)*16 +: 16]));
              cnt = 0;
              for (int unsigned c = 0; c < C; c++) begin
                 w = chunk(in, 0, gbase + tc + c * M + i);
                 x = chunk(in, xbase, cfg.WS ? (c * D + d) : (d * C + c));
                 cnt += $countones(~(w ^ x) & msk);
              end
              word[nbits % 64] = (cnt > thr);
              nbits++;
              if (nbits % 64 == 0) begin out.push_back(word); word = '0; end
           end
        end
      if (nbits % 64 != 0) out.push_back(word);
      return out;
   endfunction
endclass
