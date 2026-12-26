// ============================================================================
// Class: bnn_cfg
// Hardware configuration of the BNN core in the SoC, as built (parameters of
// soc_uvm_tb, published in uvm_config_db). Read by the BNN workload,
// reference model, scoreboard and coverage, so that they follow the build.
// Derived sizes follow rtl/README.md.
// ============================================================================
class bnn_cfg extends uvm_object;
   `uvm_object_utils(bnn_cfg)

   int unsigned	M = 8, N = 64, WS = 0, R = 64, XB_DEPTH = 256;
   bit		SPLIT = 0, XBUF = 0, WPRE = 0;

   // memories (soc/rtl/soc.sv)
   localparam bit [31:0] DATA_SRAM  = 32'h1000_0000;   // weight block, results
   localparam bit [31:0] DATA_SIZE  = 32'h0020_0000;   // 2 MiB
   localparam bit [31:0] INPUT_SRAM = 32'h1020_0000;   // inputs
   localparam bit [31:0] INPUT_SIZE = 32'h0000_8000;   // 32 KiB

   // BNN registers of the NPU wrapper (offsets, soc/regs/npu_wrapper_regs.rdl)
   localparam bit [15:0] REG_ID     = 16'h40, REG_CONFIG = 16'h44, REG_LIMITS = 16'h48;
   localparam bit [15:0] REG_C      = 16'h4C, REG_G      = 16'h50, REG_D      = 16'h54;
   localparam bit [15:0] REG_WADDR  = 16'h58, REG_XADDR  = 16'h5C;
   localparam bit [15:0] REG_CTRL   = 16'h60, REG_STATUS = 16'h64;
   localparam bit [15:0] REG_MODE   = 16'h68, REG_L1_SIZE = 16'h6C;

   // first-layer unit (bnn_l1): maximum image width, channels, height of the tests
   localparam int unsigned L1_W_MAX = 32, L1_CH_MAX = 64, L1_H_MAX = 64;

   function new(string name = "bnn_cfg");
      super.new(name);
   endfunction

   // fills the fields from uvm_config_db; returns 0 if this is no BNN build
   function bit load(uvm_component c);
      int v;
      if (!uvm_config_db#(int)::get(c, "", "NpuBnn", v) || v == 0) return 0;
      void'(uvm_config_db#(int)::get(c, "", "BnnM",        v)); M        = v;
      void'(uvm_config_db#(int)::get(c, "", "BnnN",        v)); N        = v;
      void'(uvm_config_db#(int)::get(c, "", "BnnDataflow", v)); WS       = v;
      void'(uvm_config_db#(int)::get(c, "", "BnnR",        v)); R        = v;
      void'(uvm_config_db#(int)::get(c, "", "BnnSplit",    v)); SPLIT    = v;
      void'(uvm_config_db#(int)::get(c, "", "BnnXbuf",     v)); XBUF     = v;
      void'(uvm_config_db#(int)::get(c, "", "BnnXbDepth",  v)); XB_DEPTH = v;
      void'(uvm_config_db#(int)::get(c, "", "BnnWpre",     v)); WPRE     = v;
      return 1;
   endfunction

   // ---- sizes ----
   function int unsigned wpc();  return N / 64;                     endfunction // bus words per chunk
   function int unsigned tpc();  return N / 16;                     endfunction // thresholds per chunk
   function int unsigned tc();   return (M + tpc() - 1) / tpc();    endfunction // threshold chunks per group
   // chunks of the weight block, of the inputs, output bits/words of a job
   function int unsigned wchunks(int unsigned C, int unsigned G); return G * (tc() + C * M); endfunction
   function int unsigned xchunks(int unsigned C, int unsigned D); return C * D;              endfunction
   function int unsigned obits(int unsigned G, int unsigned D);   return G * M * D;          endfunction
   function int unsigned owords(int unsigned G, int unsigned D);  return (obits(G, D) + 63) / 64; endfunction
   // first-layer job: parameter words, image words, output words (one per
   // output pixel), and the fields of REG_BNN_L1_SIZE
   function int unsigned l1_pwords(int unsigned ch);   return (ch + 1) / 2;    endfunction
   function int unsigned l1_xwords(int unsigned w, int unsigned h); return (w * h + 7) / 8; endfunction
   function int unsigned l1_owords(int unsigned w, int unsigned h, bit pool);
      return pool ? (w / 2) * (h / 2) : w * h;
   endfunction
   static function int unsigned l1_w(logic [31:0] size);  return size[5:0];   endfunction
   static function int unsigned l1_h(logic [31:0] size);  return size[17:8];  endfunction
   static function int unsigned l1_ch(logic [31:0] size); return size[30:24]; endfunction
   static function logic [31:0] l1_size(int unsigned w, int unsigned h, int unsigned ch);
      return {1'b0, 7'(ch), 6'b0, 10'(h), 2'b0, 6'(w)};
   endfunction
   // limits of a job in the tests: largest C (OS: input buffer of BETA_MAX =
   // 1024 bits; otherwise 31, the bound of bnn_workload) and largest D (WS: R
   // accumulators; OS: 64)
   function int unsigned cmax();
      return WS ? 31 : ((1024 / N < 31) ? 1024 / N : 31);
   endfunction
   function int unsigned dmax();
      return WS ? ((R < 64) ? R : 64) : 64;
   endfunction
   // short name of the configuration, e.g. "WS 16/128 split+xbuf+wpre"
   function string name();
      string v = "";
      if (SPLIT) v = "split";
      if (XBUF)  v = (v == "") ? "xbuf" : {v, "+xbuf"};
      if (WPRE)  v = (v == "") ? "wpre" : {v, "+wpre"};
      return $sformatf("%s %0d/%0d%s", WS ? "WS" : "OS", M, N, (v == "") ? "" : {" ", v});
   endfunction

   virtual function string convert2string();
      return $sformatf("M=%0d N=%0d %s R=%0d split=%0d xbuf=%0d (depth %0d) wpre=%0d",
                       M, N, WS ? "WS" : "OS", R, SPLIT, XBUF, XB_DEPTH, WPRE);
   endfunction
endclass
