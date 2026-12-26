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
   localparam bit [15:0] REG_MODE   = 16'h68, REG_L1_SIZE = 16'h6C, REG_L1_OUT = 16'h70;
   localparam bit [15:0] REG_L1_CONV = 16'h74, REG_L1_CHAN = 16'h78, REG_L1_LIMITS = 16'h7C;

   // first-layer unit (bnn_l1, bnn_accel): line buffer and weight RAM (bytes)
   localparam int unsigned L1_LB = 8192, L1_PB = 4096;

   // shape of a first-layer job (REG_BNN_L1_*), see rtl/bnn_l1.sv
   typedef struct {
      int unsigned W, H, CIN, KH, KW, S, PT, PL, Z, WO, HO, COUT;
      bit          SGN;
   } l1_shape_t;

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
   // first-layer job: weight bytes per channel (TG), parameter words, image
   // words, output words (ceil(COUT/64) per output pixel), register values
   static function int unsigned l1_gpr(l1_shape_t s); return (s.KW * s.CIN + 7) / 8; endfunction
   static function int unsigned l1_tg(l1_shape_t s);  return s.KH * l1_gpr(s);      endfunction
   static function int unsigned l1_cg(l1_shape_t s);  return (s.COUT + 63) / 64;     endfunction
   static function int unsigned l1_pwords(l1_shape_t s);
      return (s.COUT + 1) / 2 + (s.COUT * l1_tg(s) + 7) / 8;
   endfunction
   static function int unsigned l1_xwords(l1_shape_t s); return (s.W * s.H * s.CIN + 7) / 8; endfunction
   static function int unsigned l1_owords(l1_shape_t s); return s.WO * s.HO * l1_cg(s);     endfunction
   static function int unsigned one_min(int unsigned v); return (v == 0) ? 1 : v;          endfunction
   // register values of a shape, and the shape of register values
   static function logic [31:0] l1_size(l1_shape_t s); return {4'b0, 12'(s.H), 4'b0, 12'(s.W)};   endfunction
   static function logic [31:0] l1_out(l1_shape_t s);  return {4'b0, 12'(s.HO), 4'b0, 12'(s.WO)}; endfunction
   static function logic [31:0] l1_conv(l1_shape_t s);
      return {5'b0, 3'(s.Z), 1'b0, 3'(s.PL), 1'b0, 3'(s.PT), 1'b0, 3'(s.S), 1'b0, 3'(s.KW),
              1'b0, 3'(s.KH), s.SGN, 3'(s.CIN)};
   endfunction
   static function logic [31:0] l1_chan(l1_shape_t s); return {23'b0, 9'(s.COUT)}; endfunction
   static function l1_shape_t l1_decode(logic [31:0] size, logic [31:0] out, logic [31:0] conv,
                                        logic [31:0] chan);
      l1_shape_t s;
      s.W   = size[11:0];  s.H = size[27:16];  s.WO = out[11:0];  s.HO = out[27:16];
      s.CIN = one_min(conv[2:0]);  s.SGN = conv[3];  s.KH = one_min(conv[6:4]);
      s.KW  = one_min(conv[10:8]); s.S = one_min(conv[14:12]);  s.PT = conv[18:16];
      s.PL  = conv[22:20];  s.Z = one_min(conv[26:24]);  s.COUT = one_min(chan[8:0]);
      return s;
   endfunction
   // the shape is within the limits of the unit
   function bit l1_ok(l1_shape_t s);
      return s.W >= 1 && s.W <= 4095 && s.H >= 1 && s.H <= 4095 && s.WO >= 1 && s.WO <= 4095 &&
             s.HO >= 1 && s.HO <= 4095 && s.CIN <= 4 && s.KH <= 7 && s.KW <= 7 && s.S <= 4 &&
             s.Z <= 4 && s.PT <= 7 && s.PL <= 7 && s.COUT >= 1 && s.COUT <= 256 &&
             ((s.Z - 1) * s.S + s.KH) * s.W * s.CIN <= L1_LB - 8 &&
             ((s.COUT + M - 1) / M) * l1_tg(s) <= L1_PB / M;
   endfunction
   // 3x3 conv shapes as in a network ("same" padding), output size
   static function int unsigned l1_osize(int unsigned n, int unsigned k, int unsigned st,
                                          int unsigned p, int unsigned z);
      return (n + 2 * p < k) ? 0 : ((n + 2 * p - k) / st + 1) / z;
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
