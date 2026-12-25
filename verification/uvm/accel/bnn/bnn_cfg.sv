// ============================================================================
// Class: bnn_cfg
// Hardware configuration of the BNN core in the SoC, as built (parameters of
// soc_uvm_tb, published in uvm_config_db). Read by the BNN workload,
// reference model, scoreboard and coverage, so that they follow the build.
// Derived sizes follow modules/bnn_core/README.md.
// ============================================================================
class bnn_cfg extends uvm_object;
   `uvm_object_utils(bnn_cfg)

   int unsigned	M = 8, N = 64, WS = 0, R = 64, XB_DEPTH = 256;
   bit		SPLIT = 0, XBUF = 0, WPRE = 0;

   // memories (8 KiB each, physical)
   localparam bit [31:0] DATA_SRAM  = 32'h1000_0000;   // weight block
   localparam bit [31:0] INPUT_SRAM = 32'h1001_0000;   // inputs (BnnSplit)
   localparam bit [31:0] SRAM_SIZE  = 32'h0000_2000;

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
