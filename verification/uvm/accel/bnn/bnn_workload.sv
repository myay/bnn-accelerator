// ============================================================================
// Class: bnn_workload
// One BNN layer job, used by bnn_job_seq: layer size (C chunks per neuron,
// G neuron groups, D input columns), where weight block, inputs and result
// are placed, and the data (weights, thresholds, inputs).
//
// randomize() picks size and addresses under the constraints below;
// post_randomize() generates the data and the memory images (weight block
// and inputs, each stored once, layout of modules/bnn_core/README.md).
// set_cfg() must be called before randomize() (sizes depend on M, N, ...).
// A directed job sets the fields and calls post_randomize() itself.
//
// First-layer job (l1 = 1, bnn_l1): shape L (image W x H x CIN, kernel
// KH x KW, stride, padding, Z x Z pool, output WO x HO x COUT, see
// rtl/bnn_l1.sv), weights (+1/-1), 24-bit thresholds and invert bits per
// channel. wpat selects the weights, xpat the pixels (ZERO: 0, ONES: 0xFF,
// ALT: 0/0xFF checkerboard), thr_mode the thresholds. A random first-layer
// job draws its shape in pre_randomize (within the limits of the unit, and
// of the simulation time). A test sets l1_pct (the percentage of first-layer
// jobs among random jobs) or l1 and L for a directed job.
// ============================================================================
typedef enum { BPAT_RANDOM, BPAT_ZERO, BPAT_ONES, BPAT_ALT } bnn_pattern_e;
typedef enum { THR_MEAN, THR_RANDOM, THR_MIN, THR_MAX, THR_EXACT } bnn_thr_e;

class bnn_workload extends uvm_sequence_item;
   `uvm_object_utils(bnn_workload)

   localparam bit [31:0] DATA_SRAM  = bnn_cfg::DATA_SRAM;
   localparam bit [31:0] DATA_SIZE  = bnn_cfg::DATA_SIZE;
   localparam bit [31:0] INPUT_SRAM = bnn_cfg::INPUT_SRAM;
   localparam bit [31:0] INPUT_SIZE = bnn_cfg::INPUT_SIZE;

   // hardware configuration (copied from bnn_cfg by set_cfg)
   int unsigned m = 8, n = 64, tcn = 1, r = 64, xbd = 256;
   bit		ws = 0, split = 0, xbuf = 0;

   // ---- layer size and placement ----
   rand int unsigned C;          // chunks of N bits per neuron (beta = C * N)
   rand int unsigned G;          // neuron groups (alpha = G * M)
   rand int unsigned D;          // input columns
   rand bit [31:0]   waddr;      // weight block (data SRAM)
   rand bit [31:0]   xaddr;      // inputs (input SRAM with split)
   rand bit [31:0]   dst;        // result (write DMA)
   rand int unsigned wbytes, xbytes, obytes;   // sizes, fixed by the constraints
   rand bnn_pattern_e wpat, xpat;
   rand bnn_thr_e     thr_mode;

   // ---- first-layer job ----
   int unsigned       l1_pct = 0;   // random jobs: percentage of first-layer jobs
   bit                l1 = 0;       // this job is a first-layer job
   bnn_cfg::l1_shape_t L;           // shape of the job
   bit [7:0]          LWB[][];      // weight bytes per channel (TG bytes)
   int                LT[];         // thresholds per channel
   bit                LINV[];       // invert bits per channel
   byte unsigned      IMG[];        // image bytes (y*W + x)*CIN + ch
   int unsigned       l1_wb, l1_xb, l1_ob;   // sizes in bytes (set with L)
   bnn_cfg            hw;           // configuration (set_cfg)

   // ---- data and memory images (post_randomize) ----
   bit [511:0]	 W[][];      // W[a][c]: N bits
   bit [511:0]	 X[][];      // X[d][c]: N bits
   int		 T[];        // threshold per neuron (on the popcount)
   logic [63:0]	 wwords[$];  // weight block, bus words from waddr
   logic [63:0]	 xwords[$];  // inputs, bus words from xaddr

   // ---- constraints ----
   constraint c_size {
      C inside {[1:31]};
      G inside {[1:8]};
      ws  -> (D inside {[1:r]} && D <= 64);   // WS: one accumulator per column
      !ws -> (D inside {[1:64]} && C * n <= 1024);   // OS: input buffer of BETA_MAX bits
      xbuf -> (C * D <= xbd);                 // input buffer holds the inputs of a job
      // no 'dist' on C, G, D: the sizes depend on each other (memory), and
      // the simulator draws the 'dist' range first, which can make the rest
      // unsatisfiable; coverage shows which sizes the solver produced
   }

   constraint c_bytes {
      if (l1) {
         wbytes == l1_wb;
         xbytes == l1_xb;
         obytes == l1_ob;
      } else {
         wbytes == G * (tcn + C * m) * (n / 8);
         xbytes == C * D * (n / 8);
         obytes == 8 * ((G * m * D + 63) / 64);
      }
   }


   // run time of a random job: weight block at most WBLK_MAX bytes (the data
   // SRAM is much larger; the corner test covers the largest block)
   localparam int unsigned WBLK_MAX = 64 * 1024;
   constraint c_run_time { wbytes <= WBLK_MAX; }

   // all 8-byte aligned, inside the SRAMs, no overlap
   constraint c_addr {
      waddr[2:0] == 0;  xaddr[2:0] == 0;  dst[2:0] == 0;
      waddr inside {[DATA_SRAM : DATA_SRAM + DATA_SIZE - 8]};
      waddr + wbytes <= DATA_SRAM + DATA_SIZE;
      if (split) {
         xaddr inside {[INPUT_SRAM : INPUT_SRAM + INPUT_SIZE - 8]};
         xaddr + xbytes <= INPUT_SRAM + INPUT_SIZE;
      } else {
         xaddr inside {[DATA_SRAM : DATA_SRAM + DATA_SIZE - 8]};
         xaddr + xbytes <= DATA_SRAM + DATA_SIZE;
         (waddr + wbytes <= xaddr) || (xaddr + xbytes <= waddr);
      }
      (dst inside {[DATA_SRAM : DATA_SRAM + DATA_SIZE - 8]} && dst + obytes <= DATA_SRAM + DATA_SIZE) ||
      (split && dst inside {[INPUT_SRAM : INPUT_SRAM + INPUT_SIZE - 8]} && dst + obytes <= INPUT_SRAM + INPUT_SIZE);
      (waddr + wbytes <= dst) || (dst + obytes <= waddr);
      (xaddr + xbytes <= dst) || (dst + obytes <= xaddr);
   }

   constraint c_data {
      wpat dist { BPAT_RANDOM := 6, BPAT_ZERO := 1, BPAT_ONES := 1, BPAT_ALT := 1 };
      xpat dist { BPAT_RANDOM := 6, BPAT_ZERO := 1, BPAT_ONES := 1, BPAT_ALT := 1 };
      thr_mode dist { THR_MEAN := 4, THR_RANDOM := 2, THR_MIN := 1, THR_MAX := 1, THR_EXACT := 2 };
   }

   function new(string name = "bnn_workload");
      super.new(name);
   endfunction

   function void pre_randomize();
      l1 = ($urandom % 100) < l1_pct;
      if (l1) begin
         L = rand_l1_shape();
         l1_sizes();
      end
   endfunction

   function void set_cfg(bnn_cfg cfg);
      hw = cfg;
      m = cfg.M;  n = cfg.N;  tcn = cfg.tc();  r = cfg.R;  xbd = cfg.XB_DEPTH;
      ws = cfg.WS;  split = cfg.SPLIT;  xbuf = cfg.XBUF;
   endfunction

   function void l1_sizes();
      l1_wb = 8 * bnn_cfg::l1_pwords(L);
      l1_xb = 8 * bnn_cfg::l1_xwords(L);
      l1_ob = 8 * bnn_cfg::l1_owords(L);
   endfunction

   // random shape of a first-layer job: within the limits of the unit, image
   // at most 8 KiB (input SRAM), about 30k cycles of work at most
   function bnn_cfg::l1_shape_t rand_l1_shape();
      bnn_cfg::l1_shape_t sh;
      int unsigned span, wmax, ow, oh, np;
      sh.CIN = 1 + $urandom % 4;
      sh.KH  = 1 + $urandom % 7;
      sh.KW  = ($urandom % 3 == 0) ? 1 + $urandom % 7 : sh.KH;
      sh.S   = ($urandom % 3 == 0) ? 1 + $urandom % 4 : 1;
      sh.Z   = ($urandom % 2 == 0) ? 1 + $urandom % 4 : 1;
      sh.PT  = ($urandom % 4 == 0) ? $urandom % 8 : sh.KH / 2;
      sh.PL  = ($urandom % 4 == 0) ? $urandom % 8 : sh.KW / 2;
      sh.SGN = $urandom % 2;
      span   = (sh.Z - 1) * sh.S + sh.KH;
      wmax   = (bnn_cfg::L1_LB - 8) / (span * sh.CIN);
      if (wmax > 4095) wmax = 4095;                                // 12-bit width
      sh.W   = 1 + $urandom % ((wmax < 36) ? wmax : 36);
      if ($urandom % 10 == 0) sh.W = wmax;                         // full line buffer
      sh.H   = 1 + $urandom % ((sh.W > 64) ? 3 : 36);
      while (sh.W * sh.H * sh.CIN > 8192) sh.H--;
      ow = bnn_cfg::l1_osize(sh.W, sh.KW, sh.S, sh.PL, sh.Z);
      oh = bnn_cfg::l1_osize(sh.H, sh.KH, sh.S, sh.PT, sh.Z);
      sh.WO = (ow == 0 || $urandom % 8 == 0) ? 1 + $urandom % (ow + 2) : ow;
      sh.HO = (oh == 0 || $urandom % 8 == 0) ? 1 + $urandom % (oh + 2) : oh;
      sh.COUT = ($urandom % 4 == 0) ? 64 * (1 + $urandom % 4) : 1 + $urandom % 256;
      while (((sh.COUT + m - 1) / m) * bnn_cfg::l1_tg(sh) > bnn_cfg::L1_PB / m) sh.COUT--;
      np = (sh.COUT + m - 1) / m;
      while (sh.COUT > 1 && sh.WO * sh.HO * sh.Z * sh.Z * np * bnn_cfg::l1_tg(sh) > 30000) begin
         sh.COUT = (sh.COUT + 1) / 2;  np = (sh.COUT + m - 1) / m;
      end
      while (sh.HO > 1 && sh.WO * sh.HO * sh.Z * sh.Z * np * bnn_cfg::l1_tg(sh) > 30000) sh.HO--;
      while (sh.WO > 1 && sh.WO * sh.HO * sh.Z * sh.Z * np * bnn_cfg::l1_tg(sh) > 30000) sh.WO--;
      return sh;
   endfunction

   // sizes for directed jobs (randomize() sets them by the constraints)
   function void set_sizes();
      if (l1) begin
         l1_sizes();
         wbytes = l1_wb;  xbytes = l1_xb;  obytes = l1_ob;
      end else begin
         wbytes = G * (tcn + C * m) * (n / 8);
         xbytes = C * D * (n / 8);
         obytes = 8 * ((G * m * D + 63) / 64);
      end
   endfunction

   function bit [511:0] mask();
      return (n == 512) ? '1 : ((512'd1 << n) - 1);
   endfunction

   function bit [511:0] gen_chunk(bnn_pattern_e p, int unsigned row);
      bit [511:0] ch;
      case (p)
        BPAT_ZERO: ch = '0;
        BPAT_ONES: ch = '1;
        BPAT_ALT:  ch = {64{row[0] ? 8'h55 : 8'hAA}};
        default:   for (int b = 0; b < 512; b += 32) ch[b +: 32] = $urandom;
      endcase
      return ch & mask();
   endfunction

   function int unsigned popcnt(int unsigned a, int unsigned d);
      int unsigned cnt = 0;
      for (int unsigned c = 0; c < C; c++) cnt += $countones(~(W[a][c] ^ X[d][c]) & mask());
      return cnt;
   endfunction

   // first layer: maximum over the pool window of the conv sums of channel
   // c at output pixel o
   function int l1_value(int unsigned c, int unsigned o);
      int unsigned gpr = bnn_cfg::l1_gpr(L), oy = o / L.WO, ox = o % L.WO;
      int best = -(1 << 30);
      for (int unsigned qy = 0; qy < L.Z; qy++)
        for (int unsigned qx = 0; qx < L.Z; qx++) begin
           int s = 0;
           for (int unsigned ky = 0; ky < L.KH; ky++)
             for (int unsigned t = 0; t < L.KW * L.CIN; t++) begin
                int iy = int'((oy * L.Z + qy) * L.S + ky) - int'(L.PT);
                int ix = int'((ox * L.Z + qx) * L.S + t / L.CIN) - int'(L.PL);
                if (iy >= 0 && iy < int'(L.H) && ix >= 0 && ix < int'(L.W)) begin
                   byte unsigned b = IMG[(iy * L.W + ix) * L.CIN + t % L.CIN];
                   int pv = L.SGN ? int'($signed(b)) : int'(b);
                   s += LWB[c][ky * gpr + t / 8][t % 8] ? pv : -pv;
                end
             end
           if (s > best) best = s;
        end
      return best;
   endfunction

   function void build_l1();
      int unsigned no = L.WO * L.HO, tg = bnn_cfg::l1_tg(L), np = L.W * L.H * L.CIN;
      int unsigned nb;
      logic [63:0] v;
      bit [7:0]    wq [$];
      IMG = new[np];
      foreach (IMG[p])
        case (xpat)
          BPAT_ZERO: IMG[p] = 0;
          BPAT_ONES: IMG[p] = 8'hFF;
          BPAT_ALT:  IMG[p] = (((p / (L.W * L.CIN)) + (p / L.CIN) % L.W) % 2) ? 8'hFF : 8'h00;
          default:   IMG[p] = 8'($urandom);
        endcase
      LWB = new[L.COUT];
      foreach (LWB[c]) begin
         LWB[c] = new[tg];
         foreach (LWB[c][k])
           case (wpat)
             BPAT_ZERO: LWB[c][k] = 8'h00;
             BPAT_ONES: LWB[c][k] = 8'hFF;
             BPAT_ALT:  LWB[c][k] = c[0] ? 8'h55 : 8'hAA;
             default:   LWB[c][k] = 8'($urandom);
           endcase
      end
      LT = new[L.COUT];  LINV = new[L.COUT];
      foreach (LT[c]) begin
         LINV[c] = 0;
         case (thr_mode)
           THR_MIN:    LT[c] = -(1 << 23);                     // output always 1
           THR_MAX:    LT[c] = (1 << 23) - 1;                  // output always 0
           THR_RANDOM: begin
              LT[c]   = int'($urandom % 8001) - 4000;
              LINV[c] = $urandom % 2;
           end
           // at the decision boundary: value == T gives 0, T - 1 gives 1
           THR_EXACT:  LT[c] = l1_value(c, c % no) - int'(c % 2);
           default: begin
              LT[c]   = l1_value(c, $urandom % no) + int'($urandom % 3) - 1;
              LINV[c] = ($urandom % 4 == 0);
           end
         endcase
      end
      // parameters: thresholds {inv, 7'b0, T[23:0]}, two per word, then the
      // weight bytes of all channels
      wwords.delete();
      for (int unsigned j = 0; j < (L.COUT + 1) / 2; j++) begin
         v = '0;
         for (int unsigned h = 0; h < 2; h++)
           if (2 * j + h < L.COUT) v[32*h +: 32] = {LINV[2*j + h], 7'b0, 24'(LT[2*j + h])};
         wwords.push_back(v);
      end
      foreach (LWB[c]) foreach (LWB[c][k]) wq.push_back(LWB[c][k]);
      nb = wq.size();
      for (int unsigned j = 0; j < (nb + 7) / 8; j++) begin
         v = '0;
         for (int unsigned b = 0; b < 8; b++) if (8 * j + b < nb) v[8*b +: 8] = wq[8 * j + b];
         wwords.push_back(v);
      end
      // image: 8 bytes per word, the tail is 0
      xwords.delete();
      for (int unsigned j = 0; j < (np + 7) / 8; j++) begin
         v = '0;
         for (int unsigned b = 0; b < 8; b++)
           if (8 * j + b < np) v[8*b +: 8] = IMG[8 * j + b];
         xwords.push_back(v);
      end
   endfunction

   function void post_randomize();
      int unsigned A = G * m, tpc = n / 16;
      bit [511:0]  ch;
      set_sizes();
      if (l1) begin build_l1(); return; end

      // data
      W = new[A];
      foreach (W[a]) begin
         W[a] = new[C];
         foreach (W[a][c]) W[a][c] = gen_chunk(wpat, a);
      end
      X = new[D];
      foreach (X[d]) begin
         X[d] = new[C];
         foreach (X[d][c]) X[d][c] = gen_chunk(xpat, d);
      end
      T = new[A];
      foreach (T[a])
        case (thr_mode)
          THR_MIN:    T[a] = 0;                         // output 1 unless popcount is 0
          THR_MAX:    T[a] = C * n;                     // output always 0
          THR_RANDOM: T[a] = $urandom_range(C * n, 0);
          // at the decision boundary: popcount == T gives 0, T - 1 gives 1
          THR_EXACT:  T[a] = int'(popcnt(a, a % D)) - int'(a % 2);
          default:    T[a] = C * n / 2 - 4 + int'($urandom % 9);   // around the mean
        endcase

      // weight block: for g: TC threshold chunks, then for c: for i: W[g*M+i][c]
      wwords.delete();
      for (int unsigned g = 0; g < G; g++) begin
         for (int unsigned k = 0; k < tcn; k++) begin
            ch = '0;
            for (int unsigned j = 0; j < tpc; j++)
              if (k * tpc + j < m) ch[j*16 +: 16] = 16'(T[g*m + k*tpc + j]);
            push_chunk(wwords, ch);
         end
         for (int unsigned c = 0; c < C; c++)
           for (int unsigned i = 0; i < m; i++) push_chunk(wwords, W[g*m + i][c]);
      end
      // inputs: WS chunk-major (for c: for d), OS column by column (for d: for c)
      xwords.delete();
      if (ws) begin
         for (int unsigned c = 0; c < C; c++)
           for (int unsigned d = 0; d < D; d++) push_chunk(xwords, X[d][c]);
      end else begin
         for (int unsigned d = 0; d < D; d++)
           for (int unsigned c = 0; c < C; c++) push_chunk(xwords, X[d][c]);
      end
   endfunction

   // one chunk as N/64 bus words, low word first
   function void push_chunk(ref logic [63:0] q[$], input bit [511:0] ch);
      for (int unsigned j = 0; j < n / 64; j++) q.push_back(ch[j*64 +: 64]);
   endfunction

   virtual function string convert2string();
      if (l1)
        return $sformatf("first layer %0dx%0dx%0d%s, kernel %0dx%0d, stride %0d, pad %0d/%0d, pool %0d, out %0dx%0dx%0d, P@0x%08h (%0d B, %s) image@0x%08h (%0d B, %s) out@0x%08h (%0d B) thr=%s",
                         L.W, L.H, L.CIN, L.SGN ? string'(" signed") : string'(""), L.KH, L.KW, L.S, L.PT, L.PL, L.Z,
                         L.WO, L.HO, L.COUT, waddr, wbytes, wpat.name(), xaddr, xbytes,
                         xpat.name(), dst, obytes, thr_mode.name());
      return $sformatf("C=%0d G=%0d D=%0d (alpha=%0d beta=%0d) W@0x%08h (%0d B, %s) X@0x%08h (%0d B, %s) out@0x%08h (%0d B) thr=%s",
                       C, G, D, G * m, C * n, waddr, wbytes, wpat.name(), xaddr, xbytes, xpat.name(),
                       dst, obytes, thr_mode.name());
   endfunction
endclass
