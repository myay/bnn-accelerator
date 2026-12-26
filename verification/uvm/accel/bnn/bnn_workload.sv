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
// First-layer job (l1 = 1, bnn_l1): image LW x LH (8-bit pixels), LCH
// channels with 9 weights (+1/-1) and a 16-bit threshold each, 2x2 max-pool
// if lpool. wpat selects the weights, xpat the pixels (ZERO: 0, ONES: 255,
// ALT: 0/255 checkerboard), thr_mode the thresholds. A test sets l1_pct (the
// percentage of first-layer jobs among random jobs) or l1 for a directed job.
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
   rand int unsigned  LW, LH, LCH;  // image width, height, channels
   rand bit           lpool;        // 2x2 max-pool
   bit [8:0]          LWGT[];       // weights per channel (bit k = position k, 1 = +1)
   int                LT[];         // thresholds per channel
   byte unsigned      IMG[];        // pixels, row by row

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
         wbytes == 8 * ((LCH + 1) / 2);
         xbytes == 8 * ((LW * LH + 7) / 8);
         obytes == 8 * (lpool ? (LW / 2) * (LH / 2) : LW * LH);
      } else {
         wbytes == G * (tcn + C * m) * (n / 8);
         xbytes == C * D * (n / 8);
         obytes == 8 * ((G * m * D + 63) / 64);
      }
   }

   constraint c_l1 {
      LW  inside {[1:bnn_cfg::L1_W_MAX]};
      LH  inside {[1:bnn_cfg::L1_H_MAX]};
      LCH inside {[1:bnn_cfg::L1_CH_MAX]};
      lpool -> (LW >= 2 && LH >= 2);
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
   endfunction

   function void set_cfg(bnn_cfg cfg);
      m = cfg.M;  n = cfg.N;  tcn = cfg.tc();  r = cfg.R;  xbd = cfg.XB_DEPTH;
      ws = cfg.WS;  split = cfg.SPLIT;  xbuf = cfg.XBUF;
   endfunction

   // sizes for directed jobs (randomize() sets them by the constraints)
   function void set_sizes();
      if (l1) begin
         wbytes = 8 * ((LCH + 1) / 2);
         xbytes = 8 * ((LW * LH + 7) / 8);
         obytes = 8 * (lpool ? (LW / 2) * (LH / 2) : LW * LH);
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

   // first layer: maximum of the 3x3 sums of channel c over output pixel o
   function int l1_value(int unsigned c, int unsigned o);
      int unsigned wo = lpool ? LW / 2 : LW;
      int best = -100000;
      for (int unsigned q = 0; q < (lpool ? 4 : 1); q++) begin
         int y = lpool ? 2 * (o / wo) + q / 2 : o / wo;
         int x = lpool ? 2 * (o % wo) + q % 2 : o % wo;
         int s = 0;
         for (int k = 0; k < 9; k++) begin
            int iy = y + k / 3 - 1, ix = x + k % 3 - 1;
            if (iy >= 0 && iy < int'(LH) && ix >= 0 && ix < int'(LW))
              s += LWGT[c][k] ? int'(IMG[iy * LW + ix]) : -int'(IMG[iy * LW + ix]);
         end
         if (s > best) best = s;
      end
      return best;
   endfunction

   function void build_l1();
      int unsigned no = lpool ? (LW / 2) * (LH / 2) : LW * LH;
      logic [63:0] v;
      IMG = new[LW * LH];
      foreach (IMG[p])
        case (xpat)
          BPAT_ZERO: IMG[p] = 0;
          BPAT_ONES: IMG[p] = 255;
          BPAT_ALT:  IMG[p] = (((p / LW) + (p % LW)) % 2) ? 255 : 0;
          default:   IMG[p] = 8'($urandom);
        endcase
      LWGT = new[LCH];
      foreach (LWGT[c])
        case (wpat)
          BPAT_ZERO: LWGT[c] = 9'h000;
          BPAT_ONES: LWGT[c] = 9'h1FF;
          BPAT_ALT:  LWGT[c] = c[0] ? 9'h155 : 9'h0AA;
          default:   LWGT[c] = 9'($urandom);
        endcase
      LT = new[LCH];
      foreach (LT[c])
        case (thr_mode)
          THR_MIN:    LT[c] = -32768;                          // output always 1
          THR_MAX:    LT[c] = 32767;                           // output always 0
          THR_RANDOM: LT[c] = int'($urandom % 4591) - 2295;   // full range of a sum
          // at the decision boundary: value == T gives 0, T - 1 gives 1
          THR_EXACT:  LT[c] = l1_value(c, c % no) - int'(c % 2);
          default:    LT[c] = int'($urandom % 601) - 300;
        endcase
      // parameters: {T[15:0], 7'b0, w[8:0]} per channel, two per word
      wwords.delete();
      for (int unsigned j = 0; j < (LCH + 1) / 2; j++) begin
         v = '0;
         for (int unsigned h = 0; h < 2; h++)
           if (2 * j + h < LCH) v[32*h +: 32] = {16'(LT[2*j + h]), 7'b0, LWGT[2*j + h]};
         wwords.push_back(v);
      end
      // image: 8 pixels per word, pixel 8j+b in byte b, the tail is 0
      xwords.delete();
      for (int unsigned j = 0; j < (LW * LH + 7) / 8; j++) begin
         v = '0;
         for (int unsigned b = 0; b < 8; b++)
           if (8 * j + b < LW * LH) v[8*b +: 8] = IMG[8 * j + b];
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
      string ps = lpool ? ", pool" : "";      // (a string: no padding of the shorter literal)
      if (l1)
        return $sformatf("first layer %0dx%0d, %0d channels%s, P@0x%08h (%0d B, %s) image@0x%08h (%0d B, %s) out@0x%08h (%0d B) thr=%s",
                         LW, LH, LCH, ps, waddr, wbytes, wpat.name(), xaddr, xbytes,
                         xpat.name(), dst, obytes, thr_mode.name());
      return $sformatf("C=%0d G=%0d D=%0d (alpha=%0d beta=%0d) W@0x%08h (%0d B, %s) X@0x%08h (%0d B, %s) out@0x%08h (%0d B) thr=%s",
                       C, G, D, G * m, C * n, waddr, wbytes, wpat.name(), xaddr, xbytes, xpat.name(),
                       dst, obytes, thr_mode.name());
   endfunction
endclass
