// ============================================================================
// Package: bnn_pkg
// Description:
//   UVM environment for the BNN core (modules/bnn_core), a reference flow for
//   verifying a stream-based ML accelerator:
//
//     sequence --> sequencer --> driver ==> DUT ==> output monitor --+
//     (layers)                    | input stream                     |
//                                 +--> input monitor --> reference    v
//                                        |             model --> scoreboard
//                                        +--> coverage
//
//   - bnn_layer_item: one layer job (C, G, D, data patterns, thresholds)
//   - bnn_layout:     stream encoding (driver) and decoding (reference model)
//   - the reference model sees only what the input monitor observed on the
//     DUT pins and decodes it independently of the driver
//   - the scoreboard compares every output bit (and the padding and 'last')
//   - functional coverage of the layer space and of back-pressure
//
//   Core parameters (M, N, dataflow) come from the test bench top through the
//   configuration object bnn_cfg, so the same environment checks every
//   configuration of the design space.
// ============================================================================

`include "uvm_macros.svh"

package bnn_pkg;

   import uvm_pkg::*;

   typedef bit [511:0] chunk_t;            // up to N = 512
   typedef enum {PAT_RANDOM, PAT_ZERO, PAT_ONE, PAT_ALT} pattern_e;
   typedef enum {THR_MEAN, THR_MIN, THR_MAX, THR_RANDOM} thr_mode_e;

   // =========================================================================
   // Configuration: core parameters and test knobs
   // =========================================================================
   class bnn_cfg extends uvm_object;
      `uvm_object_utils(bnn_cfg)
      int unsigned M = 8, N = 64, WS = 0, R = 64, BETA_MAX = 1024;
      int unsigned max_c = 6, max_g = 4, max_d = 8;
      int unsigned p_valid = 80;           // input: percent of cycles with valid
      int unsigned p_ready = 70;           // output: percent of cycles with ready
      function new(string name = "bnn_cfg");
         super.new(name);
      endfunction
      function int unsigned c_limit();
         return (WS || max_c * N <= BETA_MAX) ? max_c : BETA_MAX / N;
      endfunction
      function int unsigned d_limit();
         return (WS && R < max_d) ? R : max_d;
      endfunction
   endclass

   // =========================================================================
   // Transaction: one layer job
   // =========================================================================
   class bnn_layer_item extends uvm_sequence_item;
      `uvm_object_utils(bnn_layer_item)

      rand int unsigned C, G, D;
      rand pattern_e    w_pat, x_pat;
      rand thr_mode_e   thr_mode;
      int unsigned      c_max = 6, g_max = 4, d_max = 8;   // set before randomize

      constraint c_size {
         C inside {[1:c_max]};
         G inside {[1:g_max]};
         D inside {[1:d_max]};
      }
      constraint c_pat {
         w_pat dist {PAT_RANDOM := 6, PAT_ZERO := 1, PAT_ONE := 1, PAT_ALT := 1};
         x_pat dist {PAT_RANDOM := 6, PAT_ZERO := 1, PAT_ONE := 1, PAT_ALT := 1};
         thr_mode dist {THR_MEAN := 5, THR_MIN := 1, THR_MAX := 1, THR_RANDOM := 2};
      }

      // data, filled by fill() after randomization
      chunk_t w [][];       // w[neuron][chunk]
      chunk_t x [][];       // x[column][chunk]
      int     t [];         // threshold per neuron

      function new(string name = "bnn_layer_item");
         super.new(name);
      endfunction

      static function chunk_t pattern(pattern_e p, int unsigned n);
         chunk_t v = '0;
         case (p)
           PAT_ZERO: v = '0;
           PAT_ONE:  v = '1;
           PAT_ALT:  for (int i = 0; i < 512; i++) v[i] = i[0];
           default:  for (int i = 0; i < 512; i += 32) v[i +: 32] = $urandom;
         endcase
         if (n < 512) v &= (chunk_t'(1) << n) - 1;
         return v;
      endfunction

      function void fill(bnn_cfg cfg);
         int unsigned A = G * cfg.M, bits = C * cfg.N;
         w = new[A];  x = new[D];  t = new[A];
         foreach (w[a]) begin
            w[a] = new[C];
            foreach (w[a][c]) w[a][c] = pattern(w_pat, cfg.N);
            case (thr_mode)
              THR_MIN:    t[a] = 0;
              THR_MAX:    t[a] = bits;          // nothing can exceed it
              THR_RANDOM: t[a] = $urandom % (bits + 1);
              default:    t[a] = bits / 2 - 8 + $urandom % 17;
            endcase
         end
         foreach (x[d]) begin
            x[d] = new[C];
            foreach (x[d][c]) x[d][c] = pattern(x_pat, cfg.N);
         end
      endfunction

      function string convert2string();
         return $sformatf("layer C=%0d G=%0d D=%0d w=%s x=%s thr=%s",
                          C, G, D, w_pat.name(), x_pat.name(), thr_mode.name());
      endfunction
   endclass

   // Observed input job (input monitor -> reference model, coverage)
   class bnn_in_job extends uvm_object;
      `uvm_object_utils(bnn_in_job)
      int unsigned C, G, D;
      bit [63:0]   words [$];
      int unsigned stall_cycles;           // cycles with valid && !ready
      function new(string name = "bnn_in_job");
         super.new(name);
      endfunction
   endclass

   // Observed output job (output monitor -> scoreboard)
   class bnn_out_job extends uvm_object;
      `uvm_object_utils(bnn_out_job)
      bit [63:0]   words [$];
      int unsigned stall_cycles;           // cycles with valid && !ready
      function new(string name = "bnn_out_job");
         super.new(name);
      endfunction
   endclass

   // =========================================================================
   // Stream layout of the core (see bnn_core.sv): encode and decode
   // =========================================================================
   class bnn_layout;

      static function int unsigned tc(bnn_cfg cfg);
         return (16 * cfg.M + cfg.N - 1) / cfg.N;
      endfunction

      static function int unsigned chunks(bnn_cfg cfg, int unsigned C, G, D);
         if (!cfg.WS) return D * (C + G * (tc(cfg) + C * cfg.M));
         else         return G * (tc(cfg) + C * (cfg.M + D));
      endfunction

      static function int unsigned words(bnn_cfg cfg, int unsigned C, G, D);
         int unsigned n = chunks(cfg, C, G, D);
         return (cfg.N < 64) ? (n * cfg.N + 63) / 64 : n * cfg.N / 64;
      endfunction

      // item -> chunks in stream order
      static function void encode(bnn_cfg cfg, bnn_layer_item it, ref chunk_t q[$]);
         q.delete();
         if (!cfg.WS) begin
            for (int d = 0; d < it.D; d++) begin
               for (int c = 0; c < it.C; c++) q.push_back(it.x[d][c]);
               for (int g = 0; g < it.G; g++) begin
                  push_thr(cfg, it, g, q);
                  for (int c = 0; c < it.C; c++)
                    for (int i = 0; i < cfg.M; i++) q.push_back(it.w[g*cfg.M+i][c]);
               end
            end
         end else begin
            for (int g = 0; g < it.G; g++) begin
               push_thr(cfg, it, g, q);
               for (int c = 0; c < it.C; c++) begin
                  for (int i = 0; i < cfg.M; i++) q.push_back(it.w[g*cfg.M+i][c]);
                  for (int d = 0; d < it.D; d++) q.push_back(it.x[d][c]);
               end
            end
         end
      endfunction

      static function void push_thr(bnn_cfg cfg, bnn_layer_item it, int g, ref chunk_t q[$]);
         for (int k = 0; k < tc(cfg); k++) begin
            chunk_t c = '0;
            for (int j = 0; j < cfg.N / 16; j++)
              if (k * (cfg.N / 16) + j < cfg.M) c[j*16 +: 16] = 16'(it.t[g*cfg.M + k*(cfg.N/16) + j]);
            q.push_back(c);
         end
      endfunction

      // chunks -> 64-bit words (N < 64: several chunks per word)
      static function void to_words(bnn_cfg cfg, chunk_t q[$], ref bit [63:0] w[$]);
         w.delete();
         if (cfg.N < 64) begin
            for (int k = 0; k < q.size(); k += 64 / cfg.N) begin
               bit [63:0] wd = '0;
               for (int j = 0; j < 64 / cfg.N && k + j < q.size(); j++)
                 for (int b = 0; b < cfg.N; b++) wd[j*cfg.N + b] = q[k+j][b];
               w.push_back(wd);
            end
         end else begin
            foreach (q[k]) for (int j = 0; j < cfg.N / 64; j++) w.push_back(q[k][j*64 +: 64]);
         end
      endfunction

      // 64-bit words -> chunks
      static function void to_chunks(bnn_cfg cfg, bit [63:0] w[$], ref chunk_t q[$]);
         q.delete();
         if (cfg.N < 64) begin
            foreach (w[k])
              for (int j = 0; j < 64 / cfg.N; j++) begin
                 chunk_t c = '0;
                 for (int b = 0; b < cfg.N; b++) c[b] = w[k][j*cfg.N + b];
                 q.push_back(c);
              end
         end else begin
            for (int k = 0; k + cfg.N / 64 <= w.size(); k += cfg.N / 64) begin
               chunk_t c = '0;
               for (int j = 0; j < cfg.N / 64; j++) c[j*64 +: 64] = w[k+j];
               q.push_back(c);
            end
         end
      endfunction

      // observed stream -> layer data (reference model input)
      static function bnn_layer_item decode(bnn_cfg cfg, bnn_in_job job);
         bnn_layer_item it = new("decoded");
         chunk_t q[$];
         int p = 0;
         it.C = job.C;  it.G = job.G;  it.D = job.D;
         it.w = new[it.G * cfg.M];  it.x = new[it.D];  it.t = new[it.G * cfg.M];
         foreach (it.w[a]) it.w[a] = new[it.C];
         foreach (it.x[d]) it.x[d] = new[it.C];
         to_chunks(cfg, job.words, q);
         if (!cfg.WS) begin
            for (int d = 0; d < it.D; d++) begin
               for (int c = 0; c < it.C; c++) it.x[d][c] = q[p++];
               for (int g = 0; g < it.G; g++) begin
                  get_thr(cfg, it, g, q, p);
                  for (int c = 0; c < it.C; c++)
                    for (int i = 0; i < cfg.M; i++) it.w[g*cfg.M+i][c] = q[p++];
               end
            end
         end else begin
            for (int g = 0; g < it.G; g++) begin
               get_thr(cfg, it, g, q, p);
               for (int c = 0; c < it.C; c++) begin
                  for (int i = 0; i < cfg.M; i++) it.w[g*cfg.M+i][c] = q[p++];
                  for (int d = 0; d < it.D; d++) it.x[d][c] = q[p++];
               end
            end
         end
         return it;
      endfunction

      static function void get_thr(bnn_cfg cfg, bnn_layer_item it, int g, chunk_t q[$], ref int p);
         for (int k = 0; k < tc(cfg); k++) begin
            chunk_t c = q[p++];
            for (int j = 0; j < cfg.N / 16; j++)
              if (k * (cfg.N / 16) + j < cfg.M) it.t[g*cfg.M + k*(cfg.N/16) + j] = c[j*16 +: 16];
         end
      endfunction

      // reference model: expected output bits in output order
      static function void expected(bnn_cfg cfg, bnn_layer_item it, ref bit e[$]);
         chunk_t mask = (cfg.N == 512) ? '1 : ((chunk_t'(1) << cfg.N) - 1);
         e.delete();
         for (int o = 0; o < (cfg.WS ? it.G : it.D); o++)
           for (int p = 0; p < (cfg.WS ? it.D : it.G); p++)
             for (int i = 0; i < cfg.M; i++) begin
                int g = cfg.WS ? o : p, d = cfg.WS ? p : o, cnt = 0;
                for (int c = 0; c < it.C; c++) cnt += $countones(~(it.w[g*cfg.M+i][c] ^ it.x[d][c]) & mask);
                e.push_back(cnt > it.t[g*cfg.M+i]);
             end
      endfunction
   endclass

   // =========================================================================
   // Sequences
   // =========================================================================
   class bnn_layer_seq extends uvm_sequence #(bnn_layer_item);
      `uvm_object_utils(bnn_layer_seq)
      int unsigned n_layers = 20;
      bnn_cfg      cfg;
      function new(string name = "bnn_layer_seq");
         super.new(name);
      endfunction
      // hook for derived sequences: constrain the item further
      virtual function void shape(bnn_layer_item it, int k);
      endfunction
      task body();
         if (!uvm_config_db#(bnn_cfg)::get(null, "*", "bnn_cfg", cfg))
           `uvm_fatal("SEQ", "no bnn_cfg")
         for (int k = 0; k < n_layers; k++) begin
            bnn_layer_item it = bnn_layer_item::type_id::create($sformatf("layer%0d", k));
            start_item(it);
            it.c_max = cfg.c_limit();  it.g_max = cfg.max_g;  it.d_max = cfg.d_limit();
            if (!it.randomize()) `uvm_error("SEQ", "randomize failed")
            shape(it, k);
            it.fill(cfg);
            finish_item(it);
         end
      endtask
   endclass

   // corner layers: smallest, largest, constant data, extreme thresholds
   class bnn_corner_seq extends bnn_layer_seq;
      `uvm_object_utils(bnn_corner_seq)
      function new(string name = "bnn_corner_seq");
         super.new(name);
         n_layers = 12;
      endfunction
      virtual function void shape(bnn_layer_item it, int k);
         case (k % 6)
           0: begin it.C = 1;          it.G = 1;          it.D = 1;          end
           1: begin it.C = it.c_max;   it.G = it.g_max;   it.D = it.d_max;   end
           2: begin it.w_pat = PAT_ONE;  it.x_pat = PAT_ONE;  end   // all XNOR = 1
           3: begin it.w_pat = PAT_ZERO; it.x_pat = PAT_ONE;  end   // all XNOR = 0
           4: it.thr_mode = (k < 6) ? THR_MIN : THR_MAX;
           5: begin it.w_pat = PAT_ALT;  it.x_pat = PAT_ALT;  it.C = it.c_max; end
         endcase
      endfunction
   endclass

   // =========================================================================
   // Agent components
   // =========================================================================
   class bnn_driver extends uvm_driver #(bnn_layer_item);
      `uvm_component_utils(bnn_driver)
      virtual bnn_if vif;
      bnn_cfg        cfg;
      function new(string name, uvm_component parent);
         super.new(name, parent);
      endfunction
      function void build_phase(uvm_phase phase);
         if (!uvm_config_db#(virtual bnn_if)::get(this, "", "vif", vif)) `uvm_fatal("DRV", "no vif")
         if (!uvm_config_db#(bnn_cfg)::get(this, "", "bnn_cfg", cfg))   `uvm_fatal("DRV", "no bnn_cfg")
      endfunction
      task run_phase(uvm_phase phase);
         chunk_t    q[$];
         bit [63:0] w[$];
         vif.drv_cb.s_valid <= 1'b0;
         @(posedge vif.rst_n);
         forever begin
            seq_item_port.get_next_item(req);
            `uvm_info("DRV", req.convert2string(), UVM_MEDIUM)
            bnn_layout::encode(cfg, req, q);
            bnn_layout::to_words(cfg, q, w);
            vif.drv_cb.cfg_chunks <= 16'(req.C);
            vif.drv_cb.cfg_groups <= 16'(req.G);
            vif.drv_cb.cfg_cols   <= 16'(req.D);
            @(vif.drv_cb);
            foreach (w[k]) begin
               while (($urandom % 100) >= cfg.p_valid) begin
                  vif.drv_cb.s_valid <= 1'b0;
                  @(vif.drv_cb);
               end
               vif.drv_cb.s_valid <= 1'b1;
               vif.drv_cb.s_data  <= w[k];
               do @(vif.drv_cb); while (!vif.drv_cb.s_ready);
            end
            vif.drv_cb.s_valid <= 1'b0;
            // the configuration must stay stable until the job is done
            do @(vif.drv_cb); while (!vif.drv_cb.done);
            seq_item_port.item_done();
         end
      endtask
   endclass

   // output back-pressure: ready with probability p_ready (changed by tests)
   class bnn_sink extends uvm_component;
      `uvm_component_utils(bnn_sink)
      virtual bnn_if vif;
      bnn_cfg        cfg;
      function new(string name, uvm_component parent);
         super.new(name, parent);
      endfunction
      function void build_phase(uvm_phase phase);
         void'(uvm_config_db#(virtual bnn_if)::get(this, "", "vif", vif));
         void'(uvm_config_db#(bnn_cfg)::get(this, "", "bnn_cfg", cfg));
      endfunction
      task run_phase(uvm_phase phase);
         forever begin
            vif.drv_cb.m_ready <= (($urandom % 100) < cfg.p_ready);
            @(vif.drv_cb);
         end
      endtask
   endclass

   class bnn_in_monitor extends uvm_monitor;
      `uvm_component_utils(bnn_in_monitor)
      virtual bnn_if vif;
      bnn_cfg        cfg;
      uvm_analysis_port #(bnn_in_job) ap;
      function new(string name, uvm_component parent);
         super.new(name, parent);
         ap = new("ap", this);
      endfunction
      function void build_phase(uvm_phase phase);
         void'(uvm_config_db#(virtual bnn_if)::get(this, "", "vif", vif));
         void'(uvm_config_db#(bnn_cfg)::get(this, "", "bnn_cfg", cfg));
      endfunction
      task run_phase(uvm_phase phase);
         bnn_in_job job;
         int unsigned need;
         forever begin
            @(vif.mon_cb);
            if (!vif.rst_n) continue;
            if (vif.mon_cb.s_valid && !vif.mon_cb.s_ready && job != null) job.stall_cycles++;
            if (vif.mon_cb.s_valid && vif.mon_cb.s_ready) begin
               if (job == null) begin           // first word: a new job starts
                  job   = bnn_in_job::type_id::create("in_job");
                  job.C = vif.mon_cb.cfg_chunks;
                  job.G = vif.mon_cb.cfg_groups;
                  job.D = vif.mon_cb.cfg_cols;
                  need  = bnn_layout::words(cfg, job.C, job.G, job.D);
               end
               job.words.push_back(vif.mon_cb.s_data);
               if (job.words.size() == need) begin
                  ap.write(job);
                  job = null;
               end
            end
         end
      endtask
   endclass

   class bnn_out_monitor extends uvm_monitor;
      `uvm_component_utils(bnn_out_monitor)
      virtual bnn_if vif;
      uvm_analysis_port #(bnn_out_job) ap;
      function new(string name, uvm_component parent);
         super.new(name, parent);
         ap = new("ap", this);
      endfunction
      function void build_phase(uvm_phase phase);
         void'(uvm_config_db#(virtual bnn_if)::get(this, "", "vif", vif));
      endfunction
      task run_phase(uvm_phase phase);
         bnn_out_job job;
         forever begin
            @(vif.mon_cb);
            if (!vif.rst_n) continue;
            if (job == null) job = bnn_out_job::type_id::create("out_job");
            if (vif.mon_cb.m_valid && !vif.mon_cb.m_ready) job.stall_cycles++;
            if (vif.mon_cb.m_valid && vif.mon_cb.m_ready) begin
               job.words.push_back(vif.mon_cb.m_data);
               if (vif.mon_cb.m_last) begin
                  ap.write(job);
                  job = null;
               end
            end
         end
      endtask
   endclass

   class bnn_agent extends uvm_agent;
      `uvm_component_utils(bnn_agent)
      uvm_sequencer #(bnn_layer_item) sqr;
      bnn_driver      drv;
      bnn_sink        sink;
      bnn_in_monitor  in_mon;
      bnn_out_monitor out_mon;
      function new(string name, uvm_component parent);
         super.new(name, parent);
      endfunction
      function void build_phase(uvm_phase phase);
         sqr     = uvm_sequencer#(bnn_layer_item)::type_id::create("sqr", this);
         drv     = bnn_driver::type_id::create("drv", this);
         sink    = bnn_sink::type_id::create("sink", this);
         in_mon  = bnn_in_monitor::type_id::create("in_mon", this);
         out_mon = bnn_out_monitor::type_id::create("out_mon", this);
      endfunction
      function void connect_phase(uvm_phase phase);
         drv.seq_item_port.connect(sqr.seq_item_export);
      endfunction
   endclass

   // =========================================================================
   // Reference model, scoreboard, coverage
   // =========================================================================
   class bnn_scoreboard extends uvm_component;
      `uvm_component_utils(bnn_scoreboard)
      uvm_tlm_analysis_fifo #(bnn_in_job)  in_fifo;
      uvm_tlm_analysis_fifo #(bnn_out_job) out_fifo;
      bnn_cfg      cfg;
      int unsigned jobs, bits, errors;
      function new(string name, uvm_component parent);
         super.new(name, parent);
         in_fifo  = new("in_fifo", this);
         out_fifo = new("out_fifo", this);
      endfunction
      function void build_phase(uvm_phase phase);
         void'(uvm_config_db#(bnn_cfg)::get(this, "", "bnn_cfg", cfg));
      endfunction
      task run_phase(uvm_phase phase);
         bnn_in_job     ij;
         bnn_out_job    oj;
         bnn_layer_item it;
         bit            e[$];
         forever begin
            in_fifo.get(ij);
            out_fifo.get(oj);
            it = bnn_layout::decode(cfg, ij);           // reference model
            bnn_layout::expected(cfg, it, e);
            compare(e, oj);
         end
      endtask
      function void compare(bit e[$], bnn_out_job oj);
         int unsigned nw = (e.size() + 63) / 64;
         int unsigned err0 = errors;
         jobs++;
         if (oj.words.size() != nw) begin
            errors++;
            `uvm_error("SCB", $sformatf("job %0d: %0d output words, expected %0d", jobs, oj.words.size(), nw))
         end
         for (int k = 0; k < oj.words.size() && k < nw; k++)
           for (int b = 0; b < 64; b++) begin
              bit exp = (64*k + b < e.size()) ? e[64*k + b] : 1'b0;   // padding is 0
              if (oj.words[k][b] !== exp) begin
                 errors++;
                 if (errors - err0 <= 5)
                   `uvm_error("SCB", $sformatf("job %0d: output bit %0d is %b, expected %b", jobs, 64*k + b, oj.words[k][b], exp))
              end
              bits++;
           end
         if (errors == err0)
           `uvm_info("SCB", $sformatf("job %0d: %0d output bits match", jobs, e.size()), UVM_HIGH)
      endfunction
      function void report_phase(uvm_phase phase);
         `uvm_info("SCB", $sformatf("%0d jobs, %0d output bits compared, %0d errors, %0d jobs left unchecked",
                                    jobs, bits, errors, in_fifo.used() + out_fifo.used()), UVM_NONE)
         if (in_fifo.used() != out_fifo.used())
           `uvm_error("SCB", "number of input and output jobs differs")
      endfunction
   endclass

   class bnn_coverage extends uvm_subscriber #(bnn_in_job);
      `uvm_component_utils(bnn_coverage)
      bnn_cfg      cfg;
      int unsigned C, G, D, cmax, dmax, stall;
      int unsigned c_cat, d_cat;   // 0: one, 1: between, 2: maximum (Verilator: constant bins)
      static function int unsigned cat(int unsigned v, int unsigned vmax);
         return (v == 1) ? 0 : (v == vmax) ? 2 : 1;
      endfunction
      // one covergroup per aspect: Verilator reports coverage per covergroup
      // only (get_coverage of a single coverpoint is not supported)
      covergroup cg_size;
         cp_c: coverpoint c_cat { bins one = {0};  bins mid = {1};  bins max = {2}; }
         cp_g: coverpoint G     { bins one = {1};  bins many = {[2:$]}; }
         cp_d: coverpoint d_cat { bins one = {0};  bins mid = {1};  bins max = {2}; }
      endgroup
      covergroup cg_cross;
         cp_c: coverpoint c_cat { bins one = {0};  bins mid = {1};  bins max = {2}; }
         cp_g: coverpoint G     { bins one = {1};  bins many = {[2:$]}; }
         cp_d: coverpoint d_cat { bins one = {0};  bins mid = {1};  bins max = {2}; }
         x_size: cross cp_c, cp_g, cp_d;
      endgroup
      covergroup cg_stall;
         cp_stall: coverpoint stall { bins none = {0};  bins some = {[1:$]}; }
      endgroup
      function new(string name, uvm_component parent);
         super.new(name, parent);
         cg_size = new();  cg_cross = new();  cg_stall = new();
      endfunction
      function void build_phase(uvm_phase phase);
         void'(uvm_config_db#(bnn_cfg)::get(this, "", "bnn_cfg", cfg));
         cmax = cfg.c_limit();  dmax = cfg.d_limit();
      endfunction
      function void write(bnn_in_job t);
         C = t.C;  G = t.G;  D = t.D;  stall = t.stall_cycles;
         c_cat = cat(C, cmax);  d_cat = cat(D, dmax);
         cg_size.sample();  cg_cross.sample();  cg_stall.sample();
      endfunction
      function void report_phase(uvm_phase phase);
         `uvm_info("COV", $sformatf("layer coverage: sizes %0.1f %%, C x G x D %0.1f %%, input stalls %0.1f %%",
                                    cg_size.get_coverage(), cg_cross.get_coverage(), cg_stall.get_coverage()), UVM_NONE)
      endfunction
   endclass

   // =========================================================================
   // Environment and tests
   // =========================================================================
   class bnn_env extends uvm_env;
      `uvm_component_utils(bnn_env)
      bnn_agent      agent;
      bnn_scoreboard scb;
      bnn_coverage   cov;
      function new(string name, uvm_component parent);
         super.new(name, parent);
      endfunction
      function void build_phase(uvm_phase phase);
         agent = bnn_agent::type_id::create("agent", this);
         scb   = bnn_scoreboard::type_id::create("scb", this);
         cov   = bnn_coverage::type_id::create("cov", this);
      endfunction
      function void connect_phase(uvm_phase phase);
         agent.in_mon.ap.connect(scb.in_fifo.analysis_export);
         agent.out_mon.ap.connect(scb.out_fifo.analysis_export);
         agent.in_mon.ap.connect(cov.analysis_export);
      endfunction
   endclass

   class bnn_base_test extends uvm_test;
      `uvm_component_utils(bnn_base_test)
      bnn_env env;
      bnn_cfg cfg;
      function new(string name, uvm_component parent);
         super.new(name, parent);
      endfunction
      function void build_phase(uvm_phase phase);
         if (!uvm_config_db#(bnn_cfg)::get(this, "", "bnn_cfg", cfg)) `uvm_fatal("TEST", "no bnn_cfg")
         env = bnn_env::type_id::create("env", this);
      endfunction
      virtual task run_seqs();
         bnn_layer_seq s = bnn_layer_seq::type_id::create("s");
         s.start(env.agent.sqr);
      endtask
      task run_phase(uvm_phase phase);
         phase.raise_objection(this);
         run_seqs();
         repeat (20) @(posedge env.agent.drv.vif.clk);
         phase.drop_objection(this);
      endtask
      function void report_phase(uvm_phase phase);
         uvm_report_server rs = uvm_report_server::get_server();
         if (rs.get_severity_count(UVM_ERROR) + rs.get_severity_count(UVM_FATAL) == 0 && env.scb.jobs > 0)
           `uvm_info("TEST", "PASS", UVM_NONE)
         else
           `uvm_info("TEST", "FAIL", UVM_NONE)
      endfunction
   endclass

   // random layers, then corner layers, then phases of back-pressure
   class bnn_full_test extends bnn_base_test;
      `uvm_component_utils(bnn_full_test)
      function new(string name, uvm_component parent);
         super.new(name, parent);
      endfunction
      virtual task run_seqs();
         bnn_layer_seq  rs = bnn_layer_seq::type_id::create("rs");
         bnn_corner_seq cs = bnn_corner_seq::type_id::create("cs");
         rs.n_layers = 30;
         rs.start(env.agent.sqr);
         cs.start(env.agent.sqr);
         // no back-pressure, full input rate
         cfg.p_valid = 100;  cfg.p_ready = 100;
         rs.n_layers = 10;  rs.start(env.agent.sqr);
         // heavy back-pressure
         cfg.p_valid = 100;  cfg.p_ready = 20;
         rs.start(env.agent.sqr);
      endtask
   endclass

endpackage
