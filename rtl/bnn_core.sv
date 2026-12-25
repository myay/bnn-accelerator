// ============================================================================
// Module: bnn_core
// Description:
//   Binary neural network (BNN) layer accelerator for the NPU wrapper, after
//   the DAEBI architecture (M computing units with N XNOR gates each, popcount
//   adder tree, accumulator, binarization), as parameterizable SystemVerilog.
//
//   One layer computes, for every neuron a and input column d,
//       out[a][d] = popcount(XNOR(W[a], X[d])) > T[a]
//   (W: weights, X: inputs, beta bits each, T: threshold on the popcount).
//   Padding bits (beta not a multiple of N, alpha not a multiple of M) are
//   handled by software: pad with equal bits and add the padding to T.
//
// Parameters (design space)
//   M         computing units (PEs) in parallel, M divides 64
//   N         XNOR gates per PE, N = 16, 32, 64, 128, ...
//   DATAFLOW  0 = output stationary (OS), 1 = weight stationary (WS)
//   R         WS only: accumulator registers per PE = max. columns per job
//   BETA_MAX  OS only: input buffer, max. bits per neuron (C*N <= BETA_MAX)
//   PC_PIPE   popcount pipeline: register after every PC_PIPE levels (0: none)
//   SPLIT     1: inputs come on their own stream sx_* (own read DMA, own SRAM);
//             s_* then carries thresholds and weights only
//   XBUF      WS only, 1: input buffer. The inputs of a job arrive only once
//             (with group 0) and are stored; groups 1..G-1 read them from the
//             buffer (C*D <= XB_DEPTH chunks). Needs N >= 64.
//   XB_DEPTH  depth of the input buffer in chunks of N bits
//   WBUF      OS only, 1: weight buffer, M lanes of N bits. The weight block
//             of a job arrives only once (with column 0) and is stored, one
//             row per group for the thresholds and one row per chunk with the
//             weights of all M units; columns 1..D-1 read one row per cycle,
//             so a step needs one cycle instead of M (G*(1+C) <= WB_DEPTH).
//             Needs N >= 64.
//   WB_DEPTH  depth of the weight buffer in rows
//   WPRE      WS with SPLIT only, 1: weight prefetch. A weight loader takes
//             thresholds and weights from s_* into a second weight register
//             set while the units compute; the sets are swapped at the first
//             input of the next chunk, so loading the M weights costs no
//             compute cycles (without WPRE: D steps per M + D cycles).
//
// Interfaces
//   s_*  64-bit input stream (from the read DMA), cut into N-bit chunks
//   sx_* SPLIT = 1: 64-bit stream of the inputs (from the second read DMA)
//   m_*  64-bit output stream (to the write DMA), output bits packed LSB first
//   cfg_chunks_i  C = beta/N chunks per neuron
//   cfg_groups_i  G = alpha/M neuron groups
//   cfg_cols_i    D = delta input columns (WS: D <= R)
//
// Input stream (chunks of N bits; thresholds: N/16 per chunk, 16 bits each,
// threshold j of a chunk in bits [16j+15:16j], TC = ceil(M*16/N) chunks)
//   OS: for d in D: X[d][0..C-1] (into the input buffer, C*N <= BETA_MAX);
//                   for g in G: T[g*M..] (TC chunks); for c in C: W[g*M+0..M-1][c]
//   WS: for g in G: T[g*M..] (TC chunks); for c in C: W[g*M+0..M-1][c], X[0..D-1][c]
//   The weight part is the same in both: per group TC threshold chunks, then
//   for c: for i: W[g*M+i][c]. Stored once in memory, the "weight block" is
//   read again for every column (OS); WS reads the inputs again per group.
//   SPLIT = 1: the same order, but the X chunks come on sx_*, the rest on s_*.
//   XBUF = 1: the X chunks of groups 1..G-1 are not sent (they come from the
//   input buffer).
// Output stream (M bits per output step, neuron g*M+i in bit i of the step)
//   OS: for d in D: for g in G: M bits      WS: for g in G: for d in D: M bits
//   The last word of a job is padded with zeros and carries m_last_o.
//
// Pipeline: chunk -> registers (X, W[M], T banks) -> fire -> XNOR + popcount
// (PC_PIPE stages) -> [WS: accumulator read, with -T on the first chunk] ->
// accumulate (OS: + threshold on the first chunk) -> [WS: output register] ->
// pack.
// The threshold is subtracted when the accumulator starts (acc = popc - T),
// so the binarization is just "acc > 0". Two threshold banks (alternating
// per group) let the next group load its thresholds while the previous one is
// still in the pipeline; an interlock stalls only if that bank is still used.
// A full output register with m_ready_i low stalls the whole core.
// ============================================================================

module bnn_core #(
   parameter int unsigned M        = 4,
   parameter int unsigned N        = 64,
   parameter int unsigned DATAFLOW = 0,     // 0 = OS, 1 = WS
   parameter int unsigned R        = 64,    // WS: accumulators per PE
   parameter int unsigned PC_PIPE  = 2,
   parameter int unsigned BETA_MAX = 1024,  // OS: input buffer, max. bits per neuron
   parameter int unsigned ACC_W    = 16,    // signed accumulator width
   parameter bit          SPLIT    = 0,     // inputs on their own stream sx_*
   parameter bit          XBUF     = 0,     // WS: input buffer
   parameter int unsigned XB_DEPTH = 256,   // input buffer depth in chunks
   parameter bit          WPRE     = 0,     // WS + SPLIT: weight prefetch
   parameter bit          WBUF     = 0,     // OS: weight buffer (M lanes)
   parameter int unsigned WB_DEPTH = 256    // weight buffer depth in rows
) (
   input  logic        clk_i,
   input  logic        rst_ni,

   input  logic [15:0] cfg_chunks_i,
   input  logic [15:0] cfg_groups_i,
   input  logic [15:0] cfg_cols_i,

   input  logic [63:0] s_data_i,
   input  logic        s_valid_i,
   output logic        s_ready_o,

   input  logic [63:0] sx_data_i,       // SPLIT = 1 only
   input  logic        sx_valid_i,
   output logic        sx_ready_o,

   output logic [63:0] m_data_o,
   output logic        m_valid_o,
   input  logic        m_ready_i,
   output logic        m_last_o,

   output logic        busy_o,
   output logic        done_o          // one-cycle pulse at the end of a job
);

   localparam bit          WS     = (DATAFLOW == 1);
   localparam int unsigned NACC   = WS ? R : 1;            // accumulators per PE
   localparam int unsigned AW     = (NACC > 1) ? $clog2(NACC) : 1;
   localparam int unsigned MW     = (M > 1) ? $clog2(M) : 1;
   localparam int unsigned CW     = $clog2(N) + 1;         // popcount width
   localparam int unsigned STEPS  = 64 / M;                // output steps per word
   localparam int unsigned SW     = (STEPS > 1) ? $clog2(STEPS) : 1;
   localparam int unsigned PC_LAT = (PC_PIPE == 0) ? 0 : $clog2(N) / PC_PIPE;
   localparam int unsigned TPC    = N / ACC_W;                  // thresholds per chunk
   localparam int unsigned TC     = (M + TPC - 1) / TPC;        // threshold chunks per group
   localparam int unsigned XBC    = WS ? 1 : ((BETA_MAX + N - 1) / N); // OS input buffer chunks
   localparam int unsigned XW     = (XBC > 1) ? $clog2(XBC) : 1;

   initial begin
      if (M == 0 || M > 64 || 64 % M != 0) $error("bnn_core: M must divide 64");
      if (N < 16) $error("bnn_core: N must be >= 16 (thresholds use 16 bits of a chunk)");
      if (DATAFLOW > 1) $error("bnn_core: DATAFLOW must be 0 (OS) or 1 (WS)");
      if (XBUF && !WS) $error("bnn_core: XBUF (input buffer) is for WS only");
      if ((XBUF || SPLIT) && N < 64) $error("bnn_core: SPLIT and XBUF need N >= 64");
      if (WPRE && !(WS && SPLIT)) $error("bnn_core: WPRE needs WS and SPLIT");
      if (WBUF && WS) $error("bnn_core: WBUF (weight buffer) is for OS only");
      if (WBUF && N < 64) $error("bnn_core: WBUF needs N >= 64");
   end

   // =========================================================================
   // INPUT: 64-bit words -> N-bit chunks
   // =========================================================================
   // Up to three chunk sources: the main stream (all chunks, or thresholds
   // and weights with SPLIT), the input stream (SPLIT) and the input buffer
   // (XBUF, groups 1..G-1). The sequencer takes from the one its phase needs.
   logic [N-1:0] ch_data;
   logic         ch_valid, ch_ready;
   logic         trig_final;    // the chunk taken now is the last of the job
   logic         sel_x, sel_buf;  // the next chunk is an input / from the buffer
   logic         sel_wide;        // WBUF: the next THR/WGT row from the weight buffer
   logic [N-1:0] brow [M];        // WBUF: row of the weight buffer (M lanes)
   logic         brow_valid;

   logic [N-1:0] gw_data, gx_data, bx_data;
   logic         gw_valid, gx_valid, bx_valid;
   logic         gw_ready, gx_ready, bx_ready;

   bnn_gearbox #(.N(N)) i_gearbox (
      .clk_i, .rst_ni,
      .s_data_i, .s_valid_i, .s_ready_o,
      .m_data_o (gw_data), .m_valid_o (gw_valid), .m_ready_i (gw_ready),
      .flush_i  (trig_final)    // last chunk of a job: drop the rest of the word
   );

   if (SPLIT) begin : g_split
      bnn_gearbox #(.N(N)) i_gearbox_x (
         .clk_i, .rst_ni,
         .s_data_i (sx_data_i), .s_valid_i (sx_valid_i), .s_ready_o (sx_ready_o),
         .m_data_o (gx_data), .m_valid_o (gx_valid), .m_ready_i (gx_ready),
         .flush_i  (trig_final)
      );
   end else begin : g_nosplit
      assign gx_data    = gw_data;
      assign gx_valid   = gw_valid;
      assign sx_ready_o = 1'b0;
   end

   always_comb begin
      if (sel_wide) begin
         ch_data = brow[0];  ch_valid = brow_valid;
      end else if (sel_buf) begin
         ch_data = bx_data;  ch_valid = bx_valid;
      end else if (sel_x) begin
         ch_data = gx_data;  ch_valid = gx_valid;
      end else begin
         ch_data = gw_data;  ch_valid = gw_valid;
      end
   end
   assign bx_ready = sel_buf && ch_ready;
   assign gx_ready = SPLIT && sel_x && !sel_buf && ch_ready;
   logic wl_ready;                          // WPRE: the weight loader takes a chunk
   assign gw_ready = WPRE ? wl_ready : ((SPLIT ? !sel_x : !sel_buf) && !sel_wide && ch_ready);

   // =========================================================================
   // STALL: the output register is full and not accepted
   // =========================================================================
   logic en;
   assign en = !(m_valid_o && !m_ready_i);

   // =========================================================================
   // SEQUENCER: what is the next chunk?
   // =========================================================================
   typedef enum logic [1:0] {PH_THR, PH_WGT, PH_INP} phase_e;

   phase_e        phase_q;
   logic [15:0]   k_q;          // index inside the phase (PE or column)
   logic [15:0]   c_q, g_q, d_q;
   logic          bank_q;       // threshold bank of the current group

   logic [15:0]   C, G, D;
   assign C = cfg_chunks_i;
   assign G = cfg_groups_i;
   assign D = cfg_cols_i;

   assign sel_x   = (phase_q == PH_INP);
   assign sel_buf = XBUF && sel_x && (g_q != 0);
   assign sel_wide = WBUF && !sel_x && (d_q != 0);

   // Operand registers
   logic [N-1:0]       x_q;                 // WS: current input chunk
   logic [N-1:0]       xbuf_q [XBC];        // OS: input column buffer
   logic [N-1:0]       w_q    [M];
   logic [ACC_W-1:0]   thr_q  [2][M];

   // Threshold interlock: first steps in flight per bank. bank_busy_q[b] is
   // (inflight_q[b] != 0), registered, so the ready path has no compare.
   // WPRE never enters PH_THR (the weight loader checks the bank instead).
   logic [15:0]  inflight_q [2];
   logic [1:0]   bank_busy_q;
   logic         thr_block;
   assign thr_block = !WPRE && (phase_q == PH_THR) && (k_q == 0) && bank_busy_q[!bank_q];

   logic take;
   // WPRE: the first input of a chunk needs the prefetched weights
   logic wfull_q;                           // WPRE: next weights complete
   logic need_w;
   assign need_w   = WPRE && (k_q == 0) && !wfull_q;
   assign ch_ready = en && !thr_block && !need_w;
   assign take     = ch_valid && ch_ready;

   // Fire: one compute step for all M PEs, one cycle after its last operand
   logic          fire_q, f_first_q, f_last_q, f_final_q, f_bank_q;
   logic [AW-1:0] f_acc_q;
   logic [XW-1:0] f_xc_q;                   // OS: chunk index in the input buffer

   // Decoded events of the chunk taken in this cycle
   logic trig, trig_first, trig_last;
   logic [AW-1:0] trig_acc;

   always_comb begin
      trig       = 1'b0;
      trig_first = (c_q == 0);
      trig_last  = (c_q == C - 1);
      trig_acc   = WS ? AW'(k_q) : '0;
      trig_final = 1'b0;
      if (take) begin
         if (!WS && phase_q == PH_WGT && (k_q == M - 1 || sel_wide)) begin
            trig       = 1'b1;
            trig_final = trig_last && (g_q == G - 1) && (d_q == D - 1);
         end
         if (WS && phase_q == PH_INP) begin
            trig       = 1'b1;
            trig_final = trig_last && (g_q == G - 1) && (k_q == D - 1);
         end
      end
   end

   // Order of the chunks (k_q counts inside a phase)
   //   OS: for d: INP x C (input buffer); for g: THR x TC; for c: WGT x M
   //   WS: for g: THR x TC; for c: WGT x M, INP x D
   always_ff @(posedge clk_i or negedge rst_ni) begin
      if (!rst_ni) begin
         phase_q <= (WS && !WPRE) ? PH_THR : PH_INP;
         k_q     <= '0;
         c_q     <= '0;
         g_q     <= '0;
         d_q     <= '0;
         bank_q  <= 1'b0;
      end else if (take) begin
         unique case (phase_q)
           PH_THR: begin
              if (k_q == 0) bank_q <= !bank_q;          // new group: other bank
              if (k_q == TC - 1 || sel_wide) begin       // (a buffer row: all TC at once)
                 k_q     <= '0;
                 c_q     <= '0;
                 phase_q <= PH_WGT;
              end else begin
                 k_q <= k_q + 1'b1;
              end
           end
           PH_INP: begin
              if (!WS) begin
                 if (k_q != C - 1) begin
                    k_q <= k_q + 1'b1;                   // OS: fill the buffer
                 end else begin
                    k_q     <= '0;
                    g_q     <= '0;
                    phase_q <= PH_THR;                   // then the groups
                 end
              end else if (k_q != D - 1) begin
                 k_q <= k_q + 1'b1;                      // WS: next column
              end else begin
                 k_q <= '0;
                 if (c_q != C - 1) begin
                    c_q     <= c_q + 1'b1;
                    phase_q <= WPRE ? PH_INP : PH_WGT;   // WPRE: weights from the loader
                 end else begin
                    c_q     <= '0;
                    phase_q <= WPRE ? PH_INP : PH_THR;
                    g_q     <= (g_q == G - 1) ? '0 : g_q + 1'b1;
                 end
              end
           end
           PH_WGT: begin
              if (k_q != M - 1 && !sel_wide) begin       // (a buffer row: all M at once)
                 k_q <= k_q + 1'b1;
              end else begin
                 k_q <= '0;
                 if (WS) begin
                    phase_q <= PH_INP;                   // WS: then D inputs
                 end else if (c_q != C - 1) begin
                    c_q <= c_q + 1'b1;                   // OS: next chunk
                 end else begin
                    c_q <= '0;
                    if (g_q != G - 1) begin
                       g_q     <= g_q + 1'b1;            // OS: next group
                       phase_q <= PH_THR;
                    end else begin
                       g_q     <= '0;                    // OS: next column
                       d_q     <= (d_q == D - 1) ? '0 : d_q + 1'b1;
                       phase_q <= PH_INP;
                    end
                 end
              end
           end
           default: phase_q <= PH_THR;
         endcase
      end
   end

   // =========================================================================
   // WEIGHT LOADER (WPRE): thresholds and weights from s_* in their own
   // order (for g: THR x TC; for c: WGT x M) into the threshold banks and
   // w_nxt; at most one chunk of weights ahead of the computation.
   // =========================================================================
   logic [N-1:0]  w_nxt [M];
   logic          wl_thr_q;                 // loading thresholds (else weights)
   logic [15:0]   wl_k_q, wl_c_q;
   logic          wl_bank_q, nxt_bank_q, cmp_bank_q;
   logic          wl_take, wl_block, swap;

   assign swap     = WPRE && take && (k_q == 0);            // first input of a chunk
   assign wl_block = wl_thr_q && (wl_k_q == 0) && bank_busy_q[!wl_bank_q];
   assign wl_ready = WPRE && !wfull_q && !wl_block;
   assign wl_take  = wl_ready && gw_valid;

   if (WPRE) begin : g_wpre
      always_ff @(posedge clk_i or negedge rst_ni) begin
         if (!rst_ni) begin
            wl_thr_q   <= 1'b1;
            wl_k_q     <= '0;
            wl_c_q     <= '0;
            wl_bank_q  <= 1'b0;
            nxt_bank_q <= 1'b0;
            cmp_bank_q <= 1'b0;
            wfull_q    <= 1'b0;
         end else begin
            if (swap) begin
               wfull_q    <= 1'b0;
               cmp_bank_q <= nxt_bank_q;
            end
            if (wl_take) begin
               if (wl_thr_q) begin
                  if (wl_k_q == 0) wl_bank_q <= !wl_bank_q;     // new group: other bank
                  if (wl_k_q == TC - 1) begin
                     wl_k_q   <= '0;
                     wl_thr_q <= 1'b0;
                  end else begin
                     wl_k_q <= wl_k_q + 1'b1;
                  end
               end else if (wl_k_q != M - 1) begin
                  wl_k_q <= wl_k_q + 1'b1;
               end else begin
                  wl_k_q     <= '0;
                  wfull_q    <= 1'b1;
                  nxt_bank_q <= wl_bank_q;
                  if (wl_c_q != C - 1) begin
                     wl_c_q <= wl_c_q + 1'b1;
                  end else begin
                     wl_c_q   <= '0;
                     wl_thr_q <= 1'b1;                   // next group
                  end
               end
            end
         end
      end
   end else begin : g_nowpre
      assign wl_thr_q   = 1'b0;
      assign wl_k_q     = '0;
      assign wl_c_q     = '0;
      assign wl_bank_q  = 1'b0;
      assign nxt_bank_q = 1'b0;
      assign cmp_bank_q = 1'b0;
      assign wfull_q    = 1'b0;
   end

   // Operand registers
   always_ff @(posedge clk_i) begin
      if (take) begin
         if (phase_q == PH_INP && WS)  x_q <= ch_data;
         if (phase_q == PH_INP && !WS) xbuf_q[k_q[XW-1:0]] <= ch_data;
         if (phase_q == PH_WGT) w_q[k_q[MW-1:0]] <= ch_data;
         // TPC thresholds per chunk; the first chunk of a group goes to the
         // other bank (bank_q toggles with it)
         if (phase_q == PH_THR)
           for (int j = 0; j < TPC; j++)
             if (k_q * TPC + j < M)
               thr_q[(k_q == 0) ? !bank_q : bank_q][k_q * TPC + j] <= ch_data[j*ACC_W +: ACC_W];
      end
      if (swap) for (int i = 0; i < M; i++) w_q[i] <= w_nxt[i];
      if (take && sel_wide) begin               // WBUF: a whole row
         if (phase_q == PH_WGT) for (int i = 0; i < M; i++) w_q[i] <= brow[i];
         if (phase_q == PH_THR)
           for (int k = 0; k < TC; k++)
             for (int j = 0; j < TPC; j++)
               if (k * TPC + j < M) thr_q[!bank_q][k * TPC + j] <= brow[k][j*ACC_W +: ACC_W];
      end
      if (wl_take) begin
         if (wl_thr_q) begin
           for (int j = 0; j < TPC; j++)
             if (wl_k_q * TPC + j < M)
               thr_q[(wl_k_q == 0) ? !wl_bank_q : wl_bank_q][wl_k_q * TPC + j] <= gw_data[j*ACC_W +: ACC_W];
         end else begin
            w_nxt[wl_k_q[MW-1:0]] <= gw_data;
         end
      end
   end

   // =========================================================================
   // INPUT BUFFER (WS, XBUF): store the inputs of group 0, replay them for
   // groups 1..G-1 in the same order (for c: for d), address c*D + d.
   // Single-port memory with registered read data (SRAM macro): a reader
   // prefetches into a two-entry FIFO, so the sequencer gets one chunk per
   // cycle. Writes only in group 0, reads only in groups 1..G-1.
   // =========================================================================
   if (XBUF) begin : g_xbuf
      localparam int unsigned BAW = $clog2(XB_DEPTH);
      logic [BAW-1:0] wr_ptr_q, rd_ptr_q;
      logic [15:0]    rd_c_q, rd_d_q;
      logic           rd_done_q;        // all chunks of the group requested
      logic           mem_req, mem_we, rd_pend_q;
      logic [BAW-1:0] mem_addr;
      logic [N-1:0]   mem_rdata;
      logic [N-1:0]   fifo_q [2];
      logic [1:0]     cnt_q;
      logic           pop, push, issue, grp_end;

      // capture: inputs taken in group 0
      logic cap;
      assign cap     = take && sel_x && (g_q == 0);
      // the consumer took the last input of a group
      assign grp_end = take && sel_x && (c_q == C - 1) && (k_q == D - 1);

      // reader: groups 1..G-1, while the FIFO (with the read in flight) has room
      // (entries after this cycle + the new read <= 2; a pop frees an entry now)
      assign issue = (g_q != 0) && !rd_done_q && !cap &&
                     (32'(cnt_q) + 32'(rd_pend_q) - 32'(pop) < 2);
      assign mem_req  = cap || issue;
      assign mem_we   = cap;
      assign mem_addr = cap ? wr_ptr_q : rd_ptr_q;

      bnn_buf_mem #(.WIDTH(N), .DEPTH(XB_DEPTH)) i_xbuf_mem (
         .clk_i, .req_i (mem_req), .we_i (mem_we), .addr_i (mem_addr),
         .wdata_i (ch_data), .rdata_o (mem_rdata)
      );

      assign push    = rd_pend_q;
      assign pop     = bx_ready && bx_valid;
      assign bx_valid = (cnt_q != 0);
      assign bx_data  = fifo_q[0];

      always_ff @(posedge clk_i or negedge rst_ni) begin
         if (!rst_ni) begin
            wr_ptr_q  <= '0;
            rd_ptr_q  <= '0;
            rd_c_q    <= '0;
            rd_d_q    <= '0;
            rd_done_q <= 1'b0;
            rd_pend_q <= 1'b0;
            cnt_q     <= '0;
         end else begin
            rd_pend_q <= issue;
            if (cap) wr_ptr_q <= grp_end ? '0 : wr_ptr_q + 1'b1;
            if (issue) begin
               rd_ptr_q <= rd_ptr_q + 1'b1;
               if (rd_d_q != D - 1) begin
                  rd_d_q <= rd_d_q + 1'b1;
               end else begin
                  rd_d_q <= '0;
                  if (rd_c_q != C - 1) rd_c_q <= rd_c_q + 1'b1;
                  else                 rd_done_q <= 1'b1;
               end
            end
            if (grp_end && g_q != 0) begin      // next group reads from 0 again
               rd_ptr_q  <= '0;
               rd_c_q    <= '0;
               rd_d_q    <= '0;
               rd_done_q <= 1'b0;
            end
            // FIFO (data in arrival order)
            unique case ({push, pop})
              2'b10: begin fifo_q[cnt_q[0]] <= mem_rdata; cnt_q <= cnt_q + 1'b1; end
              2'b01: begin fifo_q[0] <= fifo_q[1]; cnt_q <= cnt_q - 1'b1; end
              2'b11: begin
                 if (cnt_q == 1) fifo_q[0] <= mem_rdata;
                 else begin fifo_q[0] <= fifo_q[1]; fifo_q[1] <= mem_rdata; end
              end
              default: ;
            endcase
         end
      end

`ifndef SYNTHESIS
      a_xbuf_depth: assert property (@(posedge clk_i) disable iff (!rst_ni)
         cap |-> 32'(C) * 32'(D) <= XB_DEPTH);
      a_xbuf_fifo: assert property (@(posedge clk_i) disable iff (!rst_ni)
         cnt_q <= 2 && !(cnt_q == 2 && push && !pop));
`endif
   end else begin : g_noxbuf
      assign bx_data  = '0;
      assign bx_valid = 1'b0;
   end

   // =========================================================================
   // WEIGHT BUFFER (OS, WBUF): M lanes, written chunk by chunk in column 0
   // (thresholds: lanes 0..TC-1 of one row per group; weights: lane i of one
   // row per chunk), read one row per cycle in columns 1..D-1, in the same
   // order (row pointer). A reader prefetches rows into a two-entry FIFO.
   // =========================================================================
   if (WBUF) begin : g_wbuf
      localparam int unsigned BAW = $clog2(WB_DEPTH);
      logic [BAW-1:0] wr_ptr_q, rd_ptr_q;
      logic [15:0]    rd_r_q, rd_g_q;            // row in the group (0 = thresholds), group
      logic           rd_done_q, rd_pend_q;
      logic           cap, cap_row_end, col_end, issue, pop, push;
      logic [M-1:0]   lane_req, lane_we;
      logic [N-1:0]   lane_rdata [M];
      logic [N-1:0]   fifo_q [2][M];
      logic [1:0]     cnt_q;

      // capture: thresholds and weights taken from the stream in column 0
      assign cap         = take && !sel_x && (d_q == 0);
      assign cap_row_end = cap && ((phase_q == PH_THR) ? (k_q == TC - 1) : (k_q == M - 1));
      // the consumer took the last row of a column (or the last chunk in column 0)
      assign col_end     = trig && trig_last && (g_q == G - 1);

      assign pop    = take && sel_wide;
      assign push   = rd_pend_q;
      assign issue  = (d_q != 0) && !rd_done_q && (32'(cnt_q) + 32'(rd_pend_q) - 32'(pop) < 2);

      for (genvar i = 0; i < M; i++) begin : g_lane
         assign lane_we[i]  = cap && (k_q == i);
         assign lane_req[i] = lane_we[i] || issue;
         bnn_buf_mem #(.WIDTH(N), .DEPTH(WB_DEPTH)) i_lane (
            .clk_i, .req_i (lane_req[i]), .we_i (lane_we[i]),
            .addr_i (lane_we[i] ? wr_ptr_q : rd_ptr_q),
            .wdata_i (ch_data), .rdata_o (lane_rdata[i])
         );
      end

      assign brow_valid = (cnt_q != 0);
      assign brow       = fifo_q[0];

      always_ff @(posedge clk_i or negedge rst_ni) begin
         if (!rst_ni) begin
            wr_ptr_q  <= '0;
            rd_ptr_q  <= '0;
            rd_r_q    <= '0;
            rd_g_q    <= '0;
            rd_done_q <= 1'b0;
            rd_pend_q <= 1'b0;
            cnt_q     <= '0;
         end else begin
            rd_pend_q <= issue;
            if (cap_row_end) wr_ptr_q <= wr_ptr_q + 1'b1;
            if (col_end && d_q == 0) wr_ptr_q <= '0;
            if (issue) begin
               rd_ptr_q <= rd_ptr_q + 1'b1;
               if (rd_r_q != C) begin
                  rd_r_q <= rd_r_q + 1'b1;
               end else begin
                  rd_r_q <= '0;
                  if (rd_g_q != G - 1) rd_g_q <= rd_g_q + 1'b1;
                  else                 rd_done_q <= 1'b1;
               end
            end
            if (col_end && d_q != 0) begin        // next column reads from row 0 again
               rd_ptr_q  <= '0;
               rd_r_q    <= '0;
               rd_g_q    <= '0;
               rd_done_q <= 1'b0;
            end
            unique case ({push, pop})
              2'b10: begin fifo_q[cnt_q[0]] <= lane_rdata; cnt_q <= cnt_q + 1'b1; end
              2'b01: begin fifo_q[0] <= fifo_q[1]; cnt_q <= cnt_q - 1'b1; end
              2'b11: begin
                 if (cnt_q == 1) fifo_q[0] <= lane_rdata;
                 else begin fifo_q[0] <= fifo_q[1]; fifo_q[1] <= lane_rdata; end
              end
              default: ;
            endcase
         end
      end

`ifndef SYNTHESIS
      a_wbuf_depth: assert property (@(posedge clk_i) disable iff (!rst_ni)
         cap |-> 32'(G) * (32'(C) + 1) <= WB_DEPTH);
`endif
   end else begin : g_nowbuf
      assign brow_valid = 1'b0;
      for (genvar i = 0; i < M; i++) begin : g_z
         assign brow[i] = '0;
      end
   end

   // threshold bank of the step fired now (WPRE: bank of the computed chunk)
   logic fire_bank;
   assign fire_bank = !WPRE ? bank_q : (k_q == 0) ? nxt_bank_q : cmp_bank_q;

   // Fire register
   always_ff @(posedge clk_i or negedge rst_ni) begin
      if (!rst_ni) begin
         fire_q    <= 1'b0;
         f_first_q <= 1'b0;
         f_last_q  <= 1'b0;
         f_final_q <= 1'b0;
         f_bank_q  <= 1'b0;
         f_acc_q   <= '0;
         f_xc_q    <= '0;
      end else if (en) begin
         fire_q    <= trig;
         f_first_q <= trig_first;
         f_last_q  <= trig_last;
         f_final_q <= trig_final;
         f_bank_q  <= fire_bank;
         f_acc_q   <= trig_acc;
         f_xc_q    <= c_q[XW-1:0];
      end
   end

   // =========================================================================
   // PE ARRAY: XNOR + popcount (pipelined)
   // =========================================================================
   logic [CW-1:0] popc [M];
   logic [N-1:0]  x_op;
   assign x_op = WS ? x_q : xbuf_q[f_xc_q];

   for (genvar i = 0; i < M; i++) begin : g_pe
      bnn_popcount #(.N(N), .PIPE(PC_PIPE)) i_popcount (
         .clk_i,
         .en_i    (en),
         .bits_i  (~(w_q[i] ^ x_op)),
         .count_o (popc[i])
      );
   end

   // Sideband pipeline, same latency as the popcount
   typedef struct packed {
      logic          valid;
      logic          first;
      logic          last;
      logic          final_step;
      logic          bank;
      logic [AW-1:0] acc;
   } side_t;

   side_t side_in, side_out;
   side_t side_pre;                         // one stage before side_out (PC_LAT > 0)
   assign side_in = '{valid: fire_q, first: f_first_q, last: f_last_q,
                      final_step: f_final_q, bank: f_bank_q, acc: f_acc_q};

   if (PC_LAT == 0) begin : g_side_comb
      assign side_out = side_in;
      assign side_pre = '0;
   end else begin : g_side_pipe
      side_t side_q [PC_LAT];
      always_ff @(posedge clk_i or negedge rst_ni) begin
         if (!rst_ni) begin
            for (int s = 0; s < PC_LAT; s++) side_q[s] <= '0;
         end else if (en) begin
            side_q[0] <= side_in;
            for (int s = 1; s < PC_LAT; s++) side_q[s] <= side_q[s-1];
         end
      end
      assign side_out = side_q[PC_LAT-1];
      if (PC_LAT == 1) begin : g_pre_in
         assign side_pre = side_in;
      end else begin : g_pre_q
         assign side_pre = side_q[PC_LAT-2];
      end
   end

   // =========================================================================
   // ACCUMULATOR READ STAGE (WS only)
   // WS has R accumulators per PE. Reading one of them (R:1 multiplexer),
   // adding, comparing and writing back in one cycle limits the clock, so WS
   // reads the accumulator one stage earlier into acc_rd_q. No forwarding is
   // needed: two steps on the same accumulator are at least two cycles apart
   // (at least one weight chunk and one input chunk lie between them, and a
   // stall holds the whole pipeline), see assertion a_acc_gap.
   // The read select is a one-hot vector rd_oh, decoded and registered one
   // stage earlier: one select bit drives only M * ACC_W AND gates (a binary
   // select drives the whole R:1 multiplexer tree). The write enables use the
   // same one-hot, one stage later (wr_oh).
   // OS (one accumulator) has no extra stage.
   // =========================================================================
   localparam bit ACC_PIPE = WS;

   side_t                   side_acc;          // step in the accumulate stage
   logic [CW-1:0]           popc_acc [M];
   logic signed [ACC_W-1:0] acc_old  [M];      // value before this step (ACC_PIPE: with -T)
   logic signed [ACC_W-1:0] acc_q    [NACC][M];
   logic signed [ACC_W-1:0] acc_new  [M];
   logic [M-1:0]            out_bits;
   logic [NACC-1:0]         wr_oh;             // accumulator written (one-hot)

   if (ACC_PIPE) begin : g_acc_pipe
      side_t                   side_q;
      logic [CW-1:0]           popc_q [M];
      logic signed [ACC_W-1:0] acc_rd_q [M];
      logic [NACC-1:0]         rd_oh, wr_oh_q;
      logic signed [ACC_W-1:0] rd_val [M];

      if (PC_LAT == 0) begin : g_oh_comb
         assign rd_oh = NACC'(1) << side_out.acc;
      end else begin : g_oh_reg
         logic [NACC-1:0] rd_oh_q;
         always_ff @(posedge clk_i or negedge rst_ni) begin
            if (!rst_ni)  rd_oh_q <= NACC'(1);      // side_out.acc = 0 after reset
            else if (en)  rd_oh_q <= NACC'(1) << side_pre.acc;
         end
         assign rd_oh = rd_oh_q;
      end

      // R:1 multiplexer as AND-OR with the one-hot select
      always_comb begin
         for (int i = 0; i < M; i++) begin
            rd_val[i] = '0;
            for (int r = 0; r < NACC; r++)
               rd_val[i] = rd_val[i] | (acc_q[r][i] & {ACC_W{rd_oh[r]}});
         end
      end

      always_ff @(posedge clk_i or negedge rst_ni) begin
         if (!rst_ni) begin
            side_q  <= '0;
            wr_oh_q <= NACC'(1);
         end else if (en) begin
            side_q  <= side_out;
            wr_oh_q <= rd_oh;
         end
      end
      always_ff @(posedge clk_i) begin
         if (en) begin
            for (int i = 0; i < M; i++) begin
               popc_q[i]   <= popc[i];
               // start value of the step: -T on the first chunk (the bank
               // stays protected by the interlock until the accumulate stage)
               acc_rd_q[i] <= side_out.first ? -$signed(thr_q[side_out.bank][i])
                                             : rd_val[i];
            end
         end
      end
`ifndef SYNTHESIS
      // the accumulator read in this cycle is not written in this cycle
      a_acc_gap: assert property (@(posedge clk_i) disable iff (!rst_ni)
         en && side_q.valid && side_out.valid |-> side_q.acc != side_out.acc);
      // the one-hot selects match the step indices
      a_rd_oh: assert property (@(posedge clk_i) disable iff (!rst_ni)
         side_out.valid |-> rd_oh == (NACC'(1) << side_out.acc));
      a_wr_oh: assert property (@(posedge clk_i) disable iff (!rst_ni)
         side_q.valid |-> wr_oh_q == (NACC'(1) << side_q.acc));
`endif
      assign side_acc = side_q;
      assign popc_acc = popc_q;
      assign acc_old  = acc_rd_q;
      assign wr_oh    = wr_oh_q;
   end else begin : g_acc_direct
      assign side_acc = side_out;
      assign popc_acc = popc;
      assign wr_oh    = NACC'(1) << side_out.acc;
      for (genvar i = 0; i < M; i++) begin : g_old
         assign acc_old[i] = acc_q[side_out.acc][i];
      end
   end

   // Interlock bookkeeping: count first steps between trigger and accumulate
   logic [15:0] inflight_d [2];
   always_comb begin
      for (int b = 0; b < 2; b++)
         inflight_d[b] = inflight_q[b]
                         + ((trig && trig_first && fire_bank == b) ? 16'd1 : 16'd0)
                         - ((side_acc.valid && side_acc.first && side_acc.bank == b) ? 16'd1 : 16'd0);
   end
   always_ff @(posedge clk_i or negedge rst_ni) begin
      if (!rst_ni) begin
         inflight_q[0] <= '0;
         inflight_q[1] <= '0;
         bank_busy_q   <= '0;
      end else if (en) begin
         for (int b = 0; b < 2; b++) begin
            inflight_q[b] <= inflight_d[b];
            bank_busy_q[b] <= (inflight_d[b] != 0);
         end
      end
   end
`ifndef SYNTHESIS
   a_busy: assert property (@(posedge clk_i) disable iff (!rst_ni)
      bank_busy_q == {inflight_q[1] != 0, inflight_q[0] != 0});
`endif

   // =========================================================================
   // ACCUMULATE + BINARIZE
   // =========================================================================
   always_comb begin
      for (int i = 0; i < M; i++) begin
         acc_new[i]  = (ACC_PIPE ? acc_old[i]
                                 : side_acc.first ? -$signed(thr_q[side_acc.bank][i]) : acc_old[i])
                       + $signed({1'b0, popc_acc[i]});
         out_bits[i] = (acc_new[i] > 0);
      end
   end

   always_ff @(posedge clk_i) begin
      if (en && side_acc.valid) begin
         for (int r = 0; r < NACC; r++)
            if (wr_oh[r]) for (int i = 0; i < M; i++) acc_q[r][i] <= acc_new[i];
      end
   end

   // =========================================================================
   // OUTPUT STAGE (WS, ACC_PIPE): the output bits are registered before the
   // packer (adder + compare and the packer shift are not in one cycle)
   // =========================================================================
   logic [M-1:0] pk_bits;
   logic         pk_valid, pk_last, pk_final;

   if (ACC_PIPE) begin : g_out_pipe
      logic [M-1:0] ob_q;
      logic         ob_valid_q, ob_last_q, ob_final_q;
      always_ff @(posedge clk_i or negedge rst_ni) begin
         if (!rst_ni) begin
            ob_q       <= '0;
            ob_valid_q <= 1'b0;
            ob_last_q  <= 1'b0;
            ob_final_q <= 1'b0;
         end else if (en) begin
            ob_q       <= out_bits;
            ob_valid_q <= side_acc.valid;
            ob_last_q  <= side_acc.last;
            ob_final_q <= side_acc.final_step;
         end
      end
      assign pk_bits  = ob_q;
      assign pk_valid = ob_valid_q;
      assign pk_last  = ob_last_q;
      assign pk_final = ob_final_q;
   end else begin : g_out_direct
      assign pk_bits  = out_bits;
      assign pk_valid = side_acc.valid;
      assign pk_last  = side_acc.last;
      assign pk_final = side_acc.final_step;
   end

   // =========================================================================
   // OUTPUT PACKER: M bits per step, 64-bit words, LSB first
   // =========================================================================
   logic [63:0]   pack_q;
   logic [SW-1:0] pcnt_q;
   logic [63:0]   pack_word;
   logic          push;

   assign pack_word = pack_q | (64'(pk_bits) << (pcnt_q * M));
   assign push      = en && pk_valid && pk_last;

   always_ff @(posedge clk_i or negedge rst_ni) begin
      if (!rst_ni) begin
         pack_q    <= '0;
         pcnt_q    <= '0;
         m_data_o  <= '0;
         m_valid_o <= 1'b0;
         m_last_o  <= 1'b0;
         done_o    <= 1'b0;
      end else begin
         done_o <= 1'b0;
         if (m_valid_o && m_ready_i) begin
            m_valid_o <= 1'b0;
            m_last_o  <= 1'b0;
         end
         if (push) begin
            if (pcnt_q == SW'(STEPS - 1) || pk_final) begin
               m_data_o  <= pack_word;
               m_valid_o <= 1'b1;
               m_last_o  <= pk_final;
               pack_q    <= '0;
               pcnt_q    <= '0;
               done_o    <= pk_final;
            end else begin
               pack_q <= pack_word;
               pcnt_q <= pcnt_q + 1'b1;
            end
         end
      end
   end

   // busy: from the first chunk of a job until its last output word
   logic busy_q;
   always_ff @(posedge clk_i or negedge rst_ni) begin
      if (!rst_ni)     busy_q <= 1'b0;
      else if (take)   busy_q <= 1'b1;
      else if (done_o) busy_q <= 1'b0;
   end
   assign busy_o = busy_q;

`ifndef SYNTHESIS
   // =========================================================================
   // ASSERTIONS
   // =========================================================================
   // output stream: data stable while valid and not accepted
   a_out_stable: assert property (@(posedge clk_i) disable iff (!rst_ni)
      m_valid_o && !m_ready_i |=> m_valid_o && $stable(m_data_o) && $stable(m_last_o));
   // WS: the column index never exceeds the accumulators
   a_ws_cols: assert property (@(posedge clk_i) disable iff (!rst_ni)
      WS && take |-> D <= R);
   // configuration is non-zero while a job runs
   a_cfg: assert property (@(posedge clk_i) disable iff (!rst_ni)
      take |-> C != 0 && G != 0 && D != 0);
   // OS: one input column fits into the input buffer
   a_os_beta: assert property (@(posedge clk_i) disable iff (!rst_ni)
      !WS && take |-> C <= XBC);
`endif

endmodule
