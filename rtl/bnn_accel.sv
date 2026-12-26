// ============================================================================
// Module: bnn_accel
// Top level of the BNN accelerator: bnn_core with the two read-DMA
// descriptor generators, and the first-layer unit bnn_l1, in the fixed
// configuration of this IP. Only the number of computing units M and the XNOR
// gates per unit N are parameters (M is also the number of lanes of bnn_l1):
//
//   fixed                          value  meaning
//   DATAFLOW                       1      weight stationary (WS)
//   SPLIT                          1      inputs on their own stream sx_*
//   XBUF, XB_DEPTH                 1, 256 input buffer (chunks of N bits)
//   WPRE                           1      weight prefetch
//   R                              64     accumulators per unit (columns/job)
//   PC_PIPE                        2      popcount: register every 2 levels
//   ACC_W                          16     signed accumulator width
//   L1_W_MAX                       32     bnn_l1: maximum image width
//
// Two kinds of job, selected by cfg_mode_i at the start (latched for the job):
//   mode 0: layer job of bnn_core (below)
//   mode 1: first-layer job of bnn_l1: 3x3 conv of an 8-bit image with +-1
//           weights, optional 2x2 max-pool, threshold (see bnn_l1.sv); its
//           parameters come from w_addr_i, the image from x_addr_i, over the
//           same read DMAs and the same output stream
//
// A layer job: out[a][d] = popcount(XNOR(W[a], X[d])) > T[a] for all
// neurons a (G groups of M) and input columns d (D), with C chunks of N bits
// per neuron. Limits of one job: D <= R, C * D <= XB_DEPTH, C * N < 2^15.
//
// Descriptor generators: weights (thresholds and weights of every group,
// from w_addr_i) on desc_w_*, inputs (chunk-major, once per job, from
// x_addr_i) on desc_x_*. Each one drives its own read DMA, whose data
// streams come back on s_* (weights) and sx_* (inputs).
// ============================================================================

module bnn_accel #(
   parameter int unsigned M = 16,    // computing units: 1, 2, 4, 8, 16, 32, 64
   parameter int unsigned N = 128    // XNOR gates per unit: 64, 128, 256, 512
) (
   input  logic        clk_i,
   input  logic        rst_ni,

   // job configuration (registers of the integrating wrapper)
   input  logic        start_i,       // one-cycle pulse: start a job
   input  logic        cfg_mode_i,    // 0: layer job (core), 1: first-layer job (bnn_l1)
   input  logic        cfg_pool_i,    // first-layer job: 2x2 max-pool
   input  logic [5:0]  cfg_l1_width_i,   // first-layer job: image width
   input  logic [9:0]  cfg_l1_height_i,  // first-layer job: image height
   input  logic [6:0]  cfg_l1_chan_i,    // first-layer job: channels
   input  logic [15:0] cfg_chunks_i,  // C
   input  logic [15:0] cfg_groups_i,  // G
   input  logic [15:0] cfg_cols_i,    // D
   input  logic [31:0] w_addr_i,      // weight block (thresholds and weights)
   input  logic [31:0] x_addr_i,      // inputs

   // read-DMA descriptors: weights
   output logic [31:0] desc_w_addr_o,
   output logic [19:0] desc_w_len_o,
   output logic        desc_w_valid_o,
   input  logic        desc_w_ready_i,
   // read-DMA descriptors: inputs
   output logic [31:0] desc_x_addr_o,
   output logic [19:0] desc_x_len_o,
   output logic        desc_x_valid_o,
   input  logic        desc_x_ready_i,

   // weight stream (thresholds and weights) from the first read DMA
   input  logic [63:0] s_data_i,
   input  logic        s_valid_i,
   output logic        s_ready_o,
   // input stream from the second read DMA
   input  logic [63:0] sx_data_i,
   input  logic        sx_valid_i,
   output logic        sx_ready_o,

   // output bits, packed into 64-bit words (LSB first), to the write DMA
   output logic [63:0] m_data_o,
   output logic        m_valid_o,
   input  logic        m_ready_i,
   output logic        m_last_o,

   output logic        busy_o,        // core or a generator busy
   output logic        desc_busy_o,   // a descriptor generator busy (read side of the job)
   output logic        done_o         // one-cycle pulse: last output word accepted
);

   // fixed configuration
   localparam int unsigned DATAFLOW = 1;
   localparam bit          SPLIT    = 1'b1;
   localparam bit          XBUF     = 1'b1;
   localparam int unsigned XB_DEPTH = 256;
   localparam bit          WPRE     = 1'b1;
   localparam int unsigned R        = 64;
   localparam int unsigned PC_PIPE  = 2;
   localparam int unsigned ACC_W    = 16;
   localparam int unsigned L1_W_MAX = 32;

   initial begin
      if (!(M inside {1, 2, 4, 8, 16, 32, 64}))
        $error("bnn_accel: M = %0d, must be 1, 2, 4, 8, 16, 32 or 64", M);
      if (!(N inside {64, 128, 256, 512}))
        $error("bnn_accel: N = %0d, must be 64, 128, 256 or 512", N);
   end

   logic core_busy, gen_w_busy, gen_x_busy;

   // job kind, latched at the start (the streams of the idle unit are off)
   logic mode_q, busy;
   always_ff @(posedge clk_i or negedge rst_ni)
     if (!rst_ni)                mode_q <= 1'b0;
     else if (start_i && !busy)  mode_q <= cfg_mode_i;

   logic core_start, l1_start;
   assign core_start = start_i && !busy && !cfg_mode_i;
   assign l1_start   = start_i && !busy &&  cfg_mode_i;

   // core side
   logic [31:0] c_dw_addr, c_dx_addr;
   logic [19:0] c_dw_len, c_dx_len;
   logic        c_dw_valid, c_dx_valid, c_s_ready, c_sx_ready;
   logic [63:0] c_m_data;
   logic        c_m_valid, c_m_last, c_done;
   // first-layer side
   logic [31:0] l_dw_addr, l_dx_addr;
   logic [19:0] l_dw_len, l_dx_len;
   logic        l_dw_valid, l_dx_valid, l_s_ready, l_sx_ready;
   logic [63:0] l_m_data;
   logic        l_m_valid, l_m_last, l_done, l1_busy, l1_desc_busy;

   bnn_core #(
      .M        ( M        ),
      .N        ( N        ),
      .DATAFLOW ( DATAFLOW ),
      .R        ( R        ),
      .PC_PIPE  ( PC_PIPE  ),
      .ACC_W    ( ACC_W    ),
      .SPLIT    ( SPLIT    ),
      .XBUF     ( XBUF     ),
      .XB_DEPTH ( XB_DEPTH ),
      .WPRE     ( WPRE     )
   ) i_bnn_core (
      .clk_i        ( clk_i        ),
      .rst_ni       ( rst_ni       ),
      .cfg_chunks_i ( cfg_chunks_i ),
      .cfg_groups_i ( cfg_groups_i ),
      .cfg_cols_i   ( cfg_cols_i   ),
      .s_data_i     ( s_data_i     ),
      .s_valid_i    ( s_valid_i  && !mode_q ),
      .s_ready_o    ( c_s_ready    ),
      .sx_data_i    ( sx_data_i    ),
      .sx_valid_i   ( sx_valid_i && !mode_q ),
      .sx_ready_o   ( c_sx_ready   ),
      .m_data_o     ( c_m_data     ),
      .m_valid_o    ( c_m_valid    ),
      .m_ready_i    ( m_ready_i  && !mode_q ),
      .m_last_o     ( c_m_last     ),
      .busy_o       ( core_busy    ),
      .done_o       ( c_done       )
   );

   // weights: thresholds and weights of every group
   bnn_desc_gen #(
      .M        ( M        ),
      .N        ( N        ),
      .DATAFLOW ( DATAFLOW ),
      .STREAM   ( 1        ),
      .XBUF     ( XBUF     )
   ) i_desc_gen_w (
      .clk_i        ( clk_i          ),
      .rst_ni       ( rst_ni         ),
      .start_i      ( core_start     ),
      .cfg_chunks_i ( cfg_chunks_i   ),
      .cfg_groups_i ( cfg_groups_i   ),
      .cfg_cols_i   ( cfg_cols_i     ),
      .w_addr_i     ( w_addr_i       ),
      .x_addr_i     ( x_addr_i       ),
      .desc_addr_o  ( c_dw_addr      ),
      .desc_len_o   ( c_dw_len       ),
      .desc_valid_o ( c_dw_valid     ),
      .desc_ready_i ( desc_w_ready_i ),
      .busy_o       ( gen_w_busy     )
   );

   // inputs: read once per job (input buffer)
   bnn_desc_gen #(
      .M        ( M        ),
      .N        ( N        ),
      .DATAFLOW ( DATAFLOW ),
      .STREAM   ( 2        ),
      .XBUF     ( XBUF     )
   ) i_desc_gen_x (
      .clk_i        ( clk_i          ),
      .rst_ni       ( rst_ni         ),
      .start_i      ( core_start     ),
      .cfg_chunks_i ( cfg_chunks_i   ),
      .cfg_groups_i ( cfg_groups_i   ),
      .cfg_cols_i   ( cfg_cols_i     ),
      .w_addr_i     ( w_addr_i       ),
      .x_addr_i     ( x_addr_i       ),
      .desc_addr_o  ( c_dx_addr      ),
      .desc_len_o   ( c_dx_len       ),
      .desc_valid_o ( c_dx_valid     ),
      .desc_ready_i ( desc_x_ready_i ),
      .busy_o       ( gen_x_busy     )
   );

   // first-layer unit
   bnn_l1 #(
      .M     ( M        ),
      .W_MAX ( L1_W_MAX )
   ) i_bnn_l1 (
      .clk_i          ( clk_i           ),
      .rst_ni         ( rst_ni          ),
      .start_i        ( l1_start        ),
      .cfg_width_i    ( cfg_l1_width_i  ),
      .cfg_height_i   ( cfg_l1_height_i ),
      .cfg_chan_i     ( cfg_l1_chan_i   ),
      .cfg_pool_i     ( cfg_pool_i      ),
      .p_addr_i       ( w_addr_i        ),
      .x_addr_i       ( x_addr_i        ),
      .desc_p_addr_o  ( l_dw_addr       ),
      .desc_p_len_o   ( l_dw_len        ),
      .desc_p_valid_o ( l_dw_valid      ),
      .desc_p_ready_i ( desc_w_ready_i  ),
      .desc_x_addr_o  ( l_dx_addr       ),
      .desc_x_len_o   ( l_dx_len        ),
      .desc_x_valid_o ( l_dx_valid      ),
      .desc_x_ready_i ( desc_x_ready_i  ),
      .s_data_i       ( s_data_i        ),
      .s_valid_i      ( s_valid_i  && mode_q ),
      .s_ready_o      ( l_s_ready       ),
      .sx_data_i      ( sx_data_i       ),
      .sx_valid_i     ( sx_valid_i && mode_q ),
      .sx_ready_o     ( l_sx_ready      ),
      .m_data_o       ( l_m_data        ),
      .m_valid_o      ( l_m_valid       ),
      .m_ready_i      ( m_ready_i  && mode_q ),
      .m_last_o       ( l_m_last        ),
      .busy_o         ( l1_busy         ),
      .desc_busy_o    ( l1_desc_busy    ),
      .done_o         ( l_done          )
   );

   // descriptors: only the unit of the running job issues any (both are
   // idle otherwise), so an OR selects them; the streams follow mode_q
   assign desc_w_valid_o = c_dw_valid || l_dw_valid;
   assign desc_w_addr_o  = l_dw_valid ? l_dw_addr : c_dw_addr;
   assign desc_w_len_o   = l_dw_valid ? l_dw_len  : c_dw_len;
   assign desc_x_valid_o = c_dx_valid || l_dx_valid;
   assign desc_x_addr_o  = l_dx_valid ? l_dx_addr : c_dx_addr;
   assign desc_x_len_o   = l_dx_valid ? l_dx_len  : c_dx_len;

   assign s_ready_o  = mode_q ? l_s_ready  : c_s_ready;
   assign sx_ready_o = mode_q ? l_sx_ready : c_sx_ready;
   assign m_data_o   = mode_q ? l_m_data   : c_m_data;
   assign m_valid_o  = mode_q ? l_m_valid  : c_m_valid;
   assign m_last_o   = mode_q ? l_m_last   : c_m_last;
   assign done_o     = c_done || l_done;

   assign busy        = core_busy || gen_w_busy || gen_x_busy || l1_busy;
   assign busy_o      = busy;
   assign desc_busy_o = gen_w_busy || gen_x_busy || l1_desc_busy;

endmodule
