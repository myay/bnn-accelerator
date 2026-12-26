// ============================================================================
// Module: bnn_accel
// Top level of the BNN accelerator, in the fixed configuration of this IP:
//   bnn_core       the binary layers: out = popcount(XNOR(W, X)) > T
//   bnn_desc_gen   read-DMA descriptors of the core (weights, inputs)
//   bnn_win        sliding-window unit: the inputs of a binary convolution
//                  from a feature map in memory
//   bnn_ostage     output stage: the output of the core as a feature map,
//                  with a max-pool
//   bnn_l1         first-layer unit: the first layer (8-bit pixels)
// Only the number of computing units M and the XNOR gates per unit N are
// parameters (M is also the number of lanes of bnn_l1):
//
//   fixed                          value  meaning
//   DATAFLOW                       1      weight stationary (WS)
//   SPLIT                          1      inputs on their own stream sx_*
//   XBUF, XB_DEPTH                 1, 256 input buffer (chunks of N bits)
//   WPRE                           1      weight prefetch
//   R                              64     accumulators per unit (columns/job)
//   PC_PIPE                        2      popcount: register every 2 levels
//   ACC_W                          16     signed accumulator width
//   OB_BITS                        32768  bnn_ostage: buffer (G*D*M bits)
//   L1_LB_BYTES                    8192   bnn_l1: line buffer (rows of a band)
//   L1_PB_BYTES                    4096   bnn_l1: weight RAM of all lanes
//
// Two kinds of job, selected by cfg_mode_i at the start (latched for the job):
//   mode 0: layer job of bnn_core: out[a][d] = popcount(XNOR(W[a], X[d])) >
//           T[a] for all neurons a (G groups of M) and input columns d (D),
//           C chunks of N bits per neuron. Limits: D <= R, C*D <= XB_DEPTH,
//           C*N < 2^15. Options (latched at the start):
//             cfg_win_i:  the inputs come from the sliding-window unit
//                         (cfg_win_*, bnn_win.sv) instead of the input
//                         descriptor generator (chunk-major in memory);
//                         cfg_dbl_i: skip padding (every input chunk twice,
//                         every weight chunk read twice), cfg_padv_i: value
//                         padding
//             cfg_fmap_i: the output goes through bnn_ostage: feature map,
//                         OR (max-pool) of cfg_pool_k_i consecutive columns;
//                         G*D <= OB_BITS/M
//   mode 1: first-layer job of bnn_l1: KH x KW conv (stride, padding) of an
//           8-bit image with up to 4 channels and +-1 weights, Z x Z max-pool,
//           threshold, up to 256 output channels (see bnn_l1.sv); its
//           parameters come from w_addr_i, the image from x_addr_i, over the
//           same read DMAs and the same output stream
//
// Descriptor generators: weights (thresholds and weights of every group,
// from w_addr_i) on desc_w_*, inputs on desc_x_* (input generator, window
// unit or first-layer unit). Each one drives its own read DMA, whose data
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
   input  logic [15:0] cfg_chunks_i,  // C
   input  logic [15:0] cfg_groups_i,  // G
   input  logic [15:0] cfg_cols_i,    // D
   input  logic [31:0] w_addr_i,      // weight block (thresholds and weights)
   input  logic [31:0] x_addr_i,      // inputs (window unit: feature map)
   // layer job: output stage
   input  logic        cfg_fmap_i,    // output as a feature map (bnn_ostage)
   input  logic [6:0]  cfg_pool_k_i,  // columns per output pixel K (0 = 1)
   // layer job: sliding-window unit (see bnn_win.sv)
   input  logic        cfg_win_i,     // inputs from the window unit
   input  logic        cfg_dbl_i,     // skip padding
   input  logic        cfg_padv_i,    // value padding: missing words all ones
   input  logic [11:0] cfg_win_width_i,   // feature map width
   input  logic [11:0] cfg_win_height_i,  // feature map height
   input  logic [4:0]  cfg_win_cg_i,      // words per pixel 1..16
   input  logic [2:0]  cfg_win_kh_i,      // kernel height 1..7
   input  logic [2:0]  cfg_win_kw_i,      // kernel width 1..7
   input  logic [2:0]  cfg_win_stride_i,  // stride 1..4
   input  logic [2:0]  cfg_win_pad_t_i,   // padding at the top
   input  logic [2:0]  cfg_win_pad_l_i,   // padding at the left
   input  logic [2:0]  cfg_win_pool_i,    // pool window Z (visiting order)
   input  logic [11:0] cfg_win_wout_i,    // pooled output width
   input  logic [11:0] cfg_win_oy0_i,     // first pooled pixel of the job
   input  logic [11:0] cfg_win_ox0_i,
   // first-layer job (see bnn_l1.sv)
   input  logic [11:0] cfg_l1_width_i,   // image width W
   input  logic [11:0] cfg_l1_height_i,  // image height H
   input  logic [2:0]  cfg_l1_cin_i,     // input channels 1..4
   input  logic        cfg_l1_sgn_i,     // pixels signed
   input  logic [2:0]  cfg_l1_kh_i,      // kernel height 1..7
   input  logic [2:0]  cfg_l1_kw_i,      // kernel width 1..7
   input  logic [2:0]  cfg_l1_stride_i,  // stride 1..4
   input  logic [2:0]  cfg_l1_pad_t_i,   // zero padding at the top
   input  logic [2:0]  cfg_l1_pad_l_i,   // zero padding at the left
   input  logic [2:0]  cfg_l1_pool_i,    // max-pool window Z 1..4 (1: none)
   input  logic [11:0] cfg_l1_wout_i,    // output width
   input  logic [11:0] cfg_l1_hout_i,    // output height
   input  logic [8:0]  cfg_l1_cout_i,    // output channels 1..256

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

   output logic        busy_o,        // a job is running
   output logic        desc_busy_o,   // descriptors still to issue (read side of the job)
   output logic        done_o         // one-cycle pulse: last output word accepted
);

   // fixed configuration
   localparam int unsigned DATAFLOW    = 1;
   localparam bit          SPLIT       = 1'b1;
   localparam bit          XBUF        = 1'b1;
   localparam int unsigned XB_DEPTH    = 256;
   localparam bit          WPRE        = 1'b1;
   localparam int unsigned R           = 64;
   localparam int unsigned PC_PIPE     = 2;
   localparam int unsigned ACC_W       = 16;
   localparam int unsigned OB_BITS     = 32768;
   localparam int unsigned L1_LB_BYTES = 8192;
   localparam int unsigned L1_PB_BYTES = 4096;

   initial begin
      if (!(M inside {1, 2, 4, 8, 16, 32, 64}))
        $error("bnn_accel: M = %0d, must be 1, 2, 4, 8, 16, 32 or 64", M);
      if (!(N inside {64, 128, 256, 512}))
        $error("bnn_accel: N = %0d, must be 64, 128, 256 or 512", N);
   end

   logic core_busy, gen_w_busy, gen_x_busy, win_busy, win_desc_busy, os_busy;

   // job kind and options, latched at the start (the streams of the idle
   // units are off)
   logic mode_q, win_q, fmap_q, busy;
   always_ff @(posedge clk_i or negedge rst_ni)
     if (!rst_ni) begin
        mode_q <= 1'b0;
        win_q  <= 1'b0;
        fmap_q <= 1'b0;
     end else if (start_i && !busy) begin
        mode_q <= cfg_mode_i;
        win_q  <= !cfg_mode_i && cfg_win_i;
        fmap_q <= !cfg_mode_i && cfg_fmap_i;
     end

   logic core_start, l1_start;
   assign core_start = start_i && !busy && !cfg_mode_i;
   assign l1_start   = start_i && !busy &&  cfg_mode_i;

   // core side
   logic [31:0] c_dw_addr, c_dx_addr;
   logic [19:0] c_dw_len, c_dx_len;
   logic        c_dw_valid, c_dx_valid, c_s_ready, c_sx_ready;
   logic [63:0] c_m_data, c_sx_data;
   logic        c_m_valid, c_m_last, c_m_ready, c_done, c_sx_valid;
   // window unit
   logic [31:0] w_dx_addr;
   logic [19:0] w_dx_len;
   logic        w_dx_valid, w_s_ready, w_m_valid;
   logic [63:0] w_m_data;
   // output stage
   logic [63:0] o_m_data;
   logic        o_s_ready, o_m_valid, o_m_last, o_done;
   // first-layer side
   logic [31:0] l_dw_addr, l_dx_addr;
   logic [19:0] l_dw_len, l_dx_len;
   logic        l_dw_valid, l_dx_valid, l_s_ready, l_sx_ready;
   logic [63:0] l_m_data;
   logic        l_m_valid, l_m_last, l_done, l1_busy, l1_desc_busy;

   // input stream of the core: read DMA or window unit
   assign c_sx_data  = win_q ? w_m_data  : sx_data_i;
   assign c_sx_valid = !mode_q && (win_q ? w_m_valid : sx_valid_i);
   // output stream of the core: write DMA or output stage
   assign c_m_ready  = !mode_q && (fmap_q ? o_s_ready : m_ready_i);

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
      .sx_data_i    ( c_sx_data    ),
      .sx_valid_i   ( c_sx_valid   ),
      .sx_ready_o   ( c_sx_ready   ),
      .m_data_o     ( c_m_data     ),
      .m_valid_o    ( c_m_valid    ),
      .m_ready_i    ( c_m_ready    ),
      .m_last_o     ( c_m_last     ),
      .busy_o       ( core_busy    ),
      .done_o       ( c_done       )
   );

   // weights: thresholds and weights of every group (skip padding: every
   // weight chunk twice)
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
      .cfg_wdbl_i   ( cfg_win_i && cfg_dbl_i ),
      .w_addr_i     ( w_addr_i       ),
      .x_addr_i     ( x_addr_i       ),
      .desc_addr_o  ( c_dw_addr      ),
      .desc_len_o   ( c_dw_len       ),
      .desc_valid_o ( c_dw_valid     ),
      .desc_ready_i ( desc_w_ready_i ),
      .busy_o       ( gen_w_busy     )
   );

   // inputs from memory (chunk-major, read once per job: input buffer)
   bnn_desc_gen #(
      .M        ( M        ),
      .N        ( N        ),
      .DATAFLOW ( DATAFLOW ),
      .STREAM   ( 2        ),
      .XBUF     ( XBUF     )
   ) i_desc_gen_x (
      .clk_i        ( clk_i          ),
      .rst_ni       ( rst_ni         ),
      .start_i      ( core_start && !cfg_win_i ),
      .cfg_chunks_i ( cfg_chunks_i   ),
      .cfg_groups_i ( cfg_groups_i   ),
      .cfg_cols_i   ( cfg_cols_i     ),
      .cfg_wdbl_i   ( 1'b0           ),
      .w_addr_i     ( w_addr_i       ),
      .x_addr_i     ( x_addr_i       ),
      .desc_addr_o  ( c_dx_addr      ),
      .desc_len_o   ( c_dx_len       ),
      .desc_valid_o ( c_dx_valid     ),
      .desc_ready_i ( desc_x_ready_i ),
      .busy_o       ( gen_x_busy     )
   );

   // inputs from a feature map: sliding-window unit
   bnn_win #(
      .N     ( N ),
      .D_MAX ( R )
   ) i_bnn_win (
      .clk_i        ( clk_i             ),
      .rst_ni       ( rst_ni            ),
      .start_i      ( core_start && cfg_win_i ),
      .x_addr_i     ( x_addr_i          ),
      .cfg_width_i  ( cfg_win_width_i   ),
      .cfg_height_i ( cfg_win_height_i  ),
      .cfg_cg_i     ( cfg_win_cg_i      ),
      .cfg_kh_i     ( cfg_win_kh_i      ),
      .cfg_kw_i     ( cfg_win_kw_i      ),
      .cfg_stride_i ( cfg_win_stride_i  ),
      .cfg_pad_t_i  ( cfg_win_pad_t_i   ),
      .cfg_pad_l_i  ( cfg_win_pad_l_i   ),
      .cfg_pool_i   ( cfg_win_pool_i    ),
      .cfg_wout_i   ( cfg_win_wout_i    ),
      .cfg_oy0_i    ( cfg_win_oy0_i     ),
      .cfg_ox0_i    ( cfg_win_ox0_i     ),
      .cfg_dbl_i    ( cfg_dbl_i         ),
      .cfg_padv_i   ( cfg_padv_i        ),
      .cfg_chunks_i ( cfg_chunks_i      ),
      .cfg_cols_i   ( cfg_cols_i        ),
      .desc_addr_o  ( w_dx_addr         ),
      .desc_len_o   ( w_dx_len          ),
      .desc_valid_o ( w_dx_valid        ),
      .desc_ready_i ( desc_x_ready_i    ),
      .s_data_i     ( sx_data_i         ),
      .s_valid_i    ( sx_valid_i && !mode_q && win_q ),
      .s_ready_o    ( w_s_ready         ),
      .m_data_o     ( w_m_data          ),
      .m_valid_o    ( w_m_valid         ),
      .m_ready_i    ( c_sx_ready && win_q ),
      .busy_o       ( win_busy          ),
      .desc_busy_o  ( win_desc_busy     )
   );

   // output stage: feature map and max-pool
   bnn_ostage #(
      .M       ( M       ),
      .OB_BITS ( OB_BITS )
   ) i_bnn_ostage (
      .clk_i        ( clk_i        ),
      .rst_ni       ( rst_ni       ),
      .start_i      ( core_start && cfg_fmap_i ),
      .cfg_k_i      ( cfg_pool_k_i ),
      .cfg_groups_i ( cfg_groups_i ),
      .cfg_cols_i   ( cfg_cols_i   ),
      .s_data_i     ( c_m_data     ),
      .s_valid_i    ( c_m_valid && fmap_q ),
      .s_ready_o    ( o_s_ready    ),
      .s_last_i     ( c_m_last     ),
      .m_data_o     ( o_m_data     ),
      .m_valid_o    ( o_m_valid    ),
      .m_ready_i    ( m_ready_i && fmap_q && !mode_q ),
      .m_last_o     ( o_m_last     ),
      .busy_o       ( os_busy      ),
      .done_o       ( o_done       )
   );

   // first-layer unit
   bnn_l1 #(
      .M        ( M           ),
      .LB_BYTES ( L1_LB_BYTES ),
      .PB_BYTES ( L1_PB_BYTES )
   ) i_bnn_l1 (
      .clk_i          ( clk_i           ),
      .rst_ni         ( rst_ni          ),
      .start_i        ( l1_start        ),
      .cfg_width_i    ( cfg_l1_width_i  ),
      .cfg_height_i   ( cfg_l1_height_i ),
      .cfg_cin_i      ( cfg_l1_cin_i    ),
      .cfg_sgn_i      ( cfg_l1_sgn_i    ),
      .cfg_kh_i       ( cfg_l1_kh_i     ),
      .cfg_kw_i       ( cfg_l1_kw_i     ),
      .cfg_stride_i   ( cfg_l1_stride_i ),
      .cfg_pad_t_i    ( cfg_l1_pad_t_i  ),
      .cfg_pad_l_i    ( cfg_l1_pad_l_i  ),
      .cfg_pool_i     ( cfg_l1_pool_i   ),
      .cfg_wout_i     ( cfg_l1_wout_i   ),
      .cfg_hout_i     ( cfg_l1_hout_i   ),
      .cfg_cout_i     ( cfg_l1_cout_i   ),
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

   // descriptors: only the units of the running job issue any (the others
   // are idle), so an OR selects them; the streams follow the latched kind
   assign desc_w_valid_o = c_dw_valid || l_dw_valid;
   assign desc_w_addr_o  = l_dw_valid ? l_dw_addr : c_dw_addr;
   assign desc_w_len_o   = l_dw_valid ? l_dw_len  : c_dw_len;
   assign desc_x_valid_o = c_dx_valid || w_dx_valid || l_dx_valid;
   assign desc_x_addr_o  = l_dx_valid ? l_dx_addr : w_dx_valid ? w_dx_addr : c_dx_addr;
   assign desc_x_len_o   = l_dx_valid ? l_dx_len  : w_dx_valid ? w_dx_len  : c_dx_len;

   assign s_ready_o  = mode_q ? l_s_ready  : c_s_ready;
   assign sx_ready_o = mode_q ? l_sx_ready : win_q ? w_s_ready : c_sx_ready;
   assign m_data_o   = mode_q ? l_m_data   : fmap_q ? o_m_data  : c_m_data;
   assign m_valid_o  = mode_q ? l_m_valid  : fmap_q ? o_m_valid : c_m_valid;
   assign m_last_o   = mode_q ? l_m_last   : fmap_q ? o_m_last  : c_m_last;
   // with the output stage, the job is done when it has sent its last word
   assign done_o     = (c_done && !fmap_q) || o_done || l_done;

   assign busy        = core_busy || gen_w_busy || gen_x_busy || win_busy || os_busy || l1_busy;
   assign busy_o      = busy;
   assign desc_busy_o = gen_w_busy || gen_x_busy || win_desc_busy || l1_desc_busy;

`ifndef SYNTHESIS
   // a started layer job is within the limits of the units it uses
   always @(posedge clk_i)
     if (rst_ni && core_start)
       assert (cfg_cols_i >= 1 && cfg_cols_i <= R && cfg_chunks_i >= 1 &&
               32'(cfg_chunks_i) * cfg_cols_i <= XB_DEPTH &&
               (!cfg_fmap_i || 32'(cfg_groups_i) * cfg_cols_i * M <= OB_BITS))
       else $error("bnn_accel: layer job outside the limits: C %0d G %0d D %0d fmap %0d",
                   cfg_chunks_i, cfg_groups_i, cfg_cols_i, cfg_fmap_i);
`endif

endmodule
