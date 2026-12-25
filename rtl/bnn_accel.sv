// ============================================================================
// Module: bnn_accel
// Top level of the BNN accelerator: bnn_core with the two read-DMA
// descriptor generators, in the fixed configuration of this IP. Only the
// number of computing units M and the XNOR gates per unit N are parameters:
//
//   fixed                          value  meaning
//   DATAFLOW                       1      weight stationary (WS)
//   SPLIT                          1      inputs on their own stream sx_*
//   XBUF, XB_DEPTH                 1, 256 input buffer (chunks of N bits)
//   WPRE                           1      weight prefetch
//   R                              64     accumulators per unit (columns/job)
//   PC_PIPE                        2      popcount: register every 2 levels
//   ACC_W                          16     signed accumulator width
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
   input  logic        start_i,       // one-cycle pulse: start a layer job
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

   initial begin
      if (!(M inside {1, 2, 4, 8, 16, 32, 64}))
        $error("bnn_accel: M = %0d, must be 1, 2, 4, 8, 16, 32 or 64", M);
      if (!(N inside {64, 128, 256, 512}))
        $error("bnn_accel: N = %0d, must be 64, 128, 256 or 512", N);
   end

   logic core_busy, gen_w_busy, gen_x_busy;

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
      .s_valid_i    ( s_valid_i    ),
      .s_ready_o    ( s_ready_o    ),
      .sx_data_i    ( sx_data_i    ),
      .sx_valid_i   ( sx_valid_i   ),
      .sx_ready_o   ( sx_ready_o   ),
      .m_data_o     ( m_data_o     ),
      .m_valid_o    ( m_valid_o    ),
      .m_ready_i    ( m_ready_i    ),
      .m_last_o     ( m_last_o     ),
      .busy_o       ( core_busy    ),
      .done_o       ( done_o       )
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
      .start_i      ( start_i        ),
      .cfg_chunks_i ( cfg_chunks_i   ),
      .cfg_groups_i ( cfg_groups_i   ),
      .cfg_cols_i   ( cfg_cols_i     ),
      .w_addr_i     ( w_addr_i       ),
      .x_addr_i     ( x_addr_i       ),
      .desc_addr_o  ( desc_w_addr_o  ),
      .desc_len_o   ( desc_w_len_o   ),
      .desc_valid_o ( desc_w_valid_o ),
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
      .start_i      ( start_i        ),
      .cfg_chunks_i ( cfg_chunks_i   ),
      .cfg_groups_i ( cfg_groups_i   ),
      .cfg_cols_i   ( cfg_cols_i     ),
      .w_addr_i     ( w_addr_i       ),
      .x_addr_i     ( x_addr_i       ),
      .desc_addr_o  ( desc_x_addr_o  ),
      .desc_len_o   ( desc_x_len_o   ),
      .desc_valid_o ( desc_x_valid_o ),
      .desc_ready_i ( desc_x_ready_i ),
      .busy_o       ( gen_x_busy     )
   );

   assign busy_o      = core_busy || gen_w_busy || gen_x_busy;
   assign desc_busy_o = gen_w_busy || gen_x_busy;

endmodule
