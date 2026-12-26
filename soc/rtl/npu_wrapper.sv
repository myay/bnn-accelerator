// ============================================================================
// OVERLAY of Edge-MPSoC modules/npu_wrapper/npu_wrapper.sv @ 3e6960a
// (bnn-accelerator: replaces the original in the file list)
// Changes for the BNN accelerator:
//   - NpuCore = "BNN": bnn_accel (rtl/bnn_accel.sv, parameters BnnM, BnnN)
//     instead of the stub; NpuCore = "STUB": the +1 placeholder as before
//   - read-DMA descriptors from the CPU registers or from the weight
//     descriptor generator of bnn_accel (the generator has priority)
//   - second read DMA with its own AXI master port (mst2_*): the inputs of a
//     BNN layer job (input SRAM)
//   - REG_RDMA_STATUS covers both read DMAs and the descriptors of the
//     generators: busy while any read is pending, done when the read side
//     has finished, error/err_code of either read DMA
//   - BNN registers (0x40-0x6C): identification, configuration, job limits,
//     layer job (C, G, D, addresses, start), status (busy, job counter),
//     job mode (core or first-layer unit, pooling), first-layer image size
// ============================================================================
// Module: npu_wrapper.sv
// Description:
//   Neural Processing Accelerator Co-Processor wrapper.
//
// FIXED VERSION
//   - Proper descriptor skid-buffer
//   - VALID held until actual VALID&&READY handshake
//   - Prevents lost descriptors due to axi_dma_rd prefetch timing
//   - Handles backpressure correctly
//   - AXIS always ready
//   - Zero-poisoning resolved via structural packing block
//   - Data path: RDMA -> NPU stub (+1 on each 32-bit word) -> WDMA -> memory
//   - Status registers REG_RDMA_STATUS (0x18) and REG_WDMA_STATUS (0x1C):
//     busy, done, error and the error code of each DMA, so that software
//     can poll for the end of a job
//   - Interrupt irq_o = REG_WDMA_STATUS.done && REG_IRQ_EN.done (0x20)
//   - CPU writes to registers at addresses with bit 2 set (upper half of
//     the 64-bit bus) are taken from the upper half
// ============================================================================

`include "axi_typedefs.svh"

import axi_pkg::*;
import npu_wrapper_regs_pkg::*;

module npu_wrapper #(
                     parameter int unsigned NumMasters = 1,
                     parameter string       NpuCore    = "BNN",  // "BNN" or "STUB"
                     parameter int unsigned BnnM       = 16,     // BNN: computing units
                     parameter int unsigned BnnN       = 128,    // BNN: XNOR gates per unit
                     parameter		    type axi_cfg_req_t = logic,
                     parameter		    type axi_cfg_resp_t = logic,
                     parameter		    type axi_data_req_t = logic,
                     parameter		    type axi_data_resp_t = logic
                     ) (
                        input logic clk_i,
                        input logic rst_ni,

                        // =========================================================================
                        // CONFIGURATION SLAVE PATH
                        // =========================================================================

                        input	    axi_cfg_req_t slv_req_i,
                        output	    axi_cfg_resp_t slv_resp_o,

                        // =========================================================================
                        // DATA MASTER PATH
                        // =========================================================================

                        output	    axi_data_req_t mst_req_o,
                        input	    axi_data_resp_t mst_resp_i,

                        // second data master: read DMA of the BNN inputs
                        output	    axi_data_req_t mst2_req_o,
                        input	    axi_data_resp_t mst2_resp_i,

                        // =========================================================================
                        // INTERRUPT (to PicoRV32 irq[3]): job done and enabled
                        // =========================================================================

                        output	    logic irq_o
                        );

   // =========================================================================
   // REGFILE STRUCTS
   // =========================================================================

   npu_wrapper_regs_pkg::npu_wrapper_regs__out_t regs_hwif_out;
   npu_wrapper_regs_pkg::npu_wrapper_regs__in_t  regs_hwif_in;

   // =========================================================================
   // AXI-LITE WIRES
   // =========================================================================

   logic			    s_axil_awready;
   logic			    s_axil_wready;
   logic			    s_axil_bvalid;
   logic [1:0]			    s_axil_bresp;
   logic			    s_axil_arready;
   logic			    s_axil_rvalid;
   logic [31:0]			    s_axil_rdata;
   logic [1:0]			    s_axil_rresp;

   logic			    s_axil_awvalid;
   logic [31:0]			    s_axil_awaddr;
   logic [2:0]			    s_axil_awprot;
   logic			    s_axil_wvalid;
   logic [31:0]			    s_axil_wdata;
   logic [3:0]			    s_axil_wstrb;
   logic			    s_axil_bready;
   logic			    s_axil_arvalid;
   logic [31:0]			    s_axil_araddr;
   logic [2:0]			    s_axil_arprot;
   logic			    s_axil_rready;

   // =========================================================================
   // RDMA CONTROL
   // =========================================================================

   logic [31:0]			    rdma_addr;
   logic [19:0]			    rdma_len;

   logic			    rdma_valid;

   assign rdma_addr =
                     regs_hwif_out.REG_RDMA_ADDR.value.value;

   assign rdma_len =
                    regs_hwif_out.REG_RDMA_LEN.value.value;

   assign rdma_valid =
                      regs_hwif_out.REG_RDMA_CTRL.valid.value;

   // =========================================================================
   // DMA DESCRIPTOR SKID BUFFER
   // =========================================================================

   logic [31:0]			    desc_addr_q;
   logic [19:0]			    desc_len_q;

   logic			    desc_valid_q;
   logic			    rdma_desc_ready;
   logic			    cpu_desc_ready;

   // Read-DMA descriptor: from the CPU registers or from the weight
   // descriptor generator of the BNN accelerator (a layer job); the
   // generator has priority
   logic [31:0]			    gen_desc_addr;
   logic [19:0]			    gen_desc_len;
   logic			    gen_desc_valid;
   logic [31:0]			    rd_desc_addr;
   logic [19:0]			    rd_desc_len;
   logic			    rd_desc_valid;

   assign rd_desc_valid  = gen_desc_valid || desc_valid_q;
   assign rd_desc_addr   = gen_desc_valid ? gen_desc_addr : desc_addr_q;
   assign rd_desc_len    = gen_desc_valid ? gen_desc_len  : desc_len_q;
   assign cpu_desc_ready = rdma_desc_ready && !gen_desc_valid;

   always_ff @(posedge clk_i or negedge rst_ni) begin
      if (!rst_ni) begin

         desc_valid_q <= 1'b0;
         desc_addr_q  <= '0;
         desc_len_q   <= '0;

      end
      else begin

         if (rdma_valid && !desc_valid_q) begin

            desc_valid_q <= 1'b1;
            desc_addr_q  <= rdma_addr;
            desc_len_q   <= rdma_len;

`ifdef DEBUG_PRINT
            $display("[%0t] RDMA DESC QUEUED addr=%h len=%0d",
                     $time,
                     rdma_addr,
                     rdma_len);
`endif
         end

         if (desc_valid_q && cpu_desc_ready) begin

            desc_valid_q <= 1'b0;

`ifdef DEBUG_PRINT
            $display("[%0t] DMA DESC ACCEPTED",
                     $time);
`endif
         end
      end
   end 

   // =========================================================================
   // WDMA CONTROL
   // =========================================================================

   logic [31:0]	wdma_addr;
   logic [19:0]	wdma_len;

   logic	wdma_valid;

   assign wdma_addr =
                     regs_hwif_out.REG_WDMA_ADDR.value.value;

   assign wdma_len =
                    regs_hwif_out.REG_WDMA_LEN.value.value;

   assign wdma_valid =
                      regs_hwif_out.REG_WDMA_CTRL.valid.value;

   // =========================================================================
   // WDMA DESCRIPTOR SKID BUFFER (same as RDMA)
   // =========================================================================

   logic [31:0]	wdesc_addr_q;
   logic [19:0]	wdesc_len_q;

   logic	wdesc_valid_q;
   logic	wdma_desc_ready;

   logic	wdma_status_valid;

   always_ff @(posedge clk_i or negedge rst_ni) begin
      if (!rst_ni) begin

         wdesc_valid_q <= 1'b0;
         wdesc_addr_q  <= '0;
         wdesc_len_q   <= '0;

      end
      else begin

         if (wdma_valid && !wdesc_valid_q) begin

            wdesc_valid_q <= 1'b1;
            wdesc_addr_q  <= wdma_addr;
            wdesc_len_q   <= wdma_len;

`ifdef DEBUG_PRINT
            $display("[%0t] WDMA DESC QUEUED addr=%h len=%0d",
                     $time,
                     wdma_addr,
                     wdma_len);
`endif
         end

         if (wdesc_valid_q && wdma_desc_ready) begin

            wdesc_valid_q <= 1'b0;

`ifdef DEBUG_PRINT
            $display("[%0t] WDMA DESC ACCEPTED",
                     $time);
`endif
         end
      end
   end

   // =========================================================================
   // DMA STREAM SIGNALS
   // =========================================================================

   logic [63:0] npu_core_data;
   logic	npu_core_valid;
   logic	npu_core_ready;
   logic [7:0]	npu_core_keep;
   logic	npu_core_last;

   logic [7:0]	rdma_status_tag;
   logic [3:0]	rdma_status_error;
   logic	rdma_status_valid;

   logic	npu_core_last_raw;

   assign npu_core_last =
			 npu_core_valid &&
			 npu_core_last_raw;

   logic [19:0]	wdma_status_len;
   logic [3:0]	wdma_status_error;

   // =========================================================================
   // NPU CORE
   //   RDMA stream in -> core -> stream out to WDMA
   //   NpuCore = "BNN":  bnn_accel; NpuCore = "STUB": +1 on each 32-bit word
   // =========================================================================

   logic [63:0]	npu_out_data;
   logic	npu_out_valid;
   logic	npu_out_ready;
   logic [7:0]	npu_out_keep;
   logic	npu_out_last;

   // second read DMA (BNN inputs) -> core
   logic [63:0]	x_core_data;
   logic	x_core_valid, x_core_ready;
   logic [31:0]	genx_desc_addr;
   logic [19:0]	genx_desc_len;
   logic	genx_desc_valid, genx_desc_ready;

   logic	bnn_start;
   logic	bnn_busy, bnn_desc_busy, bnn_done;
   logic [15:0]	bnn_jobs_q;

   // identification and configuration (REG_BNN_ID, _CONFIG, _LIMITS)
   logic [15:0]	bnn_id;
   logic [7:0]	bnn_major, bnn_minor, bnn_m, bnn_max_cols;
   logic [11:0]	bnn_n, bnn_xb_depth;
   logic [7:0]	bnn_l1_ver;
   logic [15:0]	bnn_l1_lb, bnn_l1_wdepth;

   // a start while a job is running is ignored (REG_BNN_CTRL)
   assign bnn_start = regs_hwif_out.REG_BNN_CTRL.start.value && !bnn_busy;

   if (NpuCore == "BNN") begin : g_bnn
      bnn_accel #(
                  .M ( BnnM ),
                  .N ( BnnN )
                  ) i_bnn_accel (
                                 .clk_i          ( clk_i  ),
                                 .rst_ni         ( rst_ni ),
                                 .start_i        ( bnn_start ),
                                 .cfg_mode_i      ( regs_hwif_out.REG_BNN_MODE.mode.value      ),
                                 // layer-job options (window unit, output stage): registers follow
                                 .cfg_fmap_i       ( 1'b0  ),
                                 .cfg_pool_k_i     ( 7'd0  ),
                                 .cfg_win_i        ( 1'b0  ),
                                 .cfg_dbl_i        ( 1'b0  ),
                                 .cfg_padv_i       ( 1'b0  ),
                                 .cfg_win_width_i  ( 12'd1 ),
                                 .cfg_win_height_i ( 12'd1 ),
                                 .cfg_win_cg_i     ( 5'd1  ),
                                 .cfg_win_kh_i     ( 3'd1  ),
                                 .cfg_win_kw_i     ( 3'd1  ),
                                 .cfg_win_stride_i ( 3'd1  ),
                                 .cfg_win_pad_t_i  ( 3'd0  ),
                                 .cfg_win_pad_l_i  ( 3'd0  ),
                                 .cfg_win_pool_i   ( 3'd1  ),
                                 .cfg_win_wout_i   ( 12'd1 ),
                                 .cfg_win_oy0_i    ( 12'd0 ),
                                 .cfg_win_ox0_i    ( 12'd0 ),
                                 .cfg_l1_width_i  ( regs_hwif_out.REG_BNN_L1_SIZE.width.value  ),
                                 .cfg_l1_height_i ( regs_hwif_out.REG_BNN_L1_SIZE.height.value ),
                                 .cfg_l1_cin_i    ( regs_hwif_out.REG_BNN_L1_CONV.cin.value    ),
                                 .cfg_l1_sgn_i    ( regs_hwif_out.REG_BNN_L1_CONV.sgn.value    ),
                                 .cfg_l1_kh_i     ( regs_hwif_out.REG_BNN_L1_CONV.kh.value     ),
                                 .cfg_l1_kw_i     ( regs_hwif_out.REG_BNN_L1_CONV.kw.value     ),
                                 .cfg_l1_stride_i ( regs_hwif_out.REG_BNN_L1_CONV.stride.value ),
                                 .cfg_l1_pad_t_i  ( regs_hwif_out.REG_BNN_L1_CONV.pad_t.value  ),
                                 .cfg_l1_pad_l_i  ( regs_hwif_out.REG_BNN_L1_CONV.pad_l.value  ),
                                 .cfg_l1_pool_i   ( regs_hwif_out.REG_BNN_L1_CONV.pool.value   ),
                                 .cfg_l1_wout_i   ( regs_hwif_out.REG_BNN_L1_OUT.width.value   ),
                                 .cfg_l1_hout_i   ( regs_hwif_out.REG_BNN_L1_OUT.height.value  ),
                                 .cfg_l1_cout_i   ( regs_hwif_out.REG_BNN_L1_CHAN.cout.value   ),
                                 .cfg_chunks_i   ( regs_hwif_out.REG_BNN_CHUNKS.value.value ),
                                 .cfg_groups_i   ( regs_hwif_out.REG_BNN_GROUPS.value.value ),
                                 .cfg_cols_i     ( regs_hwif_out.REG_BNN_COLS.value.value   ),
                                 .w_addr_i       ( regs_hwif_out.REG_BNN_WADDR.value.value  ),
                                 .x_addr_i       ( regs_hwif_out.REG_BNN_XADDR.value.value  ),
                                 .desc_w_addr_o  ( gen_desc_addr   ),
                                 .desc_w_len_o   ( gen_desc_len    ),
                                 .desc_w_valid_o ( gen_desc_valid  ),
                                 .desc_w_ready_i ( rdma_desc_ready ),
                                 .desc_x_addr_o  ( genx_desc_addr  ),
                                 .desc_x_len_o   ( genx_desc_len   ),
                                 .desc_x_valid_o ( genx_desc_valid ),
                                 .desc_x_ready_i ( genx_desc_ready ),
                                 .s_data_i       ( npu_core_data   ),
                                 .s_valid_i      ( npu_core_valid  ),
                                 .s_ready_o      ( npu_core_ready  ),
                                 .sx_data_i      ( x_core_data     ),
                                 .sx_valid_i     ( x_core_valid    ),
                                 .sx_ready_o     ( x_core_ready    ),
                                 .m_data_o       ( npu_out_data    ),
                                 .m_valid_o      ( npu_out_valid   ),
                                 .m_ready_i      ( npu_out_ready   ),
                                 .m_last_o       ( npu_out_last    ),
                                 .busy_o         ( bnn_busy        ),
                                 .desc_busy_o    ( bnn_desc_busy   ),
                                 .done_o         ( bnn_done        )
                                 );
      assign npu_out_keep = 8'hFF;

      assign bnn_id       = 16'h424E;   // 'BN'
      assign bnn_major    = 8'd1;
      assign bnn_minor    = 8'd2;       // 1.2: general first-layer unit
      assign bnn_m        = 8'(BnnM);
      assign bnn_n        = 12'(BnnN);
      assign bnn_max_cols = 8'd64;      // bnn_accel: R
      assign bnn_xb_depth = 12'd256;    // bnn_accel: XB_DEPTH
      assign bnn_l1_ver    = 8'd2;      // general first-layer unit
      assign bnn_l1_lb     = 16'd8192;  // bnn_accel: L1_LB_BYTES
      assign bnn_l1_wdepth = 16'(4096 / BnnM);   // bnn_accel: L1_PB_BYTES / M
   end else begin : g_stub
      // placeholder: +1 on each 32-bit word, valid/ready/keep/last pass through
      assign npu_out_data    = { npu_core_data[63:32] + 32'd1,
                                 npu_core_data[31:0]  + 32'd1 };
      assign npu_out_valid   = npu_core_valid;
      assign npu_out_keep    = npu_core_keep;
      assign npu_out_last    = npu_core_last_raw;
      assign npu_core_ready  = npu_out_ready;
      assign x_core_ready    = 1'b1;
      assign bnn_busy        = 1'b0;
      assign bnn_desc_busy   = 1'b0;
      assign bnn_done        = 1'b0;
      assign gen_desc_addr   = '0;
      assign gen_desc_len    = '0;
      assign gen_desc_valid  = 1'b0;
      assign genx_desc_addr  = '0;
      assign genx_desc_len   = '0;
      assign genx_desc_valid = 1'b0;

      assign bnn_id       = '0;         // no BNN accelerator
      assign bnn_major    = '0;
      assign bnn_minor    = '0;
      assign bnn_m        = '0;
      assign bnn_n        = '0;
      assign bnn_max_cols = '0;
      assign bnn_xb_depth = '0;
      assign bnn_l1_ver    = '0;
      assign bnn_l1_lb     = '0;
      assign bnn_l1_wdepth = '0;
   end

   // job counter and status for software (REG_BNN_STATUS)
   always_ff @(posedge clk_i or negedge rst_ni) begin
      if (!rst_ni)       bnn_jobs_q <= '0;
      else if (bnn_done) bnn_jobs_q <= bnn_jobs_q + 1'b1;
   end


   // =========================================================================
   // INTERMEDIATE DMA ROUTING WIRES
   // =========================================================================

   logic [3:0]	dma_arid;
   logic [31:0]	dma_araddr;
   logic [7:0]	dma_arlen;
   logic [2:0]	dma_arsize;
   logic [1:0]	dma_arburst;
   logic	dma_arlock;
   logic [3:0]	dma_arcache;
   logic [2:0]	dma_arprot;
   logic	dma_arvalid;
   logic	dma_rready;

   // =========================================================================
   // AXI DMA READER
   // =========================================================================

   axi_dma_rd #(
                .AXI_DATA_WIDTH    ( 64 ),
                .AXI_ADDR_WIDTH    ( 32 ),
                .AXI_ID_WIDTH      ( 4  ),
                .AXIS_DATA_WIDTH   ( 64 ),
                .LEN_WIDTH         ( 20 ),
                .TAG_WIDTH         ( 8  ),
                .ENABLE_SG         ( 0  ),
                .ENABLE_UNALIGNED  ( 0  )
                ) i_axi_dma_rd (

                                .clk                           ( clk_i   ),
                                .rst                           ( !rst_ni ),

                                .s_axis_read_desc_addr         ( rd_desc_addr    ),
                                .s_axis_read_desc_len          ( rd_desc_len     ),
                                .s_axis_read_desc_tag          ( 8'h02           ),
                                .s_axis_read_desc_id           ( 8'h02           ),
                                .s_axis_read_desc_dest         ( 8'h00           ),
                                .s_axis_read_desc_user         ( 1'b0            ),
                                .s_axis_read_desc_valid        ( rd_desc_valid   ),
                                .s_axis_read_desc_ready        ( rdma_desc_ready ),

                                .m_axis_read_desc_status_tag   ( rdma_status_tag   ),
                                .m_axis_read_desc_status_error ( rdma_status_error ),
                                .m_axis_read_desc_status_valid ( rdma_status_valid ),

                                .m_axis_read_data_tdata        ( npu_core_data  ),
                                .m_axis_read_data_tvalid       ( npu_core_valid ),
                                .m_axis_read_data_tready       ( npu_core_ready ),
                                .m_axis_read_data_tkeep        ( npu_core_keep  ),
                                .m_axis_read_data_tlast        ( npu_core_last_raw  ),
                                .m_axis_read_data_tid          ( ),
                                .m_axis_read_data_tdest        ( ),
                                .m_axis_read_data_tuser        ( ),

                                .m_axi_arid                    ( dma_arid      ),
                                .m_axi_araddr                  ( dma_araddr    ),
                                .m_axi_arlen                   ( dma_arlen     ),
                                .m_axi_arsize                  ( dma_arsize    ),
                                .m_axi_arburst                 ( dma_arburst   ),
                                .m_axi_arlock                  ( dma_arlock    ),
                                .m_axi_arcache                 ( dma_arcache   ),
                                .m_axi_arprot                  ( dma_arprot    ),
                                .m_axi_arvalid                 ( dma_arvalid   ),
                                .m_axi_arready                 ( mst_resp_i.ar_ready ),

                                .m_axi_rid                     ( mst_resp_i.r.id     ),
                                .m_axi_rdata                   ( mst_resp_i.r.data   ),
                                .m_axi_rresp                   ( mst_resp_i.r.resp   ),
                                .m_axi_rlast                   ( mst_resp_i.r.last   ),
                                .m_axi_rvalid                  ( mst_resp_i.r_valid  ),
                                .m_axi_rready                  ( dma_rready    ),

                                .enable                        ( 1'b1 )
                                );

   // =========================================================================
   // SECOND AXI DMA READER: BNN inputs, own master port mst2
   // =========================================================================

   logic [7:0]	x_status_tag;
   logic [3:0]	x_status_error;
   logic	x_status_valid;
   logic [3:0]	x_arid;
   logic [31:0]	x_araddr;
   logic [7:0]	x_arlen;
   logic [2:0]	x_arsize;
   logic [1:0]	x_arburst;
   logic	x_arlock;
   logic [3:0]	x_arcache;
   logic [2:0]	x_arprot;
   logic	x_arvalid, x_rready;

   axi_dma_rd #(
                .AXI_DATA_WIDTH    ( 64 ),
                .AXI_ADDR_WIDTH    ( 32 ),
                .AXI_ID_WIDTH      ( 4  ),
                .AXIS_DATA_WIDTH   ( 64 ),
                .LEN_WIDTH         ( 20 ),
                .TAG_WIDTH         ( 8  ),
                .ENABLE_SG         ( 0  ),
                .ENABLE_UNALIGNED  ( 0  )
                ) i_axi_dma_rd_x (
                                  .clk                           ( clk_i   ),
                                  .rst                           ( !rst_ni ),
                                  .s_axis_read_desc_addr         ( genx_desc_addr  ),
                                  .s_axis_read_desc_len          ( genx_desc_len   ),
                                  .s_axis_read_desc_tag          ( 8'h04           ),
                                  .s_axis_read_desc_id           ( 8'h04           ),
                                  .s_axis_read_desc_dest         ( 8'h00           ),
                                  .s_axis_read_desc_user         ( 1'b0            ),
                                  .s_axis_read_desc_valid        ( genx_desc_valid ),
                                  .s_axis_read_desc_ready        ( genx_desc_ready ),
                                  .m_axis_read_desc_status_tag   ( x_status_tag    ),
                                  .m_axis_read_desc_status_error ( x_status_error  ),
                                  .m_axis_read_desc_status_valid ( x_status_valid  ),
                                  .m_axis_read_data_tdata        ( x_core_data     ),
                                  .m_axis_read_data_tvalid       ( x_core_valid    ),
                                  .m_axis_read_data_tready       ( x_core_ready    ),
                                  .m_axis_read_data_tkeep        ( ),
                                  .m_axis_read_data_tlast        ( ),
                                  .m_axis_read_data_tid          ( ),
                                  .m_axis_read_data_tdest        ( ),
                                  .m_axis_read_data_tuser        ( ),
                                  .m_axi_arid                    ( x_arid    ),
                                  .m_axi_araddr                  ( x_araddr  ),
                                  .m_axi_arlen                   ( x_arlen   ),
                                  .m_axi_arsize                  ( x_arsize  ),
                                  .m_axi_arburst                 ( x_arburst ),
                                  .m_axi_arlock                  ( x_arlock  ),
                                  .m_axi_arcache                 ( x_arcache ),
                                  .m_axi_arprot                  ( x_arprot  ),
                                  .m_axi_arvalid                 ( x_arvalid ),
                                  .m_axi_arready                 ( mst2_resp_i.ar_ready ),
                                  .m_axi_rid                     ( mst2_resp_i.r.id     ),
                                  .m_axi_rdata                   ( mst2_resp_i.r.data   ),
                                  .m_axi_rresp                   ( mst2_resp_i.r.resp   ),
                                  .m_axi_rlast                   ( mst2_resp_i.r.last   ),
                                  .m_axi_rvalid                  ( mst2_resp_i.r_valid  ),
                                  .m_axi_rready                  ( x_rready  ),
                                  .enable                        ( 1'b1 )
                                  );

   // read-only master: write channels idle
   always_comb begin
      mst2_req_o          = '0;
      mst2_req_o.ar.id    = x_arid;
      mst2_req_o.ar.addr  = x_araddr;
      mst2_req_o.ar.len   = x_arlen;
      mst2_req_o.ar.size  = x_arsize;
      mst2_req_o.ar.burst = x_arburst;
      mst2_req_o.ar.lock  = x_arlock;
      mst2_req_o.ar.cache = x_arcache;
      mst2_req_o.ar.prot  = x_arprot;
      mst2_req_o.ar_valid = x_arvalid;
      mst2_req_o.r_ready  = x_rready;
   end

   // =========================================================================
   // AXI DMA WRITER
   // =========================================================================

   logic [3:0]	dma_awid;
   logic [31:0]	dma_awaddr;
   logic [7:0]	dma_awlen;
   logic [2:0]	dma_awsize;
   logic [1:0]	dma_awburst;
   logic	dma_awlock;
   logic [3:0]	dma_awcache;
   logic [2:0]	dma_awprot;
   logic	dma_awvalid;
   logic [63:0]	dma_wdata;
   logic [7:0]	dma_wstrb;
   logic	dma_wlast;
   logic	dma_wvalid;
   logic	dma_bready;

   axi_dma_wr #(
                .AXI_DATA_WIDTH    ( 64 ),
                .AXI_ADDR_WIDTH    ( 32 ),
                .AXI_ID_WIDTH      ( 4  ),
                .AXIS_DATA_WIDTH   ( 64 ),
                .AXIS_USER_ENABLE  ( 0  ),
                .LEN_WIDTH         ( 20 ),
                .TAG_WIDTH         ( 8  ),
                .ENABLE_SG         ( 0  ),
                .ENABLE_UNALIGNED  ( 0  )
                ) i_axi_dma_wr (

                                .clk                            ( clk_i   ),
                                .rst                            ( !rst_ni ),

                                .s_axis_write_desc_addr         ( wdesc_addr_q    ),
                                .s_axis_write_desc_len          ( wdesc_len_q     ),
                                .s_axis_write_desc_tag          ( 8'h03           ),
                                .s_axis_write_desc_valid        ( wdesc_valid_q   ),
                                .s_axis_write_desc_ready        ( wdma_desc_ready ),

                                .m_axis_write_desc_status_len   ( wdma_status_len   ),
                                .m_axis_write_desc_status_tag   ( ),
                                .m_axis_write_desc_status_id    ( ),
                                .m_axis_write_desc_status_dest  ( ),
                                .m_axis_write_desc_status_user  ( ),
                                .m_axis_write_desc_status_error ( wdma_status_error ),
                                .m_axis_write_desc_status_valid ( wdma_status_valid ),

                                .s_axis_write_data_tdata        ( npu_out_data   ),
                                .s_axis_write_data_tkeep        ( npu_out_keep   ),
                                .s_axis_write_data_tvalid       ( npu_out_valid  ),
                                .s_axis_write_data_tready       ( npu_out_ready  ),
                                .s_axis_write_data_tlast        ( npu_out_last   ),
                                .s_axis_write_data_tid          ( 8'h00 ),
                                .s_axis_write_data_tdest        ( 8'h00 ),
                                .s_axis_write_data_tuser        ( 1'b0  ),

                                .m_axi_awid                     ( dma_awid      ),
                                .m_axi_awaddr                   ( dma_awaddr    ),
                                .m_axi_awlen                    ( dma_awlen     ),
                                .m_axi_awsize                   ( dma_awsize    ),
                                .m_axi_awburst                  ( dma_awburst   ),
                                .m_axi_awlock                   ( dma_awlock    ),
                                .m_axi_awcache                  ( dma_awcache   ),
                                .m_axi_awprot                   ( dma_awprot    ),
                                .m_axi_awvalid                  ( dma_awvalid   ),
                                .m_axi_awready                  ( mst_resp_i.aw_ready ),
                                .m_axi_wdata                    ( dma_wdata     ),
                                .m_axi_wstrb                    ( dma_wstrb     ),
                                .m_axi_wlast                    ( dma_wlast     ),
                                .m_axi_wvalid                   ( dma_wvalid    ),
                                .m_axi_wready                   ( mst_resp_i.w_ready  ),
                                .m_axi_bid                      ( mst_resp_i.b.id     ),
                                .m_axi_bresp                    ( mst_resp_i.b.resp   ),
                                .m_axi_bvalid                   ( mst_resp_i.b_valid  ),
                                .m_axi_bready                   ( dma_bready    ),

                                .enable                         ( 1'b1 ),
                                .abort                          ( 1'b0 )
                                );

   // =========================================================================
   // JOB STATUS (REG_RDMA_STATUS, REG_WDMA_STATUS: same fields per DMA)
   //   busy     : a started transfer has not finished yet. Per DMA, a counter
   //              holds the number of descriptors that were queued (same
   //              condition as the skid buffer) and whose status has not
   //              come back yet.
   //   done     : set by the status of the DMA. The RDMA sends it with the
   //              last data beat to the NPU, the WDMA after the last write
   //              response (the output is in memory: the job is complete).
   //              Cleared by software (write 1) or by the next start of
   //              the same DMA.
   //   error    : set when the status of the DMA carries an error code
   //              (sticky).
   //   err_code : error code of the last finished transfer of the DMA.
   // =========================================================================

   //   Read side (overlay): a BNN layer job issues many descriptors to both
   //   read DMAs. A counter per read DMA holds the accepted descriptors whose
   //   status has not come back; the read side is busy while the CPU
   //   descriptor waits, a counter is not 0 or a generator is busy. done is
   //   set when the read side becomes idle; err_code is written then, with
   //   the first error code of the read side (0: no error). For one CPU
   //   transfer this is its error code, as before.
   logic	rdma_queue;
   logic	wdma_queue;
   logic [7:0]	rd_pending_q, x_pending_q;
   logic [1:0]	wdma_pending_q;
   logic	rd_busy, rd_busy_q;
   logic [3:0]	rd_err_q, rd_err;     // first error code of the read side

   assign rdma_queue = rdma_valid && !desc_valid_q;
   assign wdma_queue = wdma_valid && !wdesc_valid_q;
   assign rd_busy    = desc_valid_q || (rd_pending_q != 8'd0) ||
                       (x_pending_q != 8'd0) || bnn_desc_busy;
   // the first error code: held in rd_err_q, including one of this cycle
   assign rd_err     = (rd_err_q != 4'h0)                                ? rd_err_q :
                       (rdma_status_valid && rdma_status_error != 4'h0) ? rdma_status_error :
                       (x_status_valid    && x_status_error    != 4'h0) ? x_status_error : 4'h0;

   always_ff @(posedge clk_i or negedge rst_ni) begin
      if (!rst_ni) begin
         rd_pending_q   <= '0;
         x_pending_q    <= '0;
         rd_busy_q      <= 1'b0;
         rd_err_q       <= '0;
         wdma_pending_q <= '0;
      end
      else begin
         case ({rd_desc_valid && rdma_desc_ready, rdma_status_valid})
           2'b10:   rd_pending_q <= rd_pending_q + 8'd1;
           2'b01:   rd_pending_q <= rd_pending_q - 8'd1;
           default: ;
         endcase
         case ({genx_desc_valid && genx_desc_ready, x_status_valid})
           2'b10:   x_pending_q <= x_pending_q + 8'd1;
           2'b01:   x_pending_q <= x_pending_q - 8'd1;
           default: ;
         endcase
         rd_busy_q <= rd_busy;
         // cleared when the read side becomes idle (err_code written)
         rd_err_q  <= (rd_busy_q && !rd_busy) ? 4'h0 : rd_err;
         case ({wdma_queue, wdma_status_valid})
           2'b10:   wdma_pending_q <= wdma_pending_q + 2'd1;
           2'b01:   wdma_pending_q <= wdma_pending_q - 2'd1;
           default: ;
         endcase
      end
   end

   always_comb begin
      // read side (both read DMAs)
      regs_hwif_in.REG_RDMA_STATUS.busy.next     = rd_busy;
      regs_hwif_in.REG_RDMA_STATUS.done.hwset    = rd_busy_q && !rd_busy;
      regs_hwif_in.REG_RDMA_STATUS.done.hwclr    = rdma_queue || bnn_start;
      regs_hwif_in.REG_RDMA_STATUS.error.hwset   = (rdma_status_valid && (rdma_status_error != 4'h0)) ||
                                                   (x_status_valid    && (x_status_error    != 4'h0));
      regs_hwif_in.REG_RDMA_STATUS.err_code.we   = rd_busy_q && !rd_busy;
      regs_hwif_in.REG_RDMA_STATUS.err_code.next = rd_err;

      // write DMA
      regs_hwif_in.REG_WDMA_STATUS.busy.next     = (wdma_pending_q != 2'd0);
      regs_hwif_in.REG_WDMA_STATUS.done.hwset    = wdma_status_valid;
      regs_hwif_in.REG_WDMA_STATUS.done.hwclr    = wdma_queue;
      regs_hwif_in.REG_WDMA_STATUS.error.hwset   = wdma_status_valid && (wdma_status_error != 4'h0);
      regs_hwif_in.REG_WDMA_STATUS.err_code.we   = wdma_status_valid;
      regs_hwif_in.REG_WDMA_STATUS.err_code.next = wdma_status_error;
      // BNN accelerator
      regs_hwif_in.REG_BNN_ID.id.next            = bnn_id;
      regs_hwif_in.REG_BNN_ID.major.next         = bnn_major;
      regs_hwif_in.REG_BNN_ID.minor.next         = bnn_minor;
      regs_hwif_in.REG_BNN_CONFIG.m.next         = bnn_m;
      regs_hwif_in.REG_BNN_CONFIG.n.next         = bnn_n;
      regs_hwif_in.REG_BNN_CONFIG.l1_ver.next    = bnn_l1_ver;
      regs_hwif_in.REG_BNN_L1_LIMITS.lb_bytes.next = bnn_l1_lb;
      regs_hwif_in.REG_BNN_L1_LIMITS.wdepth.next   = bnn_l1_wdepth;
      regs_hwif_in.REG_BNN_LIMITS.max_cols.next  = bnn_max_cols;
      regs_hwif_in.REG_BNN_LIMITS.xb_depth.next  = bnn_xb_depth;
      regs_hwif_in.REG_BNN_STATUS.busy.next      = bnn_busy;
      regs_hwif_in.REG_BNN_STATUS.jobs.next      = bnn_jobs_q;
   end

   // interrupt: high while the job is done and the interrupt is enabled;
   // cleared when software clears REG_WDMA_STATUS.done (write 1)
   assign irq_o = regs_hwif_out.REG_WDMA_STATUS.done.value &&
                  regs_hwif_out.REG_IRQ_EN.done.value;

   // =========================================================================
   // AXI MASTER PORT PACKING & STRUCTURAL TIEOFFS
   // =========================================================================

   always_comb begin
      mst_req_o = '0;

      mst_req_o.ar.id    = dma_arid;
      mst_req_o.ar.addr  = dma_araddr;
      mst_req_o.ar.len   = dma_arlen;
      mst_req_o.ar.size  = dma_arsize;
      mst_req_o.ar.burst = dma_arburst;
      mst_req_o.ar.lock  = dma_arlock;
      mst_req_o.ar.cache = dma_arcache;
      mst_req_o.ar.prot  = dma_arprot;
      mst_req_o.ar_valid = dma_arvalid;

      mst_req_o.r_ready  = dma_rready;

      // WDMA uses the write channels of the same port
      mst_req_o.aw.id    = dma_awid;
      mst_req_o.aw.addr  = dma_awaddr;
      mst_req_o.aw.len   = dma_awlen;
      mst_req_o.aw.size  = dma_awsize;
      mst_req_o.aw.burst = dma_awburst;
      mst_req_o.aw.lock  = dma_awlock;
      mst_req_o.aw.cache = dma_awcache;
      mst_req_o.aw.prot  = dma_awprot;
      mst_req_o.aw_valid = dma_awvalid;

      mst_req_o.w.data   = dma_wdata;
      mst_req_o.w.strb   = dma_wstrb;
      mst_req_o.w.last   = dma_wlast;
      mst_req_o.w_valid  = dma_wvalid;

      mst_req_o.b_ready  = dma_bready;
   end

   // =========================================================================
   // AXI-LITE STRUCTS
   // =========================================================================

   axi_lite_req_t  axil_req;
   axi_lite_resp_t axil_resp;

   // =========================================================================
   // AXI4 -> AXI-LITE BRIDGE
   // =========================================================================

   axi_to_axi_lite #(
                     .AxiAddrWidth    ( 32              ),
                     .AxiDataWidth    ( 64              ),
                     .AxiIdWidth      ( TB_ID_W_MST     ),
                     // ID width behind the crossbar (axi_typedefs.svh): the upper bits hold
                     // the index of the requesting port, which routes the response
                     // back. With fewer bits, every response went to port 0 (BFM):
                     // CPU and SPI register accesses never completed.
                     .AxiUserWidth    ( 1               ),
                     .AxiMaxWriteTxns ( 2               ),
                     .AxiMaxReadTxns  ( 2               ),
                     .FullBW          ( 1'b0            ),
                     .FallThrough     ( 1'b1            ),
                     .full_req_t      ( axi_cfg_req_t   ),
                     .full_resp_t     ( axi_cfg_resp_t  ),
                     .lite_req_t      ( axi_lite_req_t  ),
                     .lite_resp_t     ( axi_lite_resp_t )
                     ) i_config_axi_to_lite (

                                             .clk_i      ( clk_i      ),
                                             .rst_ni     ( rst_ni     ),
                                             .test_i     ( 1'b0       ),

                                             .slv_req_i  ( slv_req_i  ),
                                             .slv_resp_o ( slv_resp_o ),

                                             .mst_req_o  ( axil_req   ),
                                             .mst_resp_i ( axil_resp  )
                                             );

   // =========================================================================
   // AXI-LITE UNPACKING
   // =========================================================================

   assign s_axil_awvalid     = axil_req.aw_valid;
   assign axil_resp.aw_ready = s_axil_awready;
   assign s_axil_awaddr      = {25'h0, axil_req.aw.addr[6:0]};
   assign s_axil_awprot      = axil_req.aw.prot;

   assign s_axil_wvalid      = axil_req.w_valid;
   assign axil_resp.w_ready  = s_axil_wready;
   // 32-bit register data from the 64-bit bus: the CPU (PicoRV32) puts a
   // word at an address with bit 2 set (0x04, 0x0C, ...) into the upper half
   // (strobes 7:4), the BFM always into the lower half (strobes 3:0). Take
   // the half whose strobes are set (erratum E3 for CPU writes).
   assign s_axil_wdata       = (axil_req.w.strb[3:0] != 4'h0) ? axil_req.w.data[31:0]
                                                             : axil_req.w.data[63:32];
   assign s_axil_wstrb       = axil_req.w.strb[3:0] | axil_req.w.strb[7:4];

   assign axil_resp.b_valid  = s_axil_bvalid;
   assign s_axil_bready      = axil_req.b_ready;
   assign axil_resp.b.resp   = s_axil_bresp;

   assign s_axil_arvalid     = axil_req.ar_valid;
   assign axil_resp.ar_ready = s_axil_arready;
   assign s_axil_araddr      = {25'h0, axil_req.ar.addr[6:0]};
   assign s_axil_arprot      = axil_req.ar.prot;

   assign axil_resp.r_valid  = s_axil_rvalid;
   assign s_axil_rready      = axil_req.r_ready;
   assign axil_resp.r.resp   = s_axil_rresp;

   assign axil_resp.r.data   = {s_axil_rdata, s_axil_rdata};

   // =========================================================================
   // REGISTER FILE
   // =========================================================================

   npu_wrapper_regs i_npu_wrapper_regs (

                                        .clk             ( clk_i          ),
                                        .rst             ( !rst_ni        ),

                                        .s_axil_awready  ( s_axil_awready ),
                                        .s_axil_awvalid  ( s_axil_awvalid ),
                                        .s_axil_awaddr   ( s_axil_awaddr[6:0] ),
                                        .s_axil_awprot   ( s_axil_awprot  ),

                                        .s_axil_wready   ( s_axil_wready  ),
                                        .s_axil_wvalid   ( s_axil_wvalid  ),
                                        .s_axil_wdata    ( s_axil_wdata   ),
                                        .s_axil_wstrb    ( s_axil_wstrb   ),

                                        .s_axil_bready   ( s_axil_bready  ),
                                        .s_axil_bvalid   ( s_axil_bvalid  ),
                                        .s_axil_bresp    ( s_axil_bresp   ),

                                        .s_axil_arready  ( s_axil_arready ),
                                        .s_axil_arvalid  ( s_axil_arvalid ),
                                        .s_axil_araddr   ( s_axil_araddr[6:0] ),
                                        .s_axil_arprot   ( s_axil_arprot  ),

                                        .s_axil_rready   ( s_axil_rready  ),
                                        .s_axil_rvalid   ( s_axil_rvalid  ),
                                        .s_axil_rdata    ( s_axil_rdata   ),
                                        .s_axil_rresp    ( s_axil_rresp   ),

                                        .hwif_in         ( regs_hwif_in   ),
                                        .hwif_out        ( regs_hwif_out  )
                                        );

`ifdef DEBUG_PRINT
   // =========================================================================
   // DEBUG PRINTS
   // =========================================================================
   integer  ar_count;
   integer  r_count;
   always @(posedge clk_i) begin

      if (rdma_valid)
        $display("[%0t] RDMA_VALID_PULSE", $time);

      if (wdma_valid)
        $display("[%0t] WDMA_VALID_PULSE", $time);

      if (wdma_status_valid)
        $display("[%0t] [WDMA_DONE] len=%0d err=%0h", $time,
                 wdma_status_len, wdma_status_error);

      if (mst_req_o.aw_valid && mst_resp_i.aw_ready)
        $display("[%0t] AW HANDSHAKE addr=%h len=%0d", $time,
                 mst_req_o.aw.addr, mst_req_o.aw.len);

      if (mst_resp_i.r_valid) begin
         $display("[%0t] RVALID=%0d RREADY=%0d RLAST=%0d DATA=%h",
                  $time,
                  mst_resp_i.r_valid,
                  mst_req_o.r_ready,
                  mst_resp_i.r.last,
                  mst_resp_i.r.data);
      end

      if (mst_req_o.ar_valid && mst_resp_i.ar_ready) begin
         $display("[%0t] AR HANDSHAKE addr=%h len=%0d id=%0d",
                  $time,
                  mst_req_o.ar.addr,
                  mst_req_o.ar.len,
                  mst_req_o.ar.id);
      end

      if (npu_core_valid && npu_core_ready) begin
	 $display("[%0t] AXIS RX in=%h out=%h last=%0d", $time,
		  npu_core_data, npu_out_data, npu_core_last);
      end

      if (mst_req_o.ar_valid && mst_resp_i.ar_ready)
        ar_count <= ar_count + 1;

      if (mst_resp_i.r_valid && mst_req_o.r_ready)
        r_count <= r_count + 1;
   end

   // 2. Add this block to monitor SUCCESS (Data Plane)
   always @(posedge clk_i) begin
      // We look for valid data, ready from downstream, and the TLAST pulse
      if (npu_core_valid && npu_core_ready && npu_core_last_raw) begin
         $display("[%0t] [RDMA_OK] Transfer complete (Data received)", $time);
      end
   end
`endif //  DEBUG_PRINT

`ifndef SYNTHESIS
   // =========================================================================
   // DEBUG STATUS MONITOR (simulation only)
   // =========================================================================

   // 1. Keep this block to monitor ERRORS (Control Plane)
   initial begin
      forever @(posedge clk_i) begin
         if (rdma_status_valid) begin
            if (rdma_status_error != 4'h0) begin
               $display("[%0t] [RDMA_ERROR] err=%0h", $time, rdma_status_error);
            end
         end
         if (wdma_status_valid) begin
            if (wdma_status_error != 4'h0) begin
               $display("[%0t] [WDMA_ERROR] err=%0h", $time, wdma_status_error);
            end
         end
         if (x_status_valid) begin
            if (x_status_error != 4'h0) begin
               $display("[%0t] [RDMA_X_ERROR] err=%0h", $time, x_status_error);
            end
         end
      end
   end
`endif

endmodule
