// =========================================================================
// OVERLAY of Edge-MPSoC modules/soc_top/soc.sv @ 3e6960a
// (bnn-accelerator: replaces the original in the file list; see
// scripts/overlay.txt and scripts/check_overlay.sh)
// Changes for the BNN accelerator:
//   - 6 x 5 crossbar: master 5 = second NPU read DMA (inputs), target 4 =
//     input SRAM (32 KiB at 0x1020_0000, only the NPU input DMA, the CPUs,
//     the BFM and the SPI bridge reach it)
//   - Data SRAM 2 MiB (weights of a network), Exec SRAM 64 KiB
//   - NpuCore = "BNN" (bnn_accel, parameters BnnM, BnnN) or "STUB"
//   - SRAM init files as parameters (default: none)
//   - NPU DMA port (1) reaches the Data SRAM and the input SRAM
// =========================================================================
// Module: soc.sv
// Description:
// Version with ZERO REGISTERING / PURE COMBINATIONAL FEEDTHROUGH
// and an exhaustive Human-Readable Interconnect Diagnostic Engine.
// UPDATED: 5x4 Crossbar to integrate SPI Slave Autonomous Bus Master
// =========================================================================

`include "axi_typedefs.svh"

module soc #(
	     parameter int unsigned SocAddrWidth = 32,
	     parameter int unsigned SocDataWidth = 64,
	     parameter int unsigned SocIdWidth = 4,
	     // accelerator in the NPU wrapper: "BNN" (bnn_accel) or "STUB" (+1)
	     parameter string       NpuCore      = "BNN",
	     parameter int unsigned BnnM         = 16,   // BNN: computing units
	     parameter int unsigned BnnN         = 128,  // BNN: XNOR gates per unit
	     // $readmemh files of the SRAMs ("": none; the testbenches load
	     // programs and data through the backdoor)
	     parameter string       ExecInitFile = "",
	     parameter string       DataInitFile = ""
	     )(
	       input logic	  clk_i,
	       input logic	  rst_ni,
	       // Note: Vivado keeps logic only if it can affect an output pin!
	       // =========================================================================
	       // EXTERNAL SPI SLAVE INTERFACE PINS
	       // =========================================================================
	       input logic	  test_mode_i,
	       input logic	  spi_sclk_i,
	       input logic	  spi_cs_i,
	       output logic [1:0] spi_mode_o,
	       input logic	  spi_sdi0_i,
	       input logic	  spi_sdi1_i,
	       input logic	  spi_sdi2_i,
	       input logic	  spi_sdi3_i,
	       output logic	  spi_sdo0_o,
	       output logic	  spi_sdo1_o,
	       output logic	  spi_sdo2_o,
	       output logic	  spi_sdo3_o
`ifdef SYNTHESIS
	       ,output logic cpu_trap_o // FPGA only: PicoRV32 trap -> pin/LED
`endif
	       );

   // =========================================================================
   // 1. INTERCONNECT STRUCTURE ARRAYS (Expanded to 5 Requesting Masters)
   // =========================================================================

   // requesting masters (crossbar slave ports) and targets (master ports)
   localparam int unsigned NSLV = 6;
   localparam int unsigned NMST = 5;

   slv_req_t  [NSLV-1:0] slv_reqs;
   slv_resp_t [NSLV-1:0] slv_resps;

   mst_req_t  [NMST-1:0] mst_reqs;
   mst_resp_t [NMST-1:0] mst_resps;

   // =========================================================================
   // 2. CPU BFM & SPI BRIDGE STRUCT WIRES
   // =========================================================================

   slv_req_t  bfm_req;
   slv_resp_t bfm_resp;

   assign slv_reqs[0] = bfm_req;
   assign bfm_resp    = slv_resps[0];

   slv_req_t  spi_req;
   slv_resp_t spi_resp;

   // Connect SPI to the bus
   assign slv_reqs[4] = spi_req;
   assign spi_resp    = slv_resps[4];

   // axi_spi_slave drives every spi_req field except ATOP (no atomics).
   // (The old "assign spi_req = '0;" drove the same wires a second time.)
   assign spi_req.aw.atop = '0;
   

   // =========================================================================
   // 3. UNREGISTERED COMBINATIONAL XBAR INPUT STAGE
   // =========================================================================

   // Crossbar Input Request signals (5 Requesting Master Ports)
   slv_req_t  [NSLV-1:0] xbar_slv_reqs_q;

   // Responses from xbar (requesting master ports)
   slv_resp_t [NSLV-1:0] xbar_slv_resps;

   // Master side (target ports)
   mst_req_t  [NMST-1:0] xbar_mst_reqs;
   mst_resp_t [NMST-1:0] xbar_mst_resps;

   // -------------------------------------------------------------------------
   // DIRECT COMBINATIONAL CONNECTIONS (No registers used)
   //   slave ports: 0 CPU_L (BFM), 1 NPU, 2 Data Sampler, 3 CPU_S (PicoRV32),
   //                4 SPI slave bridge, 5 NPU input DMA
   // -------------------------------------------------------------------------
   assign xbar_slv_reqs_q = slv_reqs;
   assign slv_resps       = xbar_slv_resps;

   // =========================================================================
   // 4. MASTER PORT CONNECTIONS
   //   targets: 0 Exec SRAM, 1 NPU config, 2 Sampler config, 3 Data SRAM,
   //            4 Input SRAM
   // =========================================================================

   assign mst_reqs       = xbar_mst_reqs;
   assign xbar_mst_resps = mst_resps;

   // =========================================================================
   // 5. ISOLATED TARGET WIRES
   // =========================================================================

   mst_req_t  ram_exec_isolated_req;
   mst_resp_t ram_exec_isolated_resp;

   mst_req_t  npu_config_isolated_req;
   mst_resp_t npu_config_isolated_resp;

   mst_req_t  ds_config_isolated_req;
   mst_resp_t ds_config_isolated_resp;

   mst_req_t  ram_data_isolated_req;
   mst_resp_t ram_data_isolated_resp;

   // Target 0: Executable RAM (PicoRV32 Executable Only)
   assign ram_exec_isolated_req = mst_reqs[0];
   assign mst_resps[0]          = ram_exec_isolated_resp;

   // Target 1: NPU Config
   assign npu_config_isolated_req = mst_reqs[1];
   assign mst_resps[1]            = npu_config_isolated_resp;

   // Target 2: Data Sampler Config
   assign ds_config_isolated_req = mst_reqs[2];
   assign mst_resps[2]           = ds_config_isolated_resp;

   // Target 3: Data RAM (For DMAs / Shared Data Storage)
   assign ram_data_isolated_req = mst_reqs[3];
   assign mst_resps[3]          = ram_data_isolated_resp;

   // =========================================================================
   // 6. ADDRESS MAP
   // =========================================================================

   typedef axi_pkg::xbar_rule_32_t my_xbar_rule_t;

   // SRAM sizes: MemDepth words of 8 bytes. The address windows below have
   // exactly this size: an access behind the end gets a DECERR from the
   // crossbar instead of wrapping around to the start of the SRAM.
   //   Exec SRAM  64 KiB  at 0x0000_0000 (code; the BNN firmware also keeps
   //              its data and stacks here, away from the weight traffic)
   //   Data SRAM   2 MiB  at 0x1000_0000 (weights, firmware data, images)
   //   Input SRAM 32 KiB  at 0x1020_0000 (inputs of a BNN layer job: the
   //              input buffer of 256 chunks of up to 512 bits, plus room)
   localparam int unsigned ExecMemDepth  = 8192;
   localparam int unsigned DataMemDepth  = 262144;
   localparam int unsigned InputMemDepth = 4096;
   localparam logic [31:0] ExecMemBytes  = ExecMemDepth * 8;
   localparam logic [31:0] DataMemBytes  = DataMemDepth * 8;
   localparam logic [31:0] InputMemBytes = InputMemDepth * 8;
   localparam logic [31:0] InputMemBase  = 32'h1020_0000;

   localparam			  my_xbar_rule_t [NMST-1:0] xbar_addr_map = '{
									 '{
									   idx:        32'd4, // Input SRAM (BNN inputs)
									   start_addr: InputMemBase,
									   end_addr:   InputMemBase + InputMemBytes - 1
									   },
									 '{
									   idx:        32'd3, // Data/DMA SRAM
									   start_addr: 32'h10000000,
									   end_addr:   32'h10000000 + DataMemBytes - 1 // 2 MiB Data SRAM
									   },
									 '{
									   idx:        32'd2, // Data Sampler Config (Peripheral MMIO)
									   start_addr: 32'h40010000,
									   end_addr:   32'h4001FFFF
									   },
									 '{
									   idx:        32'd1, // NPU Config (Peripheral MMIO)
									   start_addr: 32'h40000000,
									   end_addr:   32'h4000FFFF
									   },
									 '{
									   idx:        32'd0, // Executable SRAM (Boot Space)
									   start_addr: 32'h00000000,
									   end_addr:   ExecMemBytes - 1 // 64 KiB Exec SRAM
									   }
									 };

   // =========================================================================
   // 7. CPU BFM & PICO INSTANTIATION
   // =========================================================================

`ifdef SYNTHESIS
   // BFM is a simulation model (tasks, delays) -> no master on port 0 for synthesis
   assign bfm_req = '0;
`else
   cpu_bfm i_cpu_bfm (
		      .clk_i          ( clk_i ),
		      .rst_ni         ( rst_ni ),
		      .ext_mst_req_o  ( bfm_req ),
		      .ext_mst_resp_i ( bfm_resp )
		      );
`endif

   // interrupts of the peripherals: irq[3] NPU job done, irq[4] data
   // sampler done (irq[2:0] are internal to PicoRV32)
   logic	  npu_irq, ds_irq;
   logic [31:0]	  cpu_irq;
   assign cpu_irq = {27'b0, ds_irq, npu_irq, 3'b0};

   cpu_picorv32_axi #(
		      .axi_req_t       ( slv_req_t ),
		      .axi_resp_t      ( slv_resp_t ),
		      .axi_lite_req_t  ( axi_lite_req_t ),
		      .axi_lite_resp_t ( axi_lite_resp_t ),
		      .AxiDataWidth    ( SocDataWidth )
		      ) i_cpu_picorv32 (
					.clk        ( clk_i ),
					.resetn     ( rst_ni ),
`ifdef SYNTHESIS
					.cpu_trap   ( cpu_trap_o ),
`else
					.cpu_trap   (),
`endif
					.irq_i      ( cpu_irq ),
					.axi_req_o  ( slv_reqs[3] ),
					.axi_resp_i ( slv_resps[3] )
					//.axi_req_o  ( ),
					//.axi_resp_i ( )
					);

   // =========================================================================
   // 8. XBAR CONFIG (6 x 5 Interconnect)
   // =========================================================================

   localparam			  axi_pkg::xbar_cfg_t XbarCfg = '{
								  NoSlvPorts:         NSLV,  // 6 requesting masters
								  NoMstPorts:         NMST,  // 5 targets
								  MaxMstTrans:        32'd8,
								  MaxSlvTrans:        32'd8,
								  FallThrough:        1'b0,
								  // Address channels cut on both sides; all channels
								  // cut at the 4 target ports (one register stage in
								  // front of each target): no combinational path from
								  // a master through the crossbar into a target.
								  // Latency: reads +1, writes +2 cycles; throughput same.
								  LatencyMode:        axi_pkg::CUT_ALL_AX | axi_pkg::CUT_MST_PORTS,
								  AxiIdWidthSlvPorts: 4,     // Matches TB_ID_W_SLV from axi_typedefs.svh
								  AxiIdUsedSlvPorts:  4,
								  AxiAddrWidth:       32,    // Matches TB_ADDR_W
								  AxiDataWidth:       64,    // Matches TB_DATA_W
								  NoAddrRules:        NMST,
								  UniqueIds:          1'b0,
								  PipelineStages:     0
								  };

   // Rows = Requesting Masters (6), Columns = Targets (5)
   //   -> [Target 4, Target 3, Target 2, Target 1, Target 0]
   // The DMAs only move data to/from the data memories, so they are connected
   // to those targets only (fewer crossbar paths). An access to another
   // target gets a decode error (DECERR) from the crossbar.
   localparam bit [NSLV-1:0][NMST-1:0] XbarConnectivity = '{
						       '{1'b1, 1'b0, 1'b0, 1'b0, 1'b0}, // Port 5: NPU input DMA: Input RAM only
						       '{1'b1, 1'b1, 1'b1, 1'b1, 1'b1}, // Port 4: SPI Slave Bridge sees all targets
						       '{1'b1, 1'b1, 1'b1, 1'b1, 1'b1}, // Port 3: CPU_S (PicoRV32)
						       '{1'b0, 1'b1, 1'b0, 1'b0, 1'b0}, // Port 2: Data Sampler (DMA): Data RAM only
						       '{1'b1, 1'b1, 1'b0, 1'b0, 1'b0}, // Port 1: NPU (weight and write DMA): Data RAM, Input RAM
						       '{1'b1, 1'b1, 1'b1, 1'b1, 1'b1}  // Port 0: CPU_L (BFM)
						       };

   // =========================================================================
   // 9. AXI XBAR
   // =========================================================================

   axi_xbar #(
	      .Cfg            ( XbarCfg ),
	      .slv_req_t      ( slv_req_t ),
	      .slv_resp_t     ( slv_resp_t ),
	      .mst_req_t      ( mst_req_t ),
	      .mst_resp_t     ( mst_resp_t ),
	      .slv_aw_chan_t  ( slv_aw_chan_t ),
	      .mst_aw_chan_t  ( mst_aw_chan_t ),
	      .w_chan_t       ( slv_w_chan_t ),
	      .slv_b_chan_t   ( slv_b_chan_t ),
	      .mst_b_chan_t   ( mst_b_chan_t ),
	      .slv_ar_chan_t  ( slv_ar_chan_t ),
	      .mst_ar_chan_t  ( mst_ar_chan_t ),
	      .slv_r_chan_t   ( slv_r_chan_t ),
	      .mst_r_chan_t   ( mst_r_chan_t ),
	      .rule_t         ( my_xbar_rule_t ),
	      .Connectivity   ( XbarConnectivity )
	      ) i_xbar (
			.clk_i                 ( clk_i ),
			.rst_ni                ( rst_ni ),
			.test_i                ( 1'b0 ),

			.slv_ports_req_i       ( xbar_slv_reqs_q ),
			.slv_ports_resp_o      ( xbar_slv_resps ),

			.mst_ports_req_o       ( xbar_mst_reqs ),
			.mst_ports_resp_i      ( xbar_mst_resps ),

			.addr_map_i            ( xbar_addr_map ),

			.en_default_mst_port_i ( '0 ),
			.default_mst_port_i    ( '0 )
			);

   // =========================================================================
   // 10. TARGETS & PERIPHERALS
   // =========================================================================

   slv_req_t  npu_x_req;    // NPU input DMA (second read DMA of the wrapper)
   slv_resp_t npu_x_resp;

   // Target 0: Executable SRAM Module
   axi_ram_module #(
		    .AddrWidth ( SocAddrWidth ),
		    .DataWidth ( SocDataWidth ),
		    .IdWidth   ( 8 ),
		    .MemDepth  ( ExecMemDepth ),
		    .InitFile  ( ExecInitFile ),
		    .axi_req_t ( mst_req_t ),
		    .axi_resp_t( mst_resp_t )
		    ) i_ram_exec_slave_0 (
					  .clk_i      ( clk_i ),
					  .rst_ni     ( rst_ni ),
					  .axi_req_i  ( ram_exec_isolated_req ),
					  .axi_resp_o ( ram_exec_isolated_resp ),
					  .busy_o     ( )
					  );

   // NPU input DMA: crossbar slave port 5
   assign slv_reqs[5] = npu_x_req;
   assign npu_x_resp  = slv_resps[5];

   // Target 1: NPU Co-processor Configuration Port
   npu_wrapper #(
		 .NumMasters      ( 1 ),
		 .NpuCore         ( NpuCore ),
		 .BnnM            ( BnnM ),
		 .BnnN            ( BnnN ),
		 .axi_cfg_req_t   ( mst_req_t ),
		 .axi_cfg_resp_t  ( mst_resp_t ),
		 .axi_data_req_t  ( slv_req_t ),
		 .axi_data_resp_t ( slv_resp_t )
		 ) i_npu_top (
			      .clk_i      ( clk_i ),
			      .rst_ni     ( rst_ni ),

			      .slv_req_i  ( npu_config_isolated_req ),
			      .slv_resp_o ( npu_config_isolated_resp ),

			      .mst_req_o  ( slv_reqs[1] ),
			      .mst_resp_i ( slv_resps[1] ),

			      .mst2_req_o  ( npu_x_req  ),
			      .mst2_resp_i ( npu_x_resp ),

			      .irq_o      ( npu_irq )
			      );

   // Target 2: Data Sampler Module Configuration Port
   data_sampler #(
		  .NumMasters      ( 1 ),
		  .axi_cfg_req_t   ( mst_req_t ),
		  .axi_cfg_resp_t  ( mst_resp_t ),
		  .axi_data_req_t  ( slv_req_t ),
		  .axi_data_resp_t ( slv_resp_t )
		  ) i_data_sampler (
				    .clk_i      ( clk_i ),
				    .rst_ni     ( rst_ni ),

				    .slv_req_i  ( ds_config_isolated_req ),
				    .slv_resp_o ( ds_config_isolated_resp ),

				    .mst_req_o  ( slv_reqs[2] ),
				    .mst_resp_i ( slv_resps[2] ),

				    .irq_o      ( ds_irq )
				    );

   // Target 3: Data/DMA SRAM Module
   axi_ram_module #(
		    .AddrWidth ( SocAddrWidth ),
		    .DataWidth ( SocDataWidth ),
		    .IdWidth   ( 8 ),
		    .MemDepth  ( DataMemDepth ),
		    .InitFile  ( DataInitFile ),
		    .axi_req_t ( mst_req_t ),
		    .axi_resp_t( mst_resp_t )
		    ) i_ram_data_slave_3 (
					  .clk_i      ( clk_i ),
					  .rst_ni     ( rst_ni ),
					  .axi_req_i  ( ram_data_isolated_req ),
					  .axi_resp_o ( ram_data_isolated_resp ),
					  .busy_o     ( )
					  );

   // Target 4: Input SRAM (inputs of a BNN layer job, read by the NPU input DMA)
   axi_ram_module #(
		    .AddrWidth ( SocAddrWidth ),
		    .DataWidth ( SocDataWidth ),
		    .IdWidth   ( 8 ),
		    .MemDepth  ( InputMemDepth ),
		    .InitFile  ( "" ),
		    .axi_req_t ( mst_req_t ),
		    .axi_resp_t( mst_resp_t )
		    ) i_ram_input_slave_4 (
					   .clk_i      ( clk_i ),
					   .rst_ni     ( rst_ni ),
					   .axi_req_i  ( mst_reqs[4] ),
					   .axi_resp_o ( mst_resps[4] ),
					   .busy_o     ( )
					   );

   // =========================================================================
   // 11. SPI SLAVE TO AXI MASTER BRIDGE INSTANTIATION
   // =========================================================================

   axi_spi_slave #(
		   .AXI_ADDR_WIDTH ( SocAddrWidth ), // 32
		   .AXI_DATA_WIDTH ( SocDataWidth ), // 64
		   .AXI_USER_WIDTH ( 1 ),            // TB_USER_W
		   .AXI_ID_WIDTH   ( SocIdWidth ),   // 4 (TB_ID_W_SLV)
		   .DUMMY_CYCLES   ( 32 )
		   ) u_axi_spi_slave (
				      .test_mode           ( test_mode_i ),
				      .spi_sclk            ( spi_sclk_i ),
				      .spi_cs              ( spi_cs_i ),
				      .spi_mode            ( spi_mode_o ),
				      .spi_sdi0            ( spi_sdi0_i ),
				      .spi_sdi1            ( spi_sdi1_i ),
				      .spi_sdi2            ( spi_sdi2_i ),
				      .spi_sdi3            ( spi_sdi3_i ),
				      .spi_sdo0            ( spi_sdo0_o ),
				      .spi_sdo1            ( spi_sdo1_o ),
				      .spi_sdo2            ( spi_sdo2_o ),
				      .spi_sdo3            ( spi_sdo3_o ),

				      // AXI4 Clock & Reset
				      .axi_aclk            ( clk_i ),
				      .axi_aresetn         ( rst_ni ),

				      // WRITE ADDRESS CHANNEL
				      .axi_master_aw_valid ( spi_req.aw_valid ),
				      .axi_master_aw_addr  ( spi_req.aw.addr ),
				      .axi_master_aw_prot  ( spi_req.aw.prot ),
				      .axi_master_aw_region( spi_req.aw.region ),
				      .axi_master_aw_len   ( spi_req.aw.len ),
				      .axi_master_aw_size  ( spi_req.aw.size ),
				      .axi_master_aw_burst ( spi_req.aw.burst ),
				      .axi_master_aw_lock  ( spi_req.aw.lock ),
				      .axi_master_aw_cache ( spi_req.aw.cache ),
				      .axi_master_aw_qos   ( spi_req.aw.qos ),
				      .axi_master_aw_id    ( spi_req.aw.id ),
				      .axi_master_aw_user  ( spi_req.aw.user ),
				      .axi_master_aw_ready ( spi_resp.aw_ready ),

				      // READ ADDRESS CHANNEL
				      .axi_master_ar_valid ( spi_req.ar_valid ),
				      .axi_master_ar_addr  ( spi_req.ar.addr ),
				      .axi_master_ar_prot  ( spi_req.ar.prot ),
				      .axi_master_ar_region( spi_req.ar.region ),
				      .axi_master_ar_len   ( spi_req.ar.len ),
				      .axi_master_ar_size  ( spi_req.ar.size ),
				      .axi_master_ar_burst ( spi_req.ar.burst ),
				      .axi_master_ar_lock  ( spi_req.ar.lock ),
				      .axi_master_ar_cache ( spi_req.ar.cache ),
				      .axi_master_ar_qos   ( spi_req.ar.qos ),
				      .axi_master_ar_id    ( spi_req.ar.id ),
				      .axi_master_ar_user  ( spi_req.ar.user ),
				      .axi_master_ar_ready ( spi_resp.ar_ready ),

				      // WRITE DATA CHANNEL
				      .axi_master_w_valid  ( spi_req.w_valid ),
				      .axi_master_w_data   ( spi_req.w.data ),
				      .axi_master_w_strb   ( spi_req.w.strb ),
				      .axi_master_w_user   ( spi_req.w.user ),
				      .axi_master_w_last   ( spi_req.w.last ),
				      .axi_master_w_ready  ( spi_resp.w_ready ),

				      // READ DATA CHANNEL
				      .axi_master_r_valid  ( spi_resp.r_valid ),
				      .axi_master_r_data   ( spi_resp.r.data ),
				      .axi_master_r_resp   ( spi_resp.r.resp ),
				      .axi_master_r_last   ( spi_resp.r.last ),
				      .axi_master_r_id     ( spi_resp.r.id ),
				      .axi_master_r_user   ( spi_resp.r.user ),
				      .axi_master_r_ready  ( spi_req.r_ready ),

				      // WRITE RESPONSE CHANNEL
				      .axi_master_b_valid  ( spi_resp.b_valid ),
				      .axi_master_b_resp   ( spi_resp.b.resp ),
				      .axi_master_b_id     ( spi_resp.b.id ),
				      .axi_master_b_user   ( spi_resp.b.user ),
				      .axi_master_b_ready  ( spi_req.b_ready )
				      );

   // ============================================================================
   // SIMULATION-ONLY DEBUG TRACKER & PROTOCOL CHECKER
   // ============================================================================
`ifdef DEBUG_PRINT // turns tracking on/off
 `ifndef SYNTHESIS
   
   initial begin
      $display("\n[SOC_Interconnect_Engine] Ordered Tracking & Protocol Compliance Active.");
   end

   // ----------------------------------------------------------------------------
   // PREVIOUS-CYCLE COPIES for the protocol checks below. They replace $past():
   // inside a for loop with a variable index, Verilator returned wrong values
   // for it (false "AW_ADDR changed payload" errors).
   // ----------------------------------------------------------------------------
   slv_req_t  [NSLV-1:0] slv_reqs_past;
   slv_resp_t [NSLV-1:0] slv_resps_past;
   mst_req_t  [NMST-1:0] mst_reqs_past;
   mst_resp_t [NMST-1:0] mst_resps_past;

   always @(posedge clk_i) begin
      slv_reqs_past  <= xbar_slv_reqs_q;
      slv_resps_past <= xbar_slv_resps;
      mst_reqs_past  <= xbar_mst_reqs;
      mst_resps_past <= xbar_mst_resps;
   end

   // ----------------------------------------------------------------------------
   // PHASE 1: AXI PROTOCOL COMPLIANCE CHECKS
   // ----------------------------------------------------------------------------
   always @(posedge clk_i) begin
      if (!rst_ni) begin
	 for (int i = 0; i < NSLV; i++) begin
	    if (xbar_slv_reqs_q[i].aw_valid || xbar_slv_reqs_q[i].ar_valid || xbar_slv_reqs_q[i].w_valid) begin
               $error("[AXI PROTOCOL VIOLATION] Slave Port %0d asserted VALID signals during active reset!", i);
	    end
	 end
	 for (int i = 0; i < NMST; i++) begin
	    if (xbar_mst_reqs[i].aw_valid || xbar_mst_reqs[i].ar_valid || xbar_mst_reqs[i].w_valid) begin
               $error("[AXI PROTOCOL VIOLATION] XBAR Master Port %0d asserted VALID signals during active reset!", i);
	    end
	 end
      end

      if (rst_ni && $time > 10000) begin
	 for (int s = 0; s < NSLV; s++) begin
	    if (slv_reqs_past[s].aw_valid && !slv_resps_past[s].aw_ready) begin
               if (!xbar_slv_reqs_q[s].aw_valid)
		 $error("[AXI PROTOCOL VIOLATION] Slave Port %0d: AW_VALID dropped before AW_READY handshake!", s);
               if (xbar_slv_reqs_q[s].aw.addr != slv_reqs_past[s].aw.addr)
		 $error("[AXI PROTOCOL VIOLATION] Slave Port %0d: AW_ADDR changed payload while waiting for AW_READY!", s);
	    end
	    if (slv_reqs_past[s].ar_valid && !slv_resps_past[s].ar_ready) begin
               if (!xbar_slv_reqs_q[s].ar_valid)
		 $error("[AXI PROTOCOL VIOLATION] Slave Port %0d: AR_VALID dropped before AR_READY handshake!", s);
               if (xbar_slv_reqs_q[s].ar.addr != slv_reqs_past[s].ar.addr)
		 $error("[AXI PROTOCOL VIOLATION] Slave Port %0d: AR_ADDR changed payload while waiting for AR_READY!", s);
	    end
	    if (slv_reqs_past[s].w_valid && !slv_resps_past[s].w_ready) begin
               if (!xbar_slv_reqs_q[s].w_valid)
		 $error("[AXI PROTOCOL VIOLATION] Slave Port %0d: W_VALID dropped before W_READY handshake!", s);
               if (xbar_slv_reqs_q[s].w.data != slv_reqs_past[s].w.data)
		 $error("[AXI PROTOCOL VIOLATION] Slave Port %0d: W_DATA mutated while waiting for W_READY!", s);
	    end
	 end

	 for (int m = 0; m < NMST; m++) begin
	    if (mst_resps_past[m].r_valid && !mst_reqs_past[m].r_ready) begin
               if (!xbar_mst_resps[m].r_valid)
		 $error("[AXI PROTOCOL VIOLATION] Master Port %0d: R_VALID dropped before R_READY handshake!", m);
               if (xbar_mst_resps[m].r.data != mst_resps_past[m].r.data)
		 $error("[AXI PROTOCOL VIOLATION] Master Port %0d: R_DATA mutated while waiting for R_READY!", m);
	    end
	 end
      end
   end

   // ----------------------------------------------------------------------------
   // PHASE 2: TRAFFIC LOGGING - INBOUND
   // ----------------------------------------------------------------------------
   always @(posedge clk_i) begin
      if (rst_ni) begin
	 for (int s = 0; s < NSLV; s++) begin
	    automatic string initiator = (s == 0) ? "CPU_L" : 
                      (s == 1) ? "NPU" : 
                      (s == 2) ? "SAMPLER" : 
                      (s == 3) ? "CPU_S" : "SPI_SLAVE";

	    if (xbar_slv_reqs_q[s].aw_valid && xbar_slv_resps[s].aw_ready) begin
               $display("\n>>> [TIME: %0t ps] [INTO XBAR] [%s WRITE] ---------- SLAVE PORT %0d: WRITE ADDRESS (AW) ----------", $time, initiator, s);
               $display("  AW_ADDR : 0x%8h", xbar_slv_reqs_q[s].aw.addr);
               $display("  AW_ID   : 0x%1h", xbar_slv_reqs_q[s].aw.id);
	    end
	    if (xbar_slv_reqs_q[s].w_valid && xbar_slv_resps[s].w_ready) begin
               $display("\n>>> [TIME: %0t ps] [INTO XBAR] [%s WRITE] ---------- SLAVE PORT %0d: WRITE DATA (W) -------------", $time, initiator, s);
               $display("  W_DATA  : 0x%16h", xbar_slv_reqs_q[s].w.data);
               $display("  W_LAST  : %1b", xbar_slv_reqs_q[s].w.last);
	    end
	    if (xbar_slv_reqs_q[s].ar_valid && xbar_slv_resps[s].ar_ready) begin
               $display("\n>>> [TIME: %0t ps] [INTO XBAR] [%s READ] ----------- SLAVE PORT %0d: READ ADDRESS (AR) -----------", $time, initiator, s);
               $display("  AR_ADDR : 0x%8h", xbar_slv_reqs_q[s].ar.addr);
               $display("  AR_ID   : 0x%1h", xbar_slv_reqs_q[s].ar.id);
	    end
	 end

	 for (int m = 0; m < NMST; m++) begin
	    if (xbar_mst_resps[m].b_valid && xbar_mst_reqs[m].b_ready) begin
               $display("\n>>> [TIME: %0t ps] [INTO XBAR] [TYPE: WRITE] ---------- MASTER PORT %0d (%s): WRITE RESPONSE (B) --", $time, m, (m == 0) ? "RAM_EXEC" : (m == 1) ? "NPU" : (m == 2) ? "SAMPLER" : "RAM_DATA");
               $display("  B_ID    : 0x%1h", xbar_mst_resps[m].b.id);
               $display("  B_RESP  : 2'b%2b", xbar_mst_resps[m].b.resp);
	    end
	    if (xbar_mst_resps[m].r_valid && xbar_mst_reqs[m].r_ready) begin
               $display("\n>>> [TIME: %0t ps] [INTO XBAR] [TYPE: READ] ----------- MASTER PORT %0d (%s): READ DATA (R) -------", $time, m, (m == 0) ? "RAM_EXEC" : (m == 1) ? "NPU" : (m == 2) ? "SAMPLER" : "RAM_DATA");
               $display("  R_DATA  : 0x%16h", xbar_mst_resps[m].r.data);
               $display("  R_ID    : 0x%1h", xbar_mst_resps[m].r.id);
               $display("  R_LAST  : %1b", xbar_mst_resps[m].r.last);
	    end
	 end
      end
   end

   // ----------------------------------------------------------------------------
   // PHASE 3: TRAFFIC LOGGING - OUTBOUND
   // ----------------------------------------------------------------------------
   always @(posedge clk_i) begin
      if (rst_ni) begin
	 for (int m = 0; m < NMST; m++) begin
	    if (xbar_mst_reqs[m].aw_valid && xbar_mst_resps[m].aw_ready) begin
               $display("\n<<< [TIME: %0t ps] [OUT OF XBAR] [TYPE: WRITE] --------- MASTER PORT %0d (%s): WRITE ADDRESS (AW) -", $time, m, (m == 0) ? "RAM_EXEC" : (m == 1) ? "NPU" : (m == 2) ? "SAMPLER" : "RAM_DATA");
               $display("  AW_ADDR : 0x%8h", xbar_mst_reqs[m].aw.addr);
               $display("  AW_ID   : 0x%1h", xbar_mst_reqs[m].aw.id);
	    end
	    if (xbar_mst_reqs[m].w_valid && xbar_mst_resps[m].w_ready) begin
               $display("\n<<< [TIME: %0t ps] [OUT OF XBAR] [TYPE: WRITE] --------- MASTER PORT %0d (%s): WRITE DATA (W) ------", $time, m, (m == 0) ? "RAM_EXEC" : (m == 1) ? "NPU" : (m == 2) ? "SAMPLER" : "RAM_DATA");
               $display("  W_DATA  : 0x%16h", xbar_mst_reqs[m].w.data);
               $display("  W_LAST  : %1b", xbar_mst_reqs[m].w.last);
	    end
	    if (xbar_mst_reqs[m].ar_valid && xbar_mst_resps[m].ar_ready) begin
               $display("\n<<< [TIME: %0t ps] [OUT OF XBAR] [TYPE: READ] ---------- MASTER PORT %0d (%s): READ ADDRESS (AR) --", $time, m, (m == 0) ? "RAM_EXEC" : (m == 1) ? "NPU" : (m == 2) ? "SAMPLER" : "RAM_DATA");
               $display("  AR_ADDR : 0x%8h", xbar_mst_reqs[m].ar.addr);
               $display("  AR_ID   : 0x%1h", xbar_mst_reqs[m].ar.id);
	    end
	 end

	 for (int s = 0; s < NSLV; s++) begin
	    automatic string initiator = (s == 0) ? "CPU_L" : 
                      (s == 1) ? "NPU" : 
                      (s == 2) ? "SAMPLER" : 
                      (s == 3) ? "CPU_S" : "SPI_SLAVE";

	    if (xbar_slv_resps[s].b_valid && xbar_slv_reqs_q[s].b_ready) begin
               $display("\n<<< [TIME: %0t ps] [OUT OF XBAR] [%s WRITE RESP] --------- SLAVE PORT %0d: WRITE RESPONSE (B) ---------", $time, initiator, s);
               $display("  B_ID    : 0x%1h", xbar_slv_resps[s].b.id);
               $display("  B_RESP  : 2'b%2b", xbar_slv_resps[s].b.resp);
	    end
	    if (xbar_slv_resps[s].r_valid && xbar_slv_reqs_q[s].r_ready) begin
               $display("\n<<< [TIME: %0t ps] [OUT OF XBAR] [%s READ RESP] ---------- SLAVE PORT %0d: READ DATA (R) ------------", $time, initiator, s);
               $display("  R_DATA  : 0x%16h", xbar_slv_resps[s].r.data);
               $display("  R_ID    : 0x%1h", xbar_slv_resps[s].r.id);
               $display("  R_LAST  : %1b", xbar_slv_resps[s].r.last);
	    end
	 end
      end
   end

   // ============================================================================
   // SIMULATION 'X' POISONING DETECTOR
   // ============================================================================
   // synopsys translate_off
   always_ff @(posedge clk_i) begin
      if (rst_ni) begin
	 if ($isunknown(ram_exec_isolated_resp.aw_ready))
	   $error("[FATAL X-DETECT] RAM_EXEC AW_READY is undefined ('X')");
	 if ($isunknown(ram_exec_isolated_resp.w_ready))
	   $error("[FATAL X-DETECT] RAM_EXEC W_READY is undefined ('X')");

	 if ($isunknown(npu_config_isolated_resp.aw_ready))
	   $error("[FATAL X-DETECT] NPU Config AW_READY is undefined ('X')");
	 if ($isunknown(npu_config_isolated_resp.w_ready))
	   $error("[FATAL X-DETECT] NPU Config W_READY is undefined ('X')");

	 if ($isunknown(ds_config_isolated_resp.aw_ready))
	   $error("[FATAL X-DETECT] Sampler Config AW_READY is undefined ('X')");
	 if ($isunknown(ds_config_isolated_resp.w_ready))
	   $error("[FATAL X-DETECT] Sampler Config W_READY is undefined ('X')");

	 if ($isunknown(ram_data_isolated_resp.aw_ready))
	   $error("[FATAL X-DETECT] RAM_DATA AW_READY is undefined ('X')");
	 if ($isunknown(ram_data_isolated_resp.w_ready))
	   $error("[FATAL X-DETECT] RAM_DATA W_READY is undefined ('X')");

	 if ($isunknown(bfm_resp.aw_ready))
	   $error("[FATAL X-DETECT] Crossbar -> CPU BFM AW_READY is undefined ('X')");
	 if ($isunknown(bfm_resp.w_ready))
	   $error("[FATAL X-DETECT] Crossbar -> CPU BFM W_READY is undefined ('X')");

	 if ($isunknown(spi_resp.aw_ready))
	   $error("[FATAL X-DETECT] Crossbar -> SPI Slave AW_READY is undefined ('X')");
	 if ($isunknown(spi_resp.w_ready))
	   $error("[FATAL X-DETECT] Crossbar -> SPI Slave W_READY is undefined ('X')");
      end
   end
   // synopsys translate_on

   // ============================================================================
   // AXI STALL TRACER
   // ============================================================================
   // synopsys translate_off
   always @(posedge clk_i) begin
      // Monitor SPI Slave (Port 4)
      if (slv_reqs[4].aw_valid && !slv_resps[4].aw_ready) begin
	 $display("[%0t] [STALL TRACE] SPI_SLAVE is driving AW_VALID=1, but Crossbar AW_READY=0", $time);
	 $display(" -> Route to RAM_EXEC : AW_VALID=%b | AW_READY=%b", mst_reqs[0].aw_valid, mst_resps[0].aw_ready);
	 $display(" -> Route to NPU      : AW_VALID=%b | AW_READY=%b", mst_reqs[1].aw_valid, mst_resps[1].aw_ready);
	 $display(" -> Route to SAMPLER  : AW_VALID=%b | AW_READY=%b", mst_reqs[2].aw_valid, mst_resps[2].aw_ready);
	 $display(" -> Route to RAM_DATA : AW_VALID=%b | AW_READY=%b", mst_reqs[3].aw_valid, mst_resps[3].aw_ready);
      end
   end
   // synopsys translate_on

 `endif //  `ifndef SYNTHESIS
`endif

endmodule
