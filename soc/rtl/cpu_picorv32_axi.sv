// ============================================================================
// OVERLAY of Edge-MPSoC modules/picorv32/cpu_picorv32_axi.sv @ 3e6960a
// (bnn-accelerator): RV32IM with cycle/instruction counters
//   ENABLE_COUNTERS = 1  rdcycle, rdinstret (cycle counts per layer)
//   ENABLE_FAST_MUL = 1  single-cycle multiplier (M extension: mul*)
//   ENABLE_DIV      = 1  divider (M extension: div*, rem*)
// The firmware is built with -march=rv32im.
// ============================================================================
// PicoRV32 (RV32I) with AXI master port.
// Interrupts (PicoRV32 IRQ scheme, custom instructions getq/setq/retirq/
// maskirq/timer, entry at PROGADDR_IRQ = 0x10):
//   irq[0]  built-in timer (timer instruction)
//   irq[1]  ECALL / EBREAK / illegal instruction
//   irq[2]  bus error (misaligned access)
//   irq[3]  NPU job done       (level, from irq_i[3])
//   irq[4]  data sampler done  (level, from irq_i[4])
// Simulation only: CPU writes to 0x2000_0000 (one character) and
// 0x2000_0004 (exit code, 0 = pass) form a console for the firmware tests.
// These addresses are not mapped (the crossbar answers DECERR, which the
// CPU ignores), so they do nothing in hardware.
// ============================================================================
module cpu_picorv32_axi #(
			  parameter		 type axi_req_t = logic, 
			  parameter		 type axi_resp_t = logic, 
			  parameter		 type axi_lite_req_t = logic, 
			  parameter		 type axi_lite_resp_t = logic, 
			  parameter int unsigned AxiDataWidth = 32
			  ) (
			     input logic  clk,
			     input logic  resetn, 
			     output logic cpu_trap,
			     input  logic [31:0] irq_i,   // irq[31:3] from peripherals (level)

			     output	  axi_req_t axi_req_o,
			     input	  axi_resp_t axi_resp_i
			     );

   // Internal wires for PicoRV32 core
   logic [31:0]				  pico_awaddr;
   logic				  pico_awvalid;
   logic				  pico_awready;
   logic [31:0]				  pico_wdata;
   logic [3:0]				  pico_wstrb;
   logic				  pico_wvalid;
   logic				  pico_wready;
   logic				  pico_bvalid;
   logic				  pico_bready;
   logic [31:0]				  pico_araddr;
   logic				  pico_arvalid;
   logic				  pico_arready;
   logic [31:0]				  pico_rdata;
   logic				  pico_rvalid;
   logic				  pico_rready;

   axi_lite_req_t                lite_req;
   axi_lite_resp_t               lite_resp;
   
   // 1. Instantiate the Bare-Metal PicoRV32 Core
   picorv32_axi #(
		  .PROGADDR_RESET(32'h0000_0000), 
		  .ENABLE_COUNTERS(1), .ENABLE_FAST_MUL(1), .ENABLE_DIV(1), .BARREL_SHIFTER(1),
		  // interrupts: timer, ECALL, bus error, NPU, data sampler
		  .ENABLE_IRQ(1), .ENABLE_IRQ_QREGS(1), .ENABLE_IRQ_TIMER(1),
		  .PROGADDR_IRQ(32'h0000_0010),
		  .MASKED_IRQ(32'hFFFF_FFE0),    // irq[31:5] not used
		  .LATCHED_IRQ(32'hFFFF_FFE7)    // irq[4:3] level-sensitive
		  ) u_pico_cpu (
				.clk             (clk),
				.resetn          (resetn),
				.trap            (cpu_trap),
				.mem_axi_awvalid (pico_awvalid), .mem_axi_awready (pico_awready), .mem_axi_awaddr  (pico_awaddr), .mem_axi_awprot  (), 
				.mem_axi_wvalid  (pico_wvalid),  .mem_axi_wready  (pico_wready),  .mem_axi_wdata   (pico_wdata),  .mem_axi_wstrb   (pico_wstrb),
				.mem_axi_bvalid  (pico_bvalid),  .mem_axi_bready  (pico_bready),
				.mem_axi_arvalid (pico_arvalid), .mem_axi_arready (pico_arready), .mem_axi_araddr  (pico_araddr), .mem_axi_arprot  (), 
				.mem_axi_rvalid  (pico_rvalid),  .mem_axi_rready  (pico_rready),  .mem_axi_rdata   (pico_rdata),
				.pcpi_valid (), .pcpi_insn (), .pcpi_rs1 (), .pcpi_rs2 (), .pcpi_wr(1'b0), .pcpi_rd(32'b0), .pcpi_wait(1'b0), .pcpi_ready(1'b0),
				.irq(irq_i), .eoi(), .trace_valid(), .trace_data()
				);

   // 2. Pack pins into PULP AXI4-Lite Structs
   always_comb begin
      lite_req = '0; 
      lite_req.aw_valid = pico_awvalid;
      lite_req.aw.addr  = pico_awaddr;
      lite_req.w_valid  = pico_wvalid;
      lite_req.w.data   = pico_wdata;
      lite_req.w.strb   = pico_wstrb;
      lite_req.b_ready  = pico_bready;
      lite_req.ar_valid = pico_arvalid;
      lite_req.ar.addr  = pico_araddr;
      lite_req.r_ready  = pico_rready;

      // WRITE PATH: Steer WDATA and WSTRB based on address bit 2
      if (AxiDataWidth == 64) begin
	 if (pico_awaddr[2]) begin
            lite_req.w.data = {pico_wdata, 32'b0};
            lite_req.w.strb = {pico_wstrb, 4'b0};
	 end else begin
            lite_req.w.data = {32'b0, pico_wdata};
            lite_req.w.strb = {4'b0, pico_wstrb};
	 end
      end else begin
	 lite_req.w.data = pico_wdata;
	 lite_req.w.strb = pico_wstrb;
      end
   end

   assign pico_awready = lite_resp.aw_ready;
   assign pico_wready  = lite_resp.w_ready;
   assign pico_bvalid  = lite_resp.b_valid;
   assign pico_arready = lite_resp.ar_ready;
   assign pico_rvalid  = lite_resp.r_valid;
   
   // READ PATH: Multiplex RDATA based on address bit 2
   always_comb begin
      if (AxiDataWidth == 64) begin
         if (pico_araddr[2]) begin
            pico_rdata = lite_resp.r.data[63:32];
         end else begin
            pico_rdata = lite_resp.r.data[31:0];
         end
      end else begin
         pico_rdata = lite_resp.r.data;
      end
   end

   // 3. Protocol Converter
   axi_lite_to_axi #(
		     .AxiDataWidth   ( AxiDataWidth ),
		     .req_lite_t     ( axi_lite_req_t ),
		     .resp_lite_t    ( axi_lite_resp_t ),
		     .axi_req_t      ( axi_req_t ),
		     .axi_resp_t     ( axi_resp_t )
		     ) i_pulp_protocol_converter (
						  .slv_req_lite_i  ( lite_req ),
						  .slv_resp_lite_o ( lite_resp ),
						  // Tie off Cache signals to 0 (Non-cacheable)
						  .slv_aw_cache_i  ( 4'b0000 ),
						  .slv_ar_cache_i  ( 4'b0000 ),
						  .mst_req_o       ( axi_req_o ),
						  .mst_resp_i      ( axi_resp_i )
						  );

`ifndef SYNTHESIS
   // =========================================================================
   // SIMULATION CONSOLE (firmware tests)
   //   write to 0x2000_0000: one character; a line is printed as "[FW] ..."
   //   write to 0x2000_0004: exit code (0 = pass); sets sim_exit
   // A testbench waits for sim_exit and reads sim_exit_code.
   // =========================================================================
   localparam logic [31:0] SimConsoleAddr = 32'h2000_0000;
   localparam logic [31:0] SimExitAddr    = 32'h2000_0004;

   logic	sim_exit = 1'b0;
   logic [31:0] sim_exit_code = '0;
   string	sim_line = "";
   logic	trap_seen = 1'b0;

   always @(posedge clk) begin
      if (resetn && pico_wvalid && pico_wready) begin
	 if (pico_awaddr == SimConsoleAddr) begin
	    if (pico_wdata[7:0] == 8'h0A) begin
	       $display("[FW] %s", sim_line);
	       sim_line = "";
	    end else if (pico_wdata[7:0] != 8'h0D) begin
	       sim_line = $sformatf("%s%c", sim_line, pico_wdata[7:0]);
	    end
	 end
	 else if (pico_awaddr == SimExitAddr) begin
	    sim_exit      <= 1'b1;
	    sim_exit_code <= pico_wdata;
	    $display("[FW] exit code %0d at %0t", pico_wdata, $time);
	 end
      end
      if (resetn && cpu_trap && !trap_seen) begin
	 trap_seen <= 1'b1;
	 $display("[CPU] TRAP at %0t, pc %h (PicoRV32 stopped)", $time,
		  u_pico_cpu.picorv32_core.reg_pc);
      end
   end
`endif

endmodule
