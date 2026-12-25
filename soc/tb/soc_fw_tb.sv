`timescale 1ns/1ps
// ============================================================================
// OVERLAY of Edge-MPSoC verification/firmware/soc_fw_tb.sv @ 3e6960a
// (bnn-accelerator): BNN configuration BnnM x BnnN, and +DATA to load the
// Data SRAM (weight image, test images), the rest unchanged.
// ============================================================================
// Firmware testbench: PicoRV32 runs a program from the Exec SRAM
//   scripts/run.sh fw +FIRMWARE=build/fw/16x128/fmnist_rtos.hex +DATA=...
//   +FIRMWARE=<file>   program (firmware/Makefile, one 64-bit word per line),
//                      loaded into the Exec SRAM during reset (backdoor)
//   +DATA=<file>       data for the Data SRAM ($readmemh, "@<word>" address
//                      lines), loaded during reset (backdoor)
//   +MAX_CYCLES=<n>    limit (default 20 000 000 cycles)
//   +WAVES             waveform dump.fst
// The firmware prints through the simulation console and ends with an exit
// code (cpu_picorv32_axi.sv): 0 = PASS. A CPU trap or the cycle limit is a
// FAIL. The CPU BFM stays idle.
// ============================================================================
module soc_fw_tb #(
   parameter int unsigned BnnM = 16,   // computing units (Verilator -GBnnM=...)
   parameter int unsigned BnnN = 128   // XNOR gates per unit
);

   logic clk = 1'b0;
   logic rst_n = 1'b1;   // falls after 1 ns, see the initial block
   always #5 clk = ~clk;   // 100 MHz

   logic [1:0] spi_mode;
   logic       spi_sdo0, spi_sdo1, spi_sdo2, spi_sdo3;

   soc #(
	 .BnnM ( BnnM ),
	 .BnnN ( BnnN )
	 ) i_soc (
	      .clk_i       ( clk ),
	      .rst_ni      ( rst_n ),
	      .test_mode_i ( 1'b0 ),
	      .spi_sclk_i  ( 1'b0 ),
	      .spi_cs_i    ( 1'b1 ),
	      .spi_mode_o  ( spi_mode ),
	      .spi_sdi0_i  ( 1'b0 ),
	      .spi_sdi1_i  ( 1'b0 ),
	      .spi_sdi2_i  ( 1'b0 ),
	      .spi_sdi3_i  ( 1'b0 ),
	      .spi_sdo0_o  ( spi_sdo0 ),
	      .spi_sdo1_o  ( spi_sdo1 ),
	      .spi_sdo2_o  ( spi_sdo2 ),
	      .spi_sdo3_o  ( spi_sdo3 )
	      );

   string   fw, data;
   int      fd;
   longint  max_cycles = 20_000_000;
   longint  cycles = 0;

   // cycles after the reset (the reset is released after a few cycles)
   logic    started = 1'b0;
   always @(posedge clk) begin
      if (!rst_n) started <= 1'b1;
      else if (started) cycles <= cycles + 1;
   end

   initial begin
      if ($test$plusargs("WAVES")) begin
	 $dumpfile("dump.fst");
	 $dumpvars(0, soc_fw_tb);
      end
      if (!$value$plusargs("FIRMWARE=%s", fw)) begin
	 $display(">>>[FW_TB] FAIL: no program, use +FIRMWARE=<file.hex>");
	 $finish;
      end
      fd = $fopen(fw, "r");
      if (fd == 0) begin
	 $display(">>>[FW_TB] FAIL: program %s not found (build it with make -C firmware)", fw);
	 $finish;
      end
      $fclose(fd);
      void'($value$plusargs("MAX_CYCLES=%d", max_cycles));

      // Reset: start at 1 and fall after 1 ns. The flip-flops with an
      // asynchronous reset (always @(posedge clk or negedge rstn)) are only
      // reset on a falling edge of rstn in simulation. Without it, the SPI
      // clock-crossing FIFO (clocked by spi_sclk, which does not toggle here)
      // is never reset, looks non-empty, and the SPI bridge writes garbage
      // into the Exec SRAM. (Real flip-flops reset on the level.)
      #1 rst_n = 1'b0;

      // load the program during reset (after the init file of the SRAM model)
      foreach (i_soc.i_ram_exec_slave_0.i_sram.mem[i])
	i_soc.i_ram_exec_slave_0.i_sram.mem[i] = '0;
      $readmemh(fw, i_soc.i_ram_exec_slave_0.i_sram.mem);
      $display(">>>[FW_TB] program %s", fw);
      if ($value$plusargs("DATA=%s", data)) begin
	 fd = $fopen(data, "r");
	 if (fd == 0) begin
	    $display(">>>[FW_TB] FAIL: data file %s not found", data);
	    $finish;
	 end
	 $fclose(fd);
	 $readmemh(data, i_soc.i_ram_data_slave_3.i_sram.mem);
	 $display(">>>[FW_TB] data %s", data);
      end

      repeat (10) @(posedge clk);
      rst_n = 1'b1;

      wait (i_soc.i_cpu_picorv32.sim_exit || i_soc.i_cpu_picorv32.trap_seen ||
	    cycles >= max_cycles);
      repeat (2) @(posedge clk);

      if (i_soc.i_cpu_picorv32.sim_exit && i_soc.i_cpu_picorv32.sim_exit_code == 0)
	$display(">>>[FW_TB] PASS: %s (%0d cycles)", fw, cycles);
      else if (i_soc.i_cpu_picorv32.sim_exit)
	$display(">>>[FW_TB] FAIL: %s, exit code %0d (%0d cycles)", fw,
		 i_soc.i_cpu_picorv32.sim_exit_code, cycles);
      else if (i_soc.i_cpu_picorv32.trap_seen)
	$display(">>>[FW_TB] FAIL: %s, CPU trap after %0d cycles", fw, cycles);
      else
	$display(">>>[FW_TB] FAIL: %s, no exit within %0d cycles", fw, max_cycles);
      $finish;
   end

endmodule
