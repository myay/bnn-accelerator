`include "uvm_macros.svh"
`include "axi_mon_connect.svh"
import uvm_pkg::*;
import test_pkg::*; // Import package containing tests and environment

// ============================================================================
// OVERLAY of Edge-MPSoC verification/uvm/tb_top/soc_uvm_tb.sv @ 3e6960a
// (bnn-accelerator): parameters for the accelerator in the NPU wrapper,
// AXI monitor on the second NPU read port (input DMA), the hardware
// configuration in uvm_config_db for the BNN tests (bnn_cfg).
// NpuBnn = 1: BNN accelerator (M, N), 0: stub (for the stub, status and
// firmware tests of the SoC).
// ============================================================================
module soc_uvm_tb #(
   parameter bit          NpuBnn = 1,     // 1: BNN accelerator, 0: stub
   parameter int unsigned BnnM   = 16,    // computing units
   parameter int unsigned BnnN   = 128    // XNOR gates per unit
);
   // ---------------------------
   // Clock & Reset Generation
   // ---------------------------
   logic clk;
   logic rst_n;

   initial clk = 0;
   always #5 clk = ~clk;

   // Reset: start at 1 and fall after 1 ns. The flip-flops with an
   // asynchronous reset (always @(posedge clk or negedge rstn)) are only
   // reset on a falling edge of rstn in simulation. Without it, the SPI
   // clock-crossing FIFO (clocked by spi_sclk, which does not toggle here)
   // is never reset, looks non-empty, and the SPI bridge writes garbage
   // into the Exec SRAM. (Real flip-flops reset on the level.)
   initial begin
      rst_n = 1'b1;
      #1 rst_n = 1'b0;
      repeat (10) @(posedge clk);
      rst_n = 1'b1;
   end

   // ---------------------------
   // Waveform Dumping
   // ---------------------------
   // only with the plusarg +WAVES (run_soc_tb.sh 'wf' passes it): dumping
   // every signal slows long runs and regressions down a lot
   initial begin
      if ($test$plusargs("WAVES")) begin
         $dumpfile("dump.fst");
         $dumpvars(0, soc_uvm_tb);
      end
   end

   // ---------------------------
   // SPI Test Signals
   // ---------------------------
   logic test_mode = 1'b0;
   logic spi_sclk  = 1'b0;
   logic spi_cs    = 1'b1;
   logic [1:0] spi_mode;
   logic       spi_sdi0 = 1'b0, spi_sdi1 = 1'b0, spi_sdi2 = 1'b0, spi_sdi3 = 1'b0;
   logic       spi_sdo0, spi_sdo1, spi_sdo2, spi_sdo3;


   // Instantiate the interface, binding it to the BFM's request/response structs
   cpu_bfm_if bfm_vif (
		       .clk          (clk),
		       .rst_n        (rst_n),
		       .ext_mst_req  (i_soc.i_cpu_bfm.ext_mst_req_o),
		       .ext_mst_resp (i_soc.i_cpu_bfm.ext_mst_resp_i)
		       );

   // ---------------------------
   // Passive monitors on the two AXI ports of the NPU wrapper
   // ---------------------------
   axi_mon_if npu_cfg_vif (.clk(clk), .rst_n(rst_n));   // CPU -> NPU registers
   axi_mon_if npu_dat_vif (.clk(clk), .rst_n(rst_n));   // NPU DMAs -> SRAM
   // connect axi signals in soc (dut) with virtual interfaces
   `AXI_MON_CONNECT(npu_cfg_vif, i_soc.i_npu_top.slv_req_i, i_soc.i_npu_top.slv_resp_o)
   `AXI_MON_CONNECT(npu_dat_vif, i_soc.i_npu_top.mst_req_o, i_soc.i_npu_top.mst_resp_i)
   // second read DMA of the wrapper (inputs of a BNN job, input SRAM)
   axi_mon_if npu_dx_vif (.clk(clk), .rst_n(rst_n));
   `AXI_MON_CONNECT(npu_dx_vif, i_soc.i_npu_top.mst2_req_o, i_soc.i_npu_top.mst2_resp_i)

   // print every handshake
   // temporary check for step 1: print every handshake (removed in step 1b)
   /*
    always @(posedge clk) begin
    if (npu_cfg_vif.aw_valid && npu_cfg_vif.aw_ready)
    $display("[%0t] CFG AW addr=%h", $time, npu_cfg_vif.aw_addr);
    if (npu_cfg_vif.w_valid && npu_cfg_vif.w_ready)
    $display("[%0t] CFG W  data=%h", $time, npu_cfg_vif.w_data);
    if (npu_dat_vif.ar_valid && npu_dat_vif.ar_ready)
    $display("[%0t] DAT AR addr=%h len=%0d id=%0d", $time, npu_dat_vif.ar_addr, npu_dat_vif.ar_len, npu_dat_vif.ar_id);
    if (npu_dat_vif.r_valid && npu_dat_vif.r_ready)
    $display("[%0t] DAT R  data=%h last=%b", $time, npu_dat_vif.r_data, npu_dat_vif.r_last);
    if (npu_dat_vif.aw_valid && npu_dat_vif.aw_ready)
    $display("[%0t] DAT AW addr=%h len=%0d", $time, npu_dat_vif.aw_addr, npu_dat_vif.aw_len);
    if (npu_dat_vif.w_valid && npu_dat_vif.w_ready)
    $display("[%0t] DAT W  data=%h last=%b", $time, npu_dat_vif.w_data, npu_dat_vif.w_last);
    if (npu_dat_vif.b_valid && npu_dat_vif.b_ready)
    $display("[%0t] DAT B  id=%0d resp=%0d", $time, npu_dat_vif.b_id, npu_dat_vif.b_resp);
   end
    */
   
   // ---------------------------
   // DUT Instantiation
   // ---------------------------
   soc #(
	 .SocAddrWidth ( 32 ),
	 .SocDataWidth ( 64 ),
	 .SocIdWidth   ( 4  ),
	 .NpuCore      ( NpuBnn ? "BNN" : "STUB" ),
	 .BnnM         ( BnnM ),
	 .BnnN         ( BnnN )
	 ) i_soc (
		  .clk_i       ( clk       ),
		  .rst_ni      ( rst_n ),

		  .test_mode_i ( test_mode ),
		  .spi_sclk_i  ( spi_sclk  ),
		  .spi_cs_i    ( spi_cs    ),
		  .spi_mode_o  ( spi_mode  ),
		  .spi_sdi0_i  ( spi_sdi0  ),
		  .spi_sdi1_i  ( spi_sdi1  ),
		  .spi_sdi2_i  ( spi_sdi2  ),
		  .spi_sdi3_i  ( spi_sdi3  ),
		  .spi_sdo0_o  ( spi_sdo0  ),
		  .spi_sdo1_o  ( spi_sdo1  ),
		  .spi_sdo2_o  ( spi_sdo2  ),
		  .spi_sdo3_o  ( spi_sdo3  )
		  );

   // ---------------------------
   // UVM Bootstrapper
   // ---------------------------
   initial begin
      // Publish the virtual interface handles to uvm_config_db
      uvm_config_db#(virtual cpu_bfm_if)::set(null, "*", "vif", bfm_vif);
      uvm_config_db#(virtual axi_mon_if)::set(null, "*", "npu_cfg_vif", npu_cfg_vif);
      uvm_config_db#(virtual axi_mon_if)::set(null, "*", "npu_dat_vif", npu_dat_vif);
      uvm_config_db#(virtual axi_mon_if)::set(null, "*", "npu_dx_vif",  npu_dx_vif);
      // hardware configuration for the BNN tests (bnn_cfg): M and N, and the
      // fixed configuration of bnn_accel
      uvm_config_db#(int)::set(null, "*", "NpuBnn",      NpuBnn);
      uvm_config_db#(int)::set(null, "*", "BnnM",        BnnM);
      uvm_config_db#(int)::set(null, "*", "BnnN",        BnnN);
      uvm_config_db#(int)::set(null, "*", "BnnDataflow", 1);     // WS
      uvm_config_db#(int)::set(null, "*", "BnnR",        64);
      uvm_config_db#(int)::set(null, "*", "BnnSplit",    1);
      uvm_config_db#(int)::set(null, "*", "BnnXbuf",     1);
      uvm_config_db#(int)::set(null, "*", "BnnXbDepth",  256);
      uvm_config_db#(int)::set(null, "*", "BnnWpre",     1);

      // Kicks off UVM phase manager (test name can be passed via command line +UVM_TESTNAME=soc_dma_test)
      //run_test("base_test");
      run_test("soc_sram_read_write_test");
   end
   // ---------------------------
   // Firmware tests (fw_test): +FIRMWARE=<file.hex> (firmware/Makefile)
   // loads a program into the Exec SRAM during the reset; PicoRV32 runs
   // it. The exit of the firmware (simulation console in
   // cpu_picorv32_axi.sv) or a CPU trap triggers the global event
   // "fw_exit"; the exit code is in the config_db ("fw_exit_code",
   // "fw_trap").
   // ---------------------------
   initial begin
      string fw;
      int    fd;
      if ($value$plusargs("FIRMWARE=%s", fw)) begin
         fd = $fopen(fw, "r");
         if (fd == 0)
           `uvm_fatal("soc_uvm_tb", $sformatf("firmware %s not found (build it with make -C firmware)", fw))
         $fclose(fd);
         #2;   // reset is low from 1 ns on (see above)
         foreach (i_soc.i_ram_exec_slave_0.i_sram.mem[i])
           i_soc.i_ram_exec_slave_0.i_sram.mem[i] = '0;
         $readmemh(fw, i_soc.i_ram_exec_slave_0.i_sram.mem);
         $display("[soc_uvm_tb] firmware %s loaded into the Exec SRAM", fw);
      end
   end

   bit fw_exit_seen = 1'b0;
   always @(posedge clk) begin
      if (!fw_exit_seen && (i_soc.i_cpu_picorv32.sim_exit || i_soc.i_cpu_picorv32.trap_seen)) begin
         fw_exit_seen = 1'b1;
         uvm_config_db#(int unsigned)::set(null, "*", "fw_exit_code", i_soc.i_cpu_picorv32.sim_exit_code);
         uvm_config_db#(bit)::set(null, "*", "fw_trap", !i_soc.i_cpu_picorv32.sim_exit);
         uvm_event_pool::get_global("fw_exit").trigger();
      end
   end

endmodule
