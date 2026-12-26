`timescale 1ns/1ps // unit of time for delay / time precision (resolution of the smallest step the sim takes)
//`include "../include/axi/typedef.svh"

// ============================================================================
// OVERLAY of Edge-MPSoC modules/soc_top/soc_tb.sv @ 3e6960a (bnn-accelerator):
// the NPU stub test is replaced by a BNN layer test (bnn_accel with the
// configuration BnnM x BnnN); SRAM, data sampler and SPI tests unchanged.
// ============================================================================
module soc_tb #(
   parameter int unsigned BnnM = 16,   // computing units (Verilator -GBnnM=...)
   parameter int unsigned BnnN = 128   // XNOR gates per unit
);

   // ---------------------------
   // Clock / Reset
   // ---------------------------
   logic clk;
   logic rst_n;

   initial clk = 0;
   always #5 clk = ~clk;

   logic [63:0]	read_data; // Variable to store the result

   // Handshakes on the SPI slave's crossbar port, counted by the monitor
   // below; declared here because the test uses them before the monitor
   int spi_aw_count = 0;
   int spi_ar_count = 0;

   initial begin
      $dumpfile("dump.fst");
      $dumpvars(0, soc_tb); // Make sure this matches your TB module name
      // Reset: start at 1 and fall after 1 ns. The flip-flops with an
      // asynchronous reset (always @(posedge clk or negedge rstn)) are only
      // reset on a falling edge of rstn in simulation. Without it, the SPI
      // clock-crossing FIFO (clocked by spi_sclk, which does not toggle here)
      // is never reset, looks non-empty, and the SPI bridge writes garbage
      // into the Exec SRAM. (Real flip-flops reset on the level.)
      rst_n = 1;
      #1 rst_n = 0;
      #49 rst_n = 1;

      // --- Write Phase ---
      //$display(">>>[TB] Starting AXI Write SRAM exec");
      //i_soc.i_cpu_bfm.axi_write(32'h0000_00FF, 64'h1EADBEEFCAFEBABE);
      #100;
      $display(">>>[TB] Starting AXI Write SRAM data");
      i_soc.i_cpu_bfm.axi_write(32'h1000_0010, 64'h2EADBEEFCAFEBABE); 
      
      
      #100; // Small delay between transactions

      // --- Read Phase ---
      $display(">>>[TB] Starting AXI Read SRAM exec...");
      i_soc.i_cpu_bfm.axi_read(32'h0000_00FF, read_data);
      
      // Verification
      //if (read_data === 64'h1EADBEEFCAFEBABE) begin
      //   $display(">>>[TB] SUCCESS: Read data matches written data! (%h)", read_data);
      //end else begin
      //   $display("[TB] ERROR: Data mismatch! Expected 1EADBEEFCAFEBABE, Got %h", read_data);
      //end

      #100;
      // --- Read Phase ---
      $display(">>>[TB] Starting AXI Read SRAM data...");
      i_soc.i_cpu_bfm.axi_read(32'h1000_0010, read_data);
      
      // Verification
      if (read_data === 64'h2EADBEEFCAFEBABE) begin
         $display(">>>[TB] SUCCESS: Read data matches written data! (%h)", read_data);
      end else begin
         $display("[TB] ERROR: Data mismatch! Expected 2EADBEEFCAFEBABE, Got %h", read_data);
      end

      #100;
      // $display(">>>[TB] Start read all...");
      // Read the first 128 words (64-bit each) of the SRAM
      //i_soc.i_cpu_bfm.read_all(32'h0000_0000, 8);

      //////

      #1000;

      $display(">>>[TB] Starting DS wdma via AXI Bus...");
      i_soc.i_cpu_bfm.axi_write(32'h4001_0000, 64'h0000_0000_1000_00B8);
      i_soc.i_cpu_bfm.axi_write(32'h4001_0004, 64'h0000_0000_0000_0020);
      i_soc.i_cpu_bfm.axi_write(32'h4001_0008, 64'h0000_0000_0000_0001);
      $display(">>>[TB] End DS wdma configuration.");

      // Wait for the end of the transfer, as firmware would:
      //   while (!(read_reg(REG_WDMA_STATUS) & 0x2)) { }   // done (bit 1)
      //   uint32_t err = read_reg(REG_WDMA_ERR);           // 0: no error
      //   write_reg(REG_WDMA_STATUS, 0x2);                 // clear done
      // then check the samples: the dummy generator writes 2, 3, 4, ...
      // (one 64-bit word per beat), 32 bytes = 4 words
      begin : wait_ds_done
         logic [63:0] st, err, d;
         int          polls, errors;
         polls = 0;
         do begin
            i_soc.i_cpu_bfm.axi_read(32'h4001_000C, st);
            polls++;
         end while (!st[1] && polls < 1000);
         i_soc.i_cpu_bfm.axi_read(32'h4001_0010, err);
         if (!st[1])
           $display(">>>[TB] FAIL: DS not done after %0d status reads (status=%h)", polls, st[31:0]);
         else if (err[3:0] != 4'h0)
           $display(">>>[TB] FAIL: DS transfer finished with error code %0d", err[3:0]);
         else
           $display(">>>[TB] DS done after %0d status read(s) (status=%h)", polls, st[31:0]);
         i_soc.i_cpu_bfm.axi_write(32'h4001_000C, 64'h0000_0000_0000_0002);

         errors = 0;
         for (int i = 0; i < 4; i++) begin
            i_soc.i_cpu_bfm.axi_read(32'h1000_00B8 + 8*i, d);
            if (d !== 64'(i + 2)) begin
               $display(">>>[TB] ERROR: DS addr=%h data=%h, expected %h",
                        32'h1000_00B8 + 8*i, d, 64'(i + 2));
               errors++;
            end
         end
         if (errors == 0)
           $display(">>>[TB] SUCCESS: DS wrote 32 bytes correctly");
         else
           $display(">>>[TB] FAIL: DS data, %0d error(s)", errors);
      end

      // =====================================================================
      // BNN LAYER TEST (NPU core = bnn_accel, rtl/bnn_accel.sv)
      //   0. identification and configuration registers
      //   1. random layer (C chunks per neuron, G groups, D columns) and the
      //      golden result: out[a][d] = popcount(XNOR(W[a], X[d])) > T[a]
      //   2. the BFM writes the weight block (thresholds + weights) into the
      //      data SRAM and the inputs (chunk-major) into the input SRAM, each
      //      stored once, in the layout of bnn_desc_gen
      //   3. layer size and addresses into the BNN registers, WDMA (result),
      //      then start: the descriptor generators issue the read transfers
      //   4. poll REG_WDMA_STATUS until done, check the status registers and
      //      the job counter, read and check the result
      // =====================================================================
      #1000;
      begin : bnn_layer_test
         int          M, N, C, G, D, A, TPC, TC, errors, jobs0, nout, polls;
         logic [511:0] wts [][];
         logic [511:0] xs  [][];
         int           thr [];
         logic [511:0] wblk [$];      // weight block in chunks
         logic [511:0] xblk [$];      // inputs in chunks
         logic [63:0]  wwords [$], xwords [$];
         bit           exp_bits [$];
         logic [511:0] mask, ch;
         logic [63:0]  rd, rd_st, wr_st;
         logic [31:0]  waddr, xaddr, dst;

         M = BnnM;  N = BnnN;
         C = 3;  G = 2;  D = 3;  A = G * M;
         TPC = N / 16;  TC = (M + TPC - 1) / TPC;
         waddr = 32'h1000_0800;      // weight block: data SRAM
         xaddr = 32'h1020_0400;      // inputs: input SRAM
         dst   = 32'h1008_0000;      // result: data SRAM (above 512 KiB)
         mask = (N == 512) ? '1 : ((512'd1 << N) - 1);
         errors = 0;
         $display(">>>[TB] BNN test: M=%0d N=%0d, layer C=%0d G=%0d D=%0d", M, N, C, G, D);

         // 0. identification (0x40), configuration (0x44), limits (0x48)
         i_soc.i_cpu_bfm.axi_read(32'h4000_0040, rd);
         if (rd[31:0] !== 32'h0101_424E) begin
            errors++;  $display(">>>[TB] ERROR: REG_BNN_ID = %h, expected 0101424e", rd[31:0]);
         end
         i_soc.i_cpu_bfm.axi_read(32'h4000_0044, rd);
         if (rd[7:0] !== 8'(M) || rd[19:8] !== 12'(N)) begin
            errors++;  $display(">>>[TB] ERROR: REG_BNN_CONFIG = %h (M=%0d N=%0d expected)", rd[31:0], M, N);
         end
         i_soc.i_cpu_bfm.axi_read(32'h4000_0048, rd);
         if (rd[7:0] !== 8'd64 || rd[19:8] !== 12'd256) begin
            errors++;  $display(">>>[TB] ERROR: REG_BNN_LIMITS = %h (R=64, XB_DEPTH=256 expected)", rd[31:0]);
         end

         // 1. layer data and golden result
         wts = new[A];  xs = new[D];  thr = new[A];
         for (int a = 0; a < A; a++) begin
            wts[a] = new[C];
            for (int c = 0; c < C; c++) begin
               for (int b = 0; b < 512; b += 32) wts[a][c][b +: 32] = $urandom;
               wts[a][c] &= mask;
            end
            thr[a] = C * N / 2 - 4 + ($urandom % 9);
         end
         for (int d = 0; d < D; d++) begin
            xs[d] = new[C];
            for (int c = 0; c < C; c++) begin
               for (int b = 0; b < 512; b += 32) xs[d][c][b +: 32] = $urandom;
               xs[d][c] &= mask;
            end
         end
         // expected bits in output order (WS: for g: for d: M bits)
         for (int g = 0; g < G; g++)
           for (int d = 0; d < D; d++)
             for (int i = 0; i < M; i++) begin
                int cnt;
                cnt = 0;
                for (int c = 0; c < C; c++) cnt += $countones(~(wts[g*M+i][c] ^ xs[d][c]) & mask);
                exp_bits.push_back(cnt > thr[g*M+i]);
             end

         // 2. memory images: weight block and inputs, each stored once
         for (int g = 0; g < G; g++) begin
            for (int k = 0; k < TC; k++) begin
               ch = '0;
               for (int j = 0; j < TPC; j++)
                 if (k * TPC + j < M) ch[j*16 +: 16] = 16'(thr[g*M + k*TPC + j]);
               wblk.push_back(ch);
            end
            for (int c = 0; c < C; c++)
              for (int i = 0; i < M; i++) wblk.push_back(wts[g*M+i][c]);
         end
         for (int c = 0; c < C; c++)
           for (int d = 0; d < D; d++)
             xblk.push_back(xs[d][c]);
         foreach (wblk[k]) for (int j = 0; j < N / 64; j++) wwords.push_back(wblk[k][j*64 +: 64]);
         foreach (xblk[k]) for (int j = 0; j < N / 64; j++) xwords.push_back(xblk[k][j*64 +: 64]);
         foreach (wwords[k]) i_soc.i_cpu_bfm.axi_write(waddr + 8*k, wwords[k]);
         foreach (xwords[k]) i_soc.i_cpu_bfm.axi_write(xaddr + 8*k, xwords[k]);
         nout = (exp_bits.size() + 63) / 64;

         // 3. layer size, addresses, WDMA, start
         i_soc.i_cpu_bfm.axi_read(32'h4000_0064, rd);              // REG_BNN_STATUS
         jobs0 = rd[31:16];
         i_soc.i_cpu_bfm.axi_write(32'h4000_004C, 64'(C));
         i_soc.i_cpu_bfm.axi_write(32'h4000_0050, 64'(G));
         i_soc.i_cpu_bfm.axi_write(32'h4000_0054, 64'(D));
         i_soc.i_cpu_bfm.axi_write(32'h4000_0058, 64'(waddr));     // weight block
         i_soc.i_cpu_bfm.axi_write(32'h4000_005C, 64'(xaddr));     // inputs
         i_soc.i_cpu_bfm.axi_write(32'h4000_000C, 64'(dst));       // WDMA_ADDR
         i_soc.i_cpu_bfm.axi_write(32'h4000_0010, 64'(8 * nout));  // WDMA_LEN (bytes)
         i_soc.i_cpu_bfm.axi_write(32'h4000_0014, 64'd1);          // WDMA start
         i_soc.i_cpu_bfm.axi_write(32'h4000_0060, 64'd1);          // BNN start

         // 4. poll REG_WDMA_STATUS (0x1C) until done, as firmware would
         polls = 0;
         do begin
            i_soc.i_cpu_bfm.axi_read(32'h4000_001C, wr_st);
            polls++;
         end while (!wr_st[1] && polls < 2000);
         i_soc.i_cpu_bfm.axi_read(32'h4000_0018, rd_st);
         if (!wr_st[1]) begin
            errors++;  $display(">>>[TB] ERROR: BNN job not done after %0d status reads (wdma status=%h)", polls, wr_st[31:0]);
         end else if (rd_st[7:0] !== 8'h02 || wr_st[7:0] !== 8'h02) begin
            errors++;  $display(">>>[TB] ERROR: status after the job: rdma %h, wdma %h (02 expected)", rd_st[7:0], wr_st[7:0]);
         end else
           $display(">>>[TB] BNN job done after %0d status read(s)", polls);
         i_soc.i_cpu_bfm.axi_write(32'h4000_0018, 64'h2);         // clear done
         i_soc.i_cpu_bfm.axi_write(32'h4000_001C, 64'h2);
         i_soc.i_cpu_bfm.axi_read(32'h4000_0064, rd);
         if (rd[31:16] !== 16'(jobs0 + 1) || rd[0] !== 1'b0) begin
            errors++;  $display(">>>[TB] ERROR: REG_BNN_STATUS = %h after the job (jobs %0d -> %0d expected, busy 0)", rd[31:0], jobs0, jobs0 + 1);
         end
         for (int k = 0; k < nout; k++) begin
            i_soc.i_cpu_bfm.axi_read(dst + 8*k, rd);
            for (int b = 0; b < 64; b++) begin
               if (64*k + b < exp_bits.size() && rd[b] !== exp_bits[64*k + b]) begin
                  errors++;
                  if (errors <= 10)
                    $display(">>>[TB] ERROR: BNN output bit %0d: got %b, expected %b",
                             64*k + b, rd[b], exp_bits[64*k + b]);
               end
            end
         end
         if (errors == 0)
           $display(">>>[TB] SUCCESS: BNN layer, weights %0d + inputs %0d words in memory, %0d output bits correct",
                    wwords.size(), xwords.size(), exp_bits.size());
         else
           $display(">>>[TB] FAIL: BNN layer, %0d error(s)", errors);
      end

            // =====================================================================
      // SPI SLAVE INTEGRATION TEST
      // =====================================================================
      begin : spi_integration_test
         logic [63:0] rd64;
         logic [31:0] rd32;
         logic [31:0] wr_words[];
         int          errors;

         errors = 0;
         $display(">>>[TB] SPI test: start");

         // 1. Idle: CS was inactive for the whole test so far -> no SPI traffic
         if (spi_aw_count != 0 || spi_ar_count != 0) begin
            $display(">>>[TB] ERROR: SPI port active while CS idle (AW=%0d AR=%0d)",
                     spi_aw_count, spi_ar_count);
            errors++;
         end

         // 2. SPI write two words -> lower and upper half of one 64-bit SRAM word
         wr_words = '{32'hA5A5_0001, 32'h5A5A_0002};
         spi_write(32'h1000_0100, wr_words);
         #200;   // let the RX FIFO drain into AXI writes
         if (spi_aw_count != 2) begin
            $display(">>>[TB] ERROR: expected 2 SPI AXI writes, got %0d", spi_aw_count);
            errors++;
         end
         i_soc.i_cpu_bfm.axi_read(32'h1000_0100, rd64);
         if (rd64 !== 64'h5A5A_0002_A5A5_0001) begin
            $display(">>>[TB] ERROR: SPI write -> BFM read got %h", rd64);
            errors++;
         end

         // 3. BFM write -> SPI read of both halves
         i_soc.i_cpu_bfm.axi_write(32'h1000_0108, 64'hCAFE_F00D_1234_5678);
         spi_read(32'h1000_0108, rd32);
         if (rd32 !== 32'h1234_5678) begin
            $display(">>>[TB] ERROR: SPI read lower half got %h", rd32);
            errors++;
         end
         spi_read(32'h1000_010C, rd32);
         if (rd32 !== 32'hCAFE_F00D) begin
            $display(">>>[TB] ERROR: SPI read upper half got %h", rd32);
            errors++;
         end

         // 4. Idle again: no further writes after the test
         #1000;
         if (spi_aw_count != 2) begin
            $display(">>>[TB] ERROR: SPI port kept writing while idle (AW=%0d)", spi_aw_count);
            errors++;
         end

         if (errors == 0)
           $display(">>>[TB] SUCCESS: SPI slave integration test passed (AW=%0d AR=%0d)",
                    spi_aw_count, spi_ar_count);
         else
           $display(">>>[TB] FAIL: SPI slave integration test, %0d error(s)", errors);
      end
      
      #10000;
      $display(">>>Simulation limit reached. Ending...");
      $finish;
   end
   // ---------------------------
   // AXI Parameters
   // ---------------------------
   localparam int unsigned AXI_ADDR_WIDTH = 32;
   localparam int unsigned AXI_DATA_WIDTH = 64;
   localparam int unsigned AXI_ID_WIDTH   = 4;
   localparam int unsigned AXI_USER_WIDTH = 4;
   localparam int unsigned NUM_BANKS      = 1;

   // ---------------------------
   // Minimal AXI request/response structs
   // ---------------------------
   // Macro automatically generates a set of packed structs
   `AXI_TYPEDEF_ALL(my_axi, 
                    logic [AXI_ADDR_WIDTH-1:0], 
                    logic [AXI_ID_WIDTH-1:0], 
                    logic [AXI_DATA_WIDTH-1:0], 
                    logic [(AXI_DATA_WIDTH/8)-1:0], 
                    logic [AXI_USER_WIDTH-1:0])

   // 3. Create aliases so your instantiation remains clean
   typedef my_axi_req_t  axi_req_t; // contains master to slave signals
   typedef my_axi_resp_t axi_resp_t; // slace to master signals

   // ---------------------------
   // Signals
   // ---------------------------
   // Define the req/resp arrays using the NEW mst_req_t types
   mst_req_t  [0:0] slv_reqs;  // Output from SoC to Memory
   mst_resp_t [0:0] slv_resps; // Input from Memory to SoC

   // =========================================================================
   // SPI Slave Testbench Signal Declarations
   // =========================================================================
   logic				      test_mode;
   logic				      spi_sclk;
   logic				      spi_cs;
   logic [1:0]				      spi_mode;
   logic				      spi_sdi0;
   logic				      spi_sdi1;
   logic				      spi_sdi2;
   logic				      spi_sdi3;
   logic				      spi_sdo0;
   logic				      spi_sdo1;
   logic				      spi_sdo2;
   logic				      spi_sdo3;
   logic				      rst_n_spi;
				      
   // Default inactive initialization (place inside an initial block or driver)
   initial begin
      test_mode = 1'b0;
      spi_sclk  = 1'b0;
      spi_sdi0  = 1'b0;
      spi_sdi1  = 1'b0;
      spi_sdi2  = 1'b0;
      spi_sdi3  = 1'b0;
      // Async resets only act on an edge (negedge rstn / posedge cs).
      // A 2-state simulator (Verilator) sees no X->0/1 edge at t=0, so create
      // real edges: rstn 1->0 and cs 0->1.
      rst_n_spi = 1'b1;
      spi_cs    = 1'b0;
      #1;
      rst_n_spi = 1'b0; // assert reset
      spi_cs    = 1'b1; // inactive (active-low CS); also resets the SPI-clock domain
      // Hold reset low across multiple clock edges
      repeat (10) @(posedge clk);
      rst_n_spi = 1'b1;
   end // initial begin

      // =========================================================================
   // SPI MASTER MODEL (standard SPI, mode 0: SCLK idles low,
   // slave samples SDI on the rising edge, shifts SDO on the falling edge)
   // =========================================================================
   localparam realtime SPI_HALF   = 10ns; // 50 MHz SCLK, matches constraints.xdc
   // spi_slave_regs reg1 resets to 32; the slave counts 0..32 inclusive -> 33 cycles
   localparam int      SPI_DUMMY  = 33;

   // Shift out nbits of data MSB first on SDI0
   task automatic spi_shift_out(input logic [31:0] data, input int nbits);
      for (int i = nbits - 1; i >= 0; i--) begin
         spi_sdi0 = data[i];
         #(SPI_HALF) spi_sclk = 1'b1;   // slave samples here
         #(SPI_HALF) spi_sclk = 1'b0;
      end
   endtask

   // Clock in nbits from SDO0, MSB first (sampled on the rising edge)
   task automatic spi_shift_in(output logic [31:0] data, input int nbits);
      data = '0;
      for (int i = nbits - 1; i >= 0; i--) begin
         #(SPI_HALF) spi_sclk = 1'b1;
         data[i] = spi_sdo0;
         #(SPI_HALF) spi_sclk = 1'b0;
      end
   endtask

   // Command 0x02: write 32-bit words starting at addr (address auto-increments by 4)
   task automatic spi_write(input logic [31:0] addr, input logic [31:0] words[]);
      spi_cs = 1'b0;
      #(SPI_HALF);
      spi_shift_out(32'h02, 8);
      spi_shift_out(addr, 32);
      foreach (words[i]) spi_shift_out(words[i], 32);
      #(SPI_HALF) spi_cs = 1'b1;
      #(4*SPI_HALF);
   endtask

   // Command 0x0B: read one 32-bit word from addr (after SPI_DUMMY dummy cycles)
   task automatic spi_read(input logic [31:0] addr, output logic [31:0] data);
      spi_cs = 1'b0;
      #(SPI_HALF);
      spi_shift_out(32'h0B, 8);
      spi_shift_out(addr, 32);
      repeat (SPI_DUMMY) spi_shift_out(32'h0, 1); // dummy cycles: slave fetches data over AXI
      spi_shift_in(data, 32);
      #(SPI_HALF) spi_cs = 1'b1;
      #(4*SPI_HALF);
   endtask

   // =========================================================================
   // MONITOR: count handshakes on the SPI slave's crossbar port (slave port 4)
   // =========================================================================
   // (counters spi_aw_count / spi_ar_count are declared at the top)
   always @(posedge clk) begin
      if (i_soc.slv_reqs[4].aw_valid && i_soc.slv_resps[4].aw_ready) spi_aw_count++;
      if (i_soc.slv_reqs[4].ar_valid && i_soc.slv_resps[4].ar_ready) spi_ar_count++;
   end
   
   soc #(
	 .SocAddrWidth ( AXI_ADDR_WIDTH ),
	 .SocDataWidth ( AXI_DATA_WIDTH ),
	 .SocIdWidth   ( AXI_ID_WIDTH   ),
	 .NpuCore      ( "BNN" ),
	 .BnnM         ( BnnM ),
	 .BnnN         ( BnnN )
	 ) i_soc (
		  .clk_i       ( clk       ),
		  .rst_ni      ( rst_n_spi     ),

		  // External SPI Slave Interface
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

   // debug wires
   // --- AXI Side (Bridge Output to Interconnect) ---
   logic				      bridge_axi_rvalid;
   logic [63:0]				      bridge_axi_rdata;
   assign bridge_axi_rvalid = i_soc.i_ram_exec_slave_0.i_bridge.axi_resp_o.r_valid;
   assign bridge_axi_rdata  = i_soc.i_ram_exec_slave_0.i_bridge.axi_resp_o.r.data;

   // --- SRAM Side (Bridge Input from RAM) ---
   logic				      bridge_mem_req;    // Did the bridge ask the RAM for data?
   logic				      bridge_mem_rvalid; // Did the RAM give data back to the bridge?
   logic [63:0]				      bridge_mem_rdata;
   assign bridge_mem_req    = i_soc.i_ram_exec_slave_0.i_bridge.mem_req_o;
   assign bridge_mem_rvalid = i_soc.i_ram_exec_slave_0.i_bridge.mem_rvalid_i;
   assign bridge_mem_rdata  = i_soc.i_ram_exec_slave_0.i_bridge.mem_rdata_i;

   // data arriving at the cpu
   logic [63:0]				      cpu_view_data;
   assign cpu_view_data = i_soc.i_cpu_bfm.ext_mst_resp_i.r.data;
endmodule
