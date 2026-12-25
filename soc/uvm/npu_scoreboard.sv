// ============================================================================
// OVERLAY of Edge-MPSoC verification/uvm/env/npu_scoreboard.sv @ 3e6960a
// (bnn-accelerator): hooks for accelerators, see the class comment
// ============================================================================
// ============================================================================
// Class: npu_scoreboard
// Checks every NPU job from npu_observer against the reference model:
//   1. read side : every beat of RDMA_ADDR .. +len read once (INCR, 8 bytes, OKAY)
//   2. prediction: model.predict(read words) -> expected write words
//   3. write side: every beat of WDMA_ADDR .. +len written once, strobes
//                  exactly the bytes of the range, data equal to the
//                  prediction in all strobed bytes
// One PASS/FAIL line per job, summary in report_phase.
// Generic: the accelerator-specific part is only the reference model.
// Step 1 is the virtual function collect_inputs(): an accelerator whose read
// DMA does not read one contiguous range (e.g. a descriptor generator that
// reads the same data several times) overrides it in a subclass.
// receives npu_job objects per completed job
// 
// ============================================================================
class npu_scoreboard extends uvm_scoreboard;
   `uvm_component_utils(npu_scoreboard)

   localparam int unsigned MAX_ERR_PRINT = 10;   // error lines per job

   uvm_analysis_imp #(npu_job, npu_scoreboard) job_export;
   npu_ref_model model;

   int unsigned		   n_pass, n_fail;
   int unsigned		   errs;           // errors of the job being checked
   int unsigned		   cur_job;

   function new(string name = "npu_scoreboard", uvm_component parent = null);
      super.new(name, parent);
   endfunction

   virtual function void build_phase(uvm_phase phase);
      super.build_phase(phase);
      // scoreboard "input"
      job_export = new("job_export", this);
      // the factory returns the overridden type (set in the test)
      model = npu_ref_model::type_id::create("model");
      `uvm_info(get_name(), {"reference model: ", model.get_type_name()}, UVM_LOW)
   endfunction

   // one error of the current job; prints only the first MAX_ERR_PRINT
   function void fail(string msg);
      if (errs < MAX_ERR_PRINT)
        `uvm_error(get_name(), $sformatf("job %0d: %s", cur_job, msg))
      errs++;
   endfunction

   // properties every DMA burst must have
   function void check_burst(axi_mon_item t);
      if (t.burst !== 2'b01) fail($sformatf("burst addr=0x%08h: type %0d, expected INCR", t.addr, t.burst));
      if (t.size  !== 3'd3)  fail($sformatf("burst addr=0x%08h: size %0d, expected 3 (8 bytes)", t.addr, t.size));
      if (t.resp  !== 2'b00) fail($sformatf("burst addr=0x%08h: response %0d, expected OKAY", t.addr, t.resp));
      if (t.addr[2:0] !== 3'b000) fail($sformatf("burst addr=0x%08h: not 8-byte aligned", t.addr));
   endfunction

   // ---- 1. read side: checks the read bursts of the job and returns the
   // input words of the reference model. Here: one range RDMA_ADDR .. +len,
   // every beat read exactly once, words in address order.
   virtual function npu_words_t collect_inputs(npu_job job);
      logic [63:0] rd_mem[bit [31:0]];  // read data per beat address
      npu_words_t  in_words;
      int unsigned n_in = job.exp_beats(job.rdma_len);

      if (job.rdma_addr[2:0] !== 3'b000)
        fail("RDMA_ADDR not 8-byte aligned (unaligned mode is disabled)");
      foreach (job.rd[k]) begin
         axi_mon_item t = job.rd[k];
         check_burst(t);
         foreach (t.data[i]) begin
            bit [31:0] a = t.addr + 8*i;
            if (rd_mem.exists(a)) fail($sformatf("read beat 0x%08h read twice", a));
            rd_mem[a] = t.data[i];
         end
      end
      for (int unsigned i = 0; i < n_in; i++) begin
         bit [31:0] a = job.rdma_addr + 8*i;
         if (rd_mem.exists(a)) in_words.push_back(rd_mem[a]);
         else begin
            fail($sformatf("read beat 0x%08h not read", a));
            in_words.push_back('x);
         end
      end
      if (rd_mem.size() != n_in)
        fail($sformatf("%0d beats read, %0d expected (reads outside the range?)", rd_mem.size(), n_in));
      return in_words;
   endfunction

   // called for every completed job
   // It takes what the NPU read, asks the reference model what it should have written, and compares that with what it actually wrote:
   // address, strobes and data, beat by beat.
   function void write(npu_job job);
      bit	   wr_seen[bit [31:0]]; // beat addresses already written
      npu_words_t  in_words, exp_words;
      int unsigned n_out = job.exp_beats(job.wdma_len);
      bit [31:0]   w_end = job.wdma_addr + job.wdma_len[19:0];   // first byte after the range

      errs    = 0;
      cur_job = job.num;
      if (job.wdma_addr[2:0] !== 3'b000)
        fail("WDMA_ADDR not 8-byte aligned (unaligned mode is disabled)");

      // ---- 1. read side ----
      in_words = collect_inputs(job);

      // ---- 2. prediction ----
      exp_words = model.predict(job, in_words);
      if (exp_words.size() != n_out)
        fail($sformatf("model predicts %0d words, WDMA_LEN gives %0d beats", exp_words.size(), n_out));

      // ---- 3. write side: compare beat by beat ----
      foreach (job.wr[k]) begin
         axi_mon_item t = job.wr[k];
         check_burst(t);
         foreach (t.data[i]) begin
            bit [31:0]   a = t.addr + 8*i;
            int unsigned idx;
            logic [7:0]	 exp_strb;
            logic [63:0] mask;
            if (a < job.wdma_addr || a >= w_end) begin
               fail($sformatf("write beat 0x%08h outside WDMA range 0x%08h..0x%08h", a, job.wdma_addr, w_end - 1));
               continue;
            end
            idx = (a - job.wdma_addr) / 8;
            if (wr_seen.exists(a)) fail($sformatf("write beat 0x%08h written twice", a));
            wr_seen[a] = 1'b1;
            // expected strobes: exactly the bytes inside the range
            for (int b = 0; b < 8; b++) begin
               exp_strb[b]      = ((a + b) < w_end);
               mask[8*b +: 8]   = {8{exp_strb[b]}};
            end
            if (t.strb[i] !== exp_strb)
              fail($sformatf("write beat 0x%08h: strb=%02h, expected %02h", a, t.strb[i], exp_strb));
            else if (idx >= exp_words.size())
              fail($sformatf("write beat 0x%08h: no predicted word", a));
            else if (((t.data[i] ^ exp_words[idx]) & mask) !== 64'h0)
              fail($sformatf("write beat 0x%08h: data=%016h, expected %016h (strb %02h)",
                             a, t.data[i], exp_words[idx], exp_strb));
         end
      end
      if (wr_seen.size() != n_out)
        fail($sformatf("%0d beats written, %0d expected", wr_seen.size(), n_out));

      // ---- result ----
      if (errs == 0) begin
         n_pass++;
         `uvm_info(get_name(), $sformatf("job %0d PASS: %0d beats read, %0d bytes written and checked",
                                         job.num, job.rd_beats(), job.wdma_len[19:0]), UVM_LOW)
      end else begin
         n_fail++;
         `uvm_error(get_name(), $sformatf("job %0d FAIL: %0d error(s)", job.num, errs))
      end
   endfunction

   // a test that checked nothing must not pass
   virtual function void check_phase(uvm_phase phase);
      super.check_phase(phase);
      if (n_pass + n_fail == 0)
        `uvm_error(get_name(), "no NPU job was checked")
   endfunction

   virtual function void report_phase(uvm_phase phase);
      super.report_phase(phase);
      `uvm_info(get_name(), $sformatf("%0d job(s) checked: %0d PASS, %0d FAIL",
                                      n_pass + n_fail, n_pass, n_fail), UVM_LOW)
   endfunction
endclass
