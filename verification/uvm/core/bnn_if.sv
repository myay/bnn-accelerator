// ============================================================================
// Interface: bnn_if
// Description:
//   Signals of bnn_core for the UVM environment: layer configuration, 64-bit
//   input stream (from the read DMA) and 64-bit output stream (to the write
//   DMA). The clocking blocks sample and drive away from the active clock
//   edge, so the test bench never races with the DUT.
// ============================================================================

interface bnn_if (input logic clk, input logic rst_n);

   logic [15:0] cfg_chunks, cfg_groups, cfg_cols;

   logic [63:0] s_data;
   logic        s_valid, s_ready;

   logic [63:0] m_data;
   logic        m_valid, m_ready, m_last;

   logic        busy, done;

   // driver side: drive after the edge, sample ready before the edge
   clocking drv_cb @(posedge clk);
      default input #1step output #1;
      output cfg_chunks, cfg_groups, cfg_cols, s_data, s_valid, m_ready;
      input  s_ready, m_valid, m_last, done, busy;
   endclocking

   // monitor side: sample only
   clocking mon_cb @(posedge clk);
      default input #1step;
      input cfg_chunks, cfg_groups, cfg_cols, s_data, s_valid, s_ready,
            m_data, m_valid, m_ready, m_last, done;
   endclocking

   // protocol assertions on the stream interfaces (valid held until ready)
   a_s_hold: assert property (@(posedge clk) disable iff (!rst_n)
      s_valid && !s_ready |=> s_valid && $stable(s_data));
   a_m_hold: assert property (@(posedge clk) disable iff (!rst_n)
      m_valid && !m_ready |=> m_valid && $stable(m_data) && $stable(m_last));
   a_m_known: assert property (@(posedge clk) disable iff (!rst_n)
      m_valid |-> !$isunknown(m_data) && !$isunknown(m_last));

endinterface
