#!/bin/bash
# Regenerates the NPU register block of the overlay (SystemRDL -> SystemVerilog)
# after a change of soc/regs/npu_wrapper_regs.rdl. Needs PeakRDL
# (pip install peakrdl peakrdl-regblock); PEAKRDL selects the executable.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"${PEAKRDL:-peakrdl}" regblock "${ROOT}/soc/regs/npu_wrapper_regs.rdl" --cpuif axi4-lite-flat \
   -o "${ROOT}/soc/regs/generated/"
echo "generated: soc/regs/generated/npu_wrapper_regs.sv, npu_wrapper_regs_pkg.sv"
