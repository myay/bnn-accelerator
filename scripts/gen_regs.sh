#!/bin/bash
# Regenerates the NPU register block of the overlay after a change of
# soc/regs/npu_wrapper_regs.rdl: SystemVerilog (RTL) and the C header of the
# firmware. Needs PeakRDL (pip install peakrdl peakrdl-regblock
# peakrdl-cheader); PEAKRDL selects the executable.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
"${PEAKRDL:-peakrdl}" regblock "${ROOT}/soc/regs/npu_wrapper_regs.rdl" --cpuif axi4-lite-flat \
   -o "${ROOT}/soc/regs/generated/"
"${PEAKRDL:-peakrdl}" c-header "${ROOT}/soc/regs/npu_wrapper_regs.rdl" \
   -o "${ROOT}/soc/regs/generated/npu_wrapper_regs.h"
echo "generated: soc/regs/generated/npu_wrapper_regs.sv, npu_wrapper_regs_pkg.sv, npu_wrapper_regs.h"
