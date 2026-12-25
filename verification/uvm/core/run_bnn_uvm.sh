#!/bin/bash
# =============================================================================
# UVM test of the BNN core (Verilator + uvm-verilator).
#
# Usage:  verification/uvm/bnn/run_bnn_uvm.sh [-GM=8 -GN=64 -GDATAFLOW=0 ...] [+UVM_TESTNAME=...]
#         verification/uvm/bnn/run_bnn_uvm.sh grid     several configurations
# Needs:  verilator, UVM_HOME (uvm-verilator src directory, see ../README.md)
# Output: build/bnn_uvm/<config>/ (build.log, sim.log), PASS/FAIL per configuration
# =============================================================================
set -uo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${DIR}/../../.." && pwd)"
OUT="${BUILD_DIR:-${REPO}/build}/bnn_uvm"
UVM_HOME="${UVM_HOME:-$HOME/.local/tools/uvm-verilator/src}"

run_one() {   # $@: -G options and plusargs
   local gopts=() plus=()
   for a in "$@"; do case "$a" in -G*) gopts+=("$a");; +*) plus+=("$a");; esac; done
   local name; name=$(echo "${gopts[@]:-default}" | sed 's/-G//g; s/ /_/g; s/=//g')
   local dir="${OUT}/${name}"
   mkdir -p "${dir}"
   if [ ! -x "${dir}/obj/Vbnn_uvm_tb" ] || [ -n "${REBUILD:-}" ]; then
      if ! verilator --binary --timing --assert -j 0 -Wno-fatal -Wno-lint -Wno-style \
           +incdir+"${UVM_HOME}" +define+UVM_NO_DPI --top-module bnn_uvm_tb \
           --Mdir "${dir}/obj" "${gopts[@]}" \
           "${UVM_HOME}/uvm_pkg.sv" \
           "${REPO}/modules/bnn_core/bnn_popcount.sv" "${REPO}/modules/bnn_core/bnn_gearbox.sv" "${REPO}/modules/bnn_core/bnn_buf_mem.sv" \
           "${REPO}/modules/bnn_core/bnn_core.sv" \
           "${DIR}/bnn_if.sv" "${DIR}/bnn_pkg.sv" "${DIR}/bnn_uvm_tb.sv" > "${dir}/build.log" 2>&1; then
         echo "BUILD FAILED  ${name}  (${dir}/build.log)"; return 1
      fi
   fi
   "${dir}/obj/Vbnn_uvm_tb" +verilator+seed+$RANDOM "${plus[@]}" > "${dir}/sim.log" 2>&1
   local scb cov
   scb=$(grep -o "\[SCB\] [0-9]* jobs.*" "${dir}/sim.log" | head -1)
   cov=$(grep -o "layer coverage: .*" "${dir}/sim.log" | head -1)
   if grep -q "\[TEST\] PASS" "${dir}/sim.log"; then
      echo "PASS  ${name}: ${scb#\[SCB\] }, ${cov}"
   else
      echo "FAIL  ${name}: ${scb#\[SCB\] }  (${dir}/sim.log)"; return 1
   fi
}

if [ "${1:-}" = "grid" ]; then
   fails=0
   for df in 0 1; do
      for cfg in "-GM=1 -GN=16" "-GM=8 -GN=64" "-GM=4 -GN=128" "-GM=2 -GN=512"; do
         run_one -GDATAFLOW=$df $cfg || fails=$((fails+1))
      done
   done
   if [ ${fails} -eq 0 ]; then echo "ALL PASS"; else echo "${fails} configuration(s) FAILED"; exit 1; fi
else
   run_one "$@"
fi
