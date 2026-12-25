#!/bin/bash
# =============================================================================
# Unit test of bnn_core (Verilator) over a grid of configurations.
#
# Usage:  modules/bnn_core/tb/run_tb.sh            full grid
#         modules/bnn_core/tb/run_tb.sh -GM=8 -GN=128 -GDATAFLOW=1   one config
# Output: build/bnn_tb/<config>/ (log per config), PASS/FAIL summary at the end
# =============================================================================
set -uo pipefail

TB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RTL_DIR="$(cd "${TB_DIR}/.." && pwd)"
OUT="${BUILD_DIR:-$(cd "${RTL_DIR}/../.." && pwd)/build}/bnn_tb"
mkdir -p "${OUT}"

run_one() {   # $@: -G options
   local name; name=$(echo "$@" | sed 's/-G//g; s/ /_/g; s/=//g')
   local dir="${OUT}/${name:-default}"
   mkdir -p "${dir}"
   if ! verilator --binary --timing --assert -j 0 -Wno-fatal -Wno-lint -Wno-style \
        --top-module tb_bnn_core --Mdir "${dir}/obj" "$@" \
        "${TB_DIR}/tb_bnn_core.sv" "${RTL_DIR}/bnn_core.sv" \
        "${RTL_DIR}/bnn_gearbox.sv" "${RTL_DIR}/bnn_popcount.sv" "${RTL_DIR}/bnn_buf_mem.sv" > "${dir}/build.log" 2>&1; then
      echo "BUILD FAILED  $*  (${dir}/build.log)"; return 1
   fi
   "${dir}/obj/Vtb_bnn_core" +verilator+seed+$RANDOM > "${dir}/sim.log" 2>&1
   local summary; summary=$(grep -E "^bnn_core" "${dir}/sim.log")
   if grep -q "^PASS" "${dir}/sim.log"; then
      echo "PASS  ${summary}"
   else
      echo "FAIL  ${summary:-$*}  (${dir}/sim.log)"; return 1
   fi
}

if [ $# -gt 0 ]; then run_one "$@"; exit $?; fi

fails=0
for df in 0 1; do
   for m in 1 2 4 8; do
      for n in 16 32 64 128 256; do
         run_one -GDATAFLOW=$df -GM=$m -GN=$n -GPC_PIPE=2 || fails=$((fails+1))
      done
   done
   for p in 0 1 3; do
      run_one -GDATAFLOW=$df -GM=4 -GN=128 -GPC_PIPE=$p || fails=$((fails+1))
   done
   run_one -GDATAFLOW=$df -GM=64 -GN=64 -GPC_PIPE=1 -GMAXG=2 || fails=$((fails+1))
done
# threshold interlock stress: short groups, deep popcount pipeline, no gaps
# (catches a missing interlock, checked by disabling it on purpose)
for df in 0 1; do
   run_one -GDATAFLOW=$df -GM=1 -GN=16 -GPC_PIPE=1 -GP_VALID=100 -GP_READY=100 -GMAXC=2 -GJOBS=200 || fails=$((fails+1))
done
# full output ready / no gaps (maximum throughput)
run_one -GDATAFLOW=0 -GM=8 -GN=64 -GP_VALID=100 -GP_READY=100 || fails=$((fails+1))
run_one -GDATAFLOW=1 -GM=8 -GN=64 -GP_VALID=100 -GP_READY=100 || fails=$((fails+1))
# second input stream (SPLIT) and WS input buffer (XBUF), N >= 64
for df in 0 1; do
   for mn in "-GM=1 -GN=64" "-GM=8 -GN=64" "-GM=4 -GN=128" "-GM=2 -GN=256"; do
      run_one -GDATAFLOW=$df $mn -GSPLIT=1 || fails=$((fails+1))
   done
done
for sp in 0 1; do
   for mn in "-GM=1 -GN=64" "-GM=8 -GN=64" "-GM=4 -GN=128" "-GM=2 -GN=256"; do
      run_one -GDATAFLOW=1 $mn -GSPLIT=$sp -GXBUF=1 || fails=$((fails+1))
   done
   # small buffer (full), no gaps
   run_one -GDATAFLOW=1 -GM=2 -GN=64 -GSPLIT=$sp -GXBUF=1 -GXB_DEPTH=16 -GMAXC=4 -GMAXG=5 || fails=$((fails+1))
   run_one -GDATAFLOW=1 -GM=8 -GN=64 -GSPLIT=$sp -GXBUF=1 -GP_VALID=100 -GP_READY=100 || fails=$((fails+1))
done
# WS weight prefetch (SPLIT), with and without input buffer
for xb in 0 1; do
   for mn in "-GM=1 -GN=64" "-GM=8 -GN=64" "-GM=4 -GN=128" "-GM=2 -GN=256" "-GM=16 -GN=64"; do
      run_one -GDATAFLOW=1 $mn -GSPLIT=1 -GXBUF=$xb -GWPRE=1 || fails=$((fails+1))
   done
   # interlock stress: one chunk per neuron, short groups, no gaps
   run_one -GDATAFLOW=1 -GM=1 -GN=64 -GSPLIT=1 -GXBUF=$xb -GWPRE=1 -GPC_PIPE=1 -GP_VALID=100 -GP_READY=100 -GMAXC=1 -GJOBS=200 || fails=$((fails+1))
   run_one -GDATAFLOW=1 -GM=8 -GN=64 -GSPLIT=1 -GXBUF=$xb -GWPRE=1 -GP_VALID=100 -GP_READY=100 || fails=$((fails+1))
done
# OS weight buffer (with and without SPLIT)
for sp in 0 1; do
   for mn in "-GM=1 -GN=64" "-GM=8 -GN=64" "-GM=4 -GN=128" "-GM=2 -GN=256" "-GM=16 -GN=64"; do
      run_one -GDATAFLOW=0 $mn -GSPLIT=$sp -GWBUF=1 || fails=$((fails+1))
   done
   # small buffer (full), interlock stress, no gaps
   run_one -GDATAFLOW=0 -GM=2 -GN=64 -GSPLIT=$sp -GWBUF=1 -GWB_DEPTH=16 -GMAXG=6 || fails=$((fails+1))
   run_one -GDATAFLOW=0 -GM=1 -GN=64 -GSPLIT=$sp -GWBUF=1 -GPC_PIPE=1 -GP_VALID=100 -GP_READY=100 -GMAXC=1 -GJOBS=200 || fails=$((fails+1))
   run_one -GDATAFLOW=0 -GM=8 -GN=64 -GSPLIT=$sp -GWBUF=1 -GP_VALID=100 -GP_READY=100 || fails=$((fails+1))
done
echo "----"
if [ ${fails} -eq 0 ]; then echo "ALL PASS"; else echo "${fails} configuration(s) FAILED"; exit 1; fi
