#!/bin/bash
# =============================================================================
# Unit test of bnn_accel (core + descriptor generators, pooling unit,
# first-layer unit, fixed configuration)
# over all configurations M x N, with Verilator.
#
# Usage:  rtl/tb/run_accel_tb.sh                 full grid (parallel)
#         rtl/tb/run_accel_tb.sh -GM=8 -GN=256    one configuration
#         JOBS_PAR=8 rtl/tb/run_accel_tb.sh       number of parallel builds
# Output: build/accel_tb/<config>/ (build and simulation log per configuration),
#         one PASS/FAIL line per configuration, summary at the end.
# Exit code: 0 if all configurations pass.
# =============================================================================
set -uo pipefail

TB_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RTL_DIR="$(cd "${TB_DIR}/.." && pwd)"
ROOT="$(cd "${RTL_DIR}/.." && pwd)"
OUT="${BUILD_DIR:-${ROOT}/build}/accel_tb"
mkdir -p "${OUT}"

run_one() {   # $@: -G options
   local name; name=$(echo "$@" | sed 's/-G//g; s/ /_/g; s/=//g')
   local dir="${OUT}/${name:-default}"
   rm -rf "${dir}"; mkdir -p "${dir}"
   if ! verilator --binary --timing --assert -j 2 -Wno-fatal -Wno-lint -Wno-style \
        --top-module tb_bnn_accel --Mdir "${dir}/obj" "$@" \
        "${TB_DIR}/tb_bnn_accel.sv" "${RTL_DIR}/bnn_accel.sv" "${RTL_DIR}/bnn_core.sv" \
        "${RTL_DIR}/bnn_desc_gen.sv" "${RTL_DIR}/bnn_l1.sv" "${RTL_DIR}/bnn_win.sv" "${RTL_DIR}/bnn_ostage.sv" "${RTL_DIR}/bnn_gearbox.sv" "${RTL_DIR}/bnn_popcount.sv" \
        "${RTL_DIR}/bnn_buf_mem.sv" > "${dir}/build.log" 2>&1; then
      echo "BUILD FAILED  $*  (${dir}/build.log)"; return 1
   fi
   "${dir}/obj/Vtb_bnn_accel" +verilator+seed+$((RANDOM + 1)) > "${dir}/sim.log" 2>&1
   local summary; summary=$(grep -E "^bnn_accel" "${dir}/sim.log")
   if grep -q "^PASS" "${dir}/sim.log"; then
      echo "PASS  ${summary}"
   else
      echo "FAIL  ${summary:-$*}  (${dir}/sim.log)"; return 1
   fi
}
export -f run_one
export TB_DIR RTL_DIR OUT

if [ $# -gt 0 ]; then run_one "$@"; exit $?; fi

configs=()
# every configuration: random gaps and back-pressure
for m in 1 2 4 8 16 32 64; do
   for n in 64 128 256 512; do
      configs+=("-GM=$m -GN=$n")
   done
done
# no gaps, no back-pressure (maximum throughput), full descriptor rate
for mn in "-GM=1 -GN=64" "-GM=16 -GN=128" "-GM=64 -GN=512"; do
   configs+=("$mn -GP_VALID=100 -GP_READY=100 -GP_DESC=100 -GJOBS=30")
done
# heavy back-pressure on output and descriptors, sparse input
for mn in "-GM=4 -GN=64" "-GM=16 -GN=128"; do
   configs+=("$mn -GP_VALID=30 -GP_READY=20 -GP_DESC=20 -GJOBS=20")
done
# many short jobs: one chunk per neuron, one group (interlocks, job turnaround)
for mn in "-GM=1 -GN=64" "-GM=16 -GN=128"; do
   configs+=("$mn -GMAXC=1 -GMAXG=1 -GMAXD=2 -GP_VALID=100 -GP_READY=100 -GP_DESC=100 -GJOBS=200")
done

# first-layer jobs only: one lane (64 passes), widest core, no gaps, heavy back-pressure
configs+=("-GM=1 -GN=64 -GP_L1=100 -GJOBS=8")
configs+=("-GM=64 -GN=512 -GP_L1=100 -GJOBS=30")
configs+=("-GM=16 -GN=128 -GP_L1=100 -GP_VALID=100 -GP_READY=100 -GP_DESC=100 -GJOBS=40")
configs+=("-GM=8 -GN=64 -GP_L1=60 -GP_VALID=30 -GP_READY=20 -GP_DESC=20 -GJOBS=20")

# layer jobs with the window unit and the output stage only: one bit per
# field, one field per word, no gaps, heavy back-pressure, many short jobs
configs+=("-GM=1 -GN=64 -GP_L1=0 -GP_WIN=100 -GP_FMAP=100 -GJOBS=30")
configs+=("-GM=64 -GN=512 -GP_L1=0 -GP_WIN=100 -GJOBS=30")
configs+=("-GM=16 -GN=128 -GP_L1=0 -GP_WIN=100 -GP_VALID=100 -GP_READY=100 -GP_DESC=100 -GJOBS=60")
configs+=("-GM=8 -GN=64 -GP_L1=0 -GP_WIN=100 -GP_VALID=30 -GP_READY=20 -GP_DESC=20 -GJOBS=30")
configs+=("-GM=4 -GN=256 -GP_L1=0 -GP_WIN=50 -GP_FMAP=100 -GJOBS=60")
configs+=("-GM=4 -GN=128 -GP_FMAP=100 -GP_WIN=0 -GMAXC=1 -GMAXG=2 -GMAXD=9 -GP_VALID=100 -GP_READY=100 -GP_DESC=100 -GJOBS=300")

log="${OUT}/summary.log"
printf '%s\n' "${configs[@]}" | xargs -P "${JOBS_PAR:-12}" -I{} bash -c 'run_one {}' | sort | tee "${log}"
fails=$(grep -cv "^PASS" "${log}")
echo "----"
if [ "${fails}" -eq 0 ]; then echo "ALL PASS (${#configs[@]} configurations)"; else echo "${fails} of ${#configs[@]} configuration(s) FAILED"; exit 1; fi
