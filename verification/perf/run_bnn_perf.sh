#!/bin/bash
# =============================================================================
# BNN core performance in the SoC for one layer (DAEBI workload), see
# bnn_perf_tb.sv. Builds one simulation per configuration (in parallel).
#
# Usage:  verification/perf/run_bnn_perf.sh            grid (OS/WS x M x N), baseline SoC
#         verification/perf/run_bnn_perf.sh 0 8 64     one configuration (dataflow M N)
#         verification/perf/run_bnn_perf.sh 1 8 64 1 1 1 0 ... with SPLIT XBUF WPRE WBUF
#         verification/perf/run_bnn_perf.sh variants   variants of the memory system
# Output: build/bnn_perf/<config>/sim.log, summary in build/bnn_perf/perf.csv
# =============================================================================
set -uo pipefail

DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${DIR}/../.." && pwd)"
OUT="${BUILD_DIR:-${REPO}/build}/bnn_perf"
JOBS="${PERF_JOBS:-8}"
mkdir -p "${OUT}"

# filelist of the SoC without test benches and UVM
FL="${OUT}/sources_perf.f"
grep -v -E "uvm|soc_tb\.sv|cpu_bfm_if" "${REPO}/sources.f" | sed "s#^\./#${REPO}/#; s#+incdir+\./#+incdir+${REPO}/#; s#+incdir+\([a-z]\)#+incdir+${REPO}/\1#" > "${FL}"

run_one() {   # dataflow M N [SPLIT XBUF WPRE WBUF]
   local df=$1 m=$2 n=$3 sp=${4:-0} xb=${5:-0} wp=${6:-0} wb=${7:-0}
   local dir="${OUT}/df${df}_m${m}_n${n}"
   [ "${sp}${xb}${wp}${wb}" != "0000" ] && dir="${dir}_s${sp}_x${xb}_w${wp}_b${wb}"
   mkdir -p "${dir}"
   ( cd "${dir}" && verilator --binary --timing -j 4 -Wno-fatal -Wno-lint -Wno-style -Wno-UNOPTFLAT \
        +define+NPU_NO_DEBUG_PRINTS --timescale 1ns/1ps \
        --top-module bnn_perf_tb -GM=${m} -GN=${n} -GDATAFLOW=${df} -GSPLIT=${sp} -GXBUF=${xb} -GWPRE=${wp} -GWBUF=${wb} \
        --Mdir obj "${REPO}/config.vlt" -f "${FL}" "${DIR}/bnn_perf_tb.sv" > build.log 2>&1 \
     && ./obj/Vbnn_perf_tb > sim.log 2>&1 ) || { echo "FAILED df=${df} M=${m} N=${n} (${dir})"; return 1; }
   grep "^PERF," "${dir}/sim.log" || { echo "NO RESULT df=${df} M=${m} N=${n} (${dir}/sim.log)"; return 1; }
}

if [ $# -ge 3 ]; then run_one "$@"; exit $?; fi

if [ "${1:-}" = "variants" ]; then
   rm -f "${OUT}"/var_*.csv
   # candidates of the exploration (dataflow M N SPLIT XBUF)
   for cfg in "0 8 64 0 0 0" "0 8 64 1 0 0" "0 8 64 0 0 0 1" "0 8 64 1 0 0 1" "0 8 128 0 0 0 1" "0 4 64 0 0 0 1" "1 8 64 0 0 0" "1 8 64 1 0 0" "1 8 64 0 1 0" "1 8 64 1 1 0" \
              "1 8 64 1 0 1" "1 8 64 1 1 1" \
              "1 8 128 0 0 0" "1 8 128 1 0 0" "1 8 128 0 1 0" "1 8 128 1 1 0" "1 8 128 1 0 1" "1 8 128 1 1 1"; do
      while [ "$(jobs -rp | wc -l)" -ge "${JOBS}" ]; do sleep 5; done
      run_one ${cfg} > "${OUT}/var_$(echo ${cfg} | tr ' ' _).csv" &
   done
   wait
   grep -h "^PERF_HDR" "${OUT}"/df*/sim.log | head -1 | sed 's/^PERF_HDR,//'
   cat "${OUT}"/var_*.csv | grep "^PERF," | sed 's/^PERF,//'
   exit 0
fi

: > "${OUT}/perf.csv"
for df in 0 1; do
   for n in 64 128 256 512; do
      for m in 1 2 4 8; do
         while [ "$(jobs -rp | wc -l)" -ge "${JOBS}" ]; do sleep 5; done
         run_one ${df} ${m} ${n} >> "${OUT}/perf.csv" &
      done
   done
done
wait
grep -h "^PERF_HDR" "${OUT}"/df*/sim.log | head -1 | sed 's/^PERF_HDR,//' > "${OUT}/perf_sorted.csv"
grep -h "^PERF," "${OUT}/perf.csv" | sed 's/^PERF,//' | sort -t, -k2,2 -k4,4n -k3,3n >> "${OUT}/perf_sorted.csv"
cat "${OUT}/perf_sorted.csv"
grep -v "^PERF," "${OUT}/perf.csv" || true
