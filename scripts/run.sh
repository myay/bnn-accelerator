#!/bin/bash
# =============================================================================
# Builds and runs a SoC testbench with the BNN accelerator (Verilator).
#
#   scripts/run.sh [tb|uvm|fw] [M=<units>] [N=<gates>] [stub] [wf] [debug] [cov] [+plusargs]
#
#   tb     directed SoC testbench (soc/tb/soc_tb.sv): SRAM, data sampler,
#          BNN layer job, SPI                                       (default)
#   uvm    UVM testbench (soc/uvm/soc_uvm_tb.sv), test with +UVM_TESTNAME=...
#   fw     firmware testbench (soc/tb/soc_fw_tb.sv): PicoRV32 runs +FIRMWARE,
#          +DATA loads the Data SRAM (firmware/Makefile builds both)
#   M, N   configuration of the accelerator (default 16 x 128)
#   stub   NPU stub instead of the accelerator (uvm: the stub, status and
#          firmware tests of the SoC)
#   wf     waveform (dump.fst in the build folder; needs liblz4)
#   debug  RTL debug prints (DEBUG_PRINT)
#   cov    code coverage (blocks, branches, toggles) -> coverage.dat
#
# Examples:
#   scripts/run.sh
#   scripts/run.sh uvm +UVM_TESTNAME=npu_bnn_rand_test +NUM_JOBS=10
#   scripts/run.sh uvm M=8 N=256 +UVM_TESTNAME=npu_bnn_corner_test
#   scripts/run.sh uvm stub +UVM_TESTNAME=fw_test +FIRMWARE=deps/Edge-MPSoC/firmware/build/boot_test.hex
#   scripts/run.sh fw +FIRMWARE=build/fw/16x128/fmnist_rtos.hex +DATA=build/fw/16x128/fmnist_data_0_10.hex
#
# Build folder: build/<mode>_<M>x<N> (or build/<mode>_stub); BUILD=0 runs an
# existing build again, BUILD_ONLY=1 only builds. UVM needs UVM_HOME (see
# the UVM README of Edge-MPSoC).
# =============================================================================
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}" || exit 1

mode=tb
case "${1:-}" in tb|uvm|fw) mode="$1"; shift ;; esac

M=16; N=128; stub=0; wave=0
vflags=(); plusargs=()
for a in "$@"; do
   case "$a" in
      M=*)   M="${a#M=}" ;;
      N=*)   N="${a#N=}" ;;
      stub)  stub=1 ;;
      wf)    wave=1; plusargs+=(+WAVES); vflags+=(--trace-fst -DVM_TRACE_FST=1) ;;
      debug) vflags+=(-DDEBUG_PRINT) ;;
      cov)   vflags+=(--coverage-line --coverage-toggle "${ROOT}/deps/Edge-MPSoC/verification/uvm/code_coverage.vlt") ;;
      # the simulation runs in the build folder: relative program paths absolute
      +FIRMWARE=/*|+DATA=/*) plusargs+=("$a") ;;
      +FIRMWARE=*|+DATA=*)   plusargs+=("${a%%=*}=${ROOT}/${a#*=}") ;;
      +*)    plusargs+=("$a") ;;
      *)     echo "unknown option: $a (see the header of $0)"; exit 1 ;;
   esac
done

python3 scripts/gen_filelists.py build/filelists > /dev/null || exit 1
case "${mode}" in
   tb)  top=soc_tb;     filelists=(-f build/filelists/rtl.f)
        [ ${stub} = 1 ] && { echo "tb: the directed testbench tests the BNN accelerator (no stub)"; exit 1; }
        vflags+=(-GBnnM="${M}" -GBnnN="${N}") ;;
   fw)  top=soc_fw_tb;  filelists=(-f build/filelists/rtl.f -f build/filelists/fw.f)
        [ ${stub} = 1 ] && { echo "fw: use the UVM fw_test for the stub (scripts/run.sh uvm stub ...)"; exit 1; }
        vflags+=(-GBnnM="${M}" -GBnnN="${N}") ;;
   uvm) top=soc_uvm_tb; filelists=(-f build/filelists/rtl.f -f build/filelists/uvm.f)
        [ -n "${UVM_HOME:-}" ] || { echo "UVM_HOME is not set"; exit 1; }
        vflags+=(--coverage-user -DUVM_NO_DPI -GNpuBnn=$((1 - stub)) -GBnnM="${M}" -GBnnN="${N}") ;;
esac
cfg=$([ ${stub} = 1 ] && echo stub || echo "${M}x${N}")
obj="build/${mode}_${cfg}"

if [ "${BUILD:-1}" = 1 ]; then
   rm -rf "${obj}"
   printf "Mode: %s   Top: %s   Accelerator: %s   Build: %s\n" "${mode}" "${top}" "${cfg}" "${obj}"
   # -O2 for the C++ of the model: about 1.3x faster simulation than the default
   verilator --binary --timing --timescale 1ns/1ps --assert -j 0 -CFLAGS -O2 \
      "${vflags[@]}" \
      -Wno-fatal -Wno-CASTCONST -Wno-CONSTRAINTIGN -Wno-DECLFILENAME -Wno-REALCVT \
      -Wno-STMTDLY -Wno-UNDRIVEN -Wno-UNOPTFLAT -Wno-VARHIDDEN -Wno-WIDTH \
      --Mdir "${obj}" --top-module "${top}" "${filelists[@]}" > "${obj}.build.log" 2>&1 \
      || { grep -E "%Error" "${obj}.build.log" | head -20; echo "build failed: ${obj}.build.log"; exit 1; }
fi

[ "${BUILD_ONLY:-0}" = 1 ] && exit 0
cd "${obj}" || exit 1
"./V${top}" "${plusargs[@]}"
rc=$?
[ ${wave} = 1 ] && command -v surfer > /dev/null && surfer dump.fst &
exit ${rc}
