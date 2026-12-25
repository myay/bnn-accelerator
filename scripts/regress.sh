#!/bin/bash
# =============================================================================
# SoC regression of the BNN accelerator (UVM, Verilator).
#
# Builds the UVM testbench with the NPU stub and with the BNN accelerator in
# several configurations M x N, then runs (in parallel):
#   stub:   the SoC tests of Edge-MPSoC through the overlay (SRAM, NPU stub
#           smoke/corner/random, NPU and sampler status, the firmware tests
#           boot_test and freertos_demo when a RISC-V GCC is available)
#   M x N:  BNN smoke, corner and random tests (seeds 1..num_seeds)
# and prints one line per run and the merged functional coverage.
#
# Usage:  scripts/regress.sh [num_seeds] [stub_jobs] [bnn_jobs]
#         scripts/regress.sh            # 3 seeds, 20 stub jobs, 10 BNN jobs
#         CONFIGS="16x128" scripts/regress.sh 1 5 5
#         JOBS_PAR=8 scripts/regress.sh  # parallel runs (default 12)
# Output: build/regress/<run>/sim.log, coverage.dat
# Exit code: 0 if all runs pass.
# =============================================================================
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}" || exit 1

num_seeds=${1:-3}
num_jobs=${2:-20}
bnn_jobs=${3:-10}
configs="${CONFIGS:-16x128 4x64 8x256 64x512}"
out="${ROOT}/build/regress"
rm -rf "${out}"; mkdir -p "${out}"

# ---- 1. builds: stub -> build/uvm_stub, M x N -> build/uvm_<M>x<N> ----
for b in stub ${configs}; do
   echo "Building the UVM testbench (${b}) ..."
   if [ "${b}" = stub ]; then opt=(stub); else opt=(M="${b%x*}" N="${b#*x}"); fi
   if ! scripts/run.sh uvm "${opt[@]}" +UVM_TESTNAME=soc_sram_read_write_test +UVM_NO_RELNOTES \
        > "${out}/build_${b}.log" 2>&1 || [ ! -x "build/uvm_${b}/Vsoc_uvm_tb" ]; then
      echo "BUILD FAILED, see ${out}/build_${b}.log and build/uvm_${b}.build.log"; exit 1
   fi
done

# ---- 2. firmware of the SoC (stub tests), built outside the submodule ----
fw="${ROOT}/build/fw_soc"
if make -s -C deps/Edge-MPSoC/firmware BUILD="${fw}" > "${out}/firmware.log" 2>&1; then
   have_fw=1
else
   have_fw=0; echo "SoC firmware not built (RISC-V GCC missing? ${out}/firmware.log): firmware tests skipped"
fi

# ---- 3. the runs: name, build, plusargs ----
runs=("soc_sram      stub +UVM_TESTNAME=soc_sram_read_write_test"
      "npu_smoke     stub +UVM_TESTNAME=npu_stub_smoke_test"
      "npu_corner    stub +UVM_TESTNAME=npu_stub_corner_test"
      "npu_status    stub +UVM_TESTNAME=npu_status_test"
      "ds_status     stub +UVM_TESTNAME=sampler_status_test")
for s in $(seq 1 "${num_seeds}"); do
   runs+=("npu_rand_s$s  stub +UVM_TESTNAME=npu_stub_rand_test +NUM_JOBS=${num_jobs} +verilator+seed+$s")
done
if [ ${have_fw} = 1 ]; then
   runs+=("fw_boot       stub +UVM_TESTNAME=fw_test +FIRMWARE=${fw}/boot_test.hex"
          "fw_freertos   stub +UVM_TESTNAME=fw_test +FIRMWARE=${fw}/freertos_demo.hex")
fi
for b in ${configs}; do
   runs+=("bnn${b}_smoke  ${b} +UVM_TESTNAME=npu_bnn_smoke_test"
          "bnn${b}_corner ${b} +UVM_TESTNAME=npu_bnn_corner_test"
          "bnn${b}_status ${b} +UVM_TESTNAME=npu_bnn_status_test")
   for s in $(seq 1 "${num_seeds}"); do
      runs+=("bnn${b}_rand_s$s ${b} +UVM_TESTNAME=npu_bnn_rand_test +NUM_JOBS=${bnn_jobs} +verilator+seed+$s")
   done
done

# ---- 4. run each in its own folder (coverage.dat is written to the cwd) ----
run_one() {   # name build plusargs...
   local name=$1 build=$2; shift 2
   mkdir -p "${out}/${name}"
   (cd "${out}/${name}" && "${ROOT}/build/uvm_${build}/Vsoc_uvm_tb" "$@" +UVM_NO_RELNOTES > sim.log 2>&1)
   local log="${out}/${name}/sim.log" result=FAIL details
   if grep -q "UVM Report Summary" "${log}" && grep -q "^UVM_ERROR :    0" "${log}" &&
      grep -q "^UVM_FATAL :    0" "${log}"; then result=PASS; fi
   details=$(grep -ohE "[0-9]+ job\(s\) checked: .*|[0-9]+ status check\(s\), [0-9]+ failed|firmware exit code [0-9]+" "${log}" | tail -1)
   printf "%-22s %-6s %s\n" "${name}" "${result}" "${details:--}"
}
export -f run_one
export out ROOT
printf "\n%-22s %-6s %s\n" "run" "result" "details"
printf '%s\n' "${runs[@]}" | xargs -P "${JOBS_PAR:-12}" -I{} bash -c 'run_one {}' | sort > "${out}/summary.log"
cat "${out}/summary.log"

# ---- 5. merged functional coverage of all runs ----
echo
python3 scripts/cov_report.py "${out}"/*/coverage.dat | tail -60

fails=$(grep -c " FAIL " "${out}/summary.log")
echo
if [ "${fails}" -eq 0 ]; then
   echo "REGRESSION PASSED (${#runs[@]} runs)"
else
   echo "REGRESSION FAILED (${fails} of ${#runs[@]} runs), logs in ${out}/<run>/sim.log"; exit 1
fi
