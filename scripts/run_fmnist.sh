#!/bin/bash
# =============================================================================
# Fashion-MNIST inference on the SoC (firmware testbench), test images split
# into shards that run in parallel simulations.
#
#   scripts/run_fmnist.sh [irq|poll|cpu] [images] [shards] [first]
#     irq    accelerator, the task sleeps until the NPU interrupt   (default)
#     poll   accelerator, the task polls the write DMA status
#     cpu    layers 4 and 8 on the CPU (bit-exact model of the core)
#     images number of test images (default 10), from index first (default 0)
#     shards parallel simulations (default: one per image, at most 24)
#   M=8 N=256 scripts/run_fmnist.sh     another configuration (default 16 x 128)
#   BUILD=0 scripts/run_fmnist.sh ...   use the firmware, data images and
#                                       testbench already built (e.g. for
#                                       several variants at the same time)
#
# Builds the firmware and the data images (firmware/Makefile) and the
# testbench (scripts/run.sh fw), runs the shards, and prints the result of
# every image and the mean cycles per layer. Output: build/fmnist/<variant>_<M>x<N>/
# Exit code: 0 if every image gives the outputs of the host (bit-exact).
# =============================================================================
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}" || exit 1

variant=${1:-irq}
images=${2:-10}
first=${4:-0}
M=${M:-16}; N=${N:-128}
case "${variant}" in
   irq)  fw=fmnist_rtos ;;
   poll) fw=fmnist_rtos_poll ;;
   cpu)  fw=fmnist_rtos_cpu ;;
   *)    echo "variant: irq, poll or cpu"; exit 1 ;;
esac
shards=${3:-$(( images < 24 ? images : 24 ))}
[ "${shards}" -ge 1 ] && [ "${shards}" -le "${images}" ] || { echo "shards: 1 .. images"; exit 1; }
out="${ROOT}/build/fmnist/${variant}_${M}x${N}"
fwdir="${ROOT}/build/fw/${M}x${N}"
mkdir -p "${out}"

# ---- shards: as equal as possible, image ranges [f, f + n) ----
starts=(); counts=()
for ((s = 0; s < shards; s++)); do
   f=$(( first + s * images / shards ))
   n=$(( first + (s + 1) * images / shards - f ))
   starts+=("${f}"); counts+=("${n}")
done

# ---- firmware, data images, testbench ----
if [ "${BUILD:-1}" = 1 ]; then
   echo "Building firmware and ${shards} data image(s) (M=${M} N=${N}) ..."
   for ((s = 0; s < shards; s++)); do
      make -s -C firmware M="${M}" N="${N}" FIRST="${starts[s]}" NIMG="${counts[s]}" \
           > "${out}/make_${s}.log" 2>&1 || { cat "${out}/make_${s}.log"; exit 1; }
   done
   echo "Building the firmware testbench ..."
   BUILD_ONLY=1 scripts/run.sh fw M="${M}" N="${N}" > "${out}/build.log" 2>&1 || { tail "${out}/build.log"; exit 1; }
fi

# ---- runs (cycle limit: 25 M per image with the accelerator, 400 M on the CPU) ----
per=$([ "${variant}" = cpu ] && echo 400000000 || echo 25000000)
echo "Running ${images} image(s) in ${shards} simulation(s) ..."
for ((s = 0; s < shards; s++)); do
   echo "${s} ${starts[s]} ${counts[s]}"
done | xargs -P "${shards}" -L 1 bash -c '
   s=$0 f=$1 n=$2
   BUILD=0 scripts/run.sh fw M='"${M}"' N='"${N}"' +FIRMWARE='"${fwdir}/${fw}"'.hex \
      +DATA='"${fwdir}"'/fmnist_data_${f}_${n}.hex +MAX_CYCLES=$(( n * '"${per}"' )) \
      > '"${out}"'/shard_${s}.log 2>&1'

# ---- summary ----
python3 - "${out}" "${shards}" "${images}" <<'EOF'
import re, sys
out, shards, images = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rows, fails = [], []
img = re.compile(r"image (\d+): class (\d+), label (\d+), (as host|DIFFERENT FROM HOST), (\d+) cycles "
                 r"\(L1 (\d+), L4 (\d+), pool (\d+), L8 (\d+), L10 (\d+)\)")
for s in range(shards):
    log = open(f"{out}/shard_{s}.log").read()
    rows += [m.groups() for m in img.finditer(log)]
    if "[FW_TB] PASS" not in log:
        fails.append(s)
    for key in ("instructions per image", "jobs:"):
        m = re.search(r"\[FW\] (" + key + r".*)", log)
        if m and s == 0:
            print("shard 0:", m.group(1))
rows.sort(key=lambda r: int(r[0]))
with open(f"{out}/images.csv", "w") as f:
    f.write("image,class,label,as_host,cycles,l1,l4,pool,l8,l10\n")
    for r in rows:
        f.write(",".join([r[0], r[1], r[2], "1" if r[3] == "as host" else "0"] + list(r[4:])) + "\n")
n = len(rows)
same = sum(r[3] == "as host" for r in rows)
right = sum(r[1] == r[2] for r in rows)
if n:
    mean = [sum(int(r[k]) for r in rows) // n for k in range(4, 10)]
    print(f"{n} image(s): {same} as host, {right} correct; mean cycles per image {mean[0]}: "
          f"L1 {mean[1]}, L4 {mean[2]}, pool {mean[3]}, L8 {mean[4]}, L10 {mean[5]}")
print(f"per image: {out}/images.csv")
if fails or n != images or same != n:
    print(f"FAIL: {n} of {images} image(s) reported, {n - same} different, shards without PASS: {fails}")
    sys.exit(1)
print("PASS: all images bit-exact to the host")
EOF
