# bnn-accelerator

A configurable accelerator for binarized neural networks (BNN), integrated
into the [Edge-MPSoC](https://github.com/myay/Edge-MPSoC) (PicoRV32, AXI
crossbar, SRAMs, NPU wrapper with DMAs), with firmware that runs a
Fashion-MNIST BNN under FreeRTOS on the SoC.

The core follows the DAEBI architecture
([DAEBI](https://github.com/myay/DAEBI)): computing units with XNOR gates, a
popcount adder tree, accumulators and binarization. One layer job computes,
for every neuron `a` and input column `d`:

```
out[a][d] = popcount(XNOR(W[a], X[d])) > T[a]
```

The core is configurable in `M`, the number of computing units, and `N`, the
XNOR gates per unit; the default is 16 × 128. The dataflow is fixed:
weight stationary, inputs on their own stream with an input buffer, and
weight prefetch.

Next to the core, a **first-layer unit** computes the first layer of a BNN,
whose inputs are not binary: a 3×3 convolution of an 8-bit image with ±1
weights, optional 2×2 max-pooling and a threshold per channel, for images up
to 32 pixels wide and up to 64 channels. It uses the same DMAs and registers;
a mode register selects the kind of job.

> **Status: work in progress.** The accelerator with its first-layer unit,
> the SoC integration, the verification and the Fashion-MNIST firmware are
> complete and tested. A pooling unit after the core is next (see
> [Roadmap](#roadmap)).

## Repository layout

| Path | Content |
|---|---|
| `rtl/` | the accelerator: `bnn_accel.sv` (top level, fixed configuration), `bnn_core.sv`, first-layer unit `bnn_l1.sv`, descriptor generator, gearbox, popcount, buffer memory; `rtl/tb/` unit tests |
| `deps/Edge-MPSoC/` | the SoC as a git submodule, pinned to a fixed commit and **never modified** |
| `soc/` | overlay: the SoC files this repository replaces (top level, NPU wrapper, registers, testbenches, UVM scoreboard), each one a copy of the original with its changes |
| `soc/regs/` | register description (SystemRDL) and the generated register block and C header |
| `verification/` | UVM agents, sequences and tests of the accelerator; performance model |
| `sw/reference/` | the original Fashion-MNIST BNN in C++, unchanged |
| `sw/bnn/` | driver: job description, bit-exact software model of a job, hardware driver |
| `sw/fmnist/` | the network in integer arithmetic (plain C99, host and firmware) |
| `sw/tools/` | weight converter (any `M` × `N`) and the data-image generator of the testbench |
| `sw/host/` | host check: integer network vs. the original on all 10,000 test images |
| `firmware/` | FreeRTOS firmware (inference task, accelerator interrupt) and a layer-1 benchmark |
| `scripts/` | build and run scripts, regression, overlay check, register generation, dataset download |

### How the overlay works

The SoC files that need changes, such as the top level with the
accelerator parameters or the NPU wrapper with the new registers, are
copied into `soc/`. Each copy names its original file and the submodule
commit it was made from. They are listed in `scripts/overlay.txt`, and
`scripts/gen_filelists.py` builds the file lists from the submodule's list
with these files replaced. After moving the submodule pin,
`scripts/check_overlay.sh` reports which originals changed.

## Getting started

Clone with the submodule:

```
git clone --recursive https://github.com/myay/bnn-accelerator.git
```

Tools: Verilator 5 (tested with 5.052), Python 3, a host C/C++ compiler,
a RISC-V GCC for the firmware (tested with xPack `riscv-none-elf-gcc`
14.3), PeakRDL only to regenerate the registers, and UVM for the UVM tests
(`UVM_HOME`, see the UVM README of Edge-MPSoC).

| Task | Command |
|---|---|
| unit test of the core (grid of configurations) | `rtl/tb/run_tb.sh` |
| unit test of `bnn_accel` (core and first-layer jobs), all `M` × `N` | `rtl/tb/run_accel_tb.sh` |
| SoC regression (UVM, stub and several `M` × `N`) | `scripts/regress.sh` |
| one UVM test | `scripts/run.sh uvm M=8 N=256 +UVM_TESTNAME=npu_bnn_corner_test` |
| download Fashion-MNIST (checked by SHA-256) | `scripts/get_fashion_mnist.sh` |
| host check of the integer network | `make -C sw/host check M=16 N=128` |
| build the firmware and data images | `make -C firmware M=16 N=128 NIMG=10` |
| Fashion-MNIST on the SoC (parallel simulations) | `scripts/run_fmnist.sh irq 5` |
| regenerate the registers after an RDL change | `scripts/gen_regs.sh` |

## The Fashion-MNIST network on the SoC

The network (`sw/reference/`) has a 3×3 conv layer on the 8-bit image, a
binary 3×3 conv layer with 64 channels, and two fully connected layers. The
integer version in `sw/fmnist/` replaces every floating-point operation with
an integer threshold. It is **bit-exact** with the original on all 10,000
test images for every configuration tested (1×64 to 64×512), with 85.90%
accuracy, the same as the original.

| Step | Runs on |
|---|---|
| L1: conv 3×3 on the image, max-pool 2×2, threshold | accelerator: first-layer unit, 1 job |
| L4: binary conv 3×3, 64 → 64 channels, threshold | accelerator: 11 jobs, pixels grouped by border position |
| max-pool 2×2 on bits (OR) | CPU |
| L8: fully connected 3136 → 2048, threshold | accelerator: 1 job |
| L10: fully connected 2048 → 10, argmax | CPU |

The firmware runs the inference as a FreeRTOS task. While the accelerator
works, the task sleeps until the NPU interrupt, and a background task gets
the CPU.

### Results

These were measured in RTL simulation (Verilator) at 16 × 128 on the
first 5 test images, with a 100 MHz testbench clock and the interrupt
version of the firmware. All images give exactly the same outputs as the
host reference.

| Step | Layer 1 on the CPU | Layer 1 on the first-layer unit | Share (now) |
|---|---|---|---|
| L1 | 9,419,529 | **32,557** | 2.6% |
| L4 (accelerator + CPU packing) | 1,002,217 | 1,005,026 | 79.2% |
| max-pool (CPU) | 10,196 | 10,196 | 0.8% |
| L8 (accelerator) | 121,672 | 120,876 | 9.5% |
| L10 (CPU) | 99,552 | 99,875 | 7.9% |
| **Total** | **10,653,167** (106.5 ms) | **1,268,530** (12.7 ms) | |

- **The first-layer unit makes an inference 8.4× faster.** Its job takes
  about 4,000 cycles. The remaining 32,557 cycles of L1 are mostly the
  CPU copying the image to the Input SRAM and the result back, plus the
  interrupt.
- **Interrupt vs. polling:** polling is 6% faster (1,193,260 cycles), but
  then the CPU has no time for other tasks. With the interrupt, the
  background task gets about 195,000 cycles per image.
- **Layer 1 in software** (for comparison, bare metal): with subset-sum
  tables instead of 9 multiply-adds per channel, it takes 9.04M cycles
  instead of 51.0M (5.6×), with the same result.
- **Where the time goes now:**
  - L4 dominates: most of it is the CPU packing the 3×3 neighbourhood of
    every pixel into the input buffer, at about 9 cycles per instruction
    on PicoRV32.
  - The 11 short L4 jobs also cost about 6,000 cycles each for the
    interrupt and the task switch.
  - L8 is limited by the bus: its 819 KB of weights take about 102,000
    cycles over the 64-bit bus.

## Roadmap

1. ~~**First-layer unit**~~ (done): 3×3 convolution of 8-bit pixels with ±1
   weights, max-pool and threshold in hardware, next to the core: 1.27M
   cycles per image instead of 10.65M.
2. **Pooling unit** after the core (next): 2×2 max-pool of the output bits;
   layer 4 then needs a single weight block and 7 jobs.
3. **Manual**: technical reference, integration, software and
   verification guide (LaTeX).
4. **Later:** CV32E40P as a second CPU with its own local memory (TCM), running
   the inference.

## License

GPL-3.0, see `LICENSE`. The submodule Edge-MPSoC has its own license.

## Acknowledgement

Parts of this repository (RTL integration, verification, software, scripts and
documentation) were developed with the help of Claude (Anthropic), an AI
assistant, under the direction and review of the author.
