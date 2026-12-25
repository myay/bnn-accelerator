# BNN core

Binary neural network layer accelerator for the NPU wrapper, after the DAEBI architecture ([DAEBI](https://github.com/myay/DAEBI): computing units with XNOR gates, popcount adder tree, accumulator, binarization), written as parameterizable SystemVerilog.

One job computes one layer: for every neuron `a` and input column `d`

```
out[a][d] = popcount(XNOR(W[a], X[d])) > T[a]
```

`W[a]` and `X[d]` have `beta` bits, `T[a]` is the threshold on the popcount (from batch normalization). Padding (`beta` not a multiple of `N`, `alpha` not a multiple of `M`) is done by software: pad weights and inputs with equal bits and add the padding to `T`.

## Files

| File | Content |
|---|---|
| `bnn_core.sv` | sequencer (OS or WS), operand registers, `M` PEs, accumulators, binarization, output packer |
| `bnn_popcount.sv` | popcount as a balanced adder tree, register after every `PC_PIPE` levels |
| `bnn_desc_gen.sv` | read-DMA descriptor generator for a layer job (memory layout below) |
| `bnn_gearbox.sv` | 64-bit stream words to `N`-bit chunks (`N` < 64: several chunks per word, `N` > 64: several words per chunk) |
| `bnn_buf_mem.sv` | single-port buffer memory (operand buffers), behaves like an SRAM macro; ASIC: `asic/ihp130/sram/bnn_buf_mem_ihp.sv` (`RM_IHPSG13_1P_256x64`) |
| `tb/tb_bnn_core.sv` | self-checking unit test (golden model, random layers, random gaps and back-pressure) |
| `tb/run_tb.sh` | unit test over a grid of configurations |

## Parameters

| Parameter | Meaning | Values |
|---|---|---|
| `M` | computing units (PEs) in parallel | divides 64 (1, 2, 4, ..., 64) |
| `N` | XNOR gates per PE | 16, 32, 64, 128, 256, 512 |
| `DATAFLOW` | 0 = output stationary (OS), 1 = weight stationary (WS) | 0, 1 |
| `R` | WS: accumulators per PE = max. input columns per job | e.g. 64 |
| `PC_PIPE` | popcount pipeline: register after every `PC_PIPE` adder levels | 0 (none), 1, 2, ... |
| `BETA_MAX` | OS: input buffer, max. bits per neuron | e.g. 1024 |
| `SPLIT` | inputs on their own stream `sx_*` (second read DMA, own SRAM); `s_*` then carries thresholds and weights | 0, 1 (`N` >= 64) |
| `XBUF`, `XB_DEPTH` | WS: input buffer; the inputs of a job are read once (with group 0) and replayed for the other groups (`C * D <= XB_DEPTH`) | 0, 1; 256 |
| `WBUF`, `WB_DEPTH` | OS: weight buffer, `M` lanes of `N` bits; the weight block is read once (with column 0), then one row per cycle: one step per cycle instead of one per `M` cycles (`G * (C + 1) <= WB_DEPTH`) | 0, 1; 256 |
| `WPRE` | WS with `SPLIT`: weight prefetch; a weight loader fills a second weight register set while the units compute, swapped at the first input of the next chunk | 0, 1 |

In the SoC they are set in `modules/soc_top/soc.sv` and passed through `modules/npu_wrapper/npu_wrapper.sv` (`BnnM`, `BnnN`, `BnnDataflow`, `BnnR`, `BnnPcPipe`, `BnnSplit`, `BnnXbuf`, `BnnWpre`, `BnnWbuf`; `NpuCore = "STUB"` selects the old +1 placeholder). `BnnSplit = 1` also adds the input SRAM (8 KB at `0x1001_0000`, crossbar target 4) and a second NPU master port with its own read DMA (crossbar 6 x 5).

## Pipeline

```
chunk -> registers (X, W[M], T banks) -> fire -> XNOR + popcount (PC_PIPE stages)
      -> [WS: accumulator read, -T] -> accumulate (OS: + threshold on the first chunk)
      -> [WS: output register] -> pack
```

WS keeps `R` accumulators per PE; reading one of them (`R`:1 multiplexer), adding, comparing and writing back in one cycle limited the clock (118 MHz instead of 143 MHz in the layout). WS therefore has two more stages:
- **accumulator read stage**: reads the accumulator of the step one stage earlier, together with the start value `-T` on the first chunk (the threshold bank stays protected by the interlock until the accumulate stage). No forwarding is needed: two steps on the same accumulator are at least two cycles apart (assertion `a_acc_gap`).
- **output register**: the output bits are registered before the packer, so adder, comparison and the packer shift are not in one cycle (with only the read stage, the layout reached 126 MHz; this was the next critical path).
- **one-hot accumulator select**: the index of the accumulator is decoded one stage earlier and registered as a one-hot vector (`R` bits). The `R`:1 multiplexer is then an AND-OR: one select bit drives only `M * ACC_W` gates. With a binary index, the buffer tree of the select bits alone took about 4.7 ns (layout: 131-137 MHz). The write enables of the accumulators use the same vector one stage later (assertions `a_rd_oh`, `a_wr_oh`).
- **registered bank flags**: the interlock flag "threshold bank still in use" (`inflight != 0`) is a register, computed from the next counter value, so the ready path (ready -> take -> load enable of all weight registers) has no comparison (with `WPRE` this path limited the layout to 120 MHz; assertion `a_busy`). With `WPRE` the sequencer never loads thresholds, so its interlock is off; the weight loader checks the bank instead.

## Data in memory and stream format

Weights, thresholds and inputs are stored **once** in the data SRAM. The descriptor generator `bnn_desc_gen.sv` (in the NPU wrapper) issues the read-DMA transfers in the order of the dataflow, so the re-reads of the dataflow become bus traffic, not memory. `C` = chunks of `N` bits per neuron (`beta / N`), `G` = neuron groups (`alpha / M`), `D` = input columns, `TC` = `ceil(16 * M / N)` threshold chunks per group (16-bit thresholds, `N / 16` per chunk).

| | Layout in memory |
|---|---|
| Weight block (both dataflows) | for g: `TC` threshold chunks, then for c: for i: `W[g*M+i][c]` |
| Inputs, OS | for d: for c: `X[d][c]` (column by column) |
| Inputs, WS | for c: for d: `X[d][c]` (chunk-major) |

| Dataflow | Read transfers (descriptor generator) | Stream into the core | Output bits (M per step) |
|---|---|---|---|
| OS | for d: input column d, then the whole weight block | for d: `X[d][0..C-1]` (input buffer); for g: thresholds, for c: `W[g*M+0..M-1][c]` | for d: for g: M bits |
| WS | for g: for c: weights of group g for chunk c (with the thresholds before c = 0), then chunk c of all inputs | for g: thresholds, for c: `W[g*M+0..M-1][c]`, `X[0..D-1][c]` | for g: for d: M bits |

- OS reads the weight block once per input column, WS reads the inputs once per neuron group: the weight writes of the DAEBI analysis (OS vs. WS) appear on the SoC bus.
- OS keeps one input column in the core (`BETA_MAX` bits, `C * N <= BETA_MAX`), as the input broadcast of DAEBI.
- `SPLIT`: the same order, but the input chunks come on the second stream (the descriptor generator then runs twice, once for the weights, once for the inputs). `XBUF`: the inputs of groups 1..G-1 are not sent. `WBUF`: the weight block is sent for column 0 only.
- With the generator all transfers must be whole 64-bit words (`N >= 64`). Without the generator (CPU programs one read transfer) any `N` from 16 works, with the stream already in this order in memory.
- Output bits are packed into 64-bit words, LSB first; the last word of a job is padded with zeros and carries `last`.
- The threshold initializes the accumulator (`acc = popcount - T` on the first chunk), so the binarization is just `acc > 0`. Two threshold banks (alternating per group) let the next group load while the previous one is still in the pipeline; an interlock stalls only if a bank is still in use.

## Registers (NPU wrapper, base `0x4000_0000`)

| Offset | Register | Content |
|---|---|---|
| `0x18` | `REG_BNN_CHUNKS` | `C` |
| `0x1C` | `REG_BNN_GROUPS` | `G` |
| `0x20` | `REG_BNN_COLS` | `D` (WS: at most `R`) |
| `0x24` | `REG_BNN_STATUS` | bit 0 busy, bits [31:16] completed jobs |
| `0x28` | `REG_BNN_WADDR` | address of the weight block |
| `0x2C` | `REG_BNN_XADDR` | address of the inputs |
| `0x30` | `REG_BNN_CTRL` | bit 0: start a layer job |

A job: weight block and inputs in the data SRAM; set `C`, `G`, `D` and the two addresses; start the write DMA (result address, length in bytes); write `REG_BNN_CTRL.start`; wait until the job counter increases. Example: the BNN test in `modules/soc_top/soc_tb.sv`.

## Tests

```bash
modules/bnn_core/tb/run_tb.sh                              # grid: OS/WS, M, N, PC_PIPE, memory variants (102 configurations)
modules/bnn_core/tb/run_tb.sh -GM=8 -GN=128 -GDATAFLOW=1   # one configuration
```

- Every configuration runs 50 random layers (200 for the stress cases); all output bits are compared with the golden model, including padding bits and `last`.
- Assertions (SVA): output data stable while not accepted, WS column limit, non-zero layer size.
- Mutation checks (a test that never fails proves nothing), each change made on purpose must make the test fail:
  - threshold interlock disabled: only the stress configuration (`M` = 1, `N` = 16, deepest popcount pipeline, no gaps) fails; the random configurations alone did not find it;
  - WS accumulator read from the wrong stage; input buffer read pointer not restarted per group; weight loader interlock disabled; wrong threshold bank at the prefetch swap; weight buffer thresholds into the wrong bank; weight buffer reader not restarted per column; threshold interlock or weight loader interlock without the bank flag; one-hot read or write select one stage off.
- Assertions also check the buffer sizes (`a_xbuf_depth`, `a_wbuf_depth`), the accumulator gap (`a_acc_gap`), the one-hot selects (`a_rd_oh`, `a_wr_oh`) and the bank flags (`a_busy`).
- SoC level: `soc_tb` runs one layer through DMA, core and DMA (checked with OS and WS, `N` = 16, 64, 128, and with `BnnSplit`, `BnnXbuf`, `BnnWpre`, `BnnWbuf`; e.g. `-GBnnDataflow=1 -GBnnSplit=1 -GBnnWpre=1` for the top module `soc_tb`).
- Performance in the SoC: `verification/perf/run_bnn_perf.sh` (grid) and `run_bnn_perf.sh variants` (memory system and buffers).
- UVM in the SoC (the five layout candidates: OS 8/64, WS 8/64, WS 8/128 split+xbuf+wpre, WS 16/64 split+wpre, WS 16/128 split+xbuf+wpre): e.g. `./run_soc_tb.sh uvm bnn_ws8x64 +UVM_TESTNAME=npu_bnn_rand_test`, all of them with `verification/uvm/scripts/regress.sh`; random and directed layer jobs through CPU BFM, DMAs, crossbar and SRAMs, reference model, coverage and regression, see `verification/uvm/README.md` ("Example: the BNN core").
