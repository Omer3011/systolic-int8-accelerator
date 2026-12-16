# Systolic-Array INT8 GEMM Accelerator

A weight-stationary (TPU-v1-style) systolic array for INT8×INT8→INT32 GEMM, written in synthesizable SystemVerilog. It is verified bit-exact and cycle-exact against Python reference models. The full accelerator (host port, on-chip buffers, tile controller, INT32 accumulation) runs complete tiled GEMMs in simulation, and it is placed and routed on a Lattice ECP5-85F with the open-source yosys/nextpnr flow.

## Status
| Phase | Content | State |
|---|---|---|
| 1 | Spec, NumPy golden model, cycle-accurate core model | ✅ 19/19 pytest |
| 2 | PE RTL + cocotb tests | ✅ 5/5 tests, 86,230 vectors, on Verilator and Icarus |
| 3 | Skew/deskew + parameterized core (4×4, 8×8, 16×16, 3×5) | ✅ bit-exact + cycle-exact, 6/6 mutants killed |
| 4 | Buffers, controller, top-level tiled GEMM | ✅ lock-step with top model, bit-exact, 18/18 mutants killed |
| 5 | Synthesis / P&R sweep (ECP5-85F + xc7 estimate) | ✅ 4×4–12×12 routed; 16×16 does not fit (see below) |
| 6 | Benchmarks: RTL cycle counts, projected throughput, CPU baselines | ✅ 12 GEMMs bit-exact; host cycles match the planner exactly |
| 7 | Optimizations: core input register stage, weight double-buffering, registered bank select | ✅ utilization 67–87% → 93–99.9% at 256³; Fmax +13–32%; 27/27 mutants killed |
| 8 | INT8 post-processing (bias, requantize, ReLU) in hardware; quantized digits MLP on the RTL | ✅ MLP bit-exact on the RTL at 4×4, 8×8, 12×12; 97.2% accuracy (float 97.5%); 35/35 mutants killed |
| 9 | Docs: architecture overview, results index; full regression from a fresh clone | ✅ all steps pass (40 min, `results/*.log`) |

No power numbers are reported: the open-source flow has no power estimator and there is no board. There is no FPGA board, so Fmax is nextpnr's post-route estimate, and accelerator time is a projection: RTL-simulated cycles ÷ that Fmax.

## Verified results (from `results/*.log`)
Unless a line says otherwise, the RTL tests run on the Phase 7 design (`DBUF=1, PIPE_IN=1`) **and** on the v1 configuration (`DBUF=0, PIPE_IN=0`). The PE and core also run with one and with two weight banks.

- **PE:** every output checked every cycle against a Python reference: all 65,536 (a, w) pairs, 693 corner vectors (including INT32 wrap), 20,000 fully random vectors and mid-stream reset. Passes on Verilator 5.032 and Icarus 12.
- **Core:** the RTL runs in lock-step with `model/cycle_model.py`, and `out_valid`/`out_c` are compared **every cycle**. Random GEMM tiles (uniform, extreme and sparse data, with random input bubbles): 1,000 at 4×4 and 300 each at 8×8, 16×16 and 3×5 on Verilator; 200 per size on Icarus. Every one is bit-exact against NumPy.
- **Latency:** measured as exactly `R + C − 1` cycles at every size. Single-tile time is exactly `2R + C + M − 2` (spec §3).
- **Accelerator (`accel_top`):** the RTL runs in lock-step with `model/accel_model.py`, a register-level model of the whole top level. Every cycle it compares `busy`, `done`, host read data and the internal controller/accumulator signals (core `in_valid`/`w_load`/`out_valid`, ACC write, both perf counters). Each run covers 60 random tiled GEMMs with M, K, N including non-multiples of the array size, run back-to-back on stale buffers; directed shapes; exact-capacity fills; host traffic while busy; reset mid-job; and zero-size jobs. All 8 tests pass at 4×4, 8×8, 12×12, 16×16, 3×5 and 1×4 on Verilator and at 4×4, 8×8 and 3×5 on Icarus, for both configurations (`results/rtl_*.log`). The other two configurations (DBUF only, PIPE_IN only) pass at 4×4. Every result is bit-exact against NumPy, and the hardware cycle counter equals the cycle recurrence in spec §4.4 exactly.
- **Testbench strength:** 35 injected bugs are all detected by a failing assertion (`scripts/mutation_check.sh`). The 8 post-processing bugs of Phase 8 are listed in that section; the 18 from Phases 3–4 are listed below. Phase 7 added nine: wrong weight bank in the PE, a load writing both banks, the skew dropping the tag, the tag not one edge early, no drain wait before reloading a bank, the in-flight limit ignored, M = 1 tiles streamed back to back (caught only at 1×4, so 1×4 is in the regression), the stream bank stuck, and the input-stage flag one edge early. Phases 3–4: Six are in the core: unsigned multiply, missing valid gate, 16-bit accumulator, skew off-by-one, reversed deskew, misaligned out_valid. Twelve are in the top level: write-first RAM, missing first-K clear, no read-modify-write, inter-tile drain one cycle short, `done` one cycle early, reversed weight order, stuck ACT/ACC base, host writes or start not blocked while busy, perf counter counting idle, wrong ACC bank select.
- **Lint:** clean under Verilator `-Wall`, Icarus `-g2012` and Yosys `hierarchy -check; proc; check -assert`, for every module and for `accel_top` at 1×1, 3×5, 8×8, 12×3 and 16×16.

Measured v1 single-tile utilization (cycle counts from RTL simulation, no weight double-buffering):

| Array | M=16 | M=64 |
|---|---|---|
| 4×4 | 61.5% (26 cyc) | 86.5% (74 cyc) |
| 8×8 | 42.1% (38 cyc) | 74.4% (86 cyc) |
| 16×16 | 25.8% (62 cyc) | 58.2% (110 cyc) |

Measured whole-accelerator utilization on multi-tile GEMMs (core-active cycles ÷ busy cycles, from the hardware perf counters; K = 4R, N = 4C, so 16 tiles), v1 → Phase 7:

| Array | M=16 | M=64 | MACs/cycle at M=64 (peak R·C) |
|---|---|---|---|
| 4×4 | 61.1% → 94.8% (419 → 270 cyc) | 86.3% → 98.7% (1187 → 1038 cyc) | 13.8 → 15.8 (16) |
| 8×8 | 41.9% → 79.0% (611 → 324 cyc) | 74.3% → 97.5% (1379 → 1050 cyc) | 47.5 → 62.4 (64) |
| 12×12 | 31.9% → 61.0% (803 → 420 cyc) | 65.2% → 96.4% (1571 → 1062 cyc) | 93.9 → 138.9 (144) |
| 16×16 | 25.7% → 49.6% (995 → 516 cyc) | 58.1% → 95.3% (1763 → 1074 cyc) | 148.7 → 244.1 (256) |

These cycles count from the start command to `done` and exclude the host's buffer load/unload over the 32-bit port. In v1 the weight-load bubble (R cycles per tile) and fill/drain (R+C−2) dominate for larger arrays. With double-buffering, tiles stream back to back once M ≥ 2R+C−2; only the first load and the final drain remain. At M = 16 the larger arrays still wait for the next bank to drain.

## Synthesis and place-and-route (Phase 5, `results/syn/summary.md`)
Target: Lattice LFE5U-85F-CABGA381. yosys 0.52 `synth_ecp5` then nextpnr-ecp5 0.9, with real placement and routing at a 100 MHz constraint and 3 seeds per configuration. Buffers are 3 × 1024 entries. `dsp` maps each PE multiplier to a MULT18X18D; `nodsp` forces LUT multipliers.

| Config | Fmax MHz, median (best) | LUT4 cells | FF | DSP | EBR |
|---|---|---|---|---|---|
| 4×4 dsp | 68.2 (72.0) | 1,697 (2%) | 1,640 | 16 / 156 | 12 / 208 |
| 8×8 dsp | 66.7 (69.0) | 3,874 (5%) | 5,064 | 64 / 156 | 24 / 208 |
| 12×12 dsp | 53.7 (58.1) | 7,035 (8%) | 10,666 | 144 / 156 | 36 / 208 |
| 16×16 dsp | P&R fails: needs 256 MULT18X18D, the device has 156 | | | | |
| 4×4 nodsp | 71.3 (71.4) | 7,058 (8%) | 1,640 | 0 | 12 / 208 |
| 8×8 nodsp | 71.0 (71.9) | 29,503 (35%) | 5,064 | 0 | 24 / 208 |
| 12×12 nodsp | 66.6 (67.6) | 71,506 (85%) | 10,666 | 0 | 36 / 208 |
| 16×16 nodsp | synthesis aborted: yosys ran out of memory under the 6 GB cap (WSL has ~7 GB) | | | | |

- **12×12 is the largest array that fits this device.** It fits either way: with DSPs (144 of 156) or with LUT multipliers (85% of logic). 16×16 does not fit with DSPs. With LUTs it would need roughly 1.8× the 12×12 logic, so it would not fit either. That last point is an extrapolation: its synthesis never finished, so it was not measured.
- **The 100 MHz target is not met.** In every v1 configuration the critical path is the same: activation block-RAM read (5.8 ns clock-to-out, output not registered) → operand mux → PE(0,0) multiplier → `p_out` register. Phase 7 removes this path (next section).
- **Fmax falls at 12×12 with DSPs.** 144 of the 156 DSPs are in use, and the likely cause is that the placer has to spread the multipliers across the die's fixed DSP columns. That has not been verified from the placement. LUT multipliers hold about 66–71 MHz.
- **Xilinx 7-series (resource estimate only: yosys `synth_xilinx`, no place-and-route, no timing):**
  - With DSPs: 16 / 64 / 144 / 256 DSP48E1 and 731 / 954 / 1,446 / 1,773 LUTs at 4×4 / 8×8 / 12×12 / 16×16.
  - Register counts are lower than on ECP5 because each DSP48E1 absorbs a PE's accumulator register.
- **Not reported:** power (the open-source flow has no power estimator), and host-I/O timing (no pin constraints, since there is no board).

## Benchmarks (Phase 6, `results/bench/summary.md`)
Cubic INT8 GEMMs (64³, 128³, 256³) run on the RTL (Verilator, 1024-entry buffers, the synthesized size) exactly as a host would drive them over the 32-bit port, one access per clock. GEMMs that don't fit the buffers are split into independent jobs by `model/blocking.py`; partial sums over K blocks are added on the host. Every result is bit-exact against NumPy, every job's hardware cycle counter matches the closed form, and the measured host cycles equal the planner's prediction exactly.

256³ (16.8 M MACs):

| Array | Jobs | Compute util. | MACs/cycle compute | MACs/cycle end-to-end | Fmax used | Projected GOPS compute / end-to-end (peak) |
|---|---|---|---|---|---|---|
| 4×4 | 64 | 86.5% | 13.8 | 10.4 | 71.3 MHz | 1.97 / 1.49 (2.28) |
| 8×8 | 32 | 74.4% | 47.6 | 27.3 | 71.0 MHz | 6.76 / 3.88 (9.09) |
| 12×12 | 24 | 67.2% | 96.8 | 39.2 | 66.6 MHz | 12.9 / 5.21 (19.2) |
| 16×16 (sim only, does not fit) | 8 | 73.5% | 188.3 | 58.7 | – | – |

Measured CPU baselines on the same machine (Ryzen 7 7730U, WSL2), 256³, compute-only: Python loops 0.018 GOPS, NumPy int32 0.87, C triple loop -O2 1.79, C vectorized -O3 -march=native 10.6, NumPy float32 OpenBLAS 52 (1 thread) / 261 (16 threads).

![256^3 GOPS](docs/bench_gops_256.png)

What the numbers say:
- **End-to-end, the host port dominates.** At 12×12 and 256³, the array is busy for 173 k cycles but the job takes 428 k: 60% of the time is spent moving operands and INT32 results over the 32-bit port, and every job reloads its operands. Result read-back alone is M·N words.
- **The best routed accelerator (12×12) beats the scalar CPU code but not tuned code.** Projected end-to-end it is 2.9× faster than the C triple loop and 6× faster than NumPy's integer matmul at 256³, but 2× slower than auto-vectorized C on one core and 10–50× slower than OpenBLAS SGEMM. That is the expected place for a 144-MAC array at 67 MHz against a 16-thread AVX2 CPU; peak is 19 GOPS.
- **Utilization falls with array size** (86% at 4×4 → 67% at 12×12) because each tile pays an R-cycle weight load and an R+C−2 drain, and buffer capacity caps how many rows (M) a job can stream.
- Phase 7 addresses the first two (next section). Fewer host transfers is not done yet.

## Optimizations (Phase 7, `results/syn/summary.md`, `results/bench/summary.md`)
Each optimization is a parameter of `accel_top`, so every step can be synthesized and simulated on its own. `DBUF=0, PIPE_IN=0` reproduces the v1 schedule cycle for cycle; the tests check this against the Phase 4 closed form. Design details are in spec §3 and §4.4.

1. **`PIPE_IN`: a register stage between the buffer read data and the core.** It breaks the v1 critical path (block-RAM read → PE(0,0) multiplier) and costs one cycle per job.
2. **`DBUF`: double-buffered weights.**
   - Each PE has two weight registers, and each activation carries a 1-bit tag naming its bank.
   - Tile *t+1*'s weights shift into the idle bank while tile *t* streams.
   - The controller became a load engine and a stream engine. Per-bank counters block a reload until the last activation using that bank has left the array.
3. **Registered bank select.**
   - The first version of DBUF put the bank mux directly in front of the multiplier. Synthesis showed this cancelled most of the PIPE_IN gain, for example 8×8 DSP fell back from 79.0 to 66.8 MHz.
   - The fix sends the tag one edge ahead of its activation, so each PE registers the selected weight.
   - It adds no latency and the arithmetic is unchanged.

Fmax, MHz (median of 3 nextpnr seeds; ECP5-85F; same flow as Phase 5). Each column adds one step. "–" means that combination was not synthesized.

| Config | v1 (Phase 5) | new RTL, v1 schedule | + PIPE_IN | + DBUF, mux before multiplier | + registered select (final) | Final best seed |
|---|---|---|---|---|---|---|
| 4×4 dsp | 68.2 | 68.8 | 86.7 | 82.3 | **90.0** | 92.1 |
| 8×8 dsp | 66.7 | 65.4 | 79.0 | 66.8 | **81.3** | 81.5 |
| 12×12 dsp | 53.7 | 56.7 | 67.5 | 53.6 | **60.5** | 61.9 |
| 4×4 nodsp | 71.3 | – | – | 84.5 | **87.0** | 87.2 |
| 8×8 nodsp | 71.0 | – | 84.0 | 75.7 | **83.5** | 84.3 |
| 12×12 nodsp | 66.6 | – | – | 69.8 | **79.9** | 84.8 |

Final resources (LUT4 / FF): 4×4 dsp 2,451 / 2,077; 8×8 dsp 5,761 / 6,341; 12×12 dsp 10,861 / 13,295; 4×4 nodsp 7,822; 8×8 nodsp 34,387 (41%); 12×12 nodsp 71,727 (85%). DSP and EBR use is unchanged from v1. The extra flip-flops are mostly the second weight bank and the registered weight: 16 per PE.

- **Where the critical path moved.**
  - 4×4: it is now the accumulator read-modify-write (ACC block-RAM read → adder → write data).
  - 8×8 and 12×12: it is the PE multiply-accumulate itself (weight or activation register → multiplier → 32-bit add → `p_out`).
  - Further Fmax gains therefore need a pipelined MAC (one more cycle of core latency) or a registered ACC read.
- **12×12 DSP is the exception.** It lands at 60.5 MHz, below the PIPE_IN-only build's 67.5 MHz. Its seeds spread widely (58.4–61.9 vs 57.1–68.6), and with 144 of 156 DSPs in use placement is tight. Throughput is still higher, because utilization rose from 67% to 93%. The cause was not investigated further.

256³ GEMM, v1 → Phase 7 (RTL-simulated cycles, all bit-exact; projected GOPS use the fastest routed configuration of each size):

| Array | Compute util. | Compute cycles | End-to-end cycles | Fmax MHz | Proj. GOPS compute | Proj. GOPS end-to-end |
|---|---|---|---|---|---|---|
| 4×4 | 86.5% → 99.9% | 1,212,608 → 1,049,472 | 1,606,080 → 1,442,944 | 71.3 → 90.0 | 1.97 → 2.88 | 1.49 → 2.09 |
| 8×8 | 74.4% → 99.7% | 352,352 → 262,976 | 614,624 → 525,248 | 71.0 → 83.5 | 6.76 → 10.66 | 3.88 → 5.34 |
| 12×12 | 67.2% → 93.3% | 173,344 → 124,816 | 428,464 → 379,936 | 66.6 → 79.9 | 12.9 → 21.5 | 5.21 → 7.05 |
| 16×16 (sim only) | 73.5% → 99.4% | 89,112 → 65,936 | 285,752 → 262,576 | – | – | – |

The 12×12 utilization stops at 93% because 256 is padded to 264. Compute throughput rose 46–67%, but end-to-end only 35–40%. The host port now dominates even more: at 12×12 the array is busy for 33% of the end-to-end time. Projected end-to-end, the 12×12 accelerator now reaches 0.67× the throughput of auto-vectorized C on one core (it was 0.49×), and OpenBLAS is still 7–37× faster.

![4x4 wavefront from RTL VCD](docs/waves/core_4x4_wavefront.png)

## INT8 post-processing and MLP demo (Phase 8, `results/mlp/`, `results/syn/summary.md`)
With `POSTPROC=1`, the result of the last K tile also goes through a 6-stage side pipeline per column (spec §4.5):
`out = clamp(((sat18((acc + bias) >>> pre) · mult) + round) >>> post, relu ? 0 : −128, 127)`.
The pipeline taps the accumulator write without changing it, so the array never stalls, the INT32 results stay readable, and the only cost is 6 extra drain cycles per job. Results land in an OUT buffer that packs 4 INT8 per 32-bit word, so reading them costs 4× fewer host reads. A BIAS buffer holds one INT32 bias per column for each N tile. The multiply is 18×16 bits, so it takes one DSP per column, and 12×12 still fits the 156 DSPs. `POSTPROC=0` gives exactly the Phase 7 design.

**Verification:**
- The register-level model and the RTL run in lock-step with post-processing jobs: random bias, multiplier, shifts and ReLU, plus saturation and extremes. Both the OUT bytes and the INT32 ACC are compared every cycle. Configurations: 4×4, 3×5, 1×4; `dpq` = 111, 000, 001, 110.
- Eight new injected bugs are all caught: no bias, truncate instead of round, no 18-bit saturation, ReLU ignored, unsigned multiply, bias row stuck, OUT written on every K tile, drain 1 cycle short. That makes 35/35.

**MLP demo.** sklearn `digits`: 8×8 images, 64 → 32 (ReLU) → 10. Stratified 80/20 split, 360 test images (`bench/mlp_train.py`, `model/mlp.py`, `tb/mlp_accel.py`).
- Per-tensor symmetric INT8 weights; inputs are the raw 0–16 pixels; biases are at accumulator scale.
- Layer 1 runs entirely on the accelerator: GEMM, bias, requantization (mult 50020, post-shift 22; effective scale within 1.1e-6 relative of the float scale) and ReLU. The host reads back the INT8 hidden layer.
- Layer 2 runs on the accelerator without post-processing. The host adds the 10 biases and takes the argmax.

| | Test accuracy |
|---|---|
| Float (sklearn) | 97.50% |
| INT8 integer reference (NumPy) | 97.22% (disagrees with float on 1 of 360 images) |
| RTL, 4×4 / 8×8 / 12×12 | 97.22%: every hidden activation and every logit bit-exact with the reference |

| Array | Accelerator busy cycles (360 images, both layers) | MACs/cycle while busy | Host-port cycles total |
|---|---|---|---|
| 4×4 | 54,960 | 15.5 | 74,718 |
| 8×8 | 14,592 | 58.4 | 33,927 |
| 12×12 | 7,824 | 109.0 | 27,519 |

All busy-cycle counts equal the spec §4.4 recurrence exactly (asserted per job). 852,480 MACs are padded to array multiples. As in Phase 6, the 32-bit host port dominates end-to-end time.

**Hardware cost** (ECP5-85F, DSP multipliers). Columns: Phase 7 design → + post-processing, first version (rounding add and shift in one stage) → + post-processing, final (add and shift split; 6 stages). Fmax is the median of 3 seeds.

| Array | Fmax MHz | LUT4 cells | FF | DSP | EBR |
|---|---|---|---|---|---|
| 4×4 | 90.0 → 77.3 → **85.3** | 2,451 → 6,798 → 5,547 | 2,077 → 2,882 → 3,065 | 16 → 20 | 12 → 18 |
| 8×8 | 81.3 → 69.6 → **76.7** | 5,761 → 14,275 → 11,654 | 6,341 → 7,826 → 8,149 | 64 → 72 | 24 → 36 |
| 12×12 | 60.5 → 53.3 → not re-run | 10,861 → 23,684 → – | 13,295 → 15,460 → – | 144 → 156 (all) | 36 → 54 |

- In the first version the critical path at 4×4 and 8×8 was inside the new pipeline: post-shift CSR → rounding add → 35-bit variable shift.
- Splitting that stage, and registering the rounding constant, cut the Fmax cost from 12–14% to 5–6% and the extra logic by about 30%. It costs one more drain cycle per job.
- The critical path has now left the post-processing logic. At 4×4 it is the ACC block-RAM read into the pipeline's first register; at 8×8 it is the PE multiply-accumulate, as in the Phase 7 design. The remaining gap at 8×8 (76.7 vs 81.3, best seeds 79.8 vs 81.5) is within the seed spread seen in Phase 7.
- 12×12 was not re-synthesized with the final pipeline (3 seeds take 2–3 h). Its first-version numbers come from 2 seeds: seed 3 was stopped after ~5 h in the router without converging. The log is kept (`results/syn/accel_12x12_dsp_d1p1q1/`).
- Before-fix synthesis numbers: `results/syn/summary_p8_combined_round.{md,json}`.
- The LUT-multiplier (nodsp) builds were not run with post-processing.

## Layout
- `docs/architecture.md`: block diagram, design decisions, verification approach, limitations
- `docs/results.md`: every headline number → the file that holds it → the command that regenerates it
- `docs/spec.md`: numerical contract, ports, cycle-by-cycle timing, protocol
- `rtl/`: `pe.sv`, `delay_line.sv`, `systolic_core.sv`, `sram_sdp.sv` (block RAM), `accel_top.sv` (host port, buffers, controller, accumulate, post-processing)
- `model/`: `golden.py` (bit-exact NumPy reference), `cycle_model.py` (core timing spec), `accel_model.py` (top-level timing spec), `driver.py` (host driver: address map, tiling, padding)
- `tb/`: `test_models.py`, `test_accel_model.py` (pytest); `test_pe.py`, `test_core.py`, `test_sram.py`, `test_accel.py` (cocotb); `run_rtl.py` (runner)
- `syn/`: `run_syn.sh` (one config: yosys → nextpnr ECP5 + xc7 estimate), `sweep.sh` (all configs), `collect.py` (→ `results/syn/summary.{md,json}`)
- `bench/`: `cpu_baselines.py` + `gemm_c.c` (CPU baselines), `report.py` (→ `results/bench/summary.{md,json}`, plot); RTL benchmark testbench `tb/bench_accel.py`; blocking planner `model/blocking.py`
- `model/mlp.py`, `bench/mlp_train.py`, `tb/mlp_accel.py`: quantized MLP, training (needs scikit-learn), RTL demo
- `scripts/`: `run_all.sh`, `lint.sh`, `mutation_check.sh`, `check_env.sh`, `vcd_wavefront.py`
- `results/`: logs behind every number above; `env.txt` holds the exact tool versions

## Reproduce
Toolchain (once, in WSL Ubuntu): `sudo apt install iverilog verilator yosys nextpnr-ecp5 fpga-trellis build-essential python3-venv python3-dev gtkwave`, then a venv at `~/.venvs/aiacc` with `pip install cocotb numpy pytest matplotlib`, and the symlink `~/ai-acc` pointing to this folder (its path contains a space).
```
wsl -d Ubuntu -- bash -lc "cd ~/ai-acc && bash scripts/run_all.sh"
wsl -d Ubuntu -- bash -lc "cd ~/ai-acc && RUN_SYN=1 JOBS=1 bash scripts/run_all.sh"   # + synthesis/P&R sweep (takes hours)
wsl -d Ubuntu -- bash -lc "cd ~/ai-acc && RUN_BENCH=1 bash scripts/run_all.sh"            # + benchmarks of the Phase 7 design (needs results/syn)
```
The MLP demo uses the committed `results/mlp/mlp_digits.npz`. To retrain it, run `python bench/mlp_train.py` with any Python that has scikit-learn (the WSL venv does not). The commands above were checked from a fresh `git clone` of this repository.

The synthesis sweep needs a lot of memory. Each tool is capped at `SYN_MEM_GB` (default 6). Use `JOBS=1` when WSL has 8 GB or less.
