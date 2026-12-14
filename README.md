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
| 7 | Optimizations (BRAM output register, weight double-buffering, …) | next |
| 8–9 | MLP demo, docs | – |

No power numbers are reported: the open-source flow has no power estimator and there is no board. There is no FPGA board, so Fmax is nextpnr's post-route estimate, and accelerator time is a projection: RTL-simulated cycles ÷ that Fmax.

## Verified results so far (from `results/*.log`)
- **PE:** every output checked every cycle against a Python reference: all 65,536 (a, w) pairs, 693 corner vectors (including INT32 wrap), 20,000 fully random vectors and mid-stream reset. Passes on Verilator 5.032 and Icarus 12.
- **Core:** the RTL runs in lock-step with `model/cycle_model.py`, and `out_valid`/`out_c` are compared **every cycle**. Random GEMM tiles (uniform, extreme and sparse data, with random input bubbles): 1,000 at 4×4 and 300 each at 8×8, 16×16 and 3×5 on Verilator; 200 per size on Icarus. Every one is bit-exact against NumPy.
- **Latency:** measured as exactly `R + C − 1` cycles at every size. Single-tile time is exactly `2R + C + M − 2` (spec §3).
- **Accelerator (`accel_top`):** the RTL runs in lock-step with `model/accel_model.py`, a register-level model of the whole top level. Every cycle it compares `busy`, `done`, host read data and the internal controller/accumulator signals (core `in_valid`/`w_load`/`out_valid`, ACC write, both perf counters). Each run covers 60 random tiled GEMMs with M, K, N including non-multiples of the array size, run back-to-back on stale buffers; directed shapes; exact-capacity fills; host traffic while busy; reset mid-job; and zero-size jobs. All 8 tests pass at 4×4, 8×8, 12×12, 16×16 and 3×5 on Verilator and at 4×4, 8×8 and 3×5 on Icarus (`results/rtl_*.log`). 12×3 and 1×1 also passed in one-off Verilator runs that are not part of `run_all.sh`. Every result is bit-exact against NumPy, and the hardware cycle counter equals the closed form in spec §4.4 exactly.
- **Testbench strength:** 18 injected bugs are all detected by a failing assertion (`scripts/mutation_check.sh`). Six are in the core: unsigned multiply, missing valid gate, 16-bit accumulator, skew off-by-one, reversed deskew, misaligned out_valid. Twelve are in the top level: write-first RAM, missing first-K clear, no read-modify-write, inter-tile drain one cycle short, `done` one cycle early, reversed weight order, stuck ACT/ACC base, host writes or start not blocked while busy, perf counter counting idle, wrong ACC bank select.
- **Lint:** clean under Verilator `-Wall`, Icarus `-g2012` and Yosys `hierarchy -check; proc; check -assert`, for every module and for `accel_top` at 1×1, 3×5, 8×8, 12×3 and 16×16.

Measured v1 single-tile utilization (cycle counts from RTL simulation, no weight double-buffering):

| Array | M=16 | M=64 |
|---|---|---|
| 4×4 | 61.5% (26 cyc) | 86.5% (74 cyc) |
| 8×8 | 42.1% (38 cyc) | 74.4% (86 cyc) |
| 16×16 | 25.8% (62 cyc) | 58.2% (110 cyc) |

Measured whole-accelerator utilization on multi-tile GEMMs (core-active cycles ÷ busy cycles, from the hardware perf counters; K = 4R, N = 4C, so 16 tiles):

| Array | M=16 | M=64 | MACs/cycle at M=64 (peak R·C) |
|---|---|---|---|
| 4×4 | 61.1% (419 cyc) | 86.3% (1187 cyc) | 13.8 (16) |
| 8×8 | 41.9% (611 cyc) | 74.3% (1379 cyc) | 47.5 (64) |
| 12×12 | 31.9% (803 cyc) | 65.2% (1571 cyc) | 93.9 (144) |
| 16×16 | 25.7% (995 cyc) | 58.1% (1763 cyc) | 148.7 (256) |

These cycles count from the start command to `done` and exclude the host's buffer load/unload over the 32-bit port. The weight-load bubble (R cycles per tile) and fill/drain (R+C−2) dominate for larger arrays. Phase 7's weight double-buffering and back-to-back tile streaming target this directly.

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
- **The 100 MHz target is not met.** In every configuration the critical path is the same: activation block-RAM read (5.8 ns clock-to-out, output not registered) → operand mux → PE(0,0) multiplier → `p_out` register. Adding a register stage on the block-RAM output is a Phase 7 optimization, which will be measured before and after.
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
- Phase 7 targets exactly these: weight double-buffering (hide the load), a block-RAM output register (Fmax), and fewer host transfers.

![4x4 wavefront from RTL VCD](docs/waves/core_4x4_wavefront.png)

## Layout
- `docs/spec.md`: numerical contract, ports, cycle-by-cycle timing, protocol
- `rtl/`: `pe.sv`, `delay_line.sv`, `systolic_core.sv`, `sram_sdp.sv` (block RAM), `accel_top.sv` (host port, buffers, controller, accumulate)
- `model/`: `golden.py` (bit-exact NumPy reference), `cycle_model.py` (core timing spec), `accel_model.py` (top-level timing spec), `driver.py` (host driver: address map, tiling, padding)
- `tb/`: `test_models.py`, `test_accel_model.py` (pytest); `test_pe.py`, `test_core.py`, `test_sram.py`, `test_accel.py` (cocotb); `run_rtl.py` (runner)
- `syn/`: `run_syn.sh` (one config: yosys → nextpnr ECP5 + xc7 estimate), `sweep.sh` (all configs), `collect.py` (→ `results/syn/summary.{md,json}`)
- `bench/`: `cpu_baselines.py` + `gemm_c.c` (CPU baselines), `report.py` (→ `results/bench/summary.{md,json}`, plot); RTL benchmark testbench `tb/bench_accel.py`; blocking planner `model/blocking.py`
- `scripts/`: `run_all.sh`, `lint.sh`, `mutation_check.sh`, `check_env.sh`, `vcd_wavefront.py`
- `results/`: logs behind every number above; `env.txt` holds the exact tool versions

## Reproduce
Toolchain (once, in WSL Ubuntu): `sudo apt install iverilog verilator yosys nextpnr-ecp5 fpga-trellis build-essential python3-venv python3-dev gtkwave`, then a venv at `~/.venvs/aiacc` with `pip install cocotb numpy pytest matplotlib`, and the symlink `~/ai-acc` pointing to this folder (its path contains a space).
```
wsl -d Ubuntu -- bash -lc "cd ~/ai-acc && bash scripts/run_all.sh"
wsl -d Ubuntu -- bash -lc "cd ~/ai-acc && RUN_SYN=1 JOBS=1 bash scripts/run_all.sh"   # + synthesis/P&R sweep (takes hours)
wsl -d Ubuntu -- bash -lc "cd ~/ai-acc && RUN_BENCH=1 bash scripts/run_all.sh"            # + Phase 6 benchmarks (needs results/syn)
```
The synthesis sweep needs a lot of memory. Each tool is capped at `SYN_MEM_GB` (default 6). Use `JOBS=1` when WSL has 8 GB or less.
