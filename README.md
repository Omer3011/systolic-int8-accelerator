# Systolic-Array INT8 GEMM Accelerator

A weight-stationary (TPU-v1-style) systolic array for INT8×INT8→INT32 GEMM, written in synthesizable SystemVerilog. It is verified bit-exact and cycle-exact against Python reference models. The full accelerator (host port, on-chip buffers, tile controller, INT32 accumulation) runs complete tiled GEMMs in simulation. The open-source ECP5 synthesis flow comes in Phase 5.

## Status
| Phase | Content | State |
|---|---|---|
| 1 | Spec, NumPy golden model, cycle-accurate core model | ✅ 19/19 pytest |
| 2 | PE RTL + cocotb tests | ✅ 5/5 tests, 86,230 vectors, on Verilator and Icarus |
| 3 | Skew/deskew + parameterized core (4×4, 8×8, 16×16, 3×5) | ✅ bit-exact + cycle-exact, 6/6 mutants killed |
| 4 | Buffers, controller, top-level tiled GEMM | ✅ lock-step with top model, bit-exact, 18/18 mutants killed |
| 5 | Synthesis / P&R sweep (ECP5-85F) | next |
| 6–9 | Benchmarks, optimizations, MLP demo, docs | – |

No synthesis, Fmax or benchmark numbers exist yet. None will be reported until a run produces them.

## Verified results so far (from `results/*.log`)
- **PE:** every output checked every cycle against a Python reference: all 65,536 (a, w) pairs, 693 corner vectors (including INT32 wrap), 20,000 fully random vectors and mid-stream reset. Passes on Verilator 5.032 and Icarus 12.
- **Core:** the RTL runs in lock-step with `model/cycle_model.py`, and `out_valid`/`out_c` are compared **every cycle**. Random GEMM tiles (uniform, extreme and sparse data, with random input bubbles): 1,000 at 4×4 and 300 each at 8×8, 16×16 and 3×5 on Verilator; 200 per size on Icarus. Every one is bit-exact against NumPy.
- **Latency:** measured as exactly `R + C − 1` cycles at every size. Single-tile time is exactly `2R + C + M − 2` (spec §3).
- **Accelerator (`accel_top`):** the RTL runs in lock-step with `model/accel_model.py`, a register-level model of the whole top level. Every cycle it compares `busy`, `done`, host read data and the internal controller/accumulator signals (core `in_valid`/`w_load`/`out_valid`, ACC write, both perf counters). Each run covers 60 random tiled GEMMs with M, K, N including non-multiples of the array size, run back-to-back on stale buffers; directed shapes; exact-capacity fills; host traffic while busy; reset mid-job; and zero-size jobs. All 8 tests pass at 4×4, 8×8, 16×16 and 3×5 on Verilator and at 4×4, 8×8 and 3×5 on Icarus (`results/rtl_*.log`). 12×3 and 1×1 also passed in one-off Verilator runs that are not part of `run_all.sh`. Every result is bit-exact against NumPy, and the hardware cycle counter equals the closed form in spec §4.4 exactly.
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
| 16×16 | 25.7% (995 cyc) | 58.1% (1763 cyc) | 148.7 (256) |

These cycles count from the start command to `done` and exclude the host's buffer load/unload over the 32-bit port. The weight-load bubble (R cycles per tile) and fill/drain (R+C−2) dominate for larger arrays. Phase 7's weight double-buffering and back-to-back tile streaming target this directly.

![4x4 wavefront from RTL VCD](docs/waves/core_4x4_wavefront.png)

## Layout
- `docs/spec.md`: numerical contract, ports, cycle-by-cycle timing, protocol
- `rtl/`: `pe.sv`, `delay_line.sv`, `systolic_core.sv`, `sram_sdp.sv` (block RAM), `accel_top.sv` (host port, buffers, controller, accumulate)
- `model/`: `golden.py` (bit-exact NumPy reference), `cycle_model.py` (core timing spec), `accel_model.py` (top-level timing spec), `driver.py` (host driver: address map, tiling, padding)
- `tb/`: `test_models.py`, `test_accel_model.py` (pytest); `test_pe.py`, `test_core.py`, `test_sram.py`, `test_accel.py` (cocotb); `run_rtl.py` (runner)
- `scripts/`: `run_all.sh`, `lint.sh`, `mutation_check.sh`, `check_env.sh`, `vcd_wavefront.py`
- `results/`: logs behind every number above; `env.txt` holds the exact tool versions

## Reproduce
Toolchain (once, in WSL Ubuntu): `sudo apt install iverilog verilator yosys nextpnr-ecp5 fpga-trellis build-essential python3-venv python3-dev gtkwave`, then a venv at `~/.venvs/aiacc` with `pip install cocotb numpy pytest matplotlib`, and the symlink `~/ai-acc` pointing to this folder (its path contains a space).
```
wsl -d Ubuntu -- bash -lc "cd ~/ai-acc && bash scripts/run_all.sh"
```
