# Systolic-Array INT8 GEMM Accelerator

A weight-stationary (TPU-v1-style) systolic array for INT8×INT8→INT32 GEMM, written in synthesizable SystemVerilog. It is verified bit-exact and cycle-exact against Python reference models. The open-source ECP5 synthesis flow comes in Phase 5.

## Status
| Phase | Content | State |
|---|---|---|
| 1 | Spec, NumPy golden model, cycle-accurate core model | ✅ 19/19 pytest |
| 2 | PE RTL + cocotb tests | ✅ 5/5 tests, 86,230 vectors, on Verilator and Icarus |
| 3 | Skew/deskew + parameterized core (4×4, 8×8, 16×16, 3×5) | ✅ bit-exact + cycle-exact, 6/6 mutants killed |
| 4 | Buffers, controller, top-level tiled GEMM | next |
| 5–9 | Synthesis/P&R, benchmarks, optimizations, MLP demo, docs | – |

No synthesis, Fmax or benchmark numbers exist yet. None will be reported until a run produces them.

## Verified results so far (from `results/*.log`)
- **PE:** every output checked every cycle against a Python reference: all 65,536 (a, w) pairs, 693 corner vectors (including INT32 wrap), 20,000 fully random vectors and mid-stream reset. Passes on Verilator 5.032 and Icarus 12.
- **Core:** the RTL runs in lock-step with `model/cycle_model.py`, and `out_valid`/`out_c` are compared **every cycle**. Random GEMM tiles (uniform, extreme and sparse data, with random input bubbles): 1,000 at 4×4 and 300 each at 8×8, 16×16 and 3×5 on Verilator; 200 per size on Icarus. Every one is bit-exact against NumPy.
- **Latency:** measured as exactly `R + C − 1` cycles at every size. Single-tile time is exactly `2R + C + M − 2` (spec §3).
- **Testbench strength:** 6 injected bugs (unsigned multiply, missing valid gate, 16-bit accumulator, skew off-by-one, reversed deskew, misaligned out_valid) are all detected (`scripts/mutation_check.sh`).
- **Lint:** clean under Verilator `-Wall`, Icarus `-g2012` and Yosys `hierarchy -check; proc; check -assert`.

Measured v1 single-tile utilization (cycle counts from RTL simulation, no weight double-buffering):

| Array | M=16 | M=64 |
|---|---|---|
| 4×4 | 61.5% (26 cyc) | 86.5% (74 cyc) |
| 8×8 | 42.1% (38 cyc) | 74.4% (86 cyc) |
| 16×16 | 25.8% (62 cyc) | 58.2% (110 cyc) |

The weight-load bubble (R cycles) and fill/drain (R+C−2) dominate for larger arrays. Phase 7's weight double-buffering and back-to-back tile streaming target this directly.

![4x4 wavefront from RTL VCD](docs/waves/core_4x4_wavefront.png)

## Layout
- `docs/spec.md`: numerical contract, ports, cycle-by-cycle timing, protocol
- `rtl/`: `pe.sv`, `delay_line.sv`, `systolic_core.sv`
- `model/`: `golden.py` (bit-exact NumPy reference) and `cycle_model.py` (executable timing spec)
- `tb/`: `test_models.py` (pytest), `test_pe.py` and `test_core.py` (cocotb), `run_rtl.py` (runner)
- `scripts/`: `run_all.sh`, `lint.sh`, `mutation_check.sh`, `check_env.sh`, `vcd_wavefront.py`
- `results/`: logs behind every number above; `env.txt` holds the exact tool versions

## Reproduce
Toolchain (once, in WSL Ubuntu): `sudo apt install iverilog verilator yosys nextpnr-ecp5 fpga-trellis build-essential python3-venv python3-dev gtkwave`, then a venv at `~/.venvs/aiacc` with `pip install cocotb numpy pytest matplotlib`, and the symlink `~/ai-acc` pointing to this folder (its path contains a space).
```
wsl -d Ubuntu -- bash -lc "cd ~/ai-acc && bash scripts/run_all.sh"
```
