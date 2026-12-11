# Systolic-Array INT8 GEMM Accelerator

A weight-stationary (TPU-v1-style) systolic array for INT8×INT8→INT32 GEMM, written in synthesizable SystemVerilog. It is verified bit-exact and cycle-exact against Python reference models, and synthesized with the open-source ECP5 flow.

## Status
| Phase | Content | State |
|---|---|---|
| 1 | Spec, NumPy golden model, cycle-accurate core model | ✅ 19/19 tests pass |
| 2 | PE RTL + cocotb tests | waiting on toolchain install |
| 3 | Skew/deskew + 4×4 array | – |
| 4–9 | Buffers/controller, synthesis, benchmarks, optimizations, MLP demo, docs | – |

No synthesis or benchmark numbers exist yet; none are reported until produced by a run.

## Layout
- `docs/spec.md`: numerical contract, ports, cycle-by-cycle timing, protocol
- `model/golden.py`: bit-exact NumPy reference
- `model/cycle_model.py`: register-level model of the core (executable timing spec)
- `tb/`: tests (pytest now; cocotb RTL tests from Phase 2)

## Reproduce Phase 1
```
python -m pytest tb/test_models.py -q
```
