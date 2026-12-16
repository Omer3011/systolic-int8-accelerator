# Architecture overview

This is the design story; the exact contract (bit widths, address map, cycle-by-cycle timing,
cycle recurrence) is in [spec.md](spec.md), and every number quoted here comes from a file
under `results/` (see [results.md](results.md)).

## Block diagram (`rtl/accel_top.sv`)

```
 host port: addr[19:0], wdata[31:0], we, re  ──►  rdata[31:0], rvalid      busy / done
        │  region = addr[19:18]: 0 CSR · 1 ACT · 2 WGT · 3 ACC (views: ACC / OUT / BIAS)
        ▼
 ┌──────────────┐   CSRs: M, K_TILES, N_TILES, bases, start, perf counters,
 │  CSR block   │         FEATURES, PP_CTRL / PP_MULT / PP_SHIFT, BIAS_DEPTH
 └──────┬───────┘
        ▼
 ┌──────────────────────────── controller ─────────────────────────────┐
 │ load engine: shifts the next tile's R weight rows into the idle bank │
 │ stream engine: streams M activation rows, tags each with its bank   │
 │ per-bank drain counters, in-flight limit, drain-last wait            │
 └──────┬───────────────────────────────┬──────────────────────────────┘
        ▼                               ▼
 ┌─────────────┐                 ┌─────────────┐   banked simple-dual-port
 │ ACT buffer  │ R×8b per entry  │ WGT buffer  │   block RAM (read-first)
 └──────┬──────┘                 └──────┬──────┘
        ▼  PIPE_IN register (optional)  ▼
 ┌──────────── systolic_core: input skew → R×C PE grid → output deskew ────────────┐
 │ PE(k,j): two weight banks (DBUF), registered weight select, a·w + psum → down   │
 └──────┬──────────────────────────────────────────────────────────────────────────┘
        ▼ C × INT32 row, aligned
 ┌─────────────────────┐  first K tile: write; later K tiles: read-modify-write
 │ ACC buffer (INT32)  │──────────────────────────────┐
 └─────────────────────┘                              ▼  last K tile only (POSTPROC)
                               ┌──────────────────────────────────────────────┐
                               │ per column: +bias → >>>pre, sat18 → ×mult →  │
                               │ round, >>>post → ReLU / clamp to INT8        │
                               └──────────────┬───────────────────────────────┘
                                              ▼
                                OUT buffer (4 × INT8 per 32-bit word)
```

## Modules
| File | Role |
|---|---|
| `rtl/pe.sv` | One processing element: INT8×INT8 product + INT32 partial sum, valid-gated; one or two weight registers (`WBANKS`) with the bank selected one edge early |
| `rtl/delay_line.sv` | Parameterized shift register used for input skew and output deskew |
| `rtl/systolic_core.sv` | R×C PE grid with skew/deskew; latency R+C−1 |
| `rtl/sram_sdp.sv` | Simple-dual-port read-first RAM, inferred as ECP5 DP16KD block RAM |
| `rtl/accel_top.sv` | Host port, CSRs, ACT/WGT/ACC/OUT/BIAS buffers, controller, accumulate, post-processing |

## Key decisions and why
- **Weight-stationary dataflow.** Each weight is reused across all M rows of a tile, which
  matches inference (many rows, fixed weights). Only an 8-bit weight is stored per PE; the cost
  is 32-bit partial sums moving between rows.
- **A valid bit travels with each activation** instead of a global enable, so no
  control signal fans out to every PE (good for Fmax); an invalid PE passes its partial sum through.
- **INT8 × INT8 → INT32, wrap-around.** No overflow is possible for K < 2^17; the reference
  model wraps identically, so bit-exactness holds even past that.
- **Double-buffered weights (`DBUF`).** Removes the R-cycle load bubble per tile; the bank tag
  rides with the activation, so tiles with different weights can be in the array at once.
  The tag arrives one edge early so the PE registers the selected weight: no mux in front of
  the multiplier (in the first version that mux took 8×8 DSP from 79.0 back to 66.8 MHz).
- **Post-processing as a side pipeline.** It reads the value being written to ACC on the last
  K tile, so the main datapath and its timing are unchanged and INT32 results stay available.
  The 18×16 multiply keeps it to one DSP per column, so 12×12 still fits the 156 DSPs.
- **Every optimization is a parameter** (`DBUF`, `PIPE_IN`, `POSTPROC`), so each one is
  synthesized and simulated on its own and its effect is measured, not assumed.

## How it is verified
1. NumPy golden model (`model/golden.py`): the arithmetic contract.
2. Register-level Python models (`model/cycle_model.py`, `model/accel_model.py`): the timing contract.
3. RTL in lock-step with those models under cocotb, compared **every cycle** on Verilator and Icarus,
   across array sizes 1×4 to 16×16 and all parameter combinations.
4. Mutation testing (`scripts/mutation_check.sh`): 35 deliberately injected bugs, each must
   make some test fail.
5. Lint under Verilator `-Wall`, Icarus and Yosys.

## Limitations
- No FPGA board: Fmax is nextpnr's post-route estimate, accelerator time is RTL cycles ÷ Fmax,
  and no power is reported.
- The 32-bit host port dominates end-to-end time; there is no DMA or wider bus.
- 16×16 does not fit the ECP5-85F: it needs 256 multipliers (the device has 156 DSPs), and the
  LUT-multiplier build is estimated at ~1.8× the 12×12 logic (85%). 12×12 is the largest routed size.
- Post-processing costs 5–6% Fmax at 4×4 and 8×8 (after splitting the rounding stage; 12–14% before). 12×12 was not re-synthesized with the final pipeline.
