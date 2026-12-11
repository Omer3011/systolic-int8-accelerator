# Specification: INT8 Weight-Stationary Systolic GEMM Core

Status: **core spec frozen (Phase 1); top level frozen (Phase 4, v1 controller).**
Executable forms: `model/cycle_model.py` (core, checked by `tb/test_models.py`) and `model/accel_model.py` + `model/driver.py` (top level, checked by `tb/test_accel_model.py`).

## 1. Numerical contract
| Quantity | Format |
|---|---|
| Activations `a`, weights `w` | signed INT8, two's complement, [-128, 127] |
| Product `a*w` | exact, 16-bit signed (max magnitude 2^14) |
| Partial sum / output | 32-bit two's complement, wrap-around on overflow |
| Overflow-free bound | K ≤ 131071 (`model.golden.max_safe_k`) |

Reference: `model.golden.gemm_int8_int32(A, W)`, bit-exact target for all RTL.

## 2. Core parameters and ports (`systolic_core`)
| Name | Dir | Width | Meaning |
|---|---|---|---|
| `ROWS` (R) | param | | K-tile depth: rows of PEs |
| `COLS` (C) | param | | N-tile width: columns of PEs |
| `clk`, `rst` | in | 1 | rising-edge clock, synchronous active-high reset (all regs → 0) |
| `in_valid` | in | 1 | an activation row is presented this cycle |
| `in_a` | in | R×8 | activation row A[m][0..R-1]; element k at bits [8k+7:8k] |
| `w_load` | in | 1 | shift weight row in from the top |
| `w_row` | in | C×8 | weight row; element j at bits [8j+7:8j] |
| `out_valid` | out | 1 | `out_c` holds a result row (registered) |
| `out_c` | out | C×32 | result row C[m][0..C-1]; element j at bits [32j+31:32j] |

All outputs are registered (no combinational input→output path).

## 3. Microarchitecture and timing
- **Input skew:** row k passes through k registers (row 0: none).
- **PE(k, j)** register transfer per rising edge:
  ```
  a_reg <= a_in            // a_in = skew row k (j==0) or a_reg of PE(k, j-1)
  v_reg <= v_in
  p_reg <= v_in ? p_in + a_in*w_reg : 0   // p_in = 0 (k==0) or p_reg of PE(k-1, j); 32-bit wrap
  w_reg <= w_load ? (k==0 ? w_row[j] : w_reg of PE(k-1, j)) : w_reg
  ```
- **Output deskew:** column j passes through C-1-j registers (last column: none).
- `out_valid` = `v_reg` of PE(R-1, C-1): that PE's wavefront is the one aligned with the deskewed row.

**Schedule.** If activation row m is presented at edge n₀+m:
- PE(k, j) performs MAC for a[m][k] at edge **n₀ + m + k + j**. This is verified exhaustively by `test_dataflow_schedule_4x4`.
- Result row m is on `out_c` in the state after edge **n₀ + m + R + C − 1**. Core latency is **L = R + C − 1**.
- Bubbles (`in_valid=0`) propagate as gaps; outputs keep input spacing exactly.

4×4 injection pattern (entry = A[m][k] at the PE(k,0) input):
```
edge:   n0   +1   +2   +3   +4   +5
row0:  a00  a10  a20  a30  a40  a50
row1:   -   a01  a11  a21  a31  a41
row2:   -    -   a02  a12  a22  a32
row3:   -    -    -   a03  a13  a23
C[0][j] leaves PE(3,j) at n0+4+j; after deskew row 0 is on out_c after edge n0+7 = n0+R+C-1
```

**Weight load (v1).** Assert `w_load` for R consecutive edges presenting W[R-1], …, W[0]. Afterwards PE(k, j) holds W[k][j]. **Protocol rule:** `w_load` is illegal while any activation still has a MAC to perform. That means `in_valid`, any skew valid, or any PE valid outside the last column. A load may begin on the edge after the last output row appears. v1 broadcasts `w_load` to all PEs; Phase 7 replaces this with double-buffered weights and a systolic swap token.

**Cycle counts (v1, verified by `test_single_tile_correct_and_latency`):**
- One tile of M rows, from the first weight-load edge to the state with the last output: **T_tile = 2R + C + M − 2** edges (R load + M stream + (R + C − 2) drain).
- Utilization during a tile = M / T_tile. For example, 4×4 with M=64 gives 64/74 = 86.5% (analytic; to be measured on the RTL).

## 4. Top level (`accel_top`, v1)

### 4.1 Parameters and ports
| Name | Dir | Width | Meaning |
|---|---|---|---|
| `ROWS`, `COLS` | param | | core size (R × C) |
| `ACT_DEPTH`, `W_DEPTH`, `ACC_DEPTH` | param | | buffer entries; powers of two, `W_DEPTH ≥ R` |
| `HOST_AW` | param | | host word-address width (default 20) |
| `host_addr` | in | HOST_AW | 32-bit **word** address |
| `host_wdata`, `host_we` | in | 32, 1 | write on this edge |
| `host_re` | in | 1 | read on this edge |
| `host_rdata`, `host_rvalid` | out | 32, 1 | read data, valid in the state after the `host_re` edge (1-edge latency) |
| `busy`, `done` | out | 1 | controller not idle; last job finished (cleared by the next start) |

### 4.2 Address map
`addr[HOST_AW-1:HOST_AW-2]` selects the region, and the remaining bits are the offset.
| Region | Offset | Access |
|---|---|---|
| 0 CSR | `offset[3:0]` = CSR index | R/W (below) |
| 1 ACT | `(entry << clog2(ceil(R/4))) \| bank` | W, R when idle |
| 2 WGT | `(entry << clog2(ceil(C/4))) \| bank` | W, R when idle |
| 3 ACC | `(entry << clog2(C)) \| bank` (bank = column) | R when idle |

An INT8 row's element *i* is in bank *i*/4, byte *i*%4. Writes to ACT/WGT and to CSRs are **ignored while busy**. Buffer reads issued while busy return undefined data, because the controller owns the read ports. Banks beyond the populated count read as 0 and ignore writes.

| CSR | Name | Access | Meaning |
|---|---|---|---|
| 0 | CTRL | W: bit0 = start · R: {done, busy} | start is ignored while busy |
| 1 | M | R/W [15:0] | rows of A |
| 2 | KT | R/W [15:0] | K tiles = ceil(K/R) |
| 3 | NT | R/W [15:0] | N tiles = ceil(N/C) |
| 4 | PERF_CYCLES | R | edges spent busy in the last job |
| 5 | PERF_ACTIVE | R | edges on which the core consumed an activation row |
| 6 | ID | R | `{16'hA1CC, COLS[7:0], ROWS[7:0]}` |
| 7–9 | ACT/W/ACC_DEPTH | R | buffer depths |

A start with M, KT or NT equal to 0 completes immediately: `done=1`, PERF_CYCLES = 0.

### 4.3 Buffer layout (host driver `model/driver.py`)
The host zero-pads K to a multiple of R and N to a multiple of C. M is never padded. Zero padding is exact (tested).
```
ACT[k*M + m]          = A[m, kR : kR+R]
WGT[(n*KT + k)*R + r] = W[kR + r, nC : nC+C]
ACC[n*M + m]          = C[m, nC : nC+C]           (INT32 per column)
```
Capacity: `KT·M ≤ ACT_DEPTH`, `NT·KT·R ≤ W_DEPTH`, `NT·M ≤ ACC_DEPTH`. `plan_gemm` raises `CapacityError` otherwise. The RTL wraps addresses and does no checking.

### 4.4 Controller timing
Tiles are processed `for n: for k:`. All buffers are block RAMs with registered, read-first read ports, so every read issued on edge *t* reaches the core on edge *t+1*. The `in_valid`/`w_load` flags are registered alongside.

| State | Edges | Action on each edge |
|---|---|---|
| LOAD | R | read `WGT[w_base + R-1-cnt]` (row R-1 first); core `w_load` one edge later |
| STREAM | M | read `ACT[act_base + cnt]`; core `in_valid` one edge later |
| DRAIN (between tiles) | max(R+C−2, 1) | wait; the next `w_load` lands on the **earliest edge legal under §3** |
| DRAIN (last tile) | R+C+1 | wait; the edge that raises `done` also writes the last ACC row |

If the first STREAM edge is *e*, core rows arrive at edges *e+1 … e+M*, the last result row is on `out_c` in state *e+M+R+C−1*, and the next tile's first `w_load` is at edge *e+M+R+C−1*.

**Accumulate (output side).** Output-side counters `(out_m, out_k, out_base)` consume core rows in order, independent of the issue side. A row on `out_c` in state *s* issues `ACC` read `out_base+out_m` at edge *s* and is captured, together with its address and a `first = (out_k==0)` flag, into one register stage. At edge *s+1*: `ACC[addr] ← (first ? 0 : ACC[addr]) + row` (32-bit wrap). Consecutive rows use different addresses, so there is no read/write hazard.

**Cycle count** (closed form `accel_job_cycles`, T = KT·NT tiles):

`PERF_CYCLES = T·(R+M) + (T−1)·max(R+C−2, 1) + (R+C+1)`, and `PERF_ACTIVE = T·M`.

The start is written on edge *h*, and `done` reads 1 from state *h + PERF_CYCLES + 1*. By then every ACC entry is final.

**Reset:** all registers clear, including the CSRs. Buffer contents and RAM read registers are kept, as in block RAM. A reset mid-job aborts it cleanly.

v1 utilization = `T·M / PERF_CYCLES`. Weight loads, fill and drain are not overlapped. Phase 7 removes the LOAD and most of the DRAIN with double-buffered weights.

## 5. RTL coding subset
The RTL must parse identically in Verilator 5.032, Icarus 12 (`-g2012`) and Yosys 0.52. Allowed: `logic`, `always_ff`, `always_comb`, `localparam`, `generate`, `$clog2`, `signed`, flattened packed vector ports. Not allowed: interfaces, structs, packages, unpacked-array ports.
