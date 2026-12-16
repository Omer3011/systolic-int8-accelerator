# Specification: INT8 Weight-Stationary Systolic GEMM Core

Status: **core spec frozen (Phase 1); top level frozen (Phase 4, v1 controller); Phase 7 adds weight banks
(`WBANKS`/`DBUF`) and the core input register stage (`PIPE_IN`). With `DBUF=0, PIPE_IN=0` the Phase 7
RTL reproduces the v1 schedule cycle for cycle.**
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
| `WBANKS` | param | | weight registers per PE: 1 (v1) or 2 (double-buffered) |
| `clk`, `rst` | in | 1 | rising-edge clock, synchronous active-high reset (all regs → 0) |
| `in_valid` | in | 1 | an activation row is presented this cycle |
| `in_tag` | in | 1 | weight bank of the activation row presented on the **next** edge (one edge early; travels with it; ignored if `WBANKS=1`) |
| `in_a` | in | R×8 | activation row A[m][0..R-1]; element k at bits [8k+7:8k] |
| `w_load` | in | 1 | shift weight row in from the top |
| `w_bank` | in | 1 | bank the load shifts into (ignored if `WBANKS=1`) |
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
  t_reg <= t_in            // bank tag of the NEXT activation (one edge ahead of a_in; same skew)
  p_reg <= v_in ? p_in + a_in*w_cur : 0         // p_in = 0 (k==0) or p_reg of PE(k-1, j); 32-bit wrap
  w_reg[b] <= (w_load && w_bank == b) ? (k==0 ? w_row[j] : w_reg[b] of PE(k-1, j)) : w_reg[b]
  w_cur <= w_reg_next[t_in]                     // WBANKS=2 only; WBANKS=1: w_cur = w_reg[0]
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

**Weight load.** Assert `w_load` (with `w_bank = b`) for R consecutive edges presenting W[R-1], …, W[0]. Afterwards PE(k, j) holds W[k][j] in bank b. **Protocol rule:** a load into bank b is illegal while any activation tagged b still has a MAC to perform. That means `in_valid` with `in_tag = b`, any such skew entry, or any such PE valid outside the last column. With `WBANKS=1` (v1) every activation uses bank 0, so no load may overlap streaming. With `WBANKS=2` the next tile's weights shift into the idle bank while the current tile streams: weight double-buffering. There is no global swap signal, because each activation carries the tag of the bank it needs. The tag runs one edge ahead of its activation, so each PE registers the selected weight (`w_cur`) and the bank multiplexer is not in front of the multiplier. Phase 7 measured this: with the mux in front of the multiplier, DBUF cost the Fmax that PIPE_IN had gained. The register makes `w_cur` equal to what the bank holds when the activation arrives, so the arithmetic is unchanged.

**Cycle counts (v1, verified by `test_single_tile_correct_and_latency`):**
- One tile of M rows, from the first weight-load edge to the state with the last output: **T_tile = 2R + C + M − 2** edges (R load + M stream + (R + C − 2) drain).
- Utilization during a tile = M / T_tile. For example, 4×4 with M=64 gives 64/74 = 86.5% (analytic; to be measured on the RTL).

## 4. Top level (`accel_top`)

### 4.1 Parameters and ports
| Name | Dir | Width | Meaning |
|---|---|---|---|
| `ROWS`, `COLS` | param | | core size (R × C) |
| `ACT_DEPTH`, `W_DEPTH`, `ACC_DEPTH` | param | | buffer entries; powers of two, `W_DEPTH ≥ R` |
| `HOST_AW` | param | | host word-address width (default 20) |
| `DBUF` | param | | 1 (default): double-buffered weights (`WBANKS=2`); 0: v1 |
| `PIPE_IN` | param | | 1 (default): one register stage between the buffer read data and the core; 0: v1 |
| `POSTPROC` | param | | 1 (default): INT8 post-processing pipeline, OUT and BIAS buffers (§4.5); 0: none |
| `BIAS_DEPTH` | param | | BIAS entries (one per N tile); power of two, default 64 |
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
| 3 ACC | `(view << (HOST_AW-4)) \| …`, three views (below) | see views |

Views of region 3, `view = offset[HOST_AW-3:HOST_AW-4]` (needs `clog2(ACC_DEPTH) + clog2(C) ≤ HOST_AW-4`):
| View | Offset below the view bits | Access |
|---|---|---|
| 0 ACC | `(entry << clog2(C)) \| bank` (bank = column, INT32) | R when idle |
| 1 OUT | `(entry << clog2(ceil(C/4))) \| group` (4 INT8 results per word, column 4·group+byte) | R when idle (`POSTPROC=1`) |
| 2 BIAS | `(entry << clog2(C)) \| bank` (entry = N tile, bank = column, INT32) | W, R when idle (`POSTPROC=1`) |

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
| 10 | FEATURES | R | bit0 = DBUF, bit1 = PIPE_IN, bit2 = POSTPROC |
| 11 | PP_CTRL | R/W [0] | bit0 = ReLU (clamp at 0 instead of −128) |
| 12 | PP_MULT | R/W [15:0] | requantization multiplier (unsigned) |
| 13 | PP_SHIFT | R/W | [4:0] pre-shift, [12:8] post-shift |
| 14 | BIAS_DEPTH | R | BIAS entries (0 if `POSTPROC=0`) |

A start with M, KT or NT equal to 0 completes immediately: `done=1`, PERF_CYCLES = 0.

### 4.3 Buffer layout (host driver `model/driver.py`)
The host zero-pads K to a multiple of R and N to a multiple of C. M is never padded. Zero padding is exact (tested).
```
ACT[k*M + m]          = A[m, kR : kR+R]
WGT[(n*KT + k)*R + r] = W[kR + r, nC : nC+C]
ACC[n*M + m]          = C[m, nC : nC+C]           (INT32 per column)
OUT[n*M + m]          = post(C[m, nC : nC+C])     (INT8, packed; written on the last K tile)
BIAS[n]               = bias[nC : nC+C]           (INT32 per column)
```
Capacity: `KT·M ≤ ACT_DEPTH`, `NT·KT·R ≤ W_DEPTH`, `NT·M ≤ ACC_DEPTH`, and with a bias `NT ≤ BIAS_DEPTH`. `plan_gemm` raises `CapacityError` otherwise. The RTL wraps addresses and does no checking.

### 4.4 Controller timing
Tiles are processed `for n: for k:`, and tile *t* uses PE weight bank *t* mod NB (NB = 2 if `DBUF` else 1). All buffers are block RAMs with registered, read-first read ports. A read issued on edge *t* reaches the core on edge *t+1*, or *t+2* with `PIPE_IN`. The core flags (`in_valid`, `in_tag`, `w_load`, `w_bank`) are registered alongside the data.

Two engines run concurrently:

| Engine | Per tile | Action on each active edge |
|---|---|---|
| load | R edges | read `WGT[w_base + R-1-cnt]` (row R-1 first); core `w_load` into bank *t* mod NB |
| stream | M edges | read `ACT[act_base + cnt]`; core `in_valid` with tag *t* mod NB |

- **Load start.** Loading tile *t* may start when tile *t−NB* has issued its last row and **D = max(R+C−2, 1)** edges have passed since. At that point no activation using that bank is left in the array: the earliest edge legal under §3. A per-bank counter tracks this. Loads run back to back when allowed.
- **Stream start.** Streaming tile *t* may start on the edge after its load issued the last weight row. Streams run back to back, except when M = 1. Then one idle edge separates them, so the ACC read-modify-write of row *m* in tile *k+1* reads after tile *k*'s write of the same row.
- **Done.** After the last tile's last row, **DRAIN_LAST = R+C+1+PIPE_IN+6·POSTPROC** edges pass. The edge that raises `done` also writes the last ACC row, or with `POSTPROC` the last OUT row.

With NB = 1 this is exactly the v1 schedule: load, stream, drain, then load again.

**Accumulate (output side).** Output-side counters `(out_m, out_k, out_base)` consume core rows in order, independent of the issue side. A row on `out_c` in state *s* issues `ACC` read `out_base+out_m` at edge *s* and is captured, together with its address and a `first = (out_k==0)` flag, into one register stage. At edge *s+1*: `ACC[addr] ← (first ? 0 : ACC[addr]) + row` (32-bit wrap). Rows that touch the same ACC address are at least two edges apart, so the read-first RAM never returns a stale value.

**Cycle count** (`accel_job_cycles`, T = KT·NT tiles). Number edges from the start edge = 0. For tile *t*:
```
Y_t = 0 (t = 0);  max(X_{t-1}, E_{t-NB} + D)  (t ≥ NB);  X_{t-1}  (0 < t < NB)   load commits
X_t = Y_t + R                                                                last weight read
Z_t = X_0 (t = 0);  max(E_{t-1} + [M == 1], X_t)                             stream commits
E_t = Z_t + M                                                                last activation read
PERF_CYCLES = E_{T-1} + R + C + 1 + PIPE_IN + 6·POSTPROC,     PERF_ACTIVE = T·M
```
For v1 (`DBUF=0, PIPE_IN=0`) this reduces to the Phase 4 closed form `T·(R+M) + (T−1)·max(R+C−2, 1) + (R+C+1)` (`accel_job_cycles_v1`, tested equal). With `DBUF=1` and M ≥ 2R+C−2, tiles stream with no gaps: `PERF_CYCLES = R + T·M + R+C+1+PIPE_IN+6·POSTPROC`.

The start is written on edge *h*, and `done` reads 1 from state *h + PERF_CYCLES + 1*. By then every ACC entry is final.

**Reset:** all registers clear, including the CSRs. Buffer contents and RAM read registers are kept, as in block RAM. A reset mid-job aborts it cleanly.

Utilization = `T·M / PERF_CYCLES`. In v1, weight loads, fill and drain are not overlapped. With `DBUF=1`, only the first load and the final drain remain once M ≥ 2R+C−2.

### 4.5 INT8 post-processing (`POSTPROC=1`)
Every row written to ACC on the **last K tile** (`out_k = KT−1`) is also post-processed, per column *j*, with the INT32 bias of its N tile. The result goes to the OUT buffer. The ACC write itself is unchanged, so the raw INT32 result stays readable. With PP_MULT = *mult*, pre-shift *a*, post-shift *b*:
```
x = wrap32(acc + BIAS[n][j])
t = sat18(x >>> a)                         arithmetic shift, saturate to [-2^17, 2^17-1]
u = t * mult                               exact, |u| < 2^33
v = (u + (b > 0 ? 2^(b-1) : 0)) >>> b      round half up
y = clamp(v, ReLU ? 0 : -128, 127)         INT8
```
This computes `y ≈ round(clamp((acc+bias) · mult / 2^(a+b)))`, symmetric quantization with zero point 0. The 18×16 multiply needs one 18×18 DSP per column, which keeps 12×12 within the ECP5-85F's 156 multipliers. The pre-shift costs precision only when |x| ≥ 2^17·2^a. The golden reference (`model.golden.postproc`) defines the result bit-exactly.

**Pipeline.** The ACC write edge *e* (§4.4) also captures the row sum and the bias row. The bias is read with the ACC read, at address `out_n`. Stages at edges *e+1* … *e+5*: bias add, shift and saturate, multiply, rounding add, shift. OUT is written at edge *e+6* with the clamped bytes. The rounding add and the shift are separate stages so that neither shares a cycle with the other. (In the first Phase 8 version they were one stage, and it was the critical path at 4×4 and 8×8.) Different rows go to different OUT addresses, and OUT has its own write port, so the pipeline never stalls the array. It adds 6 edges to the final drain.

## 5. RTL coding subset
The RTL must parse identically in Verilator 5.032, Icarus 12 (`-g2012`) and Yosys 0.52. Allowed: `logic`, `always_ff`, `always_comb`, `localparam`, `generate`, `$clog2`, `signed`, flattened packed vector ports. Not allowed: interfaces, structs, packages, unpacked-array ports.
