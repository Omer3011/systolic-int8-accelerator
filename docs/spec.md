# Specification: INT8 Weight-Stationary Systolic GEMM Core

Status: **core spec frozen (Phase 1)**; top-level/CSR section is a draft to be finalized in Phase 4.
The executable form of this spec is `model/cycle_model.py`; `tb/test_models.py` checks it.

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

## 4. Top level (draft, finalized in Phase 4)
- Buffers: ACT (R×8 bit wide), WEIGHT (C×8 bit wide), ACCUM (C×32 bit wide, read-modify-write `acc[m] = (k_tile==0 ? 0 : acc[m]) + row`).
- Schedule: for n_tile, for k_tile: load weights, stream M rows, accumulate.
- Host port: 32-bit address/data memory-mapped CSRs (M, K_tiles, N_tiles, start, done, perf cycle counter) plus buffer windows.
- Host driver zero-pads M/K/N to tile multiples (`model.golden.pad_to_multiple`; exactness is tested).

## 5. RTL coding subset
The RTL must parse identically in Verilator 5.032, Icarus 12 (`-g2012`) and Yosys 0.52. Allowed: `logic`, `always_ff`, `always_comb`, `localparam`, `generate`, `$clog2`, `signed`, flattened packed vector ports. Not allowed: interfaces, structs, packages, unpacked-array ports.
