"""Register-level, cycle-accurate model of the weight-stationary systolic core.

The core = input skew  ->  R x C PE grid  ->  output deskew.
This model is the executable timing specification: the RTL (rtl/*.sv) must
match its output trace cycle-for-cycle.

Conventions
-----------
* ``step(inputs)`` models one rising clock edge. Inputs passed to step n are
  the values sampled at that edge; the model's *state* after the call is
  "state n+1".
* All core outputs are registered (Moore): they are a function of state only.
  ``outputs()`` returns them for the current state.
* Row k of the input skew has k registers; column j of the output deskew has
  C-1-j registers.  PE(k, j) consumes activation a[m][k] at step m0+m+k+j.
* An activation row presented at step n produces its output row in state
  n + LATENCY, with LATENCY = R + C - 1.

PE register transfer (per PE (k, j), per edge):
    a_reg   <= a_in                    (a_in: skew row k if j==0 else left PE)
    v_reg   <= v_in
    p_reg   <= v_in ? wrap32(p_in + a_in * w_reg) : 0   (p_in: 0 if k==0 else PE above)
    w_reg   <= w_load ? (k==0 ? w_row[j] : w_reg of PE above) : w_reg

Weight loading (v1): assert w_load for R consecutive cycles presenting
W[R-1], W[R-2], ..., W[0]; afterwards PE(k, j) holds W[k][j].  w_load must
only be asserted while no valid activation is anywhere in the core.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .golden import wrap_int32, check_int8


class ProtocolError(RuntimeError):
    pass


@dataclass
class CoreOutputs:
    valid: bool
    c: np.ndarray  # shape (C,), int64 holding int32 values


@dataclass
class GemmRunInfo:
    first_input_step: int
    first_output_state: int
    last_output_state: int
    weight_load_cycles: int
    total_cycles: int  # edges from first weight-load edge to last output state
    output_states: list = field(default_factory=list)


class WSCoreModel:
    def __init__(self, rows: int, cols: int):
        if rows < 1 or cols < 1:
            raise ValueError("rows/cols must be >= 1")
        self.R, self.C = rows, cols
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        R, C = self.R, self.C
        # skew row k: k registers, index 0 = first stage
        self.skew_a = [np.zeros(k, dtype=np.int64) for k in range(R)]
        self.skew_v = [np.zeros(k, dtype=bool) for k in range(R)]
        self.skew_t = [np.full(k, -1, dtype=np.int64) for k in range(R)]  # debug tag (row index m)
        self.pe_a = np.zeros((R, C), dtype=np.int64)
        self.pe_v = np.zeros((R, C), dtype=bool)
        self.pe_p = np.zeros((R, C), dtype=np.int64)
        self.pe_w = np.zeros((R, C), dtype=np.int64)
        self.pe_t = np.full((R, C), -1, dtype=np.int64)  # debug: which m each PE processed last edge
        # deskew column j: C-1-j registers
        self.dsk_p = [np.zeros(C - 1 - j, dtype=np.int64) for j in range(C)]
        self.cycle = 0  # number of edges since reset
        # debug trace: list of (step, k, j, m) for every valid MAC
        self.mac_log: list[tuple[int, int, int, int]] = []
        self.log_macs = False

    def any_valid_in_flight(self) -> bool:
        """True if some activation still has a MAC to perform with the current weights.

        Valid bits in the last PE column feed no further PE (they only mark
        psums/outputs already computed), so they do not block a weight load.
        """
        return bool(self.pe_v[:, :-1].any() or any(v.any() for v in self.skew_v))

    # ---------------------------------------------------------------- outputs
    def outputs(self) -> CoreOutputs:
        R, C = self.R, self.C
        c = np.empty(C, dtype=np.int64)
        for j in range(C):
            c[j] = self.dsk_p[j][-1] if len(self.dsk_p[j]) else self.pe_p[R - 1, j]
        # Bottom-right PE carries the wavefront that is aligned with the
        # deskewed output row, so its valid bit is the core's out_valid.
        return CoreOutputs(valid=bool(self.pe_v[R - 1, C - 1]), c=c)

    # ------------------------------------------------------------------- edge
    def step(self, in_valid: bool = False, in_a=None, w_load: bool = False, w_row=None, tag: int = -1):
        R, C = self.R, self.C
        in_a = np.zeros(R, dtype=np.int64) if in_a is None else check_int8(np.asarray(in_a), "in_a")
        w_row = np.zeros(C, dtype=np.int64) if w_row is None else check_int8(np.asarray(w_row), "w_row")
        if in_a.shape != (R,) or w_row.shape != (C,):
            raise ValueError("bad input vector shape")
        if w_load and (in_valid or self.any_valid_in_flight()):
            raise ProtocolError("w_load asserted while activations are in flight")

        # --- combinational: skew outputs feeding column 0
        sk_a = np.empty(R, dtype=np.int64)
        sk_v = np.empty(R, dtype=bool)
        sk_t = np.empty(R, dtype=np.int64)
        for k in range(R):
            if k == 0:
                sk_a[k], sk_v[k], sk_t[k] = in_a[0], bool(in_valid), tag
            else:
                sk_a[k], sk_v[k], sk_t[k] = self.skew_a[k][-1], self.skew_v[k][-1], self.skew_t[k][-1]

        # --- PE inputs
        a_in = np.empty_like(self.pe_a)
        v_in = np.empty_like(self.pe_v)
        t_in = np.empty_like(self.pe_t)
        a_in[:, 0], v_in[:, 0], t_in[:, 0] = sk_a, sk_v, sk_t
        a_in[:, 1:], v_in[:, 1:], t_in[:, 1:] = self.pe_a[:, :-1], self.pe_v[:, :-1], self.pe_t[:, :-1]
        p_in = np.zeros_like(self.pe_p)
        p_in[1:, :] = self.pe_p[:-1, :]

        mac = wrap_int32(p_in + a_in * self.pe_w)
        new_p = np.where(v_in, mac, 0)
        if w_load:
            new_w = np.empty_like(self.pe_w)
            new_w[0, :] = w_row
            new_w[1:, :] = self.pe_w[:-1, :]
        else:
            new_w = self.pe_w

        if self.log_macs:
            for k, j in zip(*np.nonzero(v_in)):
                self.mac_log.append((self.cycle, int(k), int(j), int(t_in[k, j])))

        # bottom row values entering the deskew (old state, registered)
        bottom = self.pe_p[R - 1, :].copy()

        # --- register updates
        for k in range(1, R):
            self.skew_a[k] = np.concatenate(([in_a[k]], self.skew_a[k][:-1]))
            self.skew_v[k] = np.concatenate(([bool(in_valid)], self.skew_v[k][:-1]))
            self.skew_t[k] = np.concatenate(([tag], self.skew_t[k][:-1]))
        for j in range(C):
            if len(self.dsk_p[j]):
                self.dsk_p[j] = np.concatenate(([bottom[j]], self.dsk_p[j][:-1]))
        self.pe_a, self.pe_v, self.pe_t = a_in, v_in, t_in
        self.pe_p, self.pe_w = new_p, new_w
        self.cycle += 1

    # ------------------------------------------------------------ convenience
    @property
    def latency(self) -> int:
        return self.R + self.C - 1

    def load_weights(self, Wt: np.ndarray) -> int:
        """Load an R x C weight tile; returns cycles used (= R)."""
        Wt = check_int8(Wt, "W tile")
        if Wt.shape != (self.R, self.C):
            raise ValueError(f"weight tile must be {(self.R, self.C)}, got {Wt.shape}")
        for i in range(self.R):
            self.step(w_load=True, w_row=Wt[self.R - 1 - i])
        return self.R

    def run_tile(self, A: np.ndarray, Wt: np.ndarray) -> tuple[np.ndarray, GemmRunInfo]:
        """Load a weight tile, stream all M rows of A (M x R), collect M x C outputs."""
        A = check_int8(A, "A")
        M = A.shape[0]
        if A.shape[1] != self.R:
            raise ValueError("A must have R columns")
        start = self.cycle
        wl = self.load_weights(Wt)
        first_in = self.cycle
        out = []
        out_states = []
        for m in range(M):
            self.step(in_valid=True, in_a=A[m], tag=m)
            o = self.outputs()
            if o.valid:
                out.append(o.c.copy()); out_states.append(self.cycle)
        guard = 0
        while len(out) < M:
            self.step()
            o = self.outputs()
            if o.valid:
                out.append(o.c.copy()); out_states.append(self.cycle)
            guard += 1
            if guard > 4 * (self.R + self.C) + 8:
                raise RuntimeError("outputs never appeared")
        info = GemmRunInfo(
            first_input_step=first_in,
            first_output_state=out_states[0] if out_states else -1,
            last_output_state=out_states[-1] if out_states else -1,
            weight_load_cycles=wl,
            total_cycles=self.cycle - start,
            output_states=out_states,
        )
        return np.array(out, dtype=np.int64).reshape(M, self.C), info


def tiled_gemm_on_core(A: np.ndarray, W: np.ndarray, rows: int, cols: int):
    """Full GEMM via K/N tiling on the core model with host-side zero padding.

    Mirrors the v1 accelerator schedule: for each N tile, for each K tile,
    load weights (R cycles), stream M rows, drain, accumulate (INT32 wrap).
    Returns (C, total_core_cycles).
    """
    from .golden import pad_to_multiple

    A = check_int8(A, "A"); W = check_int8(W, "W")
    M, K = A.shape
    K2, N = W.shape
    if K != K2:
        raise ValueError("inner dims differ")
    Ap = pad_to_multiple(A, 1, rows)
    Wp = pad_to_multiple(W, rows, cols)
    kt, nt = Wp.shape[0] // rows, Wp.shape[1] // cols
    core = WSCoreModel(rows, cols)
    Cp = np.zeros((M, Wp.shape[1]), dtype=np.int64)
    for n in range(nt):
        for k in range(kt):
            part, _ = core.run_tile(Ap[:, k * rows:(k + 1) * rows],
                                    Wp[k * rows:(k + 1) * rows, n * cols:(n + 1) * cols])
            Cp[:, n * cols:(n + 1) * cols] = wrap_int32(Cp[:, n * cols:(n + 1) * cols] + part)
    return Cp[:, :N], core.cycle


def v1_tile_cycles(M: int, rows: int, cols: int) -> int:
    """Closed-form clock edges for one run_tile() (v1, no weight double-buffering).

    Weight load uses steps 0..R-1, activation rows use steps R..R+M-1, and the
    row injected at step n appears in state n + (R+C-1).  The last output is
    therefore in state (R+M-1) + (R+C-1) = 2R + C + M - 2.
    """
    return 2 * rows + cols + M - 2
