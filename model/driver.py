"""Host-side driver for accel_top: address map, tiling, padding, memory images.

Everything the host software needs to run a GEMM on the accelerator lives
here, and both the Python top-level model (model/accel_model.py) and the
cocotb testbench (tb/test_accel.py) use it, so they drive identical traffic.

Address map (32-bit word addresses, HOST_AW bits; docs/spec.md section 4):
    addr[HOST_AW-1:HOST_AW-2] = region   0 CSR | 1 ACT | 2 WGT | 3 ACC
    addr[HOST_AW-3:0]          = offset   CSR: index;  buffers: (entry << BB) | bank
    region 3 has views, offset[HOST_AW-3:HOST_AW-4]: 0 ACC (INT32) | 1 OUT (packed INT8) | 2 BIAS
A buffer entry is one array-wide row, stored as 32-bit banks:
    ACT entry = ROWS x INT8  -> ceil(ROWS/4) banks   (element k: bank k//4, byte k%4)
    WGT entry = COLS x INT8  -> ceil(COLS/4) banks
    ACC entry = COLS x INT32 -> COLS banks            (bank j = column j)
BB = clog2(banks) for that region.

Buffer layout of a job (Kt = ceil(K/R), Nt = ceil(N/C)):
    ACT[k*M + m]            = A[m, k*R:(k+1)*R]                (zero-padded in K)
    WGT[(n*Kt + k)*R + r]   = W[k*R + r, n*C:(n+1)*C]          (zero-padded in K, N)
    ACC[n*M + m]            = C[m, n*C:(n+1)*C]                (INT32)
    OUT[n*M + m]            = postproc(C[m, n*C:(n+1)*C])      (INT8, last K tile; POSTPROC=1)
    BIAS[n]                 = bias[n*C:(n+1)*C]                (INT32)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .golden import check_int8, pad_to_multiple, PP_MULT_MAX, PP_SHIFT_MAX

REGION_CSR, REGION_ACT, REGION_WGT, REGION_ACC = 0, 1, 2, 3
VIEW_ACC, VIEW_OUT, VIEW_BIAS = 0, 1, 2   # views of REGION_ACC

# CSR word indices
CSR_CTRL = 0         # W: bit0 = start (ignored while busy).  R: bit0 busy, bit1 done
CSR_M = 1            # rows of A (1..65535)
CSR_KT = 2           # K tiles
CSR_NT = 3           # N tiles
CSR_PERF_CYCLES = 4  # R: clock edges spent busy in the last job
CSR_PERF_ACTIVE = 5  # R: edges on which the core consumed an activation row
CSR_ID = 6           # R: {16'hA1CC, COLS[7:0], ROWS[7:0]}
CSR_ACT_DEPTH = 7
CSR_W_DEPTH = 8
CSR_ACC_DEPTH = 9
CSR_FEATURES = 10    # R: bit0 DBUF (double-buffered weights), bit1 PIPE_IN (core input register stage),
                     #    bit2 POSTPROC (INT8 post-processing)
CSR_PP_CTRL = 11     # R/W: bit0 ReLU
CSR_PP_MULT = 12     # R/W [15:0]: requantization multiplier
CSR_PP_SHIFT = 13    # R/W: [4:0] pre-shift, [12:8] post-shift
CSR_BIAS_DEPTH = 14  # R
PP_LATENCY = 5       # extra drain edges with POSTPROC=1 (spec 4.5)
ID_MAGIC = 0xA1CC
CNT_MAX = (1 << 16) - 1


def clog2(n: int) -> int:
    """Verilog $clog2."""
    return (n - 1).bit_length() if n > 1 else 0


class CapacityError(ValueError):
    pass


@dataclass(frozen=True)
class AccelConfig:
    rows: int
    cols: int
    act_depth: int = 1024
    w_depth: int = 1024
    acc_depth: int = 1024
    host_aw: int = 20
    dbuf: bool = True      # RTL parameter DBUF
    pipe_in: bool = True   # RTL parameter PIPE_IN
    postproc: bool = True  # RTL parameter POSTPROC
    bias_depth: int = 64   # RTL parameter BIAS_DEPTH

    def __post_init__(self):
        for d in (self.act_depth, self.w_depth, self.acc_depth, self.bias_depth):
            if d < 2 or d & (d - 1):
                raise ValueError("buffer depths must be powers of two >= 2")
        if self.rows < 1 or self.cols < 1:
            raise ValueError("rows/cols must be >= 1")
        if self.w_depth < self.rows:
            raise ValueError("w_depth must hold at least one weight tile")
        view_w = self.off_w - 2
        if clog2(self.acc_depth) + self.acc_bb > view_w or clog2(self.bias_depth) + self.acc_bb > view_w:
            raise ValueError("ACC / BIAS do not fit below the ACC view bits")

    # derived geometry (mirrors accel_top localparams)
    @property
    def act_banks(self): return (self.rows * 8 + 31) // 32
    @property
    def w_banks(self): return (self.cols * 8 + 31) // 32
    @property
    def acc_banks(self): return self.cols
    @property
    def act_bb(self): return clog2(self.act_banks)
    @property
    def w_bb(self): return clog2(self.w_banks)
    @property
    def acc_bb(self): return clog2(self.acc_banks)
    @property
    def out_banks(self): return (self.cols * 8 + 31) // 32
    @property
    def out_bb(self): return clog2(self.out_banks)
    @property
    def off_w(self): return self.host_aw - 2

    def addr(self, region: int, offset: int) -> int:
        if not 0 <= offset < (1 << self.off_w):
            raise CapacityError("offset does not fit the host address space")
        return (region << self.off_w) | offset

    def csr(self, idx): return self.addr(REGION_CSR, idx)
    def act(self, entry, bank): return self.addr(REGION_ACT, (entry << self.act_bb) | bank)
    def wgt(self, entry, bank): return self.addr(REGION_WGT, (entry << self.w_bb) | bank)
    def acc(self, entry, bank): return self.addr(REGION_ACC, (entry << self.acc_bb) | bank)
    def out(self, entry, group): return self.addr(REGION_ACC, (VIEW_OUT << (self.off_w - 2)) | (entry << self.out_bb) | group)
    def bias(self, entry, bank): return self.addr(REGION_ACC, (VIEW_BIAS << (self.off_w - 2)) | (entry << self.acc_bb) | bank)


def pack_int8_words(vals, n_words: int) -> list[int]:
    """Pack signed INT8 values into 32-bit words, element i in word i//4, byte i%4."""
    words = [0] * n_words
    for i, v in enumerate(vals):
        words[i // 4] |= (int(v) & 0xFF) << (8 * (i % 4))
    return words


def unpack_int8_words(words, n: int) -> list[int]:
    out = []
    for i in range(n):
        b = (words[i // 4] >> (8 * (i % 4))) & 0xFF
        out.append(b - 256 if b & 0x80 else b)
    return out


def to_int32(word: int) -> int:
    word &= 0xFFFFFFFF
    return word - (1 << 32) if word >> 31 else word


def accel_job_cycles_v1(M: int, Kt: int, Nt: int, rows: int, cols: int) -> int:
    """Closed form of the v1 schedule (dbuf=False, pipe_in=False), spec section 4.4.

    Every tile: R load edges + M stream edges. Between tiles: a drain of
    max(R+C-2, 1) edges (the earliest legal next weight load). After the last
    tile: R+C+1 edges, so the final accumulator write lands on the same edge
    that raises `done`.
    """
    if min(M, Kt, Nt) == 0:
        return 0
    T = Kt * Nt
    return T * (rows + M) + (T - 1) * max(rows + cols - 2, 1) + (rows + cols + 1)


def accel_job_cycles(M: int, Kt: int, Nt: int, rows: int, cols: int,
                     dbuf: bool = True, pipe_in: bool = True, postproc: bool = False) -> int:
    """CSR_PERF_CYCLES of one job: the controller schedule as a recurrence over tiles.

    Edge 0 = the start edge. For tile t (bank t % NB, NB = 2 if dbuf else 1):
        Y_t  edge the load engine commits to loading t   (Y_0 = 0)
             = max(X_{t-1}, E_{t-NB} + D)                 D = max(R+C-2, 1)
        X_t  = Y_t + R                                   last weight-row read
        Z_t  edge the stream engine commits to t          (Z_0 = X_0)
             = max(E_{t-1}, X_t), or max(E_{t-1}+1, X_t) when M == 1
        E_t  = Z_t + M                                   last activation-row read
    busy edges = E_{T-1} + R + C + 1 + pipe_in + PP_LATENCY * postproc.
    With dbuf=False, pipe_in=False this equals accel_job_cycles_v1 exactly.
    """
    if min(M, Kt, Nt) == 0:
        return 0
    R, C = rows, cols
    NB = 2 if dbuf else 1
    D = max(R + C - 2, 1)
    T = Kt * Nt
    E = []
    X_prev = E_prev = None
    for t in range(T):
        if t == 0:
            Y = 0
        else:
            Y = X_prev
            if t >= NB:
                Y = max(Y, E[t - NB] + D)
        X = Y + R
        if t == 0:
            Z = X
        else:
            Z = max(E_prev + (1 if M == 1 else 0), X)
        E_t = Z + M
        E.append(E_t)
        X_prev, E_prev = X, E_t
    return E[-1] + R + C + 1 + int(pipe_in) + PP_LATENCY * int(postproc)


@dataclass(frozen=True)
class PostProc:
    """INT8 post-processing of one job (spec 4.5): y = clamp(round((acc + bias) * mult / 2**(pre+post)))."""
    mult: int
    pre: int
    post: int
    relu: bool = False

    def __post_init__(self):
        if not (0 <= self.mult <= PP_MULT_MAX and 0 <= self.pre <= PP_SHIFT_MAX and 0 <= self.post <= PP_SHIFT_MAX):
            raise ValueError("post-processing parameter out of range")

    def csr_words(self):
        return {CSR_PP_CTRL: int(self.relu), CSR_PP_MULT: self.mult, CSR_PP_SHIFT: self.pre | (self.post << 8)}


@dataclass
class GemmJob:
    cfg: AccelConfig
    M: int
    K: int
    N: int
    Kt: int
    Nt: int
    data_writes: list = field(default_factory=list)   # (addr, word) into ACT/WGT
    csr_writes: list = field(default_factory=list)    # (addr, word) M, KT, NT
    result_addrs: list = field(default_factory=list)  # ACC words, order (n, m, j)
    pp: PostProc | None = None
    out_addrs: list = field(default_factory=list)     # OUT words (packed INT8), order (n, m, group)

    @property
    def start(self):
        return (self.cfg.csr(CSR_CTRL), 1)

    @property
    def expected_cycles(self):
        return accel_job_cycles(self.M, self.Kt, self.Nt, self.cfg.rows, self.cfg.cols,
                                self.cfg.dbuf, self.cfg.pipe_in, self.cfg.postproc)

    def assemble(self, words) -> np.ndarray:
        """Turn the ACC words read back (in result_addrs order) into C (M x N)."""
        cfg, M, Nt = self.cfg, self.M, self.Nt
        if len(words) != len(self.result_addrs):
            raise ValueError("wrong number of result words")
        Cp = np.zeros((M, Nt * cfg.cols), dtype=np.int64)
        it = iter(words)
        for n in range(Nt):
            for m in range(M):
                for j in range(cfg.cols):
                    Cp[m, n * cfg.cols + j] = to_int32(next(it))
        return Cp[:, :self.N]

    def assemble_out(self, words) -> np.ndarray:
        """Turn the OUT words read back (in out_addrs order) into the INT8 result (M x N)."""
        cfg, M, Nt = self.cfg, self.M, self.Nt
        if len(words) != len(self.out_addrs):
            raise ValueError("wrong number of OUT words")
        Y = np.zeros((M, Nt * cfg.cols), dtype=np.int64)
        it = iter(words)
        for n in range(Nt):
            for m in range(M):
                row = [next(it) for _ in range(cfg.out_banks)]
                Y[m, n * cfg.cols:(n + 1) * cfg.cols] = unpack_int8_words(row, cfg.cols)
        return Y[:, :self.N]


def plan_gemm(cfg: AccelConfig, A: np.ndarray, W: np.ndarray, bias=None, pp: PostProc | None = None) -> GemmJob:
    """Tile, pad and lay out C = A @ W for the accelerator; checks capacities.

    With pp (needs cfg.postproc), the job also loads the INT32 bias (length N, default 0)
    and the post-processing CSRs, and out_addrs lists the packed INT8 results.
    """
    A = check_int8(A, "A")
    W = check_int8(W, "W")
    if A.ndim != 2 or W.ndim != 2 or A.shape[1] != W.shape[0]:
        raise ValueError(f"shape mismatch {A.shape} x {W.shape}")
    M, K = A.shape
    N = W.shape[1]
    R, C = cfg.rows, cfg.cols
    if min(M, K, N) < 1:
        raise ValueError("empty GEMM")
    Ap = pad_to_multiple(A, 1, R)
    Wp = pad_to_multiple(W, R, C)
    Kt, Nt = Wp.shape[0] // R, Wp.shape[1] // C
    if M > CNT_MAX or Kt > CNT_MAX or Nt > CNT_MAX:
        raise CapacityError("M / K tiles / N tiles exceed the 16-bit CSRs")
    if Kt * M > cfg.act_depth:
        raise CapacityError(f"ACT needs {Kt * M} entries > {cfg.act_depth}")
    if Nt * Kt * R > cfg.w_depth:
        raise CapacityError(f"WGT needs {Nt * Kt * R} entries > {cfg.w_depth}")
    if Nt * M > cfg.acc_depth:
        raise CapacityError(f"ACC needs {Nt * M} entries > {cfg.acc_depth}")
    if bias is not None and pp is None:
        raise ValueError("a bias needs post-processing parameters")
    if pp is not None:
        if not cfg.postproc:
            raise ValueError("this accelerator was built without POSTPROC")
        if Nt > cfg.bias_depth:
            raise CapacityError(f"BIAS needs {Nt} entries > {cfg.bias_depth}")
        bias = np.zeros(N, dtype=np.int64) if bias is None else np.asarray(bias, dtype=np.int64)
        if bias.shape != (N,) or bias.min() < -(1 << 31) or bias.max() >= 1 << 31:
            raise ValueError("bias must be N INT32 values")

    job = GemmJob(cfg, M, K, N, Kt, Nt, pp=pp)
    for k in range(Kt):
        for m in range(M):
            for b, w in enumerate(pack_int8_words(Ap[m, k * R:(k + 1) * R], cfg.act_banks)):
                job.data_writes.append((cfg.act(k * M + m, b), w))
    for n in range(Nt):
        for k in range(Kt):
            for r in range(R):
                row = Wp[k * R + r, n * C:(n + 1) * C]
                for b, w in enumerate(pack_int8_words(row, cfg.w_banks)):
                    job.data_writes.append((cfg.wgt((n * Kt + k) * R + r, b), w))
    job.csr_writes = [(cfg.csr(CSR_M), M), (cfg.csr(CSR_KT), Kt), (cfg.csr(CSR_NT), Nt)]
    if pp is not None:
        bp = np.zeros(Nt * C, dtype=np.int64)
        bp[:N] = bias
        for n in range(Nt):
            for j in range(C):
                job.data_writes.append((cfg.bias(n, j), int(bp[n * C + j]) & 0xFFFFFFFF))
        job.csr_writes += [(cfg.csr(i), v) for i, v in pp.csr_words().items()]
        for n in range(Nt):
            for m in range(M):
                for g in range(cfg.out_banks):
                    job.out_addrs.append(cfg.out(n * M + m, g))
    for n in range(Nt):
        for m in range(M):
            for j in range(C):
                job.result_addrs.append(cfg.acc(n * M + m, j))
    return job


def run_on_model(model, job: GemmJob, poll: bool = True):
    """Run a job on AccelModel exactly as a host would; returns (C, perf_cycles, perf_active)."""
    cfg = job.cfg
    for a, w in job.data_writes + job.csr_writes:
        model.step(a, w, we=True)
    model.step(*job.start, we=True)
    while True:
        if poll:
            st = host_read(model, cfg.csr(CSR_CTRL))
            if st & 2:
                break
        else:
            model.step()
            if model.outputs().done:
                break
    words = [host_read(model, a) for a in job.result_addrs]
    cyc = host_read(model, cfg.csr(CSR_PERF_CYCLES))
    act = host_read(model, cfg.csr(CSR_PERF_ACTIVE))
    return job.assemble(words), cyc, act


def host_read(model, addr: int) -> int:
    model.step(addr, re=True)
    o = model.outputs()
    assert o.host_rvalid and o.host_rdata is not None
    return o.host_rdata
