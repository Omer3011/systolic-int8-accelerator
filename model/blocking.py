"""Host-side blocking of GEMMs larger than the on-chip buffers.

A GEMM C = A @ W (M x K x N) that does not fit one accelerator job (driver.plan_gemm
raises CapacityError) is split into independent jobs over M, K and N blocks:

    for each (m-block, n-block):         C[mb, nb]  = sum over k-blocks of
        for each k-block:                             job(A[mb, kb], W[kb, nb])

Each job is a complete plan_gemm job (load ACT + WGT, start, wait, read ACC).
Partial results over K blocks are added on the host in INT32 two's complement,
which equals the hardware's wrap-around accumulation (addition mod 2^32 is
associative), so the blocked result is bit-exact with the unblocked GEMM.

Nothing is reused between jobs (every job reloads its ACT and WGT data); that is
the v1 host protocol and is what the benchmark measures.

The block shape is chosen to minimise the predicted end-to-end host-port cycles
(`job_host_cycles`), assuming one 32-bit host access per clock.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil

from .driver import CNT_MAX, AccelConfig, accel_job_cycles


@dataclass(frozen=True)
class Block:
    m0: int
    m1: int
    k0: int
    k1: int
    n0: int
    n1: int


def job_words(cfg: AccelConfig, mb: int, kb: int, nb: int):
    """(host write words, host read words) of one job; plan_gemm's traffic exactly."""
    R, C = cfg.rows, cfg.cols
    kt, nt = ceil(kb / R), ceil(nb / C)
    writes = kt * mb * cfg.act_banks + nt * kt * R * cfg.w_banks + 3 + 1  # data, M/KT/NT, start
    reads = nt * mb * C                                                   # ACC words
    return writes, reads


def fits(cfg: AccelConfig, mb: int, kb: int, nb: int) -> bool:
    R, C = cfg.rows, cfg.cols
    kt, nt = ceil(kb / R), ceil(nb / C)
    return (mb <= CNT_MAX and kt * mb <= cfg.act_depth and nt * kt * R <= cfg.w_depth
            and nt * mb <= cfg.acc_depth)


def job_host_cycles(cfg: AccelConfig, mb: int, kb: int, nb: int) -> int:
    """Predicted host-port cycles of one job: writes + busy cycles + reads."""
    w, r = job_words(cfg, mb, kb, nb)
    return w + accel_job_cycles(mb, ceil(kb / cfg.rows), ceil(nb / cfg.cols), cfg.rows, cfg.cols,
                                cfg.dbuf, cfg.pipe_in, cfg.postproc) + r


def _splits(total: int, size: int):
    return [(s, min(s + size, total)) for s in range(0, total, size)]


def _sizes(total: int, size: int):
    """Distinct block sizes along one dimension with their counts (full blocks + remainder)."""
    full, rem = divmod(total, size)
    return [(s, c) for s, c in ((size, full), (rem, 1 if rem else 0)) if c]


def blocks_for(M: int, K: int, N: int, mb: int, kb: int, nb: int) -> list[Block]:
    return [Block(m0, m1, k0, k1, n0, n1)
            for (m0, m1) in _splits(M, mb)
            for (n0, n1) in _splits(N, nb)
            for (k0, k1) in _splits(K, kb)]


def plan_blocks(cfg: AccelConfig, M: int, K: int, N: int) -> tuple[tuple[int, int, int], list[Block]]:
    """Pick (mb, kb, nb) minimising predicted host cycles; returns the shape and its blocks."""
    R, C = cfg.rows, cfg.cols
    m_cands = sorted({ceil(M / b) for b in range(1, M + 1)})
    k_cands = sorted({min(K, ceil(ceil(K / R) / b) * R) for b in range(1, ceil(K / R) + 1)})
    n_cands = sorted({min(N, ceil(ceil(N / C) / b) * C) for b in range(1, ceil(N / C) + 1)})
    best = None
    for kb in k_cands:
        for nb in n_cands:
            for mb in m_cands:
                if not fits(cfg, mb, kb, nb):
                    continue
                cost = sum(cm * ck * cn * job_host_cycles(cfg, sm, sk, sn)
                           for sm, cm in _sizes(M, mb) for sk, ck in _sizes(K, kb)
                           for sn, cn in _sizes(N, nb))
                if best is None or cost < best[0]:
                    best = (cost, (mb, kb, nb))
    if best is None:
        raise ValueError("no block shape fits the buffers")
    mb, kb, nb = best[1]
    return (mb, kb, nb), blocks_for(M, K, N, mb, kb, nb)
