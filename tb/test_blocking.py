"""pytest: host-side GEMM blocking (model/blocking.py) on the register-level top model.

Checks that blocked GEMMs larger than the buffers are bit-exact with NumPy, that
every job's perf counter matches the closed form, and that the predicted host
cycles of a job equal the cycles a host actually spends driving the model.
"""
import numpy as np
import pytest

from model.accel_model import AccelModel
from model.blocking import blocks_for, fits, job_host_cycles, job_words, plan_blocks
from model.driver import AccelConfig, CSR_CTRL, CSR_PERF_CYCLES, accel_job_cycles, plan_gemm, to_int32
from model.golden import gemm_int8_int32, rand_int8, wrap_int32


class CountingHost:
    """Drives AccelModel one access per clock, without polling, and counts clocks."""

    def __init__(self, cfg):
        self.cfg, self.m, self.clocks = cfg, AccelModel(cfg), 0

    def step(self, *a, **k):
        self.m.step(*a, **k)
        self.clocks += 1

    def read(self, addr):
        self.step(addr, re=True)
        return self.m.outputs().host_rdata

    def run_job(self, A, W):
        job = plan_gemm(self.cfg, A, W)
        t0 = self.clocks
        for a, w in job.data_writes + job.csr_writes:
            self.step(a, w, we=True)
        self.step(*job.start, we=True)
        while not self.m.outputs().done:
            self.step()
        words = [self.read(a) for a in job.result_addrs]
        spent = self.clocks - t0
        perf = self.read(self.cfg.csr(CSR_PERF_CYCLES))
        return job, job.assemble(words), perf, spent


def run_blocked(host, A, W):
    M, K = A.shape
    N = W.shape[1]
    _, blocks = plan_blocks(host.cfg, M, K, N)
    C = np.zeros((M, N), dtype=np.int64)
    for b in blocks:
        job, part, perf, spent = host.run_job(A[b.m0:b.m1, b.k0:b.k1], W[b.k0:b.k1, b.n0:b.n1])
        assert perf == job.expected_cycles
        mb, kb, nb = b.m1 - b.m0, b.k1 - b.k0, b.n1 - b.n0
        assert spent == job_host_cycles(host.cfg, mb, kb, nb), (spent, job_host_cycles(host.cfg, mb, kb, nb))
        C[b.m0:b.m1, b.n0:b.n1] = wrap_int32(C[b.m0:b.m1, b.n0:b.n1] + part)
    return C, blocks


@pytest.mark.parametrize("R,C", [(4, 4), (3, 5), (2, 2)])
def test_blocked_gemm_bit_exact(R, C):
    rng = np.random.default_rng(R * 10 + C)
    cfg = AccelConfig(R, C, 16, 16, 16)  # tiny buffers force M, K and N blocking
    host = CountingHost(cfg)
    for _ in range(12):
        M, K, N = (int(x) for x in rng.integers(1, 40, 3))
        A, W = rand_int8(rng, (M, K)), rand_int8(rng, (K, N))
        out, blocks = run_blocked(host, A, W)
        assert np.array_equal(out, gemm_int8_int32(A, W)), (M, K, N)


def test_blocked_k_split_wraps_like_hardware():
    """Extreme operands with K blocks: host INT32 add must equal one long hardware accumulation."""
    cfg = AccelConfig(2, 2, 4, 4, 4)
    A = np.full((3, 37), -128, dtype=np.int64)
    W = np.full((37, 3), -128, dtype=np.int64)
    out, blocks = run_blocked(CountingHost(cfg), A, W)
    assert len({(b.k0, b.k1) for b in blocks}) > 1
    assert np.array_equal(out, gemm_int8_int32(A, W))


def test_plan_respects_capacity_and_covers_everything():
    cfg = AccelConfig(4, 4, 1024, 1024, 1024)
    for (M, K, N) in [(64, 64, 64), (128, 128, 128), (256, 256, 256), (100, 300, 70)]:
        (mb, kb, nb), blocks = plan_blocks(cfg, M, K, N)
        assert fits(cfg, mb, kb, nb)
        cover = np.zeros((M, K, N), dtype=np.int32)
        for b in blocks:
            assert fits(cfg, b.m1 - b.m0, b.k1 - b.k0, b.n1 - b.n0)
            cover[b.m0:b.m1, b.k0:b.k1, b.n0:b.n1] += 1
        assert (cover == 1).all()


def test_single_job_when_it_fits():
    cfg = AccelConfig(8, 8, 1024, 1024, 1024)
    (mb, kb, nb), blocks = plan_blocks(cfg, 64, 64, 64)
    assert len(blocks) == 1 and (mb, kb, nb) == (64, 64, 64)
    w, r = job_words(cfg, 64, 64, 64)
    assert w == 8 * 64 * 2 + 8 * 8 * 8 * 2 + 4 and r == 64 * 64
