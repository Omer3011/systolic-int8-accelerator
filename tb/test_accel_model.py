"""pytest: the top-level model (model/accel_model.py) and host driver (model/driver.py).

These prove the executable top-level spec before any RTL exists:
  * tiled GEMMs (with padding) through the full host flow equal the NumPy golden,
  * CSR_PERF_CYCLES equals the cycle recurrence accel_job_cycles() exactly, for every
    variant (dbuf / pipe_in), and the v1 variant equals the v1 closed form,
  * the controller never violates the core's weight-load protocol
    (WSCoreModel raises ProtocolError if it does),
  * capacity limits are enforced by the driver, back-to-back jobs and reset work.
"""
import numpy as np
import pytest

from model.accel_model import AccelModel
from model.driver import (AccelConfig, CapacityError, plan_gemm, run_on_model, host_read,
                          accel_job_cycles, accel_job_cycles_v1, CSR_CTRL, CSR_FEATURES, CSR_ID, CSR_M,
                          ID_MAGIC)
from model.golden import gemm_int8_int32, rand_int8

SIZES = [(4, 4), (3, 5), (8, 8), (1, 1), (1, 6), (5, 1), (2, 2)]
VARIANTS = [(False, False), (True, True), (True, False), (False, True)]   # (dbuf, pipe_in)
VID = ["v1", "dbuf+pipe", "dbuf", "pipe"]


def _cfg(R, C, depth=256, dbuf=True, pipe_in=True):
    return AccelConfig(R, C, act_depth=depth, w_depth=depth, acc_depth=depth, dbuf=dbuf, pipe_in=pipe_in)


@pytest.mark.parametrize("dbuf,pipe_in", VARIANTS, ids=VID)
@pytest.mark.parametrize("R,C", SIZES)
def test_random_jobs_exact_and_cycle_formula(R, C, dbuf, pipe_in):
    cfg = _cfg(R, C, dbuf=dbuf, pipe_in=pipe_in)
    model = AccelModel(cfg)  # one instance: every job runs back-to-back on stale buffers
    rng = np.random.default_rng(R * 100 + C)
    for i in range(40):
        M = int(rng.integers(1, 20))
        K = int(rng.integers(1, 3 * R + 3))
        N = int(rng.integers(1, 3 * C + 3))
        mode = ["uniform", "extreme", "sparse"][i % 3]
        A, W = rand_int8(rng, (M, K), mode), rand_int8(rng, (K, N), mode)
        try:
            job = plan_gemm(cfg, A, W)
        except CapacityError:
            continue
        out, cyc, act = run_on_model(model, job, poll=bool(i % 2))
        assert np.array_equal(out, gemm_int8_int32(A, W)), (i, M, K, N)
        assert cyc == job.expected_cycles == accel_job_cycles(M, job.Kt, job.Nt, R, C, dbuf, pipe_in)
        if not dbuf and not pipe_in:
            assert cyc == accel_job_cycles_v1(M, job.Kt, job.Nt, R, C)
        assert act == M * job.Kt * job.Nt


def test_cycle_formula_hand_checked():
    # v1, 4x4, M=8, one tile: LOAD 4 + STREAM 8 + final drain 4+4+1 = 21
    assert accel_job_cycles(8, 1, 1, 4, 4, False, False) == accel_job_cycles_v1(8, 1, 1, 4, 4) == 21
    # v1, two tiles: 2*(4+8) + 1*(4+4-2) + 9 = 39
    assert accel_job_cycles(8, 2, 1, 4, 4, False, False) == accel_job_cycles_v1(8, 2, 1, 4, 4) == 39
    assert accel_job_cycles(0, 1, 1, 4, 4) == 0
    # dbuf, 4x4, M=16, 3 tiles: load 4, then streams back to back (M >= 2R+C-2 = 10): 4 + 3*16 + 9
    assert accel_job_cycles(16, 3, 1, 4, 4, True, False) == 4 + 48 + 9
    # pipe_in adds exactly one edge per job
    assert accel_job_cycles(16, 3, 1, 4, 4, True, True) == 4 + 48 + 10
    # dbuf, M=3 < 2R+C-2: tile 2's load (bank 0) waits for tile 0's drain:
    # t0 load 1-4, stream 5-7; t1 load 5-8, stream 9-11; t2 load commits at 7+6=13, rows 14-17,
    # stream 18-20; + 9 drain = 29
    assert accel_job_cycles(3, 3, 1, 4, 4, True, False) == 29


def test_v1_recurrence_equals_closed_form_sweep():
    for R in (1, 2, 3, 4, 8):
        for C in (1, 2, 5, 8):
            for M in (1, 2, 3, 9, 33):
                for kt in (1, 2, 3):
                    for nt in (1, 2):
                        assert accel_job_cycles(M, kt, nt, R, C, False, False) == accel_job_cycles_v1(M, kt, nt, R, C)


@pytest.mark.parametrize("dbuf,pipe_in", VARIANTS, ids=VID)
def test_done_coincides_with_last_acc_write(dbuf, pipe_in):
    cfg = _cfg(4, 4, dbuf=dbuf, pipe_in=pipe_in)
    m = AccelModel(cfg)
    rng = np.random.default_rng(1)
    job = plan_gemm(cfg, rand_int8(rng, (6, 8)), rand_int8(rng, (8, 4)))
    for a, w in job.data_writes + job.csr_writes:
        m.step(a, w, we=True)
    m.step(*job.start, we=True)
    last_we = None
    while not m.outputs().done:
        if m.outputs().acc_we:
            last_we = m.core.cycle
        m.step()
    # the state holding the last acc write request is the one right before done
    assert last_we == m.core.cycle - 1
    assert not m.outputs().busy


def test_capacity_limits_exact_fit_and_overflow():
    cfg = AccelConfig(4, 4, act_depth=32, w_depth=32, acc_depth=32)
    rng = np.random.default_rng(3)
    # ACT: Kt*M = 2*16 = 32 (exact fit); WGT: Nt*Kt*R = 2*2*4 = 16; ACC: Nt*M = 32 (exact fit)
    A, W = rand_int8(rng, (16, 8)), rand_int8(rng, (8, 8))
    out, cyc, _ = run_on_model(AccelModel(cfg), plan_gemm(cfg, A, W))
    assert np.array_equal(out, gemm_int8_int32(A, W))
    with pytest.raises(CapacityError):
        plan_gemm(cfg, rand_int8(rng, (17, 8)), rand_int8(rng, (8, 4)))   # ACT 34 > 32
    with pytest.raises(CapacityError):
        plan_gemm(cfg, rand_int8(rng, (1, 4)), rand_int8(rng, (4, 36)))   # WGT 36 > 32
    with pytest.raises(CapacityError):
        plan_gemm(cfg, rand_int8(rng, (11, 4)), rand_int8(rng, (4, 12)))  # ACC 33 > 32


def test_zero_job_and_csrs():
    cfg = _cfg(4, 4)
    m = AccelModel(cfg)
    assert host_read(m, cfg.csr(CSR_ID)) == (ID_MAGIC << 16) | (4 << 8) | 4
    assert host_read(m, cfg.csr(CSR_FEATURES)) == 3
    v1 = _cfg(4, 4, dbuf=False, pipe_in=False)
    assert host_read(AccelModel(v1), v1.csr(CSR_FEATURES)) == 0
    m.step(*plan_gemm(cfg, np.ones((1, 1), int), np.ones((1, 1), int)).start, we=True)  # M=0 CSRs
    assert m.outputs().done and not m.outputs().busy
    assert host_read(m, cfg.csr(CSR_CTRL)) == 2


def test_busy_blocks_host_writes_and_reset_keeps_buffers():
    cfg = _cfg(4, 4)
    m = AccelModel(cfg)
    rng = np.random.default_rng(4)
    A, W = rand_int8(rng, (10, 8)), rand_int8(rng, (8, 8))
    job = plan_gemm(cfg, A, W)
    for a, w in job.data_writes + job.csr_writes:
        m.step(a, w, we=True)
    m.step(*job.start, we=True)
    for a, _ in job.data_writes[:20]:          # clobber attempts while busy: ignored
        m.step(a, 0x7F7F7F7F, we=True)
    m.step(cfg.csr(CSR_M), 3, we=True)
    m.step(*job.start, we=True)                # start while busy: ignored
    m.reset()                                  # mid-job reset; buffers survive
    for a, w in job.csr_writes:
        m.step(a, w, we=True)
    m.step(*job.start, we=True)
    while not m.outputs().done:
        m.step()
    words = [host_read(m, a) for a in job.result_addrs]
    assert np.array_equal(job.assemble(words), gemm_int8_int32(A, W))
