"""cocotb tests for rtl/accel_top.sv (full tiled-GEMM accelerator, v1).

The RTL runs in lock-step with model.accel_model.AccelModel, the register-level
top-level spec. Every cycle these are compared:
    busy, done, host_rvalid, host_rdata (when defined), and internal probes
    core_in_valid, core_w_load, core_out_valid, acc_we, perf_cycles, perf_active.
Every job's result is also checked bit-exact against the NumPy golden GEMM, and
CSR_PERF_CYCLES against the closed form accel_job_cycles().

CSR_PERF_CYCLES must equal the schedule recurrence accel_job_cycles() for the
variant under test (DBUF: double-buffered weights, PIPE_IN: core input stage).

Env (set by tb/run_rtl.py): ROWS, COLS, ACT_DEPTH, W_DEPTH, ACC_DEPTH, DBUF, PIPE_IN, ACCEL_NJOBS.
"""
import os
import random

import numpy as np
import cocotb
from cocotb.triggers import FallingEdge, RisingEdge

from cocotb_common import start_clock_and_reset, sig
from model.accel_model import AccelModel
from model.driver import (AccelConfig, CapacityError, plan_gemm, accel_job_cycles, CSR_CTRL, CSR_M,
                          CSR_KT, CSR_NT, CSR_PERF_CYCLES, CSR_PERF_ACTIVE, CSR_ID, CSR_ACT_DEPTH,
                          CSR_W_DEPTH, CSR_ACC_DEPTH, CSR_FEATURES, ID_MAGIC, PostProc, CSR_PP_CTRL,
                          CSR_PP_MULT, CSR_PP_SHIFT, CSR_BIAS_DEPTH)
from model.golden import gemm_int8_int32, rand_int8, postproc

PROBES = ["core_in_valid", "core_w_load", "core_out_valid", "acc_we", "out_we", "perf_cycles", "perf_active"]


def _cfg():
    e = os.environ
    return AccelConfig(int(e["ROWS"]), int(e["COLS"]), int(e["ACT_DEPTH"]),
                       int(e["W_DEPTH"]), int(e["ACC_DEPTH"]),
                       dbuf=e.get("DBUF", "1") == "1", pipe_in=e.get("PIPE_IN", "1") == "1",
                       postproc=e.get("POSTPROC", "1") == "1", bias_depth=int(e.get("BIAS_DEPTH", "64")))


class Host:
    """Drives the host port of DUT and model identically; compares them every cycle."""

    def __init__(self, dut):
        self.dut = dut
        self.cfg = _cfg()
        self.model = AccelModel(self.cfg)
        self.cycles = 0

    def check(self):
        d, o = self.dut, self.model.outputs()
        cyc = self.cycles
        assert sig(d.busy) == int(o.busy), f"cycle {cyc}: busy"
        assert sig(d.done) == int(o.done), f"cycle {cyc}: done"
        assert sig(d.host_rvalid) == int(o.host_rvalid), f"cycle {cyc}: host_rvalid"
        if o.host_rvalid and o.host_rdata is not None:
            got = sig(d.host_rdata)
            assert got == o.host_rdata, f"cycle {cyc}: host_rdata {got:#x} != model {o.host_rdata:#x}"
        for p in PROBES:
            got, exp = sig(getattr(d, p)), int(getattr(o, p))
            assert got == exp, f"cycle {cyc}: {p} {got} != model {exp}"

    async def step(self, addr=0, wdata=0, we=0, re=0):
        d = self.dut
        d.host_addr.value = addr
        d.host_wdata.value = wdata & 0xFFFFFFFF
        d.host_we.value = int(we)
        d.host_re.value = int(re)
        self.model.step(addr, wdata, we=bool(we), re=bool(re))
        await FallingEdge(d.clk)
        self.cycles += 1
        self.check()

    async def write(self, addr, data):
        await self.step(addr, data, we=1)

    async def read(self, addr):
        await self.step(addr, re=1)
        return sig(self.dut.host_rdata)

    async def wait_done(self, poll=True, max_cycles=10_000_000):
        for _ in range(max_cycles):
            if poll:
                if await self.read(self.cfg.csr(CSR_CTRL)) & 2:
                    return
            else:
                await self.step()
                if sig(self.dut.done):
                    return
        raise TimeoutError("done never rose")

    async def run_gemm(self, A, W, poll=True, reverse_readout=False, bias=None, pp=None):
        job = plan_gemm(self.cfg, A, W, bias, pp)
        for a, w in job.data_writes + job.csr_writes:
            await self.write(a, w)
        await self.write(*job.start)
        await self.wait_done(poll)
        addrs = job.result_addrs[::-1] if reverse_readout else job.result_addrs
        words = [await self.read(a) for a in addrs]
        if reverse_readout:
            words = words[::-1]
        out = job.assemble(words)
        cyc = await self.read(self.cfg.csr(CSR_PERF_CYCLES))
        act = await self.read(self.cfg.csr(CSR_PERF_ACTIVE))
        assert np.array_equal(out, gemm_int8_int32(A, W)), f"GEMM mismatch M,K,N={A.shape[0]},{A.shape[1]},{W.shape[1]}"
        assert cyc == job.expected_cycles, f"perf_cycles {cyc} != formula {job.expected_cycles}"
        assert act == job.M * job.Kt * job.Nt
        if pp is not None:
            Y = job.assemble_out([await self.read(a) for a in job.out_addrs])
            exp = postproc(out, np.zeros(W.shape[1], int) if bias is None else bias, pp.mult, pp.pre, pp.post, pp.relu)
            assert np.array_equal(Y, exp), f"post-processing mismatch {pp}"
        return job, cyc, act


async def setup(dut):
    dut.host_addr.value = 0
    dut.host_wdata.value = 0
    dut.host_we.value = 0
    dut.host_re.value = 0
    await start_clock_and_reset(dut)
    h = Host(dut)
    assert len(dut.host_addr) == h.cfg.host_aw
    h.check()
    return h


@cocotb.test()
async def test_csrs_and_buffer_readback(dut):
    h = await setup(dut)
    cfg = h.cfg
    assert await h.read(cfg.csr(CSR_ID)) == (ID_MAGIC << 16) | (cfg.cols << 8) | cfg.rows
    assert await h.read(cfg.csr(CSR_ACT_DEPTH)) == cfg.act_depth
    assert await h.read(cfg.csr(CSR_W_DEPTH)) == cfg.w_depth
    assert await h.read(cfg.csr(CSR_ACC_DEPTH)) == cfg.acc_depth
    assert await h.read(cfg.csr(CSR_FEATURES)) == (int(cfg.postproc) << 2) | (int(cfg.pipe_in) << 1) | int(cfg.dbuf)
    assert await h.read(cfg.csr(CSR_BIAS_DEPTH)) == (cfg.bias_depth if cfg.postproc else 0)
    for idx, v, kept in ((CSR_PP_CTRL, 0xFFFFFFFF, 1), (CSR_PP_MULT, 0xABCD1234, 0x1234),
                         (CSR_PP_SHIFT, 0xFFFFFFFF, 0x1F1F)):
        await h.write(cfg.csr(idx), v)
        assert await h.read(cfg.csr(idx)) == (kept if cfg.postproc else 0)
    for idx, v in ((CSR_M, 0x1234), (CSR_KT, 7), (CSR_NT, 0xFFFF)):
        await h.write(cfg.csr(idx), 0xABCD0000 | v)   # upper bits ignored
        assert await h.read(cfg.csr(idx)) == v
    rng = random.Random(1)
    for region_fn, depth, banks in ((cfg.act, cfg.act_depth, cfg.act_banks), (cfg.wgt, cfg.w_depth, cfg.w_banks)):
        ents = rng.sample(range(depth), min(depth, 64))
        vals = {(e, b): rng.getrandbits(32) for e in ents for b in range(banks)}
        for (e, b), v in vals.items():
            await h.write(region_fn(e, b), v)
        for (e, b), v in vals.items():
            assert await h.read(region_fn(e, b)) == v   # also compared to the model each cycle


@cocotb.test()
async def test_directed_gemms(dut):
    """Single tile, multi-K, multi-N, padded shapes, extremes; read-out in reverse right after done."""
    h = await setup(dut)
    R, C = h.cfg.rows, h.cfg.cols
    rng = np.random.default_rng(2)
    cases = [
        ("one_tile", rand_int8(rng, (5, R)), rand_int8(rng, (R, C))),
        ("identity", rand_int8(rng, (2 * R, R)), np.eye(R, C, dtype=np.int64)),
        ("k_tiles", rand_int8(rng, (6, 3 * R)), rand_int8(rng, (3 * R, C))),
        ("n_tiles", rand_int8(rng, (6, R)), rand_int8(rng, (R, 3 * C))),
        ("padded", rand_int8(rng, (7, 2 * R + 1)), rand_int8(rng, (2 * R + 1, C + 1))),
        ("m_is_1", rand_int8(rng, (1, 2 * R)), rand_int8(rng, (2 * R, 2 * C))),
        ("neg_neg", np.full((4, 2 * R), -128), np.full((2 * R, C), -128)),
        ("neg_pos", np.full((4, 2 * R), -128), np.full((2 * R, C), 127)),
    ]
    for name, A, W in cases:
        job, cyc, act = await h.run_gemm(A, W, reverse_readout=True)
        dut._log.info(f"{name}: M={job.M} K={job.K} N={job.N} tiles={job.Kt}x{job.Nt} cycles={cyc} ok")


@cocotb.test()
async def test_random_gemms(dut):
    """Random M, K, N (incl. non-multiples), data modes; jobs back-to-back on stale buffers."""
    h = await setup(dut)
    R, C = h.cfg.rows, h.cfg.cols
    n = int(os.environ.get("ACCEL_NJOBS", "60"))
    rng = np.random.default_rng(int(os.environ.get("SEED", "21")))
    modes = ["uniform", "extreme", "sparse"]
    done_jobs = skipped = 0
    while done_jobs < n:
        M = int(rng.integers(1, 3 * R + 6))
        K = int(rng.integers(1, 4 * R + 2))
        N = int(rng.integers(1, 3 * C + 2))
        mode = modes[done_jobs % 3]
        A, W = rand_int8(rng, (M, K), mode), rand_int8(rng, (K, N), mode)
        try:
            await h.run_gemm(A, W, poll=bool(done_jobs % 2))
        except CapacityError:
            skipped += 1
            continue
        done_jobs += 1
    dut._log.info(f"{n} random tiled GEMMs bit-exact, perf counter == model == formula; "
                  f"{h.cycles} cycles simulated ({skipped} over-capacity shapes skipped)")


@cocotb.test()
async def test_capacity_exact_fill(dut):
    """Fill ACT and ACC exactly to their depth in one job."""
    h = await setup(dut)
    cfg = h.cfg
    R, C = cfg.rows, cfg.cols
    rng = np.random.default_rng(3)
    Kt = 2
    M = cfg.act_depth // Kt
    Nt = max(1, min(cfg.acc_depth // M, cfg.w_depth // (Kt * R)))
    assert Kt * M == cfg.act_depth
    A, W = rand_int8(rng, (M, Kt * R)), rand_int8(rng, (Kt * R, Nt * C))
    job, cyc, _ = await h.run_gemm(A, W)
    dut._log.info(f"capacity: ACT {Kt * M}/{cfg.act_depth}, ACC {Nt * M}/{cfg.acc_depth}, "
                  f"WGT {Nt * Kt * R}/{cfg.w_depth} entries; {cyc} cycles ok")


@cocotb.test()
async def test_host_traffic_while_busy(dut):
    """While busy: CSR polling, attempted buffer/CSR writes and a second start are all ignored."""
    h = await setup(dut)
    cfg = h.cfg
    rng = np.random.default_rng(4)
    A, W = rand_int8(rng, (3 * cfg.rows, 2 * cfg.rows)), rand_int8(rng, (2 * cfg.rows, 2 * cfg.cols))
    job = plan_gemm(cfg, A, W)
    for a, w in job.data_writes + job.csr_writes:
        await h.write(a, w)
    await h.write(*job.start)
    prng = random.Random(5)
    traffic = 0
    while not sig(dut.done):
        r = prng.random()
        if r < 0.3:
            a, _ = job.data_writes[prng.randrange(len(job.data_writes))]
            await h.write(a, prng.getrandbits(32))
        elif r < 0.4:
            await h.write(cfg.csr(prng.choice([CSR_M, CSR_KT, CSR_NT])), prng.getrandbits(16))
        elif r < 0.45:
            await h.write(*job.start)
        elif r < 0.75:
            await h.read(cfg.csr(prng.choice([CSR_CTRL, CSR_PERF_CYCLES, CSR_PERF_ACTIVE])))
        else:
            await h.step()
        traffic += 1
    words = [await h.read(a) for a in job.result_addrs]
    assert np.array_equal(job.assemble(words), gemm_int8_int32(A, W))
    assert await h.read(cfg.csr(CSR_PERF_CYCLES)) == job.expected_cycles
    dut._log.info(f"{traffic} host transactions while busy: no effect on the job")


@cocotb.test()
async def test_reset_midjob(dut):
    """Reset in the middle of a job; buffers survive, the rerun is exact."""
    h = await setup(dut)
    cfg = h.cfg
    rng = np.random.default_rng(6)
    A, W = rand_int8(rng, (2 * cfg.rows + 1, 2 * cfg.rows)), rand_int8(rng, (2 * cfg.rows, 2 * cfg.cols))
    job = plan_gemm(cfg, A, W)
    for a, w in job.data_writes + job.csr_writes:
        await h.write(a, w)
    await h.write(*job.start)
    for _ in range(job.expected_cycles // 2):
        await h.step()
    assert sig(dut.busy)
    dut.rst.value = 1
    await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst.value = 0
    h.model.reset()
    h.check()
    assert await h.read(cfg.csr(CSR_M)) == 0       # CSRs reset, buffers kept
    for a, w in job.csr_writes:
        await h.write(a, w)
    await h.write(*job.start)
    await h.wait_done()
    words = [await h.read(a) for a in job.result_addrs]
    assert np.array_equal(job.assemble(words), gemm_int8_int32(A, W))


@cocotb.test()
async def test_zero_size_job(dut):
    h = await setup(dut)
    cfg = h.cfg
    await h.write(cfg.csr(CSR_M), 0)
    await h.write(cfg.csr(CSR_KT), 1)
    await h.write(cfg.csr(CSR_NT), 1)
    await h.write(cfg.csr(CSR_CTRL), 1)
    assert sig(dut.done) == 1 and sig(dut.busy) == 0
    assert await h.read(cfg.csr(CSR_PERF_CYCLES)) == 0


@cocotb.test()
async def test_utilization(dut):
    """Measured utilization (core-active edges / busy edges) for multi-tile GEMMs."""
    h = await setup(dut)
    cfg = h.cfg
    R, C = cfg.rows, cfg.cols
    rng = np.random.default_rng(8)
    for M in (16, 64):
        Kt = max(1, min(4, cfg.act_depth // M))
        Nt = max(1, min(4, cfg.acc_depth // M, cfg.w_depth // (Kt * R)))
        A, W = rand_int8(rng, (M, Kt * R)), rand_int8(rng, (Kt * R, Nt * C))
        job, cyc, act = await h.run_gemm(A, W)
        assert cyc == accel_job_cycles(M, Kt, Nt, R, C, cfg.dbuf, cfg.pipe_in, cfg.postproc)
        dut._log.info(f"dbuf={int(cfg.dbuf)} pipe={int(cfg.pipe_in)} R={R} C={C} M={M} K={Kt * R} N={Nt * C}: {cyc} busy cycles, "
                      f"{act} active, utilization {act / cyc:.3f}, MACs/cycle {act * R * C / cyc:.2f}")


@cocotb.test()
async def test_postproc_gemms(dut):
    """POSTPROC: random GEMMs + INT32 bias + requantize/ReLU/saturate; packed INT8 OUT == golden.

    Covers bias extremes (INT32 wrap), shifts 0..31, saturation at both ends and ReLU;
    the BIAS buffer is read back and the raw INT32 ACC is still checked in run_gemm.
    """
    h = await setup(dut)
    cfg = h.cfg
    if not cfg.postproc:
        dut._log.info("POSTPROC=0: OUT / BIAS views read 0")
        await h.write(cfg.bias(0, 0), 0x1234)
        assert await h.read(cfg.bias(0, 0)) == 0 and await h.read(cfg.out(0, 0)) == 0
        return
    R, C = cfg.rows, cfg.cols
    rng = np.random.default_rng(11)
    n_jobs = max(4, int(os.environ.get("ACCEL_NJOBS", "60")) // 2)
    done = 0
    while done < n_jobs:
        M = int(rng.integers(1, 3 * R + 6))
        K = int(rng.integers(1, 3 * R + 3))
        N = int(rng.integers(1, 3 * C + 3))
        A = rand_int8(rng, (M, K), ["uniform", "extreme", "sparse"][done % 3])
        W = rand_int8(rng, (K, N), ["uniform", "extreme", "sparse"][done % 3])
        bias = rng.integers(-(1 << 31), 1 << 31, N) if done % 5 == 0 else rng.integers(-20000, 20000, N)
        pp = PostProc(int(rng.integers(0, 1 << 16)),
                      int(rng.integers(0, 32)) if done % 7 == 0 else int(rng.integers(0, 6)),
                      int(rng.integers(0, 32)) if done % 4 == 0 else int(rng.integers(8, 22)),
                      bool(done % 3 == 0))
        try:
            job, _, _ = await h.run_gemm(A, W, poll=bool(done % 2), bias=bias, pp=pp)
        except CapacityError:
            continue
        bp = np.zeros(job.Nt * C, dtype=np.int64)
        bp[:N] = bias
        for n in range(job.Nt):
            for j in range(C):
                assert await h.read(cfg.bias(n, j)) == int(bp[n * C + j]) & 0xFFFFFFFF
        done += 1
    dut._log.info(f"post-processed GEMMs checked: {done}")
