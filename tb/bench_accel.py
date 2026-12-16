"""Phase 6 RTL benchmark: GEMMs on accel_top, cycle counts measured in simulation.

For every size in BENCH_SIZES (cubic M = K = N) one random INT8 GEMM is run on the
RTL exactly as a host would over the 32-bit port, one host access per clock:
blocks from model/blocking.plan_blocks, each block = write ACT/WGT/CSRs, start,
wait for `done` (no polling traffic), read the ACC words. Partial sums over K
blocks are added on the host (INT32 wrap). Measured per GEMM:
    compute cycles  = sum of CSR_PERF_CYCLES over the jobs (hardware counter)
    active cycles   = sum of CSR_PERF_ACTIVE (edges the core consumed a row)
    host cycles     = clocks from the first write to the last ACC read, all jobs
Checks: result bit-exact vs NumPy; every PERF_CYCLES equals the closed form;
measured host cycles equal the planner's prediction exactly.
Writes results/bench/rtl_<R>x<C>_d<DBUF>p<PIPE_IN>.json (Phase 6 files without the suffix
are the v1 RTL baseline).

Env: ROWS, COLS, ACT_DEPTH, W_DEPTH, ACC_DEPTH, DBUF, PIPE_IN, BENCH_SIZES (default "64,128,256").
"""
import json
import os
from pathlib import Path

import numpy as np
import cocotb
from cocotb.triggers import FallingEdge, RisingEdge
from cocotb.utils import get_sim_time

from cocotb_common import ROOT, start_clock_and_reset, sig
from model.blocking import job_host_cycles, plan_blocks
from model.driver import AccelConfig, CSR_PERF_ACTIVE, CSR_PERF_CYCLES, plan_gemm
from model.golden import gemm_int8_int32, rand_int8, wrap_int32

CLK_NS = 10


def _cfg():
    e = os.environ
    return AccelConfig(int(e["ROWS"]), int(e["COLS"]), int(e["ACT_DEPTH"]), int(e["W_DEPTH"]), int(e["ACC_DEPTH"]),
                       dbuf=e.get("DBUF", "1") == "1", pipe_in=e.get("PIPE_IN", "1") == "1",
                       postproc=e.get("POSTPROC", "0") == "1")


def _now():
    return int(get_sim_time("ns")) // CLK_NS


class Port:
    def __init__(self, dut):
        self.d = dut

    async def access(self, addr=0, wdata=0, we=0, re=0):
        d = self.d
        d.host_addr.value = addr
        d.host_wdata.value = wdata & 0xFFFFFFFF
        d.host_we.value = we
        d.host_re.value = re
        await FallingEdge(d.clk)

    async def read(self, addr):
        await self.access(addr, re=1)
        assert sig(self.d.host_rvalid)
        return sig(self.d.host_rdata)

    async def job(self, cfg, A, W):
        job = plan_gemm(cfg, A, W)
        t0 = _now()
        for a, w in job.data_writes + job.csr_writes:
            await self.access(a, w, we=1)
        await self.access(*job.start, we=1)
        if not sig(self.d.done):
            await self.access()          # idle; one host clock per wait cycle
            while not sig(self.d.done):
                await RisingEdge(self.d.done)
                await FallingEdge(self.d.clk)
        self.d.host_we.value = 0
        words = [await self.read(a) for a in job.result_addrs]
        spent = _now() - t0
        perf = await self.read(cfg.csr(CSR_PERF_CYCLES))
        act = await self.read(cfg.csr(CSR_PERF_ACTIVE))
        assert perf == job.expected_cycles, f"perf {perf} != formula {job.expected_cycles}"
        assert act == job.M * job.Kt * job.Nt
        return job.assemble(words), perf, act, spent


@cocotb.test()
async def bench_gemms(dut):
    cfg = _cfg()
    dut.host_addr.value = 0
    dut.host_wdata.value = 0
    dut.host_we.value = 0
    dut.host_re.value = 0
    await start_clock_and_reset(dut)
    port = Port(dut)
    rng = np.random.default_rng(2026)
    rows = []
    for n in (int(s) for s in os.environ.get("BENCH_SIZES", "64,128,256").split(",")):
        M = K = N = n
        A, W = rand_int8(rng, (M, K)), rand_int8(rng, (K, N))
        shape, blocks = plan_blocks(cfg, M, K, N)
        C = np.zeros((M, N), dtype=np.int64)
        compute = active = host = predicted = 0
        for b in blocks:
            part, perf, act, spent = await port.job(cfg, A[b.m0:b.m1, b.k0:b.k1], W[b.k0:b.k1, b.n0:b.n1])
            C[b.m0:b.m1, b.n0:b.n1] = wrap_int32(C[b.m0:b.m1, b.n0:b.n1] + part)
            compute += perf
            active += act
            host += spent
            predicted += job_host_cycles(cfg, b.m1 - b.m0, b.k1 - b.k0, b.n1 - b.n0)
        assert np.array_equal(C, gemm_int8_int32(A, W)), f"GEMM {n}^3 mismatch"
        assert host == predicted, f"host cycles {host} != predicted {predicted}"
        macs = M * K * N
        row = {"rows": cfg.rows, "cols": cfg.cols, "variant": f"d{int(cfg.dbuf)}p{int(cfg.pipe_in)}" + ("q1" if cfg.postproc else ""), "M": M, "K": K, "N": N, "macs": macs,
               "block_shape_mkn": list(shape), "jobs": len(blocks),
               "compute_cycles": compute, "active_cycles": active, "host_cycles": host,
               "utilization_compute": round(macs / (compute * cfg.rows * cfg.cols), 4),
               "macs_per_cycle_compute": round(macs / compute, 2),
               "macs_per_cycle_end_to_end": round(macs / host, 2),
               "bit_exact": True}
        rows.append(row)
        dut._log.info(f"{cfg.rows}x{cfg.cols} {n}^3: {len(blocks)} jobs, compute {compute} cyc "
                      f"({row['macs_per_cycle_compute']} MACs/cyc, util {row['utilization_compute']}), "
                      f"end-to-end {host} cyc ({row['macs_per_cycle_end_to_end']} MACs/cyc), bit-exact")
    out = Path(ROOT) / "results" / "bench"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"rtl_{cfg.rows}x{cfg.cols}_d{int(cfg.dbuf)}p{int(cfg.pipe_in)}.json").write_text(json.dumps(rows, indent=1) + "\n", encoding="utf-8")
