"""Phase 8 demo: the quantized digits MLP (model/mlp.py) run layer by layer on accel_top.

Layer 1: one GEMM job per batch with bias + requantize + ReLU in the POSTPROC pipeline;
         the host reads back the packed INT8 hidden activations (OUT view).
Layer 2: one GEMM job per batch on those INT8 activations, no post-processing; the host
         reads the INT32 logits (ACC view), adds the 10 biases and takes the argmax.
Every hidden activation and every logit must equal the integer reference exactly, and
every job's busy cycles must equal accel_job_cycles(). Writes results/mlp/rtl_<R>x<C>.json.

Env: ROWS, COLS, ACT_DEPTH, W_DEPTH, ACC_DEPTH, DBUF, PIPE_IN, POSTPROC (must be 1),
     BIAS_DEPTH, MLP_BATCH (default 120).
"""
import json
import os

import numpy as np
import cocotb
from cocotb.triggers import FallingEdge, RisingEdge
from cocotb.utils import get_sim_time

from pathlib import Path

from cocotb_common import ROOT as _ROOT, start_clock_and_reset, sig
from model.driver import AccelConfig, PostProc, CSR_PERF_CYCLES, plan_gemm
from model.mlp import int8_forward

CLK_NS = 10
ROOT = Path(_ROOT)


def _cfg():
    e = os.environ
    return AccelConfig(int(e["ROWS"]), int(e["COLS"]), int(e["ACT_DEPTH"]), int(e["W_DEPTH"]), int(e["ACC_DEPTH"]),
                       dbuf=e.get("DBUF", "1") == "1", pipe_in=e.get("PIPE_IN", "1") == "1",
                       postproc=e.get("POSTPROC", "1") == "1", bias_depth=int(e.get("BIAS_DEPTH", "64")))


def _now():
    return int(get_sim_time("ns")) // CLK_NS


class Port:
    def __init__(self, dut):
        self.d = dut
        self.writes = self.reads = 0

    async def access(self, addr=0, wdata=0, we=0, re=0):
        d = self.d
        d.host_addr.value = addr
        d.host_wdata.value = wdata & 0xFFFFFFFF
        d.host_we.value = we
        d.host_re.value = re
        self.writes += int(bool(we))
        self.reads += int(bool(re))
        await FallingEdge(d.clk)

    async def read(self, addr):
        await self.access(addr, re=1)
        assert sig(self.d.host_rvalid)
        return sig(self.d.host_rdata)

    async def run(self, job, out_int8):
        for a, w in job.data_writes + job.csr_writes:
            await self.access(a, w, we=1)
        await self.access(*job.start, we=1)
        if not sig(self.d.done):
            await self.access()
            while not sig(self.d.done):
                await RisingEdge(self.d.done)
                await FallingEdge(self.d.clk)
        self.d.host_we.value = 0
        if out_int8:
            res = job.assemble_out([await self.read(a) for a in job.out_addrs])
        else:
            res = job.assemble([await self.read(a) for a in job.result_addrs])
        busy = await self.read(job.cfg.csr(CSR_PERF_CYCLES))
        assert busy == job.expected_cycles, f"busy {busy} != formula {job.expected_cycles}"
        return res, busy


@cocotb.test()
async def mlp_digits(dut):
    cfg = _cfg()
    assert cfg.postproc, "the MLP demo needs POSTPROC=1"
    for s in (dut.host_addr, dut.host_wdata, dut.host_we, dut.host_re):
        s.value = 0
    await start_clock_and_reset(dut)
    port = Port(dut)
    q = dict(np.load(ROOT / "results" / "mlp" / "mlp_digits.npz"))
    Xte, yte = q["Xte"].astype(np.int64), q["yte"]
    H_ref, Z_ref, pred_ref = int8_forward(Xte, q)
    mult, pre, post = (int(v) for v in q["pp1"])
    pp1 = PostProc(mult, pre, post, relu=True)
    # largest batch (<= MLP_BATCH) whose jobs fit the ACT and ACC buffers in both layers
    R, C = cfg.rows, cfg.cols
    (K1, Hd), (K2, Nc) = q["W1q"].shape, q["W2q"].shape
    kt, nt = max(-(-K1 // R), -(-K2 // R)), max(-(-Hd // C), -(-Nc // C))
    batch = min(int(os.environ.get("MLP_BATCH", "120")), cfg.act_depth // kt, cfg.acc_depth // nt)

    H = np.zeros_like(H_ref)
    Z = np.zeros_like(Z_ref)
    stats = {"layer1": {"jobs": 0, "busy": 0, "macs": 0}, "layer2": {"jobs": 0, "busy": 0, "macs": 0}}
    t0 = _now()
    for s in range(0, len(Xte), batch):
        sl = slice(s, min(s + batch, len(Xte)))
        j1 = plan_gemm(cfg, Xte[sl], q["W1q"], q["b1q"], pp1)
        H[sl], b1 = await port.run(j1, out_int8=True)
        j2 = plan_gemm(cfg, H[sl], q["W2q"])
        acc2, b2 = await port.run(j2, out_int8=False)
        Z[sl] = acc2 + q["b2q"]                       # 10 bias adds per image on the host
        for k, j, b in (("layer1", j1, b1), ("layer2", j2, b2)):
            stats[k]["jobs"] += 1
            stats[k]["busy"] += b
            stats[k]["macs"] += j.M * j.K * j.N
    total = _now() - t0
    assert np.array_equal(H, H_ref), "hidden activations differ from the INT8 reference"
    assert np.array_equal(Z, Z_ref), "logits differ from the INT8 reference"
    pred = Z.argmax(axis=1)
    acc = float((pred == yte).mean())
    dut._log.info(f"MLP digits on {cfg.rows}x{cfg.cols}: {len(yte)} images, accuracy {acc:.4f}, "
                  f"bit-exact with the INT8 reference; {total} host cycles")
    res = {"rows": cfg.rows, "cols": cfg.cols, "dbuf": cfg.dbuf, "pipe_in": cfg.pipe_in, "postproc": True,
           "n_test": int(len(yte)), "batch": batch, "accuracy_rtl": acc,
           "bit_exact_hidden": True, "bit_exact_logits": True,
           "layers": stats, "busy_cycles_total": stats["layer1"]["busy"] + stats["layer2"]["busy"],
           "host_cycles_total": total, "host_writes": port.writes, "host_reads": port.reads,
           "macs_total": stats["layer1"]["macs"] + stats["layer2"]["macs"]}
    out = ROOT / "results" / "mlp" / f"rtl_{cfg.rows}x{cfg.cols}.json"
    out.write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
