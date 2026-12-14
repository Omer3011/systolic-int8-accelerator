"""cocotb tests for rtl/systolic_core.sv.

The RTL runs in lock-step with model.cycle_model.WSCoreModel: out_valid and
out_c are compared on EVERY cycle (cycle-exact), and collected results are
also checked against the NumPy golden GEMM (bit-exact).

Parameters come from env ROWS/COLS/WBANKS (cross-checked against port widths); counts from env:
  CORE_NGEMM  number of random GEMM tiles (default 1000)
With WBANKS=2, test_dbuf_overlap streams tile sequences while the next tile's
weights load into the other bank (weight double-buffering).
"""
import os
import random

import numpy as np
import cocotb
from cocotb.triggers import FallingEdge, RisingEdge

from cocotb_common import start_clock_and_reset, pack, unpack, sig
from model.cycle_model import WSCoreModel
from model.golden import gemm_int8_int32, rand_int8

D, ACC = 8, 32


class Lockstep:
    """Drives DUT and model with identical inputs; compares outputs each cycle."""

    def __init__(self, dut):
        self.dut = dut
        self.R = int(os.environ["ROWS"])  # must match the HDL parameters (set by tb/run_rtl.py)
        self.C = int(os.environ["COLS"])
        assert len(dut.in_a) == self.R * D and len(dut.out_c) == self.C * ACC, "env/HDL parameter mismatch"
        self.NB = int(os.environ.get("WBANKS", "1"))
        self.model = WSCoreModel(self.R, self.C, self.NB)
        self.cycles = 0
        self.early_tag = 0  # the tag the DUT holds for the next activation (0 after reset)
        self.collected = []  # (state_index, row)

    def check(self):
        o = self.model.outputs()
        v = sig(self.dut.out_valid)
        c = unpack(sig(self.dut.out_c), self.C, ACC)
        assert v == int(o.valid), f"cycle {self.model.cycle}: out_valid {v} != model {int(o.valid)}"
        assert c == o.c.tolist(), f"cycle {self.model.cycle}: out_c {c} != model {o.c.tolist()}"
        if v:
            self.collected.append((self.model.cycle, c))

    async def step(self, in_valid=0, in_a=None, w_load=0, w_row=None, sel=0, w_bank=0, next_sel=None):
        """sel = bank of this edge's activation; next_sel = bank of the next edge's activation.

        The RTL takes the tag one edge early, so in_tag is driven with next_sel. The
        harness checks that the tag it drove last time matches the sel used now.
        """
        in_a = [0] * self.R if in_a is None else list(in_a)
        w_row = [0] * self.C if w_row is None else list(w_row)
        next_sel = sel if next_sel is None else next_sel
        if in_valid and self.NB == 2:
            assert sel == self.early_tag, f"harness: tag {sel} was not announced one edge early ({self.early_tag})"
        self.early_tag = int(next_sel)
        self.dut.in_valid.value = int(in_valid)
        self.dut.in_tag.value = int(next_sel)
        self.dut.in_a.value = pack(in_a, D)
        self.dut.w_load.value = int(w_load)
        self.dut.w_bank.value = int(w_bank)
        self.dut.w_row.value = pack(w_row, D)
        self.model.step(in_valid=bool(in_valid), in_a=np.array(in_a), w_load=bool(w_load), w_row=np.array(w_row),
                        sel=int(sel), w_bank=int(w_bank))
        await FallingEdge(self.dut.clk)
        self.cycles += 1
        self.check()

    async def load_weights(self, Wt):
        for i in range(self.R):
            await self.step(w_load=1, w_row=Wt[self.R - 1 - i])

    async def drain(self, extra=0):
        while self.model.any_valid_in_flight() or self.model.outputs().valid:
            await self.step()
        for _ in range(extra):
            await self.step()

    async def run_tile(self, A, Wt, bubble_p=0.0, rng=None):
        await self.load_weights(Wt)
        self.collected = []
        in_states = []
        for m in range(A.shape[0]):
            while rng is not None and rng.random() < bubble_p:
                await self.step()
            in_states.append(self.model.cycle)
            await self.step(in_valid=1, in_a=A[m])
        await self.drain()
        out = np.array([c for _, c in self.collected], dtype=np.int64)
        return out, in_states, [s for s, _ in self.collected]


async def setup(dut):
    dut.in_valid.value = 0
    dut.in_tag.value = 0
    dut.w_bank.value = 0
    dut.in_a.value = 0
    dut.w_load.value = 0
    dut.w_row.value = 0
    await start_clock_and_reset(dut)
    ls = Lockstep(dut)
    ls.check()
    return ls


@cocotb.test()
async def test_idle_after_reset(dut):
    ls = await setup(dut)
    for _ in range(3 * (ls.R + ls.C)):
        await ls.step()
    assert not ls.collected


@cocotb.test()
async def test_directed(dut):
    """Identity, zeros, all-extreme, and a ramp; checks latency R+C-1 exactly."""
    ls = await setup(dut)
    R, C = ls.R, ls.C
    M = 2 * R + 3
    rng = np.random.default_rng(7)
    A_rand = rand_int8(rng, (M, R))
    cases = {
        "identity": (A_rand, np.eye(R, C, dtype=np.int64)),
        "zero_w": (A_rand, np.zeros((R, C), dtype=np.int64)),
        "zero_a": (np.zeros((M, R), dtype=np.int64), rand_int8(rng, (R, C))),
        "neg_neg": (np.full((M, R), -128), np.full((R, C), -128)),
        "neg_pos": (np.full((M, R), -128), np.full((R, C), 127)),
        "ramp": (((np.arange(M * R).reshape(M, R) * 7) % 256) - 128,
                 ((np.arange(R * C).reshape(R, C) * 13) % 256) - 128),
    }
    for name, (A, Wt) in cases.items():
        out, ins, outs = await ls.run_tile(A, Wt)
        assert np.array_equal(out, gemm_int8_int32(A, Wt)), name
        assert outs == [s + R + C - 1 for s in ins], f"{name}: latency mismatch"
        dut._log.info(f"{name}: ok, latency {outs[0] - ins[0]} cycles")


@cocotb.test()
async def test_random_gemms(dut):
    """Random tiles (uniform / extreme / sparse data, random bubbles, back-to-back)."""
    ls = await setup(dut)
    R, C = ls.R, ls.C
    n = int(os.environ.get("CORE_NGEMM", "1000"))
    rng = np.random.default_rng(int(os.environ.get("SEED", "11")))
    prng = random.Random(12)
    modes = ["uniform", "extreme", "sparse"]
    for i in range(n):
        M = int(rng.integers(1, 3 * R + 2))
        mode = modes[i % 3]
        A, Wt = rand_int8(rng, (M, R), mode), rand_int8(rng, (R, C), mode)
        out, ins, outs = await ls.run_tile(A, Wt, bubble_p=0.2 if i % 2 else 0.0, rng=prng)
        assert np.array_equal(out, gemm_int8_int32(A, Wt)), f"gemm {i} mismatch"
        assert outs == [s + R + C - 1 for s in ins], f"gemm {i} latency"
    dut._log.info(f"{n} random GEMM tiles bit-exact and cycle-exact; {ls.cycles} cycles simulated")


@cocotb.test()
async def test_reset_midstream(dut):
    ls = await setup(dut)
    R, C = ls.R, ls.C
    rng = np.random.default_rng(5)
    await ls.load_weights(rand_int8(rng, (R, C)))
    A = rand_int8(rng, (R + 2, R))
    for m in range(R + 2):
        await ls.step(in_valid=1, in_a=A[m])
    dut.rst.value = 1
    await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst.value = 0
    ls.model.reset()
    ls.check()
    # fully functional after reset
    Wt, A = rand_int8(rng, (R, C)), rand_int8(rng, (5, R))
    out, _, _ = await ls.run_tile(A, Wt)
    assert np.array_equal(out, gemm_int8_int32(A, Wt))


@cocotb.test()
async def test_streaming_utilization(dut):
    """Measure cycles for one v1 tile vs the closed form 2R + C + M - 2."""
    from model.cycle_model import v1_tile_cycles
    ls = await setup(dut)
    R, C = ls.R, ls.C
    rng = np.random.default_rng(9)
    for M in (1, R, 16, 64):
        start = ls.model.cycle
        A, Wt = rand_int8(rng, (M, R)), rand_int8(rng, (R, C))
        out, ins, outs = await ls.run_tile(A, Wt)
        t = outs[-1] - start
        assert t == v1_tile_cycles(M, R, C), (M, t)
        assert np.array_equal(out, gemm_int8_int32(A, Wt))
        dut._log.info(f"R={R} C={C} M={M}: {t} cycles, utilization {M / t:.3f}")


async def run_dbuf_sequence(ls, tiles, prng, bubble_p=0.0):
    """Stream tiles back-to-back; tile t uses bank t % 2 and its weights load while tile t-1 streams.

    A load into bank b starts only after the tile that last used b has issued all its
    rows (and the model confirms none of them is still in flight). Returns the
    collected output rows and the cycles from the first load to the last output.
    """
    R = ls.R
    T = len(tiles)
    li = lc = si = mi = fin = loaded = 0
    ls.collected = []
    start = ls.model.cycle
    while fin < T:
        wl, wrow, wb = 0, None, 0
        if li < T:
            bank = li % 2
            if lc > 0 or (fin >= li - 1 and not ls.model.any_valid_in_flight(bank) and prng.random() >= bubble_p):
                wl, wb, wrow = 1, bank, tiles[li][1][R - 1 - lc]
                lc += 1
                if lc == R:
                    lc, li = 0, li + 1
        iv, a, sel = 0, None, 0
        if si < T and loaded > si and prng.random() >= bubble_p:
            A = tiles[si][0]
            iv, a, sel = 1, A[mi], si % 2
            mi += 1
            if mi == A.shape[0]:
                mi, si, fin = 0, si + 1, fin + 1
        await ls.step(in_valid=iv, in_a=a, w_load=wl, w_row=wrow, sel=sel, w_bank=wb, next_sel=si % 2)
        loaded = li
    await ls.drain()
    return np.array([c for _, c in ls.collected], dtype=np.int64), ls.collected[-1][0] - start


@cocotb.test()
async def test_dbuf_overlap(dut):
    """WBANKS=2: weight loads overlap streaming; every tile bit-exact, no bubbles needed for M >= 2R+C-2."""
    ls = await setup(dut)
    if ls.NB != 2:
        dut._log.info("WBANKS=1: double-buffer test not applicable")
        return
    R, C = ls.R, ls.C
    rng = np.random.default_rng(21)
    prng = random.Random(22)
    n_seq = max(4, int(os.environ.get("CORE_NGEMM", "1000")) // 25)
    for i in range(n_seq):
        T = int(rng.integers(1, 7))
        tiles = [(rand_int8(rng, (int(rng.integers(1, 3 * R + 4)), R), ["uniform", "extreme", "sparse"][i % 3]),
                  rand_int8(rng, (R, C))) for _ in range(T)]
        out, _ = await run_dbuf_sequence(ls, tiles, prng, bubble_p=0.2 if i % 2 else 0.0)
        exp = np.vstack([gemm_int8_int32(A, Wt) for A, Wt in tiles])
        assert np.array_equal(out, exp), f"sequence {i} mismatch"
    # steady state: with M >= 2R + C - 2 the array never idles between tiles
    M, T = 2 * R + C + 2, 6
    tiles = [(rand_int8(rng, (M, R)), rand_int8(rng, (R, C))) for _ in range(T)]
    out, t = await run_dbuf_sequence(ls, tiles, prng)
    assert np.array_equal(out, np.vstack([gemm_int8_int32(A, Wt) for A, Wt in tiles]))
    exp_t = R + T * M - 1 + (R + C - 1)   # first load .. last output, no gaps between tiles
    assert t == exp_t, (t, exp_t)
    dut._log.info(f"{n_seq} double-buffered tile sequences bit-exact; steady state {T} tiles x M={M}: "
                  f"{t} cycles = R + T*M + R+C-2 (no inter-tile bubbles), utilization {T * M / t:.3f}")
