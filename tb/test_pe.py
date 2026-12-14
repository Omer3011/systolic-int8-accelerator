"""cocotb tests for rtl/pe.sv: every output compared every cycle to a Python reference.

Drive/sample discipline: inputs change and outputs are sampled on the falling
edge, so each rising edge sees stable inputs and the sampled outputs are the
state after the previous rising edge.

Env: WBANKS (1 = single weight register, 2 = double-buffered weights).
"""
import os
import random

import cocotb
from cocotb.triggers import FallingEdge, RisingEdge

from cocotb_common import start_clock_and_reset, to_signed, sig

D, A = 8, 32
NB = int(os.environ.get("WBANKS", "1"))


class RefPE:
    """t_in is the tag of the NEXT cycle's activation: the selected weight is registered (w_cur)."""

    def __init__(self):
        self.a = self.v = self.t = self.p = 0
        self.w = [0, 0]
        self.w_cur = 0

    def step(self, a_in, v_in, t_in, p_in, w_load, w_bank, w_in, w1_in):
        if NB == 1:
            t_in = w_bank = 0
        w_use = self.w[0] if NB == 1 else self.w_cur
        mac = to_signed(p_in + a_in * w_use, A)
        self.a, self.v, self.t = a_in, v_in, t_in
        self.p = mac if v_in else 0
        if w_load:
            self.w[w_bank] = w_in if w_bank == 0 else w1_in
        self.w_cur = self.w[t_in]

    def outputs(self):
        return (self.a, self.v, self.t, self.p, self.w[0], self.w[1] if NB == 2 else 0)


def dut_outputs(dut):
    return (to_signed(sig(dut.a_out), D), sig(dut.v_out), sig(dut.t_out), to_signed(sig(dut.p_out), A),
            to_signed(sig(dut.w_out), D), to_signed(sig(dut.w1_out), D))


async def run_vectors(dut, vectors):
    """vectors: (a, v, t, p, w_load, w_bank, w_in, w1_in); t = bank of THIS vector's activation.

    The PE wants each tag one cycle early, so t_in is driven with the next vector's t.
    """
    ref = RefPE()
    for n, (a, v, _, p, wl, wb, w, w1) in enumerate(vectors):
        t = vectors[n + 1][2] if n + 1 < len(vectors) else 0
        got, exp = dut_outputs(dut), ref.outputs()
        assert got == exp, f"vector {n}: got {got} expected {exp}"
        dut.a_in.value = a & 0xFF
        dut.v_in.value = v
        dut.t_in.value = t
        dut.p_in.value = p & 0xFFFFFFFF
        dut.w_load.value = wl
        dut.w_bank.value = wb
        dut.w_in.value = w & 0xFF
        dut.w1_in.value = w1 & 0xFF
        ref.step(a, v, t, p, wl, wb, w, w1)
        await FallingEdge(dut.clk)
    assert dut_outputs(dut) == ref.outputs(), "final state mismatch"
    return len(vectors)


def zero_inputs(dut):
    for s in (dut.a_in, dut.v_in, dut.t_in, dut.p_in, dut.w_load, dut.w_bank, dut.w_in, dut.w1_in):
        s.value = 0


def rnd8(rng):
    return rng.randint(-128, 127)


@cocotb.test()
async def test_reset_state(dut):
    zero_inputs(dut)
    await start_clock_and_reset(dut)
    for s in (dut.a_out, dut.v_out, dut.t_out, dut.p_out, dut.w_out, dut.w1_out):
        assert sig(s) == 0


@cocotb.test()
async def test_corners(dut):
    """Extreme operands and accumulator wrap, with and without valid, from every bank."""
    zero_inputs(dut)
    await start_clock_and_reset(dut)
    ext = [-128, -127, -1, 0, 1, 126, 127]
    pins = [0, 1, -1, 2**31 - 1, -2**31, 2**31 - 16384, -2**31 + 16384]
    vec = []
    for bank in range(NB):
        for w in ext:
            vec.append((0, 0, 0, 0, 1, bank, w, w))  # load weight into `bank`
            if NB == 2:  # the other bank holds a different value, so a wrong select is visible
                vec.append((0, 0, 0, 0, 1, 1 - bank, 42, 42))
            for a in ext:
                for p in pins:
                    for v in (1, 0):
                        vec.append((a, v, bank, p, 0, 0, 0, 0))
    n = await run_vectors(dut, vec)
    dut._log.info(f"corner vectors checked: {n}")


@cocotb.test()
async def test_exhaustive_products(dut):
    """All 65536 (a, w) pairs, each with a random psum_in; weight reloaded every cycle.

    With two banks the swept weight goes alternately to bank 0 and bank 1 and the
    activation tag selects it, while the other bank holds a random value.
    """
    zero_inputs(dut)
    await start_clock_and_reset(dut)
    rng = random.Random(1)
    vec = [(0, 0, 0, 0, 1, 0, -128, -128)]
    ws = list(range(-128, 128))
    for wi, w in enumerate(ws):
        bank = wi % NB
        nxt = ws[wi + 1] if wi + 1 < len(ws) else 0
        nbank = (wi + 1) % NB
        if NB == 2:  # other bank: random weight, so selecting the wrong bank shows up
            vec.append((0, 0, 0, 0, 1, 1 - bank, rnd8(rng), rnd8(rng)))
        for a in range(-128, 128):
            last = a == 127  # load the next weight on the last vector of this sweep
            vec.append((a, 1, bank, rng.randint(-2**31, 2**31 - 1), int(last), nbank if last else rng.randint(0, NB - 1),
                        nxt if last else rnd8(rng), nxt if last else rnd8(rng)))
            if not last and vec[-1][5] == bank:  # never overwrite the bank in use mid-sweep
                vec[-1] = vec[-1][:4] + (0,) + vec[-1][5:]
    n = await run_vectors(dut, vec)
    dut._log.info(f"exhaustive vectors checked: {n}")


@cocotb.test()
async def test_random_all_inputs(dut):
    """Fully random stimulus on every input (including simultaneous w_load and v_in)."""
    zero_inputs(dut)
    await start_clock_and_reset(dut)
    rng = random.Random(2)
    vec = [(rnd8(rng), rng.randint(0, 1), rng.randint(0, 1), rng.randint(-2**31, 2**31 - 1),
            rng.randint(0, 1), rng.randint(0, 1), rnd8(rng), rnd8(rng)) for _ in range(20000)]
    n = await run_vectors(dut, vec)
    dut._log.info(f"random vectors checked: {n}")


@cocotb.test()
async def test_reset_midstream(dut):
    zero_inputs(dut)
    await start_clock_and_reset(dut)
    rng = random.Random(3)
    await run_vectors(dut, [(rnd8(rng), 1, rng.randint(0, 1), rng.randint(-1000, 1000), 1, rng.randint(0, 1),
                             rnd8(rng), rnd8(rng)) for _ in range(10)])
    dut.rst.value = 1
    await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst.value = 0
    for s in (dut.a_out, dut.v_out, dut.t_out, dut.p_out, dut.w_out, dut.w1_out):
        assert sig(s) == 0
