"""cocotb tests for rtl/pe.sv: every output compared every cycle to a Python reference.

Drive/sample discipline: inputs change and outputs are sampled on the falling
edge, so each rising edge sees stable inputs and the sampled outputs are the
state after the previous rising edge.
"""
import random

import cocotb
from cocotb.triggers import FallingEdge, RisingEdge

from cocotb_common import start_clock_and_reset, to_signed, sig

D, A = 8, 32


class RefPE:
    def __init__(self):
        self.a = self.v = self.p = self.w = 0

    def step(self, a_in, v_in, p_in, w_load, w_in):
        mac = to_signed(p_in + a_in * self.w, A)
        self.a, self.v = a_in, v_in
        self.p = mac if v_in else 0
        if w_load:
            self.w = w_in


async def run_vectors(dut, vectors):
    ref = RefPE()
    for n, (a, v, p, wl, w) in enumerate(vectors):
        # outputs = state after previous edge
        got = (to_signed(sig(dut.a_out), D), sig(dut.v_out), to_signed(sig(dut.p_out), A),
               to_signed(sig(dut.w_out), D))
        exp = (ref.a, ref.v, ref.p, ref.w)
        assert got == exp, f"vector {n}: got {got} expected {exp}"
        dut.a_in.value = a & 0xFF
        dut.v_in.value = v
        dut.p_in.value = p & 0xFFFFFFFF
        dut.w_load.value = wl
        dut.w_in.value = w & 0xFF
        ref.step(a, v, p, wl, w)
        await FallingEdge(dut.clk)
    got = (to_signed(sig(dut.a_out), D), sig(dut.v_out), to_signed(sig(dut.p_out), A),
           to_signed(sig(dut.w_out), D))
    assert got == (ref.a, ref.v, ref.p, ref.w), "final state mismatch"
    return len(vectors)


def zero_inputs(dut):
    for s in (dut.a_in, dut.v_in, dut.p_in, dut.w_load, dut.w_in):
        s.value = 0


@cocotb.test()
async def test_reset_state(dut):
    zero_inputs(dut)
    await start_clock_and_reset(dut)
    for s in (dut.a_out, dut.v_out, dut.p_out, dut.w_out):
        assert sig(s) == 0


@cocotb.test()
async def test_corners(dut):
    """Extreme operands and accumulator wrap, with and without valid."""
    zero_inputs(dut)
    await start_clock_and_reset(dut)
    ext = [-128, -127, -1, 0, 1, 126, 127]
    pins = [0, 1, -1, 2**31 - 1, -2**31, 2**31 - 16384, -2**31 + 16384]
    vec = []
    for w in ext:
        vec.append((0, 0, 0, 1, w))  # load weight
        for a in ext:
            for p in pins:
                for v in (1, 0):
                    vec.append((a, v, p, 0, w))
    n = await run_vectors(dut, vec)
    dut._log.info(f"corner vectors checked: {n}")


@cocotb.test()
async def test_exhaustive_products(dut):
    """All 65536 (a, w) pairs, each with a random psum_in; weight reloaded every cycle."""
    zero_inputs(dut)
    await start_clock_and_reset(dut)
    rng = random.Random(1)
    vec = [(0, 0, 0, 1, -128)]
    ws = list(range(-128, 128))
    for wi, w in enumerate(ws):
        nxt = ws[wi + 1] if wi + 1 < len(ws) else 0
        for a in range(-128, 128):
            # load the next weight on the last vector of this weight's sweep
            last = a == 127
            vec.append((a, 1, rng.randint(-2**31, 2**31 - 1), int(last), nxt if last else rng.randint(-128, 127)))
    n = await run_vectors(dut, vec)
    dut._log.info(f"exhaustive vectors checked: {n}")


@cocotb.test()
async def test_random_all_inputs(dut):
    """Fully random stimulus on every input (including simultaneous w_load and v_in)."""
    zero_inputs(dut)
    await start_clock_and_reset(dut)
    rng = random.Random(2)
    vec = [(rng.randint(-128, 127), rng.randint(0, 1), rng.randint(-2**31, 2**31 - 1),
            rng.randint(0, 1), rng.randint(-128, 127)) for _ in range(20000)]
    n = await run_vectors(dut, vec)
    dut._log.info(f"random vectors checked: {n}")


@cocotb.test()
async def test_reset_midstream(dut):
    zero_inputs(dut)
    await start_clock_and_reset(dut)
    rng = random.Random(3)
    await run_vectors(dut, [(rng.randint(-128, 127), 1, rng.randint(-1000, 1000), 1, rng.randint(-128, 127))
                            for _ in range(10)])
    dut.rst.value = 1
    await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst.value = 0
    for s in (dut.a_out, dut.v_out, dut.p_out, dut.w_out):
        assert sig(s) == 0
