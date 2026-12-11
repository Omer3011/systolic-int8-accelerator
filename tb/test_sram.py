"""cocotb unit test for rtl/sram_sdp.sv: random traffic vs a Python model, every cycle.

Checks registered read latency (1 edge), read-hold when re=0, and read-first
behaviour when reading and writing the same address on the same edge.
"""
import random

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge

W, DEPTH = 32, 256  # HDL defaults


@cocotb.test()
async def test_random_traffic(dut):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    rng = random.Random(3)
    mem = {}
    dut.we.value = 0
    dut.re.value = 0
    dut.waddr.value = 0
    dut.raddr.value = 0
    dut.wdata.value = 0
    await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    # initialise every word so reads are always defined (block RAM has no reset)
    for a in range(DEPTH):
        dut.we.value, dut.waddr.value, dut.wdata.value = 1, a, a * 0x01010101
        mem[a] = a * 0x01010101
        await FallingEdge(dut.clk)
    rdata = None
    same_addr_hits = 0
    for _ in range(20000):
        we, re = rng.random() < 0.5, rng.random() < 0.6
        wa = rng.randrange(DEPTH)
        ra = wa if rng.random() < 0.15 else rng.randrange(DEPTH)
        wd = rng.getrandbits(W)
        dut.we.value, dut.waddr.value, dut.wdata.value = int(we), wa, wd
        dut.re.value, dut.raddr.value = int(re), ra
        if re:
            rdata = mem[ra]           # read-first: value before this edge's write
            same_addr_hits += int(we and wa == ra)
        if we:
            mem[wa] = wd
        await FallingEdge(dut.clk)
        if rdata is not None:
            assert int(dut.rdata.value) == rdata
    assert same_addr_hits > 500  # expected ~ 20000 * 0.6 * 0.5 * 0.15 = 900
    dut._log.info(f"20000 random cycles ok, {same_addr_hits} same-address read/write collisions")
