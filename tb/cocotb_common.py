"""Small helpers shared by cocotb testbenches (cocotb 1.9 / 2.x compatible)."""
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import cocotb
from cocotb.clock import Clock
from cocotb.triggers import FallingEdge, RisingEdge


def to_signed(v: int, bits: int) -> int:
    v &= (1 << bits) - 1
    return v - (1 << bits) if v >> (bits - 1) else v


def pack(vals, bits: int) -> int:
    """Pack a list of signed ints; element i at bits [bits*i +: bits]."""
    out = 0
    for i, v in enumerate(vals):
        out |= (int(v) & ((1 << bits) - 1)) << (bits * i)
    return out


def unpack(word: int, n: int, bits: int):
    return [to_signed(word >> (bits * i), bits) for i in range(n)]


def sig(handle) -> int:
    """Read a handle as an unsigned int; fails loudly on X/Z."""
    return int(handle.value)


async def start_clock_and_reset(dut, cycles: int = 2):
    cocotb.start_soon(Clock(dut.clk, 10, "ns").start())
    dut.rst.value = 1
    for _ in range(cycles):
        await RisingEdge(dut.clk)
    await FallingEdge(dut.clk)
    dut.rst.value = 0
