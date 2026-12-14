"""pytest entry points that build and run the cocotb RTL testbenches.

  SIM=verilator|icarus (default verilator)   WAVES=1 to dump waveforms
  ARRAY_SIZES="4x4,8x8"                        core sizes to regress
Build dirs live in $AIACC_BUILD (default ~/.cache/ai-acc/sim_build): WSL-native
and free of the space in the project path.
"""
import os
import shutil
from pathlib import Path

import pytest

try:  # cocotb >= 2.0
    from cocotb_tools.runner import get_runner
except ImportError:  # cocotb 1.9
    from cocotb.runner import get_runner

ROOT = Path(__file__).resolve().parent.parent
RTL = Path(os.environ.get("AIACC_RTL", ROOT / "rtl"))  # override used for mutation checks
TB = ROOT / "tb"
SIM = os.environ.get("SIM", "verilator")
WAVES = os.environ.get("WAVES", "0") == "1"
BUILD = Path(os.environ.get("AIACC_BUILD", Path.home() / ".cache/ai-acc/sim_build"))

BUILD_ARGS = {
    "verilator": ["-Wall", "-Wno-DECLFILENAME", "--x-assign", "unique", "--x-initial", "unique"],
    "icarus": ["-g2012"],
}


def _sizes():
    out = []
    for s in os.environ.get("ARRAY_SIZES", "4x4,8x8,3x5").split(","):
        r, c = s.lower().split("x")
        out.append((int(r), int(c)))
    return out


def run(top, sources, test_module, params=None, env=None, tag=""):
    runner = get_runner(SIM)
    bdir = BUILD / SIM / f"{top}{tag}"
    params = params or {}
    runner.build(
        sources=[str(RTL / s) for s in sources],
        hdl_toplevel=top,
        parameters=params,
        build_dir=str(bdir),
        build_args=BUILD_ARGS.get(SIM, []),
        waves=WAVES,
        always=True,
        timescale=("1ns", "1ps"),
    )
    extra_env = {k: str(v) for k, v in (env or {}).items()}
    extra_env["PYTHONPATH"] = os.pathsep.join([str(TB), str(ROOT), os.environ.get("PYTHONPATH", "")])
    results = runner.test(
        hdl_toplevel=top,
        test_module=test_module,
        test_dir=str(TB),
        build_dir=str(bdir),
        extra_env=extra_env,
        waves=WAVES,
        test_filter=os.environ.get("TEST_FILTER") or None,
    )
    if WAVES:  # simulators drop the dump in the test dir; keep it with the build
        for f in list(TB.glob("dump.*")) + list(bdir.glob("*.fst")):
            dest = bdir / f"{top}{tag}{f.suffix}"
            shutil.move(str(f), str(dest))  # works across /mnt/c <-> WSL filesystems
            print(f"waveform: {dest}")
    return results


def test_pe_rtl():
    run("pe", ["pe.sv"], "test_pe")


def test_sram_rtl():
    run("sram_sdp", ["sram_sdp.sv"], "test_sram")


ACCEL_SRC = ["pe.sv", "delay_line.sv", "systolic_core.sv", "sram_sdp.sv", "accel_top.sv"]


@pytest.mark.parametrize("rows,cols", _sizes(), ids=lambda v: str(v))
def test_accel_rtl(rows, cols):
    depth = int(os.environ.get("ACCEL_DEPTH", "256"))
    p = {"ROWS": rows, "COLS": cols, "ACT_DEPTH": depth, "W_DEPTH": depth, "ACC_DEPTH": depth}
    run("accel_top", ACCEL_SRC, "test_accel", params=p,
        env={**p, "ACCEL_NJOBS": os.environ.get("ACCEL_NJOBS", "60")},
        tag=f"_{rows}x{cols}")


@pytest.mark.parametrize("rows,cols", _sizes(), ids=lambda v: str(v))
def test_core_rtl(rows, cols):
    n = os.environ.get("CORE_NGEMM", "1000" if (rows, cols) == (4, 4) else "300")
    run("systolic_core", ["pe.sv", "delay_line.sv", "systolic_core.sv"], "test_core",
        params={"ROWS": rows, "COLS": cols},
        env={"ROWS": rows, "COLS": cols, "CORE_NGEMM": n},
        tag=f"_{rows}x{cols}")


def _bench_sizes():
    return [tuple(int(x) for x in s.lower().split("x"))
            for s in os.environ.get("BENCH_ARRAYS", "4x4,8x8,12x12,16x16").split(",")]


@pytest.mark.skipif(os.environ.get("BENCH", "0") != "1", reason="benchmark: set BENCH=1")
@pytest.mark.parametrize("rows,cols", _bench_sizes(), ids=lambda v: str(v))
def test_bench_rtl(rows, cols):
    """Phase 6 benchmark at the synthesized buffer depth (1024); writes results/bench/rtl_RxC.json."""
    p = {"ROWS": rows, "COLS": cols, "ACT_DEPTH": 1024, "W_DEPTH": 1024, "ACC_DEPTH": 1024}
    run("accel_top", ACCEL_SRC, "bench_accel", params=p,
        env={**p, "BENCH_SIZES": os.environ.get("BENCH_SIZES", "64,128,256")},
        tag=f"_{rows}x{cols}_d1024")
