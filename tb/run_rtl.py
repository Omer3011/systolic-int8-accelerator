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


@pytest.mark.parametrize("wbanks", [1, 2])
def test_pe_rtl(wbanks):
    run("pe", ["pe.sv"], "test_pe", params={"WBANKS": wbanks}, env={"WBANKS": wbanks}, tag=f"_wb{wbanks}")


def test_sram_rtl():
    run("sram_sdp", ["sram_sdp.sv"], "test_sram")


ACCEL_SRC = ["pe.sv", "delay_line.sv", "systolic_core.sv", "sram_sdp.sv", "accel_top.sv"]


def _variants():
    """ACCEL_VARIANTS="111,000": (DBUF, PIPE_IN, POSTPROC) digits; 111 = default RTL, 000 = v1.
    A two-digit entry means POSTPROC = 0."""
    return [(int(v[0]), int(v[1]), int(v[2]) if len(v) > 2 else 0)
            for v in os.environ.get("ACCEL_VARIANTS", "111,000").split(",")]


@pytest.mark.parametrize("dbuf,pipe,pp", _variants(), ids=lambda v: str(v))
@pytest.mark.parametrize("rows,cols", _sizes(), ids=lambda v: str(v))
def test_accel_rtl(rows, cols, dbuf, pipe, pp):
    depth = int(os.environ.get("ACCEL_DEPTH", "256"))
    p = {"ROWS": rows, "COLS": cols, "ACT_DEPTH": depth, "W_DEPTH": depth, "ACC_DEPTH": depth,
         "DBUF": dbuf, "PIPE_IN": pipe, "POSTPROC": pp, "BIAS_DEPTH": 16}
    run("accel_top", ACCEL_SRC, "test_accel", params=p,
        env={**p, "ACCEL_NJOBS": os.environ.get("ACCEL_NJOBS", "60")},
        tag=f"_{rows}x{cols}_d{dbuf}p{pipe}q{pp}")


@pytest.mark.parametrize("wbanks", [1, 2])
@pytest.mark.parametrize("rows,cols", _sizes(), ids=lambda v: str(v))
def test_core_rtl(rows, cols, wbanks):
    n = os.environ.get("CORE_NGEMM", "1000" if (rows, cols) == (4, 4) else "300")
    run("systolic_core", ["pe.sv", "delay_line.sv", "systolic_core.sv"], "test_core",
        params={"ROWS": rows, "COLS": cols, "WBANKS": wbanks},
        env={"ROWS": rows, "COLS": cols, "WBANKS": wbanks, "CORE_NGEMM": n},
        tag=f"_{rows}x{cols}_wb{wbanks}")


def _bench_sizes():
    return [tuple(int(x) for x in s.lower().split("x"))
            for s in os.environ.get("BENCH_ARRAYS", "4x4,8x8,12x12,16x16").split(",")]


@pytest.mark.skipif(os.environ.get("BENCH", "0") != "1", reason="benchmark: set BENCH=1")
@pytest.mark.parametrize("rows,cols", _bench_sizes(), ids=lambda v: str(v))
def test_bench_rtl(rows, cols):
    """Phase 6 benchmark at the synthesized buffer depth (1024); writes results/bench/rtl_RxC.json."""
    v = os.environ.get("BENCH_VARIANT", "d1p1")          # d<DBUF>p<PIPE_IN>[q<POSTPROC>], no q = 0
    p = {"ROWS": rows, "COLS": cols, "ACT_DEPTH": 1024, "W_DEPTH": 1024, "ACC_DEPTH": 1024,
         "DBUF": int(v[1]), "PIPE_IN": int(v[3]), "POSTPROC": int(v[5]) if len(v) > 5 else 0}
    run("accel_top", ACCEL_SRC, "bench_accel", params=p,
        env={**p, "BENCH_SIZES": os.environ.get("BENCH_SIZES", "64,128,256")},
        tag=f"_{rows}x{cols}_d1024_{v}")


@pytest.mark.skipif(os.environ.get("MLP", "0") != "1", reason="MLP demo: set MLP=1")
@pytest.mark.parametrize("rows,cols", [tuple(int(x) for x in s.split("x"))
                                       for s in os.environ.get("MLP_ARRAYS", "8x8").split(",")],
                         ids=lambda v: str(v))
def test_mlp_rtl(rows, cols):
    """Phase 8: quantized digits MLP on accel_top (DBUF=1, PIPE_IN=1, POSTPROC=1, 1024-entry buffers)."""
    p = {"ROWS": rows, "COLS": cols, "ACT_DEPTH": 1024, "W_DEPTH": 1024, "ACC_DEPTH": 1024,
         "DBUF": 1, "PIPE_IN": 1, "POSTPROC": 1, "BIAS_DEPTH": 64}
    run("accel_top", ACCEL_SRC, "mlp_accel", params=p, env=p, tag=f"_{rows}x{cols}_mlp")
