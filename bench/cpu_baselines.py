"""Phase 6 CPU baselines for INT8 GEMM on the host CPU (run inside WSL).

Implementations (all checked bit-exact against model.golden.gemm_int8_int32,
except float32, which is checked exact because every |result| < 2^24):
    python_loops     pure-Python triple loop
    numpy_int32      NumPy int32 matmul (NumPy's integer kernel, not BLAS)
    numpy_f32_blas   NumPy float32 matmul (OpenBLAS SGEMM), all threads and 1 thread
    c_ijk_O2         textbook C triple loop, gcc -O2
    c_ikj_O3_native  unit-stride C loop, gcc -O3 -march=native (auto-vectorized)
Each timing is compute only (data already in memory), median over repetitions.
1 MAC = 2 ops. Writes results/bench/cpu.json.

usage: python bench/cpu_baselines.py [--sizes 64,128,256]
"""
import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402

from model.golden import gemm_int8_int32, rand_int8  # noqa: E402

OUT = ROOT / "results" / "bench"


def timeit(fn, reps):
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        r = fn()
        ts.append(time.perf_counter() - t0)
    return ts, r


def py_loops(A, W):
    M, K = len(A), len(A[0])
    N = len(W[0])
    C = [[0] * N for _ in range(M)]
    for i in range(M):
        Ai, Ci = A[i], C[i]
        for j in range(N):
            s = 0
            for k in range(K):
                s += Ai[k] * W[k][j]
            Ci[j] = s
    return C


def blas_threads_child(n, reps, threads):
    """Run float32 BLAS in a child process so OPENBLAS_NUM_THREADS takes effect."""
    code = (f"import numpy as np, time, json\n"
            f"rng=np.random.default_rng({n})\n"
            f"A=rng.integers(-128,128,({n},{n})).astype(np.float32); W=rng.integers(-128,128,({n},{n})).astype(np.float32)\n"
            f"ref=(A.astype(np.int64)@W.astype(np.int64))\n"
            f"A@W\n"
            f"ts=[]\n"
            f"for _ in range({reps}):\n t0=time.perf_counter(); C=A@W; ts.append(time.perf_counter()-t0)\n"
            f"print(json.dumps({{'ts':ts,'exact':bool((C.astype(np.int64)==ref).all())}}))\n")
    env = {**os.environ, "OPENBLAS_NUM_THREADS": str(threads)}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def build_c(workdir):
    src = ROOT / "bench" / "gemm_c.c"
    bins = {}
    for name, flags in (("c_ijk_O2", ["-O2"]), ("c_ikj_O3_native", ["-O3", "-march=native"])):
        exe = Path(workdir) / name
        subprocess.run(["gcc", *flags, "-o", str(exe), str(src)], check=True)
        bins[name] = (exe, "ijk" if "ijk" in name else "ikj", " ".join(flags))
    return bins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="64,128,256")
    args = ap.parse_args()
    sizes = [int(s) for s in args.sizes.split(",")]
    rows = []

    def add(impl, n, ts, exact, note=""):
        med = statistics.median(ts)
        macs = n ** 3
        rows.append({"impl": impl, "n": n, "reps": len(ts), "median_s": med, "min_s": min(ts),
                     "gops": round(2 * macs / med / 1e9, 4), "bit_exact": bool(exact), "note": note})
        print(f"{impl:18s} {n:4d}^3  median {med * 1e3:10.3f} ms  {2 * macs / med / 1e9:9.3f} GOPS  exact={exact}")

    with tempfile.TemporaryDirectory() as wd:
        bins = build_c(wd)
        for n in sizes:
            rng = np.random.default_rng(n)
            A, W = rand_int8(rng, (n, n)), rand_int8(rng, (n, n))
            ref = gemm_int8_int32(A, W)

            ts, C = timeit(lambda: py_loops(A.tolist(), W.tolist()), 3)
            add("python_loops", n, ts, np.array_equal(np.array(C), ref))

            A32, W32 = A.astype(np.int32), W.astype(np.int32)
            A32 @ W32
            ts, C = timeit(lambda: A32 @ W32, 20 if n <= 128 else 10)
            add("numpy_int32", n, ts, np.array_equal(C.astype(np.int64), ref))

            for threads in (os.cpu_count(), 1):
                r = blas_threads_child(n, 50, threads)
                add(f"numpy_f32_blas_{threads}t", n, r["ts"], r["exact"],
                    "different data (same distribution); exact vs its own int64 reference")

            a_bin, w_bin, c_bin = (Path(wd) / x for x in ("A.bin", "W.bin", "C.bin"))
            A.astype(np.int8).tofile(a_bin)
            W.astype(np.int8).tofile(w_bin)
            for name, (exe, order, flags) in bins.items():
                reps = 20 if n <= 128 else 10
                out = subprocess.run([str(exe), order, str(n), str(n), str(n), str(reps), str(a_bin), str(w_bin), str(c_bin)],
                                     capture_output=True, text=True, check=True)
                ts = [float(x) for x in out.stdout.split()][1:]   # drop the first (cold) rep
                C = np.fromfile(c_bin, dtype=np.int32).reshape(n, n).astype(np.int64)
                add(name, n, ts, np.array_equal(C, ref), f"gcc {flags}, first rep dropped")

    cpu = next((l.split(":", 1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
                if l.startswith("model name")), platform.processor())
    gcc = subprocess.run(["gcc", "--version"], capture_output=True, text=True).stdout.splitlines()[0]
    meta = {"cpu": cpu, "logical_cpus": os.cpu_count(), "os": platform.platform(), "python": platform.python_version(),
            "numpy": np.__version__, "gcc": gcc, "note": "WSL2 on Windows 11; timings are wall-clock compute only"}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cpu.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
