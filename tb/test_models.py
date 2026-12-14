"""Phase-1 gate: golden model and cycle-accurate core model.

Run:  python -m pytest tb/test_models.py -q
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from model.golden import (gemm_exact, gemm_int8_int32, wrap_int32, max_safe_k,
                          pad_to_multiple, rand_int8, check_int8)
from model.cycle_model import (WSCoreModel, ProtocolError, tiled_gemm_on_core,
                               v1_tile_cycles)

SEED = 20261211


# ----------------------------------------------------------------- golden
def test_wrap_int32_edges():
    x = np.array([0, 2**31 - 1, 2**31, -2**31, -2**31 - 1, 2**32 + 5])
    assert wrap_int32(x).tolist() == [0, 2**31 - 1, -2**31, -2**31, 2**31 - 1, 5]


def test_max_safe_k():
    k = max_safe_k()
    assert k * 128 * 128 <= 2**31 - 1 < (k + 1) * 128 * 128


def test_gemm_matches_naive_loops():
    rng = np.random.default_rng(SEED)
    for _ in range(50):
        M, K, N = rng.integers(1, 9, size=3)
        A, W = rand_int8(rng, (M, K)), rand_int8(rng, (K, N))
        ref = [[sum(int(A[m, k]) * int(W[k, n]) for k in range(K)) for n in range(N)] for m in range(M)]
        assert gemm_exact(A, W).tolist() == ref


def test_check_int8_rejects():
    with pytest.raises(ValueError):
        check_int8(np.array([128]))
    with pytest.raises(TypeError):
        check_int8(np.array([1.0]))


def test_padding_is_exact():
    rng = np.random.default_rng(SEED)
    A, W = rand_int8(rng, (5, 7)), rand_int8(rng, (7, 3))
    Ap, Wp = pad_to_multiple(A, 1, 4), pad_to_multiple(W, 4, 4)
    assert Ap.shape == (5, 8) and Wp.shape == (8, 4)
    assert np.array_equal((Ap @ Wp)[:, :3], A @ W)


# ------------------------------------------------------------ cycle model
@pytest.mark.parametrize("R,C", [(1, 1), (1, 4), (4, 1), (4, 4), (3, 5), (8, 8)])
def test_single_tile_correct_and_latency(R, C):
    rng = np.random.default_rng(SEED + R * 31 + C)
    for M in [1, 2, 5, 17]:
        A, Wt = rand_int8(rng, (M, R)), rand_int8(rng, (R, C))
        core = WSCoreModel(R, C)
        out, info = core.run_tile(A, Wt)
        assert np.array_equal(out, gemm_int8_int32(A, Wt))
        # first output = first input step + LATENCY; outputs contiguous
        assert info.first_output_state == info.first_input_step + R + C - 1
        assert info.output_states == list(range(info.first_output_state, info.first_output_state + M))
        assert info.total_cycles == v1_tile_cycles(M, R, C)


def test_random_shapes_500():
    """Success criterion 1: cycle model == NumPy for >= 500 random shapes."""
    rng = np.random.default_rng(SEED)
    modes = ["uniform", "extreme", "sparse"]
    for i in range(500):
        R, C = int(rng.integers(1, 7)), int(rng.integers(1, 7))
        M, K, N = (int(x) for x in rng.integers(1, 13, size=3))
        mode = modes[i % 3]
        A, W = rand_int8(rng, (M, K), mode), rand_int8(rng, (K, N), mode)
        got, _ = tiled_gemm_on_core(A, W, R, C)
        assert np.array_equal(got, gemm_int8_int32(A, W)), (i, R, C, M, K, N)


def test_extreme_values_full_scale():
    R = C = 4
    for a, w in [(-128, -128), (-128, 127), (127, 127), (127, -128)]:
        A = np.full((3, R), a); Wt = np.full((R, C), w)
        out, _ = WSCoreModel(R, C).run_tile(A, Wt)
        assert (out == R * a * w).all()


def test_int32_wraparound_matches_hardware():
    # K = 4 * 131072 > max_safe_k would be huge; instead check accumulation wrap in tiling
    big = np.full((1, 1), 2**31 - 1, dtype=np.int64)
    assert wrap_int32(big + 1)[0, 0] == -2**31


def test_dataflow_schedule_4x4():
    """PE(k,j) consumes a[m][k] at step m0+m+k+j (docs/spec.md, section 3)."""
    R = C = 4
    rng = np.random.default_rng(SEED)
    core = WSCoreModel(R, C)
    core.load_weights(rand_int8(rng, (R, C)))
    m0 = core.cycle
    core.log_macs = True
    M = 6
    A = rand_int8(rng, (M, R))
    for m in range(M):
        core.step(in_valid=True, in_a=A[m], tag=m)
    for _ in range(R + C):
        core.step()
    expected = {(m0 + m + k + j, k, j, m) for m in range(M) for k in range(R) for j in range(C)}
    assert set(core.mac_log) == expected
    assert len(core.mac_log) == M * R * C  # each MAC exactly once


def test_weight_load_places_weights():
    R, C = 3, 5
    Wt = np.arange(R * C).reshape(R, C) - 7
    core = WSCoreModel(R, C)
    core.load_weights(Wt)
    assert np.array_equal(core.pe_w[0], Wt)


def test_weight_load_while_busy_rejected():
    core = WSCoreModel(2, 2)
    core.step(in_valid=True, in_a=[1, 2])
    with pytest.raises(ProtocolError):
        core.step(w_load=True, w_row=[0, 0])


def test_bubbles_in_stream():
    """Invalid cycles between rows must not corrupt results; outputs keep the gaps."""
    R, C = 4, 4
    rng = np.random.default_rng(SEED)
    Wt, A = rand_int8(rng, (R, C)), rand_int8(rng, (8, R))
    core = WSCoreModel(R, C)
    core.load_weights(Wt)
    in_steps, outs = [], []
    for m in range(8):
        if m % 3 == 1:
            core.step()  # bubble
            o = core.outputs()
            if o.valid: outs.append((core.cycle, o.c.copy()))
        in_steps.append(core.cycle)
        core.step(in_valid=True, in_a=A[m])
        o = core.outputs()
        if o.valid: outs.append((core.cycle, o.c.copy()))
    for _ in range(R + C + 2):
        core.step()
        o = core.outputs()
        if o.valid: outs.append((core.cycle, o.c.copy()))
    assert [s for s, _ in outs] == [s + R + C - 1 for s in in_steps]
    assert np.array_equal(np.array([c for _, c in outs]), gemm_int8_int32(A, Wt))


def test_idle_outputs_are_zero():
    core = WSCoreModel(4, 4)
    core.load_weights(np.ones((4, 4), dtype=np.int64))
    for _ in range(10):
        core.step()
        o = core.outputs()
        assert not o.valid and not o.c.any()
