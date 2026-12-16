"""Golden (bit-exact) NumPy reference for the INT8 GEMM accelerator.

Numerical contract (see docs/spec.md):
  * Operands A (M x K) and W (K x N) are signed INT8.
  * Products are exact 16-bit signed values; accumulation is 32-bit two's
    complement (wrap-around), exactly what the RTL adder does.
  * For in-range workloads (K < 2**17) no wrap can occur, so the result
    equals the exact integer product.
"""
from __future__ import annotations

import numpy as np

INT8_MIN, INT8_MAX = -128, 127
ACC_BITS = 32


def wrap_int32(x: np.ndarray) -> np.ndarray:
    """Reduce an integer array to 32-bit two's complement (hardware wrap)."""
    x = np.asarray(x, dtype=np.int64)
    return ((x + (1 << 31)) % (1 << 32) - (1 << 31)).astype(np.int64)


def check_int8(x: np.ndarray, name: str = "operand") -> np.ndarray:
    x = np.asarray(x)
    if not np.issubdtype(x.dtype, np.integer):
        raise TypeError(f"{name} must be an integer array, got {x.dtype}")
    if x.size and (x.min() < INT8_MIN or x.max() > INT8_MAX):
        raise ValueError(f"{name} out of INT8 range")
    return x.astype(np.int64)


def gemm_exact(A: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Exact integer GEMM in int64 (no wrap)."""
    A = check_int8(A, "A")
    W = check_int8(W, "W")
    if A.ndim != 2 or W.ndim != 2 or A.shape[1] != W.shape[0]:
        raise ValueError(f"shape mismatch {A.shape} x {W.shape}")
    return A @ W


def gemm_int8_int32(A: np.ndarray, W: np.ndarray) -> np.ndarray:
    """What the hardware must produce: exact products, INT32 wrap accumulation."""
    return wrap_int32(gemm_exact(A, W))


def max_safe_k() -> int:
    """Largest K for which no INT32 overflow is possible for any INT8 inputs.

    Worst |a*w| is 128*128 = 2**14, so K * 2**14 <= 2**31 - 1 requires
    K <= 131071 (positive side is the binding one: (-128)(-128) > 0).
    """
    return ((1 << 31) - 1) // (128 * 128)


def pad_to_multiple(X: np.ndarray, row_mult: int, col_mult: int) -> np.ndarray:
    """Zero-pad a 2-D array so each dimension is a multiple of the tile size.

    Zero padding is exact for GEMM: padded K-columns of A meet padded
    K-rows of W and contribute 0; padded M rows / N columns are discarded.
    """
    r, c = X.shape
    pr = (-r) % row_mult
    pc = (-c) % col_mult
    return np.pad(X, ((0, pr), (0, pc)))


def rand_int8(rng: np.random.Generator, shape, mode: str = "uniform") -> np.ndarray:
    """Random INT8 test data. mode: uniform | extreme | sparse."""
    if mode == "uniform":
        return rng.integers(INT8_MIN, INT8_MAX + 1, size=shape, dtype=np.int64)
    if mode == "extreme":
        return rng.choice(np.array([INT8_MIN, INT8_MIN + 1, -1, 0, 1, INT8_MAX - 1, INT8_MAX]), size=shape)
    if mode == "sparse":
        x = rng.integers(INT8_MIN, INT8_MAX + 1, size=shape, dtype=np.int64)
        x[rng.random(shape) < 0.7] = 0
        return x
    raise ValueError(mode)


# ---------------------------------------------------------------- INT8 post-processing (spec 4.5)
SAT18_MIN, SAT18_MAX = -(1 << 17), (1 << 17) - 1
PP_MULT_MAX, PP_SHIFT_MAX = (1 << 16) - 1, 31


def postproc(acc: np.ndarray, bias: np.ndarray, mult: int, pre: int, post: int, relu: bool) -> np.ndarray:
    """Bit-exact INT32 -> INT8 requantization of the accelerator (spec section 4.5).

    acc: (..., N) INT32 results, bias: (N,) INT32 (broadcast over rows).
        x = wrap32(acc + bias); t = sat18(x >> pre); u = t * mult
        v = (u + (post ? 2**(post-1) : 0)) >> post;  y = clamp(v, relu ? 0 : -128, 127)
    >> is an arithmetic (floor) shift, as in the RTL.
    """
    if not (0 <= mult <= PP_MULT_MAX and 0 <= pre <= PP_SHIFT_MAX and 0 <= post <= PP_SHIFT_MAX):
        raise ValueError("post-processing parameter out of range")
    x = wrap_int32(np.asarray(acc, dtype=np.int64) + np.asarray(bias, dtype=np.int64))
    t = np.clip(x >> pre, SAT18_MIN, SAT18_MAX)
    u = t * int(mult)
    v = (u + ((1 << (post - 1)) if post else 0)) >> post
    return np.clip(v, 0 if relu else INT8_MIN, INT8_MAX).astype(np.int64)


def quant_params(scale: float, acc_bound: int) -> tuple[int, int, int]:
    """(mult, pre, post) so that postproc approximates y = acc * scale.

    pre is the smallest shift that keeps |acc| <= acc_bound inside 18 bits; mult is
    then the largest 16-bit value for which mult / 2**(pre+post) ~= scale.
    """
    if not 0 < scale < 1 << 16:
        raise ValueError("scale out of range")
    pre = 0
    while (acc_bound >> pre) > SAT18_MAX and pre < PP_SHIFT_MAX:
        pre += 1
    post = 0
    while post < PP_SHIFT_MAX and round(scale * (1 << (pre + post + 1))) <= PP_MULT_MAX:
        post += 1
    mult = round(scale * (1 << (pre + post)))
    if mult < 1:
        raise ValueError("scale too small for the 31-bit post-shift")
    return mult, pre, post
