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
