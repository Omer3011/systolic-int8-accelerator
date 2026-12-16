"""Quantized 2-layer MLP (64 -> H -> 10) for the 8x8 digits demo (Phase 8).

Integer inference, exactly what the accelerator computes:
    layer 1:  h  = postproc(Xq @ W1q, b1q, mult, pre, post, relu=True)    INT8 hidden activations
              (GEMM on the array, bias + requantize + ReLU in the POSTPROC pipeline, spec 4.5)
    layer 2:  z  = wrap32(h @ W2q) + b2q                                 INT32 logits
              (GEMM on the array; the 10 bias adds and the argmax run on the host)
    class   = argmax(z)

Quantization (symmetric, zero point 0):
    inputs   digits pixels are integers 0..16; float model sees x/16, so Xq = pixels, s_x = 1/16
    weights  per tensor: s_w = max|W| / 127, Wq = round(W / s_w)
    biases   INT32 at the accumulator scale: b1q = round(b1 / (s_x s_w1)), b2q = round(b2 / (s_h s_w2))
    hidden   s_h = max hidden activation on the training set / 127; the layer-1 requantization
             scale s_x s_w1 / s_h becomes (mult, pre, post) via model.golden.quant_params, with
             pre chosen from a worst-case accumulator bound so the 18-bit saturation never clips.
"""
from __future__ import annotations

import numpy as np

from .golden import gemm_int8_int32, postproc, quant_params, wrap_int32

FIELDS = ("W1q", "b1q", "W2q", "b2q", "pp1")


def quantize(W1, b1, W2, b2, hidden_max: float, x_scale: float = 1 / 16) -> dict:
    """Float MLP weights (W1: 64 x H, W2: H x 10) -> integer parameters."""
    s_w1 = np.abs(W1).max() / 127
    s_w2 = np.abs(W2).max() / 127
    s_h = hidden_max / 127
    W1q = np.clip(np.round(W1 / s_w1), -127, 127).astype(np.int64)
    W2q = np.clip(np.round(W2 / s_w2), -127, 127).astype(np.int64)
    b1q = np.round(b1 / (x_scale * s_w1)).astype(np.int64)
    b2q = np.round(b2 / (s_h * s_w2)).astype(np.int64)
    # worst case |x @ W1q + b1q| for pixels 0..16: every product at its largest magnitude
    bound = int((16 * np.abs(W1q).sum(axis=0) + np.abs(b1q)).max())
    mult, pre, post = quant_params(x_scale * s_w1 / s_h, bound)
    return dict(W1q=W1q, b1q=b1q, W2q=W2q, b2q=b2q, pp1=np.array([mult, pre, post]),
                s_w1=s_w1, s_w2=s_w2, s_h=s_h, acc_bound=bound)


def layer1(Xq, q) -> np.ndarray:
    mult, pre, post = (int(v) for v in q["pp1"])
    return postproc(gemm_int8_int32(Xq, q["W1q"]), q["b1q"], mult, pre, post, relu=True)


def layer2(H, q) -> np.ndarray:
    return wrap_int32(gemm_int8_int32(H, q["W2q"]) + q["b2q"])


def int8_forward(Xq, q):
    """(hidden INT8, logits INT32, predicted class) for INT8 inputs Xq (M x 64)."""
    H = layer1(Xq, q)
    Z = layer2(H, q)
    return H, Z, Z.argmax(axis=1)


def float_forward(X, W1, b1, W2, b2):
    """Reference float inference on x/16 (what the float model was trained on)."""
    Hf = np.maximum(X / 16 @ W1 + b1, 0)
    return (Hf @ W2 + b2).argmax(axis=1)
