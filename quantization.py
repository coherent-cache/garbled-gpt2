"""Quantization helpers for int8/int4 GPT-2 baselines."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class QuantizedTensor:
    values: np.ndarray
    scale: float
    num_bits: int


def round_half_away_from_zero(x: np.ndarray) -> np.ndarray:
    """Deterministic rounding away from zero for .5 cases."""
    positive = np.floor(x + 0.5)
    negative = np.ceil(x - 0.5)
    return np.where(x >= 0, positive, negative)


def quantize_symmetric(tensor: np.ndarray, num_bits: int) -> QuantizedTensor:
    """Symmetric per-tensor quantization for int8/int4."""
    if num_bits not in (8, 4):
        raise ValueError(f"Unsupported quantization bits: {num_bits}")

    tensor = np.asarray(tensor, dtype=np.float32)
    qmax = (1 << (num_bits - 1)) - 1
    max_val = float(np.max(np.abs(tensor)))
    scale = max_val / qmax if max_val > 0 else 1.0
    scaled = tensor / scale
    rounded = round_half_away_from_zero(scaled)
    clipped = np.clip(rounded, -qmax, qmax)
    dtype = np.int8 if num_bits == 8 else np.int8
    return QuantizedTensor(values=clipped.astype(dtype), scale=scale, num_bits=num_bits)


def dequantize(qtensor: QuantizedTensor) -> np.ndarray:
    """Dequantize back to float32."""
    return qtensor.values.astype(np.float32) * qtensor.scale


def quantize_pair(tensor: np.ndarray, num_bits: int) -> Tuple[np.ndarray, float]:
    qtensor = quantize_symmetric(tensor, num_bits)
    return qtensor.values, qtensor.scale


def quantized_linear(
    input_vec: np.ndarray, weight_mat: np.ndarray, num_bits: int
) -> np.ndarray:
    """Quantized linear layer: (Qx @ Qw) * (sx * sw)."""
    q_input = quantize_symmetric(input_vec, num_bits)
    q_weight = quantize_symmetric(weight_mat, num_bits)
    acc = q_input.values.astype(np.int32) @ q_weight.values.astype(np.int32)
    scale = q_input.scale * q_weight.scale
    return acc.astype(np.float32) * scale


def qkv_from_concat(
    input_vec: np.ndarray, weight_mat: np.ndarray, num_bits: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split concatenated QKV weights and run quantized projections."""
    hidden = weight_mat.shape[0]
    q_weight = weight_mat[:, :hidden]
    k_weight = weight_mat[:, hidden : 2 * hidden]
    v_weight = weight_mat[:, 2 * hidden :]
    return (
        quantized_linear(input_vec, q_weight, num_bits),
        quantized_linear(input_vec, k_weight, num_bits),
        quantized_linear(input_vec, v_weight, num_bits),
    )


def attention_dot_product(q_vec: np.ndarray, k_vec: np.ndarray) -> float:
    """Compute Q·K^T for single-token attention."""
    q_vec = np.asarray(q_vec, dtype=np.float32)
    k_vec = np.asarray(k_vec, dtype=np.float32)
    return float(q_vec @ k_vec)


def piecewise_linear(x: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Piecewise linear interpolation over fixed breakpoints."""
    x = np.asarray(x, dtype=np.float32)
    xs = np.asarray(xs, dtype=np.float32)
    ys = np.asarray(ys, dtype=np.float32)
    idx = np.searchsorted(xs, x, side="right") - 1
    idx = np.clip(idx, 0, len(xs) - 2)
    x0 = xs[idx]
    x1 = xs[idx + 1]
    y0 = ys[idx]
    y1 = ys[idx + 1]
    t = (x - x0) / (x1 - x0)
    return y0 + t * (y1 - y0)


def exp_piecewise(x: np.ndarray) -> np.ndarray:
    """Piecewise linear exp approximation over [-8, 8]."""
    xs = np.array(
        [-8.0, -6.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 6.0, 8.0],
        dtype=np.float32,
    )
    ys = np.exp(xs).astype(np.float32)
    x = np.clip(np.asarray(x, dtype=np.float32), xs[0], xs[-1])
    return piecewise_linear(x, xs, ys)


def reciprocal_piecewise(x: np.ndarray) -> np.ndarray:
    """Piecewise linear reciprocal approximation over [0.25, 64]."""
    xs = np.array([0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0], dtype=np.float32)
    ys = (1.0 / xs).astype(np.float32)
    x = np.clip(np.asarray(x, dtype=np.float32), xs[0], xs[-1])
    return piecewise_linear(x, xs, ys)


def softmax_exact(x: np.ndarray) -> np.ndarray:
    """Reference softmax for error checks."""
    x = np.asarray(x, dtype=np.float32)
    shifted = x - np.max(x)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x)


def softmax_approx(x: np.ndarray) -> np.ndarray:
    """GC-friendly softmax approximation using piecewise exp + reciprocal."""
    x = np.asarray(x, dtype=np.float32)
    shifted = x - np.max(x)
    exp_x = exp_piecewise(shifted)
    sum_exp = np.sum(exp_x)
    inv_sum = reciprocal_piecewise(sum_exp)
    inv_sum = inv_sum * (2.0 - sum_exp * inv_sum)
    inv_sum = inv_sum * (2.0 - sum_exp * inv_sum)
    return exp_x * inv_sum


def gelu_exact(x: np.ndarray) -> np.ndarray:
    """Reference GELU (tanh approximation) for error checks."""
    x = np.asarray(x, dtype=np.float32)
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))


def gelu_piecewise(x: np.ndarray) -> np.ndarray:
    """Piecewise linear GELU approximation over [-6, 6]."""
    xs = np.array([-6.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0, 6.0], dtype=np.float32)
    ys = gelu_exact(xs)
    x = np.clip(np.asarray(x, dtype=np.float32), xs[0], xs[-1])
    return piecewise_linear(x, xs, ys)


def mlp_quantized(
    input_vec: np.ndarray, fc1_weight: np.ndarray, fc2_weight: np.ndarray, num_bits: int
) -> np.ndarray:
    """Quantized MLP: FC1 -> GELU approx -> FC2."""
    hidden = quantized_linear(input_vec, fc1_weight, num_bits)
    activated = gelu_piecewise(hidden)
    return quantized_linear(activated, fc2_weight, num_bits)


def reciprocal_sqrt_piecewise(x: np.ndarray) -> np.ndarray:
    """Piecewise linear reciprocal sqrt approximation."""
    xs = np.array([1e-4, 1e-2, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0], dtype=np.float32)
    ys = (1.0 / np.sqrt(xs)).astype(np.float32)
    x = np.clip(np.asarray(x, dtype=np.float32), xs[0], xs[-1])
    return piecewise_linear(x, xs, ys)


def layernorm_exact(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Reference layer norm for error checks."""
    x = np.asarray(x, dtype=np.float32)
    mean = np.mean(x)
    var = np.mean((x - mean) ** 2)
    return (x - mean) / np.sqrt(var + eps)


def layernorm_approx(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Layer norm using piecewise reciprocal sqrt approximation."""
    x = np.asarray(x, dtype=np.float32)
    mean = np.mean(x)
    var = np.mean((x - mean) ** 2)
    inv_std = reciprocal_sqrt_piecewise(var + eps)
    return (x - mean) * inv_std


def attention_single_token(
    input_vec: np.ndarray,
    qkv_weight: np.ndarray,
    o_weight: np.ndarray,
    num_bits: int,
) -> np.ndarray:
    """Single-token attention: QKV -> softmax -> V -> O projection."""
    q_out, k_out, v_out = qkv_from_concat(input_vec, qkv_weight, num_bits)
    score = attention_dot_product(q_out, k_out)
    scale = 1.0 / np.sqrt(q_out.shape[0])
    weights = softmax_approx(np.array([score * scale], dtype=np.float32))
    attn_out = v_out * weights[0]
    return quantized_linear(attn_out, o_weight, num_bits)


def transformer_block_quantized(
    input_vec: np.ndarray,
    qkv_weight: np.ndarray,
    o_weight: np.ndarray,
    fc1_weight: np.ndarray,
    fc2_weight: np.ndarray,
    num_bits: int,
) -> np.ndarray:
    """Quantized single-token transformer block with LN + residuals."""
    attn_out = attention_single_token(input_vec, qkv_weight, o_weight, num_bits)
    attn_resid = input_vec + attn_out
    attn_norm = layernorm_approx(attn_resid)
    mlp_out = mlp_quantized(attn_norm, fc1_weight, fc2_weight, num_bits)
    mlp_resid = attn_norm + mlp_out
    return layernorm_approx(mlp_resid)


def mse(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    return float(np.mean((a - b) ** 2))


def top1_mismatch(a: np.ndarray, b: np.ndarray) -> bool:
    a = np.asarray(a)
    b = np.asarray(b)
    return int(np.argmax(a)) != int(np.argmax(b))
