"""
Linear (uniform affine) quantizer viết từ đầu bằng NumPy.

Công thức (asymmetric / affine):
    S = (x_max - x_min) / (q_max - q_min)
    Z = round(q_min - x_min / S)
    q = clip(round(x / S + Z), q_min, q_max)
    x_hat = (q - Z) * S

Symmetric: Z = 0, S = max|x| / q_max, dải q đối xứng [-q_max, q_max]
(bỏ -128 để -127..127 đối xứng hoàn toàn — "restricted range").
"""
from __future__ import annotations

import numpy as np


def qrange(bits: int, symmetric: bool) -> tuple[int, int]:
    """Dải số nguyên (signed). 8-bit: asym [-128, 127], sym [-127, 127]."""
    qmax = 2 ** (bits - 1) - 1
    qmin = -qmax if symmetric else -(2 ** (bits - 1))
    return qmin, qmax


def compute_qparams(x_min, x_max, bits=8, symmetric : bool = False):
    """Tính (scale, zero_point) từ min/max (scalar hoặc mảng cho per-channel / per-tensor)."""
    qmin, qmax = qrange(bits, symmetric)
    #đảm bảo miền giá trị chứa 0
    x_min = np.minimum(np.asarray(x_min, dtype=np.float64), 0.0)  
    x_max = np.maximum(np.asarray(x_max, dtype=np.float64), 0.0)
    if symmetric:
        amax = np.maximum(np.abs(x_min), np.abs(x_max))
        scale = amax / qmax
        zero_point = np.zeros_like(scale, dtype=np.int32)
    else:
        scale = (x_max - x_min) / (qmax - qmin)
        scale = np.where(scale == 0, 1.0, scale)
        zero_point = np.clip(np.round(qmin - x_min / scale), qmin, qmax).astype(np.int32)
    scale = np.where(scale == 0, 1.0, scale)  # tensor toàn 0
    return scale.astype(np.float32), zero_point


def quantize(tensor: np.ndarray, bits: int = 8, symmetric: bool = False, axis: int | None = None):
    """
    FP32 -> INT.
    axis=None : per-tensor (1 scale cho cả tensor)
    axis=k    : per-channel dọc theo trục k (mỗi lát tensor[..., i, ...] có scale riêng)
    Trả về (quantized_int, scale, zero_point).
    """
    x = np.asarray(tensor, dtype=np.float32)
    if axis is None:
        x_min, x_max = x.min(), x.max()
    else:
        reduce_axes = tuple(a for a in range(x.ndim) if a != axis % x.ndim)
        x_min = x.min(axis=reduce_axes, keepdims=True)
        x_max = x.max(axis=reduce_axes, keepdims=True)
    scale, zero_point = compute_qparams(x_min, x_max, bits, symmetric)
    q = quantize_with(x, scale, zero_point, bits, symmetric)
    return q, scale, zero_point


def quantize_with(x, scale, zero_point, bits=8, symmetric=False):
    """Quantize bằng (scale, zp) có sẵn — dùng cho static PTQ (scale từ calibration)."""
    qmin, qmax = qrange(bits, symmetric)
    q = np.round(x / scale + zero_point)
    q = np.clip(q, qmin, qmax)
    return q.astype(np.int8 if bits <= 8 else np.int32)


def dequantize(quantized_int: np.ndarray, scale, zero_point) -> np.ndarray:
    """INT -> FP32:  x_hat = (q - Z) * S"""
    return ((quantized_int.astype(np.int32) - zero_point) * scale).astype(np.float32)


def fake_quantize(x, bits=8, symmetric=False, axis=None):
    """quantize rồi dequantize ngay (mô phỏng sai số lượng tử hoá)."""
    q, s, z = quantize(x, bits, symmetric, axis)
    return dequantize(q, s, z)


# ---------------------------------------------------------------- packing 4-bit
def pack_int4(q: np.ndarray) -> np.ndarray:
    """Gói 2 giá trị int4 vào 1 byte (để đo kích thước thật khi bits=4)."""
    flat = (q.reshape(-1).astype(np.int16) & 0x0F).astype(np.uint8)
    if flat.size % 2:
        flat = np.append(flat, np.uint8(0))
    return (flat[0::2] | (flat[1::2] << 4)).astype(np.uint8)


def unpack_int4(packed: np.ndarray, n: int) -> np.ndarray:
    lo = (packed & 0x0F).astype(np.int8)
    hi = (packed >> 4).astype(np.int8)
    out = np.empty(packed.size * 2, dtype=np.int8)
    out[0::2], out[1::2] = lo, hi
    out = np.where(out > 7, out - 16, out).astype(np.int8)  # sign-extend
    return out[:n]


# ---------------------------------------------------------------- integer matmul
def int_matmul(qx, zx, sx, qw, zw, sw):
    """
    y = (S_x (q_x - Z_x)) @ (S_w (q_w - Z_w))
      = S_x S_w [ q_x q_w  - Z_w Σq_x  - Z_x Σq_w  + K Z_x Z_w ]
    Tích luỹ trong INT32, chỉ nhân scale (FP) ở cuối.
    Khi weight symmetric (Z_w = 0) hai hạng cuối liên quan Z_w biến mất -> rẻ hơn.
    qx: [M, K] int8, qw: [K, N] int8, zw/sw: scalar hoặc [1, N] (per-channel)
    """
    qx32 = qx.astype(np.int32)
    qw32 = qw.astype(np.int32)
    K = qx.shape[-1]
    acc = qx32 @ qw32                                   # [M, N] int32
    zw = np.asarray(zw, dtype=np.int32)
    zx = np.int32(zx)
    if np.any(zw != 0):
        acc -= qx32.sum(-1, keepdims=True) * zw
        acc += K * zx * zw
    if zx != 0:
        acc -= zx * qw32.sum(0, keepdims=True)
    return (acc * (sx * sw)).astype(np.float32)


# ---------------------------------------------------------------- metrics
def sqnr_db(x, x_hat):
    """Signal-to-Quantization-Noise Ratio (dB). Càng cao càng tốt; mỗi bit thêm ~6 dB."""
    noise = np.mean((x - x_hat) ** 2)
    return float(10 * np.log10(np.mean(x ** 2) / max(noise, 1e-30)))
