"""
Áp dụng quantizer NumPy lên các linear layer (Conv1D) của GPT-2 small.

GPT-2 dùng `Conv1D` của HF: y = x @ W + b với W shape [in, out]
(ngược với nn.Linear). Per-channel = mỗi output channel (cột của W) một scale -> axis=1.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from quantizer import (dequantize, fake_quantize, pack_int4, quantize,
                       quantize_with, compute_qparams)


class ActObserver:
    """Thu thống kê activation trong calibration: min/max + mẫu ngẫu nhiên để tính percentile."""

    def __init__(self, max_samples_per_batch=4096, seed=0):
        self.min, self.max = np.inf, -np.inf
        self.samples = []
        self.k = max_samples_per_batch
        self.rng = np.random.default_rng(seed)

    def update(self, x: np.ndarray):
        self.min = min(self.min, float(x.min()))
        self.max = max(self.max, float(x.max()))
        flat = x.reshape(-1)
        self.samples.append(self.rng.choice(flat, size=min(self.k, flat.size), replace=False))

    def range(self, method="minmax", pct=99.99):
        if method == "minmax":
            return self.min, self.max
        s = np.concatenate(self.samples)
        return float(np.percentile(s, 100 - pct)), float(np.percentile(s, pct))


class QuantConv1D(nn.Module):
    """
    act_mode:
      None      -> weight-only (W{bits}A32)
      'dynamic' -> W8A8, scale activation tính lại mỗi forward (dynamic quantization)
      'calib'   -> chạy FP32 + ghi thống kê activation (bước calibration của static PTQ)
      'static'  -> W8A8, scale activation cố định lấy từ calibration (static PTQ)
    on_the_fly=True: giữ INT8 trong bộ nhớ, dequantize mỗi lần forward (như weight-only thật).
    """

    def __init__(self, conv, bits=8, symmetric=True, per_channel=True):
        super().__init__()
        W = conv.weight.detach().cpu().numpy().astype(np.float32)  # [in, out]
        self.nx, self.nf = W.shape
        self.bits, self.symmetric, self.per_channel = bits, symmetric, per_channel
        self.qw, self.sw, self.zw = quantize(W, bits, symmetric, axis=1 if per_channel else None)
        self.bias = nn.Parameter(conv.bias.detach().clone(), requires_grad=False)
        self.register_buffer("w_deq", torch.from_numpy(dequantize(self.qw, self.sw, self.zw)))
        self.act_mode = None
        self.act_bits, self.act_symmetric = 8, False
        self.observer = None
        self.a_scale = self.a_zp = None
        self.on_the_fly = False

    # ---- static PTQ helpers
    def start_calibration(self):
        self.act_mode, self.observer = "calib", ActObserver()

    def finish_calibration(self, method="minmax", pct=99.99, act_symmetric=False):
        lo, hi = self.observer.range(method, pct)
        self.act_symmetric = act_symmetric
        self.a_scale, self.a_zp = compute_qparams(lo, hi, self.act_bits, act_symmetric)
        self.act_mode = "static"

    def forward(self, x):
        shape = x.shape[:-1] + (self.nf,)
        x2 = x.reshape(-1, self.nx)
        if self.act_mode == "calib":
            self.observer.update(x2.numpy())
        elif self.act_mode == "dynamic":
            x2 = torch.from_numpy(fake_quantize(x2.numpy(), self.act_bits, self.act_symmetric))
        elif self.act_mode == "static":
            xn = x2.numpy()
            q = quantize_with(xn, self.a_scale, self.a_zp, self.act_bits, self.act_symmetric)
            x2 = torch.from_numpy(dequantize(q, self.a_scale, self.a_zp))
        W = torch.from_numpy(dequantize(self.qw, self.sw, self.zw)) if self.on_the_fly else self.w_deq
        return torch.addmm(self.bias, x2, W).view(shape)

    # ---- size accounting
    def storage_bytes(self):
        w = pack_int4(self.qw).nbytes if self.bits == 4 else self.qw.nbytes
        zp_bytes = 0 if self.symmetric else self.zw.size  # zp lưu int8
        return w + self.sw.size * 4 + zp_bytes + self.bias.numel() * 4


def is_conv1d(m):
    return type(m).__name__ == "Conv1D"


def quantize_model(model, bits=8, symmetric=True, per_channel=True, skip=()):
    """Thay mọi Conv1D trong transformer blocks bằng QuantConv1D. Trả về list layer đã thay."""
    replaced = []
    for name, module in list(model.named_modules()):
        for child_name, child in list(module.named_children()):
            full = f"{name}.{child_name}" if name else child_name
            if is_conv1d(child) and not any(s in full for s in skip):
                q = QuantConv1D(child, bits, symmetric, per_channel)
                setattr(module, child_name, q)
                replaced.append((full, q))
    return replaced


def set_act_mode(layers, mode, act_symmetric=False):
    for _, q in layers:
        q.act_mode, q.act_symmetric = mode, act_symmetric


def model_bytes_fp32(model):
    """Kích thước tham số FP32 (wte/lm_head tied -> đếm 1 lần nhờ parameters())."""
    return sum(p.numel() * p.element_size() for p in model.parameters())


def model_bytes_quant(model, layers):
    qids = {id(q) for _, q in layers}
    other, seen = 0, set()
    for mod in model.modules():
        if id(mod) in qids:
            continue
        for p in mod.parameters(recurse=False):
            if id(p) in seen:  # wte và lm_head dùng chung weight
                continue
            seen.add(id(p))
            other += p.numel() * p.element_size()
    return other + sum(q.storage_bytes() for _, q in layers)
