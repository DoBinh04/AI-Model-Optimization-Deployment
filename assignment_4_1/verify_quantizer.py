"""
Kiểm chứng quantizer NumPy (quantizer.py, quant_gpt2.py) so với PyTorch
(torch.ao.quantization observers + torch.quantize_per_* + torch.fake_quantize_*).

Chỉ dùng tensor nhỏ, KHÔNG tải GPT-2 / dataset -> tốn rất ít RAM.
    python verify_quantizer.py

Ghi chú về sự khác biệt "hợp lệ" giữa hai bên:
  * Symmetric: mặc định torch qint8 symmetric dùng scale = amax / 127.5 (dải [-128,127]).
    Code của mình dùng dải "restricted" [-127,127] -> scale = amax / 127.
    => Khi so sánh, khởi tạo observer torch với quant_min=-127, quant_max=127 cho cùng định nghĩa.
  * Torch tính qparams bằng float32, mình tính bằng float64 rồi ép float32
    -> scale có thể lệch ~1 ulp, zero_point có thể lệch 1 ở ca biên. Kiểm bằng tolerance.
  * Phép quantize: torch dùng x * (1/scale) trong kernel vector hoá, mình dùng x / scale
    -> vài phần tử nằm đúng điểm .5 có thể lệch 1 mức. Cho phép <= 0.1% phần tử lệch đúng 1.
"""
from __future__ import annotations

import sys
import warnings

import numpy as np
import torch
from torch.ao.quantization.observer import MinMaxObserver, PerChannelMinMaxObserver

from quantizer import (compute_qparams, dequantize, fake_quantize, int_matmul,
                       pack_int4, qrange, quantize, quantize_with, sqnr_db, unpack_int4)

warnings.filterwarnings("ignore")
torch.manual_seed(0)
RNG = np.random.default_rng(0)

PASSED, FAILED = [], []


def check(name, cond, detail=""):
    (PASSED if cond else FAILED).append(name)
    print(f"[{'PASS' if cond else 'FAIL'}] {name}" + (f"  — {detail}" if detail else ""))


def compare_int(name, a, b, max_frac=1e-3):
    """So sánh 2 mảng int: phải giống nhau, cho phép tối đa max_frac phần tử lệch đúng 1."""
    a = np.asarray(a, dtype=np.int64); b = np.asarray(b, dtype=np.int64)
    diff = np.abs(a - b)
    frac = float((diff > 0).mean())
    check(name, diff.max() <= 1 and frac <= max_frac, f"max|Δ|={diff.max()}, tỉ lệ lệch={frac:.2e}")


# Dữ liệu thử: weight-like (quanh 0), activation-like (lệch, có outlier), tensor toàn 0, toàn dương
TENSORS = {
    "weight N(0,0.02)": (RNG.standard_normal((64, 48)) * 0.02).astype(np.float32),
    "gelu-like skewed+outlier": np.concatenate([
        np.maximum(RNG.standard_normal((63, 48)), -0.17),
        np.full((1, 48), 12.0)]).astype(np.float32),
    "all positive": RNG.uniform(0.5, 3.0, (64, 48)).astype(np.float32),
}


def torch_observer(x, bits, symmetric, per_channel):
    """Tạo observer torch với cùng định nghĩa dải số nguyên như quantizer.py."""
    qmin, qmax = qrange(bits, symmetric)
    if per_channel:
        qs = torch.per_channel_symmetric if symmetric else torch.per_channel_affine
        obs = PerChannelMinMaxObserver(ch_axis=1, dtype=torch.qint8, qscheme=qs,
                                       quant_min=qmin, quant_max=qmax)
    else:
        qs = torch.per_tensor_symmetric if symmetric else torch.per_tensor_affine
        obs = MinMaxObserver(dtype=torch.qint8, qscheme=qs, quant_min=qmin, quant_max=qmax)
    obs(torch.from_numpy(x))
    s, z = obs.calculate_qparams()
    return s, z, qmin, qmax


# =====================================================================================
print("=" * 78, "\nA. qparams + quantize + dequantize (8-bit) so với torch.quantize_per_*\n")
for tname, x in TENSORS.items():
    xt = torch.from_numpy(x)
    for sym in (True, False):
        for pc in (False, True):
            tag = f"{tname} | {'sym' if sym else 'asym'} | {'per-channel' if pc else 'per-tensor'}"
            q, s, z = quantize(x, 8, sym, axis=1 if pc else None)
            ts, tz, qmin, qmax = torch_observer(x, 8, sym, pc)

            # A1. scale & zero_point
            s_np = np.asarray(s).reshape(-1); z_np = np.asarray(z).reshape(-1)
            check(f"A1 scale  {tag}", np.allclose(s_np, ts.numpy(), rtol=1e-5, atol=1e-12),
                  f"max rel err={np.max(np.abs(s_np - ts.numpy()) / ts.numpy()):.1e}")
            check(f"A1 zp     {tag}", np.max(np.abs(z_np - tz.numpy())) <= 1,
                  f"max|Δzp|={np.max(np.abs(z_np - tz.numpy()))}")

            # A2. quantize với CÙNG qparams của torch -> int phải trùng torch
            if pc:
                tq = torch.quantize_per_channel(xt, ts.double(), tz.long(), axis=1, dtype=torch.qint8)
                s_t = ts.numpy().reshape(1, -1).astype(np.float32); z_t = tz.numpy().reshape(1, -1).astype(np.int32)
            else:
                tq = torch.quantize_per_tensor(xt, float(ts), int(tz), torch.qint8)
                s_t = np.float32(ts.item()); z_t = np.int32(tz.item())
            q_mine = quantize_with(x, s_t, z_t, 8, sym)
            compare_int(f"A2 q-int  {tag}", q_mine, tq.int_repr().numpy())

            # A3. dequantize phải trùng torch dequantize()
            d_mine = dequantize(q_mine, s_t, z_t)
            d_torch = tq.dequantize().numpy()
            step = np.max(s_t)
            check(f"A3 deq    {tag}", np.max(np.abs(d_mine - d_torch)) <= step + 1e-7,
                  f"max|Δ|={np.max(np.abs(d_mine - d_torch)):.2e} (1 bước = {step:.2e})")

# =====================================================================================
print("\n" + "=" * 78, "\nB. Fake-quant 4-bit & 8-bit so với torch.fake_quantize_per_*_affine\n")
for bits in (4, 8):
    for tname, x in TENSORS.items():
        xt = torch.from_numpy(x)
        for sym in (True, False):
            for pc in (False, True):
                tag = f"{bits}-bit {tname} | {'sym' if sym else 'asym'} | {'pc' if pc else 'pt'}"
                ts, tz, qmin, qmax = torch_observer(x, bits, sym, pc)
                if pc:
                    ref = torch.fake_quantize_per_channel_affine(xt, ts.float(), tz.int(), 1, qmin, qmax).numpy()
                    s_t = ts.numpy().reshape(1, -1).astype(np.float32); z_t = tz.numpy().reshape(1, -1).astype(np.int32)
                else:
                    ref = torch.fake_quantize_per_tensor_affine(xt, float(ts), int(tz), qmin, qmax).numpy()
                    s_t, z_t = np.float32(ts.item()), np.int32(tz.item())
                mine = dequantize(quantize_with(x, s_t, z_t, bits, sym), s_t, z_t)
                n_off = int((np.abs(mine - ref) > 1e-6 * np.abs(ref).max() + 1e-12).sum())
                check(f"B  {tag}", np.max(np.abs(mine - ref)) <= np.max(s_t) + 1e-7 and n_off <= 0.001 * x.size + 1,
                      f"{n_off} phần tử lệch 1 mức")
                # SQNR của pipeline đầy đủ (qparams của mình) gần với torch
                full = fake_quantize(x, bits, sym, axis=1 if pc else None)
                check(f"B' SQNR   {tag}", abs(sqnr_db(x, full) - sqnr_db(x, ref)) < 0.5,
                      f"mine={sqnr_db(x, full):.2f} dB, torch={sqnr_db(x, ref):.2f} dB")

# =====================================================================================
print("\n" + "=" * 78, "\nC. Tính chất toán học (không cần torch)\n")
x = TENSORS["gelu-like skewed+outlier"]
for sym in (True, False):
    for bits in (4, 8):
        tag = f"{bits}-bit {'sym' if sym else 'asym'}"
        q, s, z = quantize(x, bits, sym)
        qmin, qmax = qrange(bits, sym)
        check(f"C1 q trong dải [{qmin},{qmax}]  {tag}", q.min() >= qmin and q.max() <= qmax)
        err = np.abs(x - dequantize(q, s, z))
        check(f"C2 |x - x̂| <= S/2 (min/max không clip)  {tag}", err.max() <= s / 2 + 1e-6,
              f"max err={err.max():.3e}, S/2={s / 2:.3e}")
        q0 = quantize_with(np.zeros(1, np.float32), s, z, bits, sym)
        check(f"C3 0.0 biểu diễn chính xác  {tag}", dequantize(q0, s, z)[0] == 0.0)
        q2 = quantize_with(dequantize(q, s, z), s, z, bits, sym)
        check(f"C4 idempotent: Q(DQ(q)) == q  {tag}", np.array_equal(q, q2))
    check(f"C5 sym => zero_point = 0  ({'sym' if sym else 'asym'})", (not sym) or np.all(quantize(x, 8, True)[2] == 0))

# 8-bit tốt hơn 4-bit khoảng 6 dB/bit
s8 = sqnr_db(x, fake_quantize(x, 8, False)); s4 = sqnr_db(x, fake_quantize(x, 4, False))
check("C6 quy tắc ~6 dB/bit (8-bit vs 4-bit)", 18 < s8 - s4 < 30, f"Δ={s8 - s4:.1f} dB (lý thuyết ≈ 24)")
# per-channel không bao giờ tệ hơn per-tensor (trên weight có channel outlier)
w = TENSORS["weight N(0,0.02)"].copy(); w[:, 0] *= 50
check("C7 per-channel >= per-tensor khi có channel outlier",
      sqnr_db(w, fake_quantize(w, 8, True, 1)) > sqnr_db(w, fake_quantize(w, 8, True)))
# asym tốt hơn sym trên phân phối lệch
check("C8 asym > sym trên activation lệch",
      sqnr_db(x, fake_quantize(x, 8, False)) > sqnr_db(x, fake_quantize(x, 8, True)))
# tensor toàn 0 không chia cho 0
qz, sz, zz = quantize(np.zeros((4, 4), np.float32), 8, False)
check("C9 tensor toàn 0 -> không NaN/Inf", np.all(np.isfinite(dequantize(qz, sz, zz))) and np.all(dequantize(qz, sz, zz) == 0))
# pack/unpack int4
q4, _, _ = quantize(RNG.standard_normal(1001).astype(np.float32), 4, False)
check("C10 pack/unpack int4 round-trip (số phần tử lẻ)", np.array_equal(unpack_int4(pack_int4(q4), q4.size), q4))
check("C11 pack int4 giảm 2x bộ nhớ", pack_int4(q4).nbytes == (q4.size + 1) // 2)

# =====================================================================================
print("\n" + "=" * 78, "\nD. int_matmul (INT8 x INT8 -> INT32) so với tham chiếu dùng tensor lượng tử của torch\n")
X = np.maximum(RNG.standard_normal((32, 96)), -0.17).astype(np.float32)   # activation lệch
W = (RNG.standard_normal((96, 40)) * 0.05).astype(np.float32)
for sym_w in (True, False):
    for pc in (False, True):
        tag = f"W {'sym' if sym_w else 'asym'} {'per-channel' if pc else 'per-tensor'}"
        qx, sx, zx = quantize(X, 8, False)
        qw, sw, zw = quantize(W, 8, sym_w, axis=1 if pc else None)
        y_int = int_matmul(qx, zx, sx, qw, zw, sw)
        # tham chiếu: torch tự quantize/dequantize bằng chính qparams đó rồi nhân FP64
        xd = torch.quantize_per_tensor(torch.from_numpy(X), float(sx), int(zx), torch.qint8).dequantize().double()
        if pc:
            wd = torch.quantize_per_channel(torch.from_numpy(W), torch.from_numpy(np.asarray(sw).reshape(-1)).double(),
                                            torch.from_numpy(np.asarray(zw).reshape(-1)).long(), 1, torch.qint8).dequantize().double()
        else:
            wd = torch.quantize_per_tensor(torch.from_numpy(W), float(sw), int(zw), torch.qint8).dequantize().double()
        ref = (xd @ wd).numpy()
        rel = np.max(np.abs(y_int - ref)) / np.max(np.abs(ref))
        check(f"D1 int_matmul == dequant(torch) @ dequant(torch)  {tag}", rel < 1e-2, f"max rel err={rel:.1e}")
        check(f"D2 int_matmul gần FP32 (SQNR > 30 dB)  {tag}", sqnr_db(X @ W, y_int) > 30,
              f"SQNR={sqnr_db(X @ W, y_int):.1f} dB")

# Đối chiếu lỏng với dynamic quantization "chính chủ" của PyTorch (khác chi tiết: quint8 act,
# reduce_range, scale sym /127.5) -> chỉ yêu cầu chất lượng cùng cỡ, không yêu cầu trùng số.
try:
    lin = torch.nn.Linear(96, 40)
    lin.weight.data = torch.from_numpy(W.T.copy()); lin.bias.data.zero_()
    qlin = torch.ao.quantization.quantize_dynamic(torch.nn.Sequential(lin), {torch.nn.Linear}, dtype=torch.qint8)
    y_torch = qlin(torch.from_numpy(X)).detach().numpy()
    qx, sx, zx = quantize(X, 8, False); qw, sw, zw = quantize(W, 8, True, axis=None)
    y_mine = int_matmul(qx, zx, sx, qw, zw, sw)
    a, b = sqnr_db(X @ W, y_mine), sqnr_db(X @ W, y_torch)
    check("D3 SQNR của mình ~ torch quantize_dynamic (±6 dB)", abs(a - b) < 6, f"mine={a:.1f} dB, torch={b:.1f} dB")
except Exception as e:  # engine fbgemm/qnnpack có thể không có trên vài build
    print(f"[SKIP] D3 quantize_dynamic không chạy được: {type(e).__name__}: {e}")

# =====================================================================================
print("\n" + "=" * 78, "\nE. QuantConv1D (lớp thay thế trong GPT-2) — dùng Conv1D nhỏ, không tải model\n")
try:
    from transformers.pytorch_utils import Conv1D
except ImportError:
    from transformers.modeling_utils import Conv1D
from quant_gpt2 import QuantConv1D, quantize_model

torch.set_grad_enabled(False)
conv = Conv1D(nf=40, nx=96)
conv.weight.data = torch.from_numpy(W.copy()); conv.bias.data = torch.randn(40) * 0.1
xin = torch.from_numpy(X).view(2, 16, 96)                 # [batch, seq, hidden] như trong GPT-2
y_fp = conv(xin)

for sym in (True, False):
    for pc in (False, True):
        tag = f"{'sym' if sym else 'asym'} {'pc' if pc else 'pt'}"
        qc = QuantConv1D(conv, 8, sym, pc)
        ts, tz, qmin, qmax = torch_observer(W, 8, sym, pc)
        wt = torch.from_numpy(W)
        w_ref = torch.fake_quantize_per_channel_affine(wt, ts.float(), tz.int(), 1, qmin, qmax) if pc \
            else torch.fake_quantize_per_tensor_affine(wt, float(ts), int(tz), qmin, qmax)
        y_ref = xin @ w_ref + conv.bias
        y_q = qc(xin)
        check(f"E1 shape giữ nguyên  {tag}", y_q.shape == y_fp.shape)
        check(f"E2 weight-only == x @ torch_fakequant(W) + b  {tag}",
              torch.allclose(y_q, y_ref, atol=1e-4, rtol=1e-4), f"max|Δ|={(y_q - y_ref).abs().max():.1e}")
        qc.on_the_fly = True
        check(f"E3 on_the_fly cho kết quả giống hệt  {tag}", torch.allclose(qc(xin), y_q, atol=1e-6))

# Dynamic activation: so với torch fake-quant per-tensor affine trên activation
qc = QuantConv1D(conv, 8, True, True); qc.act_mode = "dynamic"
xa = xin.reshape(-1, 96)
obs =MinMaxObserver(dtype=torch.qint8, qscheme=torch.per_tensor_affine, quant_min=-128, quant_max=127); obs(xa)
sa, za = obs.calculate_qparams()
xa_fq = torch.fake_quantize_per_tensor_affine(xa, float(sa), int(za), -128, 127)
y_ref = (xa_fq @ qc.w_deq + conv.bias).view(2, 16, 40)
check("E4 act dynamic == torch fake-quant activation", torch.allclose(qc(xin), y_ref, atol=1e-3),
      f"max|Δ|={(qc(xin) - y_ref).abs().max():.1e}")

# Static PTQ: calibration trên nhiều batch -> scale phải bằng min/max toàn cục (như MinMaxObserver torch)
qc = QuantConv1D(conv, 8, True, True); qc.start_calibration()
obs = MinMaxObserver(dtype=torch.qint8, qscheme=torch.per_tensor_affine, quant_min=-128, quant_max=127)
check_cal = True
for _ in range(10):
    b = torch.from_numpy((np.maximum(RNG.standard_normal((2, 16, 96)), -0.17) * RNG.uniform(0.5, 3)).astype(np.float32))
    y_cal = qc(b); obs(b.reshape(-1, 96))
    check_cal &= torch.allclose(y_cal, b @ qc.w_deq + conv.bias, atol=1e-5)
check("E5 chế độ calib không thay đổi output (vẫn FP activation)", check_cal)
qc.finish_calibration("minmax", act_symmetric=False)
ts, tz = obs.calculate_qparams()
check("E6 static scale == torch MinMaxObserver (nhiều batch)", np.isclose(float(qc.a_scale), float(ts), rtol=1e-5),
      f"mine={float(qc.a_scale):.6e}, torch={float(ts):.6e}")
check("E7 static zero_point == torch MinMaxObserver", abs(int(qc.a_zp) - int(tz)) <= 1, f"mine={int(qc.a_zp)}, torch={int(tz)}")
# ngoài dải calibration -> phải bị clip đúng như torch
big = xin * 10
y_static = qc(big)
y_ref = (torch.fake_quantize_per_tensor_affine(big.reshape(-1, 96), float(ts), int(tz), -128, 127)
         @ qc.w_deq + conv.bias).view(2, 16, 40)
check("E8 static clip input ngoài dải giống torch", torch.allclose(y_static, y_ref, atol=1e-3),
      f"max|Δ|={(y_static - y_ref).abs().max():.1e}")

# quantize_model thay đúng mọi Conv1D, kể cả lồng nhau
toy = torch.nn.Sequential(torch.nn.ModuleDict({"a": Conv1D(8, 4), "b": torch.nn.Sequential(Conv1D(4, 8))}))
layers = quantize_model(toy, 8, True, True)
n_left = sum(type(m).__name__ == "Conv1D" for m in toy.modules())
check("E9 quantize_model thay hết Conv1D (kể cả lồng nhau)", len(layers) == 2 and n_left == 0,
      f"đã thay {len(layers)}, còn sót {n_left}")
# storage_bytes: 8-bit sym per-channel = nx*nf*1 + nf*4 (scale) + nf*4 (bias)
qc8 = QuantConv1D(conv, 8, True, True); qc4 = QuantConv1D(conv, 4, False, False)
check("E10 storage_bytes 8-bit sym pc", qc8.storage_bytes() == 96 * 40 + 40 * 4 + 40 * 4, f"{qc8.storage_bytes()} B")
check("E11 storage_bytes 4-bit asym pt", qc4.storage_bytes() == 96 * 40 // 2 + 4 + 1 + 40 * 4, f"{qc4.storage_bytes()} B")

# =====================================================================================
print("\n" + "=" * 78)
print(f"TỔNG: {len(PASSED)} PASS, {len(FAILED)} FAIL")
for f in FAILED:
    print("  FAIL:", f)
sys.exit(1 if FAILED else 0)
