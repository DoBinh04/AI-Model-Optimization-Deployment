"""
Assignment 4.1 — chạy toàn bộ thí nghiệm trên GPT-2 small (CPU).

  python run_experiments.py                 # mặc định 40 cửa sổ x 1024 token WikiText-2 test
  python run_experiments.py --windows 0     # toàn bộ test set (chậm)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import tempfile
import time

import numpy as np
import torch
from datasets import load_dataset
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

from quantizer import (dequantize, int_matmul, quantize, sqnr_db, fake_quantize)
from quant_gpt2 import (model_bytes_fp32, model_bytes_quant, quantize_model,
                        set_act_mode)

torch.manual_seed(0)
torch.set_grad_enabled(False)
P = argparse.ArgumentParser()
P.add_argument("--windows", type=int, default=40, help="số cửa sổ 1024 token để tính PPL (0 = tất cả)")
P.add_argument("--calib", type=int, default=100, help="số sample calibration")
P.add_argument("--calib-len", type=int, default=256)
args = P.parse_args()

tok = GPT2TokenizerFast.from_pretrained("gpt2")
base = GPT2LMHeadModel.from_pretrained("gpt2").eval()

# ------------------------------------------------------------------ data
test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
ids = tok("\n\n".join(test["text"]), return_tensors="pt").input_ids[0]
SEQ = 1024
n_win = ids.numel() // SEQ if args.windows == 0 else min(args.windows, ids.numel() // SEQ)
eval_ids = ids[: n_win * SEQ].view(n_win, SEQ)

train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
train_texts = [t for t in train["text"] if len(t.split()) > 40]
rng = np.random.default_rng(0)
calib_texts = [train_texts[i] for i in rng.choice(len(train_texts), args.calib, replace=False)]


def perplexity(model, bs=4):
    nll, n = 0.0, 0
    for i in range(0, eval_ids.size(0), bs):
        x = eval_ids[i:i + bs]
        out = model(x, labels=x)
        k = x.size(0) * (SEQ - 1)
        nll += out.loss.item() * k
        n += k
    return math.exp(nll / n)


def latency(model, seq=128, runs=15):
    x = eval_ids[0:1, :seq]
    for _ in range(3):
        model(x)
    t = []
    for _ in range(runs):
        t0 = time.perf_counter(); model(x); t.append(time.perf_counter() - t0)
    return 1000 * float(np.median(t))


def disk_size_fp32(model):
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.pt"); torch.save(model.state_dict(), p)
        return os.path.getsize(p)


MB = 1024 ** 2
R = {"n_eval_tokens": int(n_win * SEQ)}
print(f"PPL eval trên {n_win * SEQ:,} token WikiText-2 test\n")

# ================================================================== 1. SINGLE LAYER
print("=" * 70, "\n1) MỘT LAYER: transformer.h.0.mlp.c_fc (768 -> 3072) và c_proj (3072 -> 768)\n")
acts = {}
hooks = [base.transformer.h[0].mlp.c_fc.register_forward_hook(lambda m, i, o: acts.__setitem__("fc_in", i[0])),
         base.transformer.h[0].mlp.c_proj.register_forward_hook(lambda m, i, o: acts.__setitem__("proj_in", i[0]))]
base(eval_ids[0:1, :128])
for h in hooks: h.remove()

single = {}
for lname, layer, xin in [("c_fc", base.transformer.h[0].mlp.c_fc, acts["fc_in"]),
                          ("c_proj", base.transformer.h[0].mlp.c_proj, acts["proj_in"])]:
    W = layer.weight.numpy(); b = layer.bias.numpy()
    X = xin.reshape(-1, W.shape[0]).numpy()
    Y = X @ W + b
    print(f"[{lname}] W: min={W.min():.3f} max={W.max():.3f} mean={W.mean():.4f} | "
          f"X: min={X.min():.3f} max={X.max():.3f} mean={X.mean():.3f}")
    rows = []
    for bits in (8, 4):
        for sym in (True, False):
            for pc in (False, True):
                q, s, z = quantize(W, bits, sym, axis=1 if pc else None)
                Wd = dequantize(q, s, z)
                rows.append(dict(bits=bits, scheme="sym" if sym else "asym",
                                 gran="per-channel" if pc else "per-tensor",
                                 w_sqnr=sqnr_db(W, Wd), y_sqnr=sqnr_db(Y, X @ Wd + b)))
    # activation: sym vs asym (8-bit per-tensor)
    act = {s: sqnr_db(X, fake_quantize(X, 8, s == "sym")) for s in ("sym", "asym")}
    single[lname] = dict(weights=rows, act_sqnr=act)
    print(f"  {'bits':>4} {'scheme':>6} {'granularity':>12} {'W SQNR dB':>10} {'out SQNR dB':>12}")
    for r in rows:
        print(f"  {r['bits']:>4} {r['scheme']:>6} {r['gran']:>12} {r['w_sqnr']:>10.2f} {r['y_sqnr']:>12.2f}")
    print(f"  Activation 8-bit per-tensor SQNR: sym={act['sym']:.2f} dB  asym={act['asym']:.2f} dB\n")
R["single_layer"] = single

# latency một layer: FP32 vs integer path
W = base.transformer.h[0].mlp.c_fc.weight.numpy(); b = base.transformer.h[0].mlp.c_fc.bias.numpy()
X = acts["fc_in"].reshape(-1, 768).numpy()


def bench(f, runs=10):
    f(); t = []
    for _ in range(runs):
        t0 = time.perf_counter(); f(); t.append(time.perf_counter() - t0)
    return 1000 * float(np.median(t))


qws, sws, zws = quantize(W, 8, True, axis=1)
qwa, swa, zwa = quantize(W, 8, False, axis=1)
qx, sx, zx = quantize(X, 8, False)
Y = X @ W + b
lat = {
    "fp32 numpy (BLAS)": bench(lambda: X @ W + b),
    "fp32 torch": bench(lambda: torch.from_numpy(X) @ torch.from_numpy(W)),
    "W8 dequant + fp32 matmul": bench(lambda: X @ dequantize(qws, sws, zws) + b),
    "W8A8 int32-acc numpy, sym W": bench(lambda: int_matmul(qx, zx, sx, qws, zws, sws) + b),
    "W8A8 int32-acc numpy, asym W": bench(lambda: int_matmul(qx, zx, sx, qwa, zwa, swa) + b),
}
err = {"sym W": sqnr_db(Y, int_matmul(qx, zx, sx, qws, zws, sws) + b),
       "asym W": sqnr_db(Y, int_matmul(qx, zx, sx, qwa, zwa, swa) + b)}
print("Latency 1 layer c_fc, input [128, 768]:")
for k, v in lat.items():
    print(f"  {k:<32} {v:8.2f} ms")
print(f"  Output SQNR integer path: sym W={err['sym W']:.2f} dB, asym W={err['asym W']:.2f} dB\n")
R["single_layer_latency_ms"] = lat
R["single_layer_intpath_sqnr"] = err

# ================================================================== 2. FULL MODEL
print("=" * 70, "\n2) TOÀN MODEL (tất cả 48 Conv1D trong 12 block)\n")
fp_bytes = model_bytes_fp32(base)
t0 = time.time(); fp_ppl = perplexity(base); t_eval = time.time() - t0
fp_lat = latency(base)
R["fp32"] = dict(ppl=fp_ppl, MB=fp_bytes / MB, disk_MB=disk_size_fp32(base) / MB, latency_ms=fp_lat)
print(f"FP32: PPL={fp_ppl:.3f}  size={fp_bytes / MB:.1f} MB  latency(seq128)={fp_lat:.1f} ms  (eval {t_eval:.0f}s)")

configs = [
    ("W8 sym per-tensor", 8, True, False), ("W8 asym per-tensor", 8, False, False),
    ("W8 sym per-channel", 8, True, True), ("W8 asym per-channel", 8, False, True),
    ("W4 sym per-tensor", 4, True, False), ("W4 asym per-tensor", 4, False, False),
    ("W4 sym per-channel", 4, True, True), ("W4 asym per-channel", 4, False, True),
]
R["weight_only"] = []
lin_fp = sum(m.weight.numel() * 4 + m.bias.numel() * 4 for m in base.modules() if type(m).__name__ == "Conv1D")
for name, bits, sym, pc in configs:
    m = copy.deepcopy(base)
    layers = quantize_model(m, bits, sym, pc)
    ppl = perplexity(m)
    qb = model_bytes_quant(m, layers)
    lin_q = sum(q.storage_bytes() for _, q in layers)
    row = dict(name=name, ppl=ppl, dppl=ppl - fp_ppl, MB=qb / MB, linear_MB=lin_q / MB)
    R["weight_only"].append(row)
    print(f"{name:<22} PPL={ppl:9.3f} (Δ{ppl - fp_ppl:+8.3f})  model={qb / MB:6.1f} MB  "
          f"linear layers {lin_fp / MB:.1f} -> {lin_q / MB:.1f} MB")
    del m

# latency toàn model
m = copy.deepcopy(base); layers = quantize_model(m, 8, True, True)
for _, q in layers: q.on_the_fly = True
lat_w8 = latency(m)
set_act_mode(layers, "dynamic")
lat_w8a8 = latency(m)
R["model_latency_ms"] = {"fp32": fp_lat, "W8 dequant-on-the-fly": lat_w8, "W8A8 dynamic (simulated)": lat_w8a8}
print(f"\nLatency (batch1, seq128): FP32={fp_lat:.1f} ms | W8 dequant-on-the-fly={lat_w8:.1f} ms | "
      f"W8A8 dynamic (sim)={lat_w8a8:.1f} ms")
del m

# ================================================================== 3. W8A8 + PTQ
print("=" * 70, "\n3) W8A8: dynamic vs static PTQ (calibration trên", args.calib, "samples)\n")
R["w8a8"] = []


def run_w8a8(label, setup):
    m = copy.deepcopy(base); layers = quantize_model(m, 8, True, True)
    setup(m, layers)
    ppl = perplexity(m)
    R["w8a8"].append(dict(name=label, ppl=ppl, dppl=ppl - fp_ppl))
    print(f"{label:<44} PPL={ppl:9.3f} (Δ{ppl - fp_ppl:+8.3f})")
    return m, layers


run_w8a8("dynamic, act asym per-tensor", lambda m, L: set_act_mode(L, "dynamic", False))
run_w8a8("dynamic, act sym per-tensor", lambda m, L: set_act_mode(L, "dynamic", True))


def calibrate(m, layers):
    for _, q in layers: q.start_calibration()
    for t in calib_texts:
        x = tok(t, return_tensors="pt", truncation=True, max_length=args.calib_len).input_ids
        m(x)


calib_model = copy.deepcopy(base); calib_layers = quantize_model(calib_model, 8, True, True)
t0 = time.time(); calibrate(calib_model, calib_layers)
print(f"(calibration {args.calib} samples: {time.time() - t0:.1f}s)")
for method, pct, asym in [("minmax", None, True), ("minmax", None, False),
                          ("percentile", 99.99, True), ("percentile", 99.9, True)]:
    for _, q in calib_layers:
        q.finish_calibration(method, pct or 99.99, act_symmetric=not asym)
    label = f"static PTQ, {method}{'' if pct is None else f' {pct}%'}, act {'asym' if asym else 'sym'}"
    ppl = perplexity(calib_model)
    R["w8a8"].append(dict(name=label, ppl=ppl, dppl=ppl - fp_ppl))
    print(f"{label:<44} PPL={ppl:9.3f} (Δ{ppl - fp_ppl:+8.3f})")

# layer có activation range lớn nhất
ranges = sorted(((n, q.observer.min, q.observer.max) for n, q in calib_layers), key=lambda r: r[2] - r[1], reverse=True)
R["widest_act_ranges"] = [dict(layer=n, min=lo, max=hi) for n, lo, hi in ranges[:5]]
print("\nTop-5 layer có activation range lớn nhất (outlier):")
for n, lo, hi in ranges[:5]:
    print(f"  {n:<32} [{lo:9.2f}, {hi:9.2f}]")

with open(os.path.join(os.path.dirname(__file__), "results.json"), "w", encoding="utf-8") as f:
    json.dump(R, f, indent=2, ensure_ascii=False)
print("\nĐã lưu results.json")
