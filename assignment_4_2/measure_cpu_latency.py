"""Đo lại CPU inference time từ các checkpoint (train/fine-tune trên GPU, đo latency trên máy CPU local).

    python measure_cpu_latency.py --baseline checkpoints/baseline.pt --pattern "checkpoints/pruned_additive_r*.pt"

Với mỗi checkpoint: sparsity thực tế, latency dense (kernel MKL/oneDNN) và sparse CSR (mặc định batch 1). Chạy khi máy rảnh.
Kết quả: results/cpu_latency_local.json
"""
import argparse
import glob
import platform
import re
import sys

import torch
import torch.nn as nn

from common import build_model, measure_cpu_latency, save_json
from sparse_inference import check_equivalence, to_sparse_model


def load_state(path):
    state = torch.load(path, map_location="cpu")
    m = build_model()
    m.load_state_dict(state["model"] if "model" in state else state)
    return m.eval()


def sparsity(model):
    ws = [m.weight for m in model.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    z = sum(int((w == 0).sum()) for w in ws)
    n = sum(w.numel() for w in ws)
    return 100.0 * z / n


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="checkpoints/baseline.pt")
    ap.add_argument("--pattern", default="checkpoints/pruned_additive_r*.pt")
    ap.add_argument("--batch-sizes", default="1", help="vd 1,64 — CSR ở bs=64 rất chậm (~12-16s/forward)")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--out", default="results/cpu_latency_local.json")
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)

    paths = [args.baseline] + sorted(glob.glob(args.pattern),
                                     key=lambda p: int(re.search(r"r(\d+)", p).group(1)))
    rows = []
    for p in paths:
        m = load_state(p)
        sp_model = to_sparse_model(m)
        row = {"checkpoint": p, "sparsity": sparsity(m), "max_abs_err_csr": check_equivalence(m, sp_model)}
        for bs in [int(b) for b in args.batch_sizes.split(",")]:
            row[f"dense_bs{bs}"] = measure_cpu_latency(m, batch_size=bs, n_iters=args.iters)
            row[f"csr_bs{bs}"] = measure_cpu_latency(sp_model, batch_size=bs, n_iters=args.iters)
        rows.append(row)
        print(f"{p}: sparsity {row['sparsity']:.2f}% | " + " | ".join(
            f"bs{bs} dense {row[f'dense_bs{bs}']['mean_ms']:.2f}ms csr {row[f'csr_bs{bs}']['mean_ms']:.2f}ms"
            for bs in [int(b) for b in args.batch_sizes.split(",")]))

    env = {"cpu": platform.processor(), "threads": torch.get_num_threads(), "torch": torch.__version__}
    save_json({"env": env, "rows": rows}, args.out)
    bss = [int(b) for b in args.batch_sizes.split(",")]
    print("\n| Sparsity (%) | " + " | ".join(f"Dense bs={b} (ms) | CSR bs={b} (ms)" for b in bss) + " |")
    print("|---" * (1 + 2 * len(bss)) + "|")
    for r in rows:
        print(f"| {r['sparsity']:.1f} | " + " | ".join(
            f"{r[f'dense_bs{b}']['mean_ms']:.2f} | {r[f'csr_bs{b}']['mean_ms']:.2f}" for b in bss) + " |")
    print("Saved", args.out)


if __name__ == "__main__":
    main()
