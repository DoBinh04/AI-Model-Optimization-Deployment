"""KV cache: thời gian sinh mỗi token theo độ dài context, có và không có KV cache (HF transformers, batch 1).

    python bench_kv_scaling.py --contexts 256,1024,2048,3072 --new-tokens 64

Không có cache: mỗi bước decode phải chạy lại forward trên TOÀN BỘ context -> chi phí mỗi token tăng tuyến tính theo
độ dài (tổng O(n²)). Có cache: mỗi bước chỉ forward 1 token mới và đọc K/V đã lưu -> gần như không đổi.
Kết quả: results/kv_scaling.json + results/kv_scaling.png
"""
import argparse
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--contexts", default="256,1024,2048,3072")
    ap.add_argument("--new-tokens", type=int, default=64)
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 attn_implementation=args.attn).cuda().eval()
    text = open(__file__, encoding="utf-8").read() * 50  # văn bản đủ dài để cắt ra context
    base_ids = tok(text, return_tensors="pt").input_ids[0]

    def run(ctx, use_cache):
        ids = base_ids[:ctx].unsqueeze(0).cuda()
        kw = dict(max_new_tokens=args.new_tokens, min_new_tokens=args.new_tokens, do_sample=False,
                  use_cache=use_cache, pad_token_id=tok.eos_token_id)
        with torch.inference_mode():
            model.generate(ids, **{**kw, "max_new_tokens": 2, "min_new_tokens": 2})  # warmup
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            out = model.generate(ids, **kw)
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        n = out.shape[1] - ctx
        return {"context": ctx, "use_cache": use_cache, "new_tokens": n, "time_s": dt,
                "ms_per_token": 1000 * dt / n, "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
                "text_head": tok.decode(out[0, ctx:ctx + 12])}

    rows = []
    for ctx in [int(c) for c in args.contexts.split(",")]:
        for use_cache in (True, False):
            r = run(ctx, use_cache)
            rows.append(r)
            print(f"context {ctx:5d} | cache={str(use_cache):5s} | {r['ms_per_token']:7.1f} ms/token | "
                  f"peak {r['peak_mem_gb']:.2f} GB | {r['text_head']!r}", flush=True)
        a, b = rows[-2], rows[-1]
        print(f"   -> không cache chậm hơn x{b['ms_per_token'] / a['ms_per_token']:.2f}; "
              f"output giống nhau: {a['text_head'] == b['text_head']}", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "kv_scaling.json"), "w") as f:
        json.dump({"model": args.model, "gpu": torch.cuda.get_device_name(0), "rows": rows}, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for uc, label in ((True, "Có KV cache"), (False, "Không KV cache")):
        rr = [r for r in rows if r["use_cache"] == uc]
        ax.plot([r["context"] for r in rr], [r["ms_per_token"] for r in rr], "o-", label=label)
    ax.set_xlabel("Độ dài context (token)")
    ax.set_ylabel("ms / token sinh ra")
    ax.set_title(f"KV cache — {args.model.split('/')[-1]}, batch 1")
    ax.grid(alpha=.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(args.out_dir, "kv_scaling.png"), dpi=130)
    print("Saved results/kv_scaling.json, results/kv_scaling.png")


if __name__ == "__main__":
    main()
