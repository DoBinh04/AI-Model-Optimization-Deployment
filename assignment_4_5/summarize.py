"""Tổng hợp results/*.json -> results/summary.md + results/summary.png

    python summarize.py
"""
import glob
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

GROUPS = [
    ("1. KV cache (HF, bs=1)", ["hf_nocache", "hf_cache"]),
    ("2. Attention (HF, bs=1)", ["hf_eager", "hf_cache", "hf_fa2"]),
    ("2. Attention backend (vLLM)", ["vllm_triton", "vllm_flashinfer", "vllm_flash_attn"]),
    ("3. Prefix caching (vLLM, shared system prompt)", ["vllm_prefix_off", "vllm_prefix_on"]),
    ("3. Dung lượng KV cache (vLLM, bs=32)", ["vllm_kv_large", "vllm_kv_small", "vllm_kv_small_128blk"]),
    ("4. Spec decoding — chat", ["vllm_nospec_chat", "vllm_spec_ngram_chat", "vllm_spec_draft_chat"]),
    ("4. Spec decoding — code_edit", ["vllm_nospec_code_edit", "vllm_spec_ngram_code_edit",
                                      "vllm_spec_draft_code_edit"]),
    ("4. Spec decoding (HF assisted, bs=1)", ["hf_cache", "hf_assisted"]),
]


def load_all(d="results"):
    out = {}
    for p in glob.glob(os.path.join(d, "*.json")):
        if os.path.basename(p) == "summary.json":
            continue
        with open(p, encoding="utf-8") as f:
            r = json.load(f)
        if "name" in r:  # bỏ qua file không phải output benchmark (vd kv_scaling.json)
            out[r["name"]] = r
    return out


def main():
    runs = load_all()
    if not runs:
        print("Chưa có kết quả trong results/")
        return
    lines = ["# Kết quả benchmark\n"]
    any_run = next(iter(runs.values()))
    lines.append(f"GPU: {any_run.get('gpu')} | vLLM: {any_run.get('vllm_version', '-')}\n")

    plot_groups = []
    for title, names in GROUPS:
        present = [n for n in names if n in runs]
        if not present:
            continue
        lines.append(f"\n## {title}\n")
        lines.append("| Config | Batch | Output tok/s | tok/s / request | Speedup vs đầu nhóm | Ghi chú |")
        lines.append("|---|---|---|---|---|---|")
        base = {r["batch_size"]: r for r in runs[present[0]]["results"]}
        bars = []
        for n in present:
            for r in runs[n]["results"]:
                b = base.get(r["batch_size"])
                sp = r["output_tok_per_s"] / b["output_tok_per_s"] if b else float("nan")
                note = []
                sm = runs[n].get("spec_metrics")
                if sm and "acceptance_rate" in sm:
                    note.append(f"accept {100 * sm['acceptance_rate']:.0f}%")
                if sm and "mean_accepted_length" in sm:
                    note.append(f"{sm['mean_accepted_length']:.2f} tok/step")
                if "mean_ttft_ms" in r:
                    note.append(f"TTFT {r['mean_ttft_ms']:.0f}ms")
                lines.append(f"| {n} | {r['batch_size']} | {r['output_tok_per_s']:.1f} | "
                             f"{r.get('per_request_tok_per_s', float('nan')):.1f} | x{sp:.2f} | {', '.join(note)} |")
                bars.append((f"{n}\nbs={r['batch_size']}", r["output_tok_per_s"]))
        plot_groups.append((title, bars))

    # các run serving (bench_serving.py)
    serving = [r for r in runs.values() if r.get("kind") == "serving"]
    if serving:
        lines.append("\n## Online serving (bench_serving.py)\n")
        lines.append("| Server config | Concurrency | tok/s | TTFT p50 (ms) | TPOT p50 (ms) | E2E mean (s) |")
        lines.append("|---|---|---|---|---|---|")
        for r in sorted(serving, key=lambda x: x["name"]):
            for lv in r["results"]:
                lines.append(f"| {r['name']} | {lv['concurrency']} | {lv['output_tok_per_s']:.1f} | "
                             f"{lv['ttft_ms_p50']:.0f} | {lv['tpot_ms_p50']:.1f} | {lv['e2e_s_mean']:.2f} |")

    md = "\n".join(lines)
    with open("results/summary.md", "w", encoding="utf-8") as f:
        f.write(md)
    print(md)

    if plot_groups:
        fig, axes = plt.subplots(len(plot_groups), 1, figsize=(11, 3.2 * len(plot_groups)))
        axes = axes if len(plot_groups) > 1 else [axes]
        for ax, (title, bars) in zip(axes, plot_groups):
            b = ax.barh([x for x, _ in bars], [y for _, y in bars], color="#4c72b0")
            ax.bar_label(b, fmt="%.0f", fontsize=8)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("Output tokens/s")
            ax.tick_params(axis="y", labelsize=7)
            ax.invert_yaxis()
        fig.tight_layout()
        fig.savefig("results/summary.png", dpi=120)
        print("\nSaved results/summary.md, results/summary.png")


if __name__ == "__main__":
    main()
