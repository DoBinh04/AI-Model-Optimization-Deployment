"""Baseline bằng HuggingFace transformers để thấy rõ tác dụng TỪNG kỹ thuật riêng lẻ
(vLLM luôn bật KV cache nên không tắt được để so sánh):

    python bench_hf.py --name hf_nocache   --use-cache 0 --attn sdpa
    python bench_hf.py --name hf_cache     --use-cache 1 --attn sdpa
    python bench_hf.py --name hf_eager     --use-cache 1 --attn eager
    python bench_hf.py --name hf_fa2       --use-cache 1 --attn flash_attention_2      # cần pip install flash-attn
    python bench_hf.py --name hf_assisted  --use-cache 1 --attn sdpa --assistant-model Qwen/Qwen2.5-0.5B-Instruct

- use_cache=0: mỗi token mới phải chạy lại attention trên TOÀN BỘ chuỗi -> O(n^2) theo số token sinh ra.
- attn: eager (matmul + softmax thường) vs sdpa (PyTorch fused, có thể dùng kernel flash) vs flash_attention_2.
- assistant-model: speculative decoding phía HF ("assisted generation"), chỉ batch size 1.
"""
import argparse
import json
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from prompts import build_workload, to_chat_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    # flash_attention_2 cần package flash-attn; "kernels-community/flash-attn2" tải kernel FA2 dựng sẵn từ HF Hub
    # (transformers >= 4.5x, cần pip install kernels) -> không phải compile flash-attn.
    ap.add_argument("--attn", default="sdpa")
    ap.add_argument("--use-cache", type=int, default=1)
    ap.add_argument("--assistant-model", default=None)
    ap.add_argument("--workload", default="mixed")
    ap.add_argument("--num-prompts", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    dev = "cuda"
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, attn_implementation=args.attn).to(dev).eval()
    assistant = None
    if args.assistant_model:
        assistant = AutoModelForCausalLM.from_pretrained(args.assistant_model, dtype=dtype,
                                                         attn_implementation=args.attn).to(dev).eval()

    prompts = [to_chat_text(tok, s, u) for s, u in build_workload(args.workload, args.num_prompts)]
    gen_kwargs = dict(do_sample=False, max_new_tokens=args.max_new_tokens, use_cache=bool(args.use_cache),
                      pad_token_id=tok.eos_token_id)
    if assistant is not None:
        gen_kwargs["assistant_model"] = assistant

    def run(p, **kw):
        ids = tok(p, return_tensors="pt").to(dev)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(**ids, **{**gen_kwargs, **kw})
        torch.cuda.synchronize()
        return time.perf_counter() - t0, out.shape[1] - ids.input_ids.shape[1]

    run(prompts[0], max_new_tokens=16)  # warmup

    per_req, ttfts = [], []
    total_tokens, total_time = 0, 0.0
    for p in prompts:  # batch size 1: phản ánh latency của từng request
        ttft, _ = run(p, max_new_tokens=1)
        dt, n = run(p)
        ttfts.append(ttft)
        per_req.append(n / dt)
        total_tokens += n
        total_time += dt
        print(f"  {n} tokens in {dt:.2f}s -> {n / dt:.1f} tok/s (TTFT ~{ttft * 1000:.0f} ms)")

    res = {"name": args.name, "args": vars(args), "dtype": str(dtype), "gpu": torch.cuda.get_device_name(0),
           "results": [{"batch_size": 1, "output_tokens": total_tokens, "total_time_s": total_time,
                        "output_tok_per_s": total_tokens / total_time,
                        "per_request_tok_per_s": sum(per_req) / len(per_req),
                        "mean_ttft_ms": 1000 * sum(ttfts) / len(ttfts),
                        "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9}]}
    print(f"[{args.name}] {res['results'][0]['output_tok_per_s']:.1f} tok/s | "
          f"peak mem {res['results'][0]['peak_mem_gb']:.2f} GB")
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"{args.name}.json"), "w") as f:
        json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
