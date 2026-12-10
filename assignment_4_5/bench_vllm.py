"""Benchmark offline với vLLM (LLM API). Mỗi lần chạy = 1 cấu hình (attention backend / spec decoding / prefix caching).

Ví dụ:
    python bench_vllm.py --name baseline
    python bench_vllm.py --name fa --attn-backend FLASH_ATTN
    python bench_vllm.py --name flashinfer --attn-backend FLASHINFER
    python bench_vllm.py --name spec_ngram --spec ngram --workload code_edit
    python bench_vllm.py --name spec_draft --spec draft --draft-model Qwen/Qwen2.5-0.5B-Instruct
    python bench_vllm.py --name prefix_on --workload shared_prefix --prefix-caching on

Đo cho từng batch size: tổng thời gian, output tokens/s, latency trung bình mỗi batch, tokens/s mỗi request.
Với spec decoding: in thêm acceptance rate nếu bản vLLM hỗ trợ llm.get_metrics().
Kết quả: results/<name>.json
"""
import argparse
import json
import os
import platform
import time


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--dtype", default="auto")
    ap.add_argument("--max-model-len", type=int, default=4096)
    ap.add_argument("--gpu-mem-util", type=float, default=0.85)
    ap.add_argument("--num-gpu-blocks", type=int, default=None,
                    help="giới hạn số KV block (num_gpu_blocks_override) để thấy ảnh hưởng dung lượng KV cache")
    ap.add_argument("--enforce-eager", action="store_true", help="tắt CUDA graph")
    # kỹ thuật
    ap.add_argument("--attn-backend", default=None,
                    help="FLASH_ATTN | FLASHINFER | TRITON_ATTN | FLEX_ATTENTION | XFORMERS (bản cũ) ...")
    ap.add_argument("--prefix-caching", choices=["on", "off"], default="off")
    ap.add_argument("--spec", choices=["none", "ngram", "draft", "eagle"], default="none")
    ap.add_argument("--draft-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--num-spec-tokens", type=int, default=5)
    ap.add_argument("--ngram-max", type=int, default=4)
    ap.add_argument("--ngram-min", type=int, default=1)
    # workload
    ap.add_argument("--workload", default="mixed", choices=["chat", "code_edit", "shared_prefix", "mixed"])
    ap.add_argument("--num-prompts", type=int, default=64)
    ap.add_argument("--batch-sizes", default="1,8,32")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--ignore-eos", action="store_true", help="luôn sinh đủ max_tokens (so sánh ổn định hơn)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out-dir", default="results")
    return ap.parse_args()


def build_spec_config(args):
    if args.spec == "none":
        return None
    if args.spec == "ngram":
        # prompt lookup: lấy n-gram khớp trong chính prompt làm draft -> không cần model phụ
        return {"method": "ngram", "num_speculative_tokens": args.num_spec_tokens,
                "prompt_lookup_max": args.ngram_max, "prompt_lookup_min": args.ngram_min}
    if args.spec == "draft":
        # model nhỏ cùng tokenizer làm draft
        return {"method": "draft_model", "model": args.draft_model, "num_speculative_tokens": args.num_spec_tokens}
    if args.spec == "eagle":
        # cần EAGLE head huấn luyện cho đúng target model, vd yuhuili/EAGLE-LLaMA3.1-Instruct-8B
        return {"method": "eagle", "model": args.draft_model, "num_speculative_tokens": args.num_spec_tokens}
    raise ValueError(args.spec)


def read_spec_metrics(llm):
    """vLLM >= 0.10 (V1): llm.get_metrics() trả các counter spec decode. Bản cũ hơn -> None."""
    try:
        metrics = llm.get_metrics()
    except Exception:
        return None
    vals = {}
    for m in metrics:
        if m.name.startswith("vllm:spec_decode") and hasattr(m, "value"):
            vals[m.name] = vals.get(m.name, 0) + m.value
    if not vals:
        return None
    drafted = vals.get("vllm:spec_decode_num_draft_tokens", 0)
    accepted = vals.get("vllm:spec_decode_num_accepted_tokens", 0)
    drafts = vals.get("vllm:spec_decode_num_drafts", 0)
    out = dict(vals)
    if drafted:
        out["acceptance_rate"] = accepted / drafted
    if drafts:
        out["mean_accepted_length"] = 1 + accepted / drafts  # token / bước verify (gồm token "bonus")
    return out


def main():
    args = parse_args()
    import torch
    import vllm
    from vllm import LLM, SamplingParams

    from prompts import build_workload, to_chat_text

    llm_kwargs = dict(model=args.model, dtype=args.dtype, max_model_len=args.max_model_len,
                      gpu_memory_utilization=args.gpu_mem_util, enforce_eager=args.enforce_eager,
                      enable_prefix_caching=(args.prefix_caching == "on"), seed=0,
                      disable_log_stats=False)  # bật stats cho mọi cấu hình (cần để đọc metrics spec decode)
    if args.attn_backend:
        # vLLM bản mới (đã kiểm tra 0.35) bỏ biến môi trường VLLM_ATTENTION_BACKEND, chọn backend qua engine arg attention_backend
        llm_kwargs["attention_backend"] = args.attn_backend
    if args.num_gpu_blocks:
        llm_kwargs["num_gpu_blocks_override"] = args.num_gpu_blocks
    spec_cfg = build_spec_config(args)
    if spec_cfg:
        llm_kwargs["speculative_config"] = spec_cfg

    print("LLM kwargs:", json.dumps(llm_kwargs, indent=2))
    t_load = time.perf_counter()
    llm = LLM(**llm_kwargs)
    load_time = time.perf_counter() - t_load

    tok = llm.get_tokenizer()
    workload = build_workload(args.workload, args.num_prompts)
    prompts = [to_chat_text(tok, s, u) for s, u in workload]
    prompt_tokens = [len(tok(p).input_ids) for p in prompts]
    sp = SamplingParams(temperature=args.temperature, max_tokens=args.max_tokens, ignore_eos=args.ignore_eos, seed=0)

    # warmup (compile / CUDA graph capture / autotune)
    llm.generate(prompts[:4], sp, use_tqdm=False)

    results = []
    sample_outputs = None
    for bs in [int(b) for b in args.batch_sizes.split(",")]:
        batch_lat, n_out = [], 0
        outs_all = []
        t0 = time.perf_counter()
        for i in range(0, len(prompts), bs):
            chunk = prompts[i:i + bs]
            tb = time.perf_counter()
            outs = llm.generate(chunk, sp, use_tqdm=False)
            batch_lat.append(time.perf_counter() - tb)
            outs_all.extend(outs)
            n_out += sum(len(o.outputs[0].token_ids) for o in outs)
        total = time.perf_counter() - t0
        n_batches = len(batch_lat)
        rec = {
            "batch_size": bs,
            "num_prompts": len(prompts),
            "total_time_s": total,
            "output_tokens": n_out,
            "output_tok_per_s": n_out / total,
            "mean_batch_latency_s": sum(batch_lat) / n_batches,
            # tốc độ sinh trung bình mà 1 request "cảm nhận" (gồm cả prefill)
            "per_request_tok_per_s": (n_out / len(prompts)) / (sum(batch_lat) / n_batches),
        }
        results.append(rec)
        print(f"[{args.name}] bs={bs:3d}: {rec['output_tok_per_s']:8.1f} tok/s tổng | "
              f"{rec['per_request_tok_per_s']:6.1f} tok/s/request | batch latency {rec['mean_batch_latency_s']:.2f}s")
        if sample_outputs is None:
            sample_outputs = [o.outputs[0].text for o in outs_all[:4]]

    spec_metrics = read_spec_metrics(llm) if spec_cfg else None
    if spec_metrics:
        print("Spec decode metrics:", json.dumps(spec_metrics, indent=2))

    os.makedirs(args.out_dir, exist_ok=True)
    out = {
        "name": args.name, "args": vars(args), "llm_kwargs": {k: v for k, v in llm_kwargs.items()},
        "attention_backend": args.attn_backend or "auto",
        "vllm_version": vllm.__version__, "torch_version": torch.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "host": platform.node(), "load_time_s": load_time,
        "mean_prompt_tokens": sum(prompt_tokens) / len(prompt_tokens),
        "results": results, "spec_metrics": spec_metrics,
        "sample_outputs": sample_outputs,  # greedy: spec decoding phải ra giống hệt baseline
    }
    path = os.path.join(args.out_dir, f"{args.name}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print("Saved", path)


if __name__ == "__main__":
    main()
