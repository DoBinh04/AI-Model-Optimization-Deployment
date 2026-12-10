"""Client benchmark cho server vLLM đang chạy (serve.sh). Gửi request song song qua streaming API,
đo TTFT (time to first token), TPOT (time per output token), end-to-end latency và throughput.

    python bench_serving.py --name srv_baseline --concurrency 1,8,32 --num-requests 64
"""
import argparse
import asyncio
import json
import os
import time

import aiohttp
import numpy as np

from prompts import build_workload


async def one_request(session, url, system, user, max_tokens, ignore_eos):
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    payload = {"model": "llm", "messages": msgs, "max_tokens": max_tokens, "temperature": 0.0, "stream": True,
               "stream_options": {"include_usage": True}, "ignore_eos": ignore_eos}
    t0 = time.perf_counter()
    ttft, token_times, n_tokens = None, [], 0
    async with session.post(url, json=payload) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            if chunk.get("usage"):
                n_tokens = chunk["usage"]["completion_tokens"]
            if chunk.get("choices") and chunk["choices"][0]["delta"].get("content"):
                now = time.perf_counter()
                if ttft is None:
                    ttft = now - t0
                token_times.append(now)
    e2e = time.perf_counter() - t0
    n_tokens = n_tokens or len(token_times)
    tpot = (e2e - ttft) / max(n_tokens - 1, 1) if ttft is not None else None
    # inter-chunk latency (spec decoding trả nhiều token / chunk -> ITL có dạng "nhảy bậc")
    itl = list(np.diff(token_times)) if len(token_times) > 1 else []
    return {"ttft": ttft, "tpot": tpot, "e2e": e2e, "tokens": n_tokens, "itl": itl}


async def run_level(url, workload, concurrency, max_tokens, ignore_eos):
    sem = asyncio.Semaphore(concurrency)
    timeout = aiohttp.ClientTimeout(total=3600)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        async def guarded(s, u):
            async with sem:
                return await one_request(session, url, s, u, max_tokens, ignore_eos)

        t0 = time.perf_counter()
        res = await asyncio.gather(*[guarded(s, u) for s, u in workload])
        wall = time.perf_counter() - t0
    ttft = np.array([r["ttft"] for r in res if r["ttft"] is not None])
    tpot = np.array([r["tpot"] for r in res if r["tpot"] is not None])
    itl = np.array([x for r in res for x in r["itl"]]) if any(r["itl"] for r in res) else np.array([0.0])
    toks = sum(r["tokens"] for r in res)
    return {
        "concurrency": concurrency, "num_requests": len(res), "wall_time_s": wall,
        "output_tokens": toks, "output_tok_per_s": toks / wall, "requests_per_s": len(res) / wall,
        "ttft_ms_mean": 1000 * ttft.mean(), "ttft_ms_p50": 1000 * np.percentile(ttft, 50),
        "ttft_ms_p99": 1000 * np.percentile(ttft, 99),
        "tpot_ms_mean": 1000 * tpot.mean(), "tpot_ms_p50": 1000 * np.percentile(tpot, 50),
        "tpot_ms_p99": 1000 * np.percentile(tpot, 99),
        "itl_ms_p50": 1000 * np.percentile(itl, 50),
        "e2e_s_mean": float(np.mean([r["e2e"] for r in res])),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--host", default="http://localhost:8000")
    ap.add_argument("--workload", default="mixed", choices=["chat", "code_edit", "shared_prefix", "mixed"])
    ap.add_argument("--num-requests", type=int, default=64)
    ap.add_argument("--concurrency", default="1,8,32")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--ignore-eos", action="store_true")
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()

    url = f"{args.host}/v1/chat/completions"
    workload = build_workload(args.workload, args.num_requests)
    asyncio.run(run_level(url, workload[:2], 1, 16, False))  # warmup
    levels = []
    for c in [int(x) for x in args.concurrency.split(",")]:
        r = asyncio.run(run_level(url, workload, c, args.max_tokens, args.ignore_eos))
        levels.append(r)
        print(f"[{args.name}] concurrency={c:3d}: {r['output_tok_per_s']:8.1f} tok/s | "
              f"TTFT p50 {r['ttft_ms_p50']:.0f} ms | TPOT p50 {r['tpot_ms_p50']:.1f} ms | e2e {r['e2e_s_mean']:.2f}s")
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"{args.name}.json"), "w") as f:
        json.dump({"name": args.name, "kind": "serving", "args": vars(args), "results": levels}, f, indent=2,
                  default=float)


if __name__ == "__main__":
    main()
