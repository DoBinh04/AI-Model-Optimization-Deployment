"""Mô phỏng & đo: PagedAttention-style KVCacheManager vs naive pre-allocation.

    python simulate.py                       # mặc định: 10 request, len 100-2000, Llama-2-7B, ngân sách KV 8 GiB
    python simulate.py --model llama3-8b --budget-gib 16 --block-size 32

Thí nghiệm:
  1. 10 request chạy đồng thời (prefill + decode từng token tới khi xong): memory cấp phát & utilization theo thời gian.
     Đồng thời ghi K/V ngẫu nhiên vào numpy pool và kiểm tra gather_kv trả đúng dữ liệu (đúng đắn của block table).
  2. Cùng một GPU memory budget: bao nhiêu request vừa (naive vs paged), lặp nhiều lần lấy trung bình.
  3. Serving động (bonus): hàng đợi N request, scheduler FCFS + preemption -> batch size trung bình, số step.
  4. Chia sẻ block (bonus): parallel sampling (fork + copy-on-write) và prefix caching (system prompt chung).
"""
import argparse
import json
import os
from collections import deque
from dataclasses import dataclass

import numpy as np

from kv_cache_manager import LLAMA2_7B, LLAMA3_8B, TINY, KVCacheManager
from naive_cache import NaiveKVCache

GiB = 1024 ** 3
MODELS = {"llama2-7b": LLAMA2_7B, "llama3-8b": LLAMA3_8B}


@dataclass
class Request:
    rid: int
    prompt_len: int
    output_len: int
    generated: int = 0

    @property
    def total(self):
        return self.prompt_len + self.output_len


def make_requests(n, rng, min_len=100, max_len=2000, prompt_frac=(0.2, 0.8), start_id=0):
    """Tổng độ dài ~ U[min_len, max_len]; prompt chiếm 20-80% (phần còn lại là output sinh ra)."""
    reqs = []
    for i in range(n):
        total = int(rng.integers(min_len, max_len + 1))
        p = int(np.clip(round(total * rng.uniform(*prompt_frac)), 1, total - 1))
        reqs.append(Request(start_id + i, p, total - p))
    return reqs


# ============================================================================ 1. concurrent requests
def exp_concurrent(reqs, block_size, max_seq_len, account, verify=True, seed=0):
    total_slots = len(reqs) * max_seq_len   # ngân sách vừa đủ để naive giữ cả N request -> so sánh cùng budget
    paged = KVCacheManager(total_slots // block_size, block_size, TINY, account, materialize=verify)
    naive = NaiveKVCache(total_slots, max_seq_len, TINY, account)
    rng = np.random.default_rng(seed)
    shape = (TINY.num_layers, TINY.num_kv_heads, TINY.head_dim)
    ref = {}

    for r in reqs:
        paged.allocate(r.rid, r.prompt_len)
        naive.allocate(r.rid, r.prompt_len)
        if verify:
            K = rng.standard_normal((r.prompt_len, *shape)).astype(np.float16)
            V = rng.standard_normal((r.prompt_len, *shape)).astype(np.float16)
            paged.write_prompt_kv(r.rid, K, V)
            ref[r.rid] = ([K], [V])

    timeline = []

    def record(step):
        p, n = paged.usage(), naive.usage()
        timeline.append({"step": step, "active": p["num_seqs"],
                         "tokens": p["filled_slots"],
                         "paged_bytes": p["allocated_bytes"], "naive_bytes": n["allocated_bytes"],
                         "paged_util": p["utilization"], "naive_util": n["utilization"]})

    record(0)
    active = {r.rid: r for r in reqs}
    step, verified = 0, 0
    while active:
        step += 1
        for rid, r in active.items():
            b, off = paged.append_slot(rid)
            naive.append_slot(rid)
            if verify:
                k = rng.standard_normal(shape).astype(np.float16)
                v = rng.standard_normal(shape).astype(np.float16)
                paged.write_kv(rid, paged.num_tokens(rid) - 1, k, v)
                ref[rid][0].append(k[None])
                ref[rid][1].append(v[None])
            r.generated += 1
        record(step)
        for rid in [rid for rid, r in active.items() if r.generated == r.output_len]:
            if verify:
                K, V = paged.gather_kv(rid)
                assert np.array_equal(K, np.concatenate(ref[rid][0])), f"KV sai ở seq {rid}"
                assert np.array_equal(V, np.concatenate(ref[rid][1])), f"KV sai ở seq {rid}"
                verified += 1
            paged.free(rid)
            naive.free(rid)
            del active[rid]
        if step % 100 == 0:
            paged.check_invariants()
    paged.check_invariants()
    assert paged.num_free_blocks == paged.num_blocks, "rò rỉ block sau khi free hết"

    w = np.array([t["tokens"] for t in timeline], dtype=float)
    pb = np.array([t["paged_bytes"] for t in timeline], dtype=float)
    nb = np.array([t["naive_bytes"] for t in timeline], dtype=float)
    tok_bytes = w * account.bytes_per_token
    summary = {
        "num_requests": len(reqs), "budget_bytes": total_slots * account.bytes_per_token,
        "steps": step, "verified_sequences": verified,
        "peak_paged_bytes": float(pb.max()), "peak_naive_bytes": float(nb.max()),
        "peak_used_kv_bytes": float(tok_bytes.max()),
        # utilization trung bình theo thời gian = tổng byte thực dùng / tổng byte đã cấp phát
        "avg_util_paged": float(tok_bytes.sum() / pb.sum()),
        "avg_util_naive": float(tok_bytes.sum() / nb.sum()),
        "paged_waste_bound_bytes": len(reqs) * (block_size - 1) * account.bytes_per_token,
    }
    return summary, timeline


# ============================================================================ 2. capacity
def exp_capacity(budget_gib, account, block_size, max_seq_len, trials, rng, min_len, max_len):
    slots = int(budget_gib * GiB // account.bytes_per_token)
    naive_fit = slots // max_seq_len
    paged_fits, exact_fits = [], []
    for _ in range(trials):
        mgr = KVCacheManager(slots // block_size, block_size, materialize=False)
        n_paged, n_exact, used_exact = 0, 0, 0
        paged_done = exact_done = False
        while not (paged_done and exact_done):
            r = make_requests(1, rng, min_len, max_len)[0]
            # paged: đặt đủ block cho độ dài cuối (worst-case: mọi request cùng lúc đạt độ dài tối đa)
            if not paged_done:
                if mgr.can_allocate(r.total):
                    mgr.allocate(n_paged, r.total)
                    n_paged += 1
                else:
                    paged_done = True
            # exact: cận trên lý thuyết, cấp đúng từng token (không làm tròn lên block)
            if not exact_done:
                if used_exact + r.total <= slots:
                    used_exact += r.total
                    n_exact += 1
                else:
                    exact_done = True
        paged_fits.append(n_paged)
        exact_fits.append(n_exact)
    pf = np.array(paged_fits)
    return {
        "budget_gib": budget_gib, "slots": slots, "bytes_per_token": account.bytes_per_token,
        "naive_fit": naive_fit,
        "paged_fit_mean": float(pf.mean()), "paged_fit_std": float(pf.std()),
        "paged_fit_min": int(pf.min()), "paged_fit_max": int(pf.max()),
        "exact_fit_mean": float(np.mean(exact_fits)),
        "gain_x": float(pf.mean() / naive_fit) if naive_fit else float("inf"),
        "paged_fit_hist": paged_fits,
    }


# ============================================================================ 3. dynamic serving
def simulate_serving(system, reqs, budget_slots, block_size, max_seq_len, watermark=0.01):
    if system == "paged":
        cache = KVCacheManager(budget_slots // block_size, block_size, materialize=False)
        wm = int(watermark * cache.num_blocks)
        can_admit = lambda ctx: cache.can_allocate(ctx, wm)
    else:
        cache = NaiveKVCache(budget_slots, max_seq_len)
        can_admit = lambda ctx: cache.can_allocate(ctx)

    waiting = deque(Request(r.rid, r.prompt_len, r.output_len) for r in reqs)
    running = []
    steps = preemptions = recomputed = 0
    batch_sizes, utils = [], []
    while waiting or running:
        # admit FCFS (prompt + phần đã sinh trước khi bị preempt -> recompute)
        while waiting and can_admit(waiting[0].prompt_len + waiting[0].generated):
            r = waiting.popleft()
            ctx = r.prompt_len + r.generated
            recomputed += r.generated
            cache.allocate(r.rid, ctx)
            running.append(r)
        if not running:
            raise RuntimeError("request quá lớn so với bộ nhớ")
        # decode 1 token cho mỗi request đang chạy; hết chỗ -> preempt request mới nhất
        for r in list(running):
            if r not in running:
                continue
            while not cache.can_append(r.rid):
                victim = running.pop()
                cache.free(victim.rid)
                waiting.appendleft(victim)
                preemptions += 1
                if victim is r:
                    break
            if r not in running:
                continue
            cache.append_slot(r.rid)
            r.generated += 1
        steps += 1
        batch_sizes.append(len(running))
        utils.append(cache.usage()["filled_slots"] / budget_slots)
        for r in [r for r in running if r.generated == r.output_len]:
            cache.free(r.rid)
            running.remove(r)
    total_out = sum(r.output_len for r in reqs)
    return {"system": system, "steps": steps, "avg_batch": float(np.mean(batch_sizes)),
            "max_batch": int(np.max(batch_sizes)), "preemptions": preemptions,
            "recomputed_tokens": recomputed, "tokens_per_step": total_out / steps,
            "avg_memory_filled_frac": float(np.mean(utils)), "batch_sizes": batch_sizes}


def exp_serving(n_requests, budget_gib, account, block_size, max_seq_len, rng, min_len, max_len):
    reqs = make_requests(n_requests, rng, min_len, max_len)
    slots = int(budget_gib * GiB // account.bytes_per_token)
    out = {s: simulate_serving(s, reqs, slots, block_size, max_seq_len) for s in ("naive", "paged")}
    out["speedup_x"] = out["naive"]["steps"] / out["paged"]["steps"]
    return out


# ============================================================================ 4. sharing
def _peak(mgr_or_cache, fn):
    peak = 0
    for _ in fn():
        peak = max(peak, mgr_or_cache.usage()["allocated_slots"])
    return peak


def exp_sharing(block_size, account, rng, prompt_len=1000, n_samples=4, out_len=300,
                sys_len=512, n_users=10):
    big = 1 << 20
    res = {}

    # (a) parallel sampling: 1 prompt, n_samples output
    def run_parallel(mgr, share):
        if share:
            mgr.allocate(0, prompt_len)
            for i in range(1, n_samples):
                mgr.fork(0, i)
        else:
            for i in range(n_samples):
                mgr.allocate(i, prompt_len)
        yield
        for _ in range(out_len):
            for i in range(n_samples):
                mgr.append_slot(i)
            yield

    m_share = KVCacheManager(big // block_size, block_size, materialize=False)
    m_noshare = KVCacheManager(big // block_size, block_size, materialize=False)
    res["parallel_sampling"] = {
        "setting": f"prompt={prompt_len}, n={n_samples}, output={out_len}",
        "paged_fork_slots": _peak(m_share, lambda: run_parallel(m_share, True)),
        "paged_no_share_slots": _peak(m_noshare, lambda: run_parallel(m_noshare, False)),
        "naive_slots": n_samples * 2048,
        "cow_copies": m_share.counters["cow_copies"],
    }

    # (b) prefix caching: system prompt chung + phần riêng của user
    system_prompt = list(rng.integers(0, 32000, sys_len))
    users = [list(rng.integers(0, 32000, int(rng.integers(100, 501)))) for _ in range(n_users)]

    def run_prefix(mgr):
        for i, u in enumerate(users):
            mgr.allocate(i, token_ids=system_prompt + u)
        yield
        for _ in range(200):
            for i in range(n_users):
                mgr.append_slot(i)
            yield

    m_pc = KVCacheManager(big // block_size, block_size, materialize=False, enable_prefix_caching=True)
    m_nopc = KVCacheManager(big // block_size, block_size, materialize=False, enable_prefix_caching=False)
    res["prefix_caching"] = {
        "setting": f"system prompt={sys_len}, {n_users} users x 100-500 tokens, output=200",
        "with_prefix_cache_slots": _peak(m_pc, lambda: run_prefix(m_pc)),
        "without_prefix_cache_slots": _peak(m_nopc, lambda: run_prefix(m_nopc)),
        "prefix_hit_blocks": m_pc.counters["prefix_hit_blocks"],
        "prefill_tokens_saved": m_pc.counters["prefix_hit_blocks"] * block_size,
    }
    for v in res.values():
        for k in list(v):
            if k.endswith("_slots"):
                v[k.replace("_slots", "_gib")] = v[k] * account.bytes_per_token / GiB
    return res


# ============================================================================ plots
def make_plots(timeline, capacity, serving, sharing, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    steps = [t["step"] for t in timeline]
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    ax[0].plot(steps, [t["naive_bytes"] / GiB for t in timeline], label="Naive pre-allocation")
    ax[0].plot(steps, [t["paged_bytes"] / GiB for t in timeline], label="Paged (block table)")
    ax[0].plot(steps, [t["tokens"] * capacity["bytes_per_token"] / GiB for t in timeline], "k--",
               label="KV thực sự cần")
    ax[0].set_xlabel("Decode step")
    ax[0].set_ylabel("KV memory cấp phát (GiB)")
    ax[0].set_title("10 request đồng thời")
    ax[0].legend()
    ax[0].grid(alpha=.3)
    ax[1].plot(steps, [100 * t["naive_util"] for t in timeline], label="Naive")
    ax[1].plot(steps, [100 * t["paged_util"] for t in timeline], label="Paged")
    ax[1].set_xlabel("Decode step")
    ax[1].set_ylabel("Utilization (%) = dùng / cấp phát")
    ax[1].set_ylim(0, 105)
    ax[1].set_title("Memory utilization")
    ax[1].legend()
    ax[1].grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "concurrent_memory.png"), dpi=130)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    labels = ["Naive", "Paged", "Exact (cận trên)"]
    vals = [capacity["naive_fit"], capacity["paged_fit_mean"], capacity["exact_fit_mean"]]
    bars = ax[0].bar(labels, vals, color=["#c44e52", "#4c72b0", "#999999"])
    ax[0].bar_label(bars, fmt="%.1f")
    ax[0].set_ylabel("Số request vừa bộ nhớ")
    ax[0].set_title(f"Cùng {capacity['budget_gib']} GiB KV cache")
    ax[1].plot(serving["naive"]["batch_sizes"], label=f"Naive ({serving['naive']['steps']} steps)")
    ax[1].plot(serving["paged"]["batch_sizes"], label=f"Paged ({serving['paged']['steps']} steps)")
    ax[1].set_xlabel("Step")
    ax[1].set_ylabel("Số request đang chạy (batch)")
    ax[1].set_title("Serving động")
    ax[1].legend()
    ax[1].grid(alpha=.3)
    ps, pc = sharing["parallel_sampling"], sharing["prefix_caching"]
    groups = ["Parallel sampling", "Prefix caching"]
    no_share = [ps["paged_no_share_gib"], pc["without_prefix_cache_gib"]]
    share = [ps["paged_fork_gib"], pc["with_prefix_cache_gib"]]
    x = np.arange(2)
    b1 = ax[2].bar(x - 0.2, no_share, 0.4, label="Paged, không share")
    b2 = ax[2].bar(x + 0.2, share, 0.4, label="Paged, share block")
    ax[2].bar_label(b1, fmt="%.2f")
    ax[2].bar_label(b2, fmt="%.2f")
    ax[2].set_xticks(x, groups)
    ax[2].set_ylabel("Peak KV memory (GiB)")
    ax[2].set_title("Chia sẻ block")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "capacity_serving_sharing.png"), dpi=130)
    print("Saved plots ->", out_dir)


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--num-requests", type=int, default=10)
    ap.add_argument("--min-len", type=int, default=100)
    ap.add_argument("--max-len", type=int, default=2000)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=2048, help="độ dài naive phải pre-allocate cho mỗi request")
    ap.add_argument("--model", choices=list(MODELS), default="llama2-7b", help="dùng để quy đổi bytes/token")
    ap.add_argument("--budget-gib", type=float, default=8.0, help="GPU memory dành cho KV cache")
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--serving-requests", type=int, default=200)
    ap.add_argument("--no-verify", action="store_true", help="không ghi/kiểm tra dữ liệu KV thật")
    ap.add_argument("--no-plot", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    assert args.max_len <= args.max_seq_len

    os.makedirs(args.out_dir, exist_ok=True)
    account = MODELS[args.model]
    rng = np.random.default_rng(args.seed)
    print(f"Model {account.name}: {account.bytes_per_token / 1024:.0f} KiB KV / token | block_size={args.block_size}")

    # 1
    reqs = make_requests(args.num_requests, rng, args.min_len, args.max_len)
    print("\n=== 1. 10 request đồng thời ===")
    print("| rid | prompt | output | total |\n|---|---|---|---|")
    for r in reqs:
        print(f"| {r.rid} | {r.prompt_len} | {r.output_len} | {r.total} |")
    conc, timeline = exp_concurrent(reqs, args.block_size, args.max_seq_len, account, not args.no_verify, args.seed)
    print(f"\nBudget {conc['budget_bytes'] / GiB:.2f} GiB, {conc['steps']} decode steps, "
          f"verified KV của {conc['verified_sequences']} sequence")
    print("| | Naive | Paged |\n|---|---|---|")
    print(f"| Peak memory cấp phát (GiB) | {conc['peak_naive_bytes'] / GiB:.2f} | {conc['peak_paged_bytes'] / GiB:.2f} |")
    print(f"| KV thực cần lúc đỉnh (GiB) | {conc['peak_used_kv_bytes'] / GiB:.2f} | {conc['peak_used_kv_bytes'] / GiB:.2f} |")
    print(f"| Utilization trung bình | {100 * conc['avg_util_naive']:.1f}% | {100 * conc['avg_util_paged']:.1f}% |")

    # 2
    print(f"\n=== 2. Số request vừa {args.budget_gib} GiB ({args.trials} lần thử) ===")
    cap = exp_capacity(args.budget_gib, account, args.block_size, args.max_seq_len, args.trials, rng,
                       args.min_len, args.max_len)
    print(f"Naive: {cap['naive_fit']} | Paged: {cap['paged_fit_mean']:.1f} ± {cap['paged_fit_std']:.1f} "
          f"(min {cap['paged_fit_min']}, max {cap['paged_fit_max']}) | Exact: {cap['exact_fit_mean']:.1f} "
          f"| gain x{cap['gain_x']:.2f}")

    # 3
    print(f"\n=== 3. Serving động: {args.serving_requests} request, {args.budget_gib} GiB ===")
    srv = exp_serving(args.serving_requests, args.budget_gib, account, args.block_size, args.max_seq_len, rng,
                      args.min_len, args.max_len)
    print("| | steps | avg batch | max batch | preemptions | tokens/step |\n|---|---|---|---|---|---|")
    for s in ("naive", "paged"):
        d = srv[s]
        print(f"| {s} | {d['steps']} | {d['avg_batch']:.1f} | {d['max_batch']} | {d['preemptions']} | "
              f"{d['tokens_per_step']:.1f} |")
    print(f"Paged xong sớm hơn x{srv['speedup_x']:.2f} (giả định mỗi decode step tốn thời gian như nhau)")

    # 4
    print("\n=== 4. Chia sẻ block ===")
    sh = exp_sharing(args.block_size, account, rng)
    ps, pc = sh["parallel_sampling"], sh["prefix_caching"]
    print(f"Parallel sampling ({ps['setting']}): naive {ps['naive_gib']:.2f} GiB | paged không share "
          f"{ps['paged_no_share_gib']:.2f} GiB | paged fork+CoW {ps['paged_fork_gib']:.2f} GiB "
          f"({ps['cow_copies']} CoW copies)")
    print(f"Prefix caching ({pc['setting']}): không cache {pc['without_prefix_cache_gib']:.2f} GiB | "
          f"có cache {pc['with_prefix_cache_gib']:.2f} GiB | tiết kiệm prefill {pc['prefill_tokens_saved']} token")

    summary = {"args": vars(args), "concurrent": conc, "capacity": cap,
               "serving": {k: ({kk: vv for kk, vv in v.items() if kk != "batch_sizes"} if isinstance(v, dict) else v)
                           for k, v in srv.items()},
               "sharing": sh}
    with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print("\nSaved", os.path.join(args.out_dir, "summary.json"))
    if not args.no_plot:
        make_plots(timeline, cap, srv, sh, args.out_dir)


if __name__ == "__main__":
    main()
