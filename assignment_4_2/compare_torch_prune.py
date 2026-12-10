"""So sánh GlobalMagnitudePruner (tự viết) với torch.nn.utils.prune.global_unstructured.

    python compare_torch_prune.py --baseline checkpoints/baseline.pt
    python compare_torch_prune.py --baseline checkpoints/baseline.pt --finetune-epochs 5 --rounds 5   # thêm so sánh có fine-tune

Ba thí nghiệm:
  A. One-shot ở nhiều mức sparsity: mask có giống hệt không? khác ở đâu (tie)? accuracy?
  B. Ngữ nghĩa iterative (không fine-tune): gọi lặp global_unstructured(amount=0.1) KHÔNG cho 10%,20%,30%...
     mà cho 1-0.9^r (amount tính trên phần CÒN LẠI). So với pruner của mình ở 2 mode additive/geometric.
  C. (tuỳ chọn) Iterative + fine-tune với cùng lịch sparsity cho cả hai cách -> so accuracy cuối.
"""
import argparse
import copy
import sys
import time

import torch
import torch.nn as nn
import torch.nn.utils.prune as tprune

from common import evaluate, get_device, get_loaders, load_model, save_json, set_seed, train_one_epoch
from pruner import GlobalMagnitudePruner, sparsity_schedule


# ----------------------------------------------------------------------------- torch.prune helpers
def prunable_modules(model):
    return [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear))]


def torch_global_prune(model, amount):
    params = [(m, "weight") for _, m in prunable_modules(model)]
    tprune.global_unstructured(params, pruning_method=tprune.L1Unstructured, amount=amount)


def torch_masks(model):
    out = {}
    for n, m in prunable_modules(model):
        out[n] = m.weight_mask.bool() if hasattr(m, "weight_mask") else torch.ones_like(m.weight, dtype=torch.bool)
    return out


def global_sparsity(masks):
    tot = sum(v.numel() for v in masks.values())
    return 100.0 * sum(int((~v).sum()) for v in masks.values()) / tot


def compare_masks(ours, theirs, ref_model):
    """Số vị trí khác nhau + bao nhiêu trong số đó là 'tie' (|w| bằng đúng ngưỡng cắt)."""
    weights = {n: m.weight.detach().abs() for n, m in prunable_modules(ref_model)}
    pruned_vals = torch.cat([weights[n][~ours[n]].flatten() for n in ours])
    thr = float(pruned_vals.max()) if pruned_vals.numel() else 0.0
    n_diff, n_tie = 0, 0
    per_layer = {}
    for n in ours:
        d = ours[n] != theirs[n]
        nd = int(d.sum())
        n_diff += nd
        n_tie += int((weights[n][d] == thr).sum())
        per_layer[n] = {"ours": 100 * float((~ours[n]).float().mean()),
                        "torch": 100 * float((~theirs[n]).float().mean()), "diff": nd}
    tot = sum(v.numel() for v in ours.values())
    inter = sum(int(((~ours[n]) & (~theirs[n])).sum()) for n in ours)
    union = sum(int(((~ours[n]) | (~theirs[n])).sum()) for n in ours)
    return {"identical": n_diff == 0, "n_diff": n_diff, "diff_pct": 100 * n_diff / tot,
            "diff_at_threshold_ties": n_tie, "threshold": thr,
            "pruned_set_iou": inter / union if union else 1.0, "per_layer": per_layer}


# ----------------------------------------------------------------------------- experiments
def exp_one_shot(base, test_loader, device, sparsities):
    print("\n=== A. One-shot global pruning ===")
    rows = []
    for s in sparsities:
        m1 = copy.deepcopy(base)
        t0 = time.perf_counter()
        p = GlobalMagnitudePruner(m1, s)
        p.prune()
        t_ours = time.perf_counter() - t0
        ours = dict(p.masks)  # dùng mask thật (không dùng w!=0 để tránh nhầm weight vốn = 0)

        m2 = copy.deepcopy(base)
        t0 = time.perf_counter()
        torch_global_prune(m2, s)
        t_torch = time.perf_counter() - t0
        theirs = torch_masks(m2)

        cmp = compare_masks(ours, theirs, base)
        acc1, acc2 = evaluate(m1, test_loader, device), evaluate(m2, test_loader, device)
        max_w_diff = max(float((a.weight - b.weight).abs().max())
                         for (_, a), (_, b) in zip(prunable_modules(m1), prunable_modules(m2)))
        row = {"sparsity": 100 * s, "ours_sparsity": global_sparsity(ours), "torch_sparsity": global_sparsity(theirs),
               "acc_ours": acc1, "acc_torch": acc2, "time_ours_s": t_ours, "time_torch_s": t_torch,
               "max_abs_weight_diff": max_w_diff, **{k: v for k, v in cmp.items() if k != "per_layer"},
               "per_layer": cmp["per_layer"]}
        rows.append(row)
        print(f"s={100 * s:4.0f}% | ours {row['ours_sparsity']:.3f}% torch {row['torch_sparsity']:.3f}% | "
              f"identical={cmp['identical']} diff={cmp['n_diff']} (ties={cmp['diff_at_threshold_ties']}) | "
              f"acc ours {acc1:.2f} torch {acc2:.2f} | time ours {t_ours * 1e3:.1f}ms torch {t_torch * 1e3:.1f}ms")
    return rows


def exp_iterative_semantics(base, step, rounds):
    print("\n=== B. Ngữ nghĩa iterative (không fine-tune) ===")
    m_add, m_geo, m_t, m_tfix = (copy.deepcopy(base) for _ in range(4))
    p_add, p_geo = GlobalMagnitudePruner(m_add), GlobalMagnitudePruner(m_geo)
    add_s, geo_s = sparsity_schedule(step, rounds, "additive"), sparsity_schedule(step, rounds, "geometric")
    rows = []
    for r in range(1, rounds + 1):
        p_add.prune(add_s[r - 1])
        p_geo.prune(geo_s[r - 1])
        torch_global_prune(m_t, step)  # gọi lặp amount=0.1 như cách dùng "ngây thơ"
        # muốn torch ra additive: amount tương đối = step / (phần còn lại trước vòng này)
        prev = add_s[r - 2] if r > 1 else 0.0
        torch_global_prune(m_tfix, (add_s[r - 1] - prev) / (1 - prev))
        row = {"round": r,
               "ours_additive": global_sparsity(p_add.masks),
               "ours_geometric": global_sparsity(p_geo.masks),
               "torch_repeat_amount": global_sparsity(torch_masks(m_t)),
               "torch_rescaled_amount": global_sparsity(torch_masks(m_tfix)),
               "geo_vs_torch_identical": compare_masks(dict(p_geo.masks), torch_masks(m_t), base)["n_diff"] == 0,
               "add_vs_torchfix_ndiff": compare_masks(dict(p_add.masks), torch_masks(m_tfix), base)["n_diff"]}
        rows.append(row)
        print(f"r={r}: ours additive {row['ours_additive']:.2f}% | ours geometric {row['ours_geometric']:.2f}% | "
              f"torch amount={step} lặp {row['torch_repeat_amount']:.2f}% | torch rescaled {row['torch_rescaled_amount']:.2f}% "
              f"| geo==torch: {row['geo_vs_torch_identical']} | add vs torch-rescaled diff={row['add_vs_torchfix_ndiff']}")
    return rows


def exp_finetune(base, train_loader, test_loader, device, step, rounds, epochs, lr):
    print("\n=== C. Iterative + fine-tune: ours vs torch.prune (cùng lịch additive) ===")
    schedule = sparsity_schedule(step, rounds, "additive")
    out = {}
    for impl in ["ours", "torch"]:
        set_seed(0)
        model = copy.deepcopy(base)
        pruner = GlobalMagnitudePruner(model) if impl == "ours" else None
        if pruner:
            pruner.register_grad_hooks()
        hist = []
        prev = 0.0
        for r, s in enumerate(schedule, 1):
            if impl == "ours":
                pruner.prune(s)
            else:
                torch_global_prune(model, (s - prev) / (1 - prev))
            prev = s
            opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(train_loader))
            for _ in range(epochs):
                train_one_epoch(model, train_loader, opt, device, scheduler=sched,
                                after_step=pruner.apply_masks if pruner else None)
            acc = evaluate(model, test_loader, device)
            masks = dict(pruner.masks) if pruner else torch_masks(model)
            hist.append({"round": r, "sparsity": global_sparsity(masks), "acc": acc})
            print(f"[{impl}] round {r}: sparsity={hist[-1]['sparsity']:.2f}% acc={acc:.2f}%")
        out[impl] = hist
    return out


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="checkpoints/baseline.pt")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--sparsities", default="0.1,0.3,0.5,0.7,0.9")
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--finetune-epochs", type=int, default=0, help=">0 để chạy thí nghiệm C")
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--subset", type=int, default=None)
    args = ap.parse_args()

    set_seed(0)
    device = get_device()
    train_loader, test_loader = get_loaders(args.data_dir, args.batch_size, args.num_workers, args.subset)
    base = load_model(args.baseline, device).eval()

    res = {"one_shot": exp_one_shot(base, test_loader, device, [float(s) for s in args.sparsities.split(",")]),
           "iterative_semantics": exp_iterative_semantics(base, args.step, args.rounds)}
    if args.finetune_epochs > 0:
        res["finetune"] = exp_finetune(base, train_loader, test_loader, device, args.step, args.rounds,
                                       args.finetune_epochs, args.lr)
    save_json(res, "results/compare_torch_prune.json")
    print("\nSaved results/compare_torch_prune.json")


if __name__ == "__main__":
    main()
