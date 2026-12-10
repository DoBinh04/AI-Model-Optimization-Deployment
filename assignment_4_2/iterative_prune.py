"""Iterative magnitude pruning: prune thêm 10% mỗi vòng, fine-tune 5 epoch giữa các vòng.

    python iterative_prune.py --baseline checkpoints/baseline.pt --step 0.1 --rounds 9 --epochs-per-round 5

Mỗi vòng ghi lại: sparsity thực tế, accuracy (trước & sau fine-tune), CPU latency (dense và sparse CSR).
Kết quả: results/iterative_<mode>.json + results/iterative_<mode>.png
"""
import argparse
import os
import sys
import time

import torch

from common import evaluate, get_device, get_loaders, load_model, measure_cpu_latency, save_json, set_seed, \
    train_one_epoch
from pruner import GlobalMagnitudePruner, sparsity_schedule
from sparse_inference import check_equivalence, to_sparse_model


def measure_sparse_latency(model, batch_size, min_sparsity):
    sp_model = to_sparse_model(model, min_sparsity=min_sparsity)
    err = check_equivalence(model, sp_model)
    lat = measure_cpu_latency(sp_model, batch_size=batch_size)
    lat["max_abs_err_vs_dense"] = err
    return lat


def plot(history, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sp = [h["stats"]["prunable_sparsity"] for h in history]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(sp, [h["acc_after_ft"] for h in history], "o-", label="sau fine-tune")
    ax[0].plot(sp[1:], [h["acc_before_ft"] for h in history[1:]], "x--", label="ngay sau prune")
    ax[0].set_xlabel("Sparsity (%)")
    ax[0].set_ylabel("Test accuracy (%)")
    ax[0].set_title("Accuracy vs sparsity (CIFAR-10)")
    ax[0].grid(alpha=.3)
    ax[0].legend()
    ax[1].plot(sp, [h["latency_dense"]["mean_ms"] for h in history], "o-", label="dense kernel")
    if history[0].get("latency_sparse"):
        ax[1].plot(sp, [h["latency_sparse"]["mean_ms"] for h in history], "s-", label="sparse CSR kernel")
    ax[1].set_xlabel("Sparsity (%)")
    ax[1].set_ylabel("CPU latency (ms / batch)")
    ax[1].set_title("Inference time CPU")
    ax[1].grid(alpha=.3)
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    print("Saved", path)


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="checkpoints/baseline.pt")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--step", type=float, default=0.1, help="tỉ lệ prune thêm mỗi vòng")
    ap.add_argument("--rounds", type=int, default=9, help="số vòng (9 vòng additive -> 90%%)")
    ap.add_argument("--mode", choices=["additive", "geometric"], default="additive")
    ap.add_argument("--epochs-per-round", type=int, default=5)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--latency-bs", type=int, default=1, help="batch size khi đo latency CPU")
    ap.add_argument("--no-sparse-latency", action="store_true", help="bỏ qua đo latency với kernel CSR")
    ap.add_argument("--sparse-min-layer-sparsity", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device()
    train_loader, test_loader = get_loaders(args.data_dir, args.batch_size, args.num_workers, args.subset)
    model = load_model(args.baseline, device)

    pruner = GlobalMagnitudePruner(model, sparsity=0.0)
    pruner.register_grad_hooks()

    def snapshot(rnd, target, acc_before, acc_after, ft_time):
        rec = {
            "round": rnd, "target_sparsity": 100 * target,
            "acc_before_ft": acc_before, "acc_after_ft": acc_after, "finetune_time_s": ft_time,
            "stats": pruner.stats(),
            "latency_dense": measure_cpu_latency(model, batch_size=args.latency_bs),
        }
        if not args.no_sparse_latency:
            rec["latency_sparse"] = measure_sparse_latency(model, args.latency_bs, args.sparse_min_layer_sparsity)
        st = rec["stats"]
        msg = (f"round {rnd}: target={100 * target:.1f}% | real prunable={st['prunable_sparsity']:.2f}% "
               f"total={st['total_sparsity']:.2f}% | acc {acc_before:.2f}% -> {acc_after:.2f}% | "
               f"CPU dense {rec['latency_dense']['mean_ms']:.2f}ms")
        if "latency_sparse" in rec:
            msg += f" sparse {rec['latency_sparse']['mean_ms']:.2f}ms"
        print(msg)
        return rec

    os.makedirs("checkpoints", exist_ok=True)
    base_acc = evaluate(model, test_loader, device)
    history = [snapshot(0, 0.0, base_acc, base_acc, 0.0)]

    for rnd, target in enumerate(sparsity_schedule(args.step, args.rounds, args.mode), start=1):
        pruner.prune(target)
        acc_before = evaluate(model, test_loader, device)

        # fine-tune: optimizer mới mỗi vòng (reset momentum), cosine LR trong vòng
        opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs_per_round * len(train_loader))
        t0 = time.time()
        for ep in range(args.epochs_per_round):
            loss, tr_acc = train_one_epoch(model, train_loader, opt, device, scheduler=sched,
                                           after_step=pruner.apply_masks)
            print(f"   ft epoch {ep + 1}/{args.epochs_per_round}: loss={loss:.4f} train={tr_acc:.2f}%")
        acc_after = evaluate(model, test_loader, device)
        history.append(snapshot(rnd, target, acc_before, acc_after, time.time() - t0))

        save_json({"args": vars(args), "history": history}, f"results/iterative_{args.mode}.json")
        torch.save({"model": model.state_dict(), "pruner": pruner.state_dict()},
                   f"checkpoints/pruned_{args.mode}_r{rnd}.pt")

    pruner.remove_hooks()
    plot(history, f"results/iterative_{args.mode}.png")

    print("\n| round | sparsity thực tế (prunable / toàn model) | acc (%) | CPU dense (ms) | CPU sparse (ms) |")
    print("|---|---|---|---|---|")
    for h in history:
        sp = h.get("latency_sparse", {}).get("mean_ms", float("nan"))
        print(f"| {h['round']} | {h['stats']['prunable_sparsity']:.2f} / {h['stats']['total_sparsity']:.2f} | "
              f"{h['acc_after_ft']:.2f} | {h['latency_dense']['mean_ms']:.2f} | {sp:.2f} |")


if __name__ == "__main__":
    main()
