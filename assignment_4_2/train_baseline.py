"""Bước 0: train ResNet-18 dense trên CIFAR-10 làm baseline cho pruning.

    python train_baseline.py --epochs 30 --out checkpoints/baseline.pt
"""
import argparse
import os
import time

import torch

from common import (build_model, count_params, evaluate, get_device, get_loaders, measure_cpu_latency,
                    save_json, set_seed, train_one_epoch)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.1)
    ap.add_argument("--wd", type=float, default=5e-4)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--subset", type=int, default=None, help="chỉ dùng N ảnh train (chạy thử)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="checkpoints/baseline.pt")
    args = ap.parse_args()

    set_seed(args.seed)
    device = get_device()
    train_loader, test_loader = get_loaders(args.data_dir, args.batch_size, args.num_workers, args.subset)
    model = build_model().to(device)
    print(f"Device: {device} | params: {count_params(model) / 1e6:.2f}M")

    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.wd, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, epochs=args.epochs,
                                                steps_per_epoch=len(train_loader))
    best = 0.0
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    for ep in range(1, args.epochs + 1):
        t0 = time.time()
        loss, tr_acc = train_one_epoch(model, train_loader, opt, device, scheduler=sched)
        acc = evaluate(model, test_loader, device)
        print(f"[{ep:3d}/{args.epochs}] loss={loss:.4f} train={tr_acc:.2f}% test={acc:.2f}% ({time.time() - t0:.0f}s)")
        if acc > best:
            best = acc
            torch.save({"model": model.state_dict(), "acc": acc, "epoch": ep}, args.out)

    model.load_state_dict(torch.load(args.out, map_location=device)["model"])
    lat = measure_cpu_latency(model, batch_size=1)
    print(f"Best acc: {best:.2f}% | CPU latency bs=1: {lat['mean_ms']:.2f} ms")
    save_json({"best_acc": best, "cpu_latency": lat}, "results/baseline.json")


if __name__ == "__main__":
    main()
