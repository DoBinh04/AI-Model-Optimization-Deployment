"""Bước 3: grid T ∈ {1,2,5,10} × alpha ∈ {0.3,0.5,0.7}, vẽ heatmap accuracy.

    python grid_search.py --teacher checkpoints/teacher_resnet34.pt --epochs 30

Mặc định train 12 student KD + 1 student CE (baseline) CÙNG LÚC (teacher forward 1 lần/batch).
Nếu thiếu VRAM: --group-size 4 (chạy theo nhóm, kết quả từng nhóm được lưu để resume).
"""
import argparse
import json
import os

import torch

from data import get_loaders
from load_utils import maybe_load
from models import load_teacher
from plot_heatmap import plot_heatmap
from trainer import RunConfig, evaluate, set_seed, train_runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="checkpoints/teacher_resnet34.pt")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--Ts", default="1,2,5,10")
    ap.add_argument("--alphas", default="0.3,0.5,0.7")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--group-size", type=int, default=0, help="0 = train tất cả cùng lúc")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/grid.json")
    args = ap.parse_args()

    Ts = [float(t) for t in args.Ts.split(",")]
    alphas = [float(a) for a in args.alphas.split(",")]
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = get_loaders(args.data_dir, args.batch_size, args.num_workers, args.subset, args.seed)
    teacher = load_teacher(args.teacher, device).to(memory_format=torch.channels_last)

    store = maybe_load(args.out) or {"runs": {}}
    if "teacher_acc" not in store:
        store["teacher_acc"] = evaluate(teacher, test_loader, device)
    print(f"Teacher acc: {store['teacher_acc']:.2f}%")

    configs = [RunConfig("CE_baseline", mode="ce")]
    configs += [RunConfig(f"KD_T{T:g}_a{a:g}", mode="kd", T=T, alpha=a) for T in Ts for a in alphas]
    todo = [c for c in configs if c.name not in store["runs"]]
    print(f"{len(configs) - len(todo)} cấu hình đã có, còn {len(todo)} cấu hình")

    gs = args.group_size or len(todo)
    for i in range(0, len(todo), gs):
        group = todo[i:i + gs]
        print(f"\n=== Train nhóm: {[c.name for c in group]} ===")
        results, _ = train_runs(group, teacher, train_loader, test_loader, device, args.epochs,
                                lr=args.lr, seed=args.seed)
        for r in results:
            store["runs"][r["config"]["name"]] = r
        store["args"] = vars(args)
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(store, f, indent=2)

    # bảng tổng hợp
    base = store["runs"]["CE_baseline"]["final_acc"]
    print(f"\nTeacher: {store['teacher_acc']:.2f}% | Student CE (không KD): {base:.2f}%")
    print("| T \\ alpha | " + " | ".join(f"{a:g}" for a in alphas) + " |")
    print("|---" * (len(alphas) + 1) + "|")
    for T in Ts:
        row = [store["runs"][f"KD_T{T:g}_a{a:g}"]["final_acc"] for a in alphas]
        print(f"| {T:g} | " + " | ".join(f"{v:.2f} ({v - base:+.2f})" for v in row) + " |")

    plot_heatmap(args.out, args.out.replace(".json", "_heatmap.png"))


if __name__ == "__main__":
    main()
