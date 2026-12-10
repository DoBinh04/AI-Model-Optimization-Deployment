"""Bước 2: train student có và không có KD (và bonus: feature distillation), so sánh accuracy.

    python train_student.py --teacher checkpoints/teacher_resnet34.pt --epochs 30 --modes ce,kd,feat --T 4 --alpha 0.7

Các mode được train *cùng lúc* (cùng init, cùng thứ tự batch) -> so sánh công bằng.
    ce      : student train bằng CrossEntropy thường (baseline, không KD)
    kd      : distillation_loss (soft KL @ T + hard CE)
    feat    : kd + FitNets hint loss trên feature trung gian (block2<->layer3, block3<->layer4)
    feat_at : kd + Attention Transfer trên feature trung gian
"""
import argparse
import os

import torch

from data import get_loaders
from models import TeacherWrapper, count_params, load_teacher
from trainer import RunConfig, evaluate, set_seed, train_runs


def build_configs(modes, T, alpha, beta):
    cfgs = []
    for m in modes:
        if m == "ce":
            cfgs.append(RunConfig("student_CE", mode="ce"))
        elif m == "kd":
            cfgs.append(RunConfig(f"student_KD_T{T}_a{alpha}", mode="kd", T=T, alpha=alpha))
        elif m == "feat":
            cfgs.append(RunConfig(f"student_KD+FitNet", mode="feat", T=T, alpha=alpha, beta=beta, hint="fitnet"))
        elif m == "feat_at":
            cfgs.append(RunConfig(f"student_KD+AT", mode="feat", T=T, alpha=alpha, beta=beta, hint="at"))
        else:
            raise ValueError(m)
    return cfgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="checkpoints/teacher_resnet34.pt")
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--modes", default="ce,kd,feat,feat_at")
    ap.add_argument("--T", type=float, default=4.0)
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--beta", type=float, default=1.0, help="trọng số feature loss")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/student_compare.json")
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = get_loaders(args.data_dir, args.batch_size, args.num_workers, args.subset, args.seed)
    modes = args.modes.split(",")
    teacher = None
    teacher_acc = None
    if any(m != "ce" for m in modes):
        teacher = load_teacher(args.teacher, device).to(memory_format=torch.channels_last)
        teacher_acc = evaluate(teacher, test_loader, device)
        print(f"Teacher acc: {teacher_acc:.2f}% | params {count_params(teacher) / 1e6:.2f}M")

    results, students = train_runs(build_configs(modes, args.T, args.alpha, args.beta), teacher,
                                   train_loader, test_loader, device, args.epochs, lr=args.lr, seed=args.seed)

    t_params = count_params(TeacherWrapper(pretrained=False))
    print("\n| Model | Params | Ratio | Final acc (%) | Best acc (%) |")
    print("|---|---|---|---|---|")
    if teacher_acc is not None:
        print(f"| Teacher ResNet34 | {t_params / 1e6:.2f}M | 1 | {teacher_acc:.2f} | - |")
    for r in results:
        p = r["student_params"]
        print(f"| {r['config']['name']} | {p / 1e6:.2f}M | 1/{t_params / p:.1f} | {r['final_acc']:.2f} | {r['best_acc']:.2f} |")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    import json
    with open(args.out, "w") as f:
        json.dump({"args": vars(args), "teacher_acc": teacher_acc, "teacher_params": t_params, "runs": results}, f, indent=2)
    os.makedirs("checkpoints", exist_ok=True)
    for r, s in zip(results, students):
        torch.save(s.state_dict(), f"checkpoints/{r['config']['name']}.pt")
    plot_curves(results, args.out.replace(".json", ".png"))


def plot_curves(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(7, 4.5))
    for r in results:
        plt.plot([h["epoch"] for h in r["history"]], [h["test_acc"] for h in r["history"]], label=r["config"]["name"])
    plt.xlabel("Epoch")
    plt.ylabel("Test accuracy (%)")
    plt.title("Student: CE vs KD vs feature KD")
    plt.grid(alpha=.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    print("Saved", path)


if __name__ == "__main__":
    main()
