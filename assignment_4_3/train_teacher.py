"""Bước 1: fine-tune ResNet34 (pretrained ImageNet) trên CIFAR-10 để làm teacher.

    python train_teacher.py --epochs 10 --input-size 128

Teacher pretrained ImageNet chưa biết 10 lớp CIFAR -> phải fine-tune trước thì soft label mới có nghĩa.
"""
import argparse
import os
import time

import torch
import torch.nn.functional as F

from data import get_loaders
from models import TeacherWrapper, count_params
from trainer import evaluate, set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--input-size", type=int, default=128, help="kích thước upsample ảnh cho teacher")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--subset", type=int, default=None)
    ap.add_argument("--out", default="checkpoints/teacher_resnet34.pt")
    args = ap.parse_args()

    set_seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, test_loader = get_loaders(args.data_dir, args.batch_size, args.num_workers, args.subset)
    model = TeacherWrapper(pretrained=True, input_size=args.input_size).to(device).to(memory_format=torch.channels_last)
    print(f"Teacher params: {count_params(model) / 1e6:.2f}M")

    # backbone pretrained lr nhỏ hơn head mới
    head = list(model.net.fc.parameters())
    backbone = [p for n, p in model.named_parameters() if not n.startswith("net.fc.")]
    opt = torch.optim.SGD([{"params": backbone, "lr": args.lr}, {"params": head, "lr": args.lr * 10}],
                          momentum=0.9, weight_decay=5e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[args.lr, args.lr * 10], epochs=args.epochs,
                                                steps_per_epoch=len(train_loader), pct_start=0.15)
    use_amp = device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    best = 0.0
    for ep in range(1, args.epochs + 1):
        model.train()
        t0 = time.time()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=use_amp):
                loss = F.cross_entropy(model(x), y, label_smoothing=0.0)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
        acc = evaluate(model, test_loader, device)
        print(f"[{ep}/{args.epochs}] loss={loss.item():.4f} test acc={acc:.2f}% ({time.time() - t0:.0f}s)")
        if acc > best:
            best = acc
            torch.save({"model": model.state_dict(), "acc": acc, "input_size": args.input_size}, args.out)
    print(f"Best teacher acc: {best:.2f}% -> {args.out}")


if __name__ == "__main__":
    main()
