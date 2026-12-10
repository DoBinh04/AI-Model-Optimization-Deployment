"""Trainer cho student: train NHIỀU student cùng lúc trên cùng một luồng batch.

Lý do: teacher ResNet34 @128px nặng hơn student hàng chục lần. Khi grid search 12 cấu hình (T, alpha),
forward teacher 1 lần / batch rồi dùng chung logits cho mọi student giúp nhanh hơn rất nhiều so với 12 lần chạy riêng.
Mọi student được khởi tạo cùng seed và thấy cùng thứ tự batch/augmentation -> so sánh công bằng.
"""
import random
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from losses import attention_transfer_loss, distillation_loss, fitnet_loss
from models import FEATURE_PAIRS, FeatureAdapter, StudentCNN, count_params, student_feature_channels


def set_seed(seed=0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            out = model(x)
        correct += (out.argmax(1) == y).sum().item()
        total += y.numel()
    return 100.0 * correct / total


@dataclass
class RunConfig:
    name: str
    mode: str = "kd"        # "ce" (không KD) | "kd" (logits) | "feat" (logits KD + intermediate features)
    T: float = 4.0
    alpha: float = 0.5      # trọng số soft loss
    beta: float = 1.0       # trọng số feature loss (mode="feat")
    hint: str = "fitnet"    # "fitnet" | "at"


class StudentRun:
    def __init__(self, cfg: RunConfig, device, epochs, steps_per_epoch, lr=0.05, wd=5e-4, seed=0,
                 channels=(160, 320, 640)):
        self.cfg, self.device = cfg, device
        set_seed(seed)  # cùng init cho mọi student
        self.student = StudentCNN(channels=channels).to(device)
        self.adapter = None
        params = list(self.student.parameters())
        if cfg.mode == "feat" and cfg.hint == "fitnet":
            self.adapter = FeatureAdapter(student_feature_channels(self.student)).to(device)
            params += list(self.adapter.parameters())
        self.opt = torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd, nesterov=True)
        self.sched = torch.optim.lr_scheduler.OneCycleLR(self.opt, max_lr=lr, epochs=epochs,
                                                         steps_per_epoch=steps_per_epoch, pct_start=0.2)
        self.use_amp = device.type == "cuda"
        self.scaler = torch.cuda.amp.GradScaler(enabled=self.use_amp)
        self.history = []
        self._loss_sum, self._n = 0.0, 0

    @property
    def needs_teacher(self):
        return self.cfg.mode in ("kd", "feat")

    @property
    def needs_features(self):
        return self.cfg.mode == "feat"

    def train_step(self, x, y, t_logits=None, t_feats=None):
        cfg = self.cfg
        self.student.train()
        if self.adapter is not None:
            self.adapter.train()
        with torch.autocast(self.device.type, enabled=self.use_amp):
            if self.needs_features:
                s_logits, s_feats = self.student(x, return_features=True)
            else:
                s_logits = self.student(x)

            if cfg.mode == "ce":
                loss = F.cross_entropy(s_logits.float(), y)
            else:
                loss = distillation_loss(s_logits, t_logits, y, T=cfg.T, alpha=cfg.alpha)

            if cfg.mode == "feat":
                if cfg.hint == "fitnet":
                    hint = fitnet_loss(self.adapter(s_feats), t_feats, FEATURE_PAIRS)
                else:
                    hint = attention_transfer_loss(s_feats, t_feats, FEATURE_PAIRS)
                loss = loss + cfg.beta * hint

        self.opt.zero_grad(set_to_none=True)
        self.scaler.scale(loss).backward()
        self.scaler.step(self.opt)
        self.scaler.update()
        self.sched.step()
        self._loss_sum += loss.item()
        self._n += 1

    def end_epoch(self, epoch, test_loader):
        acc = evaluate(self.student, test_loader, self.device)
        rec = {"epoch": epoch, "train_loss": self._loss_sum / max(self._n, 1), "test_acc": acc}
        self.history.append(rec)
        self._loss_sum, self._n = 0.0, 0
        return rec

    def result(self):
        return {
            "config": asdict(self.cfg),
            "student_params": count_params(self.student),
            "final_acc": self.history[-1]["test_acc"],
            "best_acc": max(h["test_acc"] for h in self.history),
            "history": self.history,
        }


def train_runs(configs, teacher, train_loader, test_loader, device, epochs, lr=0.05, wd=5e-4, seed=0,
               channels=(160, 320, 640), verbose=True):
    runs = [StudentRun(c, device, epochs, len(train_loader), lr, wd, seed, channels) for c in configs]
    need_teacher = any(r.needs_teacher for r in runs)
    need_feats = any(r.needs_features for r in runs)
    if need_teacher:
        assert teacher is not None, "cần teacher cho mode kd/feat"
        teacher.eval()

    for ep in range(1, epochs + 1):
        t0 = time.time()
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            t_logits = t_feats = None
            if need_teacher:
                with torch.no_grad(), torch.autocast(device.type, enabled=device.type == "cuda"):
                    if need_feats:
                        t_logits, t_feats = teacher(x, return_features=True)
                    else:
                        t_logits = teacher(x)
            for r in runs:
                r.train_step(x, y, t_logits, t_feats)
        dt = time.time() - t0
        for r in runs:
            rec = r.end_epoch(ep, test_loader)
            if verbose:
                print(f"[ep {ep:3d}/{epochs}] {r.cfg.name:<22s} loss={rec['train_loss']:.4f} "
                      f"acc={rec['test_acc']:.2f}%")
        if verbose:
            print(f"  epoch time {dt:.0f}s ({len(runs)} students)")
    return [r.result() for r in runs], [r.student for r in runs]
