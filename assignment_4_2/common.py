"""Tiện ích dùng chung cho Assignment 4.2: data CIFAR-10, ResNet-18 (bản CIFAR), train/eval, đo latency CPU."""
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


# ----------------------------------------------------------------------------- misc
def set_seed(seed: int = 0):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_json(obj, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def count_params(model: nn.Module):
    return sum(p.numel() for p in model.parameters())


# ----------------------------------------------------------------------------- data
def get_loaders(data_dir="./data", batch_size=128, num_workers=2, subset=None):
    """subset: nếu đặt (vd 5000) thì chỉ dùng N ảnh train đầu tiên để chạy thử nhanh."""
    train_tf = T.Compose([
        T.RandomCrop(32, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(CIFAR_MEAN, CIFAR_STD)])
    train_set = torchvision.datasets.CIFAR10(data_dir, train=True, download=True, transform=train_tf)
    test_set = torchvision.datasets.CIFAR10(data_dir, train=False, download=True, transform=test_tf)
    if subset:
        train_set = torch.utils.data.Subset(train_set, list(range(subset)))
    pin = torch.cuda.is_available()
    train_loader = torch.utils.data.DataLoader(train_set, batch_size=batch_size, shuffle=True,
                                               num_workers=num_workers, pin_memory=pin, drop_last=True)
    test_loader = torch.utils.data.DataLoader(test_set, batch_size=512, shuffle=False,
                                              num_workers=num_workers, pin_memory=pin)
    return train_loader, test_loader


# ----------------------------------------------------------------------------- model
class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet18(nn.Module):
    """ResNet-18 cho ảnh 32x32 (stem 3x3, không maxpool) ~11.2M params."""

    def __init__(self, num_classes=10):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, 2, 1)
        self.layer2 = self._make_layer(128, 2, 2)
        self.layer3 = self._make_layer(256, 2, 2)
        self.layer4 = self._make_layer(512, 2, 2)
        self.fc = nn.Linear(512, num_classes)

    def _make_layer(self, planes, n, stride):
        layers = []
        for s in [stride] + [1] * (n - 1):
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.fc(out)


def build_model(num_classes=10):
    return ResNet18(num_classes)


def load_model(path, device="cpu"):
    model = build_model()
    state = torch.load(path, map_location=device)
    model.load_state_dict(state["model"] if "model" in state else state)
    return model.to(device)


# ----------------------------------------------------------------------------- train / eval
def train_one_epoch(model, loader, optimizer, device, scheduler=None, after_step=None, use_amp=True):
    """after_step: callback gọi ngay sau optimizer.step() — dùng để áp lại mask khi fine-tune model đã prune."""
    model.train()
    use_amp = use_amp and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)
    total, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x)
            loss = F.cross_entropy(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if after_step is not None:
            after_step()
        if scheduler is not None:
            scheduler.step()
        loss_sum += loss.item() * y.size(0)
        correct += (logits.argmax(1) == y).sum().item()
        total += y.size(0)
    return loss_sum / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, total = 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.size(0)
    return 100.0 * correct / total


@torch.no_grad()
def measure_cpu_latency(model, batch_size=1, n_warmup=10, n_iters=50, num_threads=None, input_size=32):
    """Đo inference time trên CPU (ms / batch). Model được copy sang CPU, không làm thay đổi model gốc."""
    import copy
    import itertools

    if num_threads is not None:
        torch.set_num_threads(num_threads)
    # Chỉ copy khi model đang ở GPU. Không deepcopy model đã ở CPU: model CSR (sparse_inference) chứa
    # tensor SparseCsr và tensor này không deepcopy được (NotImplementedError: storage of SparseCsrTensorImpl).
    on_cpu = all(t.device.type == "cpu" for t in itertools.chain(model.parameters(), model.buffers()))
    m = model if on_cpu else copy.deepcopy(model).cpu()
    was_training = m.training
    m.eval()
    x = torch.randn(batch_size, 3, input_size, input_size)
    for _ in range(n_warmup):
        m(x)
    times = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        m(x)
        times.append((time.perf_counter() - t0) * 1000)
    m.train(was_training)
    times = np.array(times)
    return {
        "batch_size": batch_size,
        "threads": torch.get_num_threads(),
        "mean_ms": float(times.mean()),
        "std_ms": float(times.std()),
        "p50_ms": float(np.percentile(times, 50)),
        "p90_ms": float(np.percentile(times, 90)),
    }
