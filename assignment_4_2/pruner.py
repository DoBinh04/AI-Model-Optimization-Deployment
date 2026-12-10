"""GlobalMagnitudePruner — magnitude-based unstructured pruning cài đặt từ đầu.

KHÔNG dùng torch.nn.utils.prune. Ý tưởng:
    1. Gom |w| của tất cả layer được prune (Conv2d, Linear) thành một vector duy nhất.
    2. Sort toàn bộ vector theo |w| tăng dần.
    3. k = round(sparsity * N) phần tử nhỏ nhất -> mask = 0, còn lại mask = 1.
    4. Tách vector mask ngược về shape của từng layer, nhân vào weight.

Vì là *global* nên mỗi layer có sparsity khác nhau: layer nhiều weight nhỏ (thường là layer to, dư thừa)
bị cắt nhiều hơn, layer nhỏ/nhạy (conv đầu, fc cuối) bị cắt ít hơn.

Iterative pruning: mask là *đơn điệu* — weight đã bị prune ở vòng trước luôn bị prune ở vòng sau
(gán score = -1 cho chúng trước khi sort nên chắc chắn rơi vào bottom-k).
"""
from collections import OrderedDict
import sys

import torch
import torch.nn as nn


class GlobalMagnitudePruner:
    def __init__(self, model: nn.Module, sparsity: float = 0.0,
                 layer_types=(nn.Conv2d, nn.Linear), exclude=()):
        """
        model      : model cần prune (sửa in-place).
        sparsity   : tỉ lệ weight (trong các layer được prune) sẽ bị zero, trong [0, 1).
        layer_types: loại module có .weight được đưa vào pruning toàn cục.
        exclude    : tên module không prune (vd ("conv1", "fc") nếu muốn giữ nguyên layer đầu/cuối).
        """
        assert 0.0 <= sparsity < 1.0
        self.model = model
        self.sparsity = sparsity
        self.modules = OrderedDict(
            (name, m) for name, m in model.named_modules()
            if isinstance(m, layer_types) and name not in exclude
        )
        if not self.modules:
            raise ValueError("Không tìm thấy layer nào để prune")
        self.masks = OrderedDict(
            (name, torch.ones_like(m.weight, dtype=torch.bool)) for name, m in self.modules.items()
        )
        self._hooks = []

    # ------------------------------------------------------------------ core
    @property
    def num_prunable(self):
        return sum(m.weight.numel() for m in self.modules.values())

    @torch.no_grad()
    def compute_masks(self, sparsity: float = None):
        """Tạo mask bằng cách sort toàn bộ weights theo |w| và zero-out bottom k%."""
        sparsity = self.sparsity if sparsity is None else sparsity
        assert 0.0 <= sparsity < 1.0

        # (1) gom |w| của mọi layer thành 1 vector. Weight đã bị prune -> score -1 (luôn bị cắt tiếp).
        scores = []
        for name, m in self.modules.items():
            s = m.weight.detach().abs().flatten().float()
            s = s.masked_fill(~self.masks[name].flatten().to(s.device), -1.0)
            scores.append(s)
        all_scores = torch.cat(scores)
        n_total = all_scores.numel()
        k = int(round(sparsity * n_total))  # giống quy ước của torch.nn.utils.prune (round)

        # (2) sort tăng dần theo |w|, (3) bottom-k -> 0
        flat_mask = torch.ones(n_total, dtype=torch.bool, device=all_scores.device)
        if k > 0:
            order = torch.argsort(all_scores, stable=True)
            flat_mask[order[:k]] = False

        # (4) tách mask về từng layer
        offset = 0
        for name, m in self.modules.items():
            n = m.weight.numel()
            self.masks[name] = flat_mask[offset:offset + n].view_as(m.weight).clone()
            offset += n
        self.sparsity = sparsity
        return self.masks

    @torch.no_grad()
    def apply_masks(self):
        """w <- w * mask. Gọi sau mỗi optimizer.step() khi fine-tune (momentum / weight decay có thể
        làm weight đã prune 'sống lại' nếu không áp lại mask)."""
        for name, m in self.modules.items():
            mask = self.masks[name]
            if mask.device != m.weight.device:
                mask = mask.to(m.weight.device)
                self.masks[name] = mask
            m.weight.mul_(mask)

    def prune(self, sparsity: float = None):
        """compute_masks + apply_masks."""
        self.compute_masks(sparsity)
        self.apply_masks()
        return self.stats()

    # ------------------------------------------------------------------ fine-tune helpers
    def register_grad_hooks(self):
        """Zero gradient tại vị trí bị prune -> optimizer không cập nhật những weight đó (trừ momentum cũ,
        vì vậy vẫn nên gọi apply_masks() sau optimizer.step())."""
        self.remove_hooks()
        for name, m in self.modules.items():
            h = m.weight.register_hook(lambda g, name=name: g * self.masks[name].to(g.dtype))
            self._hooks.append(h)

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks = []

    # ------------------------------------------------------------------ reporting
    @torch.no_grad()
    def stats(self):
        per_layer = OrderedDict()
        zeros_prunable = 0
        for name, m in self.modules.items():
            z = int((m.weight == 0).sum().item())
            per_layer[name] = {"numel": m.weight.numel(), "zeros": z,
                               "sparsity": 100.0 * z / m.weight.numel()}
            zeros_prunable += z
        # sparsity "thực tế" trên toàn bộ tham số của model (gồm cả bias, BN không bị prune)
        all_params = sum(p.numel() for p in self.model.parameters())
        all_zeros = sum(int((p == 0).sum().item()) for p in self.model.parameters())
        return {
            "target_sparsity": 100.0 * self.sparsity,
            "prunable_params": self.num_prunable,
            "prunable_sparsity": 100.0 * zeros_prunable / self.num_prunable,
            "mask_sparsity": 100.0 * sum(int((~mk).sum()) for mk in self.masks.values()) / self.num_prunable,
            "total_params": all_params,
            "total_sparsity": 100.0 * all_zeros / all_params,
            "per_layer": per_layer,
        }

    def state_dict(self):
        return {"sparsity": self.sparsity, "masks": {k: v.cpu() for k, v in self.masks.items()}}

    def load_state_dict(self, state):
        self.sparsity = state["sparsity"]
        for k, v in state["masks"].items():
            self.masks[k] = v.to(self.modules[k].weight.device)


def sparsity_schedule(step: float, rounds: int, mode: str = "additive"):
    """Lịch sparsity cho iterative pruning.

    additive : +step mỗi vòng  -> 10%, 20%, ..., (theo % của tổng số weight)
    geometric: cắt step của *phần còn lại* mỗi vòng -> 1-(1-step)^r = 10%, 19%, 27.1%, ...
               (đây là ngữ nghĩa khi gọi lặp lại torch.nn.utils.prune.global_unstructured(amount=0.1))
    """
    out = []
    for r in range(1, rounds + 1):
        if mode == "additive":
            out.append(min(round(step * r, 6), 0.99))
        elif mode == "geometric":
            out.append(1.0 - (1.0 - step) ** r)
        else:
            raise ValueError(mode)
    return out


if __name__ == "__main__":
    # Windows terminals can default to cp1252; keep the Vietnamese CLI output usable.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    # sanity check nhanh
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(100, 50), nn.ReLU(), nn.Linear(50, 10))
    p = GlobalMagnitudePruner(net, 0.5)
    st = p.prune()
    print(f"target={st['target_sparsity']:.1f}%  prunable={st['prunable_sparsity']:.2f}%  "
          f"total={st['total_sparsity']:.2f}%")
    for n, s in st["per_layer"].items():
        print(f"  {n}: {s['sparsity']:.2f}%")
    # mask đơn điệu
    old = {k: v.clone() for k, v in p.masks.items()}
    p.prune(0.7)
    assert all(((~old[k]) & p.masks[k]).sum() == 0 for k in old), "mask không đơn điệu!"
    print("OK: mask đơn điệu qua các vòng")
