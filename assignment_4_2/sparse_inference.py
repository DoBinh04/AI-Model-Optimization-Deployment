"""Chuyển model đã prune sang dạng *sparse thật* (CSR) để đo inference CPU.

Lưu ý quan trọng: unstructured pruning chỉ ghi số 0 vào tensor dense -> conv/matmul dense vẫn nhân đủ
mọi phần tử -> latency gần như KHÔNG đổi. Muốn nhanh hơn phải dùng kernel sparse. Ở đây:
    Conv2d  -> im2col (F.unfold) + torch.sparse.mm(W_csr, cols)
    Linear  -> torch.sparse.mm(W_csr, x^T)
Sparse kernel chỉ thắng dense (MKL/oneDNN đã tối ưu rất mạnh) khi sparsity rất cao (thường > 80-90%).
"""
import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


class SparseConv2d(nn.Module):
    def __init__(self, conv: nn.Conv2d):
        super().__init__()
        assert conv.groups == 1, "chỉ hỗ trợ groups=1"
        self.out_channels = conv.out_channels
        self.kernel_size, self.stride = conv.kernel_size, conv.stride
        self.padding, self.dilation = conv.padding, conv.dilation
        w = conv.weight.detach().reshape(conv.out_channels, -1)
        self.weight_csr = w.to_sparse_csr()
        self.bias = None if conv.bias is None else conv.bias.detach().clone()
        self.nnz = int((w != 0).sum())
        self.numel = w.numel()

    def forward(self, x):
        B, _, H, W = x.shape
        kh, kw = self.kernel_size
        Ho = (H + 2 * self.padding[0] - self.dilation[0] * (kh - 1) - 1) // self.stride[0] + 1
        Wo = (W + 2 * self.padding[1] - self.dilation[1] * (kw - 1) - 1) // self.stride[1] + 1
        cols = F.unfold(x, self.kernel_size, self.dilation, self.padding, self.stride)  # B, C*k*k, L
        L = cols.shape[-1]
        cols = cols.transpose(0, 1).reshape(cols.shape[1], B * L)                      # C*k*k, B*L
        out = torch.sparse.mm(self.weight_csr, cols)                                      # O, B*L
        out = out.reshape(self.out_channels, B, L).transpose(0, 1).reshape(B, self.out_channels, Ho, Wo)
        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1, 1)
        return out


class SparseLinear(nn.Module):
    def __init__(self, lin: nn.Linear):
        super().__init__()
        self.weight_csr = lin.weight.detach().to_sparse_csr()
        self.bias = None if lin.bias is None else lin.bias.detach().clone()

    def forward(self, x):
        out = torch.sparse.mm(self.weight_csr, x.t()).t()
        return out if self.bias is None else out + self.bias


def to_sparse_model(model: nn.Module, min_sparsity: float = 0.0) -> nn.Module:
    """Trả về bản copy (CPU, eval) với Conv2d/Linear thay bằng bản CSR.
    min_sparsity: layer có sparsity thấp hơn ngưỡng này giữ nguyên dense (sparse kernel chậm hơn ở sparsity thấp)."""
    m = copy.deepcopy(model).cpu().eval()

    def _replace(parent):
        for name, child in parent.named_children():
            if isinstance(child, (nn.Conv2d, nn.Linear)):
                sp = float((child.weight == 0).float().mean())
                if sp >= min_sparsity and (not isinstance(child, nn.Conv2d) or child.groups == 1):
                    setattr(parent, name, SparseConv2d(child) if isinstance(child, nn.Conv2d) else SparseLinear(child))
            else:
                _replace(child)

    _replace(m)
    return m


@torch.no_grad()
def check_equivalence(dense_model, sparse_model, atol=1e-4):
    """Trả về sai số dense/CSR mà không thay đổi device hoặc mode của model gốc."""
    x = torch.randn(4, 3, 32, 32)
    # ``Module.cpu()`` là in-place. Không gọi nó trên dense_model vì hàm này được
    # dùng ngay trong vòng iterative pruning; nếu model đang ở CUDA thì lần eval/
    # fine-tune kế tiếp sẽ bị lệch device với dữ liệu.
    a = copy.deepcopy(dense_model).cpu().eval()(x)
    b = sparse_model(x)
    return float((a - b).abs().max())
