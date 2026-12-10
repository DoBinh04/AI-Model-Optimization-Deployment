# Assignment 4.2 — Global Magnitude Unstructured Pruning

## Kết quả nhanh

Đã hoàn thành toàn bộ 4 yêu cầu của bài và phần so sánh với `torch.nn.utils.prune`. Pipeline chính tự viết, không gọi
`torch.nn.utils.prune`. Module này chỉ được import trong script đối chứng `compare_torch_prune.py`.

```text
ResNet-18, CIFAR-10, baseline 94.12%
Iterative +10% mỗi vòng, fine-tune 5 epoch  →  90% sparsity: 94.11%   (one-shot 90% không fine-tune: 10.00%)
Mask so với torch.prune.global_unstructured (one-shot 10–90%): giống hệt, 0 phần tử khác
```

Model dùng là **ResNet-18 bản CIFAR** (11.17M params). Train trên **Kaggle Tesla T4**, CPU inference time đo trên máy
local. Số liệu chi tiết nằm trong `results/`.

## Bài làm đáp ứng yêu cầu nào?

| Yêu cầu đề bài | Đã làm | Nằm ở đâu | Kết quả / cách kiểm tra |
|---|---|---|---|
| 1. `GlobalMagnitudePruner(model, sparsity)` | Có | `pruner.py` → `GlobalMagnitudePruner` | `python pruner.py`: kiểm tra sparsity đúng 50% và mask đơn điệu qua các vòng |
| 2. Sort toàn bộ weight theo \|w\|, zero bottom k% | Có | `pruner.py` → `compute_masks()` | `torch.cat` \|w\| của mọi Conv2d/Linear → `argsort` → `k = round(sparsity × N)` phần tử nhỏ nhất gán mask 0 |
| 3. Iterative: prune 10% mỗi 5 epoch, fine-tune giữa các vòng | Có | `iterative_prune.py` (`--step 0.1 --epochs-per-round 5 --rounds 9`) | 9 vòng 10% → 90%, bảng ở mục 1 |
| 4a. Sparsity thực tế | Có | `pruner.py` → `stats()` | Đếm số 0 thật trong weight: theo layer, trên phần prune được và trên toàn model |
| 4b. Inference time CPU | Có | `measure_cpu_latency.py`, `sparse_inference.py` | Kernel dense và kernel sparse CSR, bảng ở mục 1 |
| 4c. Accuracy CIFAR-10 | Có | `common.py` → `evaluate()` | Trước và sau fine-tune ở mỗi vòng |
| So sánh `torch.nn.utils.prune.global_unstructured` | Có | `compare_torch_prune.py` | One-shot, iterative, iterative + fine-tune, bảng ở mục 3 |

## Các file cần xem

### `pruner.py` — pruner viết từ đầu

Đây là file chính của bài.

```python
from pruner import GlobalMagnitudePruner

pruner = GlobalMagnitudePruner(model, sparsity=0.5)
pruner.prune()                   # compute_masks + apply_masks
pruner.register_grad_hooks()     # khi fine-tune: gradient tại vị trí bị cắt = 0
...
optimizer.step(); pruner.apply_masks()   # áp lại mask, tránh momentum/weight decay làm weight "sống lại"
print(pruner.stats())
```

| Hàm | Dùng để làm gì |
|---|---|
| `compute_masks(sparsity)` | Gom \|w\| toàn cục, sort, cắt bottom k%. Weight đã bị cắt ở vòng trước có score −1 nên luôn bị cắt tiếp (mask đơn điệu) |
| `apply_masks()` | `w ← w * mask` |
| `prune(sparsity)` | `compute_masks` + `apply_masks`, trả về thống kê |
| `register_grad_hooks()` | Hook nhân gradient với mask |
| `stats()` | Sparsity theo layer, trên phần prune được, trên toàn model |
| `sparsity_schedule()` | Lịch `additive` (10, 20, 30%…) hoặc `geometric` (cắt 10% phần còn lại = ngữ nghĩa của torch) |

### `iterative_prune.py` — thí nghiệm chính

```text
Load baseline → mỗi vòng: prune tới target → eval → fine-tune 5 epoch (SGD lr 0.01, cosine) → eval
→ đo sparsity + latency → lưu checkpoint → vẽ hình
```

### Các file khác

| File | Vai trò |
|---|---|
| `common.py` | ResNet-18 cho ảnh 32×32, CIFAR-10 loader, train/eval, `measure_cpu_latency()` |
| `train_baseline.py` | Train baseline dense 30 epoch (OneCycle, SGD nesterov, AMP) |
| `sparse_inference.py` | Thay Conv2d/Linear bằng bản CSR (im2col + `torch.sparse.mm`) để đo latency kernel sparse; kiểm tra output khớp dense (sai số ~5e-7) |
| `measure_cpu_latency.py` | Đo lại latency dense/CSR trên máy local từ các checkpoint |
| `compare_torch_prune.py` | Đối chứng với `torch.nn.utils.prune` |

## Kết quả đo

Train trên Kaggle Tesla T4 (baseline 30 epoch ~25 s/epoch, tổng cả bài ~50 phút). CPU latency đo trên máy local:
Ryzen 5 7535HS, 6 threads, batch 1, trung bình 100 lần chạy. Log train: `results/kaggle_run.log`.

### 1. Iterative pruning

| Vòng | Sparsity thực tế (Conv/Linear) | Sparsity toàn model | Acc ngay sau prune | Acc sau fine-tune | CPU dense (ms) | CPU sparse CSR (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.00% | 0.00% | – | **94.12** | 16.47 | 49.84 |
| 1 | 10.00% | 9.99% | 94.10 | 93.98 | 16.46 | 47.82 |
| 2 | 20.00% | 19.98% | 94.01 | 94.12 | 16.09 | 50.72 |
| 3 | 30.00% | 29.97% | 94.04 | 94.00 | 18.26 | 46.71 |
| 4 | 40.00% | 39.97% | 93.95 | 94.03 | 15.90 | 43.54 |
| 5 | 50.00% | 49.96% | 93.86 | 94.09 | 17.10 | 42.69 |
| 6 | 60.00% | 59.95% | 93.77 | 94.30 | 16.88 | 41.15 |
| 7 | 70.00% | 69.94% | 93.43 | 94.41 | 17.45 | 40.69 |
| 8 | 80.00% | 79.93% | 88.48 | 94.07 | 16.65 | 34.01 |
| 9 | 90.00% | 89.92% | 54.92 | **94.11** | 17.19 | 27.43 |

![](results/iterative_additive.png)

Hình bên phải vẽ từ latency đo trên CPU của Kaggle (2 vCPU), nên số tuyệt đối khác bảng nhưng xu hướng giống.

**Kết luận:**
* **Sparsity thực tế khớp target tuyệt đối** trên Conv/Linear. Trên toàn model thấp hơn một chút (89.92%) vì bias và
  BatchNorm không bị prune.
* **Accuracy:** ở 90% sparsity (chỉ còn 1.12M weight khác 0), model vẫn đạt 94.11%, ngang baseline. Fine-tune là bắt
  buộc: cắt từ 80% lên 90% làm acc tụt xuống 54.92%, và 5 epoch fine-tune kéo lại 94.11%. Các vòng 6–7 nhích hơn
  baseline (94.3–94.4%) là do được train thêm tổng cộng 45 epoch, không phải do pruning làm model tốt lên.
* **CPU inference time:** kernel dense **không nhanh hơn** (~16–17 ms ở mọi mức), vì số 0 vẫn được nhân. Kernel CSR
  giảm theo sparsity (49.8 → 27.4 ms) nhưng vẫn chậm hơn dense 1.6× ngay cả ở 90%. Unstructured pruning giảm số
  tham số khác 0 nhưng không tự tăng tốc. Muốn nhanh thật cần structured pruning (cắt channel), mẫu 2:4 trên GPU
  Ampere, hoặc runtime sparse chuyên dụng ở sparsity rất cao.

### 2. Sparsity từng layer ở vòng 9 (global pruning)

| Layer | Số weight | Sparsity |
|---|---:|---:|
| conv1 (stem) | 1,728 | 11.92% |
| layer1.* | 36,864 mỗi layer | 45–52% |
| layer2.* | 73,728–147,456 | 48–59% |
| layer3.* | 294,912–589,824 | 60–80% |
| layer4.0.conv1 | 1,179,648 | 93.19% |
| layer4.0.conv2 / layer4.1.conv1 / layer4.1.conv2 | 2,359,296 mỗi layer | 99.43% / 99.66% / 99.74% |
| fc | 5,120 | 6.27% |

Vì ngưỡng cắt là chung cho toàn model, các layer to và dư thừa (layer4, chiếm 75% số weight) bị cắt gần hết, còn layer
nhỏ và nhạy (conv đầu, fc cuối) gần như được giữ nguyên. Đây là ưu điểm của global so với cắt đều k% mỗi layer.
Chi tiết trong `results/iterative_additive.json`.

### 3. So sánh với `torch.nn.utils.prune.global_unstructured`

Số liệu trong `results/compare_torch_prune.json`.

**One-shot, không fine-tune, từ cùng baseline 94.12%:**

| Sparsity | Ours | torch | Phần tử khác | IoU tập bị cắt | Acc ours | Acc torch |
|---:|---:|---:|---:|---:|---:|---:|
| 10% | 10.000% | 10.000% | 0 | 1.0 | 94.10 | 94.10 |
| 30% | 30.000% | 30.000% | 0 | 1.0 | 94.13 | 94.13 |
| 50% | 50.000% | 50.000% | 0 | 1.0 | 93.93 | 93.93 |
| 70% | 70.000% | 70.000% | 0 | 1.0 | 85.75 | 85.75 |
| 90% | 90.000% | 90.000% | 0 | 1.0 | 10.00 | 10.00 |

**Iterative 5 vòng, không fine-tune:**

| Vòng | Ours additive | Ours geometric | torch gọi lặp `amount=0.1` | torch quy đổi amount | Ours additive vs torch quy đổi |
|---:|---:|---:|---:|---:|---:|
| 1 | 10.00% | 10.00% | 10.00% | 10.00% | 0 phần tử khác |
| 2 | 20.00% | 19.00% | 19.00% | 20.00% | 0 |
| 3 | 30.00% | 27.10% | 27.10% | 30.00% | 1 |
| 4 | 40.00% | 34.39% | 34.39% | 40.00% | 1 |
| 5 | 50.00% | 40.95% | 40.95% | 50.00% | 1 |

**Iterative + fine-tune 5 epoch (lịch 10 → 50%):**

| Vòng | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|
| Ours | 94.02 | 94.18 | 94.20 | 94.13 | 94.25 |
| torch | 94.02 | 94.18 | 94.20 | 94.17 | 94.42 |

**Kết luận: kết quả có khác không?**

| Khía cạnh | Kết quả |
|---|---|
| Thuật toán | **Giống.** Cả hai xếp hạng \|w\| toàn cục và cắt `round(sparsity × N)` phần tử nhỏ nhất. One-shot cho mask trùng 100% và accuracy giống hệt |
| Ngữ nghĩa khi gọi lặp | **Khác.** `amount` của torch tính trên phần weight **còn lại**: gọi 5 lần `amount=0.1` ra 40.95%, không phải 50%. Muốn đúng lịch "+10% mỗi vòng" phải quy đổi `amount_r = 0.1 / (1 − s_{r−1})` |
| Làm tròn | torch làm tròn `amount × số weight còn lại` mỗi vòng, bài này làm tròn `target × N`. Lệch tối đa **1 phần tử trên 11.16 triệu** |
| Có fine-tune | Vòng 1–3 giống hệt; vòng 4–5 lệch ≤ 0.17%, nằm trong mức nhiễu (sai khác 1 phần tử + cuDNN/AMP không tất định) |
| Cài đặt | torch thêm `weight_orig` + buffer `weight_mask` và tính lại `weight = weight_orig * mask` bằng forward pre-hook ở mỗi forward (tốn thêm bộ nhớ; cần `prune.remove` để gỡ). Bài này ghi số 0 thẳng vào `weight`, model vẫn là `nn.Module` bình thường |

## Cách chạy

```powershell
$env:PYTHONIOENCODING='utf-8'
pip install -r requirements.txt

# kiểm tra nhanh pruner
python pruner.py

# đầy đủ (nên chạy trên GPU; trên CPU ~14 phút / epoch)
python train_baseline.py --epochs 30
python iterative_prune.py --baseline checkpoints/baseline.pt --step 0.1 --rounds 9 --epochs-per-round 5
python compare_torch_prune.py --baseline checkpoints/baseline.pt --rounds 5 --finetune-epochs 5

# đo CPU latency trên máy local từ checkpoint
python measure_cpu_latency.py                       # batch 1
python measure_cpu_latency.py --batch-sizes 1,64    # CSR ở batch 64 rất chậm (~12–16 s / forward)
```

Script chạy toàn bộ trên Kaggle/Colab: `../gpu_jobs/run_42_43.sh`. CIFAR-10 được torchvision tải vào `data/` ở lần đầu.
