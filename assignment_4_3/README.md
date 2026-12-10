# Assignment 4.3 — Knowledge Distillation từ đầu (ResNet34 → CNN 3 lớp, CIFAR-10)

## Kết quả nhanh

Đã hoàn thành toàn bộ 3 yêu cầu của bài và bonus intermediate feature distillation.

```text
Teacher ResNet34 (ImageNet pretrained, fine-tune CIFAR-10):  96.52%   21.29M params
Student CNN 3 lớp, không KD:                                 87.08%    2.32M params (1/9.2)
Student CNN 3 lớp, có KD (T=4, α=0.7):                       90.06%   (+2.98%)
Grid T × α tốt nhất: T=5, α=0.7 → 89.96% (+2.80%)
```

Train trên **Kaggle Tesla T4**, tổng ~2 giờ 10 phút. Số liệu chi tiết nằm trong `results/`.

## Bài làm đáp ứng yêu cầu nào?

| Yêu cầu đề bài | Đã làm | Nằm ở đâu | Kết quả / cách kiểm tra |
|---|---|---|---|
| Teacher: ResNet34 pretrained ImageNet | Có | `models.py` → `TeacherWrapper`; `train_teacher.py` | Fine-tune 10 epoch trên CIFAR-10: 96.52% |
| Student: CNN 3 lớp, ~1/10 số params | Có | `models.py` → `StudentCNN` | 2.32M params = 1/9.2 teacher |
| 1. `distillation_loss(student_logits, teacher_logits, targets, T, alpha)` | Có | `losses.py` → `distillation_loss()` | `python losses.py`: khớp `F.kl_div × T²` ở T = 1, 2, 5, 10 |
| — Soft loss: KL divergence với temperature | Có | `losses.py` | KL tự cài bằng `log_softmax`, không dùng `F.kl_div` |
| — Hard loss: CrossEntropy với nhãn thật | Có | `losses.py` | `F.cross_entropy(student_logits, targets)` |
| 2. Train student có và không có KD, so sánh accuracy | Có | `train_student.py` | 87.08% → 90.06%, bảng ở mục 2 |
| 3. Grid T ∈ {1,2,5,10} × α ∈ {0.3,0.5,0.7}, vẽ heatmap | Có | `grid_search.py`, `plot_heatmap.py` | `results/grid_heatmap.png`, bảng ở mục 3 |
| Bonus: intermediate feature distillation | Có, 2 cách | `losses.py` → `fitnet_loss()`, `attention_transfer_loss()`; `models.py` → `FeatureAdapter` | KD+FitNet 89.69%, KD+AT 89.84% |

## Các file cần xem

### `losses.py` — hàm loss chính của bài

```python
from losses import distillation_loss

loss = distillation_loss(student_logits, teacher_logits, targets, T=4.0, alpha=0.7)
```

```text
L = α · T² · KL( softmax(z_t / T) ‖ softmax(z_s / T) )  +  (1 − α) · CE(z_s, y)
KL(p‖q) = Σ_i p_i (log p_i − log q_i)        # tính bằng log_softmax cho ổn định số
```

* **T** làm mềm phân phối, để lộ "dark knowledge": lớp sai nào teacher coi là gần đúng (vd mèo ↔ chó).
* **T²**: gradient của soft loss theo logits tỉ lệ 1/T², nên nhân T² để độ lớn gradient không đổi khi đổi T.
* **α**: trọng số của soft loss. α = 0 là CE thường.

| Hàm | Dùng để làm gì |
|---|---|
| `distillation_loss()` | Soft KL @ T + hard CE |
| `fitnet_loss()` | Bonus FitNets: ‖norm(r(f_s)) − norm(f_t)‖², với r là regressor 1×1 conv |
| `attention_transfer_loss()` | Bonus AT: so sánh attention map không gian `normalize(mean_c f²)`, không cần regressor |

### `models.py` — teacher và student

| | Kiến trúc | Params |
|---|---|---|
| Teacher | ResNet34 ImageNet, fc → 10 lớp. Ảnh 32×32 được upsample lên 128 bên trong model, để layer4 còn feature 4×4 thay vì 1×1 | 21.29M |
| Student | `[conv3×3 → BN → ReLU → MaxPool] × 3` với số kênh 160 / 320 / 640 → GAP → Dropout → FC | 2.32M |

Cặp feature dùng cho bonus: student block2 (320×8×8) ↔ teacher layer3 (256×8×8), và block3 (640×4×4) ↔ layer4
(512×4×4). Regressor của FitNet chỉ dùng khi train, không tính vào params của student.

### `trainer.py` — train nhiều student cùng lúc

Mỗi batch chỉ forward teacher **một lần**, rồi dùng chung logits và feature cho mọi student. Nhờ vậy grid 13 student
chạy nhanh hơn rất nhiều so với 13 lần chạy riêng. Mọi student có cùng init, cùng thứ tự batch và augmentation, nên so
sánh công bằng.

### Các file khác

| File | Vai trò |
|---|---|
| `train_teacher.py` | Fine-tune teacher (backbone lr 0.01, head lr 0.1, OneCycle, AMP) |
| `train_student.py` | So sánh CE / KD / KD+FitNet / KD+AT |
| `grid_search.py` | Grid T × α + 1 baseline CE, có resume |
| `plot_heatmap.py` | Vẽ heatmap từ `results/grid.json` |
| `data.py` | CIFAR-10 loader, chuẩn hoá theo ImageNet vì teacher pretrained ImageNet |

## Kết quả đo

Mỗi student train 30 epoch, SGD nesterov, OneCycle lr 0.05, batch 128, AMP. Log: `results/kaggle_run.log`.

### 1. Teacher

| Model | Params | Test acc | Thời gian |
|---|---:|---:|---|
| ResNet34 ImageNet → fine-tune 10 epoch @128px | 21.29M | **96.52%** | ~41 s / epoch |

### 2. Student có và không có KD

T = 4, α = 0.7, β = 1 cho feature loss. 4 student được train song song.

| Model | Params | Tỉ lệ so với teacher | Test acc | So với không KD |
|---|---:|---:|---:|---:|
| Teacher ResNet34 | 21.29M | 1 | 96.52% | – |
| Student, không KD (CE) | 2.32M | 1/9.2 | 87.08% | – |
| **Student, KD logits** | 2.32M | 1/9.2 | **90.06%** | **+2.98** |
| Student, KD + FitNet (bonus) | 2.32M | 1/9.2 | 89.69% | +2.61 |
| Student, KD + Attention Transfer (bonus) | 2.32M | 1/9.2 | 89.84% | +2.76 |

![](results/student_compare.png)

**Kết luận:** KD giúp student nhỏ hơn 9.2 lần tăng từ 87.08% lên 90.06%, tức thu hẹp ~1/3 khoảng cách tới teacher
(9.44% → 6.46%). Đường học của các student KD nằm trên CE gần như suốt 30 epoch.

### 3. Grid T × α

12 student KD + 1 baseline CE train song song (~151 s / epoch). Baseline không KD trong lần chạy này: 87.16%.
Ngoặc là chênh lệch so với baseline.

| T \ α | 0.3 | 0.5 | 0.7 |
|---|---:|---:|---:|
| 1 | 87.36 (+0.20) | 87.31 (+0.15) | 86.86 (−0.30) |
| 2 | 87.60 (+0.44) | 87.98 (+0.82) | 88.71 (+1.55) |
| 5 | 89.16 (+2.00) | 89.54 (+2.38) | **89.96 (+2.80)** |
| 10 | 88.97 (+1.81) | 89.40 (+2.24) | 89.17 (+2.01) |

![](results/grid_heatmap.png)

**Kết luận:**
* **Temperature quan trọng nhất.** T = 1 gần như không giúp gì (−0.30 → +0.20%, trong mức nhiễu). Teacher rất tự tin
  nên softmax ở T = 1 gần one-hot, không thêm thông tin so với nhãn thật. T = 5 tốt nhất ở mọi α. T = 10 giảm nhẹ so
  với T = 5, vì phân phối quá mềm, gần đều, làm mất bớt thông tin xếp hạng giữa các lớp.
* **α:** với T ≥ 2, α lớn hơn (soft loss nhiều trọng số hơn) nhìn chung tốt hơn. Riêng T = 10, α = 0.7 thấp hơn α = 0.5
  một chút. Teacher mạnh hơn student rất nhiều (96.5% so với 87%) nên dựa nhiều vào soft target là hợp lý.

### 4. Bonus — intermediate feature distillation

| Cách | Match cái gì | Test acc | So với KD logits |
|---|---|---:|---:|
| KD logits | Chỉ logits | 90.06% | – |
| KD + FitNet | Feature block2/block3 qua regressor 1×1 → layer3/layer4 | 89.69% | −0.37 |
| KD + Attention Transfer | Attention map không gian của cùng 2 cặp | 89.84% | −0.22 |

Feature distillation **không tốt hơn** KD chỉ dùng logits trong cấu hình này (β = 1). Lý do có thể là student chỉ có 3
lớp conv, khác kiến trúc teacher quá xa. Ép feature trung gian giống teacher khi đó trở thành ràng buộc thêm, thay vì
gợi ý hữu ích. Chênh lệch giữa ba cách (~0.3%) cũng gần mức nhiễu của 1 seed. Hướng thử tiếp: giảm β (0.1–0.5) hoặc
chỉ match block3 ↔ layer4.

## Cách chạy

```powershell
$env:PYTHONIOENCODING='utf-8'
pip install -r requirements.txt

python losses.py      # kiểm tra distillation_loss khớp F.kl_div
python models.py      # in số params, shape feature

# cần GPU (T4: teacher ~7 phút, student ~35 phút, grid ~85 phút)
python train_teacher.py --epochs 10 --input-size 128
python train_student.py --epochs 30 --modes ce,kd,feat,feat_at --T 4 --alpha 0.7
python grid_search.py --epochs 30                # thiếu VRAM: --group-size 4; chạy lại sẽ resume
python plot_heatmap.py results/grid.json
```

Chạy thử nhanh pipeline: thêm `--subset 2000 --epochs 2` vào mỗi lệnh. Script chạy toàn bộ trên Kaggle/Colab:
`../gpu_jobs/run_42_43.sh`.

## Lưu ý

* Kết quả là 1 seed. CE baseline ở hai lần chạy độc lập cho 87.08% và 87.16%, lệch 0.08%. Chênh lệch dưới ~0.3%
  (cả hàng T = 1) nên coi là không khác biệt. Kết luận chính (T ∈ {5, 10} tốt hơn T ∈ {1, 2}) vượt xa mức nhiễu.
* Accuracy báo cáo là của epoch cuối. Với OneCycle, epoch cuối gần như luôn là epoch tốt nhất (chỉ KD_T5_a0.5 có best 89.55% so với final 89.54%).
* Upsample 32 → 128 chỉ áp dụng cho teacher. Student nhận ảnh 32×32 gốc.
