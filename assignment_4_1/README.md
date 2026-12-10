# Assignment 4.1 — Linear Quantizer bằng NumPy

## Kết quả nhanh

Đã hoàn thành toàn bộ 5 yêu cầu của bài và bonus PTQ. Kiểm thử hiện tại:

```text
python verify_quantizer.py
TỔNG: 149 PASS, 0 FAIL
```

Model dùng là **GPT-2 small**. Kết quả benchmark chi tiết nằm trong
`results.json`.

## Bài làm đáp ứng yêu cầu nào?

| Yêu cầu đề bài | Đã làm | Nằm ở đâu | Kết quả / cách kiểm tra |
|---|---|---|---|
| 1. `quantize(tensor, bits=8)` trả `(quantized_int, scale, zero_point)` | Có | `quantizer.py` → `quantize()` | Có INT8/INT4, symmetric/asymmetric, per-tensor/per-channel |
| 2. `dequantize(quantized_int, scale, zero_point)` trả FP32 | Có | `quantizer.py` → `dequantize()` | Được đối chiếu với PyTorch trong test A3 |
| 3. Apply lên linear layer ResNet hoặc GPT-2 small | Có, GPT-2 small | `quant_gpt2.py` → `QuantConv1D`, `quantize_model()` | Thay toàn bộ 48 linear-like `Conv1D` trong GPT-2 |
| 4. Đo size, latency, accuracy drop/PPL | Có | `run_experiments.py` | Có bảng size, latency và PPL bên dưới |
| 5. So sánh symmetric và asymmetric | Có | `run_experiments.py`, `results.json` | Có bảng W8/W4 và W8A8 bên dưới |
| Bonus: PTQ calibration 100 samples | Có | `quant_gpt2.py` → `ActObserver`; `run_experiments.py` → `calibrate()` | Có static PTQ min-max và percentile trên 100 samples |

## Các file cần xem

### `quantizer.py` — quantizer viết từ đầu bằng NumPy

Đây là file chính của bài. Không gọi `torch.quantization`.

```python
from quantizer import quantize, dequantize

q, scale, zero_point = quantize(tensor, bits=8, symmetric=False)
x_hat = dequantize(q, scale, zero_point)
```

| Hàm | Dùng để làm gì |
|---|---|
| `quantize()` | FP32 → integer; tự tính scale và zero-point |
| `dequantize()` | Integer → FP32 gần đúng |
| `compute_qparams()` | Tính scale và zero-point từ min/max |
| `quantize_with()` | Quantize bằng scale/zero-point đã có; dùng cho static PTQ |
| `fake_quantize()` | Quantize rồi dequantize ngay để mô phỏng sai số |
| `int_matmul()` | Mô phỏng INT8 activation × INT8 weight → INT32 accumulation |
| `pack_int4()` | Đóng gói 2 giá trị INT4 vào 1 byte để đo size đúng |

### `quant_gpt2.py` — gắn quantizer vào GPT-2

GPT-2 dùng lớp `Conv1D`, nhưng phép tính vẫn là linear:

```text
output = input @ weight + bias
```

`QuantConv1D` thay layer gốc bằng layer có weight đã quantize. Có 4 chế độ:

| Chế độ | Ý nghĩa |
|---|---|
| `None` | Weight-only: chỉ quantize weight, activation giữ FP32 |
| `dynamic` | Mỗi input tự tính activation scale rồi quantize |
| `calib` | Chạy FP32 và ghi lại min/max activation |
| `static` | Dùng scale activation cố định lấy từ calibration |

`quantize_model()` tự động thay tất cả 48 `Conv1D` của GPT-2. `ActObserver`
ghi range activation cho phần PTQ.

### `run_experiments.py` — chạy benchmark và tạo `results.json`

```text
Tải GPT-2 + WikiText-2
→ đo PPL/size/latency FP32
→ quantize các Conv1D theo từng cấu hình
→ đo lại PPL, size, latency
→ calibration 100 samples
→ đo static PTQ
→ lưu results.json
```

### `verify_quantizer.py` — kiểm tra code đúng hay không

File này kiểm tra quantizer với nhiều tensor và đối chiếu kết quả với PyTorch.
Nó kiểm tra qparams, quantize/dequantize, INT4 packing, INT8 matmul,
`QuantConv1D`, dynamic quantization và static PTQ.

Kết quả chạy gần nhất:

```text
TỔNG: 149 PASS, 0 FAIL
```

## Kết quả đo

Các số sau lấy từ `results.json`. Đánh giá PPL dùng 2,048 token WikiText-2;
latency là median trên CPU, batch=1, sequence length=128.

### 1. Baseline FP32

| Model | PPL | Size | Latency |
|---|---:|---:|---:|
| GPT-2 small FP32 | 24.534 | 474.7 MB | 279.0 ms |

### 2. Weight-only quantization

| Cấu hình | PPL | PPL tăng | Model size |
|---|---:|---:|---:|
| W8 symmetric, per-tensor | 28.315 | +3.781 | 231.7 MB |
| W8 asymmetric, per-tensor | 25.391 | +0.857 | 231.7 MB |
| **W8 symmetric, per-channel** | **24.553** | **+0.019** | **232.0 MB** |
| W8 asymmetric, per-channel | 24.627 | +0.093 | 232.1 MB |
| W4 symmetric, per-tensor | 6742.692 | +6718.158 | 191.2 MB |
| W4 asymmetric, per-tensor | 17518.559 | +17494.025 | 191.2 MB |
| W4 symmetric, per-channel | 37.442 | +12.908 | 191.5 MB |
| W4 asymmetric, per-channel | 31.267 | +6.733 | 191.6 MB |

**Kết luận:** W8 symmetric per-channel là lựa chọn tốt nhất trong thử nghiệm:
size giảm từ 474.7 MB xuống 232.0 MB, còn PPL chỉ tăng 0.019. W4 per-tensor
cho kết quả rất tệ; W4 per-channel tốt hơn nhưng vẫn giảm chất lượng rõ rệt.

### 3. Latency

| Cấu hình | Latency |
|---|---:|
| FP32 | 279.0 ms |
| W8 dequantize on-the-fly + FP32 matmul | 950.6 ms |
| W8A8 dynamic, mô phỏng bằng NumPy | 1331.1 ms |

Quantized version chưa nhanh hơn FP32 vì code đang mô phỏng quantization bằng
NumPy và không dùng kernel INT8 tối ưu. Phần này vẫn đáp ứng yêu cầu đo latency
và cho thấy trade-off: giảm storage, nhưng chưa tăng tốc inference.

### 4. So sánh symmetric và asymmetric

| Phần được quantize | Kết quả |
|---|---|
| Weight | W8 symmetric per-channel: PPL 24.553; W8 asymmetric per-channel: 24.627. Hai cách đều tốt, symmetric nhỉnh hơn trong thử nghiệm này. |
| Activation W8A8 dynamic | Asymmetric: PPL 25.960; symmetric: PPL 30.524. Asymmetric tốt hơn rõ rệt. |
| W4 per-channel | Asymmetric: PPL 31.267; symmetric: PPL 37.442. Asymmetric tốt hơn. |

### 5. Bonus — PTQ calibration 100 samples

Calibration được thực hiện trên 100 samples WikiText-2 train. Weight dùng W8
symmetric per-channel; activation dùng INT8 per-tensor.

| Cấu hình W8A8 | PPL | PPL tăng |
|---|---:|---:|
| Dynamic, activation asymmetric | 25.960 | +1.426 |
| Dynamic, activation symmetric | 30.524 | +5.990 |
| Static PTQ min-max, activation asymmetric | 26.075 | +1.541 |
| Static PTQ min-max, activation symmetric | 29.822 | +5.288 |
| Static PTQ percentile 99.99%, activation asymmetric | 38.181 | +13.647 |
| Static PTQ percentile 99.9%, activation asymmetric | 129.344 | +104.810 |

Kết quả tốt nhất của static PTQ là **min-max asymmetric**: PPL 26.075, gần với
dynamic quantization 25.960. Percentile trong test này cắt mất các outlier
quan trọng nên PPL xấu hơn.

## Cách chạy

```powershell
# Windows: để in tiếng Việt không lỗi encoding
$env:PYTHONIOENCODING='utf-8'

# Chạy toàn bộ kiểm thử code quantizer
python verify_quantizer.py

# Chạy benchmark GPT-2 đầy đủ (40 cửa sổ test, calibration 100 samples)
python run_experiments.py

# Chạy nhanh để kiểm tra end-to-end
python run_experiments.py --windows 2 --calib 100
```

Lần đầu chạy benchmark cần tải GPT-2 và WikiText-2 từ Hugging Face.
