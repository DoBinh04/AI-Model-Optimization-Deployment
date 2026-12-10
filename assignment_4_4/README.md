# Assignment 4.4 — Simplified KV Cache Manager (PagedAttention-style) bằng Python/NumPy

## Kết quả nhanh

Đã hoàn thành toàn bộ 4 yêu cầu của bài và 2 phần mở rộng (serving động có preemption, chia sẻ block bằng fork /
prefix caching). Kiểm thử:

```text
python -m pytest -q test_kv_cache.py
6 passed
```

```text
10 request đồng thời (100–2000 token):  utilization naive 48.4%  →  paged 99.2%
Cùng 8 GiB KV cache:                     naive 8 request          →  paged 15.1 request (×1.89)
```

Không cần GPU. Bộ nhớ KV được mô phỏng bằng NumPy array, số byte "GPU" được quy đổi theo **Llama-2-7B**:
2 × 32 layer × 32 head × 128 dim × 2 byte = **512 KiB / token**. Số liệu chi tiết nằm trong `results/summary.json`.

## Bài làm đáp ứng yêu cầu nào?

| Yêu cầu đề bài | Đã làm | Nằm ở đâu | Kết quả / cách kiểm tra |
|---|---|---|---|
| 1. `BlockTable`: mapping logical_block → physical_block | Có | `block_table.py` → `BlockTable` | `slot_of(pos)` → (physical block, offset); test `test_block_table_mapping` |
| 2. `KVCacheManager`: allocate / free / share block giữa nhiều sequence | Có | `kv_cache_manager.py` → `BlockAllocator`, `KVCacheManager` | allocate nguyên tử, `append_slot`, `free`, `fork` + copy-on-write, prefix caching; 5 test |
| 3. Simulate 10 request đồng thời, độ dài ngẫu nhiên 100–2000 token | Có | `simulate.py` → `exp_concurrent()` | Ghi K/V thật vào NumPy pool, đọc lại khớp từng byte |
| 4a. Đo memory utilization so với naive pre-allocation | Có | `naive_cache.py`, `simulate.py` | 48.4% so với 99.2%, mục 1 |
| 4b. Số request vừa cùng GPU memory | Có | `simulate.py` → `exp_capacity()` | 8 so với 15.1, mục 2 |
| Mở rộng: serving động, preemption | Có | `simulate.py` → `simulate_serving()` | Số decode step ít hơn ×2.02, mục 3 |
| Mở rộng: share block (fork, prefix caching) | Có | `simulate.py` → `exp_sharing()` | Mục 4 |

## Các file cần xem

### `block_table.py` — bảng trang của một sequence

```text
token thứ pos  →  logical block = pos // block_size,  offset = pos % block_size
               →  physical block = table[logical block]
```

Các physical block không cần nằm liên tiếp, nên không có external fragmentation. Giống page table trong hệ điều hành.

### `kv_cache_manager.py` — file chính của bài

```text
                 BlockTable (seq A)            physical KV pool  kv[num_blocks, 2, L, block_size, H, D]
 logical 0  ──────────────► physical 7         ┌────┬────┬────┬────┬────┬────┬────┬────┐
 logical 1  ──────────────► physical 2         │ 0  │ 1  │ 2A │ 3  │ 4B │ 5  │ 6  │ 7A,B│ ...
 logical 2  ──────────────► physical 4 (B)     └────┴────┴────┴────┴────┴────┴────┴────┘
                                                ref_count[7] = 2  (A và B share prefix)
```

| Hàm | Dùng để làm gì |
|---|---|
| `BlockAllocator` | Free list + reference count cho physical block |
| `allocate(seq, prompt)` | Cấp `ceil(prompt / block_size)` block. Kiểm tra đủ chỗ trước nên nguyên tử. Nếu bật prefix caching: block đầy ở đầu prompt được hash theo chuỗi `h_i = hash(h_{i−1}, tokens_i)`, trùng hash thì dùng lại block (ref + 1) |
| `append_slot(seq)` | Mỗi decode step. Chỉ cấp block mới khi block cuối đã đầy, nên lãng phí tối đa `block_size − 1` slot / sequence. Block cuối đang share (ref > 1) thì **copy-on-write** trước khi ghi |
| `fork(parent, child)` | Parallel sampling / beam search: child dùng chung mọi block của cha (ref + 1) |
| `free(seq)` | Giảm ref; block về free list khi ref = 0 |
| `write_kv()`, `write_prompt_kv()`, `gather_kv()` | Ghi K/V vào đúng (block, offset), gom lại thành tensor liên tục để kiểm tra |
| `check_invariants()` | ref_count bằng số lần block xuất hiện trong mọi block table; free list không trùng |
| `usage()` | Số block dùng, slot đã cấp, slot có dữ liệu, utilization, bytes quy đổi |

### Các file khác

| File | Vai trò |
|---|---|
| `naive_cache.py` | Baseline: mỗi request được cấp ngay một vùng liên tục `max_seq_len = 2048` slot |
| `simulate.py` | Chạy 4 thí nghiệm, in bảng, lưu `results/summary.json` và hình |
| `test_kv_cache.py` | Unit test: mapping, round-trip dữ liệu, allocate nguyên tử, fork + CoW, prefix caching, naive |

## Kết quả đo

Lệnh `python simulate.py` (seed 0, block 16, budget 8 GiB) chạy trong vài giây trên CPU. Log: `results_run_log.txt`.

### 1. 10 request đồng thời

Độ dài tổng ngẫu nhiên 100–2000 token. Prompt chiếm 20–80%, phần còn lại sinh từng token.

| rid | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prompt | 621 | 294 | 167 | 98 | 674 | 659 | 803 | 378 | 187 | 1103 |
| output | 1096 | 1016 | 76 | 33 | 383 | 594 | 361 | 1499 | 662 | 626 |
| tổng | 1717 | 1310 | 243 | 131 | 1057 | 1253 | 1164 | 1877 | 849 | 1729 |

Cùng ngân sách 10 × 2048 slot = 10 GiB, chạy 1499 decode step:

| | Naive pre-allocation | Paged (BlockTable) |
|---|---:|---:|
| Peak memory cấp phát | 10.00 GiB | **3.74 GiB** |
| KV thực sự cần lúc đỉnh | 3.71 GiB | 3.71 GiB |
| Utilization trung bình (dùng / cấp phát) | 48.4% | **99.2%** |

![](results/concurrent_memory.png)

**Kết luận:**
* Paged chỉ lãng phí phần trống ở block cuối mỗi sequence, tối đa 10 × 15 slot ≈ 75 MiB. Peak 3.74 GiB so với 3.71 GiB
  thực cần.
* Naive giữ 2048 slot cho mỗi request tới khi request kết thúc. Lúc đầu utilization chỉ ~24%, vì mới có prompt.
* **Đúng đắn:** K/V ngẫu nhiên được ghi cho từng token qua block table rồi `gather_kv` đọc lại. Khớp **từng byte** ở
  cả 10 sequence. `check_invariants()` pass mỗi 100 step. Free hết thì mọi block quay lại free list (không rò rỉ).

### 2. Cùng GPU memory thì vừa bao nhiêu request?

8 GiB = 16384 slot, lặp 200 lần với độ dài ngẫu nhiên.

| | Naive | Paged | Exact (cấp đúng từng token, cận trên) |
|---|---:|---:|---:|
| Số request vừa | 8 (cố định = 16384 // 2048) | **15.1 ± 2.0** (min 10, max 20) | 15.2 |
| So với naive | ×1.00 | **×1.89** | ×1.90 |

Paged đặt đủ block cho độ dài cuối của mỗi request (giả định xấu nhất). Kết quả chỉ kém cận trên 0.1 request, vì phần
làm tròn lên block 16 token rất nhỏ. Mức tăng phụ thuộc phân phối độ dài: request càng ngắn so với `max_seq_len` thì
lợi càng nhiều.

### 3. Mở rộng — serving động

200 request vào hàng đợi, scheduler FCFS. Hết block thì preempt request mới nhất (giải phóng, sau đó recompute).

| | Decode steps | Batch trung bình | Batch max | Preemptions | Tokens / step |
|---|---:|---:|---:|---:|---:|
| Naive | 13560 | 7.9 | 8 | 0 | 7.9 |
| Paged | **6710** | **15.9** | 24 | 127 | 15.9 |

Paged xong với số step ít hơn ×2.02. Giả định mỗi decode step tốn thời gian như nhau và bỏ qua chi phí recompute,
nên đây là cận trên.

### 4. Mở rộng — chia sẻ block

| Kịch bản | Naive | Paged, không share | Paged, share |
|---|---:|---:|---:|
| Parallel sampling: prompt 1000, n = 4, output 300 | 4.00 GiB | 2.56 GiB | **1.11 GiB** (fork, 3 lần copy-on-write) |
| Prefix caching: system prompt 512, 10 user × 100–500 token, output 200 | – | 4.98 GiB | **2.73 GiB** |

![](results/capacity_serving_sharing.png)

* Fork: prompt chỉ lưu 1 lần. Ba nhánh đầu copy-on-write block cuối (đang dở), nhánh thứ tư dùng lại block gốc vì lúc
  đó ref = 1.
* Prefix caching: 32 block đầy của system prompt được dùng lại cho 9 user sau, nên 9 × 512 = **4608 token** không cần
  prefill lại.

## Cách chạy

```powershell
pip install -r requirements.txt          # numpy, matplotlib, pytest

python -m pytest -q test_kv_cache.py
python simulate.py                       # 10 request, 100–2000 token, block 16, budget 8 GiB, Llama-2-7B

# tuỳ chọn
python simulate.py --block-size 32 --budget-gib 16 --model llama3-8b   # GQA: 128 KiB/token
python simulate.py --no-verify --no-plot --trials 1000                 # nhanh, không ghi dữ liệu KV thật
```

Output: bảng in ra terminal, `results/summary.json`, `results/concurrent_memory.png`,
`results/capacity_serving_sharing.png`.
