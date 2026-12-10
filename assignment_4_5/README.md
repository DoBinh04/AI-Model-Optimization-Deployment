# Assignment 4.5 — Host LLM bằng vLLM: KV Cache, Flash Attention, Speculative Decoding

## Kết quả nhanh

Đã host **Qwen2.5-1.5B-Instruct** bằng vLLM (offline `LLM` API và server OpenAI-compatible `vllm serve`), so sánh
tốc độ của 3 kỹ thuật. Draft model cho speculative decoding là Qwen2.5-0.5B-Instruct (cùng tokenizer).

```text
KV cache            context 3072: không cache 162.8 ms/token → có cache 27.6 ms/token   (nhanh ×5.9)
Prefix caching      prompt 2.5k token, 32 request đồng thời: 887 → 2462 tok/s, TTFT p50 422 → 106 ms
Flash Attention     HF batch 1: eager 31.3 → sdpa 38.7 tok/s; vLLM: 3 backend chênh ≤ 7%
Speculative decode  code_edit, batch 1: 201 → 327 tok/s (n-gram, ×1.63), 301 tok/s (draft 0.5B, ×1.50)
                    batch 32: CHẬM hơn không spec (×0.47–0.85)
vLLM vs HF          batch 1: 204 vs 38.7 tok/s (×5.3); batch 32: 4472 tok/s
```

Máy chạy: **RTX 3090 24 GB** (thuê), vLLM 0.35.0, PyTorch 2.14 (CUDA 13.0), transformers 5.25.1, bf16, greedy.
Số liệu chi tiết nằm trong `results/` (mỗi cấu hình 1 file JSON, log đầy đủ ở `results/box_run.log`).

## Bài làm đáp ứng yêu cầu nào?

| Yêu cầu đề bài | Đã làm | Nằm ở đâu | Kết quả |
|---|---|---|---|
| Host 1 LLM bằng vLLM | Có, Qwen2.5-1.5B-Instruct | `serve.sh` (`vllm serve`, OpenAI API), `bench_vllm.py` (offline) | Server chạy ở mọi mode, mục 5 |
| Dùng KV Cache | Có | `bench_kv_scaling.py`, `bench_hf.py`, `bench_vllm.py --prefix-caching / --num-gpu-blocks` | Mục 1 |
| Dùng Flash Attention | Có | `bench_hf.py --attn`, `bench_vllm.py --attn-backend` | Mục 2 |
| Dùng Speculative Decoding | Có, 2 cách: n-gram và draft model | `bench_vllm.py --spec`, `serve.sh spec_*`, `bench_hf.py --assistant-model` | Mục 3 |
| So sánh tốc độ inference các phương pháp | Có | `summarize.py` → `results/summary.md`, `results/summary.png` | Các bảng bên dưới |

## Các file cần xem

| File | Vai trò |
|---|---|
| `serve.sh` | Host model bằng `vllm serve` với từng mode: `baseline`, `prefix`, `flashinfer`, `triton`, `spec_ngram`, `spec_draft`, `all` |
| `bench_serving.py` | Client async gửi request song song tới server (streaming): đo TTFT, TPOT, E2E latency, throughput |
| `bench_vllm.py` | Benchmark offline bằng `vllm.LLM`, 1 cấu hình / lần chạy; đọc acceptance rate của spec decoding từ `llm.get_metrics()` |
| `bench_hf.py` | Baseline HF transformers: KV cache bật/tắt, eager / sdpa / flash_attention_2, assisted generation |
| `bench_kv_scaling.py` | ms/token theo độ dài context, có và không có KV cache |
| `prompts.py` | Workload: `chat` (câu hỏi mở), `code_edit` (sửa code, output lặp lại input), `shared_prefix` (system prompt ~2.5k token dùng chung), `mixed` |
| `run_all.sh` | Chạy toàn bộ benchmark offline |
| `summarize.py` | Gom `results/*.json` → `results/summary.md`, `results/summary.png` |
| `../gpu_jobs/run_45.sh` | Script chạy toàn bộ trên máy GPU (cài đặt + offline + 6 lần đo qua server) |

## Kết quả đo

Thiết lập chung: 64 prompt, `max_tokens = 256`, greedy (temperature 0), `gpu_memory_utilization 0.85`,
`max_model_len 4096`, CUDA graphs bật. "tok/s" là output token / giây (tổng). "Batch 1" phản ánh tốc độ một người
dùng cảm nhận, "batch 32" phản ánh throughput của server.

### 1. KV Cache

**a) Có và không có KV cache** (HF transformers, batch 1, `bench_kv_scaling.py`, sinh 64 token):

| Độ dài context | Có cache (ms/token) | Không cache (ms/token) | Không cache chậm hơn | Output giống nhau |
|---:|---:|---:|---:|---|
| 256 | 25.4 | 25.8 | ×1.02 | Có |
| 1024 | 27.8 | 62.5 | ×2.25 | Có |
| 2048 | 27.6 | 113.1 | ×4.09 | Có |
| 3072 | 27.6 | 162.8 | **×5.91** | Có |

![](results/kv_scaling.png)

* Không có cache, mỗi bước decode phải chạy lại forward trên **toàn bộ** context, nên thời gian mỗi token tăng tuyến
  tính theo độ dài (tổng O(n²)). Có cache, mỗi bước chỉ tính 1 token mới và đọc K/V đã lưu, nên gần như không đổi
  (~27 ms).
* Với context ngắn (256 token, hoặc bài chat ~500 token: 39.6 tok/s không cache so với 38.7 tok/s có cache), hai cách
  **ngang nhau**. Lý do: model 1.5B ở batch 1 bị giới hạn bởi overhead mỗi bước (Python, launch kernel) chứ không
  phải bởi lượng tính toán; tính lại 256 token trên 3090 cũng chỉ tốn ngần ấy thời gian.

**b) Prefix caching** (vLLM, workload `shared_prefix`: mọi request dùng chung system prompt, prompt trung bình 2541 token):

| Batch | Tắt prefix cache (tok/s) | Bật prefix cache (tok/s) | Tăng |
|---:|---:|---:|---:|
| 1 | 167 | 199 | ×1.19 |
| 8 | 424 | 614 | ×1.45 |
| 32 | 750 | **1981** | **×2.64** |

Qua server (`bench_serving.py`), TTFT p50 = thời gian tới token đầu tiên:

| Concurrency | Tắt: tok/s / TTFT p50 | Bật: tok/s / TTFT p50 |
|---:|---|---|
| 1 | 177 / 135 ms | 200 / **23 ms** |
| 8 | 652 / 156 ms | 1130 / **36 ms** |
| 32 | 887 / 422 ms | 2462 / **106 ms** |

KV của system prompt chỉ được prefill **một lần**, các request sau dùng lại block đã có (cơ chế giống Assignment 4.4).
TTFT giảm 4–6 lần; throughput tăng mạnh nhất khi nhiều request cùng lúc phải prefill 2.5k token.

**c) Dung lượng KV cache** (vLLM, batch 32, `--ignore-eos`, mỗi request 87 + 256 = 343 token):

| KV cache | Số token chứa được | Throughput | So với đầy đủ |
|---|---:|---:|---:|
| Mặc định (85% VRAM) | 591,872 | 4786 tok/s | 1.00 |
| 256 block | 16,384 | 4772 tok/s | 1.00 |
| **128 block** | 8,192 | **3422 tok/s** | **0.72** |

32 request cần ~11k token KV. Với 8,192 token chỉ ~23 request chạy cùng lúc, phần còn lại phải chờ, nên throughput giảm
28.5%. Dung lượng KV cache quyết định batch size tối đa, đúng như mô phỏng ở Assignment 4.4.

### 2. Flash Attention

**HF transformers, batch 1** (workload mixed, 8 prompt):

| Attention | tok/s | TTFT | Peak memory |
|---|---:|---:|---:|
| eager (matmul + softmax thường) | 31.3 | 35 ms | 3.11 GB |
| sdpa (PyTorch fused; trên Ampere dispatch sang kernel flash) | **38.7** | 28 ms | 3.11 GB |
| flash_attention_2 (kernel FA2 từ HF Hub) | 35.0 | 37 ms | 3.11 GB |

**vLLM, các attention backend** (workload mixed, prompt trung bình 87 token):

| Backend | Batch 1 | Batch 8 | Batch 32 |
|---|---:|---:|---:|
| FLASH_ATTN (FlashAttention 2) | 204 | 1331 | 4472 |
| FLASHINFER | 210 | 1370 | 4498 |
| TRITON_ATTN | 220 | 1375 | 4777 |

* Fused attention (sdpa, FA2) nhanh hơn eager 12–24% ở HF. Peak memory bằng nhau vì context ngắn, nên ma trận
  attention đầy đủ của eager còn nhỏ.
* Trong vLLM, 3 backend chênh nhau ≤ 7%. Với prompt ngắn và model nhỏ, attention chỉ chiếm phần nhỏ thời gian mỗi bước;
  phần lớn là các lớp MLP / linear và overhead. Lợi ích chính của FlashAttention (không tạo ma trận N×N, IO-aware) thể
  hiện ở **context dài** và prefill lớn, là trường hợp bài này chưa đo riêng cho từng backend.
* So sánh vLLM với HF (cùng model, batch 1): **204 so với 38.7 tok/s (×5.3)**, nhờ CUDA graphs, kernel tối ưu và
  PagedAttention. Ở batch 32, vLLM đạt 4472 tok/s.

### 3. Speculative Decoding

k = 5 token đề xuất mỗi bước. "Acceptance" là tỉ lệ token đề xuất được target chấp nhận. "Token/bước" là số token
sinh ra mỗi lần target verify (tối đa 6 = 5 + 1 token bonus).

| Workload | Cách | Acceptance | Token/bước | Batch 1 | Batch 8 | Batch 32 |
|---|---|---:|---:|---:|---:|---:|
| chat | Không spec | – | 1.00 | 205 | 1373 | 4760 |
| chat | n-gram (prompt lookup) | 4.1% | 1.20 | 197 (×0.96) | 1182 (×0.86) | 2258 (×0.47) |
| chat | Draft 0.5B | 51.5% | 3.57 | 221 (×1.08) | 1248 (×0.91) | 2924 (×0.61) |
| code_edit | Không spec | – | 1.00 | 201 | 1205 | 3852 |
| code_edit | n-gram (prompt lookup) | 23.4% | 2.17 | **327 (×1.63)** | 1279 (×1.06) | 3240 (×0.84) |
| code_edit | Draft 0.5B | **86.5%** | **5.32** | 301 (×1.50) | **1627 (×1.35)** | 3286 (×0.85) |

HF assisted generation (draft 0.5B, batch 1, mixed): 23.4 tok/s, **chậm hơn** không spec (38.7 tok/s).

**Kết luận:**
* **Workload quyết định.** Với `code_edit` (output chép lại phần lớn code trong prompt), n-gram tìm được đoạn khớp
  ngay trong prompt nên tăng tốc ×1.63 ở batch 1 mà không cần model phụ. Với `chat` (văn bản mới), n-gram gần như không
  đoán trúng (4%) và chỉ tốn công.
* **Draft model** đoán tốt ở cả hai workload (51–87%), nhưng tăng tốc thấp hơn kỳ vọng từ số token/bước. Lý do: draft
  0.5B phải chạy tuần tự 5 bước cho mỗi lần verify. Ở kích thước này cả draft lẫn target đều bị giới hạn bởi overhead
  mỗi bước, nên một bước của draft 0.5B tốn thời gian gần bằng một bước của target 1.5B. Tỉ lệ draft/target 1/3 là quá
  lớn; với target 7–8B và draft 0.5–1B, lợi ích sẽ rõ hơn.
* **Batch lớn thì spec decoding làm chậm.** Ở batch 32, GPU đã bận tính toán; token đề xuất bị loại là phí công,
  throughput giảm còn ×0.47–0.85. Spec decoding giảm **latency cho từng người dùng** khi tải thấp, không tăng
  **throughput** khi tải cao.
* **Đúng đắn:** với `code_edit`, output greedy của cả n-gram lẫn draft **giống hệt** không spec (4/4 mẫu). Với `chat`,
  cả hai cách lệch khỏi baseline sau 42–594 ký tự, nhưng **lệch tại đúng cùng vị trí và giống hệt nhau**. Vậy nguyên
  nhân không phải token đề xuất sai, mà là sai số số học bf16: bước verify chạy target trên k + 1 token một lúc (kernel
  shape khác decode 1 token), làm đảo các token có logit gần bằng nhau (vd "Arti" ↔ "Robo").

### 4. Tổng hợp — khi nào dùng kỹ thuật nào

| Kỹ thuật | Lợi ích đo được | Khi nào có ích |
|---|---|---|
| KV cache | ×5.9 ở context 3072 | Luôn luôn; càng dài càng lợi. vLLM luôn bật |
| Prefix caching | TTFT ÷4–6, throughput ×2.6 | Nhiều request chung system prompt / few-shot / RAG context |
| Dung lượng KV cache | Ít KV hơn thì −28.5% throughput | Dành càng nhiều VRAM cho KV càng chạy được batch lớn |
| Flash Attention | +12–24% so với eager (HF); backend vLLM ≈ nhau | Context dài, prefill lớn; tiết kiệm bộ nhớ attention |
| Spec decoding n-gram | ×1.63 (code_edit, batch 1) | Output lặp lại input: sửa code, tóm tắt trích dẫn, RAG |
| Spec decoding draft | ×1.08–1.50 (batch 1) | Tải thấp, cần giảm latency; draft nhỏ hơn target nhiều lần |

### 5. Host qua server (`vllm serve` + `bench_serving.py`)

| Server mode | Workload | Concurrency | tok/s | TTFT p50 | TPOT p50 | E2E TB |
|---|---|---:|---:|---:|---:|---:|
| baseline | chat | 1 / 8 / 32 | 204 / 1355 / 4600 | 18 / 28 / 109 ms | 4.9 / 5.6 / 6.3 ms | 1.21 / 1.41 / 1.67 s |
| spec_draft | chat | 1 / 8 / 32 | 179 / 1093 / 2287 | 36 / 58 / 124 ms | 5.6 / 6.8 / 12.5 ms | 1.37 / 1.74 / 3.16 s |
| baseline | code_edit | 1 / 8 / 32 | 203 / 1334 / 4048 | 23 / 96 / 231 ms | 4.9 / 5.6 / 7.0 ms | 1.26 / 1.54 / 2.02 s |
| spec_ngram | code_edit | 1 / 8 / 32 | 255 / 1534 / 2359 | 23 / 40 / 93 ms | 4.0 / 4.8 / 11.7 ms | 1.00 / 1.27 / 3.20 s |
| baseline | shared_prefix | 1 / 8 / 32 | 177 / 652 / 887 | 135 / 156 / 422 ms | 4.9 / 10.6 / 28.2 ms | 0.97 / 2.14 / 5.81 s |
| prefix | shared_prefix | 1 / 8 / 32 | 200 / 1130 / 2462 | 23 / 36 / 106 ms | 4.9 / 6.6 / 9.8 ms | 0.85 / 1.20 / 1.76 s |

Kết quả server khớp offline về xu hướng. Với `spec_ngram` + `code_edit` qua server: ×1.26 ở concurrency 1,
×1.15 ở 8, ×0.58 ở 32 so với baseline cùng workload (TPOT p50 4.9 → 4.0 ms ở concurrency 1).

Mức tăng qua server thấp hơn offline (×1.26 so với ×1.63 ở batch 1). Log server cho 1.47 token/bước, offline 2.17.
Khác biệt có thể đến từ độ dài output: qua server mỗi request sinh đủ 256 token (tổng 16,384 = 64 × 256), còn offline
dừng ở EOS (tổng 14,712). Phần sinh thêm sau khi chép xong code là văn bản mới, n-gram khó đoán trúng, nên acceptance
trung bình giảm.

Lần đo đầu, cấu hình n-gram của server thiếu `prompt_lookup_min = 1`: 1.22 token/bước và 220 / 1283 / 2009 tok/s.
`serve.sh` đã được sửa và bảng trên là kết quả đo lại.

![](results/summary.png)

## Cách chạy

Cần Linux + NVIDIA GPU Ampere trở lên (sm80+: A10 / A100 / L4 / RTX 3090 / 4090 / H100). T4 và P100 không hỗ trợ
FlashAttention-2 và bf16.

```bash
pip install -r requirements.txt            # vllm, transformers, kernels (FA2 cho HF, không phải compile flash-attn)

# toàn bộ (offline + server), ~1.5 giờ trên RTX 3090
bash ../gpu_jobs/run_45.sh

# hoặc từng phần
bash run_all.sh && python summarize.py
python bench_kv_scaling.py --contexts 256,1024,2048,3072
bash serve.sh baseline                     # terminal 1: host model, OpenAI API ở :8000
python bench_serving.py --name srv_baseline_chat --workload chat --concurrency 1,8,32   # terminal 2
curl localhost:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "llm", "messages": [{"role": "user", "content": "Hello"}]}'
```