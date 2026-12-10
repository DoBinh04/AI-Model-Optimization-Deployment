# Kết quả benchmark

GPU: NVIDIA GeForce RTX 3090 | vLLM: -


## 1. KV cache (HF, bs=1)

| Config | Batch | Output tok/s | tok/s / request | Speedup vs đầu nhóm | Ghi chú |
|---|---|---|---|---|---|
| hf_nocache | 1 | 39.6 | 39.6 | x1.00 | TTFT 26ms |
| hf_cache | 1 | 38.7 | 38.7 | x0.98 | TTFT 28ms |

## 2. Attention (HF, bs=1)

| Config | Batch | Output tok/s | tok/s / request | Speedup vs đầu nhóm | Ghi chú |
|---|---|---|---|---|---|
| hf_eager | 1 | 31.3 | 31.4 | x1.00 | TTFT 35ms |
| hf_cache | 1 | 38.7 | 38.7 | x1.23 | TTFT 28ms |
| hf_fa2 | 1 | 35.0 | 35.0 | x1.12 | TTFT 37ms |

## 2. Attention backend (vLLM)

| Config | Batch | Output tok/s | tok/s / request | Speedup vs đầu nhóm | Ghi chú |
|---|---|---|---|---|---|
| vllm_triton | 1 | 219.6 | 219.6 | x1.00 |  |
| vllm_triton | 8 | 1374.7 | 171.8 | x1.00 |  |
| vllm_triton | 32 | 4777.4 | 149.3 | x1.00 |  |
| vllm_flashinfer | 1 | 210.4 | 210.4 | x0.96 |  |
| vllm_flashinfer | 8 | 1370.1 | 171.3 | x1.00 |  |
| vllm_flashinfer | 32 | 4498.2 | 140.6 | x0.94 |  |
| vllm_flash_attn | 1 | 204.3 | 204.3 | x0.93 |  |
| vllm_flash_attn | 8 | 1331.2 | 166.4 | x0.97 |  |
| vllm_flash_attn | 32 | 4471.9 | 139.7 | x0.94 |  |

## 3. Prefix caching (vLLM, shared system prompt)

| Config | Batch | Output tok/s | tok/s / request | Speedup vs đầu nhóm | Ghi chú |
|---|---|---|---|---|---|
| vllm_prefix_off | 1 | 167.5 | 167.5 | x1.00 |  |
| vllm_prefix_off | 8 | 424.3 | 53.0 | x1.00 |  |
| vllm_prefix_off | 32 | 750.2 | 23.4 | x1.00 |  |
| vllm_prefix_on | 1 | 199.3 | 199.3 | x1.19 |  |
| vllm_prefix_on | 8 | 613.7 | 76.7 | x1.45 |  |
| vllm_prefix_on | 32 | 1981.0 | 61.9 | x2.64 |  |

## 3. Dung lượng KV cache (vLLM, bs=32)

| Config | Batch | Output tok/s | tok/s / request | Speedup vs đầu nhóm | Ghi chú |
|---|---|---|---|---|---|
| vllm_kv_large | 32 | 4785.6 | 149.6 | x1.00 |  |
| vllm_kv_small | 32 | 4772.1 | 149.1 | x1.00 |  |
| vllm_kv_small_128blk | 32 | 3421.9 | 106.9 | x0.72 |  |

## 4. Spec decoding — chat

| Config | Batch | Output tok/s | tok/s / request | Speedup vs đầu nhóm | Ghi chú |
|---|---|---|---|---|---|
| vllm_nospec_chat | 1 | 204.5 | 204.5 | x1.00 |  |
| vllm_nospec_chat | 8 | 1373.2 | 171.7 | x1.00 |  |
| vllm_nospec_chat | 32 | 4759.9 | 148.7 | x1.00 |  |
| vllm_spec_ngram_chat | 1 | 197.3 | 197.3 | x0.96 | accept 4%, 1.20 tok/step |
| vllm_spec_ngram_chat | 8 | 1181.9 | 147.7 | x0.86 | accept 4%, 1.20 tok/step |
| vllm_spec_ngram_chat | 32 | 2257.6 | 70.5 | x0.47 | accept 4%, 1.20 tok/step |
| vllm_spec_draft_chat | 1 | 221.1 | 221.1 | x1.08 | accept 51%, 3.57 tok/step |
| vllm_spec_draft_chat | 8 | 1248.1 | 156.0 | x0.91 | accept 51%, 3.57 tok/step |
| vllm_spec_draft_chat | 32 | 2924.1 | 91.4 | x0.61 | accept 51%, 3.57 tok/step |

## 4. Spec decoding — code_edit

| Config | Batch | Output tok/s | tok/s / request | Speedup vs đầu nhóm | Ghi chú |
|---|---|---|---|---|---|
| vllm_nospec_code_edit | 1 | 201.2 | 201.2 | x1.00 |  |
| vllm_nospec_code_edit | 8 | 1204.8 | 150.6 | x1.00 |  |
| vllm_nospec_code_edit | 32 | 3852.4 | 120.4 | x1.00 |  |
| vllm_spec_ngram_code_edit | 1 | 326.9 | 326.9 | x1.63 | accept 23%, 2.17 tok/step |
| vllm_spec_ngram_code_edit | 8 | 1279.4 | 159.9 | x1.06 | accept 23%, 2.17 tok/step |
| vllm_spec_ngram_code_edit | 32 | 3240.4 | 101.3 | x0.84 | accept 23%, 2.17 tok/step |
| vllm_spec_draft_code_edit | 1 | 301.3 | 301.4 | x1.50 | accept 86%, 5.32 tok/step |
| vllm_spec_draft_code_edit | 8 | 1627.4 | 203.4 | x1.35 | accept 86%, 5.32 tok/step |
| vllm_spec_draft_code_edit | 32 | 3285.7 | 102.7 | x0.85 | accept 86%, 5.32 tok/step |

## 4. Spec decoding (HF assisted, bs=1)

| Config | Batch | Output tok/s | tok/s / request | Speedup vs đầu nhóm | Ghi chú |
|---|---|---|---|---|---|
| hf_cache | 1 | 38.7 | 38.7 | x1.00 | TTFT 28ms |
| hf_assisted | 1 | 23.4 | 23.6 | x0.60 | TTFT 31ms |

## Online serving (bench_serving.py)

| Server config | Concurrency | tok/s | TTFT p50 (ms) | TPOT p50 (ms) | E2E mean (s) |
|---|---|---|---|---|---|
| srv_baseline_chat | 1 | 203.9 | 18 | 4.9 | 1.21 |
| srv_baseline_chat | 8 | 1355.2 | 28 | 5.6 | 1.41 |
| srv_baseline_chat | 32 | 4599.9 | 109 | 6.3 | 1.67 |
| srv_baseline_code_edit | 1 | 202.7 | 23 | 4.9 | 1.26 |
| srv_baseline_code_edit | 8 | 1333.5 | 96 | 5.6 | 1.54 |
| srv_baseline_code_edit | 32 | 4047.8 | 231 | 7.0 | 2.02 |
| srv_baseline_shared_prefix | 1 | 176.6 | 135 | 4.9 | 0.97 |
| srv_baseline_shared_prefix | 8 | 652.1 | 156 | 10.6 | 2.14 |
| srv_baseline_shared_prefix | 32 | 887.2 | 422 | 28.2 | 5.81 |
| srv_prefix_shared_prefix | 1 | 200.0 | 23 | 4.9 | 0.85 |
| srv_prefix_shared_prefix | 8 | 1130.2 | 36 | 6.6 | 1.20 |
| srv_prefix_shared_prefix | 32 | 2462.1 | 106 | 9.8 | 1.76 |
| srv_spec_draft_chat | 1 | 179.0 | 36 | 5.6 | 1.37 |
| srv_spec_draft_chat | 8 | 1093.4 | 58 | 6.8 | 1.74 |
| srv_spec_draft_chat | 32 | 2287.4 | 124 | 12.5 | 3.16 |
| srv_spec_ngram_code_edit | 1 | 255.1 | 23 | 4.0 | 1.00 |
| srv_spec_ngram_code_edit | 8 | 1533.5 | 40 | 4.8 | 1.27 |
| srv_spec_ngram_code_edit | 32 | 2359.3 | 93 | 11.7 | 3.20 |