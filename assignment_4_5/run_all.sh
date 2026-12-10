#!/usr/bin/env bash
# Chạy toàn bộ benchmark offline rồi tổng hợp. Mỗi cấu hình chạy trong 1 process riêng (giải phóng GPU, đổi env).
#   bash run_all.sh
#   MODEL=meta-llama/Llama-3.2-3B-Instruct DRAFT=meta-llama/Llama-3.2-1B-Instruct bash run_all.sh
# Cấu hình nào lỗi (backend chưa cài, version vLLM không hỗ trợ) sẽ được bỏ qua, không dừng cả script.
set -uo pipefail

MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
DRAFT=${DRAFT:-Qwen/Qwen2.5-0.5B-Instruct}
N=${N:-64}
MAXTOK=${MAXTOK:-256}
BS=${BS:-1,8,32}
COMMON=(--model "$MODEL" --num-prompts "$N" --max-tokens "$MAXTOK" --batch-sizes "$BS")

run() { echo -e "\n>>> $*"; "$@" || echo "!!! FAILED: $*"; }

# ---------------------------------------------------------------- 1. KV cache (HF: tắt / bật)
run python bench_hf.py --name hf_nocache --model "$MODEL" --use-cache 0 --attn sdpa --max-new-tokens "$MAXTOK"
run python bench_hf.py --name hf_cache   --model "$MODEL" --use-cache 1 --attn sdpa --max-new-tokens "$MAXTOK"
# prompt ngắn thì khác biệt không rõ -> đo ms/token theo độ dài context 256..3072
run python bench_kv_scaling.py --model "$MODEL" --contexts 256,1024,2048,3072 --new-tokens 64

# ---------------------------------------------------------------- 2. Attention implementation
run python bench_hf.py --name hf_eager --model "$MODEL" --use-cache 1 --attn eager --max-new-tokens "$MAXTOK"
run python bench_hf.py --name hf_fa2   --model "$MODEL" --use-cache 1 --attn flash_attention_2 --max-new-tokens "$MAXTOK"
run python bench_vllm.py --name vllm_flash_attn --attn-backend FLASH_ATTN  "${COMMON[@]}"
run python bench_vllm.py --name vllm_flashinfer --attn-backend FLASHINFER  "${COMMON[@]}"
run python bench_vllm.py --name vllm_triton     --attn-backend TRITON_ATTN "${COMMON[@]}"   # bản vLLM cũ: XFORMERS

# ---------------------------------------------------------------- 3. KV cache trong vLLM
# 3a. prefix caching (tái dùng KV của system prompt chung)
run python bench_vllm.py --name vllm_prefix_off --workload shared_prefix --prefix-caching off "${COMMON[@]}"
run python bench_vllm.py --name vllm_prefix_on  --workload shared_prefix --prefix-caching on  "${COMMON[@]}"
# 3b. dung lượng KV cache nhỏ -> batch bị giới hạn / preemption (liên hệ Assignment 4.4).
# vLLM 0.35 dùng block 64 token: 128 block = 8192 token < 32 request x 343 token. (64 block = 4096 không khởi động được.)
run python bench_vllm.py --name vllm_kv_small_128blk --num-gpu-blocks 128 --model "$MODEL" --num-prompts "$N" \
    --max-tokens "$MAXTOK" --batch-sizes 32 --ignore-eos
run python bench_vllm.py --name vllm_kv_large --model "$MODEL" --num-prompts "$N" \
    --max-tokens "$MAXTOK" --batch-sizes 32 --ignore-eos

# ---------------------------------------------------------------- 4. Speculative decoding
for WL in chat code_edit; do
  run python bench_vllm.py --name vllm_nospec_$WL     --workload $WL "${COMMON[@]}"
  run python bench_vllm.py --name vllm_spec_ngram_$WL --workload $WL --spec ngram "${COMMON[@]}"
  run python bench_vllm.py --name vllm_spec_draft_$WL --workload $WL --spec draft --draft-model "$DRAFT" "${COMMON[@]}"
done
run python bench_hf.py --name hf_assisted --model "$MODEL" --use-cache 1 --attn sdpa \
    --assistant-model "$DRAFT" --max-new-tokens "$MAXTOK"

# ---------------------------------------------------------------- 5. Tổng hợp
run python summarize.py
