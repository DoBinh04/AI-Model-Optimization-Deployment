#!/usr/bin/env bash
# Host model bằng vLLM OpenAI-compatible server.
#   bash serve.sh baseline        # KV cache (PagedAttention) + FlashAttention backend mặc định
#   bash serve.sh prefix          # + automatic prefix caching
#   bash serve.sh flashinfer      # đổi attention backend
#   bash serve.sh spec_ngram      # + speculative decoding (n-gram / prompt lookup)
#   bash serve.sh spec_draft      # + speculative decoding với draft model 0.5B
#   bash serve.sh all             # prefix caching + FlashAttention + spec draft
set -euo pipefail

MODE=${1:-baseline}
MODEL=${MODEL:-Qwen/Qwen2.5-1.5B-Instruct}
DRAFT=${DRAFT:-Qwen/Qwen2.5-0.5B-Instruct}
PORT=${PORT:-8000}
K=${K:-5}

ARGS=(--port "$PORT" --gpu-memory-utilization 0.85 --max-model-len 4096 --served-model-name llm)
# vLLM bản mới (đã kiểm tra 0.35): backend chọn bằng --attention-backend (biến VLLM_ATTENTION_BACKEND đã bị bỏ).
# Prefix caching BẬT mặc định trong V1 -> các mode không phải "prefix" tắt rõ ràng để so sánh công bằng.
SPEC_DRAFT="{\"method\": \"draft_model\", \"model\": \"$DRAFT\", \"num_speculative_tokens\": $K}"
SPEC_NGRAM="{\"method\": \"ngram\", \"num_speculative_tokens\": $K, \"prompt_lookup_max\": 4, \"prompt_lookup_min\": 1}"

case "$MODE" in
  baseline)    ARGS+=(--attention-backend FLASH_ATTN --disable-prefix-caching) ;;
  prefix)      ARGS+=(--attention-backend FLASH_ATTN --enable-prefix-caching) ;;
  flashinfer)  ARGS+=(--attention-backend FLASHINFER --disable-prefix-caching) ;;
  triton)      ARGS+=(--attention-backend TRITON_ATTN --disable-prefix-caching) ;;
  spec_ngram)  ARGS+=(--attention-backend FLASH_ATTN --disable-prefix-caching --speculative-config "$SPEC_NGRAM") ;;
  spec_draft)  ARGS+=(--attention-backend FLASH_ATTN --disable-prefix-caching --speculative-config "$SPEC_DRAFT") ;;
  all)         ARGS+=(--attention-backend FLASH_ATTN --enable-prefix-caching --speculative-config "$SPEC_DRAFT") ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac

echo "MODE=$MODE MODEL=$MODEL ARGS=${ARGS[*]}"
exec vllm serve "$MODEL" "${ARGS[@]}"
