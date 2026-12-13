#!/usr/bin/env bash
set -euo pipefail

# Smoke-test LoRA adapter on vLLM the exact way BTC grades Chung Khao submissions
ADAPTER_PATH="${1:-outputs/qwen3_vl_2b_sft/adapter}"
PORT="${2:-8000}"

vllm serve Qwen/Qwen3-VL-2B-Instruct \
  --dtype bfloat16 \
  --enable-lora \
  --max-lora-rank 64 \
  --lora-modules "qwen3-vl-ocr=${ADAPTER_PATH}" \
  --max-model-len 8192 \
  --port "${PORT}"
