#!/usr/bin/env bash
set -euo pipefail

# Stage-2 GSPO RLVR with ms-swift on hard samples (L2/L3/L4 + negative + is_total_valid)
# Uses custom BTC reward plugin or TRL Dr. GRPO (python -m src.train.train_grpo)
ADAPTER_DIR="${1:-outputs/ms_swift_qwen3_vl_2b_sft/adapter}"
HARD_JSONL="${2:-data/full_train/train_hard_grpo.jsonl}"
OUTPUT_DIR="${3:-outputs/ms_swift_qwen3_vl_2b_gspo}"

CUDA_VISIBLE_DEVICES=0 \
MAX_PIXELS=$((1024 * 32 * 32)) \
swift rlhf \
  --rlhf_type gspo \
  --model Qwen/Qwen3-VL-2B-Instruct \
  --adapters "${ADAPTER_DIR}" \
  --train_type lora \
  --torch_dtype bfloat16 \
  --dataset "${HARD_JSONL}" \
  --num_generations 4 \
  --max_completion_length 1536 \
  --learning_rate 1e-5 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 8 \
  --num_train_epochs 1 \
  --beta 0.02 \
  --freeze_vit true \
  --freeze_aligner true \
  --output_dir "${OUTPUT_DIR}"
