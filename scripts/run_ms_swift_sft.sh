#!/usr/bin/env bash
set -euo pipefail

# Alternative ms-swift SFT command with built-in DFT + LoRA+ + Qwen3-VL support
# Requires: pip install "ms-swift[llm]" -U
TRAIN_JSONL="${1:-data/full_train/train_sft.jsonl}"
OUTPUT_DIR="${2:-outputs/ms_swift_qwen3_vl_2b_sft}"

CUDA_VISIBLE_DEVICES=0 \
MAX_PIXELS=$((1024 * 32 * 32)) \
swift sft \
  --model Qwen/Qwen3-VL-2B-Instruct \
  --train_type lora \
  --torch_dtype bfloat16 \
  --dataset "${TRAIN_JSONL}" \
  --num_train_epochs 2 \
  --per_device_train_batch_size 2 \
  --gradient_accumulation_steps 8 \
  --learning_rate 5e-5 \
  --lora_rank 32 \
  --lora_alpha 64 \
  --lora_dropout 0.05 \
  --lora_lr_ratio 4 \
  --freeze_vit true \
  --freeze_aligner true \
  --target_modules q_proj k_proj v_proj o_proj gate_proj up_proj down_proj \
  --enable_dft_loss true \
  --neftune_noise_alpha 5 \
  --max_length 4096 \
  --packing false \
  --warmup_ratio 0.05 \
  --save_steps 200 \
  --logging_steps 10 \
  --output_dir "${OUTPUT_DIR}"
