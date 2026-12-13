#!/usr/bin/env bash
set -euo pipefail
# usage: eval_gates.sh <report_prefix> <base_model_or_merged_dir> [adapter_dir]
# Reuses finished reports. EVAL_PARALLEL=0 runs one eval at a time (when another GPU job is active).
# EVAL_NATIVE=1 measures with the vanilla Qwen3-VL pixel limits (as served) and adds the 120-question small-image set.
PREFIX="$1"; MODEL="$2"; ADP="${3:-}"
CFG="outputs/sft/submission_config.json"
EXTRA=(); [[ -n "${ADP}" ]] && EXTRA=(--adapter-path "${ADP}")
MIN_PX=$((256 * 32 * 32)); MAX_PX=$((1024 * 32 * 32))
[[ "${EVAL_NATIVE:-0}" == "1" ]] && { MIN_PX=65536; MAX_PX=16777216; }
MIN_PX="${EVAL_MIN_PX:-$MIN_PX}"  # e.g. 262144 when the submission raises min_pixels
mkdir -p "$(dirname "${PREFIX}")"
run() {
  [[ -f "${PREFIX}_$1.records.jsonl" ]] && { echo "reuse ${PREFIX}_$1"; return 0; }
  python3 -m src.eval_local --dataset "$2" --backend hf --base-model "${MODEL}" "${EXTRA[@]}" \
    --submission-config "${CFG}" --min-pixels "${MIN_PX}" --max-pixels "${MAX_PX}" --eval-batch-size "${EVAL_BS:-12}" \
    --max-samples "$3" --report-out "${PREFIX}_$1.json"
}
run golden danny2507/HoiThiKyThuatAI2026_VLM_OCR_golden_samples 0
if [[ "${EVAL_PARALLEL:-1}" == "1" ]]; then
  run unseen data/train_v1/val_unseen_raw.jsonl 120 & P1=$!
  run stress data/patch_v3/val_stress_raw.jsonl 160 & P2=$!
  wait "$P1"; wait "$P2"
else
  run unseen data/train_v1/val_unseen_raw.jsonl 120
  run stress data/patch_v3/val_stress_raw.jsonl 160
fi
[[ "${EVAL_NATIVE:-0}" == "1" ]] && run small "${SMALL_SET:-outputs/side_pixel_probe/unseen_small.jsonl}" 120
[[ -n "${PAIR_SET:-}" ]] && run pairs "${PAIR_SET}" 0
python3 scripts/check_gates.py "${PREFIX}" || true
