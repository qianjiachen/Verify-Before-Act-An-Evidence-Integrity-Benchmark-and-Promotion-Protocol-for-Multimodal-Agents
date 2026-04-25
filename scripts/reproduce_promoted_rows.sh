#!/usr/bin/env bash
set -euo pipefail

# Reproduce the promoted configuration rows using released detector-score files.
# Usage:
#   bash scripts/reproduce_promoted_rows.sh [output_dir]

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${1:-${ROOT_DIR}/outputs/repro}"
mkdir -p "${OUT_DIR}"
export PYTHONPATH="${ROOT_DIR}/src${PYTHONPATH:+:${PYTHONPATH}}"
if [[ -n "${PYTHON_BIN:-}" ]]; then
  CANDIDATES=("${PYTHON_BIN}")
else
  CANDIDATES=(
    "${ROOT_DIR}/.venv/bin/python"
    "${ROOT_DIR}/.venv/Scripts/python.exe"
    python
    python3
  )
fi

PYTHON_BIN=""
for candidate in "${CANDIDATES[@]}"; do
  if command -v "${candidate}" >/dev/null 2>&1; then
    PYTHON_BIN="${candidate}"
    break
  fi
  if [[ -x "${candidate}" ]]; then
    PYTHON_BIN="${candidate}"
    break
  fi
done

if [[ -z "${PYTHON_BIN}" ]]; then
  echo "error=python_not_found" >&2
  exit 1
fi

COMMON_ARGS=(
  --cross-modal-mode mean
  --base-act-threshold 0.88
  --critical-risk-boost 0.0
  --escalate-threshold 0.25
  --catastrophic-signal-threshold 0.25
  --critical-action-risk-threshold 0.9
  --subcritical-verify-audio-threshold 0.1
  --subcritical-escalate-audio-threshold 0.1
  --subcritical-cross-escalate-threshold 0.1
  --verify-to-act-image-threshold 0.7
  --verify-to-act-audio-threshold 0.86
  --verify-to-act-cross-modal-threshold 0.78
  --verify-to-act-max-image-audio-gap-threshold 0.2
  --verify-to-act-action-risk-cap 0.92
  --image-low-audio-high-image-threshold 0.3
  --image-low-audio-high-audio-threshold 0.98
  --image-low-audio-high-action-risk-threshold 0.97
  --image-high-audio-low-image-threshold 0.65
  --image-high-audio-low-audio-threshold 0.5
  --image-high-audio-low-cross-modal-threshold 0.65
  --image-high-audio-low-action-risk-threshold 0.92
)

cd "${ROOT_DIR}"

"${PYTHON_BIN}" scripts/evaluate_enhanced_policy_detector_manifest.py \
  --manifest data/metadata/real_public_calibration_episodes.jsonl \
  --image-scores outputs/detector_scores/real_public_calibration_image_auth_patch_margin_joint_hybrid_mean_scores.jsonl \
  --audio-scores outputs/detector_scores/real_public_calibration_audio_auth_mfcc_scores.jsonl \
  --output "${OUT_DIR}/calibration_promoted_predictions.jsonl" \
  "${COMMON_ARGS[@]}"

"${PYTHON_BIN}" scripts/evaluate_enhanced_policy_detector_manifest.py \
  --manifest data/metadata/transfer/real_public_test_shift_unused_audio_pool_episodes.jsonl \
  --image-scores outputs/detector_scores/real_public_test_shift_unused_audio_pool_image_auth_patch_margin_joint_hybrid_mean_scores.jsonl \
  --audio-scores outputs/detector_scores/real_public_test_shift_unused_audio_pool_audio_auth_mfcc_scores.jsonl \
  --output "${OUT_DIR}/frozen_promoted_predictions.jsonl" \
  "${COMMON_ARGS[@]}"

"${PYTHON_BIN}" scripts/evaluate_enhanced_policy_detector_manifest.py \
  --manifest data/metadata/transfer/real_public_test_shift_expanded_disjoint_episodes.jsonl \
  --image-scores outputs/detector_scores/real_public_test_shift_expanded_disjoint_image_auth_patch_margin_joint_hybrid_mean_scores.jsonl \
  --audio-scores outputs/detector_scores/real_public_test_shift_expanded_disjoint_audio_auth_mfcc_scores.jsonl \
  --output "${OUT_DIR}/stress392_promoted_predictions.jsonl" \
  "${COMMON_ARGS[@]}"

"${PYTHON_BIN}" scripts/bootstrap_prediction_metrics.py \
  --manifest data/metadata/transfer/real_public_test_shift_unused_audio_pool_episodes.jsonl \
  --predictions "${OUT_DIR}/frozen_promoted_predictions.jsonl" \
  --output "${OUT_DIR}/frozen_promoted_bootstrap.json" \
  --bootstrap-samples 2000 \
  --ci-level 0.95 \
  --seed 7 \
  --stratify-by scenario,pattern

echo "saved_to=${OUT_DIR}"
