#!/usr/bin/env bash
set -euo pipefail

if [[ -z "${OPENAI_API_KEY:-}" ]]; then
  echo "OPENAI_API_KEY must be set in the shell environment; refusing to read secrets from files." >&2
  exit 2
fi

export OPENAI_BASE_URL="${OPENAI_BASE_URL:-https://api.openai.com/v1}"
export VBA_API_KEY="${VBA_API_KEY:-${OPENAI_API_KEY}}"
export VBA_API_BASE_URL="${VBA_API_BASE_URL:-${OPENAI_BASE_URL}}"
export VBA_API_IMAGE_MODEL="${VBA_API_IMAGE_MODEL:-gemini-2.5-flash}"
export VBA_DIRECT_AUDIT_MODEL="${VBA_DIRECT_AUDIT_MODEL:-gpt-5.2}"

OUT_ROOT="${OUT_ROOT:-outputs/reviewer_followup/expanded_core336}"
MANIFEST="data/metadata/transfer/real_public_expanded_core336_episodes.jsonl"
LOG_DIR="${OUT_ROOT}/logs"
PYTHON_BIN="${PYTHON_BIN:-python}"
mkdir -p "${LOG_DIR}" "${OUT_ROOT}"

echo "[1/6] Build expanded_core336 manifest"
"${PYTHON_BIN}" scripts/build_expanded_core336_manifest.py \
  --output "${MANIFEST}" \
  --audit-output "${OUT_ROOT}/manifest_audit.json" \
  2>&1 | tee "${LOG_DIR}/01_build_manifest.log"

echo "[2/6] Run transparent multiseed promotion stability"
"${PYTHON_BIN}" scripts/run_multiseed_detector_promotion_stability.py \
  --extra-eval-manifest "expanded_core336=${MANIFEST}" \
  --output-dir "${OUT_ROOT}/multiseed_promotion_stability" \
  --cache-dir "${OUT_ROOT}/multiseed_promotion_stability/cache" \
  --seeds 0 1 2 3 4 \
  --bootstrap-samples 2000 \
  2>&1 | tee "${LOG_DIR}/02_multiseed_promotion_stability.log"

echo "[3/6] Score expanded_core336 images with API model ${VBA_API_IMAGE_MODEL}"
cp "${OUT_ROOT}/multiseed_promotion_stability/seed_000/scores/expanded_core336_image_auth_patch_margin_joint_hybrid_mean_scores.jsonl" \
  "outputs/detector_scores/real_public_expanded_core336_image_auth_patch_margin_joint_hybrid_mean_scores.jsonl"
cp "${OUT_ROOT}/multiseed_promotion_stability/seed_000/scores/expanded_core336_audio_auth_mfcc_scores.jsonl" \
  "outputs/detector_scores/real_public_expanded_core336_audio_auth_mfcc_scores.jsonl"
"${PYTHON_BIN}" scripts/score_image_api_manifest.py \
  --manifest "${MANIFEST}" \
  --output "outputs/detector_scores/real_public_expanded_core336_image_auth_gemini25flash_api_scores.jsonl" \
  --audit-output "${OUT_ROOT}/api_image_gemini25flash_audit.jsonl" \
  --model "${VBA_API_IMAGE_MODEL}" \
  --api-base-url "${VBA_API_BASE_URL}" \
  2>&1 | tee "${LOG_DIR}/03_score_api_images.log"

echo "[4/6] Evaluate API detector plug-in families"
"${PYTHON_BIN}" scripts/derive_api_patch_score_families.py \
  --api-scores "outputs/detector_scores/real_public_expanded_core336_image_auth_gemini25flash_api_scores.jsonl" \
  --patch-scores "outputs/detector_scores/real_public_expanded_core336_image_auth_patch_margin_joint_hybrid_mean_scores.jsonl" \
  --min-output "outputs/detector_scores/real_public_expanded_core336_image_auth_min_api_patch_scores.jsonl" \
  --capped-output "outputs/detector_scores/real_public_expanded_core336_image_auth_api_capped_by_patch08_scores.jsonl" \
  2>&1 | tee "${LOG_DIR}/04a_derive_api_patch_scores.log"
"${PYTHON_BIN}" scripts/evaluate_detector_plugin_sweep.py \
  --output-dir "${OUT_ROOT}/detector_plugin_sweep" \
  --extra-eval-manifest "expanded_core336=${MANIFEST}" \
  --extra-audio-scores "expanded_core336=outputs/detector_scores/real_public_expanded_core336_audio_auth_mfcc_scores.jsonl" \
  --extra-score-prefix "expanded_core336=real_public_expanded_core336" \
  2>&1 | tee "${LOG_DIR}/04b_detector_plugin_sweep.log"

echo "[5/6] Run direct VLM+ALM reference check path for existing splits"
"${PYTHON_BIN}" scripts/run_multiseed_detector_promotion_stability.py \
  --reference-check-only \
  --extra-eval-manifest "expanded_core336=${MANIFEST}" \
  --output-dir "${OUT_ROOT}/reference_check" \
  2>&1 | tee "${LOG_DIR}/05_reference_check.log"

echo "[6/6] Validate submission consistency"
"${PYTHON_BIN}" scripts/validate_submission_consistency.py \
  2>&1 | tee "${LOG_DIR}/06_submission_consistency.log"

echo "Expanded core336 experiment finished. Summary root: ${OUT_ROOT}"
