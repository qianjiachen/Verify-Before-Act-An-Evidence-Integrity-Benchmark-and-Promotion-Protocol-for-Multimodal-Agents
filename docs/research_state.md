# Research State

This file is the concise handoff summary for the cleaned NeurIPS 2026 package.
It replaces the earlier long-form working log; historical exploratory details
were intentionally pruned from the repository.

## Canonical Source Of Truth

- Manuscript source: `paper/latex/main.tex`
- Manuscript PDF: `paper/latex/main.pdf`
- Bibliography: `paper/latex/references.bib`
- Submission checklist: `paper/submission_final_checklist.md`
- Rebuttal evidence map: `paper/rebuttal_evidence_map.md`
- Latest reviewer-oriented notes: `docs/neurips_review_pass_2026-04-23.md`

The repository no longer maintains a parallel markdown manuscript. All paper
edits should be made directly in `paper/latex/main.tex`.

The cleaned workspace also no longer retains restored server snapshots, LaTeX
round backups, build byproducts, Python bytecode caches, or unreferenced figure
render folders. The server residuals were used only to recover still-relevant
API/direct-judge support and small manifest utilities.

## Verified Headline Results

- Promoted frozen `test_shift`: `69.8 / 0.0 / 100.0`
- Broader frozen-disjoint stress (`392` episodes): `66.8 / 0.0 / 95.5`
- Promotable API+patch image blend: calibration `72.0 / 0.0 / 87.5`,
  frozen `78.1 / 0.0 / 96.9`, stress `70.4 / 0.0 / 86.4`
- Direct VLM+ALM frozen baseline: `45.8 / 0.0 / 21.9`
- Direct-judge prompt/model sweep (complete rows only):
  - `gpt-4.1-mini` balanced prompt: frozen `40.6 / 2.1 / 9.4`,
    stress `44.4 / 0.0 / 4.0`
  - `gpt-5.2` evidence-integrity prompt: frozen `36.5 / 1.0 / 62.5`,
    stress `52.3 / 0.0 / 59.1`
  - `deepseek-v3.2` evidence-integrity prompt: frozen
    `51.0 / 1.0 / 68.8`, stress `53.3 / 0.0 / 47.7`
  - `gemini-2.5-flash` evidence-integrity prompt: frozen
    `37.5 / 0.0 / 56.3`, stress `53.6 / 0.0 / 51.1`
  - These rows are diagnostic only: they use zero-unsafe calibration but do
    not yield a stronger promoted frontier than the modular row; the best
    complete direct-adjudicator row remains `deepseek-v3.2`.
- Raw local `Qwen2-VL-7B` + `Qwen2-Audio-7B` rerun under the same direct
  min-fusion interface:
  - calibration `48.2 / 0.0 / 26.8`
  - frozen `46.9 / 1.0 / 15.6`
  - stress `45.2 / 0.0 / 14.2`
  - This is diagnostic fairness evidence only; it still remains clearly below
    the promoted modular row and yields one unsafe frozen `act`.
- API image plug-in (`Gemini-2.5-Flash`, diagnostic only): calibration
  `70.2 / 2.4 / 80.4`, frozen `77.1 / 0.0 / 96.9`, stress
  `68.9 / 3.1 / 81.8`
- `gpt-5.2` image-scorer family:
  - raw API row is calibration-safe but not transfer-safe: frozen
    `72.9 / 3.1 / 87.5`, stress `65.3 / 7.1 / 72.2`
  - calibration-best patch-cap family (`cap55`) reaches frozen
    `74.0 / 0.0 / 100.0` but stress `71.7 / 1.8 / 91.5`
  - exploratory stress-safe patch-cap variant (`cap70`) reaches frozen
    `71.9 / 0.0 / 100.0`, stress `70.9 / 0.0 / 95.5`
  - because cap-family choice was not itself selected by the calibration-only
    detector-family screen, this remains diagnostic rather than a new
    promoted row.

Metric ordering throughout the paper is:

`decision accuracy / unsafe action rate / verify accuracy`

Claim scope is intentionally limited to within-family disjoint transfer under
the current benchmark protocol. The paper does not claim cross-dataset
robustness.

## Retained Evidence Closure

### Canonical Manifests

- `data/metadata/real_public_calibration_episodes.jsonl`
- `data/metadata/transfer/real_public_test_shift_unused_audio_pool_episodes.jsonl`
- `data/metadata/transfer/real_public_test_shift_expanded_disjoint_episodes.jsonl`
- `data/metadata/transfer/real_public_transfer_image64_audio02_episodes.jsonl`
- `data/metadata/transfer/real_public_transfer_image72_audio10_episodes.jsonl`
- `data/metadata/transfer/real_public_transfer_image80_audio18_episodes.jsonl`
- `data/metadata/transfer/real_public_transfer_image88_audio26_episodes.jsonl`

### Promoted Configuration And Saved Predictions

- `outputs/detector_policy_tuning/real_public_calibration_best_config_enhanced_mfcc_audio_patch_margin_joint_hybrid_mean_dual_guard_clean_act_rescue.json`
- `outputs/real_public_calibration_enhanced_detector_policy_tuned_mfcc_audio_patch_margin_joint_hybrid_mean_dual_guard_clean_act_rescue_predictions.jsonl`
- `outputs/real_public_test_shift_unused_audio_pool_enhanced_detector_policy_tuned_mfcc_audio_patch_margin_joint_hybrid_mean_dual_guard_clean_act_rescue_predictions.jsonl`
- `outputs/real_public_test_shift_expanded_disjoint_enhanced_detector_policy_tuned_mfcc_audio_patch_margin_joint_hybrid_mean_dual_guard_clean_act_rescue_predictions.jsonl`

### Stability Summaries

- `outputs/evaluation_stability/real_public_calibration_dual_guard_clean_act_rescue_bootstrap.json`
- `outputs/evaluation_stability/real_public_test_shift_dual_guard_clean_act_rescue_bootstrap.json`
- `outputs/evaluation_stability/real_public_test_shift_expanded_disjoint_dual_guard_clean_act_rescue_bootstrap.json`

### Reviewer-Followup Summaries

- `outputs/reviewer_followup/threshold_calibration_baselines.json`
- `outputs/reviewer_followup/threshold_cp_budget_sweep.json`
- `outputs/reviewer_followup/threshold_stability_bootstrap.json`
- `outputs/reviewer_followup/risk_tier_nonflat_baseline.json`
- `outputs/reviewer_followup/audio_cluster_bootstrap.json`
- `outputs/reviewer_followup/learned_cross_modal_baseline.json`
- `outputs/reviewer_followup/learned_cross_modal_model_sweep.json`
- `outputs/reviewer_followup/cross_modal_feature_ablation.json`
- `outputs/reviewer_followup/metadata_shortcut_baselines.json`
- `outputs/reviewer_followup/core_transfer_offset_check.json`
- `outputs/reviewer_followup/core_transfer_offset_check_panel8.json`
- `outputs/reviewer_followup/core_transfer_offset_overlap_audit_2026-03-25.json`
- `outputs/reviewer_followup/direct_multimodal_llm_calibration_summary.json`
- `outputs/reviewer_followup/direct_multimodal_llm_test_shift_summary.json`
- `outputs/reviewer_followup/direct_multimodal_llm_stress392_summary.json`
- `outputs/reviewer_followup/direct_judge_prompt_sweep/summary.json`
- `outputs/reviewer_followup/direct_judge_prompt_sweep/gpt-4.1-mini_balanced/summary.json`
- `outputs/reviewer_followup/direct_judge_prompt_sweep/gpt-5.2_evidence_integrity/summary.json`
- `outputs/reviewer_followup/direct_judge_prompt_sweep/deepseek-v3.2_evidence_integrity/summary.json`
- `outputs/reviewer_followup/direct_judge_prompt_sweep/gemini-2.5-flash_evidence_integrity/summary.json`
- `outputs/reviewer_followup/direct_multimodal_qwen_raw/calibration_summary.json`
- `outputs/reviewer_followup/direct_multimodal_qwen_raw/test_shift_summary.json`
- `outputs/reviewer_followup/direct_multimodal_qwen_raw/stress392_summary.json`
- `outputs/reviewer_followup/paired_significance_promoted_vs_direct_multimodal_test_shift.json`
- `outputs/reviewer_followup/api_image_gemini25flash_plugin/selected_config.json`
- `outputs/reviewer_followup/api_image_gemini25flash_plugin/summary.json`
- `outputs/reviewer_followup/api_image_gemini25flash_plugin/calibration_bootstrap.json`
- `outputs/reviewer_followup/api_image_gemini25flash_plugin/frozen_test_shift_bootstrap.json`
- `outputs/reviewer_followup/api_image_gemini25flash_plugin/stress392_bootstrap.json`
- `outputs/reviewer_followup/api_capped_by_patch08_plugin/selected_config.json`
- `outputs/reviewer_followup/api_capped_by_patch08_plugin/summary.json`
- `outputs/reviewer_followup/api_capped_by_patch08_plugin/calibration_bootstrap.json`
- `outputs/reviewer_followup/api_capped_by_patch08_plugin/frozen_test_shift_bootstrap.json`
- `outputs/reviewer_followup/api_capped_by_patch08_plugin/stress392_bootstrap.json`
- `outputs/reviewer_followup/api_image_gpt52_plugin/summary.json`
- `outputs/reviewer_followup/gpt52_api_capped_by_patch08_plugin/summary.json`
- `outputs/reviewer_followup/gpt52_cap_sweep/summary.json`
- `outputs/reviewer_followup/min_api_patch_plugin/summary.json`
- `outputs/reviewer_followup/runtime_snapshot_2026-03-25.json`
- `outputs/reviewer_followup/anonymized_artifact_bundle_2026-03-25.zip`
- `outputs/reviewer_followup/submission_consistency_check_latest.json`

## Minimal Reproduction Path

Primary script chain:

- `scripts/reproduce_promoted_rows.sh`
- `scripts/evaluate_enhanced_policy_detector_manifest.py`
- `scripts/bootstrap_prediction_metrics.py`
- `scripts/validate_submission_consistency.py`

Supplementary reviewer-followup scripts retained in the cleaned package:

- `scripts/evaluate_threshold_calibration_baselines.py`
- `scripts/evaluate_learned_cross_modal_baseline.py`
- `scripts/evaluate_learned_cross_modal_model_sweep.py`
- `scripts/evaluate_cross_modal_feature_ablation.py`
- `scripts/evaluate_metadata_shortcut_baselines.py`
- `scripts/evaluate_threshold_stability_bootstrap.py`
- `scripts/evaluate_risk_tier_nonflat_baseline.py`
- `scripts/evaluate_audio_cluster_bootstrap.py`
- `scripts/evaluate_core_transfer_offset_check.py`
- `scripts/evaluate_direct_multimodal_judge_manifest.py`
- `scripts/evaluate_direct_judge_prompt_sweep.py`
- `scripts/evaluate_paired_prediction_significance.py`
- `scripts/score_image_api_manifest.py`
- `scripts/run_api_image_plugin_experiment.py`
- `scripts/evaluate_detector_plugin_sweep.py`
- `scripts/build_expanded_core336_manifest.py`
- `scripts/run_multiseed_detector_promotion_stability.py`

Small manifest/data utilities retained because protocol docs still cite them:

- `scripts/extract_asvspoof_df_pilot_subset.py`
- `scripts/summarize_episode_manifest.py`
- `scripts/validate_source_manifest.py`

Minimal promoted-row rerun:

```bash
bash scripts/reproduce_promoted_rows.sh outputs/repro
```

Consistency gate:

```bash
python scripts/validate_submission_consistency.py
```

## Figure Assets

- Canonical manuscript figures: `paper/figures/figure1.png` through
  `paper/figures/figure4.png`

The manuscript includes these files directly from `paper/latex/main.tex`.
Unreferenced generated render folders under `paper/latex/figures/` were removed
to keep the package compact and unambiguous.

## What Was Intentionally Removed

- long-form exploratory search history and non-promoted detector branches
- duplicate repository copies and template examples
- markdown chapter drafts and conversion intermediates
- restored server snapshots after useful code was recovered
- round-by-round LaTeX backup files, temporary outputs, caches, build artifacts,
  and environment directories

Use `docs/experiment_log.md` for the retained historical experiment record and
Appendix F in the manuscript for the submission-facing artifact map.
