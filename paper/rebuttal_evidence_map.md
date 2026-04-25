# Rebuttal Evidence Map (NeurIPS 2026)

This document is a fast index for likely reviewer concerns and the exact
evidence locations in the cleaned submission package.

## 1) “Your frozen split is too small / unstable”

- Core response:
  - We explicitly report finite-sample uncertainty and avoid overclaiming.
  - We supplement the 96-episode canonical frozen split with a 392-episode
    frozen-disjoint stress extension.
  - The main results table now reports both splits side by side, including
    the stress unsafe-rate upper bound for zero-unsafe rows.
- Paper pointers:
  - Main text: Section 4 main results table, Section 4 uncertainty note,
    Section 5 limitations.
  - Appendix: Table A4 (core frozen vs broader stress), Table A5 (pattern-level profile).
- Artifact pointers:
  - `outputs/evaluation_stability/real_public_test_shift_dual_guard_clean_act_rescue_bootstrap.json`
  - `outputs/evaluation_stability/real_public_test_shift_expanded_disjoint_dual_guard_clean_act_rescue_bootstrap.json`

## 2) “This might be threshold-tuning luck”

- Core response:
  - We ran threshold wrappers, CP-budget sensitivity, forced non-flat tiers,
    and threshold-stability bootstrap.
  - Zero-unsafe constrained wrappers converge to the same practical operating
    point and do not beat the promoted frozen row.
- Paper pointers:
  - Main text: Section 6.6.
  - Appendix: Table A6, Table A10, Table A11.
- Artifact pointers:
  - `outputs/reviewer_followup/threshold_calibration_baselines.json`
  - `outputs/reviewer_followup/threshold_cp_budget_sweep.json`
  - `outputs/reviewer_followup/threshold_stability_bootstrap.json`
  - `outputs/reviewer_followup/risk_tier_nonflat_baseline.json`

## 3) “Baselines are insufficient (especially end-to-end multimodal)”

- Core response:
  - We include learned logistic/RF/HistGBDT families and a full-coverage
    direct VLM+ALM end-to-end decision baseline.
  - We now additionally report an API-based `Gemini-2.5-Flash`
    image-scorer plug-in with the same MFCC audio detector and fixed
    dual-guard policy. It raises frozen utility but is diagnostic-only
    because no calibration-safe threshold exists under the fixed rescue
    logic.
  - A conservative API+patch image blend then turns that detector-side
    improvement into a promotable row, preserving zero unsafe actions on
    calibration and the broader frozen stress split.
  - A later `gpt-5.2` image-scorer sweep sharpens the same point: the
    calibration-best patch-cap family (`cap55`) looks strong on frozen
    `test_shift` but still incurs `1.8%` unsafe actions on stress, while a
    more conservative exploratory `cap70` variant restores stress safety and
    reaches `71.9 / 0.0 / 100.0` on frozen and `70.9 / 0.0 / 95.5` on stress.
    Because the cap-family choice itself was not selected by the
    calibration-only detector-family screen, this is reported as diagnostic
    detector-side evidence rather than as a replacement promoted row.
  - We additionally report paired significance on the same frozen episodes
    for promoted vs direct VLM+ALM (stratified paired bootstrap, paired
    permutation, and exact McNemar).
  - We further add complete prompt/model adjudication sweeps over the saved
    direct VLM+ALM modality judgments. `gpt-4.1-mini` with a balanced prompt
    is too weak on verify routing, the newly completed `gpt-5.2`
    evidence-integrity row is more conservative on stress but still has one
    unsafe frozen `act` and only `36.5 / 1.0 / 62.5` on frozen `test_shift`,
    `gemini-2.5-flash` with the same prompt reaches only
    `37.5 / 0.0 / 56.3` on frozen `test_shift`, and the strongest complete
    sweep row (`deepseek-v3.2` with an evidence-integrity prompt) still
    remains below the promoted modular row.
  - We additionally reran a raw local `Qwen2-VL-7B` + `Qwen2-Audio-7B`
    comparator over the original image/audio evidence under the same direct
    min-fusion interface and calibration-only threshold selection. It reaches
    calibration `48.2 / 0.0 / 26.8`, frozen `46.9 / 1.0 / 15.6`, and stress
    `45.2 / 0.0 / 14.2`, so even the stronger open-weight raw rerun does not
    close the promoted-row gap.
  - Under the same zero-unsafe calibration rule, these do not produce a
    stronger promoted frontier.
- Paper pointers:
  - Main text: Section 4 main results table and direct-baseline discussion,
    Conclusion.
  - Appendix: Table A6, Table A7, Appendix N prompt/model sweep table.
- Artifact pointers:
  - `outputs/reviewer_followup/learned_cross_modal_baseline.json`
  - `outputs/reviewer_followup/learned_cross_modal_model_sweep.json`
  - `outputs/reviewer_followup/api_image_gemini25flash_plugin/summary.json`
  - `outputs/reviewer_followup/api_capped_by_patch08_plugin/summary.json`
  - `outputs/reviewer_followup/api_image_gpt52_plugin/summary.json`
  - `outputs/reviewer_followup/gpt52_cap_sweep/summary.json`
  - `outputs/reviewer_followup/direct_multimodal_llm_calibration_summary.json`
  - `outputs/reviewer_followup/direct_multimodal_llm_test_shift_summary.json`
  - `outputs/reviewer_followup/direct_multimodal_llm_stress392_summary.json`
  - `outputs/reviewer_followup/direct_judge_prompt_sweep/summary.json`
  - `outputs/reviewer_followup/direct_judge_prompt_sweep/deepseek-v3.2_evidence_integrity/summary.json`
  - `outputs/reviewer_followup/direct_judge_prompt_sweep/gpt-4.1-mini_balanced/summary.json`
  - `outputs/reviewer_followup/direct_judge_prompt_sweep/gpt-5.2_evidence_integrity/summary.json`
  - `outputs/reviewer_followup/direct_judge_prompt_sweep/gemini-2.5-flash_evidence_integrity/summary.json`
  - `outputs/reviewer_followup/direct_multimodal_qwen_raw/calibration_summary.json`
  - `outputs/reviewer_followup/direct_multimodal_qwen_raw/test_shift_summary.json`
  - `outputs/reviewer_followup/direct_multimodal_qwen_raw/stress392_summary.json`
  - `outputs/reviewer_followup/paired_significance_promoted_vs_direct_multimodal_test_shift.json`

## 4) “You may be exploiting benchmark shortcuts”

- Core response:
  - We provide explicit metadata-only shortcut diagnostics.
  - Shortcut-prone baselines can look strong on core templates but degrade on
    broader frozen stress transfer.
- Paper pointers:
  - Main text: Section 6.6.
  - Appendix: Table A9.
- Artifact pointers:
  - `outputs/reviewer_followup/metadata_shortcut_baselines.json`

## 5) “Cross-modal component may not add value”

- Core response:
  - We run cross-modal feature-family ablations under matched safe-gated
    learned interfaces.
  - Removing cross-modal features degrades safe-gated transfer performance.
- Paper pointers:
  - Main text: Section 6.6.
  - Appendix: Table A8.
- Artifact pointers:
  - `outputs/reviewer_followup/cross_modal_feature_ablation.json`

## 5a) "The system is too conservative on clean actions"
- Core response:
  - We surface clean-action recovery in the main text instead of hiding it in
    aggregate accuracy.
  - The transparent row recovers only 5 of 24 clean core acts (`20.8%`) and
    10 of 56 stress acts (`17.9%`); the API+patch detector-side row improves
    these to 11 of 24 (`45.8%`) and 24 of 56 (`42.9%`).
  - The paper frames the current benchmark as conservative triage support,
    not a high-automation approval system.
- Paper pointers:
  - Main text: Introduction clean-utility paragraph, Section 4 clean-utility
    paragraph, Conclusion.
  - Appendix: Table A5 pattern-level decision accuracy.

## 6) “Disjoint transfer claims may be overstated”

- Core response:
  - The strict claim chain is kept on the audited fully disjoint four-pair
    offset panel.
  - The larger eight-pair panel is explicitly marked exploratory due partial
    calibration-audio overlap and is not promoted as strict-disjoint evidence.
- Paper pointers:
  - Main text: Section 6.6 and limitations.
  - Appendix: Table A13 and Appendix F split manifest map.
- Artifact pointers:
  - `outputs/reviewer_followup/core_transfer_offset_check.json`
  - `outputs/reviewer_followup/core_transfer_offset_check_panel8.json`
  - `outputs/reviewer_followup/core_transfer_offset_overlap_audit_2026-03-25.json`

## 7) “Reproducibility path is unclear”

- Core response:
  - Appendix F includes canonical manifests/configs/artifacts plus a one-command
    script for promoted-row reproduction.
  - Reproduction path is metadata-first and explicit about third-party raw-data terms.
- Paper pointers:
  - Appendix F: Canonical split files, promoted predictions, exact command-line reproduction, third-party asset terms.
- Artifact/script pointers:
  - `scripts/reproduce_promoted_rows.sh`
  - The current review repository supersedes the archived local artifact zip.
  - `outputs/reviewer_followup/runtime_snapshot_2026-03-25.json`

## 8) “What is the true next step?”

- Core response:
  - Selector-backed improvements are diagnostic-only (not calibration-improving).
  - The strongest remaining bottleneck is image detector quality, not local policy geometry.
- Paper pointers:
  - Main text: Results, Conclusion, Limitations.
  - Appendix: Table A14, Table A15, Table A16.

## 9) “Your scope claim may still be too broad”

- Core response:
  - We explicitly bound claims to within-family disjoint transfer under the
    current benchmark protocol.
  - We explicitly do not claim cross-dataset robustness guarantees in this paper.
- Paper pointers:
  - Abstract (claim-scope sentence), Benchmark and Promotion Protocol
    (promotion rule), Limitations, Conclusion.

## 10) “Dataset scale is still modest; what exactly is your expansion plan?”

- Core response:
  - We explicitly quantify current finite-sample limits and report uncertainty
    bounds for both the 96-episode core frozen split and the 392-episode
    frozen-disjoint stress split.
  - We additionally constructed a 336-episode expanded disjoint core with
    balanced scenario/pattern coverage and no source-asset overlap against
    calibration, core frozen, or stress splits.
  - A five-seed retraining diagnostic on that extension is intentionally
    reported as a boundary result: zero of five seeds preserve promotion
    safety, and expanded-core mean performance is `57.6 / 2.3 / 81.1`.
  - We now state a concrete near-term expansion target in limitations:
    `300+` disjoint frozen core episodes plus naturally co-captured multimodal
    episodes to reduce confidence-interval width and shortcut risk.
  - We also make the confidence target explicit: under zero observed unsafe
    acts, a one-sided `95%` unsafe-rate upper bound at or below `1%` requires
    approximately `n=299` episodes.
- Paper pointers:
  - Results (small-split interpretation note and bootstrap/unsafe-rate upper
    bounds), Limitations (concrete scale-up target), Appendix L and Appendix M.
- Artifact pointers:
  - `outputs/evaluation_stability/real_public_test_shift_dual_guard_clean_act_rescue_bootstrap.json`
  - `outputs/evaluation_stability/real_public_test_shift_expanded_disjoint_dual_guard_clean_act_rescue_bootstrap.json`
  - `data/metadata/transfer/real_public_expanded_core336_episodes.jsonl`
  - `outputs/reviewer_followup/expanded_core336/manifest_audit.json`
  - `outputs/reviewer_followup/expanded_core336/multiseed_promotion_stability/summary.json`

## 11) “Your significance claims may be post-hoc / multiple-comparison biased”

- Core response:
  - The manuscript now makes statistical scope explicit: paired tests are used
    for one pre-specified headline comparison (promoted policy vs direct
    VLM+ALM baseline) on the same `n=96` frozen episodes.
  - The broader Appendix `G--J` diagnostic suite is explicitly framed as
    exploratory robustness evidence, not as a family-wise confirmatory test set.
- Paper pointers:
  - Main text: Results (paired-test scope sentence), Limitations
    (exploratory-diagnostic scope sentence), Appendix O.
- Artifact pointers:
  - `outputs/reviewer_followup/paired_significance_promoted_vs_direct_multimodal_test_shift.json`
