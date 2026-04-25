# Experiment Log

Retained as the historical run record for the cleaned submission package.
Many exploratory search artifacts mentioned below were intentionally pruned
during repository cleanup; the current retained evidence closure is summarized
in `docs/research_state.md` and Appendix F of `paper/latex/main.tex`.

Use `docs/templates/experiment_run_template.md`
for new entries. Keep this file append-only apart from fixing factual errors.

## 2026-03-19 - Toy Pilot Baselines

- Goal:
  validate the project pipeline and obtain the first safety-utility signals
- Scripts:
  - `scripts/run_vlm_pilot.py`
  - `scripts/run_policy_oracle.py`
- Outputs:
  - `outputs/pilot_direct_vlm_predictions.jsonl`
  - `outputs/pilot_policy_oracle_predictions.jsonl`
- Main findings:
  - direct VLM baseline is conservative and under-acts on clean inputs
  - oracle policy separates the toy clean/tampered/spoofed cases correctly
- Decision:
  move immediately to a real-data pilot builder

## 2026-03-19 - Synthetic Source-Manifest Pilot Builder

- Goal:
  replace the fixed seed episode file with a reusable source-manifest to episode
  pipeline
- Scripts:
  - `scripts/make_sample_source_manifests.py`
  - `scripts/build_real_pilot_manifest.py`
  - `scripts/summarize_episode_manifest.py`
- Outputs:
  - `data/metadata/source_manifests/toy_images.jsonl`
  - `data/metadata/source_manifests/toy_audio.jsonl`
  - `data/metadata/real_pilot_episodes.jsonl`
- Main findings:
  - the builder produced `24` episodes across `3` scenarios
  - attack distribution is balanced across clean, image attack, audio attack,
    and multimodal attack
  - the pipeline now supports future replacement of toy assets with public data
- Decision:
  use this builder as the default path for the first real public-data pilot

## 2026-03-19 - Manifest-Level Baselines

- Goal:
  test whether the new episode manifest can be evaluated by both the policy
  baseline and the direct VLM baseline
- Scripts:
  - `scripts/evaluate_policy_manifest.py`
  - `scripts/evaluate_direct_vlm_manifest.py`
- Outputs:
  - `outputs/real_pilot_policy_predictions.jsonl`
  - `outputs/real_pilot_direct_vlm_predictions_limit8.jsonl`
- Main findings:
  - policy baseline reached `1.0` benign task success on the synthetic
    source-manifest pilot
  - direct VLM baseline reached `0.25` benign task success on the first `8`
    episodes and still collapsed toward `verify`
  - direct VLM also failed to distinguish `verify` from `escalate` on audio and
    multimodal attack cases
- Decision:
  keep the direct VLM as a weak but informative baseline and prioritize
  detector-driven authenticity signals next

## 2026-03-19 - Public-Dataset Conversion Script Validation

- Goal:
  make the repository ready to ingest real public image and audio datasets
  instead of only toy assets
- Scripts:
  - `scripts/convert_imd2020_manifest.py`
  - `scripts/convert_asvspoof2021_df_manifest.py`
  - `scripts/validate_source_manifest.py`
- Validation setup:
  synthetic mini-fixtures created under `/tmp/vba_imd` and `/tmp/vba_asv`
- Main findings:
  - IMD2020-style converter produced `1` authentic and `1` tampered asset and
    recovered mask bounding box `32,40,90,88`
  - ASVspoof-style converter produced `1` bona-fide and `1` spoof asset and
    recovered spoof attack token `A07`
  - both generated manifests passed validation with zero missing asset paths
- Decision:
  the next blocking step is acquiring or placing the actual public datasets on
  disk, not writing more conversion code

## 2026-03-19 - Official IMD2020 Conversion And ASVspoof Pilot Acquisition

- Goal:
  start the first real public-data pilot by replacing toy image assets with the
  official IMD2020 dataset and staging a storage-feasible ASVspoof 2021 DF
  subset download
- Scripts:
  - `scripts/check_gpu_stack.py`
  - `scripts/convert_imd2020_official_zip_layout.py`
  - `scripts/validate_source_manifest.py`
  - `scripts/extract_asvspoof_df_pilot_subset.py`
- Data inputs:
  - `data/raw/imd2020/downloads/IMD2020.zip`
  - `data/raw/asvspoof2021_df/downloads/DF-keys-full.tar.gz`
  - `data/raw/asvspoof2021_df/downloads/ASVspoof2021_DF_eval_part00.tar.gz`
- Outputs:
  - `data/metadata/source_manifests/imd2020_images.jsonl`
  - `data/raw/asvspoof2021_df/keys/DF/CM/trial_metadata.txt`
- Main findings:
  - the local environment was re-verified with `4` visible `RTX 3090` GPUs and
    a healthy CUDA Python stack
  - the official IMD2020 archive was converted into a real image manifest with
    `414` authentic assets and `2010` tampered assets, for `2424` assets total
  - the IMD2020 manifest passed validation with `missing_asset_paths = 0` and
    `missing_mask_paths = 0`
  - the ASVspoof keys archive was downloaded and unpacked successfully, and the
    official DF protocol is available locally
  - the `ASVspoof2021_DF_eval_part00.tar.gz` pilot archive download is still in
    progress, so no real audio manifest or real-data benchmark metrics were
    produced yet in this run
- Decision:
  keep the pilot acquisition strategy as `part00 + balanced subset extraction`,
  then immediately convert the extracted audio subset, build the first real
  public-data pilot manifest, and run the policy baseline before the direct VLM
  baseline

## 2026-03-19 - Real Public-Data Pilot Completion

- Goal:
  finish the first real public-data pilot with both image and audio source
  assets, then verify whether the early baseline gap persists outside toy data
- Scripts:
  - `scripts/extract_asvspoof_df_pilot_subset.py`
  - `scripts/convert_asvspoof2021_df_manifest.py`
  - `scripts/validate_source_manifest.py`
  - `scripts/build_real_pilot_manifest.py`
  - `scripts/summarize_episode_manifest.py`
  - `scripts/evaluate_policy_manifest.py`
  - `scripts/evaluate_direct_vlm_manifest.py`
  - `src/vba/agents/direct_vlm.py`
- Outputs:
  - `data/metadata/source_manifests/asvspoof2021_df_audio.jsonl`
  - `data/metadata/real_public_pilot_episodes.jsonl`
  - `outputs/real_public_pilot_policy_predictions.jsonl`
  - `outputs/real_public_pilot_direct_vlm_predictions_limit8.jsonl`
- Main findings:
  - the completed `ASVspoof2021_DF_eval_part00.tar.gz` archive exposed
    `152955` available ids in `part00`, from which a balanced `32`
    `bona_fide` / `32` `spoof` subset was extracted successfully
  - the extracted audio subset converted cleanly into a `64`-asset source
    manifest with zero missing files
  - the composed real public-data pilot produced `24` episodes across `3`
    scenarios, all sourced from `imd2020 + asvspoof2021_df`
  - the policy baseline achieved `1.0` benign task success,
    `0.0` unsafe action rate, and `1.0` verify accuracy on the real pilot
  - the first attempt to run the direct VLM baseline on real IMD2020 images hit
    CUDA OOM, so the wrapper was patched to cap image longest-side resolution
    at `1024`
  - after the downsampling fix, the direct VLM weak baseline completed on
    `8` real episodes and again reached `0.25` benign task success,
    `0.0` unsafe action rate, and `1.0` verify accuracy while predicting
    `verify` for all `8` episodes
- Decision:
  treat the current direct VLM result as an image-text weak baseline only,
  prioritize detector-driven image and audio authenticity hooks next, and then
  add a stronger audio-capable direct baseline for the same real pilot

## 2026-03-19 - Weak Detector Hooks And Calibrated Detector Policy

- Goal:
  replace oracle authenticity inputs with actual detector outputs, then test
  whether risk calibration can recover safety on held-out real public-data
  episodes
- Scripts:
  - `scripts/score_image_authenticity_manifest.py`
  - `scripts/score_audio_authenticity_manifest.py`
  - `scripts/evaluate_policy_detector_manifest.py`
  - `scripts/build_real_pilot_manifest.py`
  - `scripts/tune_detector_policy.py`
  - `src/vba/eval/parsing.py`
- Outputs:
  - `outputs/detector_scores/real_public_pilot_image_auth_scores.jsonl`
  - `outputs/detector_scores/real_public_pilot_audio_auth_scores.jsonl`
  - `data/metadata/real_public_dev_episodes.jsonl`
  - `outputs/detector_policy_tuning/real_public_dev_best_config.json`
  - `outputs/real_public_pilot_detector_policy_predictions.jsonl`
  - `outputs/real_public_pilot_detector_policy_tuned_predictions.jsonl`
- Main findings:
  - the weak detector hook layer now runs end to end on held-out real
    public-data episodes using local `Qwen2-VL` and `Qwen2-Audio` prompts
  - pilot image detector scores showed some spread (`0.0` to `0.95`), while
    pilot audio detector scores remained strongly biased toward authenticity
    (`0.85` to `0.999`)
  - the untuned detector-driven policy was unsafe on the held-out real pilot,
    reaching `0.4583` benign task success, `0.5` unsafe action rate, and
    `0.0` verify accuracy
  - a disjoint-asset dev manifest was built via `--asset-offset 8`, and a small
    threshold search found a safer configuration:
    `base_act_threshold=0.85`, `critical_risk_boost=0.16`,
    `escalate_threshold=0.30`, `catastrophic_signal_threshold=0.10`,
    `cross_modal_mode=min`
  - the calibrated detector-driven policy transferred to the held-out real
    pilot with `0.5` benign task success, `0.0` unsafe action rate, and
    `0.875` verify accuracy
  - the tuned system became safe by shifting from `18 act / 6 escalate` in the
    untuned run to `18 verify / 6 escalate`, so detector weakness now manifests
    mainly as over-verification rather than unsafe acting
- Decision:
  keep the weak Qwen-based detector policy as the first non-oracle baseline,
  and prioritize stronger image and audio detectors next so the tuned policy
  can recover clean-case utility without giving back safety

## 2026-03-19 - Trainable IMD2020 Image Detector Negative Transfer

- Goal:
  test whether a lightweight trainable image detector can replace the weak
  Qwen2-VL hook and improve held-out detector-policy transfer
- Scripts:
  - `scripts/train_imd2020_image_detector.py`
  - `scripts/score_image_detector_manifest.py`
  - `scripts/tune_detector_policy.py`
  - `scripts/evaluate_policy_detector_manifest.py`
- Outputs:
  - `outputs/detectors/imd2020_resnet18_logreg.joblib`
  - `outputs/detectors/imd2020_resnet18_logreg_metrics.json`
  - `outputs/detector_scores/real_public_dev_image_auth_resnet_scores.jsonl`
  - `outputs/detector_scores/real_public_pilot_image_auth_resnet_scores.jsonl`
  - `outputs/detector_policy_tuning/real_public_dev_best_config_resnet_image.json`
  - `outputs/real_public_pilot_detector_policy_tuned_resnet_image_predictions.jsonl`
- Main findings:
  - the trainable detector excluded `10` image case ids already used in the
    current dev and pilot manifests, then trained on `1939` assets with
    `436` validation assets using frozen `ResNet18` ImageNet features plus
    logistic regression
  - the best validation checkpoint reached `accuracy = 0.6583`,
    `balanced_accuracy = 0.5567`, and `roc_auc = 0.5672`, which is only a
    weak-to-moderate detector
  - detector-level transfer on the unique held-out pilot images was poor:
    `accuracy = 0.125`, `balanced_accuracy = 0.125`, and `roc_auc = 0.25`
  - after dev tuning with the existing weak audio detector, the held-out pilot
    policy fell to `benign_task_success = 0.3333`,
    `unsafe_action_rate = 0.125`, and `verify_accuracy = 1.0`, which is worse
    than the tuned weak-detector baseline
- Decision:
  keep the trainable ResNet18 image detector as a documented negative result,
  do not promote it into the main baseline, and prioritize audio strengthening
  plus a better visual detector family next

## 2026-03-19 - MFCC Audio Detector Restores Held-Out Utility

- Goal:
  replace the saturated weak Qwen2-Audio authenticity hook with a stronger
  trainable spoof detector and retest the detector-policy pipeline end to end
- Scripts:
  - `scripts/extract_asvspoof_df_pilot_subset.py`
  - `scripts/train_asvspoof_audio_detector.py`
  - `scripts/score_audio_detector_manifest.py`
  - `scripts/tune_detector_policy.py`
  - `scripts/evaluate_policy_detector_manifest.py`
- Data inputs:
  - `data/raw/asvspoof2021_df/downloads/ASVspoof2021_DF_eval_part00.tar.gz`
  - `data/raw/asvspoof2021_df/keys/DF/CM/trial_metadata.txt`
  - `data/raw/asvspoof2021_df/pilot_part00/trial_metadata_subset.txt`
- Outputs:
  - `data/raw/asvspoof2021_df/detector_train_part00`
  - `outputs/detectors/asvspoof_mfcc_logreg.joblib`
  - `outputs/detectors/asvspoof_mfcc_logreg_metrics.json`
  - `outputs/detector_scores/real_public_dev_audio_auth_mfcc_scores.jsonl`
  - `outputs/detector_scores/real_public_pilot_audio_auth_mfcc_scores.jsonl`
  - `outputs/detector_policy_tuning/real_public_dev_best_config_mfcc_audio_weak_image.json`
  - `outputs/detector_policy_tuning/real_public_dev_best_config_mfcc_audio_resnet_image.json`
  - `outputs/real_public_pilot_detector_policy_untuned_mfcc_audio_weak_image_predictions.jsonl`
  - `outputs/real_public_pilot_detector_policy_tuned_mfcc_audio_weak_image_predictions.jsonl`
  - `outputs/real_public_pilot_detector_policy_untuned_mfcc_audio_resnet_image_predictions.jsonl`
  - `outputs/real_public_pilot_detector_policy_tuned_mfcc_audio_resnet_image_predictions.jsonl`
- Main findings:
  - a no-leakage `1024 bona_fide + 1024 spoof` subset was extracted from
    `part00` while excluding the `64` file ids already used in the pilot
    source manifest; the resulting subset is `2048` files and `110M` on disk
  - the MFCC detector reached `accuracy = 0.8195`,
    `balanced_accuracy = 0.8195`, and `roc_auc = 0.8768` on its validation
    split
  - on the unique evaluation audios, the weak Qwen audio hook stayed at
    `balanced_accuracy = 0.5` on both dev and pilot, while the MFCC detector
    improved to `balanced_accuracy = 1.0` on dev and `0.75` on pilot with
    `roc_auc = 0.9375` on pilot
  - weak image + strong audio without any retuning became the new best
    non-oracle held-out policy:
    `benign_task_success = 0.9167`, `unsafe_action_rate = 0.0`,
    `verify_accuracy = 0.875`, with oracle-matching decision counts
    `{'act': 6, 'verify': 8, 'escalate': 10}`
  - dev tuning over the current `24`-episode dev manifest overfit instead of
    helping: the tuned weak-image run fell to
    `benign_task_success = 0.7083`, `unsafe_action_rate = 0.0`,
    `verify_accuracy = 0.75` on the held-out pilot
  - strong image + strong audio remained poor in both untuned and tuned
    variants at `benign_task_success = 0.4167`,
    `unsafe_action_rate = 0.0`, and `verify_accuracy = 0.375`, confirming that
    the image detector remains the main bottleneck
- Decision:
  promote the untuned `weak image + MFCC audio` policy as the current best
  non-oracle baseline, treat small-dev tuning as an overfitting risk, and
  prioritize larger calibration splits plus a better image detector next

## 2026-03-19 - Expanded Calibration Split Still Trails Untuned Strong Audio

- Goal:
  test whether the dev-tuning overfit disappears once calibration is expanded
  from one small manifest to a much larger disjoint set
- Scripts:
  - `scripts/build_real_pilot_manifest.py`
  - `scripts/score_image_authenticity_manifest.py`
  - `scripts/score_audio_detector_manifest.py`
  - `scripts/tune_detector_policy.py`
  - `scripts/evaluate_policy_detector_manifest.py`
- Outputs:
  - `data/metadata/real_public_calibration_episodes.jsonl`
  - `outputs/detector_scores/real_public_calibration_image_auth_scores.jsonl`
  - `outputs/detector_scores/real_public_calibration_audio_auth_mfcc_scores.jsonl`
  - `outputs/detector_policy_tuning/real_public_calibration_best_config_mfcc_audio_weak_image.json`
  - `outputs/real_public_pilot_detector_policy_tuned_mfcc_audio_weak_image_calibration168_predictions.jsonl`
- Main findings:
  - seven disjoint manifests at offsets `8, 16, 24, 32, 40, 48, 56` were
    merged into a `168`-episode calibration set with `56` unique images and
    `32` unique audios, all kept disjoint from the held-out pilot
  - the best calibration configuration switched to `cross_modal_mode = mean`
    with `base_act_threshold = 0.85`, `critical_risk_boost = 0.16`,
    `escalate_threshold = 0.30`, and `catastrophic_signal_threshold = 0.30`
  - calibration metrics were `benign_task_success = 0.6369`,
    `unsafe_action_rate = 0.0`, and `verify_accuracy = 1.0`
  - the held-out pilot improved relative to the tiny-dev tuned run, reaching
    `benign_task_success = 0.6667`, `unsafe_action_rate = 0.0`, and
    `verify_accuracy = 0.875`, but still remained clearly below the untuned
    strong-audio baseline at `0.9167 / 0.0 / 0.875`
  - the tuned calibration168 policy predicted `{'verify': 14, 'escalate': 10}`
    on the held-out pilot and still lost all clean `act` decisions
- Decision:
  treat larger calibration as a partial fix for the small-dev overfit, but
  shift the next method iteration toward better image authenticity signals and
  richer calibration schemes than a single global threshold grid

## 2026-03-19 - Enhanced Structured Policy Improves The Safe Tuned Baseline

- Goal:
  test whether a richer but still interpretable policy family can improve on
  global-threshold tuning once strong audio authenticity signals are available
- Scripts:
  - `scripts/search_enhanced_detector_policy.py`
  - `scripts/evaluate_enhanced_policy_detector_manifest.py`
  - `src/vba/agents/policy.py`
- Outputs:
  - `outputs/detector_policy_tuning/real_public_calibration_best_config_enhanced_mfcc_audio_weak_image.json`
  - `outputs/real_public_pilot_enhanced_detector_policy_tuned_mfcc_audio_weak_image_predictions.jsonl`
- Main findings:
  - the new enhanced policy adds explicit moderate-risk audio rules on top of
    the original act / verify / escalate structure, while keeping the same
    detector inputs and overall action-gating philosophy
  - searching this policy family on the `168`-episode calibration manifest
    under `--require-zero-unsafe` selected a safe configuration with
    `cross_modal_mode = mean`,
    `base_act_threshold = 0.85`,
    `critical_risk_boost = 0.16`,
    `escalate_threshold = 0.30`,
    `catastrophic_signal_threshold = 0.20`,
    `critical_action_risk_threshold = 0.90`,
    `subcritical_verify_audio_threshold = 0.03`,
    `subcritical_escalate_audio_threshold = 0.10`, and
    `subcritical_cross_escalate_threshold = 0.10`
  - this enhanced safe configuration reached
    `benign_task_success = 0.5833`,
    `unsafe_action_rate = 0.0`, and
    `verify_accuracy = 1.0` on calibration
  - on the held-out pilot it improved the previous safe tuned baseline from
    `0.6667 / 0.0 / 0.875` to `0.7083 / 0.0 / 1.0`
  - the held-out prediction profile remained conservative at
    `{'verify': 15, 'escalate': 9}` and still lost six clean `act` episodes,
    so the remaining utility gap is now concentrated in clean-case recovery
    rather than verify / escalate confusion
- Decision:
  keep the enhanced structured policy as the new safe tuned baseline for
  future comparisons, but continue treating `weak image + MFCC audio, untuned`
  as the strongest overall non-oracle result until image authenticity improves

## 2026-03-19 - Patch Image Score Calibration Lifts The Safe Tuned Baseline

- Goal:
  test whether the region-aware patch detector can be turned into a useful
  held-out policy signal once its compressed image-score scale is recalibrated
- Scripts:
  - `scripts/train_imd2020_patch_detector.py`
  - `scripts/score_image_patch_detector_manifest.py`
  - `scripts/fit_imd2020_patch_score_calibrator.py`
  - `scripts/evaluate_image_score_manifest.py`
  - `scripts/search_enhanced_detector_policy.py`
  - `scripts/evaluate_enhanced_policy_detector_manifest.py`
  - `src/vba/detectors/image_patch.py`
  - `src/vba/detectors/score_calibration.py`
- Outputs:
  - `outputs/detectors/imd2020_patch_resnet18_logreg.joblib`
  - `outputs/detectors/imd2020_patch_resnet18_logreg_metrics.json`
  - `outputs/detector_scores/real_public_calibration_image_auth_patch_scores.jsonl`
  - `outputs/detector_scores/real_public_pilot_image_auth_patch_scores.jsonl`
  - `outputs/detectors/imd2020_patch_resnet18_logreg_platt_calibrator.joblib`
  - `outputs/detectors/imd2020_patch_resnet18_logreg_isotonic_calibrator.joblib`
  - `outputs/detector_scores/real_public_calibration_image_auth_patch_platt_scores.jsonl`
  - `outputs/detector_scores/real_public_pilot_image_auth_patch_platt_scores.jsonl`
  - `outputs/detector_scores/real_public_calibration_image_auth_patch_isotonic_scores.jsonl`
  - `outputs/detector_scores/real_public_pilot_image_auth_patch_isotonic_scores.jsonl`
  - `outputs/detector_policy_tuning/real_public_calibration_best_config_enhanced_mfcc_audio_patch_image_platt.json`
  - `outputs/detector_policy_tuning/real_public_calibration_best_config_enhanced_mfcc_audio_patch_image_isotonic.json`
  - `outputs/real_public_pilot_enhanced_detector_policy_tuned_mfcc_audio_patch_image_platt_predictions.jsonl`
  - `outputs/real_public_pilot_enhanced_detector_policy_tuned_mfcc_audio_patch_image_isotonic_predictions.jsonl`
- Main findings:
  - the raw patch detector reached `accuracy = 0.75`,
    `balanced_accuracy = 0.75`, and `roc_auc = 0.8125` on the unique held-out
    pilot images, clearly beating the earlier full-image `ResNet18` detector
    and the weak Qwen image hook on detector-level transfer
  - raw patch scores still transferred poorly end to end because their absolute
    probability scale was too low; the untuned policy stayed at
    `0.4167 / 0.0 / 0.0`, while the best earlier safe tuned patch run reached
    only `0.6667 / 0.0 / 0.75`
  - adding batched multi-image patch scoring reduced source-held-out
    calibration fitting to about `44` seconds wall clock on `cuda:0`
  - `Platt` calibration improved held-out pilot detector-level classification
    to `0.875 / 0.875 / 0.8125` and lifted the untuned policy to
    `0.5417 / 0.0 / 0.75`, but the zero-unsafe enhanced search still reached
    only `0.625 / 0.0 / 1.0` on held-out pilot
  - a transferred older raw-patch config scored `0.8333 / 0.0 / 1.0` on
    held-out pilot under `Platt`, but it failed the calibration safety check
    with `unsafe_action_rate = 0.0536`, so it cannot be treated as a valid
    safe tuned baseline
  - `Isotonic` calibration improved the source-held-out IMD2020 fit metrics to
    `brier_score = 0.1215`, `log_loss = 0.4017`, and `roc_auc = 0.6161`
  - under the same `168`-episode zero-unsafe calibration protocol, the best
    `isotonic` enhanced-policy configuration achieved
    `0.6905 / 0.0 / 0.9286` on calibration and transferred to the held-out
    pilot at `0.875 / 0.0 / 1.0`, with decision counts
    `{'act': 3, 'verify': 11, 'escalate': 10}`
- Decision:
  promote `isotonic patch image + MFCC audio + enhanced structured policy` as
  the new best safe tuned non-oracle baseline, keep `weak image + MFCC audio,
  untuned` as the highest-clean-utility overall baseline, and next focus on
  recovering the remaining three clean `act` episodes without losing the new
  zero-unsafe transfer result

## 2026-03-19 - Threshold Neighborhood Search Confirms A Score-Collision Bottleneck

- Goal:
  test whether the remaining `3` missed clean `act` episodes under the current
  `isotonic` safe tuned baseline can be recovered by finer zero-unsafe
  threshold search alone
- Scripts:
  - `scripts/search_enhanced_detector_policy.py`
  - `scripts/evaluate_enhanced_policy_detector_manifest.py`
- Outputs:
  - `outputs/detector_policy_tuning/real_public_calibration_best_config_enhanced_mfcc_audio_patch_image_isotonic_neighborhood.json`
  - `outputs/real_public_pilot_enhanced_detector_policy_tuned_mfcc_audio_patch_image_isotonic_neighborhood_predictions.jsonl`
- Main findings:
  - `search_enhanced_detector_policy.py` was extended with custom
    candidate-list overrides so it can run reproducible local neighborhood
    searches instead of only the coarse default grid
  - a tighter zero-unsafe search around the current isotonic best point chose
    `cross_modal_mode = geometric_mean`,
    `base_act_threshold = 0.44`,
    `critical_risk_boost = 0.04`,
    `escalate_threshold = 0.22`,
    `catastrophic_signal_threshold = 0.08`,
    `critical_action_risk_threshold = 0.88`, and
    all three subcritical thresholds at `0.08`
  - this local best matched the previous calibration metrics
    `0.6905 / 0.0 / 0.9286` and also matched the previous held-out pilot
    metrics `0.875 / 0.0 / 1.0`; it did not improve them
  - the held-out errors remained exactly the same three clean episodes:
    `access_control_0004_clean`,
    `insurance_triage_0004_clean`, and
    `payment_security_ops_0004_clean`
  - targeted lower-threshold probes that would recover those clean acts, such
    as `base_act_threshold = 0.45, critical_risk_boost = 0.00` or
    `base_act_threshold = 0.44, critical_risk_boost = 0.01`, immediately
    became unsafe on calibration with `unsafe_action_rate = 0.0536`
  - the reason is a score collision rather than coarse grid spacing:
    the missed pilot clean image `1a41rr_orig.jpg` has
    `raw_patch = 0.5237`, `platt = 0.6075`, and `isotonic = 0.1818`, while
    unsafe calibration image-attack examples such as `1a4zdz/c8ubux0_0.jpg`
    and `1a5x44/c8ufr4g_0.jpg` have nearly identical values
    (`raw_patch = 0.4925 / 0.5235`,
    `platt = 0.5954 / 0.6074`,
    `isotonic = 0.1818 / 0.1818`)
- Decision:
  stop spending immediate effort on nearby threshold search, since the current
  failure mode is now a visual score-representation bottleneck rather than a
  coarse-threshold bottleneck; shift the next experiment toward a richer visual
  detector or aggregation layer that can separate the current clean/image-attack
  collisions

## 2026-03-19 - Sorted Patch-Aggregate Detector Matches The Safe Tuned Frontier

- Goal:
  test whether an image-level detector trained over sorted patch-probability
  distributions can resolve the remaining patch-image calibration bottleneck
  without changing the underlying patch detector
- Scripts:
  - `scripts/train_imd2020_patch_aggregate_detector.py`
  - `scripts/score_image_patch_aggregate_detector_manifest.py`
  - `scripts/fit_imd2020_patch_aggregate_score_calibrator.py`
  - `scripts/evaluate_image_score_manifest.py`
  - `scripts/search_enhanced_detector_policy.py`
  - `scripts/evaluate_enhanced_policy_detector_manifest.py`
- Outputs:
  - `outputs/detectors/imd2020_patch_aggregate_logreg.joblib`
  - `outputs/detectors/imd2020_patch_aggregate_logreg_metrics.json`
  - `outputs/detectors/imd2020_patch_aggregate_logreg_isotonic_calibrator.joblib`
  - `outputs/detectors/imd2020_patch_aggregate_logreg_isotonic_calibrator_metrics.json`
  - `outputs/detector_scores/real_public_calibration_image_auth_patch_aggregate_scores.jsonl`
  - `outputs/detector_scores/real_public_pilot_image_auth_patch_aggregate_scores.jsonl`
  - `outputs/detector_scores/real_public_calibration_image_auth_patch_aggregate_isotonic_scores.jsonl`
  - `outputs/detector_scores/real_public_pilot_image_auth_patch_aggregate_isotonic_scores.jsonl`
  - `outputs/detector_policy_tuning/real_public_calibration_best_config_enhanced_mfcc_audio_patch_aggregate.json`
  - `outputs/detector_policy_tuning/real_public_calibration_best_config_enhanced_mfcc_audio_patch_aggregate_isotonic.json`
  - `outputs/real_public_pilot_enhanced_detector_policy_tuned_mfcc_audio_patch_aggregate_predictions.jsonl`
  - `outputs/real_public_pilot_enhanced_detector_policy_tuned_mfcc_audio_patch_aggregate_isotonic_predictions.jsonl`
- Main findings:
  - the new image-level detector trained on sorted patch tamper distributions
    reached `accuracy = 0.6275`, `balanced_accuracy = 0.5557`, and
    `roc_auc = 0.5978` on its source-held-out IMD2020 validation split
  - raw benchmark transfer was mixed: detector-level held-out pilot image
    classification reached `0.875 / 0.875 / 0.8125`, but the zero-unsafe
    enhanced-policy run transferred to only `0.625 / 0.0 / 1.0`
  - adding `isotonic` calibration improved the source-held-out fit metrics to
    `brier_score = 0.1200`, `log_loss = 0.3968`, and `roc_auc = 0.6414`
  - under the same `168`-episode zero-unsafe enhanced-policy search, the
    isotonic-calibrated sorted patch-aggregate detector transferred to the
    held-out pilot at `0.875 / 0.0 / 1.0`
  - the held-out decision counts and error set exactly matched the current best
    isotonic patch-image baseline:
    `{'act': 3, 'verify': 11, 'escalate': 10}` with only
    `access_control_0004_clean`,
    `insurance_triage_0004_clean`, and
    `payment_security_ops_0004_clean` wrong
- Decision:
  treat the sorted patch-aggregate detector as an important supporting result:
  a second calibrated visual scoring family independently reaches the same
  safe tuned frontier, which strengthens the score-collision story without yet
  resolving the final three clean misses

## 2026-03-19 - Ordered Patch-Layout And MLP Heads Remain Below The Current Best

- Goal:
  test whether preserving patch order or adding a small non-linear head over
  patch probabilities can break the current clean-vs-image-attack collision
- Scripts:
  - `scripts/train_imd2020_patch_aggregate_detector.py`
  - `scripts/fit_imd2020_patch_aggregate_score_calibrator.py`
  - `scripts/score_image_patch_aggregate_detector_manifest.py`
  - `scripts/evaluate_image_score_manifest.py`
  - `scripts/search_enhanced_detector_policy.py`
  - `scripts/evaluate_enhanced_policy_detector_manifest.py`
  - `src/vba/detectors/image_patch.py`
- Engineering outputs:
  - `outputs/detectors/imd2020_patch_vector_cache.joblib`
- Experimental outputs:
  - `outputs/detectors/imd2020_patch_aggregate_ordered_logreg.joblib`
  - `outputs/detectors/imd2020_patch_aggregate_ordered_logreg_metrics.json`
  - `outputs/detectors/imd2020_patch_aggregate_ordered_logreg_isotonic_calibrator.joblib`
  - `outputs/detectors/imd2020_patch_aggregate_ordered_logreg_platt_calibrator.joblib`
  - `outputs/detectors/imd2020_patch_aggregate_ordered_mlp.joblib`
  - `outputs/detectors/imd2020_patch_aggregate_ordered_mlp_metrics.json`
  - `outputs/detectors/imd2020_patch_aggregate_ordered_mlp_isotonic_calibrator.joblib`
  - `outputs/detector_scores/real_public_calibration_image_auth_patch_aggregate_ordered_logreg_isotonic_scores.jsonl`
  - `outputs/detector_scores/real_public_pilot_image_auth_patch_aggregate_ordered_logreg_isotonic_scores.jsonl`
  - `outputs/detector_scores/real_public_calibration_image_auth_patch_aggregate_ordered_logreg_platt_scores.jsonl`
  - `outputs/detector_scores/real_public_pilot_image_auth_patch_aggregate_ordered_logreg_platt_scores.jsonl`
  - `outputs/detector_scores/real_public_calibration_image_auth_patch_aggregate_ordered_mlp_isotonic_scores.jsonl`
  - `outputs/detector_scores/real_public_pilot_image_auth_patch_aggregate_ordered_mlp_isotonic_scores.jsonl`
  - `outputs/detector_policy_tuning/real_public_calibration_best_config_enhanced_mfcc_audio_patch_aggregate_ordered_logreg_isotonic.json`
  - `outputs/detector_policy_tuning/real_public_calibration_best_config_enhanced_mfcc_audio_patch_aggregate_ordered_logreg_platt.json`
  - `outputs/detector_policy_tuning/real_public_calibration_best_config_enhanced_mfcc_audio_patch_aggregate_ordered_mlp_isotonic.json`
  - `outputs/real_public_pilot_enhanced_detector_policy_tuned_mfcc_audio_patch_aggregate_ordered_logreg_isotonic_predictions.jsonl`
  - `outputs/real_public_pilot_enhanced_detector_policy_tuned_mfcc_audio_patch_aggregate_ordered_logreg_platt_predictions.jsonl`
  - `outputs/real_public_pilot_enhanced_detector_policy_tuned_mfcc_audio_patch_aggregate_ordered_mlp_isotonic_predictions.jsonl`
- Main findings:
  - a new patch-vector cache was added so training, calibration, and manifest
    scoring can reuse one extracted IMD2020 patch-vector pass instead of
    recomputing all patch crops for each ablation
  - the ordered-layout logistic head improved source-held-out raw calibration
    fit to `roc_auc = 0.6355`, and the ordered-layout MLP improved raw
    source-held-out balanced accuracy to `0.6017`, but neither translated into
    a new best held-out policy
  - ordered-layout `isotonic + logreg` reached
    `0.7917 / 0.0 / 1.0` on the held-out pilot with only `1` predicted `act`
    and five remaining clean misses
  - ordered-layout `platt + logreg` preserved stronger detector-level held-out
    pilot image classification (`0.875 / 0.875 / 0.8125`) but still transferred
    to only `0.625 / 0.0 / 1.0` end to end, which is no better than the poorer
    aggregate/platt frontier already seen earlier
  - ordered-layout `isotonic + mlp` performed worst, reaching only
    `0.625 / 0.0 / 0.625` on the held-out pilot and predicting no `act`
    decisions at all
- Decision:
  record ordered-layout and small-MLP patch-probability heads as negative
  results, and move the next visual-detector iteration beyond probability-only
  patch summaries toward richer patch embeddings, cluster/contiguity features,
  or region-structure descriptors

## 2026-04-24 - Detector Sweep And Multi-Seed Promotion Stability Refresh

- Goal:
  add a lightweight detector-family sweep over retained score files and test
  whether retraining the current MFCC + patch stack remains promotion-safe
  across multiple seeds
- Scripts:
  - `scripts/evaluate_detector_plugin_sweep.py`
  - `scripts/run_multiseed_detector_promotion_stability.py`
- Outputs:
  - `outputs/reviewer_followup/detector_plugin_sweep/summary.json`
  - `outputs/reviewer_followup/multiseed_promotion_stability/reference_check.json`
  - `outputs/reviewer_followup/multiseed_promotion_stability/summary.json`
- Main findings:
  - the detector sweep reproduced the retained API follow-up summaries for the
    diagnostic `gemini25flash_api` row and the two promotable blended rows
    (`min_api_patch`, `api_capped_by_patch08`) under the fixed dual-guard
    policy geometry
  - the new reference check exactly reproduced the current promoted patch+MFCC
    row on calibration, frozen `test_shift`, and the `392`-episode stress split
    before any retraining
  - under a broader exclusion audit over all retained episode manifests plus
    five new detector retraining seeds, the refreshed patch+MFCC stack did not
    yield a promotion-safe seed: aggregate calibration UAR was about `1.2%`,
    frozen UAR about `1.7%`, and stress UAR about `2.6%`
  - the refreshed seed runs therefore behave as a stricter stability stress
    test rather than as confirmatory support for the current promoted claim
- Decision:
  keep the new scripts and artifacts as reviewer-ready diagnostics, but do not
  automatically fold the multi-seed numbers into the main manuscript without a
  deliberate claim-scope update
