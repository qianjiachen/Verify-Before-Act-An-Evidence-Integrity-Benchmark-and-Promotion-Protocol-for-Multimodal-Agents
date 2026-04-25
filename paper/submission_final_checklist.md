# NeurIPS 2026 E&D Final Submission Checklist

This is a practical pre-submit checklist for the current paper package.

## 1) Format and Anonymity

- Confirm style option is submission mode:
  - `paper/latex/main.tex` uses `\usepackage[eandd]{neurips_2026}`.
- Confirm author block is anonymous.
- Confirm references appear before appendices and the checklist remains last.
- Confirm citation and URL boxes are hidden in the visible PDF.
- Confirm no institution-identifying paths or names appear in visible PDF text.
- Rebuild from scratch and verify:
  - `latexmk -C && latexmk -pdf -bibtex -interaction=nonstopmode -halt-on-error main.tex`
- Confirm the rebuild completes without undefined references/citations.
- Confirm the rebuild completes without material overfull-box warnings.
- Confirm `pdffonts paper/latex/main.pdf` reports embedded fonts only.
- Run consistency gate and require `status=pass`:
  - `python3 scripts/validate_submission_consistency.py --output outputs/reviewer_followup/submission_consistency_check_latest.json`

## 2) Claims vs Evidence

- Abstract/introduction claims align with main reported rows:
  - promoted: `69.8 / 0.0 / 100.0` on frozen `test_shift`
  - stress: `66.8 / 0.0 / 95.5` on `392` frozen-disjoint episodes
  - main results table reports both the `96`-episode canonical split and
    the `392`-episode broader frozen stress split, including the `0.8%`
    one-sided unsafe-rate upper bound for zero-unsafe stress rows.
- Clean utility limitation is visible in the main text:
  - transparent row recovers 5 of 24 clean `act` episodes on core frozen
    (`20.8%`) and 10 of 56 on stress (`17.9%`).
  - API+patch row recovers 11 of 24 (`45.8%`) and 24 of 56 (`42.9%`), but
    remains framed as conservative triage rather than high-automation approval.
- If paired-significance wording is kept in the main results section, ensure the artifact exists:
  - `outputs/reviewer_followup/paired_significance_promoted_vs_direct_multimodal_test_shift.json`
  - wording should keep the shared-sample scope (`n=96`) and the
    pre-specified comparison scope (promoted vs direct VLM+ALM headline row),
    not imply family-wise significance across all appendix diagnostics.
- Diagnostic upper bound remains clearly marked non-promoted:
  - `73.9 / 0.0 / 100.0` selector-backed stage-2.
- Direct-judge prompt/model sweep remains diagnostic and non-promoted:
  - complete sweep aggregate: `outputs/reviewer_followup/direct_judge_prompt_sweep/summary.json`
  - completed `gpt-5.2` evidence-integrity row:
    frozen `36.5 / 1.0 / 62.5`, stress `52.3 / 0.0 / 59.1`
  - strongest complete direct-adjudicator row is `deepseek-v3.2` evidence-integrity:
    frozen `51.0 / 1.0 / 68.8`, stress `53.3 / 0.0 / 47.7`
  - wording should emphasize that this improves verify routing but does not
    close the promoted-row safety/utility gap.
- If the `gpt-5.2` image-scorer cap sweep wording is kept:
  - artifact exists: `outputs/reviewer_followup/gpt52_cap_sweep/summary.json`
  - wording must keep the distinction between:
    - calibration-best family (`cap55`): frozen `74.0 / 0.0 / 100.0`,
      stress `71.7 / 1.8 / 91.5`
    - exploratory stress-safe family (`cap70`): frozen `71.9 / 0.0 / 100.0`,
      stress `70.9 / 0.0 / 95.5`
  - do not present `cap70` as a new promoted row, because the cap-family
    choice itself was not selected by the calibration-only family screen.
- 8-pair panel is clearly marked exploratory (not strict-disjoint claim chain).
- Expanded-core336 retraining diagnostic is clearly marked as a boundary result:
  - manifest has `336` episodes, balanced 84 act, 112 verify, and 140 escalate
    gold labels, with no
    source-asset overlap with calibration/core/stress.
  - five-seed retraining has zero of five promotion-safe seeds; expanded core
    reports `57.6 / 2.3 / 81.1` mean Acc/UAR/Verify.
  - wording should frame this as detector-stability evidence and a scale-up
    target, not as a replacement promoted row.
- Appendix `G--J` diagnostics remain clearly labeled exploratory robustness
  checks rather than confirmatory family-wise hypothesis tests.
- Claim scope boundary is explicit in abstract/limitations:
  - within-family disjoint-transfer claim under current protocol, not cross-dataset robustness guarantee.
- Conclusion keeps the same narrow scope:
  - benchmark/protocol/artifact contribution, not deployment-ready detector
    or automatic approval guarantee.

## 3) Reproducibility and Artifacts

- Appendix F includes:
  - split manifests
  - promoted config path
  - prediction artifact paths
  - third-party asset terms
  - exact command-line reproduction section
- Reproduction script exists and runs:
  - `scripts/reproduce_promoted_rows.sh`
- Submission consistency script exists and runs:
  - `scripts/validate_submission_consistency.py`
- Retained utility scripts cited by docs exist and run on the local package:
  - `scripts/summarize_episode_manifest.py`
  - `scripts/validate_source_manifest.py`
  - `scripts/extract_asvspoof_df_pilot_subset.py`
- Direct-judge/API rerun support is present but optional for artifact-level
  reproduction:
  - `configs/paths_api_example.yaml`
  - `scripts/evaluate_direct_multimodal_judge_manifest.py`
  - `scripts/evaluate_direct_judge_prompt_sweep.py`
  - `scripts/score_image_api_manifest.py`
- Smoke check script output dir:
  - `outputs/repro/` contains calibration/frozen/stress prediction files and frozen bootstrap summary.

## 4) Checklist Consistency

- `paper/latex/checklist.tex` wording is consistent with manuscript:
  - open access answer references anonymized supplementary bundle
  - compute answer distinguishes release-path compute vs broader historical search
  - license answer references Appendix F third-party asset terms

## 5) Rebuttal Preparedness

- Keep this evidence index ready:
  - `paper/rebuttal_evidence_map.md`
- Keep a short response-template draft aligned to that index:
  - `paper/rebuttal_draft_snippets.md`
- Before submission, verify all paths referenced there still exist.

## 6) Final Packaging

- Include only required supplementary files for anonymous review.
- Ensure supplementary archive does not contain hidden metadata that de-anonymizes authors.
- Exclude restored server snapshots, LaTeX build byproducts, round backup files,
  Python caches, and unreferenced generated figure render folders.
- Preserve canonical state docs for handoff:
  - `docs/research_state.md`
