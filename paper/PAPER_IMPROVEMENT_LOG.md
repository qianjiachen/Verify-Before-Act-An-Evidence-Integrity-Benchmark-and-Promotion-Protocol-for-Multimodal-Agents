# Paper Improvement Log

## Round 8: NeurIPS Writing Polish and Main-Table Readability Pass

Date: 2026-04-25

### Main Issues Found

1. The abstract was slightly too dense for a NeurIPS-style first read and spent too many words on caveats before stating the contribution cleanly.
2. Several main-text phrases sounded self-evaluative rather than evidence-driven, especially around the empirical story, uncertainty discussion, and protocol status.
3. The main results table used narrow paragraph columns that made the status column wrap heavily and weakened scanability.
4. The validity wording used "pre-registered" where the manuscript evidence supports the safer phrase "frozen promotion rule."

### Main Fixes

1. Rewrote the abstract to 195 words while preserving the benchmark definition, headline metrics, scoped claim boundary, and safety--utility takeaway.
2. Replaced overconfident or meta-review phrasing with more neutral NeurIPS reviewer-facing language.
3. Reformatted the main results table with compact row labels, explicit `Cal. UAR` and `Stress UB` headers, and shorter role labels.
4. Softened the validity-contract wording from "pre-registered promotion rule" to "frozen promotion rule."

### Validation

- `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex` passes.
- `python scripts/validate_submission_consistency.py` passes.

## Round 8: NeurIPS E\&D Review-Readiness Pass

Date: 2026-04-26

### Main Fixes

1. Removed the manual non-anonymous style override from `paper/latex/main.tex`,
   letting the NeurIPS submission style render the standard anonymous author
   block.
2. Added an early clarification that deterministic labels instantiate one
   auditable operational policy, not universal ground truth for every
   organization.
3. Added clean-act recovery directly to the main results table so the utility
   cost of zero-observed-unsafe promotion is visible at a glance.
4. Narrowed the direct-baseline interpretation: current direct adjudicators do
   not close the gap under the released matched scalar-score interface, but this
   does not rule out richer agentic verifiers or semantic consistency modules.
5. Strengthened the limitations discussion around metadata/template shortcuts
   and clarified that privileged construction fields are diagnostic, not
   deployable evidence.
6. Cleaned stale submission wording in the manuscript and reviewer-facing notes,
   including the outdated `Section 6.3` references and the Appendix L/O paired
   significance pointer.

### Validation

- `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex` passes.
- No undefined references/citations or overfull boxes are reported in
  `paper/latex/main.log`.
- `python scripts/validate_submission_consistency.py` passes.
- Final PDF remains 33 pages, with main paper content ending before references and appendix.
- No overfull boxes were reported in `main.log`; remaining warnings are underfull boxes in narrow appendix/table/path cells.

### PDFs

- `paper/latex/main_round8_before_writing_pass.pdf` -- before this writing pass.
- `paper/latex/main_round8_writing_pass.pdf` -- after this writing pass.

## Round 1: NeurIPS E&D Readiness Pass

Date: 2026-04-24

### Main Fixes

1. Removed the duplicated full main-body copy from `paper/latex/main.tex`, keeping a single compact main paper before references and appendix.
2. Added a claim-hierarchy table to separate benchmark claims, promoted-row evidence, diagnostic observations, and explicit non-claims.
3. Reworded headline safety language from bare "zero unsafe" to "zero observed unsafe actions" where it matters most.
4. Added a benchmark-validity paragraph explaining that the controlled deterministic labels are auditable reference-policy labels, not universal deployment ground truth.
5. Strengthened the main result table caption with split size and gold-label mix.
6. Added uncertainty wording for utility intervals and small-split interpretation.
7. Preserved submission-consistency literals for paired significance checks in Appendix L.

### Validation

- `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex` passes.
- `python scripts/validate_submission_consistency.py` passes.
- Duplicate `1. Introduction` marker removed; only one main introduction remains.
- Main body ends around page 7, references begin before appendix, and Appendix A begins around page 10 in the generated auxiliary metadata.

### Remaining Recommendations

1. If strict submission packaging requires a separate supplementary PDF, split appendix/checklist from `main.pdf`.
2. Add direct multimodal prompt/config details if space permits.
3. Consider adding confidence intervals directly inside the main results table if the page budget remains comfortable.

## Round 2: Experiment Evidence Strengthening

Date: 2026-04-24

### Main Fixes

1. Generated `outputs/reviewer_followup/main_table_ci_and_subgroups.json` from existing frozen predictions.
2. Added main-text uncertainty wording with core frozen decision-accuracy intervals for the transparent, API+patch, and direct VLM+ALM rows.
3. Added Appendix L with stratified bootstrap confidence intervals, exact unsafe-rate upper bounds, scenario subgroup results, and pattern subgroup results.
4. Kept all added evidence artifact-backed; no new API results or unverified numbers were introduced.

### Validation

- `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex` passes.
- Final compile reports no overfull boxes.
- `python scripts/validate_submission_consistency.py` passes.

### Credential Note

The user provided external API and SSH credentials during this round. They were not written to the repository, command lines, logs, or generated paper artifacts.

## Round 3: Acceptance-Risk Reduction Pass

Date: 2026-04-24

### Main Fixes

1. Added a main-text benchmark validity contract that separates internal validity, construct validity, and external validity.
2. Added a main-text explanation of the direct VLM+ALM judge as a full-coverage comparator rather than an exhaustively tuned promoted row.
3. Added Appendix M with direct multimodal baseline configuration details: score-combination rule, thresholds, calibration role, frozen result, and stress result.
4. Strengthened limitations with a two-track expansion plan: larger frozen disjoint core plus expert-audited natural/missing/asynchronous modality slices.

### Intended Reviewer Impact

These edits directly address likely borderline-review concerns about artificial gold labels, naturalism, direct-baseline fairness, and benchmark scale without adding unsupported new claims.

## Round 4: Expanded-Core336 Diagnostic Pass

Date: 2026-04-24

### Main Fixes

1. Added a 336-episode expanded disjoint core manifest with balanced scenario/pattern coverage and zero source-asset overlap against calibration, frozen core, and stress splits.
2. Ran a five-seed detector retraining diagnostic on the remote GPU server and pulled the resulting summaries into `outputs/reviewer_followup/expanded_core336/`.
3. Added Appendix M to report the diagnostic as a boundary result rather than a promoted row: no retrained seed preserved zero unsafe actions across all frozen evaluation splits.
4. Updated limitations and reproducibility wording to distinguish deterministic artifact replay from full detector retraining invariance.

### Interpretation

The result is intentionally not used as a new headline. It strengthens the paper by showing that the authors attempted the reviewer-requested scale/retraining check and honestly found a detector-stability boundary, supporting the existing conservative claim hierarchy.

## Round 5: Direct-Adjudicator Completion Pass

Date: 2026-04-24

### Main Fixes

1. Completed the previously partial `gpt-5.2` direct-judge prompt/model sweep under the same calibration-only threshold rule used for other direct-adjudicator rows.
2. Added the completed `gpt-5.2` evidence-integrity row to Appendix N and the main-text direct-baseline discussion.
3. Fixed `scripts/evaluate_direct_judge_prompt_sweep.py` so partial reruns no longer overwrite the aggregate summary and so completed runs suppress stale error entries.

### Result

- `gpt-5.2` evidence-integrity prompt: calibration `45.8 / 0.0 / 83.9`, frozen `36.5 / 1.0 / 62.5`, stress `52.3 / 0.0 / 59.1`.
- This strengthens the negative finding that stronger generic direct adjudication still does not close the promoted-row safety/utility gap.

## Round 6: External Detector Family Follow-Up

Date: 2026-04-24

### Main Fixes

1. Added session-reuse hardening and prompt-variant support to `scripts/score_image_api_manifest.py`.
2. Ran a full `gpt-5.2` image-authenticity scorer over calibration, frozen `test_shift`, and stress392 image assets.
3. Evaluated raw, min-with-patch, capped-by-patch, and an explicit patch-cap sweep under the existing fixed downstream policy geometry.
4. Added a main-text detector-side diagnostic sentence plus reviewer-facing notes documenting the distinction between calibration-best and stress-safe `gpt-5.2` cap families.

### Result

- Raw `gpt-5.2` image scorer is calibration-safe but transfer-unsafe: frozen `72.9 / 3.1 / 87.5`, stress `65.3 / 7.1 / 72.2`.
- Calibration-best patch-cap family (`cap55`) improves frozen utility to `74.0 / 0.0 / 100.0` but still incurs `1.8%` unsafe actions on stress.
- Exploratory stress-safe patch-cap family (`cap70`) reaches frozen `71.9 / 0.0 / 100.0` and stress `70.9 / 0.0 / 95.5`.

### Interpretation

This follow-up improves the paper's honesty and depth: it shows that a stronger external VLM image scorer can produce promising detector-side gains, but family selection under the calibration-only promotion rule still matters. The calibration-best `gpt-5.2` family is not stress-safe, so the stronger `cap70` row is kept diagnostic rather than promoted.

## Round 7: Direct-Baseline Strengthening Pass

Date: 2026-04-25

### Main Fixes

1. Completed the `gemini-2.5-flash` evidence-integrity direct-adjudicator row
   and added it to the direct-baseline discussion and Appendix N table.
2. Ran a new raw local `Qwen2-VL-7B` + `Qwen2-Audio-7B` end-to-end comparator
   on the original image/audio evidence under the same calibration-only
   threshold-selection rule.
3. Added the new raw-baseline evidence to the main-text direct-baseline
   discussion, Appendix N, and Appendix F artifact map.
4. Strengthened the limitations section to state the metadata-shortcut risk
   more directly.
5. Added an `ffmpeg` fallback path in `src/vba/agents/direct_alm.py` so the
   raw audio comparator runs robustly on remote environments where FLAC
   backends are incomplete.

### Result

- `gemini-2.5-flash` evidence-integrity prompt: calibration
  `49.4 / 0.0 / 78.6`, frozen `37.5 / 0.0 / 56.3`, stress
  `53.6 / 0.0 / 51.1`.
- Raw local `Qwen2-VL-7B` + `Qwen2-Audio-7B`: calibration
  `48.2 / 0.0 / 26.8`, frozen `46.9 / 1.0 / 15.6`, stress
  `45.2 / 0.0 / 14.2`.

### Validation

- `latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex` passes.
- `python scripts/validate_submission_consistency.py` passes.
