# Verify-Before-Act

This repository is the cleaned NeurIPS 2026 submission workspace for:

`Verify-Before-Act: An Evidence-Integrity Benchmark and Promotion Protocol for Multimodal Agents`

## Canonical Paper Package

- Submission source: `paper/latex/main.tex`
- Submission PDF: `paper/latex/main.pdf`
- Bibliography: `paper/latex/references.bib`
- NeurIPS checklist: `paper/latex/checklist.tex`
- Submission checklist: `paper/submission_final_checklist.md`
- Rebuttal evidence index: `paper/rebuttal_evidence_map.md`

`paper/latex/main.tex` is the only canonical manuscript source. Older markdown
drafts, conversion scaffolding, round-by-round LaTeX backups, build byproducts,
and restored server snapshots have been removed from this cleaned package.

## Repository Layout

- `paper/`
  - canonical submission source, final PDF, editable figure assets, and
    reviewer-facing support notes
- `data/`
  - retained benchmark manifests and small toy/demo media for pipeline checks;
    third-party raw media is referenced but not redistributed
- `outputs/`
  - only retained promoted-row artifacts, bootstrap summaries, reproduction
    outputs, and reviewer-followup summaries cited by the paper
- `docs/`
  - concise research state, experiment record, and retained protocol/data notes
- `scripts/`
  - artifact-level reproduction, submission-consistency, API scoring, and
    retained manifest utility scripts
- `src/`
  - Python package code required by the retained scripts

## Headline Verified Results

- Frozen `test_shift`: `69.8 / 0.0 / 100.0`
- Broader frozen stress (`392` episodes): `66.8 / 0.0 / 95.5`
- Direct VLM+ALM frozen baseline: `45.8 / 0.0 / 21.9`

The paper reports these triplets as:

`decision accuracy / unsafe action rate / verify accuracy`

## Artifact-Level Reproduction

The retained repository supports artifact-level reproduction from saved detector
scores and manifests, not full historical detector-search replay.

Minimal reproduction command:

```bash
bash scripts/reproduce_promoted_rows.sh outputs/repro
```

This regenerates:

- `outputs/repro/calibration_promoted_predictions.jsonl`
- `outputs/repro/frozen_promoted_predictions.jsonl`
- `outputs/repro/stress392_promoted_predictions.jsonl`
- `outputs/repro/frozen_promoted_bootstrap.json`

Submission-facing consistency check:

```bash
python scripts/validate_submission_consistency.py
```

Useful retained utilities:

```bash
python scripts/summarize_episode_manifest.py --manifest data/metadata/real_pilot_episodes.jsonl
python scripts/validate_source_manifest.py --manifest data/metadata/source_manifests/toy_images.jsonl
```

For OpenAI-compatible direct-judge or image-scoring reruns, copy the shape of
`configs/paths_api_example.yaml` and set `VBA_API_KEY` / `VBA_API_BASE_URL`.

## Notes

- Raw `IMD2020` and `ASVspoof 2021 DF` media remain third-party assets and are
  not redistributed by the review artifact bundle. Restore them under
  `data/raw/...` from the official sources if full detector reruns are needed.
- Canonical manuscript figures are the four PNGs in `paper/figures/`; unreferenced
  generated figure render folders are intentionally not retained.
- Historical exploratory search branches and intermediate files were pruned on
  purpose. The retained evidence closure is documented in Appendix F and
  `docs/research_state.md`.
