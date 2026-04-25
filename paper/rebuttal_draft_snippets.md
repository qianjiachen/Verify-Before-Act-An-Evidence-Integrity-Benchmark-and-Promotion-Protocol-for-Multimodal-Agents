# Rebuttal Draft Snippets (NeurIPS 2026)

This file contains concise response templates aligned to
`paper/rebuttal_evidence_map.md`. Keep claims strictly evidence-backed and
attach exact section/table/artifact pointers in every response.

## Usage Rules

- Keep each response to 4-8 sentences.
- Start with one direct answer sentence.
- Cite one main-text location and one artifact path whenever possible.
- Avoid introducing any claim not already in the submitted PDF/supplement.

## 1) Frozen split size / stability

**Template**

We agree that finite-sample uncertainty should be explicit, and we treat it
explicitly rather than as a footnote. In the submitted paper, we report both
the canonical 96-episode frozen split and a broader 392-episode frozen-disjoint
stress split, with bootstrap intervals and one-sided exact binomial unsafe-rate
upper bounds (Results and Appendix L). The promoted row remains
zero-unsafe on both frozen evaluations, while the uncertainty bounds are
reported directly instead of being inferred. We therefore frame the claim as a
within-protocol disjoint-transfer claim, not a cross-dataset guarantee
(Abstract and Limitations).

## 2) Threshold-tuning luck concern

**Template**

We tested this directly with multiple thresholding families, not a single tuned
point. The submitted Appendix reports threshold wrappers, CP-budget sensitivity,
forced non-flat tiers, and threshold-stability bootstrap (Table A6, A10, A11),
with corresponding artifacts under `outputs/reviewer_followup/`. Under the same
zero-unsafe calibration rule, feasible CP budgets select the same practical
threshold family and do not overturn the promoted frozen ranking. This is why
we interpret the result as calibration-screened transfer behavior rather than a
single-threshold lucky hit.

## 3) Baseline coverage concern

**Template**

We expanded baseline coverage along both learned-tabular and end-to-end
multimodal axes. The paper now includes logistic/RF/HistGBDT families and a
full-coverage direct VLM+ALM decision baseline, all evaluated under matched
calibration/frozen/stress protocols. We also include complete prompt/model
adjudication sweeps over the saved direct modality judgments: `gpt-4.1-mini`
with a balanced prompt is too weak on verify routing, `gpt-5.2` reaches only
`36.5 / 1.0 / 62.5` on frozen `test_shift`, and `deepseek-v3.2` with an
evidence-integrity prompt remains the strongest complete direct-adjudicator row
at `51.0 / 1.0 / 68.8`, still below the promoted modular row. On the detector
side, we additionally evaluated a `gpt-5.2` image-scorer family: the raw API
row is calibration-safe but transfer-unsafe, the calibration-best patch-cap
family (`cap55`) still incurs `1.8%` unsafe actions on stress, and only a more
conservative exploratory `cap70` variant restores stress safety
(`71.9 / 0.0 / 100.0` frozen, `70.9 / 0.0 / 95.5` stress). Under the same
zero-unsafe calibration rule and scalar-score interface, these additions
reinforce the same conclusion: stronger generic direct adjudication or generic
VLM image scoring does not by itself yield a clearly stronger promoted
frontier under the current benchmark protocol.

## 4) Scope overclaim concern

**Template**

We intentionally bound scope in multiple places. The Abstract and Limitations
state that claims are within-family disjoint-transfer claims under the current
protocol, not cross-dataset robustness guarantees. The Benchmark and Promotion
Protocol section further defines promotion criteria and marks selector-backed
rows as diagnostic unless all promotion conditions are satisfied. We can further emphasize this sentence in a
camera-ready revision if helpful, but the current submission already applies
this boundary consistently.

## 5) “What should be done next?” concern

**Template**

Our next-step recommendation is deliberately concrete rather than open-ended.
The submitted results suggest the primary remaining bottleneck is image-detector
quality under the current protocol (Results and Conclusion), and Limitations
now gives a concrete expansion target: a larger disjoint frozen core (`300+`
episodes) plus naturally co-captured multimodal episodes. This plan is intended
to tighten uncertainty intervals and reduce shortcut risk while preserving the
same promotion discipline.
