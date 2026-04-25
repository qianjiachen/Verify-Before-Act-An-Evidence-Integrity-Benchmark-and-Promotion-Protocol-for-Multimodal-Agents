# NeurIPS 2026 Expert Review Notes

Date: 2026-04-24

Paper: `paper/latex/main.tex`

## Overall Assessment

This is a promising Evaluations & Datasets style submission: the problem is timely, the benchmark framing is clear, and the paper is unusually honest about the safety--utility frontier. The strongest acceptance arguments are reproducibility, explicit promotion rules, decision-centric metrics, and the broader frozen stress split. The main risks are format compliance, perceived benchmark artificiality, limited detector breadth, and a contribution story that can look like "a small synthetic benchmark plus a conservative baseline" unless sharpened.

## Likely Reviewer Scores

- Current trajectory if submitted as-is: borderline accept / weak accept for E&D, but with a significant desk-check risk if the duplicated main text and page structure violate the template expectations.
- After fixing format and sharpening the main narrative: solid weak accept / accept potential, especially if positioned as an evaluation protocol rather than a model paper.

## Highest-Priority Fixes

1. **Remove or relocate duplicated main text.**
   - `main.tex` begins with a compact paper body at lines 105--544 and then restarts with a full paper body at line 548.
   - The PDF is 26 pages, with references beginning around line 1834 and appendices/checklist after that.
   - NeurIPS 2026 main-track guidance says the main text is limited to nine content pages including figures and tables; the E&D call follows main-track formatting expectations. The current structure looks risky even if much of the later material is intended as appendix.
   - Recommended fix: keep exactly one 9-page main body, move all diagnostics to appendix after `\appendix`, and ensure references/checklist are outside the content-page count according to the official template.

2. **Make the paper's claim hierarchy impossible to misread.**
   - The manuscript reports several rows: transparent modular, API+patch, API-only, selector upper bound, direct VLM+ALM.
   - Reviewers may ask which is the actual contribution and which is merely diagnostic.
   - Recommended fix: add a compact "Claim / Evidence / Not claimed" box in the main text:
     - Claim 1: benchmark and promotion protocol are reproducible.
     - Claim 2: transparent modular baseline safely transfers within the released split family.
     - Claim 3: detector quality, especially image authenticity, is the main bottleneck.
     - Not claimed: deployment safety, generalization to unseen source corpora, or a new SOTA forensic detector.

3. **Strengthen the benchmark-validity argument.**
   - The gold labels are deterministic rules over scenario risk and compromise pattern.
   - This is auditable, but a skeptical reviewer may call it artificial or policy-engineered.
   - Recommended fix: add a short validity subsection answering:
     - Why these scenarios are realistic enough for evaluation.
     - Why `verify` versus `escalate` semantics are operationally meaningful.
     - What validity is established and what is not established.
     - How third-party raw assets and templated text limit external validity.

4. **Reduce over-claiming around zero unsafe actions.**
   - The paper already reports upper bounds, which is good.
   - Still, repeated `0.0 UAR` language can invite "small n" criticism.
   - Recommended fix: in the abstract and first results paragraph, write "0 observed unsafe actions" before or alongside "0.0% UAR", and always pair it with the exact one-sided 95% upper bound.

5. **Make the direct multimodal baseline look maximally fair.**
   - Direct VLM+ALM is a useful comparator, but reviewers may suspect prompt weakness or implementation choices.
   - Recommended fix: add the exact model family, prompt summary, allowed inputs, decoding parameters, and whether any prompt tuning was attempted in the main text or a prominent appendix table.
   - If possible, add one stronger direct-agent baseline or at least a "best-effort prompt variants tried" table.

## Methodology Concerns

### Calibration Reuse

The limitations section acknowledges adaptive calibration reuse. This is important and should be moved earlier or stated more concretely:

- Separate "frozen evaluation" from "development selection" in a diagram or table.
- Clarify exactly which choices were locked before `test_shift`.
- State whether API+patch was developed after seeing frozen results; if yes, keep it framed as follow-up rather than primary evidence.

### Dataset Size and Statistical Power

The 96-episode core frozen split is small. The 392-episode stress split helps, but reviewers may still question confidence intervals for utility and subgroup behavior.

Recommended additions:

- Put `n` values directly in every main result table header.
- Add confidence intervals for decision accuracy and verify accuracy, not only unsafe-action upper bounds.
- Add subgroup table by compromise type and scenario family in the main paper or first appendix page.

### Shortcut Risk

The paper discusses metadata shortcuts and offset panels, which is good. The main text should include a one-sentence result from the shortcut audit:

- What shortcut was tested.
- Whether it explained the promoted row.
- Where full details are.

### Detector Breadth

The paper openly admits no broad plug-in sweep against stronger forensic/audio models. For acceptance, the paper should avoid sounding detector-complete.

Recommended wording:

- "This benchmark exposes a detector-limited frontier" rather than "we identify the detector-side bottleneck" unless the evidence covers multiple strong detectors.
- Emphasize that API+patch is a proof-of-diagnostic-sensitivity, not a comprehensive detector study.

## Presentation Improvements

1. **Condense repetitive result narrative.**
   - The same triplets are repeated many times.
   - Keep the headline numbers in abstract, main table, and conclusion; use references elsewhere.

2. **Use more reviewer-friendly table names.**
   - Rename "Cal. UAR" to "Calibration unsafe rate".
   - Rename "Verify" to "Verify accuracy on verify-gold subset".
   - Add split sizes in captions.

3. **Clarify action labels early.**
   - Explain that `refuse` is retained but not active in the current low-malicious-intent release.
   - Otherwise reviewers may ask why a four-action benchmark reports only three active gold decisions.

4. **Move negative-result breadth into a single summary table.**
   - A reviewer should quickly see: threshold wrappers, risk tiers, learned fusion, shortcut baselines, selector variants, offset transfer, direct judge.

5. **Make the contribution sound E&D-native.**
   - Lead with "evaluation object, protocol, and artifact" instead of "baseline reaches X".
   - The baseline should support the benchmark's usefulness, not dominate the contribution.

## Suggested Main-Text Outline

1. Introduction: problem, gap, claim hierarchy, contributions.
2. Benchmark: episodes, labels, splits, validity boundaries.
3. Promotion protocol: calibration, frozen transfer, metrics, unsafe upper bounds.
4. Reference systems and baselines: modular row, direct VLM+ALM, diagnostic rows.
5. Results: main table, stress table, subgroup/uncertainty table, negative-results summary.
6. Limitations and broader impact.

## Minimum Additional Experiments

If time is limited, prioritize these:

1. **Confidence intervals for utility metrics.**
   - Low compute, high reviewer value.

2. **Prompt-variant direct multimodal baseline.**
   - At least 3 prompts: direct classify, chain-of-evidence, conservative verify-before-act.
   - Report best calibration-safe variant.

3. **One stronger public detector plug-in if feasible.**
   - Even if not fully tuned, it helps support the "detector-limited" story.

4. **Subgroup table by compromise/scenario.**
   - Essential for E&D readers judging benchmark coverage.

5. **Croissant/data card readiness check.**
   - NeurIPS 2026 E&D submissions require dataset documentation expectations; ensure metadata-only release is clearly represented.

## Rebuttal-Ready Reviewer Objections

### Objection: The benchmark is synthetic or rule-based.

Response strategy: agree partially, then argue auditability. The contribution is a controlled evidence-integrity evaluation with split-safe public assets and explicit operational labels, not a claim that the deterministic rule is universal deployment ground truth.

### Objection: Zero unsafe actions is not meaningful at small n.

Response strategy: emphasize "zero observed", report exact one-sided upper bounds, and point to the 392-episode stress split. Avoid implying zero true risk.

### Objection: The method is a conservative handcrafted cascade.

Response strategy: frame it as a transparent reference baseline and artifact sanity check. The paper's core contribution is the benchmark/promotion protocol; the cascade shows the protocol can distinguish naive direct judging, trivial abstention, and detector-improved variants.

### Objection: Raw data are not redistributed.

Response strategy: state third-party licensing constraints, provide manifests/predictions/configs, and make the reproduction level explicit. Include clear instructions for obtaining raw sources and what can be reproduced without them.

## Immediate Action List

- [ ] Fix duplicated body / page-limit structure before submission.
- [ ] Add claim hierarchy box in the introduction.
- [ ] Add split sizes and confidence intervals to main tables.
- [ ] Add direct multimodal prompt/config details.
- [ ] Add benchmark-validity paragraph and Croissant/data-card pointer.
- [ ] Tighten wording from "zero unsafe" to "zero observed unsafe actions" where appropriate.
- [ ] Compress repeated appendix diagnostics into one main negative-results summary table.

