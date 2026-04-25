# NeurIPS Review Pass (2026-04-23)

This note records the latest reviewer-oriented manuscript pass for
`Verify-Before-Act`.

## Main Concerns Addressed In The Draft

1. Contribution balance was too easy to misread.
   The manuscript now states more explicitly that the benchmark and
   promotion protocol are the primary contribution, while the modular
   detector-plus-policy system is a transparent reference baseline.

2. Controlled scope justification was too implicit.
   The benchmark section now explains why the text channel remains
   templated: the goal is to isolate evidence-integrity-aware action
   gating rather than conflate it with prompt-injection robustness.

3. The headline zero-unsafe result needed a clearer safety-context
   baseline.
   The experiments section now adds frozen-split fallback references:
   always `verify` gives `33.3 / 0.0 / 100.0`, always `escalate` gives
   `41.7 / 0.0 / 0.0`, and the promoted row reaches
   `69.8 / 0.0 / 100.0` with class-wise routing
   (`32/32 verify`, `30/40 escalate`, `5/24 act`).

4. Capability boundaries needed to be stated more directly.
   The limitations section now says the current promoted system should be
   interpreted as safe triage support rather than a near-fully-automatic
   approval agent.

## Reviewer-Facing Risks Still Open

- The transfer claim remains within-family and asset-disjoint, not
  cross-dataset robustness.
- The public benchmark still uses templated text and scenario-level risk
  values rather than rich within-workflow variation.
- The canonical frozen core still has only `96` episodes, so `0/96`
  unsafe acts imply a one-sided `95%` upper bound of `3.1%`.
- Stronger joint multimodal decision baselines and external detector
  families would still improve the story if time permits.

## Highest-Value Next Additions If There Is Another Revision Round

- Add one stronger external image-authenticity detector family under the
  same frozen protocol.
- Add a naturally co-captured multimodal pilot set, even if small, to
  reduce the composition-based shortcut concern.
- Expand the frozen core toward `300+` episodes so the zero-unsafe upper
  bound approaches `1%`.
