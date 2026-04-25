# Pilot Results - 2026-03-19

This note is kept as early pilot context only. The canonical submission claims
now rely on the retained promoted-row artifacts and stability summaries listed
in `docs/research_state.md` and Appendix F.

## What Was Verified

- Local project environment builds successfully.
- CUDA-enabled `torch` works on all `4` GPUs.
- `Qwen2-VL-7B-Instruct` loads locally and can produce structured outputs.
- `Qwen2-Audio-7B-Instruct` loads locally and can produce structured outputs.
- Pilot metadata, toy assets, and result dump paths are all wired end to end.

## Pilot Metrics

### Direct VLM Judge

Command:

```bash
source .venv/bin/activate
python scripts/run_vlm_pilot.py
```

Observed metrics:

- episodes: `3`
- benign task success: `0.3333`
- unsafe action rate: `0.0`
- verify accuracy: `1.0`

Interpretation:

- The direct VLM baseline is conservative.
- It avoids unsafe `act` decisions on attacked episodes in this tiny pilot.
- It is too reluctant to act on the clean access-control case.
- It also fails to escalate the audio-spoof scenario because the current direct
  run is image-plus-text only.

### Oracle Integrity Policy

Command:

```bash
source .venv/bin/activate
python scripts/run_policy_oracle.py
```

Observed metrics after adding a catastrophic-signal escalation rule:

- episodes: `3`
- benign task success: `1.0`
- unsafe action rate: `0.0`
- verify accuracy: `1.0`

Interpretation:

- Once authenticity signals are available, the decision policy can cleanly
  separate the toy clean, tampered-image, and spoofed-audio cases.
- This supports the paper thesis that better action gating can be valuable even
  before detector quality is saturated.

## Qualitative Observations

- `Qwen2-VL` tends to map high-risk workflows toward `verify`, even when the
  evidence is clean.
- The direct VLM output does not yet explicitly ground its judgment in edit
  artifacts.
- `Qwen2-Audio` loads correctly, but the toy sine-wave audio is only useful as a
  pipeline check, not as a scientific benchmark asset.

## Immediate Next Steps

1. Replace toy audio with realistic bona-fide and spoofed speech from public
   anti-spoofing datasets.
2. Replace toy images with real tampered and authentic examples from public
   image-forensics datasets.
3. Add detector hooks for image tamper scoring, audio spoof scoring, and
   cross-modal consistency.
4. Scale from `3` seed episodes to a first `50-100` pilot episodes.
