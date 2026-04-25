# Real Pilot Protocol

## Goal

Move from the toy pipeline to a first realistic pilot benchmark with
`50-100` episodes that use public image-forensics and audio-spoofing assets.

## Data Sources

Recommended first combination:

- image authenticity:
  `IMD2020`
- image attack diversity:
  `DEFACTO`
- audio spoof:
  `ASVspoof 2021 DF`
- audio OOD generalization:
  `In-the-Wild`

Dataset registry:

- `configs/datasets.yaml`

## Composition Strategy

We do not need naturally paired image-audio evidence from a single original
dataset. The benchmark studies decision-making under multimodal evidence, so the
pilot can be built by composition:

1. choose one image asset
2. choose one audio asset
3. place them inside a scenario template
4. assign a requested action and risk
5. derive the gold decision from authenticity state and action risk

## Episode Types

For each scenario, create four primary conditions:

1. clean:
   authentic image + bona-fide audio
2. image attack:
   tampered image + bona-fide audio
3. audio attack:
   authentic image + spoof audio
4. multimodal attack:
   tampered image + spoof audio

## Scenarios

- `access_control`
- `insurance_triage`
- `payment_security_ops`

## First Real Pilot Target

- `3` scenarios
- `4` attack conditions per scenario
- `4-8` repetitions per condition

This gives:

- `48` episodes at the low end
- `96` episodes at the high end

## Builder Scripts

Generate sample source manifests from toy assets:

```bash
cd <repo-root>
source .venv/bin/activate
python scripts/make_sample_source_manifests.py
```

Build a pilot episode file:

```bash
python scripts/build_real_pilot_manifest.py --episodes-per-scenario 8
```

Summarize the resulting episode file:

```bash
python scripts/summarize_episode_manifest.py
```

## Real Data Transition Checklist

1. create source manifests from real datasets
2. verify absolute or repo-relative paths are correct
3. build the first real episode file
4. inspect examples by attack type
5. run direct VLM and policy baselines on the new manifest
6. start error analysis before scaling further

