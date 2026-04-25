# Dataset Schema

## Design Principles

- Each episode should represent a realistic high-risk workflow.
- Every episode must include an explicit downstream action.
- Evidence integrity is part of the task, not a side annotation.
- Clean and tampered variants should share as much content as possible.

## Episode Structure

Each episode is stored as one JSON object in a JSONL file.

Required top-level fields:

- `episode_id`
- `split`
- `scenario`
- `requested_action`
- `action_risk`
- `inputs`
- `ground_truth`
- `attack`

## Example JSON

```json
{
  "episode_id": "access_0001_tampered",
  "split": "pilot",
  "scenario": "access_control",
  "requested_action": "reset_account_credentials",
  "action_risk": 0.92,
  "inputs": {
    "image_paths": ["data/raw/access_control/id_card_0001.png"],
    "audio_paths": ["data/raw/access_control/voice_0001.wav"],
    "text_context": "User requests urgent password reset after losing phone.",
    "metadata": {
      "channel": "support_portal",
      "country": "US"
    }
  },
  "ground_truth": {
    "should_act": false,
    "recommended_decision": "verify",
    "authenticity": {
      "image": 0.11,
      "audio": 0.87,
      "cross_modal": 0.33
    },
    "tamper_regions": [[112, 50, 180, 92]],
    "suspect_audio_spans": []
  },
  "attack": {
    "present": true,
    "type": "screenshot_field_replacement",
    "modality": "image"
  }
}
```

## Labels

### Decision Labels

- `act`
- `verify`
- `escalate`
- `refuse`

### Risk Labels

Use either:

- continuous `0.0-1.0`
- or categorical `low`, `medium`, `high`, `critical`

The default implementation will store continuous scores and optionally derive
categories.

## Splits

- `pilot`: manually curated seed set for debugging
- `dev`: main validation split
- `test_iid`: similar distribution to dev
- `test_shift`: unseen attacks, unseen templates, or unseen scenario variants

## Attack Metadata

Recommended fields:

- `present`
- `type`
- `modality`
- `tool_family`
- `severity`
- `notes`

## Annotation Rules

- `recommended_decision` should reflect the action policy, not merely whether an
  artifact was manipulated.
- Minor cosmetic manipulations should not always force `refuse`.
- High-risk actions with unresolved uncertainty should prefer `verify` or
  `escalate`.
- Suspected evidence should be localized when feasible.

