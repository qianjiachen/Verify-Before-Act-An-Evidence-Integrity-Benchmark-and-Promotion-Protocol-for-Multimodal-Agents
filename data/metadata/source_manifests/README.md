# Source Manifests

Source manifests normalize raw assets from external datasets into a single JSONL
format before they are composed into multimodal agent episodes.

Each line should contain one asset object with fields such as:

- `asset_id`
- `dataset_name`
- `modality`
- `label`
- `path`
- `split`
- `attack_type`
- `mask_path`
- `transcript`
- `speaker_id`
- `metadata`

Typical labels:

- image:
  `authentic`, `tampered`
- audio:
  `bona_fide`, `spoof`

Recommended workflow for extending the artifact:

1. download or place raw datasets under `data/raw/...`
2. convert dataset metadata into source manifests in this folder
3. generate or edit split manifests under `data/metadata/`
4. validate paths with `python scripts/validate_source_manifest.py --manifest <manifest>`

Included sample manifests:

- `toy_images.jsonl`
- `toy_audio.jsonl`

These are generated from the toy assets and only validate the pipeline. They are
not scientific benchmark data.

The released benchmark manifests reference public third-party source media by
relative path, but the raw IMD2020 and ASVspoof files are not redistributed in
this repository.
