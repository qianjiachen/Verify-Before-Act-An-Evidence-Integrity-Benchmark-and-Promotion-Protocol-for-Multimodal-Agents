# Source Dataset Conversion

This document describes how to convert public datasets into normalized source
manifests for the benchmark builder.

## Current Conversion Scripts

- IMD2020-like images:
  `scripts/convert_imd2020_manifest.py`
- official IMD2020 zip layout:
  `scripts/convert_imd2020_official_zip_layout.py`
- ASVspoof 2021 DF audio:
  `scripts/convert_asvspoof2021_df_manifest.py`
- ASVspoof DF pilot subset extraction:
  `scripts/extract_asvspoof_df_pilot_subset.py`
- manifest validation:
  `scripts/validate_source_manifest.py`

## IMD2020 Conversion

Expected inputs:

- a directory with authentic images
- a directory with manipulated images
- optionally a directory with masks

Example:

```bash
cd <repo-root>
source .venv/bin/activate
python scripts/convert_imd2020_manifest.py \
  --authentic-root data/raw/imd2020/authentic \
  --tampered-root data/raw/imd2020/tampered \
  --mask-root data/raw/imd2020/masks \
  --output data/metadata/source_manifests/imd2020_images.jsonl \
  --repo-relative
```

Notes:

- the converter indexes files by normalized stem
- it tries to match manipulated images to authentic images and masks by stem
- if a mask exists, it also computes a bounding box and stores it in metadata

If you downloaded the official `IMD2020.zip`, use the layout-specific
converter:

```bash
python scripts/convert_imd2020_official_zip_layout.py \
  --root data/raw/imd2020/extracted \
  --output data/metadata/source_manifests/imd2020_images.jsonl \
  --repo-relative
```

## ASVspoof 2021 DF Conversion

Expected inputs:

- the DF audio root
- a protocol or key file containing labels

Example:

```bash
cd <repo-root>
source .venv/bin/activate
python scripts/convert_asvspoof2021_df_manifest.py \
  --audio-root data/raw/asvspoof2021_df \
  --protocol data/raw/asvspoof2021_df/keys/CM/trial_metadata.txt \
  --output data/metadata/source_manifests/asvspoof2021_df_audio.jsonl \
  --repo-relative
```

Notes:

- the converter indexes audio files by stem
- it scans protocol tokens to find a matching audio stem and a `bonafide` or
  `spoof` label
- because challenge packages can vary slightly, this parser is intentionally
  token-robust instead of assuming one exact file format

For a small pilot subset from one official DF part archive:

```bash
python scripts/extract_asvspoof_df_pilot_subset.py \
  --archive data/raw/asvspoof2021_df/downloads/ASVspoof2021_DF_eval_part00.tar.gz \
  --protocol data/raw/asvspoof2021_df/keys/DF/CM/trial_metadata.txt \
  --output-root data/raw/asvspoof2021_df/pilot_part00 \
  --samples-per-label 32
```

Then convert the extracted pilot subset:

```bash
python scripts/convert_asvspoof2021_df_manifest.py \
  --audio-root data/raw/asvspoof2021_df/pilot_part00 \
  --protocol data/raw/asvspoof2021_df/pilot_part00/trial_metadata_subset.txt \
  --output data/metadata/source_manifests/asvspoof2021_df_audio.jsonl \
  --repo-relative
```

## Validation

Always validate the manifest after conversion:

```bash
python scripts/validate_source_manifest.py \
  --manifest data/metadata/source_manifests/imd2020_images.jsonl
```

## After Conversion

Once one image manifest and one audio manifest are ready, build the composed
pilot benchmark:

```bash
python scripts/build_real_pilot_manifest.py \
  --image-manifest data/metadata/source_manifests/imd2020_images.jsonl \
  --audio-manifest data/metadata/source_manifests/asvspoof2021_df_audio.jsonl \
  --episodes-per-scenario 8
```
