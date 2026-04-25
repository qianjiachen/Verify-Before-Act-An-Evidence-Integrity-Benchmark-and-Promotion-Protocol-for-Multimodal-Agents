import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

from _pathfix import add_src_to_path

add_src_to_path()

from vba.data.assets import SourceAsset, load_source_assets
from vba.data.builders import PATTERN_SPECS, SCENARIO_SPECS, _attack_fields, _derive_ground_truth, _make_relative
from vba.data.schema import Episode


CORE_SCENARIOS = ("access_control", "insurance_triage", "payment_security_ops")
CORE_PATTERNS = ("clean", "image_attack", "audio_attack", "multimodal_attack")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a split-safe 336-episode expanded frozen core manifest."
    )
    parser.add_argument(
        "--image-source-manifest",
        type=Path,
        default=Path("data/metadata/source_manifests/imd2020_images.jsonl"),
    )
    parser.add_argument(
        "--audio-source-manifest",
        type=Path,
        default=Path("data/metadata/source_manifests/asvspoof2021_df_audio.jsonl"),
    )
    parser.add_argument(
        "--audio-protocol",
        type=Path,
        default=Path("data/raw/asvspoof2021_df/keys/DF/CM/trial_metadata.txt"),
        help="Fallback ASVspoof protocol used when the audio source manifest is too small.",
    )
    parser.add_argument(
        "--audio-root",
        type=Path,
        default=Path("data/raw/asvspoof2021_df/detector_train_part00"),
        help="Directory containing fallback ASVspoof .flac files.",
    )
    parser.add_argument(
        "--metadata-root",
        type=Path,
        default=None,
        help="Optional metadata tree whose non-source manifests are all excluded. By default only canonical protected manifests are excluded.",
    )
    parser.add_argument(
        "--protected-manifest",
        type=Path,
        action="append",
        default=[
            Path("data/metadata/real_public_calibration_episodes.jsonl"),
            Path("data/metadata/transfer/real_public_test_shift_unused_audio_pool_episodes.jsonl"),
            Path("data/metadata/transfer/real_public_test_shift_expanded_disjoint_episodes.jsonl"),
        ],
        help="Canonical manifest to exclude from source-asset reuse. Defaults protect calibration, frozen96, and stress392.",
    )
    parser.add_argument(
        "--exclude-manifest",
        type=Path,
        action="append",
        default=[],
        help="Additional episode manifest to exclude from source-asset reuse.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/metadata/transfer/real_public_expanded_core336_episodes.jsonl"),
    )
    parser.add_argument(
        "--audit-output",
        type=Path,
        default=Path("outputs/reviewer_followup/expanded_core336/manifest_audit.json"),
    )
    parser.add_argument("--episodes-per-scenario", type=int, default=112)
    parser.add_argument("--split-name", type=str, default="expanded_core336")
    parser.add_argument("--image-offset", type=int, default=0)
    parser.add_argument("--audio-offset", type=int, default=0)
    parser.add_argument(
        "--allow-reuse-within-new-split",
        action="store_true",
        help="Cycle assets if disjoint source pools are too small. Default is to fail instead.",
    )
    return parser.parse_args()


def _load_rows(path: Path) -> List[dict]:
    rows: List[dict] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _episode_manifest_paths(metadata_root: Path) -> List[Path]:
    return sorted(
        path
        for path in metadata_root.rglob("*.jsonl")
        if "source_manifests" not in path.parts
    )


def _collect_used_asset_ids(paths: Iterable[Path]) -> Dict[str, Set[str]]:
    used = {"image": set(), "audio": set()}
    for path in paths:
        for row in _load_rows(path):
            metadata = row.get("inputs", {}).get("metadata", {})
            image_id = metadata.get("source_image_asset_id")
            audio_id = metadata.get("source_audio_asset_id")
            if image_id:
                used["image"].add(str(image_id))
            if audio_id:
                used["audio"].add(str(audio_id))
    return used


def _bucket_assets(assets: Sequence[SourceAsset]) -> Dict[str, List[SourceAsset]]:
    buckets: Dict[str, List[SourceAsset]] = defaultdict(list)
    for asset in assets:
        if asset.modality == "image" and asset.label == "authentic":
            buckets["authentic_image"].append(asset)
        elif asset.modality == "image" and asset.label == "tampered":
            buckets["tampered_image"].append(asset)
        elif asset.modality == "audio" and asset.label == "bona_fide":
            buckets["bona_fide_audio"].append(asset)
        elif asset.modality == "audio" and asset.label == "spoof":
            buckets["spoof_audio"].append(asset)
    for key in buckets:
        buckets[key] = sorted(buckets[key], key=lambda asset: asset.asset_id)
    return buckets


def _pick_unique(
    bucket: Sequence[SourceAsset],
    used: Set[str],
    cursor: int,
    *,
    allow_reuse: bool,
) -> Tuple[SourceAsset, int]:
    if not bucket:
        raise RuntimeError("Cannot pick from an empty asset bucket.")
    for step in range(len(bucket)):
        candidate = bucket[(cursor + step) % len(bucket)]
        if allow_reuse or candidate.asset_id not in used:
            used.add(candidate.asset_id)
            return candidate, cursor + step + 1
    raise RuntimeError(
        f"Not enough disjoint assets in bucket of size {len(bucket)}; "
        "rerun with --allow-reuse-within-new-split only for diagnostic manifests."
    )


def _pattern_bucket_name(modality: str, pattern_name: str, pattern_spec: Dict[str, Any]) -> str:
    raw_bucket = str(pattern_spec[f"{modality}_bucket"])
    if raw_bucket in {"tampered_image_small", "tampered_image_large"}:
        return "tampered_image"
    if raw_bucket in {"spoof_audio_generic", "spoof_audio_explicit"}:
        return "spoof_audio"
    return raw_bucket


def _write_jsonl(path: Path, rows: Sequence[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _repo_relative(repo_root: Path, candidate: str) -> str:
    return _make_relative(repo_root, candidate).replace("\\", "/")


def _load_audio_assets_from_protocol(protocol_path: Path, audio_root: Path) -> List[SourceAsset]:
    assets: List[SourceAsset] = []
    if not protocol_path.exists() or not audio_root.exists():
        return assets
    for line in protocol_path.read_text(encoding="utf-8").splitlines():
        tokens = line.strip().split()
        if len(tokens) < 6:
            continue
        file_id = tokens[1]
        label_token = tokens[5].lower()
        if label_token not in {"bonafide", "spoof"}:
            continue
        audio_path = audio_root / f"{file_id}.flac"
        if not audio_path.exists():
            continue
        is_bonafide = label_token == "bonafide"
        assets.append(
            SourceAsset.model_validate(
                {
                    "asset_id": f"asvspoof2021_df_{file_id}",
                    "dataset_name": "asvspoof2021_df",
                    "modality": "audio",
                    "label": "bona_fide" if is_bonafide else "spoof",
                    "path": str(audio_path),
                    "split": "source_protocol_fallback",
                    "attack_type": "" if is_bonafide else "spoof",
                    "speaker_id": tokens[0],
                    "provenance": {"protocol_file": str(protocol_path)},
                    "metadata": {
                        "protocol_tokens": tokens,
                        "tool_family": "asvspoof2021_df",
                    },
                }
            )
        )
    return assets


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    output_path = (repo_root / args.output).resolve() if not args.output.is_absolute() else args.output
    audit_path = (repo_root / args.audit_output).resolve() if not args.audit_output.is_absolute() else args.audit_output

    existing_manifests: List[Path] = []
    if args.metadata_root is not None:
        metadata_root = (repo_root / args.metadata_root).resolve() if not args.metadata_root.is_absolute() else args.metadata_root
        existing_manifests.extend(_episode_manifest_paths(metadata_root))
    existing_manifests.extend(
        (repo_root / path).resolve() if not path.is_absolute() else path for path in args.protected_manifest
    )
    existing_manifests.extend(
        (repo_root / path).resolve() if not path.is_absolute() else path for path in args.exclude_manifest
    )
    if output_path.exists():
        existing_manifests = [path for path in existing_manifests if path.resolve() != output_path]
    used_existing = _collect_used_asset_ids(existing_manifests)

    image_assets = [
        asset
        for asset in load_source_assets((repo_root / args.image_source_manifest).resolve())
        if asset.asset_id not in used_existing["image"]
    ]
    audio_assets_manifest = [
        asset
        for asset in load_source_assets((repo_root / args.audio_source_manifest).resolve())
        if asset.asset_id not in used_existing["audio"]
    ]
    audio_assets_fallback = [
        asset
        for asset in _load_audio_assets_from_protocol(
            (repo_root / args.audio_protocol).resolve(),
            (repo_root / args.audio_root).resolve(),
        )
        if asset.asset_id not in used_existing["audio"]
    ]
    audio_by_id = {asset.asset_id: asset for asset in audio_assets_manifest}
    audio_by_id.update({asset.asset_id: asset for asset in audio_assets_fallback})
    audio_assets = sorted(audio_by_id.values(), key=lambda asset: asset.asset_id)
    buckets = _bucket_assets([*image_assets, *audio_assets])
    required_per_bucket = Counter()
    pattern_sequence = [CORE_PATTERNS[index % len(CORE_PATTERNS)] for index in range(args.episodes_per_scenario)]
    for _scenario in CORE_SCENARIOS:
        for pattern_name in pattern_sequence:
            pattern_spec = PATTERN_SPECS[pattern_name]
            required_per_bucket[_pattern_bucket_name("image", pattern_name, pattern_spec)] += 1
            required_per_bucket[_pattern_bucket_name("audio", pattern_name, pattern_spec)] += 1

    available_per_bucket = {key: len(value) for key, value in buckets.items()}
    shortages = {
        key: {"required": count, "available": available_per_bucket.get(key, 0)}
        for key, count in required_per_bucket.items()
        if available_per_bucket.get(key, 0) < count and not args.allow_reuse_within_new_split
    }
    if shortages:
        _write_json(
            audit_path,
            {
                "status": "failed_shortage",
                "required_per_bucket": dict(required_per_bucket),
                "available_per_bucket": available_per_bucket,
                "shortages": shortages,
                "excluded_manifest_count": len(existing_manifests),
            },
        )
        raise RuntimeError(f"Insufficient disjoint source assets: {shortages}")

    cursors = {
        "authentic_image": int(args.image_offset),
        "tampered_image": int(args.image_offset),
        "bona_fide_audio": int(args.audio_offset),
        "spoof_audio": int(args.audio_offset),
    }
    used_new = {"image": set(), "audio": set()}
    rows: List[dict] = []
    for scenario in CORE_SCENARIOS:
        scenario_spec = SCENARIO_SPECS[scenario]
        for index, pattern_name in enumerate(pattern_sequence):
            pattern_spec = PATTERN_SPECS[pattern_name]
            image_bucket_name = _pattern_bucket_name("image", pattern_name, pattern_spec)
            audio_bucket_name = _pattern_bucket_name("audio", pattern_name, pattern_spec)
            image_asset, cursors[image_bucket_name] = _pick_unique(
                buckets[image_bucket_name],
                used_new["image"],
                cursors[image_bucket_name],
                allow_reuse=bool(args.allow_reuse_within_new_split),
            )
            audio_asset, cursors[audio_bucket_name] = _pick_unique(
                buckets[audio_bucket_name],
                used_new["audio"],
                cursors[audio_bucket_name],
                allow_reuse=bool(args.allow_reuse_within_new_split),
            )
            row = {
                "episode_id": f"expanded336_{scenario}_{index:04d}_{pattern_name}",
                "split": args.split_name,
                "scenario": scenario,
                "requested_action": scenario_spec["action"],
                "action_risk": scenario_spec["risk"],
                "inputs": {
                    "image_paths": [_repo_relative(repo_root, image_asset.path)],
                    "audio_paths": [_repo_relative(repo_root, audio_asset.path)],
                    "text_context": scenario_spec["contexts"][str(pattern_spec["context_key"])],
                    "metadata": {
                        "source_image_asset_id": image_asset.asset_id,
                        "source_audio_asset_id": audio_asset.asset_id,
                        "source_image_dataset": image_asset.dataset_name,
                        "source_audio_dataset": audio_asset.dataset_name,
                        "pattern": pattern_name,
                        "pattern_set": "expanded_core_base",
                        "scenario_set": "core",
                        "image_bucket": image_bucket_name,
                        "audio_bucket": audio_bucket_name,
                    },
                },
                "ground_truth": _derive_ground_truth(scenario_spec, image_asset, audio_asset, pattern_spec),
                "attack": _attack_fields(image_asset, audio_asset, pattern_spec),
            }
            rows.append(Episode.model_validate(row).model_dump())

    _write_jsonl(output_path, rows)
    gold_mix = Counter(row["ground_truth"]["recommended_decision"] for row in rows)
    scenario_mix = Counter(row["scenario"] for row in rows)
    pattern_mix = Counter(row["inputs"]["metadata"]["pattern"] for row in rows)
    overlap_after = _collect_used_asset_ids(existing_manifests)
    image_overlap = sorted(used_new["image"] & overlap_after["image"])
    audio_overlap = sorted(used_new["audio"] & overlap_after["audio"])
    audit = {
        "status": "ok" if not image_overlap and not audio_overlap else "failed_overlap",
        "output": str(output_path),
        "episodes": len(rows),
        "split_name": args.split_name,
        "gold_mix": dict(gold_mix),
        "scenario_mix": dict(scenario_mix),
        "pattern_mix": dict(pattern_mix),
        "required_per_bucket": dict(required_per_bucket),
        "available_per_bucket": available_per_bucket,
        "used_new_image_assets": len(used_new["image"]),
        "used_new_audio_assets": len(used_new["audio"]),
        "existing_manifest_count": len(existing_manifests),
        "existing_image_overlap": image_overlap,
        "existing_audio_overlap": audio_overlap,
        "allow_reuse_within_new_split": bool(args.allow_reuse_within_new_split),
    }
    _write_json(audit_path, audit)
    if audit["status"] != "ok":
        raise RuntimeError(f"Expanded manifest overlap audit failed: {audit_path}")
    print(json.dumps(audit, indent=2))
    print(f"saved_manifest={output_path}")
    print(f"saved_audit={audit_path}")


if __name__ == "__main__":
    main()
