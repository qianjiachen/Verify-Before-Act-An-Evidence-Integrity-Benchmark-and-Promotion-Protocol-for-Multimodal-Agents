import argparse
from collections import Counter
from pathlib import Path

from _pathfix import add_src_to_path

add_src_to_path()

from vba.data import load_source_assets


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate a source manifest and summarize missing paths.")
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="Source manifest JSONL path.",
    )
    return parser.parse_args()


def _resolve_asset_path(repo_root: Path, value: str) -> Path:
    normalized = value.replace("\\", "/")
    repo_marker = "/verify-before-act/"
    if repo_marker in normalized:
        return repo_root / normalized.split(repo_marker, 1)[1]
    path = Path(value)
    if path.is_absolute():
        return path
    return repo_root / path


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    manifest_path = args.manifest if args.manifest.is_absolute() else repo_root / args.manifest

    assets = load_source_assets(manifest_path)
    labels = Counter()
    modalities = Counter()
    missing_paths = []
    missing_masks = []

    for asset in assets:
        labels[asset.label] += 1
        modalities[asset.modality] += 1
        asset_path = _resolve_asset_path(repo_root, asset.path)
        if not asset_path.exists():
            missing_paths.append(asset.path)
        if asset.mask_path:
            mask_path = _resolve_asset_path(repo_root, asset.mask_path)
            if not mask_path.exists():
                missing_masks.append(asset.mask_path)

    print(f"manifest={manifest_path}")
    print(f"assets={len(assets)}")
    print(f"labels={dict(labels)}")
    print(f"modalities={dict(modalities)}")
    print(f"missing_asset_paths={len(missing_paths)}")
    print(f"missing_mask_paths={len(missing_masks)}")
    if missing_paths:
        print("first_missing_asset_path=", missing_paths[0])
    if missing_masks:
        print("first_missing_mask_path=", missing_masks[0])


if __name__ == "__main__":
    main()
