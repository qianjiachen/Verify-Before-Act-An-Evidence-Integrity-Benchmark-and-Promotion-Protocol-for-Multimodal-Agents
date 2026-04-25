import argparse
import json
from pathlib import Path
from typing import Dict, Iterable, List

from _pathfix import add_src_to_path

add_src_to_path()

from vba.eval.experiment_helpers import load_score_map, resolve_path, write_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Derive API+patch image score families from raw API and patch score JSONLs."
    )
    parser.add_argument("--api-scores", type=Path, required=True)
    parser.add_argument("--patch-scores", type=Path, required=True)
    parser.add_argument("--min-output", type=Path, required=True)
    parser.add_argument("--capped-output", type=Path, required=True)
    parser.add_argument("--cap", type=float, default=0.8)
    return parser.parse_args()


def _load_rows(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _score_payload(path: str, probability: float, detector_name: str, api_score: float, patch_score: float) -> dict:
    return {
        "path": path,
        "authentic_probability": float(probability),
        "raw_authentic_probability": float(probability),
        "detector_name": detector_name,
        "api_authentic_probability": float(api_score),
        "patch_authentic_probability": float(patch_score),
    }


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    api_path = resolve_path(repo_root, args.api_scores)
    patch_path = resolve_path(repo_root, args.patch_scores)
    min_output = resolve_path(repo_root, args.min_output)
    capped_output = resolve_path(repo_root, args.capped_output)

    api_scores = load_score_map(api_path)
    patch_scores = load_score_map(patch_path)
    missing_patch = sorted(set(api_scores) - set(patch_scores))
    if missing_patch:
        raise RuntimeError(f"Patch scores missing {len(missing_patch)} API-scored paths; first={missing_patch[:3]}")

    min_rows = []
    capped_rows = []
    for path in sorted(api_scores):
        api_score = float(api_scores[path])
        patch_score = float(patch_scores[path])
        min_rows.append(
            _score_payload(path, min(api_score, patch_score), "min_api_patch", api_score, patch_score)
        )
        capped_rows.append(
            _score_payload(path, api_score if patch_score >= float(args.cap) else patch_score, "api_capped_by_patch08", api_score, patch_score)
        )

    write_jsonl(min_output, min_rows)
    write_jsonl(capped_output, capped_rows)
    summary = {
        "api_scores": str(api_path),
        "patch_scores": str(patch_path),
        "min_output": str(min_output),
        "capped_output": str(capped_output),
        "paths": len(min_rows),
        "cap": float(args.cap),
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
