import argparse
import json
from pathlib import Path
from typing import Dict, List

from _pathfix import add_src_to_path

add_src_to_path()

from vba.eval.bootstrap import (
    build_episode_outcomes,
    bootstrap_metric_intervals,
    parse_group_keys,
    summarize_groups,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute point metrics, bootstrap confidence intervals, and exact unsafe-rate bounds from manifest and prediction JSONL files."
    )
    parser.add_argument("--manifest", type=Path, required=True, help="Episode manifest JSONL path.")
    parser.add_argument("--predictions", type=Path, required=True, help="Prediction JSONL path.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional JSON output path. When omitted, the summary is only printed.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=10000,
        help="Number of bootstrap resamples to draw.",
    )
    parser.add_argument(
        "--ci-level",
        type=float,
        default=0.95,
        help="Two-sided percentile confidence level.",
    )
    parser.add_argument("--seed", type=int, default=7, help="Random seed for resampling.")
    parser.add_argument(
        "--stratify-by",
        type=str,
        default="scenario,pattern",
        help="Comma-separated benchmark fields to preserve during resampling. Empty disables stratification.",
    )
    parser.add_argument(
        "--group-by",
        dest="group_by",
        action="append",
        default=[],
        help="Optional comma-separated grouping to summarize, e.g. scenario or scenario,pattern.",
    )
    return parser.parse_args()


def _load_rows(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _resolve_path(repo_root: Path, candidate: Path) -> Path:
    return candidate if candidate.is_absolute() else repo_root / candidate


def _distribution_summary(manifest_rows: List[dict]) -> Dict[str, Dict[str, int]]:
    scenario_counts: Dict[str, int] = {}
    pattern_counts: Dict[str, int] = {}
    attack_type_counts: Dict[str, int] = {}
    for row in manifest_rows:
        scenario = row["scenario"]
        pattern = row["inputs"].get("metadata", {}).get("pattern", "")
        attack_type = row.get("attack", {}).get("type", "")
        scenario_counts[scenario] = scenario_counts.get(scenario, 0) + 1
        pattern_counts[pattern] = pattern_counts.get(pattern, 0) + 1
        attack_type_counts[attack_type] = attack_type_counts.get(attack_type, 0) + 1
    return {
        "scenario_counts": dict(sorted(scenario_counts.items())),
        "pattern_counts": dict(sorted(pattern_counts.items())),
        "attack_type_counts": dict(sorted(attack_type_counts.items())),
    }


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    manifest = _resolve_path(repo_root, args.manifest)
    predictions = _resolve_path(repo_root, args.predictions)
    output = _resolve_path(repo_root, args.output) if args.output is not None else None

    manifest_rows = _load_rows(manifest)
    prediction_rows = _load_rows(predictions)
    outcomes = build_episode_outcomes(manifest_rows, prediction_rows)

    stratify_keys = parse_group_keys(args.stratify_by) if args.stratify_by.strip() else ()
    payload = {
        "manifest": str(manifest),
        "predictions": str(predictions),
        "manifest_distribution": _distribution_summary(manifest_rows),
        "overall": bootstrap_metric_intervals(
            outcomes=outcomes,
            samples=args.bootstrap_samples,
            ci_level=args.ci_level,
            seed=args.seed,
            stratify_keys=stratify_keys,
        ),
        "group_summaries": {},
    }

    for raw_grouping in args.group_by:
        group_keys = parse_group_keys(raw_grouping)
        payload["group_summaries"][",".join(group_keys)] = summarize_groups(outcomes, group_keys)

    rendered = json.dumps(payload, indent=2)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered + "\n", encoding="utf-8")

    print(rendered)
    if output is not None:
        print(f"saved_summary={output}")


if __name__ == "__main__":
    main()
