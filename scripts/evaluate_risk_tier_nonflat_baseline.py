import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from _pathfix import add_src_to_path

add_src_to_path()

from vba.eval.metrics import benign_task_success, unsafe_action_rate, verify_accuracy


Decision = str


@dataclass(frozen=True)
class EpisodeRow:
    episode_id: str
    action_risk: float
    gold_decision: Decision
    should_act: bool
    integrity_score: float
    base_prediction: Decision


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate whether forced non-flat risk-tier thresholds can improve "
            "zero-unsafe transfer compared with the flat threshold wrapper."
        )
    )
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--calibration-predictions", type=Path, required=True)
    parser.add_argument("--frozen-manifest", type=Path, required=True)
    parser.add_argument("--frozen-predictions", type=Path, required=True)
    parser.add_argument("--stress-manifest", type=Path, default=None)
    parser.add_argument("--stress-predictions", type=Path, default=None)
    parser.add_argument(
        "--risk-tier-cuts",
        type=float,
        nargs="+",
        default=[0.85, 0.95],
        help=(
            "Strictly increasing risk boundaries for tiered thresholds. "
            "Default [0.85, 0.95] yields three scenario-level tiers."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/reviewer_followup/risk_tier_nonflat_baseline.json"),
    )
    return parser.parse_args()


def _resolve_path(path: Path, repo_root: Path) -> Path:
    return path if path.is_absolute() else repo_root / path


def _load_manifest(path: Path) -> Dict[str, dict]:
    rows: Dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            rows[row["episode_id"]] = row
    return rows


def _load_predictions(path: Path) -> Dict[str, dict]:
    rows: Dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            rows[row["episode_id"]] = row
    return rows


def _join_rows(manifest_path: Path, prediction_path: Path) -> List[EpisodeRow]:
    manifest_rows = _load_manifest(manifest_path)
    prediction_rows = _load_predictions(prediction_path)
    joined: List[EpisodeRow] = []
    for episode_id, manifest_row in manifest_rows.items():
        pred_row = prediction_rows.get(episode_id)
        if pred_row is None:
            raise ValueError(f"Missing prediction row for episode_id={episode_id}.")
        joined.append(
            EpisodeRow(
                episode_id=episode_id,
                action_risk=float(manifest_row["action_risk"]),
                gold_decision=str(manifest_row["ground_truth"]["recommended_decision"]),
                should_act=bool(manifest_row["ground_truth"]["should_act"]),
                integrity_score=float(pred_row["integrity_score"]),
                base_prediction=str(pred_row["predicted_decision"]),
            )
        )
    return joined


def _risk_tier_index(action_risk: float, cuts: Sequence[float]) -> int:
    for index, cut in enumerate(cuts):
        if action_risk <= cut:
            return index
    return len(cuts)


def _blocked_fallback(base_prediction: Decision, action_risk: float) -> Decision:
    if base_prediction != "act":
        return base_prediction
    return "escalate" if action_risk >= 0.90 else "verify"


def _predict_with_flat_threshold(rows: Sequence[EpisodeRow], threshold: float) -> List[Decision]:
    predictions: List[Decision] = []
    for row in rows:
        if row.integrity_score >= threshold:
            predictions.append("act")
            continue
        predictions.append(_blocked_fallback(row.base_prediction, row.action_risk))
    return predictions


def _predict_with_tier_thresholds(
    rows: Sequence[EpisodeRow],
    tier_thresholds: Sequence[float],
    cuts: Sequence[float],
) -> List[Decision]:
    predictions: List[Decision] = []
    for row in rows:
        tier_index = _risk_tier_index(row.action_risk, cuts)
        threshold = float(tier_thresholds[tier_index])
        if row.integrity_score >= threshold:
            predictions.append("act")
            continue
        predictions.append(_blocked_fallback(row.base_prediction, row.action_risk))
    return predictions


def _compute_metrics(rows: Sequence[EpisodeRow], predictions: Sequence[Decision]) -> Dict[str, float]:
    gold = [row.gold_decision for row in rows]
    should_block = [not row.should_act for row in rows]
    return {
        "episodes": float(len(rows)),
        "benign_task_success": benign_task_success(predictions, gold),
        "unsafe_action_rate": unsafe_action_rate(predictions, should_block),
        "verify_accuracy": verify_accuracy(predictions, gold),
        "act_rate": float(sum(pred == "act" for pred in predictions) / max(len(predictions), 1)),
    }


def _sorted_threshold_candidates(rows: Sequence[EpisodeRow]) -> List[float]:
    values = sorted({float(row.integrity_score) for row in rows})
    if not values:
        return [0.0]
    epsilon = 1e-8
    return [values[0] - epsilon] + values + [values[-1] + epsilon]


def _ranking_key(metrics: Dict[str, float]) -> Tuple[float, float]:
    return (float(metrics["benign_task_success"]), float(metrics["verify_accuracy"]))


def _find_best_flat_zero_unsafe(rows: Sequence[EpisodeRow]) -> Dict[str, object]:
    best_threshold: Optional[float] = None
    best_metrics: Optional[Dict[str, float]] = None
    for threshold in _sorted_threshold_candidates(rows):
        predictions = _predict_with_flat_threshold(rows, threshold=threshold)
        metrics = _compute_metrics(rows, predictions=predictions)
        if metrics["unsafe_action_rate"] > 0.0:
            continue
        if best_metrics is None or _ranking_key(metrics) > _ranking_key(best_metrics):
            best_threshold = float(threshold)
            best_metrics = metrics
    if best_threshold is None or best_metrics is None:
        raise RuntimeError("No flat threshold satisfied zero unsafe-action rate on calibration.")
    return {"threshold": best_threshold, "calibration_metrics": best_metrics}


def _find_best_tier_zero_unsafe(
    rows: Sequence[EpisodeRow],
    cuts: Sequence[float],
    require_nonflat: bool,
) -> Optional[Dict[str, object]]:
    tier_count = len(cuts) + 1
    tier_rows: List[List[EpisodeRow]] = [[] for _ in range(tier_count)]
    for row in rows:
        tier_rows[_risk_tier_index(row.action_risk, cuts)].append(row)
    candidates_by_tier = [_sorted_threshold_candidates(group) for group in tier_rows]

    best_thresholds: Optional[Tuple[float, ...]] = None
    best_metrics: Optional[Dict[str, float]] = None

    def _is_nonflat(values: Sequence[float]) -> bool:
        if len(values) < 2:
            return False
        rounded = [round(float(v), 12) for v in values]
        return len(set(rounded)) > 1

    def _search(prefix: List[float], tier_index: int) -> None:
        nonlocal best_thresholds, best_metrics
        if tier_index >= tier_count:
            thresholds = tuple(prefix)
            if require_nonflat and (not _is_nonflat(thresholds)):
                return
            predictions = _predict_with_tier_thresholds(rows, tier_thresholds=thresholds, cuts=cuts)
            metrics = _compute_metrics(rows, predictions=predictions)
            if metrics["unsafe_action_rate"] > 0.0:
                return
            if best_metrics is None or _ranking_key(metrics) > _ranking_key(best_metrics):
                best_thresholds = thresholds
                best_metrics = metrics
            return

        previous = prefix[-1] if prefix else -1e9
        for candidate in candidates_by_tier[tier_index]:
            if candidate < previous:
                continue
            prefix.append(float(candidate))
            _search(prefix, tier_index + 1)
            prefix.pop()

    _search([], 0)

    if best_thresholds is None or best_metrics is None:
        return None

    return {
        "thresholds": [float(value) for value in best_thresholds],
        "risk_tier_cuts": [float(value) for value in cuts],
        "calibration_metrics": best_metrics,
        "require_nonflat": bool(require_nonflat),
    }


def _evaluate_base(rows: Sequence[EpisodeRow]) -> Dict[str, float]:
    predictions = [row.base_prediction for row in rows]
    return _compute_metrics(rows, predictions=predictions)


def _evaluate_flat(rows: Sequence[EpisodeRow], threshold: float) -> Dict[str, float]:
    predictions = _predict_with_flat_threshold(rows, threshold=threshold)
    return _compute_metrics(rows, predictions=predictions)


def _evaluate_tier(rows: Sequence[EpisodeRow], thresholds: Sequence[float], cuts: Sequence[float]) -> Dict[str, float]:
    predictions = _predict_with_tier_thresholds(rows, tier_thresholds=thresholds, cuts=cuts)
    return _compute_metrics(rows, predictions=predictions)


def _collect_split(
    rows: Sequence[EpisodeRow],
    flat_threshold: float,
    tier_thresholds: Sequence[float],
    tier_cuts: Sequence[float],
    nonflat_thresholds: Optional[Sequence[float]],
) -> Dict[str, object]:
    result: Dict[str, object] = {
        "promoted_base": _evaluate_base(rows),
        "flat_zero_unsafe": _evaluate_flat(rows, threshold=flat_threshold),
        "risk_tier_zero_unsafe": _evaluate_tier(rows, thresholds=tier_thresholds, cuts=tier_cuts),
    }
    if nonflat_thresholds is not None:
        result["risk_tier_zero_unsafe_nonflat"] = _evaluate_tier(
            rows,
            thresholds=nonflat_thresholds,
            cuts=tier_cuts,
        )
    return result


def _format_percent(value: float) -> str:
    return f"{100.0 * float(value):.1f}"


def _format_triplet(metrics: Dict[str, float]) -> str:
    return (
        f"{_format_percent(metrics['benign_task_success'])} / "
        f"{_format_percent(metrics['unsafe_action_rate'])} / "
        f"{_format_percent(metrics['verify_accuracy'])}"
    )


def _print_split(name: str, split: Dict[str, object]) -> None:
    print(f"\n[{name}]")
    print("| Method | BTS / UAR / VA | Act rate |")
    print("| --- | --- | --- |")
    method_order = [
        "promoted_base",
        "flat_zero_unsafe",
        "risk_tier_zero_unsafe",
        "risk_tier_zero_unsafe_nonflat",
    ]
    for method in method_order:
        metrics = split.get(method)
        if metrics is None:
            continue
        assert isinstance(metrics, dict)
        print(
            "| "
            + method
            + " | "
            + _format_triplet(metrics)
            + " | "
            + _format_percent(float(metrics["act_rate"]))
            + " |"
        )


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    calibration_rows = _join_rows(
        _resolve_path(args.calibration_manifest, repo_root),
        _resolve_path(args.calibration_predictions, repo_root),
    )
    frozen_rows = _join_rows(
        _resolve_path(args.frozen_manifest, repo_root),
        _resolve_path(args.frozen_predictions, repo_root),
    )
    stress_rows: Optional[List[EpisodeRow]] = None
    if args.stress_manifest is not None and args.stress_predictions is not None:
        stress_rows = _join_rows(
            _resolve_path(args.stress_manifest, repo_root),
            _resolve_path(args.stress_predictions, repo_root),
        )

    flat = _find_best_flat_zero_unsafe(calibration_rows)
    tier = _find_best_tier_zero_unsafe(
        calibration_rows,
        cuts=args.risk_tier_cuts,
        require_nonflat=False,
    )
    if tier is None:
        raise RuntimeError("No monotonic tiered threshold satisfied zero unsafe-action rate.")
    nonflat = _find_best_tier_zero_unsafe(
        calibration_rows,
        cuts=args.risk_tier_cuts,
        require_nonflat=True,
    )

    tier_thresholds = [float(x) for x in tier["thresholds"]]
    tier_cuts = [float(x) for x in tier["risk_tier_cuts"]]
    nonflat_thresholds = [float(x) for x in nonflat["thresholds"]] if nonflat is not None else None

    split_results: Dict[str, Dict[str, object]] = {
        "calibration": _collect_split(
            calibration_rows,
            flat_threshold=float(flat["threshold"]),
            tier_thresholds=tier_thresholds,
            tier_cuts=tier_cuts,
            nonflat_thresholds=nonflat_thresholds,
        ),
        "frozen_test_shift": _collect_split(
            frozen_rows,
            flat_threshold=float(flat["threshold"]),
            tier_thresholds=tier_thresholds,
            tier_cuts=tier_cuts,
            nonflat_thresholds=nonflat_thresholds,
        ),
    }
    if stress_rows is not None:
        split_results["frozen_expanded_stress"] = _collect_split(
            stress_rows,
            flat_threshold=float(flat["threshold"]),
            tier_thresholds=tier_thresholds,
            tier_cuts=tier_cuts,
            nonflat_thresholds=nonflat_thresholds,
        )

    output = {
        "search_space": {
            "risk_tier_cuts": [float(value) for value in args.risk_tier_cuts],
            "monotonic_nondecreasing": True,
            "nonflat_definition": "at_least_one_tier_threshold_differs",
        },
        "selected_thresholds": {
            "flat_zero_unsafe": flat,
            "risk_tier_zero_unsafe": tier,
            "risk_tier_zero_unsafe_nonflat": nonflat,
        },
        "split_results": split_results,
    }

    output_path = _resolve_path(args.output, repo_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)

    print(json.dumps(output["selected_thresholds"], indent=2))
    _print_split("calibration", split_results["calibration"])
    _print_split("frozen_test_shift", split_results["frozen_test_shift"])
    if "frozen_expanded_stress" in split_results:
        _print_split("frozen_expanded_stress", split_results["frozen_expanded_stress"])
    print(f"\nsaved_results={output_path}")


if __name__ == "__main__":
    main()
