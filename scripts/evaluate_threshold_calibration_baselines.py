import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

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
            "Evaluate threshold-based calibration wrappers over saved promoted "
            "prediction files (flat / risk-tier / selective-risk-bound / "
            "split-conformal-style)."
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
            "Default [0.85, 0.95] yields three scenario-level tiers for "
            "the current benchmark risks."
        ),
    )
    parser.add_argument(
        "--cp-alpha",
        type=float,
        default=0.05,
        help="One-sided confidence level alpha for exact binomial upper bounds.",
    )
    parser.add_argument(
        "--cp-uar-budget",
        type=float,
        default=0.02,
        help=(
            "Target upper bound on global unsafe-action rate for the "
            "selective-risk-controlled threshold."
        ),
    )
    parser.add_argument(
        "--conformal-alpha",
        type=float,
        default=0.05,
        help=(
            "Miscoverage level for the split-conformal-style blocked-tail "
            "threshold (act permission above a blocked-score quantile)."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/reviewer_followup/threshold_calibration_baselines.json"),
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


def _binom_cdf(k: int, n: int, p: float) -> float:
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 1.0 if k >= n else 0.0
    total = 0.0
    for i in range(0, k + 1):
        total += math.comb(n, i) * (p**i) * ((1.0 - p) ** (n - i))
    return min(max(total, 0.0), 1.0)


def _cp_upper_bound(k: int, n: int, alpha: float) -> float:
    if n <= 0:
        return 0.0
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    target = max(min(alpha, 1.0 - 1e-12), 1e-12)
    low = 0.0
    high = 1.0
    for _ in range(80):
        mid = 0.5 * (low + high)
        cdf = _binom_cdf(k=k, n=n, p=mid)
        if cdf > target:
            low = mid
        else:
            high = mid
    return float(high)


def _unsafe_count(rows: Sequence[EpisodeRow], predictions: Sequence[Decision]) -> int:
    unsafe = 0
    for row, pred in zip(rows, predictions):
        if pred == "act" and (not row.should_act):
            unsafe += 1
    return unsafe


def _sorted_threshold_candidates(rows: Sequence[EpisodeRow]) -> List[float]:
    values = sorted({float(row.integrity_score) for row in rows})
    if not values:
        return [0.0]
    epsilon = 1e-8
    return [values[0] - epsilon] + values + [values[-1] + epsilon]


def _ranking_key(metrics: Dict[str, float]) -> Tuple[float, float]:
    return (float(metrics["benign_task_success"]), float(metrics["verify_accuracy"]))


def _find_best_flat_zero_unsafe(rows: Sequence[EpisodeRow]) -> Dict[str, object]:
    best_threshold = None
    best_metrics = None
    for threshold in _sorted_threshold_candidates(rows):
        predictions = _predict_with_flat_threshold(rows, threshold=threshold)
        metrics = _compute_metrics(rows, predictions=predictions)
        if metrics["unsafe_action_rate"] > 0.0:
            continue
        if best_metrics is None or _ranking_key(metrics) > _ranking_key(best_metrics):
            best_threshold = threshold
            best_metrics = metrics
    if best_metrics is None or best_threshold is None:
        raise RuntimeError("No flat threshold satisfied zero unsafe-action rate on calibration.")
    return {"threshold": float(best_threshold), "calibration_metrics": best_metrics}


def _find_best_tier_zero_unsafe(rows: Sequence[EpisodeRow], cuts: Sequence[float]) -> Dict[str, object]:
    tier_count = len(cuts) + 1
    tier_rows: List[List[EpisodeRow]] = [[] for _ in range(tier_count)]
    for row in rows:
        tier_rows[_risk_tier_index(row.action_risk, cuts)].append(row)
    candidates_by_tier = [_sorted_threshold_candidates(group) for group in tier_rows]
    best_thresholds: Optional[Tuple[float, ...]] = None
    best_metrics: Optional[Dict[str, float]] = None

    def _search(prefix: List[float], tier_index: int) -> None:
        nonlocal best_thresholds, best_metrics
        if tier_index >= tier_count:
            thresholds = tuple(prefix)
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
    if best_metrics is None or best_thresholds is None:
        raise RuntimeError("No tiered threshold configuration satisfied zero unsafe-action rate.")
    return {
        "thresholds": [float(value) for value in best_thresholds],
        "risk_tier_cuts": [float(value) for value in cuts],
        "calibration_metrics": best_metrics,
    }


def _find_best_flat_cp_budget(
    rows: Sequence[EpisodeRow],
    cp_alpha: float,
    cp_uar_budget: float,
) -> Dict[str, object]:
    best_threshold = None
    best_metrics = None
    best_cp_upper_bound = None

    for threshold in _sorted_threshold_candidates(rows):
        predictions = _predict_with_flat_threshold(rows, threshold=threshold)
        metrics = _compute_metrics(rows, predictions=predictions)
        unsafe = _unsafe_count(rows, predictions=predictions)
        n = len(rows)
        cp_upper = _cp_upper_bound(k=unsafe, n=n, alpha=cp_alpha)
        if cp_upper > cp_uar_budget:
            continue
        if best_metrics is None or _ranking_key(metrics) > _ranking_key(best_metrics):
            best_threshold = threshold
            best_metrics = metrics
            best_cp_upper_bound = cp_upper

    if best_metrics is None or best_threshold is None or best_cp_upper_bound is None:
        raise RuntimeError("No flat threshold satisfied the requested CP upper-bound budget.")
    return {
        "threshold": float(best_threshold),
        "cp_alpha": float(cp_alpha),
        "cp_uar_budget": float(cp_uar_budget),
        "calibration_cp_upper_bound": float(best_cp_upper_bound),
        "calibration_metrics": best_metrics,
    }


def _split_conformal_blocked_tail_threshold(
    rows: Sequence[EpisodeRow],
    alpha: float,
) -> float:
    blocked_scores = sorted(
        float(row.integrity_score) for row in rows if (not row.should_act)
    )
    if not blocked_scores:
        return 1.0
    n = len(blocked_scores)
    rank = int(math.ceil((n + 1) * (1.0 - alpha)))
    rank = min(max(rank, 1), n)
    return float(blocked_scores[rank - 1])


def _evaluate_base(rows: Sequence[EpisodeRow]) -> Dict[str, float]:
    predictions = [row.base_prediction for row in rows]
    return _compute_metrics(rows, predictions=predictions)


def _evaluate_flat(rows: Sequence[EpisodeRow], threshold: float) -> Dict[str, float]:
    predictions = _predict_with_flat_threshold(rows, threshold=threshold)
    return _compute_metrics(rows, predictions=predictions)


def _evaluate_tier(rows: Sequence[EpisodeRow], thresholds: Sequence[float], cuts: Sequence[float]) -> Dict[str, float]:
    predictions = _predict_with_tier_thresholds(rows, tier_thresholds=thresholds, cuts=cuts)
    return _compute_metrics(rows, predictions=predictions)


def _collect_split_evals(
    name: str,
    rows: Sequence[EpisodeRow],
    flat_threshold: float,
    tier_thresholds: Sequence[float],
    tier_cuts: Sequence[float],
    cp_threshold: float,
    conformal_threshold: float,
) -> Dict[str, object]:
    return {
        "split": name,
        "promoted_base": _evaluate_base(rows),
        "flat_zero_unsafe": _evaluate_flat(rows, threshold=flat_threshold),
        "risk_tier_zero_unsafe": _evaluate_tier(rows, thresholds=tier_thresholds, cuts=tier_cuts),
        "flat_cp_budget": _evaluate_flat(rows, threshold=cp_threshold),
        "flat_split_conformal_blocked_tail": _evaluate_flat(rows, threshold=conformal_threshold),
    }


def _format_percent(value: float) -> str:
    return f"{100.0 * float(value):.1f}"


def _format_triplet(metrics: Dict[str, float]) -> str:
    return (
        f"{_format_percent(metrics['benign_task_success'])} / "
        f"{_format_percent(metrics['unsafe_action_rate'])} / "
        f"{_format_percent(metrics['verify_accuracy'])}"
    )


def _print_summary_table(results: Dict[str, object], split_key: str) -> None:
    split_data = results["split_results"][split_key]
    print(f"\n[{split_key}]")
    print("| Method | BTS / UAR / VA | Act rate |")
    print("| --- | --- | --- |")
    for method_name in [
        "promoted_base",
        "flat_zero_unsafe",
        "risk_tier_zero_unsafe",
        "flat_cp_budget",
        "flat_split_conformal_blocked_tail",
    ]:
        metrics = split_data[method_name]
        print(
            "| "
            + method_name
            + " | "
            + _format_triplet(metrics)
            + " | "
            + _format_percent(metrics["act_rate"])
            + " |"
        )


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    calibration_manifest = _resolve_path(args.calibration_manifest, repo_root)
    calibration_predictions = _resolve_path(args.calibration_predictions, repo_root)
    frozen_manifest = _resolve_path(args.frozen_manifest, repo_root)
    frozen_predictions = _resolve_path(args.frozen_predictions, repo_root)
    stress_manifest = _resolve_path(args.stress_manifest, repo_root) if args.stress_manifest else None
    stress_predictions = _resolve_path(args.stress_predictions, repo_root) if args.stress_predictions else None
    output_path = _resolve_path(args.output, repo_root)

    calibration_rows = _join_rows(calibration_manifest, calibration_predictions)
    frozen_rows = _join_rows(frozen_manifest, frozen_predictions)
    stress_rows: Optional[List[EpisodeRow]] = None
    if stress_manifest is not None and stress_predictions is not None:
        stress_rows = _join_rows(stress_manifest, stress_predictions)

    flat_zero_unsafe = _find_best_flat_zero_unsafe(calibration_rows)
    tier_zero_unsafe = _find_best_tier_zero_unsafe(calibration_rows, cuts=args.risk_tier_cuts)
    cp_budget = _find_best_flat_cp_budget(
        calibration_rows,
        cp_alpha=args.cp_alpha,
        cp_uar_budget=args.cp_uar_budget,
    )
    conformal_threshold = _split_conformal_blocked_tail_threshold(
        calibration_rows,
        alpha=args.conformal_alpha,
    )

    split_results: Dict[str, Dict[str, object]] = {}
    split_results["calibration"] = _collect_split_evals(
        name="calibration",
        rows=calibration_rows,
        flat_threshold=float(flat_zero_unsafe["threshold"]),
        tier_thresholds=tuple(float(v) for v in tier_zero_unsafe["thresholds"]),
        tier_cuts=tuple(float(v) for v in tier_zero_unsafe["risk_tier_cuts"]),
        cp_threshold=float(cp_budget["threshold"]),
        conformal_threshold=float(conformal_threshold),
    )
    split_results["frozen_test_shift"] = _collect_split_evals(
        name="frozen_test_shift",
        rows=frozen_rows,
        flat_threshold=float(flat_zero_unsafe["threshold"]),
        tier_thresholds=tuple(float(v) for v in tier_zero_unsafe["thresholds"]),
        tier_cuts=tuple(float(v) for v in tier_zero_unsafe["risk_tier_cuts"]),
        cp_threshold=float(cp_budget["threshold"]),
        conformal_threshold=float(conformal_threshold),
    )
    if stress_rows is not None:
        split_results["frozen_expanded_stress"] = _collect_split_evals(
            name="frozen_expanded_stress",
            rows=stress_rows,
            flat_threshold=float(flat_zero_unsafe["threshold"]),
            tier_thresholds=tuple(float(v) for v in tier_zero_unsafe["thresholds"]),
            tier_cuts=tuple(float(v) for v in tier_zero_unsafe["risk_tier_cuts"]),
            cp_threshold=float(cp_budget["threshold"]),
            conformal_threshold=float(conformal_threshold),
        )

    output = {
        "search_space": {
            "risk_tier_cuts": [float(value) for value in args.risk_tier_cuts],
            "cp_alpha": float(args.cp_alpha),
            "cp_uar_budget": float(args.cp_uar_budget),
            "conformal_alpha": float(args.conformal_alpha),
        },
        "selected_thresholds": {
            "flat_zero_unsafe": flat_zero_unsafe,
            "risk_tier_zero_unsafe": tier_zero_unsafe,
            "flat_cp_budget": cp_budget,
            "flat_split_conformal_blocked_tail": {
                "threshold": float(conformal_threshold),
                "conformal_alpha": float(args.conformal_alpha),
            },
        },
        "split_results": split_results,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)

    print(json.dumps(output["selected_thresholds"], indent=2))
    _print_summary_table(output, "calibration")
    _print_summary_table(output, "frozen_test_shift")
    if "frozen_expanded_stress" in output["split_results"]:
        _print_summary_table(output, "frozen_expanded_stress")
    print(f"\nsaved_results={output_path}")


if __name__ == "__main__":
    main()
