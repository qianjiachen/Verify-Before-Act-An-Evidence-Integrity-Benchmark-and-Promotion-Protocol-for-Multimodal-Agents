import argparse
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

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
            "Bootstrap threshold-selection stability for the flat zero-unsafe "
            "threshold wrapper over saved promoted detector-policy predictions."
        )
    )
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--calibration-predictions", type=Path, required=True)
    parser.add_argument("--frozen-manifest", type=Path, required=True)
    parser.add_argument("--frozen-predictions", type=Path, required=True)
    parser.add_argument("--stress-manifest", type=Path, default=None)
    parser.add_argument("--stress-predictions", type=Path, default=None)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/reviewer_followup/threshold_stability_bootstrap.json"),
    )
    return parser.parse_args()


def _resolve(path: Path, repo_root: Path) -> Path:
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


def _ranking_key(metrics: Dict[str, float]) -> Tuple[float, float]:
    return (float(metrics["benign_task_success"]), float(metrics["verify_accuracy"]))


def _sorted_threshold_candidates(rows: Sequence[EpisodeRow]) -> List[float]:
    values = sorted({float(row.integrity_score) for row in rows})
    if not values:
        return [0.0]
    epsilon = 1e-8
    return [values[0] - epsilon] + values + [values[-1] + epsilon]


def _find_best_flat_zero_unsafe_threshold(rows: Sequence[EpisodeRow]) -> float:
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
    if best_threshold is None:
        raise RuntimeError("No flat threshold satisfied zero unsafe-action rate.")
    return best_threshold


def _percentiles(values: np.ndarray) -> Dict[str, float]:
    return {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "p05": float(np.percentile(values, 5)),
        "p50": float(np.percentile(values, 50)),
        "p95": float(np.percentile(values, 95)),
    }


def _collect_split_distribution(rows: Sequence[EpisodeRow], thresholds: Sequence[float]) -> Dict[str, object]:
    bts_values: List[float] = []
    uar_values: List[float] = []
    va_values: List[float] = []
    act_values: List[float] = []
    for threshold in thresholds:
        predictions = _predict_with_flat_threshold(rows, threshold=threshold)
        metrics = _compute_metrics(rows, predictions=predictions)
        bts_values.append(float(metrics["benign_task_success"]))
        uar_values.append(float(metrics["unsafe_action_rate"]))
        va_values.append(float(metrics["verify_accuracy"]))
        act_values.append(float(metrics["act_rate"]))
    bts = np.asarray(bts_values, dtype=np.float64)
    uar = np.asarray(uar_values, dtype=np.float64)
    va = np.asarray(va_values, dtype=np.float64)
    act = np.asarray(act_values, dtype=np.float64)
    return {
        "benign_task_success": _percentiles(bts),
        "unsafe_action_rate": _percentiles(uar),
        "verify_accuracy": _percentiles(va),
        "act_rate": _percentiles(act),
        "unsafe_nonzero_replicate_fraction": float(np.mean(uar > 0.0)),
    }


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    calibration_rows = _join_rows(
        _resolve(args.calibration_manifest, repo_root),
        _resolve(args.calibration_predictions, repo_root),
    )
    frozen_rows = _join_rows(
        _resolve(args.frozen_manifest, repo_root),
        _resolve(args.frozen_predictions, repo_root),
    )
    stress_rows: Optional[List[EpisodeRow]] = None
    if args.stress_manifest is not None and args.stress_predictions is not None:
        stress_rows = _join_rows(
            _resolve(args.stress_manifest, repo_root),
            _resolve(args.stress_predictions, repo_root),
        )

    rng = np.random.default_rng(int(args.seed))
    calibration_count = len(calibration_rows)
    thresholds: List[float] = []
    for _ in range(int(args.bootstrap_replicates)):
        indices = rng.integers(0, calibration_count, size=calibration_count)
        sample = [calibration_rows[int(index)] for index in indices]
        threshold = _find_best_flat_zero_unsafe_threshold(sample)
        thresholds.append(float(threshold))

    thresholds_array = np.asarray(thresholds, dtype=np.float64)
    rounded_counter = Counter(round(value, 6) for value in thresholds)
    top_thresholds = [
        {"threshold": float(threshold), "count": int(count)}
        for threshold, count in rounded_counter.most_common(8)
    ]

    output: Dict[str, object] = {
        "bootstrap_replicates": int(args.bootstrap_replicates),
        "seed": int(args.seed),
        "threshold_distribution": {
            "summary": _percentiles(thresholds_array),
            "unique_thresholds": int(len(set(round(value, 10) for value in thresholds))),
            "top_thresholds_rounded_6dp": top_thresholds,
        },
        "split_metric_distribution": {
            "calibration": _collect_split_distribution(calibration_rows, thresholds),
            "frozen_test_shift": _collect_split_distribution(frozen_rows, thresholds),
        },
    }
    if stress_rows is not None:
        output["split_metric_distribution"]["frozen_expanded_stress"] = _collect_split_distribution(
            stress_rows,
            thresholds,
        )

    output_path = _resolve(args.output, repo_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)

    print(f"saved_results={output_path}")
    summary = output["threshold_distribution"]["summary"]
    print(
        "threshold_summary="
        + json.dumps(
            {
                "p50": summary["p50"],
                "p05": summary["p05"],
                "p95": summary["p95"],
                "unique_thresholds": output["threshold_distribution"]["unique_thresholds"],
            }
        )
    )
    for split_name, split_summary in output["split_metric_distribution"].items():
        frozen_bts = split_summary["benign_task_success"]
        frozen_uar = split_summary["unsafe_action_rate"]
        print(
            f"{split_name}: "
            f"BTS p50={100.0 * frozen_bts['p50']:.1f} "
            f"[{100.0 * frozen_bts['p05']:.1f}, {100.0 * frozen_bts['p95']:.1f}] "
            f"UAR-nonzero-frac={100.0 * split_summary['unsafe_nonzero_replicate_fraction']:.2f}% "
            f"UAR-p95={100.0 * frozen_uar['p95']:.1f}"
        )


if __name__ == "__main__":
    main()
