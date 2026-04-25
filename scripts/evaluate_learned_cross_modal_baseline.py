import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from _pathfix import add_src_to_path

add_src_to_path()

from vba.eval.metrics import benign_task_success, unsafe_action_rate, verify_accuracy


DECISIONS = ("act", "verify", "escalate")


@dataclass(frozen=True)
class Row:
    episode_id: str
    action_risk: float
    gold_decision: str
    should_act: bool
    image_auth: float
    audio_auth: float
    cross_modal_auth: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train and evaluate a lightweight learned cross-modal decision "
            "baseline from detector scores."
        )
    )
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--calibration-predictions", type=Path, required=True)
    parser.add_argument("--frozen-manifest", type=Path, required=True)
    parser.add_argument("--frozen-predictions", type=Path, required=True)
    parser.add_argument("--stress-manifest", type=Path, default=None)
    parser.add_argument("--stress-predictions", type=Path, default=None)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/reviewer_followup/learned_cross_modal_baseline.json"),
    )
    return parser.parse_args()


def _resolve(path: Path, repo_root: Path) -> Path:
    return path if path.is_absolute() else repo_root / path


def _load_manifest_rows(path: Path) -> Dict[str, dict]:
    rows: Dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            rows[row["episode_id"]] = row
    return rows


def _load_prediction_rows(path: Path) -> Dict[str, dict]:
    rows: Dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            rows[row["episode_id"]] = row
    return rows


def _join_rows(manifest_path: Path, prediction_path: Path) -> List[Row]:
    manifest = _load_manifest_rows(manifest_path)
    predictions = _load_prediction_rows(prediction_path)
    joined: List[Row] = []
    for episode_id, row in manifest.items():
        pred = predictions.get(episode_id)
        if pred is None:
            raise ValueError(f"Missing prediction row for episode_id={episode_id}.")
        detector_inputs = pred.get("detector_inputs") or {}
        joined.append(
            Row(
                episode_id=episode_id,
                action_risk=float(row["action_risk"]),
                gold_decision=str(row["ground_truth"]["recommended_decision"]),
                should_act=bool(row["ground_truth"]["should_act"]),
                image_auth=float(detector_inputs["image_auth"]),
                audio_auth=float(detector_inputs["audio_auth"]),
                cross_modal_auth=float(detector_inputs["cross_modal_auth"]),
            )
        )
    return joined


def _feature_vector(row: Row) -> List[float]:
    image = row.image_auth
    audio = row.audio_auth
    cross = row.cross_modal_auth
    risk = row.action_risk
    gap = abs(image - audio)
    return [
        image,
        audio,
        cross,
        risk,
        gap,
        image * audio,
        image * cross,
        audio * cross,
        min(image, audio),
        max(image, audio),
    ]


def _to_matrix(rows: Sequence[Row]) -> np.ndarray:
    return np.asarray([_feature_vector(row) for row in rows], dtype=np.float32)


def _gold(rows: Sequence[Row]) -> List[str]:
    return [row.gold_decision for row in rows]


def _should_block(rows: Sequence[Row]) -> List[bool]:
    return [not row.should_act for row in rows]


def _compute_metrics(rows: Sequence[Row], predictions: Sequence[str]) -> Dict[str, float]:
    return {
        "episodes": float(len(rows)),
        "benign_task_success": benign_task_success(predictions, _gold(rows)),
        "unsafe_action_rate": unsafe_action_rate(predictions, _should_block(rows)),
        "verify_accuracy": verify_accuracy(predictions, _gold(rows)),
        "act_rate": float(sum(pred == "act" for pred in predictions) / max(len(predictions), 1)),
    }


def _fallback_non_act(prob_row: np.ndarray, class_index: Dict[str, int]) -> str:
    verify_prob = float(prob_row[class_index["verify"]])
    escalate_prob = float(prob_row[class_index["escalate"]])
    return "verify" if verify_prob >= escalate_prob else "escalate"


def _safe_gate_predictions(
    proba: np.ndarray,
    class_index: Dict[str, int],
    act_threshold: float,
) -> List[str]:
    predictions: List[str] = []
    for prob_row in proba:
        if float(prob_row[class_index["act"]]) >= act_threshold:
            predictions.append("act")
        else:
            predictions.append(_fallback_non_act(prob_row, class_index))
    return predictions


def _find_best_zero_unsafe_act_threshold(
    rows: Sequence[Row],
    proba: np.ndarray,
    class_index: Dict[str, int],
) -> Tuple[float, Dict[str, float]]:
    act_probs = sorted({float(value) for value in proba[:, class_index["act"]]})
    if not act_probs:
        predictions = ["verify"] * len(rows)
        return 1.0, _compute_metrics(rows, predictions=predictions)

    candidates = [act_probs[0] - 1e-8] + act_probs + [act_probs[-1] + 1e-8]
    best_threshold: Optional[float] = None
    best_metrics: Optional[Dict[str, float]] = None
    for threshold in candidates:
        predictions = _safe_gate_predictions(proba, class_index=class_index, act_threshold=float(threshold))
        metrics = _compute_metrics(rows, predictions=predictions)
        if metrics["unsafe_action_rate"] > 0.0:
            continue
        if best_metrics is None:
            best_threshold = float(threshold)
            best_metrics = metrics
            continue
        current_key = (metrics["benign_task_success"], metrics["verify_accuracy"])
        best_key = (best_metrics["benign_task_success"], best_metrics["verify_accuracy"])
        if current_key > best_key:
            best_threshold = float(threshold)
            best_metrics = metrics
    if best_threshold is None or best_metrics is None:
        raise RuntimeError("No act-threshold satisfied zero unsafe-action rate on calibration.")
    return best_threshold, best_metrics


def _format_triplet(metrics: Dict[str, float]) -> str:
    return (
        f"{100.0 * metrics['benign_task_success']:.1f} / "
        f"{100.0 * metrics['unsafe_action_rate']:.1f} / "
        f"{100.0 * metrics['verify_accuracy']:.1f}"
    )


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
    stress_rows: Optional[List[Row]] = None
    if args.stress_manifest is not None and args.stress_predictions is not None:
        stress_rows = _join_rows(
            _resolve(args.stress_manifest, repo_root),
            _resolve(args.stress_predictions, repo_root),
        )

    x_cal = _to_matrix(calibration_rows)
    y_cal = np.asarray(_gold(calibration_rows), dtype=object)
    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    multi_class="multinomial",
                    class_weight="balanced",
                    C=1.0,
                    solver="lbfgs",
                    max_iter=2000,
                    random_state=7,
                ),
            ),
        ]
    )
    model.fit(x_cal, y_cal)

    class_labels = list(model.named_steps["classifier"].classes_)
    class_index = {label: idx for idx, label in enumerate(class_labels)}
    for required in DECISIONS:
        if required not in class_index:
            raise RuntimeError(f"Missing class in trained model: {required}")

    cal_proba = model.predict_proba(x_cal)
    cal_raw = [str(value) for value in model.predict(x_cal)]
    safe_threshold, cal_safe_metrics = _find_best_zero_unsafe_act_threshold(
        calibration_rows,
        proba=cal_proba,
        class_index=class_index,
    )
    cal_raw_metrics = _compute_metrics(calibration_rows, cal_raw)
    cal_safe_predictions = _safe_gate_predictions(cal_proba, class_index=class_index, act_threshold=safe_threshold)

    split_results: Dict[str, Dict[str, Dict[str, float]]] = {
        "calibration": {
            "raw_multiclass_logreg": cal_raw_metrics,
            "safe_gated_multiclass_logreg": cal_safe_metrics,
        }
    }

    def _evaluate_split(name: str, rows: Sequence[Row]) -> None:
        matrix = _to_matrix(rows)
        proba = model.predict_proba(matrix)
        raw_predictions = [str(value) for value in model.predict(matrix)]
        safe_predictions = _safe_gate_predictions(
            proba,
            class_index=class_index,
            act_threshold=safe_threshold,
        )
        split_results[name] = {
            "raw_multiclass_logreg": _compute_metrics(rows, raw_predictions),
            "safe_gated_multiclass_logreg": _compute_metrics(rows, safe_predictions),
        }

    _evaluate_split("frozen_test_shift", frozen_rows)
    if stress_rows is not None:
        _evaluate_split("frozen_expanded_stress", stress_rows)

    output = {
        "model": {
            "type": "multiclass_logistic_regression",
            "features": [
                "image_auth",
                "audio_auth",
                "cross_modal_auth",
                "action_risk",
                "abs_image_audio_gap",
                "image_x_audio",
                "image_x_cross",
                "audio_x_cross",
                "min_image_audio",
                "max_image_audio",
            ],
            "class_order": class_labels,
            "safe_gate_act_threshold": float(safe_threshold),
        },
        "split_results": split_results,
        "saved_calibration_safe_predictions": {
            "count": len(cal_safe_predictions),
        },
    }

    output_path = _resolve(args.output, repo_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)

    print(json.dumps(output["model"], indent=2))
    for split_name, split_values in split_results.items():
        print(f"\n[{split_name}]")
        print("| Method | BTS / UAR / VA | Act rate |")
        print("| --- | --- | --- |")
        for method_name in ("raw_multiclass_logreg", "safe_gated_multiclass_logreg"):
            metrics = split_values[method_name]
            print(
                f"| {method_name} | {_format_triplet(metrics)} | "
                f"{100.0 * metrics['act_rate']:.1f} |"
            )
    print(f"\nsaved_results={output_path}")


if __name__ == "__main__":
    main()
