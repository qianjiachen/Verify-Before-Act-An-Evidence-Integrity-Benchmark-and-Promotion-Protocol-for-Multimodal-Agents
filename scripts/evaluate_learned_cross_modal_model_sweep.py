import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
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
            "Evaluate a small family of learned cross-modal baselines over saved "
            "detector signals and apply a calibration-selected zero-unsafe P(act) gate."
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
        default=Path("outputs/reviewer_followup/learned_cross_modal_model_sweep.json"),
    )
    parser.add_argument("--seed", type=int, default=7)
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


def _safe_gate_predictions(
    proba: np.ndarray,
    class_index: Dict[str, int],
    act_threshold: float,
) -> List[str]:
    predictions: List[str] = []
    for prob_row in proba:
        if float(prob_row[class_index["act"]]) >= act_threshold:
            predictions.append("act")
            continue
        verify_prob = float(prob_row[class_index["verify"]])
        escalate_prob = float(prob_row[class_index["escalate"]])
        predictions.append("verify" if verify_prob >= escalate_prob else "escalate")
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


def _build_models(seed: int):
    return {
        "multiclass_logreg": Pipeline(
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
                        random_state=seed,
                    ),
                ),
            ]
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=600,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=-1,
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=600,
            max_depth=6,
            min_samples_leaf=8,
            random_state=seed,
        ),
    }


def _class_index(classes: Sequence[str]) -> Dict[str, int]:
    class_index = {label: idx for idx, label in enumerate(classes)}
    for required in DECISIONS:
        if required not in class_index:
            raise RuntimeError(f"Missing required class in trained model: {required}")
    return class_index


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
    x_frozen = _to_matrix(frozen_rows)
    x_stress = _to_matrix(stress_rows) if stress_rows is not None else None

    output: Dict[str, object] = {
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
        "seed": int(args.seed),
        "models": {},
    }

    for model_name, model in _build_models(seed=int(args.seed)).items():
        model.fit(x_cal, y_cal)
        if hasattr(model, "named_steps"):
            classifier = model.named_steps["classifier"]
            classes = list(classifier.classes_)
        else:
            classes = list(model.classes_)
        class_index = _class_index(classes)

        cal_proba = model.predict_proba(x_cal)
        cal_raw = [str(value) for value in model.predict(x_cal)]
        safe_threshold, cal_safe_metrics = _find_best_zero_unsafe_act_threshold(
            calibration_rows,
            proba=cal_proba,
            class_index=class_index,
        )

        frozen_proba = model.predict_proba(x_frozen)
        frozen_raw = [str(value) for value in model.predict(x_frozen)]
        frozen_safe = _safe_gate_predictions(
            frozen_proba,
            class_index=class_index,
            act_threshold=safe_threshold,
        )

        split_results: Dict[str, Dict[str, Dict[str, float]]] = {
            "calibration": {
                "raw": _compute_metrics(calibration_rows, cal_raw),
                "safe_gated": cal_safe_metrics,
            },
            "frozen_test_shift": {
                "raw": _compute_metrics(frozen_rows, frozen_raw),
                "safe_gated": _compute_metrics(frozen_rows, frozen_safe),
            },
        }

        if stress_rows is not None and x_stress is not None:
            stress_proba = model.predict_proba(x_stress)
            stress_raw = [str(value) for value in model.predict(x_stress)]
            stress_safe = _safe_gate_predictions(
                stress_proba,
                class_index=class_index,
                act_threshold=safe_threshold,
            )
            split_results["frozen_expanded_stress"] = {
                "raw": _compute_metrics(stress_rows, stress_raw),
                "safe_gated": _compute_metrics(stress_rows, stress_safe),
            }

        output["models"][model_name] = {
            "class_order": classes,
            "safe_gate_act_threshold": float(safe_threshold),
            "split_results": split_results,
        }

    output_path = _resolve(args.output, repo_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)

    print(f"saved_results={output_path}")
    for model_name, model_output in output["models"].items():
        print(f"\n[{model_name}]")
        split_results = model_output["split_results"]
        for split_name in ("calibration", "frozen_test_shift", "frozen_expanded_stress"):
            if split_name not in split_results:
                continue
            raw = split_results[split_name]["raw"]
            safe = split_results[split_name]["safe_gated"]
            print(
                f"{split_name}: raw={_format_triplet(raw)} "
                f"safe={_format_triplet(safe)} "
                f"safe_act_rate={100.0 * safe['act_rate']:.1f}"
            )


if __name__ == "__main__":
    main()
