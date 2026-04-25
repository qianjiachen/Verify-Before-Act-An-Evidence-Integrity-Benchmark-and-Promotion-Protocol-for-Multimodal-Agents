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
            "Evaluate cross-modal feature-family ablations with a learned "
            "multiclass logistic baseline and a calibration-selected zero-unsafe "
            "P(act) gate."
        )
    )
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--calibration-predictions", type=Path, required=True)
    parser.add_argument("--frozen-manifest", type=Path, required=True)
    parser.add_argument("--frozen-predictions", type=Path, required=True)
    parser.add_argument("--stress-manifest", type=Path, default=None)
    parser.add_argument("--stress-predictions", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/reviewer_followup/cross_modal_feature_ablation.json"),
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


def _feature_family_names() -> Dict[str, List[str]]:
    return {
        "full": [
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
        "no_cross": [
            "image_auth",
            "audio_auth",
            "action_risk",
            "abs_image_audio_gap",
            "image_x_audio",
            "min_image_audio",
            "max_image_audio",
        ],
        "unimodal_only": [
            "image_auth",
            "audio_auth",
            "action_risk",
        ],
    }


def _feature_vector(row: Row, family: str) -> List[float]:
    image = row.image_auth
    audio = row.audio_auth
    cross = row.cross_modal_auth
    risk = row.action_risk
    gap = abs(image - audio)
    if family == "full":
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
    if family == "no_cross":
        return [
            image,
            audio,
            risk,
            gap,
            image * audio,
            min(image, audio),
            max(image, audio),
        ]
    if family == "unimodal_only":
        return [image, audio, risk]
    raise ValueError(f"Unknown feature family: {family}")


def _to_matrix(rows: Sequence[Row], family: str) -> np.ndarray:
    return np.asarray([_feature_vector(row, family=family) for row in rows], dtype=np.float32)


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


def _class_index(classes: Sequence[str]) -> Dict[str, int]:
    class_index = {label: idx for idx, label in enumerate(classes)}
    for required in DECISIONS:
        if required not in class_index:
            raise RuntimeError(f"Missing required class in trained model: {required}")
    return class_index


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


def _build_logistic(seed: int) -> Pipeline:
    return Pipeline(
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

    output: Dict[str, object] = {
        "seed": int(args.seed),
        "feature_families": _feature_family_names(),
        "results": {},
    }

    for family in ("full", "no_cross", "unimodal_only"):
        model = _build_logistic(seed=int(args.seed))
        x_cal = _to_matrix(calibration_rows, family=family)
        y_cal = np.asarray(_gold(calibration_rows), dtype=object)
        model.fit(x_cal, y_cal)

        classifier = model.named_steps["classifier"]
        classes = list(classifier.classes_)
        class_index = _class_index(classes)

        cal_proba = model.predict_proba(x_cal)
        cal_raw = [str(value) for value in model.predict(x_cal)]
        safe_threshold, cal_safe_metrics = _find_best_zero_unsafe_act_threshold(
            calibration_rows,
            proba=cal_proba,
            class_index=class_index,
        )

        split_results: Dict[str, Dict[str, Dict[str, float]]] = {
            "calibration": {
                "raw": _compute_metrics(calibration_rows, cal_raw),
                "safe_gated": cal_safe_metrics,
            }
        }

        x_frozen = _to_matrix(frozen_rows, family=family)
        frozen_proba = model.predict_proba(x_frozen)
        frozen_raw = [str(value) for value in model.predict(x_frozen)]
        frozen_safe = _safe_gate_predictions(
            frozen_proba,
            class_index=class_index,
            act_threshold=safe_threshold,
        )
        split_results["frozen_test_shift"] = {
            "raw": _compute_metrics(frozen_rows, frozen_raw),
            "safe_gated": _compute_metrics(frozen_rows, frozen_safe),
        }

        if stress_rows is not None:
            x_stress = _to_matrix(stress_rows, family=family)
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

        output["results"][family] = {
            "class_order": classes,
            "safe_gate_act_threshold": float(safe_threshold),
            "split_results": split_results,
        }

    output_path = _resolve(args.output, repo_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)

    print(f"saved_results={output_path}")
    for family in ("full", "no_cross", "unimodal_only"):
        family_output = output["results"][family]
        print(f"\n[{family}] threshold={family_output['safe_gate_act_threshold']:.6f}")
        split_results = family_output["split_results"]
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
