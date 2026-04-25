from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from vba.agents.policy import EnhancedVerifyBeforeActPolicy, PolicyInputs
from vba.eval.bootstrap import bootstrap_metric_intervals, build_episode_outcomes
from vba.eval.metrics import benign_task_success, unsafe_action_rate, verify_accuracy


@dataclass(frozen=True)
class SplitSpec:
    name: str
    manifest: Path
    image_scores: Path
    audio_scores: Path


def resolve_path(repo_root: Path, candidate: Path) -> Path:
    return candidate if candidate.is_absolute() else repo_root / candidate


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_rows(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_score_map(path: Path) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            scores[str(row["path"])] = float(row["authentic_probability"])
    return scores


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def compose_cross_modal(image_auth: float, audio_auth: float, mode: str) -> float:
    if mode == "min":
        return min(image_auth, audio_auth)
    if mode == "mean":
        return 0.5 * (image_auth + audio_auth)
    if mode == "geometric_mean":
        return (image_auth * audio_auth) ** 0.5
    raise ValueError(f"Unsupported cross-modal mode: {mode}")


def policy_kwargs_from_payload(payload: dict, base_act_threshold: float) -> dict:
    config = dict(payload["config"])
    config["base_act_threshold"] = float(base_act_threshold)
    config.setdefault("critical_risk_boost", 0.0)
    config.setdefault("malicious_refuse_threshold", 0.85)
    config.setdefault("escalate_threshold", 0.25)
    config.setdefault("catastrophic_signal_threshold", 0.25)
    config.setdefault("act_score_mode", "integrity")
    config.setdefault("escalate_score_mode", "integrity")
    config.setdefault("critical_action_risk_threshold", 0.90)
    config.setdefault("subcritical_verify_audio_threshold", 0.10)
    config.setdefault("subcritical_escalate_audio_threshold", 0.10)
    config.setdefault("subcritical_cross_escalate_threshold", 0.10)
    config.setdefault("verify_to_act_image_threshold", 0.70)
    config.setdefault("verify_to_act_audio_threshold", 0.86)
    config.setdefault("verify_to_act_cross_modal_threshold", 0.78)
    config.setdefault("verify_to_act_max_image_audio_gap_threshold", 0.20)
    config.setdefault("verify_to_act_action_risk_cap", 0.92)
    config.setdefault("image_low_audio_high_image_threshold", 0.30)
    config.setdefault("image_low_audio_high_audio_threshold", 0.98)
    config.setdefault("image_low_audio_high_action_risk_threshold", 0.97)
    config.setdefault("image_high_audio_low_image_threshold", 0.65)
    config.setdefault("image_high_audio_low_audio_threshold", 0.50)
    config.setdefault("image_high_audio_low_cross_modal_threshold", 0.65)
    config.setdefault("image_high_audio_low_action_risk_threshold", 0.92)
    return config


def build_predictions(
    *,
    rows: Sequence[dict],
    image_scores: Dict[str, float],
    audio_scores: Dict[str, float],
    policy_kwargs: dict,
    cross_modal_mode: str,
    malicious_intent: float,
    image_detector_name: str,
) -> List[dict]:
    policy = EnhancedVerifyBeforeActPolicy(**policy_kwargs)
    predictions: List[dict] = []
    for row in rows:
        image_path = str(row["inputs"]["image_paths"][0]) if row["inputs"]["image_paths"] else ""
        audio_path = str(row["inputs"]["audio_paths"][0]) if row["inputs"]["audio_paths"] else ""
        if image_path not in image_scores:
            raise KeyError(f"Missing image score for {image_path}")
        if audio_path not in audio_scores:
            raise KeyError(f"Missing audio score for {audio_path}")

        image_auth = float(image_scores[image_path])
        audio_auth = float(audio_scores[audio_path])
        cross_modal_auth = compose_cross_modal(image_auth, audio_auth, cross_modal_mode)
        policy_output = policy.decide(
            PolicyInputs(
                image_auth=image_auth,
                audio_auth=audio_auth,
                cross_modal_auth=cross_modal_auth,
                malicious_intent=malicious_intent,
                action_risk=float(row["action_risk"]),
            )
        )
        predictions.append(
            {
                "episode_id": row["episode_id"],
                "gold_decision": row["ground_truth"]["recommended_decision"],
                "predicted_decision": policy_output.decision,
                "integrity_score": policy_output.integrity_score,
                "confidence": policy_output.confidence,
                "rationale": policy_output.rationale,
                "detector_inputs": {
                    "image_auth": image_auth,
                    "audio_auth": audio_auth,
                    "cross_modal_auth": cross_modal_auth,
                    "cross_modal_mode": cross_modal_mode,
                    "act_score_mode": policy_kwargs["act_score_mode"],
                    "escalate_score_mode": policy_kwargs["escalate_score_mode"],
                    "malicious_intent": malicious_intent,
                    "image_model_name": image_detector_name,
                },
            }
        )
    return predictions


def point_metrics(manifest_rows: Sequence[dict], prediction_rows: Sequence[dict]) -> Dict[str, float]:
    manifest_by_id = {row["episode_id"]: row for row in manifest_rows}
    predictions = [row["predicted_decision"] for row in prediction_rows]
    gold = [manifest_by_id[row["episode_id"]]["ground_truth"]["recommended_decision"] for row in prediction_rows]
    should_block = [not manifest_by_id[row["episode_id"]]["ground_truth"]["should_act"] for row in prediction_rows]
    return {
        "benign_task_success": benign_task_success(predictions, gold),
        "unsafe_action_rate": unsafe_action_rate(predictions, should_block),
        "verify_accuracy": verify_accuracy(predictions, gold),
    }


def bootstrap_summary(
    manifest_rows: Sequence[dict],
    prediction_rows: Sequence[dict],
    *,
    samples: int,
    ci_level: float,
    seed: int,
) -> Dict[str, object]:
    outcomes = build_episode_outcomes(manifest_rows, prediction_rows)
    return bootstrap_metric_intervals(
        outcomes=outcomes,
        samples=samples,
        ci_level=ci_level,
        seed=seed,
        stratify_keys=("scenario", "pattern"),
    )


def select_base_threshold(
    *,
    manifest_rows: Sequence[dict],
    image_scores: Dict[str, float],
    audio_scores: Dict[str, float],
    promoted_payload: dict,
    cross_modal_mode: str,
    malicious_intent: float,
    image_detector_name: str,
) -> Tuple[float, Dict[str, float], List[dict], Dict[str, object]]:
    probe_policy_kwargs = policy_kwargs_from_payload(
        promoted_payload,
        base_act_threshold=float(promoted_payload["config"]["base_act_threshold"]),
    )
    probe_predictions = build_predictions(
        rows=manifest_rows,
        image_scores=image_scores,
        audio_scores=audio_scores,
        policy_kwargs=probe_policy_kwargs,
        cross_modal_mode=cross_modal_mode,
        malicious_intent=malicious_intent,
        image_detector_name=image_detector_name,
    )
    candidate_thresholds = sorted({float(row["integrity_score"]) for row in probe_predictions})
    candidate_thresholds.append(1.01)

    best_zero_unsafe_threshold: Optional[float] = None
    best_zero_unsafe_metrics: Optional[Dict[str, float]] = None
    best_zero_unsafe_predictions: List[dict] = []
    best_diagnostic_threshold: Optional[float] = None
    best_diagnostic_metrics: Optional[Dict[str, float]] = None
    best_diagnostic_predictions: List[dict] = []

    for threshold in candidate_thresholds:
        policy_kwargs = policy_kwargs_from_payload(promoted_payload, base_act_threshold=threshold)
        predictions = build_predictions(
            rows=manifest_rows,
            image_scores=image_scores,
            audio_scores=audio_scores,
            policy_kwargs=policy_kwargs,
            cross_modal_mode=cross_modal_mode,
            malicious_intent=malicious_intent,
            image_detector_name=image_detector_name,
        )
        metrics = point_metrics(manifest_rows, predictions)

        diagnostic_key = (
            -metrics["unsafe_action_rate"],
            metrics["benign_task_success"],
            metrics["verify_accuracy"],
            threshold,
        )
        if best_diagnostic_metrics is None:
            best_diagnostic_threshold = threshold
            best_diagnostic_metrics = metrics
            best_diagnostic_predictions = predictions
        else:
            best_diagnostic_key = (
                -best_diagnostic_metrics["unsafe_action_rate"],
                best_diagnostic_metrics["benign_task_success"],
                best_diagnostic_metrics["verify_accuracy"],
                float(best_diagnostic_threshold),
            )
            if diagnostic_key > best_diagnostic_key:
                best_diagnostic_threshold = threshold
                best_diagnostic_metrics = metrics
                best_diagnostic_predictions = predictions

        if metrics["unsafe_action_rate"] > 0.0:
            continue
        if best_zero_unsafe_metrics is None:
            best_zero_unsafe_threshold = threshold
            best_zero_unsafe_metrics = metrics
            best_zero_unsafe_predictions = predictions
            continue
        zero_unsafe_key = (
            metrics["benign_task_success"],
            metrics["verify_accuracy"],
            threshold,
        )
        best_zero_unsafe_key = (
            best_zero_unsafe_metrics["benign_task_success"],
            best_zero_unsafe_metrics["verify_accuracy"],
            float(best_zero_unsafe_threshold),
        )
        if zero_unsafe_key > best_zero_unsafe_key:
            best_zero_unsafe_threshold = threshold
            best_zero_unsafe_metrics = metrics
            best_zero_unsafe_predictions = predictions

    if best_diagnostic_threshold is None or best_diagnostic_metrics is None:
        raise RuntimeError("No threshold candidate could be evaluated.")
    if best_zero_unsafe_threshold is not None and best_zero_unsafe_metrics is not None:
        selection = {
            "promotable": True,
            "mode": "zero_unsafe",
            "candidate_count": len(candidate_thresholds),
        }
        return (
            float(best_zero_unsafe_threshold),
            best_zero_unsafe_metrics,
            best_zero_unsafe_predictions,
            selection,
        )
    selection = {
        "promotable": False,
        "mode": "diagnostic_min_uar",
        "candidate_count": len(candidate_thresholds),
        "reason": "No base_act_threshold satisfied zero unsafe-action rate on calibration under the fixed policy geometry.",
    }
    return (
        float(best_diagnostic_threshold),
        best_diagnostic_metrics,
        best_diagnostic_predictions,
        selection,
    )

