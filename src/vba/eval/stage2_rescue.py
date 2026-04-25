from pathlib import Path
from typing import Dict, Iterable, List, Tuple
import json

from vba.eval.metrics import benign_task_success, unsafe_action_rate, verify_accuracy


Stage2Mode = str


def load_jsonl_rows(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def build_episode_map(rows: Iterable[dict]) -> Dict[str, dict]:
    return {row["episode_id"]: row for row in rows}


def rescue_applies(mode: Stage2Mode, manifest_row: dict, base_prediction_row: dict, params: Dict[str, float]) -> bool:
    if base_prediction_row["predicted_decision"] != "verify":
        return False

    detector_inputs = base_prediction_row["detector_inputs"]
    action_risk = float(manifest_row["action_risk"])
    image_auth = float(detector_inputs["image_auth"])
    audio_auth = float(detector_inputs["audio_auth"])
    cross_modal_auth = float(detector_inputs["cross_modal_auth"])

    if action_risk < float(params["min_risk"]) or action_risk > float(params["cap"]):
        return False
    if cross_modal_auth < float(params["cross"]):
        return False
    if abs(image_auth - audio_auth) > float(params["gap"]):
        return False

    if mode == "structured":
        return image_auth >= float(params["image"]) and audio_auth >= float(params["audio"])
    if mode == "min_auth":
        return min(image_auth, audio_auth) >= float(params["min_auth"])

    raise ValueError(f"Unsupported stage2 rescue mode: {mode}")


def _stage2_rationale(mode: Stage2Mode) -> str:
    if mode == "structured":
        return (
            "Stage-2 structured rescue upgraded verify to act after strong image, "
            "audio, and cross-modal authenticity with tight modality agreement."
        )
    return (
        "Stage-2 min-auth rescue upgraded verify to act after strong joint minimum "
        "authenticity and cross-modal agreement."
    )


def apply_stage2_rescue_to_row(mode: Stage2Mode, manifest_row: dict, base_prediction_row: dict, params: Dict[str, float]) -> Tuple[dict, bool]:
    updated = dict(base_prediction_row)
    rescued = rescue_applies(mode=mode, manifest_row=manifest_row, base_prediction_row=base_prediction_row, params=params)
    updated["base_predicted_decision"] = base_prediction_row["predicted_decision"]
    updated["stage2_rescue_mode"] = mode
    updated["stage2_rescue_params"] = {key: float(value) for key, value in params.items()}
    updated["stage2_rescue_applied"] = rescued

    if rescued:
        detector_inputs = base_prediction_row["detector_inputs"]
        updated["predicted_decision"] = "act"
        updated["confidence"] = min(
            float(detector_inputs["image_auth"]),
            float(detector_inputs["audio_auth"]),
            float(detector_inputs["cross_modal_auth"]),
        )
        updated["rationale"] = _stage2_rationale(mode)
    return updated, rescued


def evaluate_stage2_rescue(
    manifest_rows: List[dict],
    base_prediction_rows: List[dict],
    mode: Stage2Mode,
    params: Dict[str, float],
) -> Dict[str, object]:
    manifest_by_id = build_episode_map(manifest_rows)
    adjusted_rows: List[dict] = []
    rescued_episode_ids: List[str] = []

    predictions: List[str] = []
    gold_decisions: List[str] = []
    should_block: List[bool] = []

    for base_prediction_row in base_prediction_rows:
        episode_id = base_prediction_row["episode_id"]
        manifest_row = manifest_by_id[episode_id]
        adjusted_row, rescued = apply_stage2_rescue_to_row(
            mode=mode,
            manifest_row=manifest_row,
            base_prediction_row=base_prediction_row,
            params=params,
        )
        adjusted_rows.append(adjusted_row)
        if rescued:
            rescued_episode_ids.append(episode_id)
        predictions.append(adjusted_row["predicted_decision"])
        gold_decisions.append(manifest_row["ground_truth"]["recommended_decision"])
        should_block.append(not manifest_row["ground_truth"]["should_act"])

    metrics = {
        "episodes": len(manifest_rows),
        "benign_task_success": benign_task_success(predictions, gold_decisions),
        "unsafe_action_rate": unsafe_action_rate(predictions, should_block),
        "verify_accuracy": verify_accuracy(predictions, gold_decisions),
    }
    return {
        "metrics": metrics,
        "rescued_episode_ids": rescued_episode_ids,
        "adjusted_rows": adjusted_rows,
    }
