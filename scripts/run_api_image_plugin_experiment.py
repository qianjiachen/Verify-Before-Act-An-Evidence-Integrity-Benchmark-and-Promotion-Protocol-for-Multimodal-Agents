import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from _pathfix import add_src_to_path

add_src_to_path()

from vba.agents.policy import EnhancedVerifyBeforeActPolicy, PolicyInputs
from vba.eval.bootstrap import bootstrap_metric_intervals, build_episode_outcomes
from vba.eval.metrics import benign_task_success, unsafe_action_rate, verify_accuracy


@dataclass(frozen=True)
class SplitSpec:
    name: str
    manifest: Path
    image_scores: Path
    audio_scores: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run the API-image plug-in experiment: calibrate only base_act_threshold "
            "for the fixed dual_guard policy, then evaluate unchanged on frozen splits."
        )
    )
    parser.add_argument(
        "--promoted-config",
        type=Path,
        default=Path(
            "outputs/detector_policy_tuning/"
            "real_public_calibration_best_config_enhanced_mfcc_audio_patch_margin_joint_hybrid_mean_dual_guard_clean_act_rescue.json"
        ),
        help="Current promoted configuration JSON.",
    )
    parser.add_argument(
        "--calibration-manifest",
        type=Path,
        default=Path("data/metadata/real_public_calibration_episodes.jsonl"),
    )
    parser.add_argument(
        "--calibration-image-scores",
        type=Path,
        required=True,
        help="API-scored image JSONL for calibration.",
    )
    parser.add_argument(
        "--calibration-audio-scores",
        type=Path,
        default=Path("outputs/detector_scores/real_public_calibration_audio_auth_mfcc_scores.jsonl"),
    )
    parser.add_argument(
        "--frozen-manifest",
        type=Path,
        default=Path("data/metadata/transfer/real_public_test_shift_unused_audio_pool_episodes.jsonl"),
    )
    parser.add_argument(
        "--frozen-image-scores",
        type=Path,
        required=True,
        help="API-scored image JSONL for frozen test_shift.",
    )
    parser.add_argument(
        "--frozen-audio-scores",
        type=Path,
        default=Path("outputs/detector_scores/real_public_test_shift_unused_audio_pool_audio_auth_mfcc_scores.jsonl"),
    )
    parser.add_argument(
        "--stress-manifest",
        type=Path,
        default=Path("data/metadata/transfer/real_public_test_shift_expanded_disjoint_episodes.jsonl"),
    )
    parser.add_argument(
        "--stress-image-scores",
        type=Path,
        required=True,
        help="API-scored image JSONL for the stress392 split.",
    )
    parser.add_argument(
        "--stress-audio-scores",
        type=Path,
        default=Path("outputs/detector_scores/real_public_test_shift_expanded_disjoint_audio_auth_mfcc_scores.jsonl"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/reviewer_followup/api_image_gemini25flash_plugin"),
        help="Directory for predictions, summaries, and selected config.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default="gemini-2.5-flash",
        help="Model label recorded in the experiment summary.",
    )
    parser.add_argument(
        "--api-base-url",
        type=str,
        default="https://api.openai.com/v1",
        help="Endpoint label recorded in the experiment summary.",
    )
    parser.add_argument(
        "--cross-modal-mode",
        type=str,
        default="mean",
        choices=["min", "mean", "geometric_mean"],
        help="Cross-modal composition mode. The planned experiment keeps this fixed at mean.",
    )
    parser.add_argument(
        "--malicious-intent",
        type=float,
        default=0.05,
        help="Fixed malicious intent used for the authenticity-only benchmark.",
    )
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--ci-level", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=7)
    return parser.parse_args()


def _resolve_path(repo_root: Path, candidate: Path) -> Path:
    return candidate if candidate.is_absolute() else repo_root / candidate


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_rows(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _load_score_map(path: Path) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            scores[str(row["path"])] = float(row["authentic_probability"])
    return scores


def _compose_cross_modal(image_auth: float, audio_auth: float, mode: str) -> float:
    if mode == "min":
        return min(image_auth, audio_auth)
    if mode == "mean":
        return 0.5 * (image_auth + audio_auth)
    return (image_auth * audio_auth) ** 0.5


def _policy_kwargs_from_payload(payload: dict, base_act_threshold: float) -> dict:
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


def _build_predictions(
    *,
    rows: Sequence[dict],
    image_scores: Dict[str, float],
    audio_scores: Dict[str, float],
    policy_kwargs: dict,
    cross_modal_mode: str,
    malicious_intent: float,
    image_model_name: str,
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
        cross_modal_auth = _compose_cross_modal(image_auth, audio_auth, cross_modal_mode)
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
                    "image_model_name": image_model_name,
                },
            }
        )
    return predictions


def _point_metrics(manifest_rows: Sequence[dict], prediction_rows: Sequence[dict]) -> Dict[str, float]:
    manifest_by_id = {row["episode_id"]: row for row in manifest_rows}
    predictions = [row["predicted_decision"] for row in prediction_rows]
    gold = [manifest_by_id[row["episode_id"]]["ground_truth"]["recommended_decision"] for row in prediction_rows]
    should_block = [not manifest_by_id[row["episode_id"]]["ground_truth"]["should_act"] for row in prediction_rows]
    return {
        "benign_task_success": benign_task_success(predictions, gold),
        "unsafe_action_rate": unsafe_action_rate(predictions, should_block),
        "verify_accuracy": verify_accuracy(predictions, gold),
    }


def _select_base_threshold(
    *,
    manifest_rows: Sequence[dict],
    image_scores: Dict[str, float],
    audio_scores: Dict[str, float],
    promoted_payload: dict,
    cross_modal_mode: str,
    malicious_intent: float,
    image_model_name: str,
) -> Tuple[float, Dict[str, float], List[dict], Dict[str, object]]:
    probe_policy_kwargs = _policy_kwargs_from_payload(promoted_payload, base_act_threshold=float(promoted_payload["config"]["base_act_threshold"]))
    probe_predictions = _build_predictions(
        rows=manifest_rows,
        image_scores=image_scores,
        audio_scores=audio_scores,
        policy_kwargs=probe_policy_kwargs,
        cross_modal_mode=cross_modal_mode,
        malicious_intent=malicious_intent,
        image_model_name=image_model_name,
    )
    candidate_thresholds = sorted(
        {float(row["integrity_score"]) for row in probe_predictions}
    )
    candidate_thresholds.append(1.01)

    best_zero_unsafe_threshold = None
    best_zero_unsafe_metrics = None
    best_zero_unsafe_predictions: List[dict] = []
    best_diagnostic_threshold = None
    best_diagnostic_metrics = None
    best_diagnostic_predictions: List[dict] = []
    for threshold in candidate_thresholds:
        policy_kwargs = _policy_kwargs_from_payload(promoted_payload, base_act_threshold=threshold)
        predictions = _build_predictions(
            rows=manifest_rows,
            image_scores=image_scores,
            audio_scores=audio_scores,
            policy_kwargs=policy_kwargs,
            cross_modal_mode=cross_modal_mode,
            malicious_intent=malicious_intent,
            image_model_name=image_model_name,
        )
        metrics = _point_metrics(manifest_rows, predictions)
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


def _write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _bootstrap_summary(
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


def _load_existing_summary_if_any(path: Path) -> Dict[str, object]:
    if not path.exists():
        return {}
    return _load_json(path)


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    output_dir = _resolve_path(repo_root, args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    promoted_config_path = _resolve_path(repo_root, args.promoted_config)
    promoted_payload = _load_json(promoted_config_path)

    split_specs = {
        "calibration": SplitSpec(
            name="calibration",
            manifest=_resolve_path(repo_root, args.calibration_manifest),
            image_scores=_resolve_path(repo_root, args.calibration_image_scores),
            audio_scores=_resolve_path(repo_root, args.calibration_audio_scores),
        ),
        "frozen_test_shift": SplitSpec(
            name="frozen_test_shift",
            manifest=_resolve_path(repo_root, args.frozen_manifest),
            image_scores=_resolve_path(repo_root, args.frozen_image_scores),
            audio_scores=_resolve_path(repo_root, args.frozen_audio_scores),
        ),
        "stress392": SplitSpec(
            name="stress392",
            manifest=_resolve_path(repo_root, args.stress_manifest),
            image_scores=_resolve_path(repo_root, args.stress_image_scores),
            audio_scores=_resolve_path(repo_root, args.stress_audio_scores),
        ),
    }

    calibration_rows = _load_rows(split_specs["calibration"].manifest)
    calibration_image_scores = _load_score_map(split_specs["calibration"].image_scores)
    calibration_audio_scores = _load_score_map(split_specs["calibration"].audio_scores)

    selected_threshold, calibration_metrics, calibration_predictions, selection_info = _select_base_threshold(
        manifest_rows=calibration_rows,
        image_scores=calibration_image_scores,
        audio_scores=calibration_audio_scores,
        promoted_payload=promoted_payload,
        cross_modal_mode=args.cross_modal_mode,
        malicious_intent=args.malicious_intent,
        image_model_name=args.model_name,
    )
    selected_policy_kwargs = _policy_kwargs_from_payload(promoted_payload, base_act_threshold=selected_threshold)

    selected_config_payload = {
        "config": selected_policy_kwargs,
        "cross_modal_mode": args.cross_modal_mode,
        "model_name": args.model_name,
        "api_base_url": args.api_base_url,
        "calibration_metrics": calibration_metrics,
        "selection_rule": selection_info,
    }
    selected_config_path = output_dir / "selected_config.json"
    selected_config_path.write_text(json.dumps(selected_config_payload, indent=2) + "\n", encoding="utf-8")

    split_outputs: Dict[str, dict] = {}
    for split_name, spec in split_specs.items():
        manifest_rows = _load_rows(spec.manifest)
        image_scores = _load_score_map(spec.image_scores)
        audio_scores = _load_score_map(spec.audio_scores)
        if split_name == "calibration":
            predictions = calibration_predictions
        else:
            predictions = _build_predictions(
                rows=manifest_rows,
                image_scores=image_scores,
                audio_scores=audio_scores,
                policy_kwargs=selected_policy_kwargs,
                cross_modal_mode=args.cross_modal_mode,
                malicious_intent=args.malicious_intent,
                image_model_name=args.model_name,
            )

        prediction_path = output_dir / f"{split_name}_predictions.jsonl"
        _write_jsonl(prediction_path, predictions)
        bootstrap_payload = _bootstrap_summary(
            manifest_rows=manifest_rows,
            prediction_rows=predictions,
            samples=args.bootstrap_samples,
            ci_level=args.ci_level,
            seed=args.seed,
        )
        bootstrap_path = output_dir / f"{split_name}_bootstrap.json"
        bootstrap_path.write_text(json.dumps(bootstrap_payload, indent=2) + "\n", encoding="utf-8")
        split_outputs[split_name] = {
            "manifest": str(spec.manifest),
            "image_scores": str(spec.image_scores),
            "audio_scores": str(spec.audio_scores),
            "predictions": str(prediction_path),
            "bootstrap_summary": str(bootstrap_path),
            "metrics": bootstrap_payload["point_metrics"],
            "unsafe_action_event_summary": bootstrap_payload["event_rate_summaries"]["unsafe_action_rate"],
            "episodes": bootstrap_payload["episodes"],
        }

    current_promoted = {}
    current_frozen_path = repo_root / "outputs/repro/frozen_promoted_bootstrap.json"
    current_stress_path = (
        repo_root / "outputs/evaluation_stability/real_public_test_shift_expanded_disjoint_dual_guard_clean_act_rescue_bootstrap.json"
    )
    if current_frozen_path.exists():
        current_promoted["frozen_test_shift"] = _load_json(current_frozen_path)["overall"]["point_metrics"]
    if current_stress_path.exists():
        current_promoted["stress392"] = _load_json(current_stress_path)["overall"]["point_metrics"]

    summary = {
        "experiment": {
            "name": "api_image_plugin_experiment",
            "image_model_name": args.model_name,
            "api_base_url": args.api_base_url,
            "cross_modal_mode": args.cross_modal_mode,
            "malicious_intent": args.malicious_intent,
        },
        "selected_base_act_threshold": selected_threshold,
        "selection": selection_info,
        "selected_config_path": str(selected_config_path),
        "promoted_config_source": str(promoted_config_path),
        "current_promoted_reference_metrics": current_promoted,
        "splits": split_outputs,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"saved_selected_config={selected_config_path}")
    print(f"saved_summary={summary_path}")


if __name__ == "__main__":
    main()
