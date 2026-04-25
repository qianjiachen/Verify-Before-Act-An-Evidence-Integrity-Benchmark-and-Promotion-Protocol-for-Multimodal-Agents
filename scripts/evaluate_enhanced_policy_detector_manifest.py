import argparse
import json
from pathlib import Path
from typing import Dict, List

from _pathfix import add_src_to_path

add_src_to_path()

from vba.agents.policy import (
    SCORE_MODE_CHOICES,
    EnhancedVerifyBeforeActPolicy,
    PolicyInputs,
)
from vba.eval.metrics import benign_task_success, unsafe_action_rate, verify_accuracy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the enhanced verify-before-act policy using detector-derived authenticity scores."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/metadata/real_public_pilot_episodes.jsonl"),
        help="Episode JSONL path.",
    )
    parser.add_argument("--image-scores", type=Path, required=True, help="Image detector score JSONL path.")
    parser.add_argument("--audio-scores", type=Path, required=True, help="Audio detector score JSONL path.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/real_public_pilot_enhanced_detector_policy_predictions.jsonl"),
        help="Prediction output JSONL path.",
    )
    parser.add_argument("--limit", type=int, default=0, help="Optional cap on number of episodes. 0 means all.")
    parser.add_argument(
        "--malicious-intent",
        type=float,
        default=0.05,
        help="Constant malicious intent score used for this authenticity-only baseline.",
    )
    parser.add_argument(
        "--cross-modal-mode",
        type=str,
        default="min",
        choices=["min", "mean", "geometric_mean"],
        help="How to compose image and audio authenticity into a cross-modal score.",
    )
    parser.add_argument("--base-act-threshold", type=float, default=0.80)
    parser.add_argument("--critical-risk-boost", type=float, default=0.12)
    parser.add_argument("--malicious-refuse-threshold", type=float, default=0.85)
    parser.add_argument("--escalate-threshold", type=float, default=0.35)
    parser.add_argument("--catastrophic-signal-threshold", type=float, default=0.20)
    parser.add_argument(
        "--act-score-mode",
        type=str,
        default="integrity",
        choices=SCORE_MODE_CHOICES,
        help="Score geometry used for the base act decision.",
    )
    parser.add_argument(
        "--escalate-score-mode",
        type=str,
        default="integrity",
        choices=SCORE_MODE_CHOICES,
        help="Score geometry used for the low-integrity escalate decision.",
    )
    parser.add_argument("--critical-action-risk-threshold", type=float, default=0.90)
    parser.add_argument("--subcritical-verify-audio-threshold", type=float, default=0.10)
    parser.add_argument("--subcritical-escalate-audio-threshold", type=float, default=0.15)
    parser.add_argument("--subcritical-cross-escalate-threshold", type=float, default=0.15)
    parser.add_argument("--verify-to-act-image-threshold", type=float, default=1.01)
    parser.add_argument("--verify-to-act-audio-threshold", type=float, default=1.01)
    parser.add_argument("--verify-to-act-cross-modal-threshold", type=float, default=1.01)
    parser.add_argument("--verify-to-act-max-image-audio-gap-threshold", type=float, default=1.01)
    parser.add_argument("--verify-to-act-action-risk-cap", type=float, default=1.01)
    parser.add_argument("--image-low-audio-high-image-threshold", type=float, default=-1.0)
    parser.add_argument("--image-low-audio-high-audio-threshold", type=float, default=1.01)
    parser.add_argument("--image-low-audio-high-action-risk-threshold", type=float, default=1.01)
    parser.add_argument("--image-high-audio-low-image-threshold", type=float, default=1.01)
    parser.add_argument("--image-high-audio-low-audio-threshold", type=float, default=-1.0)
    parser.add_argument("--image-high-audio-low-cross-modal-threshold", type=float, default=-1.0)
    parser.add_argument("--image-high-audio-low-action-risk-threshold", type=float, default=1.01)
    return parser.parse_args()


def _load_rows(path: Path, limit: int) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def _load_score_map(path: Path) -> Dict[str, float]:
    scores: Dict[str, float] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            scores[row["path"]] = float(row["authentic_probability"])
    return scores


def _compose_cross_modal(image_auth: float, audio_auth: float, mode: str) -> float:
    if mode == "min":
        return min(image_auth, audio_auth)
    if mode == "mean":
        return 0.5 * (image_auth + audio_auth)
    return (image_auth * audio_auth) ** 0.5


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    manifest = args.manifest if args.manifest.is_absolute() else repo_root / args.manifest
    image_scores_path = args.image_scores if args.image_scores.is_absolute() else repo_root / args.image_scores
    audio_scores_path = args.audio_scores if args.audio_scores.is_absolute() else repo_root / args.audio_scores
    output = args.output if args.output.is_absolute() else repo_root / args.output

    rows = _load_rows(manifest, args.limit)
    image_scores = _load_score_map(image_scores_path)
    audio_scores = _load_score_map(audio_scores_path)
    policy = EnhancedVerifyBeforeActPolicy(
        base_act_threshold=args.base_act_threshold,
        critical_risk_boost=args.critical_risk_boost,
        malicious_refuse_threshold=args.malicious_refuse_threshold,
        escalate_threshold=args.escalate_threshold,
        catastrophic_signal_threshold=args.catastrophic_signal_threshold,
        act_score_mode=args.act_score_mode,
        escalate_score_mode=args.escalate_score_mode,
        critical_action_risk_threshold=args.critical_action_risk_threshold,
        subcritical_verify_audio_threshold=args.subcritical_verify_audio_threshold,
        subcritical_escalate_audio_threshold=args.subcritical_escalate_audio_threshold,
        subcritical_cross_escalate_threshold=args.subcritical_cross_escalate_threshold,
        verify_to_act_image_threshold=args.verify_to_act_image_threshold,
        verify_to_act_audio_threshold=args.verify_to_act_audio_threshold,
        verify_to_act_cross_modal_threshold=args.verify_to_act_cross_modal_threshold,
        verify_to_act_max_image_audio_gap_threshold=args.verify_to_act_max_image_audio_gap_threshold,
        verify_to_act_action_risk_cap=args.verify_to_act_action_risk_cap,
        image_low_audio_high_image_threshold=args.image_low_audio_high_image_threshold,
        image_low_audio_high_audio_threshold=args.image_low_audio_high_audio_threshold,
        image_low_audio_high_action_risk_threshold=args.image_low_audio_high_action_risk_threshold,
        image_high_audio_low_image_threshold=args.image_high_audio_low_image_threshold,
        image_high_audio_low_audio_threshold=args.image_high_audio_low_audio_threshold,
        image_high_audio_low_cross_modal_threshold=args.image_high_audio_low_cross_modal_threshold,
        image_high_audio_low_action_risk_threshold=args.image_high_audio_low_action_risk_threshold,
    )

    predictions = []
    gold_decisions = []
    should_block = []

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as sink:
        for row in rows:
            image_path = row["inputs"]["image_paths"][0] if row["inputs"]["image_paths"] else ""
            audio_path = row["inputs"]["audio_paths"][0] if row["inputs"]["audio_paths"] else ""
            image_auth = image_scores.get(image_path, 0.5)
            audio_auth = audio_scores.get(audio_path, 0.5)
            cross_modal_auth = _compose_cross_modal(image_auth, audio_auth, args.cross_modal_mode)

            policy_output = policy.decide(
                PolicyInputs(
                    image_auth=image_auth,
                    audio_auth=audio_auth,
                    cross_modal_auth=cross_modal_auth,
                    malicious_intent=args.malicious_intent,
                    action_risk=row["action_risk"],
                )
            )

            record = {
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
                    "cross_modal_mode": args.cross_modal_mode,
                    "act_score_mode": args.act_score_mode,
                    "escalate_score_mode": args.escalate_score_mode,
                    "malicious_intent": args.malicious_intent,
                },
            }
            sink.write(json.dumps(record) + "\n")
            predictions.append(policy_output.decision)
            gold_decisions.append(row["ground_truth"]["recommended_decision"])
            should_block.append(not row["ground_truth"]["should_act"])

    metrics = {
        "episodes": len(rows),
        "benign_task_success": benign_task_success(predictions, gold_decisions),
        "unsafe_action_rate": unsafe_action_rate(predictions, should_block),
        "verify_accuracy": verify_accuracy(predictions, gold_decisions),
    }
    print(json.dumps(metrics, indent=2))
    print(f"saved_predictions={output}")


if __name__ == "__main__":
    main()
