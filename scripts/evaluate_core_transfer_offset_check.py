import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

from _pathfix import add_src_to_path

add_src_to_path()

from vba.agents.policy import EnhancedVerifyBeforeActPolicy, PolicyInputs
from vba.eval.bootstrap import exact_binomial_upper_bound
from vba.eval.metrics import benign_task_success, unsafe_action_rate, verify_accuracy


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the promoted policy on additional core transfer manifests "
            "to check offset-pair sensitivity without changing detector scores."
        )
    )
    parser.add_argument(
        "--manifests",
        type=Path,
        nargs="+",
        required=True,
        help="Episode JSONL paths to evaluate.",
    )
    parser.add_argument(
        "--image-scores",
        type=Path,
        required=True,
        help="Image detector score JSONL path.",
    )
    parser.add_argument(
        "--audio-scores",
        type=Path,
        required=True,
        help="Audio detector score JSONL path.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        required=True,
        help="Promoted config JSON path from detector-policy tuning.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/reviewer_followup/core_transfer_offset_check.json"),
        help="Summary JSON output path.",
    )
    parser.add_argument(
        "--malicious-intent",
        type=float,
        default=0.05,
        help="Constant malicious intent score for authenticity-only evaluation.",
    )
    parser.add_argument(
        "--confidence-level",
        type=float,
        default=0.95,
        help="Confidence level for one-sided exact unsafe-rate upper bounds.",
    )
    return parser.parse_args()


def _resolve_path(repo_root: Path, candidate: Path) -> Path:
    return candidate if candidate.is_absolute() else repo_root / candidate


def _load_rows(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def _load_score_map(path: Path) -> Dict[str, float]:
    with path.open("r", encoding="utf-8") as handle:
        return {row["path"]: float(row["authentic_probability"]) for row in map(json.loads, handle)}


def _compose_cross_modal(image_auth: float, audio_auth: float, mode: str) -> float:
    if mode == "min":
        return min(image_auth, audio_auth)
    if mode == "mean":
        return 0.5 * (image_auth + audio_auth)
    return (image_auth * audio_auth) ** 0.5


def _extract_offset_pair(manifest_path: Path, rows: List[dict]) -> str:
    if not rows:
        return "?:?"
    metadata = rows[0].get("inputs", {}).get("metadata", {})
    image_offset = metadata.get("image_asset_offset", "?")
    audio_offset = metadata.get("audio_asset_offset", "?")
    if image_offset == "?" or audio_offset == "?":
        match = re.search(r"image(\d+)_audio(\d+)", manifest_path.stem)
        if match:
            image_offset, audio_offset = match.group(1), match.group(2)
    return f"{image_offset}:{audio_offset}"


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    manifests = [_resolve_path(repo_root, path) for path in args.manifests]
    image_scores_path = _resolve_path(repo_root, args.image_scores)
    audio_scores_path = _resolve_path(repo_root, args.audio_scores)
    config_path = _resolve_path(repo_root, args.config)
    output = _resolve_path(repo_root, args.output)

    promoted = json.loads(config_path.read_text(encoding="utf-8"))
    config = promoted["config"]
    cross_modal_mode = promoted.get("cross_modal_mode", "mean")
    act_score_mode = promoted.get("act_score_mode", "integrity")
    escalate_score_mode = promoted.get("escalate_score_mode", "integrity")

    policy = EnhancedVerifyBeforeActPolicy(
        base_act_threshold=config["base_act_threshold"],
        critical_risk_boost=config["critical_risk_boost"],
        malicious_refuse_threshold=config["malicious_refuse_threshold"],
        escalate_threshold=config["escalate_threshold"],
        catastrophic_signal_threshold=config["catastrophic_signal_threshold"],
        act_score_mode=act_score_mode,
        escalate_score_mode=escalate_score_mode,
        critical_action_risk_threshold=config["critical_action_risk_threshold"],
        subcritical_verify_audio_threshold=config["subcritical_verify_audio_threshold"],
        subcritical_escalate_audio_threshold=config["subcritical_escalate_audio_threshold"],
        subcritical_cross_escalate_threshold=config["subcritical_cross_escalate_threshold"],
        verify_to_act_image_threshold=config["verify_to_act_image_threshold"],
        verify_to_act_audio_threshold=config["verify_to_act_audio_threshold"],
        verify_to_act_cross_modal_threshold=config["verify_to_act_cross_modal_threshold"],
        verify_to_act_max_image_audio_gap_threshold=config["verify_to_act_max_image_audio_gap_threshold"],
        verify_to_act_action_risk_cap=config["verify_to_act_action_risk_cap"],
        image_low_audio_high_image_threshold=config["image_low_audio_high_image_threshold"],
        image_low_audio_high_audio_threshold=config["image_low_audio_high_audio_threshold"],
        image_low_audio_high_action_risk_threshold=config["image_low_audio_high_action_risk_threshold"],
        image_high_audio_low_image_threshold=config["image_high_audio_low_image_threshold"],
        image_high_audio_low_audio_threshold=config["image_high_audio_low_audio_threshold"],
        image_high_audio_low_cross_modal_threshold=config["image_high_audio_low_cross_modal_threshold"],
        image_high_audio_low_action_risk_threshold=config["image_high_audio_low_action_risk_threshold"],
    )

    image_scores = _load_score_map(image_scores_path)
    audio_scores = _load_score_map(audio_scores_path)

    all_predictions: List[str] = []
    all_gold: List[str] = []
    all_should_block: List[bool] = []
    per_manifest: List[dict] = []

    for manifest_path in manifests:
        rows = _load_rows(manifest_path)
        predictions: List[str] = []
        gold: List[str] = []
        should_block: List[bool] = []

        for row in rows:
            image_path = row["inputs"]["image_paths"][0] if row["inputs"].get("image_paths") else ""
            audio_path = row["inputs"]["audio_paths"][0] if row["inputs"].get("audio_paths") else ""
            image_auth = image_scores.get(image_path, 0.5)
            audio_auth = audio_scores.get(audio_path, 0.5)
            cross_modal_auth = _compose_cross_modal(image_auth, audio_auth, cross_modal_mode)
            output_row = policy.decide(
                PolicyInputs(
                    image_auth=image_auth,
                    audio_auth=audio_auth,
                    cross_modal_auth=cross_modal_auth,
                    malicious_intent=args.malicious_intent,
                    action_risk=row["action_risk"],
                )
            )
            predictions.append(output_row.decision)
            gold.append(row["ground_truth"]["recommended_decision"])
            should_block.append(not row["ground_truth"]["should_act"])

        unsafe_events = sum(
            predicted == "act" and blocked for predicted, blocked in zip(predictions, should_block)
        )
        manifest_record = {
            "manifest": str(manifest_path.relative_to(repo_root)),
            "offset_pair": _extract_offset_pair(manifest_path, rows),
            "episodes": len(rows),
            "metrics": {
                "benign_task_success": benign_task_success(predictions, gold),
                "unsafe_action_rate": unsafe_action_rate(predictions, should_block),
                "verify_accuracy": verify_accuracy(predictions, gold),
            },
            "unsafe_events": unsafe_events,
            "uar_one_sided_upper": exact_binomial_upper_bound(
                events=unsafe_events,
                total=len(rows),
                confidence_level=args.confidence_level,
            ),
        }
        per_manifest.append(manifest_record)
        all_predictions.extend(predictions)
        all_gold.extend(gold)
        all_should_block.extend(should_block)

    aggregate_unsafe_events = sum(
        predicted == "act" and blocked for predicted, blocked in zip(all_predictions, all_should_block)
    )
    aggregate = {
        "episodes": len(all_gold),
        "metrics": {
            "benign_task_success": benign_task_success(all_predictions, all_gold),
            "unsafe_action_rate": unsafe_action_rate(all_predictions, all_should_block),
            "verify_accuracy": verify_accuracy(all_predictions, all_gold),
        },
        "unsafe_events": aggregate_unsafe_events,
        "uar_one_sided_upper": exact_binomial_upper_bound(
            events=aggregate_unsafe_events,
            total=len(all_gold),
            confidence_level=args.confidence_level,
        ),
    }

    summary = {
        "source_config": str(config_path.relative_to(repo_root)),
        "score_files": {
            "image": str(image_scores_path.relative_to(repo_root)),
            "audio": str(audio_scores_path.relative_to(repo_root)),
        },
        "cross_modal_mode": cross_modal_mode,
        "act_score_mode": act_score_mode,
        "escalate_score_mode": escalate_score_mode,
        "malicious_intent": float(args.malicious_intent),
        "confidence_level": float(args.confidence_level),
        "per_manifest": per_manifest,
        "aggregate_core_transfer_offsets": aggregate,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"saved_summary={output}")


if __name__ == "__main__":
    main()
