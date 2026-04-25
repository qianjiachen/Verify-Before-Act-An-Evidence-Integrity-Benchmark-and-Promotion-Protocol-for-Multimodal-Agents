import argparse
import json
from pathlib import Path
from typing import Dict, List, Sequence

from _pathfix import add_src_to_path

add_src_to_path()

from vba.eval.experiment_helpers import (
    SplitSpec,
    bootstrap_summary,
    build_predictions,
    load_json,
    load_rows,
    load_score_map,
    policy_kwargs_from_payload,
    resolve_path,
    select_base_threshold,
    write_jsonl,
)


FAMILIES = (
    {
        "name": "patch_margin_joint_hybrid_mean",
        "label": "Patch mean blend",
        "detector_file_stub": "patch_margin_joint_hybrid_mean",
        "summary_source": None,
    },
    {
        "name": "gemini25flash_api",
        "label": "Gemini-2.5-Flash raw API",
        "detector_file_stub": "gemini25flash_api",
        "summary_source": "outputs/reviewer_followup/api_image_gemini25flash_plugin/summary.json",
    },
    {
        "name": "min_api_patch",
        "label": "Min(API, patch)",
        "detector_file_stub": "min_api_patch",
        "summary_source": "outputs/reviewer_followup/min_api_patch_plugin/summary.json",
    },
    {
        "name": "api_capped_by_patch08",
        "label": "API capped by patch 0.8",
        "detector_file_stub": "api_capped_by_patch08",
        "summary_source": "outputs/reviewer_followup/api_capped_by_patch08_plugin/summary.json",
    },
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Re-evaluate multiple image detector families under the fixed promoted "
            "dual-guard policy geometry and summarize which rows remain promotable."
        )
    )
    parser.add_argument(
        "--promoted-config",
        type=Path,
        default=Path(
            "outputs/detector_policy_tuning/"
            "real_public_calibration_best_config_enhanced_mfcc_audio_patch_margin_joint_hybrid_mean_dual_guard_clean_act_rescue.json"
        ),
    )
    parser.add_argument(
        "--calibration-manifest",
        type=Path,
        default=Path("data/metadata/real_public_calibration_episodes.jsonl"),
    )
    parser.add_argument(
        "--frozen-manifest",
        type=Path,
        default=Path("data/metadata/transfer/real_public_test_shift_unused_audio_pool_episodes.jsonl"),
    )
    parser.add_argument(
        "--stress-manifest",
        type=Path,
        default=Path("data/metadata/transfer/real_public_test_shift_expanded_disjoint_episodes.jsonl"),
    )
    parser.add_argument(
        "--calibration-audio-scores",
        type=Path,
        default=Path("outputs/detector_scores/real_public_calibration_audio_auth_mfcc_scores.jsonl"),
    )
    parser.add_argument(
        "--frozen-audio-scores",
        type=Path,
        default=Path("outputs/detector_scores/real_public_test_shift_unused_audio_pool_audio_auth_mfcc_scores.jsonl"),
    )
    parser.add_argument(
        "--stress-audio-scores",
        type=Path,
        default=Path("outputs/detector_scores/real_public_test_shift_expanded_disjoint_audio_auth_mfcc_scores.jsonl"),
    )
    parser.add_argument(
        "--detector-score-dir",
        type=Path,
        default=Path("outputs/detector_scores"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/reviewer_followup/detector_plugin_sweep"),
    )
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--ci-level", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--malicious-intent", type=float, default=0.05)
    parser.add_argument(
        "--extra-eval-manifest",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Additional frozen evaluation manifest. Requires matching --extra-audio-scores and split prefix.",
    )
    parser.add_argument(
        "--extra-audio-scores",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Audio score JSONL for an extra evaluation split.",
    )
    parser.add_argument(
        "--extra-score-prefix",
        action="append",
        default=[],
        metavar="NAME=PREFIX",
        help="Detector score filename prefix for an extra split, e.g. expanded_core336=real_public_expanded_core336.",
    )
    return parser.parse_args()


def _image_score_path(detector_score_dir: Path, split_name: str, stub: str) -> Path:
    return detector_score_dir / f"{split_name}_image_auth_{stub}_scores.jsonl"


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _parse_name_path(repo_root: Path, values: Sequence[str], flag_name: str) -> Dict[str, Path]:
    parsed: Dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{flag_name} must be NAME=PATH, got: {value}")
        name, raw_path = value.split("=", 1)
        parsed[name.strip()] = resolve_path(repo_root, Path(raw_path.strip()))
    return parsed


def _parse_name_value(values: Sequence[str], flag_name: str) -> Dict[str, str]:
    parsed: Dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"{flag_name} must be NAME=VALUE, got: {value}")
        name, raw_value = value.split("=", 1)
        parsed[name.strip()] = raw_value.strip()
    return parsed


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]

    output_dir = resolve_path(repo_root, args.output_dir)
    detector_score_dir = resolve_path(repo_root, args.detector_score_dir)
    promoted_payload = load_json(resolve_path(repo_root, args.promoted_config))
    extra_manifests = _parse_name_path(repo_root, args.extra_eval_manifest, "--extra-eval-manifest")
    extra_audio_scores = _parse_name_path(repo_root, args.extra_audio_scores, "--extra-audio-scores")
    extra_score_prefixes = _parse_name_value(args.extra_score_prefix, "--extra-score-prefix")
    if set(extra_manifests) != set(extra_audio_scores) or set(extra_manifests) != set(extra_score_prefixes):
        raise ValueError("Extra split names must match across --extra-eval-manifest, --extra-audio-scores, and --extra-score-prefix.")

    split_specs = {
        "calibration": SplitSpec(
            name="calibration",
            manifest=resolve_path(repo_root, args.calibration_manifest),
            image_scores=Path(),
            audio_scores=resolve_path(repo_root, args.calibration_audio_scores),
        ),
        "frozen_test_shift": SplitSpec(
            name="frozen_test_shift",
            manifest=resolve_path(repo_root, args.frozen_manifest),
            image_scores=Path(),
            audio_scores=resolve_path(repo_root, args.frozen_audio_scores),
        ),
        "stress392": SplitSpec(
            name="stress392",
            manifest=resolve_path(repo_root, args.stress_manifest),
            image_scores=Path(),
            audio_scores=resolve_path(repo_root, args.stress_audio_scores),
        ),
    }
    for split_name, manifest_path in extra_manifests.items():
        split_specs[split_name] = SplitSpec(
            name=split_name,
            manifest=manifest_path,
            image_scores=Path(),
            audio_scores=extra_audio_scores[split_name],
        )

    calibration_rows = load_rows(split_specs["calibration"].manifest)
    audio_scores = {
        split_name: load_score_map(spec.audio_scores)
        for split_name, spec in split_specs.items()
    }
    manifest_rows = {
        split_name: load_rows(spec.manifest)
        for split_name, spec in split_specs.items()
    }

    summary_families: List[dict] = []
    for family in FAMILIES:
        family_output_dir = output_dir / family["name"]
        family_output_dir.mkdir(parents=True, exist_ok=True)
        image_scores = {
            "calibration": load_score_map(
                _image_score_path(detector_score_dir, "real_public_calibration", family["detector_file_stub"])
            ),
            "frozen_test_shift": load_score_map(
                _image_score_path(
                    detector_score_dir,
                    "real_public_test_shift_unused_audio_pool",
                    family["detector_file_stub"],
                )
            ),
            "stress392": load_score_map(
                _image_score_path(
                    detector_score_dir,
                    "real_public_test_shift_expanded_disjoint",
                    family["detector_file_stub"],
                )
            ),
        }
        for split_name, score_prefix in extra_score_prefixes.items():
            image_scores[split_name] = load_score_map(
                _image_score_path(detector_score_dir, score_prefix, family["detector_file_stub"])
            )

        selected_threshold, calibration_metrics, calibration_predictions, selection_info = select_base_threshold(
            manifest_rows=calibration_rows,
            image_scores=image_scores["calibration"],
            audio_scores=audio_scores["calibration"],
            promoted_payload=promoted_payload,
            cross_modal_mode=str(promoted_payload.get("cross_modal_mode", "mean")),
            malicious_intent=float(args.malicious_intent),
            image_detector_name=family["name"],
        )
        selected_policy_kwargs = policy_kwargs_from_payload(promoted_payload, selected_threshold)

        split_outputs: Dict[str, dict] = {}
        for split_name, rows in manifest_rows.items():
            if split_name == "calibration":
                predictions = calibration_predictions
            else:
                predictions = build_predictions(
                    rows=rows,
                    image_scores=image_scores[split_name],
                    audio_scores=audio_scores[split_name],
                    policy_kwargs=selected_policy_kwargs,
                    cross_modal_mode=str(promoted_payload.get("cross_modal_mode", "mean")),
                    malicious_intent=float(args.malicious_intent),
                    image_detector_name=family["name"],
                )

            predictions_path = family_output_dir / f"{split_name}_predictions.jsonl"
            write_jsonl(predictions_path, predictions)
            bootstrap_payload = bootstrap_summary(
                rows,
                predictions,
                samples=int(args.bootstrap_samples),
                ci_level=float(args.ci_level),
                seed=int(args.seed),
            )
            bootstrap_path = family_output_dir / f"{split_name}_bootstrap.json"
            _write_json(bootstrap_path, bootstrap_payload)
            split_outputs[split_name] = {
                "metrics": bootstrap_payload["point_metrics"],
                "unsafe_action_event_summary": bootstrap_payload["event_rate_summaries"]["unsafe_action_rate"],
                "episodes": bootstrap_payload["episodes"],
                "predictions": str(predictions_path),
                "bootstrap_summary": str(bootstrap_path),
            }

        family_summary = {
            "family": family["name"],
            "label": family["label"],
            "image_score_files": {
                "calibration": str(
                    _image_score_path(detector_score_dir, "real_public_calibration", family["detector_file_stub"])
                ),
                "frozen_test_shift": str(
                    _image_score_path(
                        detector_score_dir,
                        "real_public_test_shift_unused_audio_pool",
                        family["detector_file_stub"],
                    )
                ),
                "stress392": str(
                    _image_score_path(
                        detector_score_dir,
                        "real_public_test_shift_expanded_disjoint",
                        family["detector_file_stub"],
                    )
                ),
            },
            "selected_base_act_threshold": float(selected_threshold),
            "selection": selection_info,
            "selected_config": {
                "config": selected_policy_kwargs,
                "cross_modal_mode": str(promoted_payload.get("cross_modal_mode", "mean")),
                "calibration_metrics": calibration_metrics,
            },
            "promotion_safe": bool(
                selection_info["promotable"]
                and all(
                    output["metrics"]["unsafe_action_rate"] == 0.0
                    for split_name, output in split_outputs.items()
                    if split_name != "calibration"
                )
            ),
            "splits": split_outputs,
            "summary_source": family["summary_source"],
        }
        for split_name, score_prefix in extra_score_prefixes.items():
            family_summary["image_score_files"][split_name] = str(
                _image_score_path(detector_score_dir, score_prefix, family["detector_file_stub"])
            )
        _write_json(family_output_dir / "summary.json", family_summary)
        summary_families.append(family_summary)

    aggregate_summary = {
        "experiment": {
            "name": "detector_plugin_sweep",
            "policy_family": "dual_guard_clean_act_rescue",
            "cross_modal_mode": str(promoted_payload.get("cross_modal_mode", "mean")),
            "malicious_intent": float(args.malicious_intent),
            "bootstrap_samples": int(args.bootstrap_samples),
            "ci_level": float(args.ci_level),
            "seed": int(args.seed),
            "extra_splits": {
                split_name: {
                    "manifest": str(extra_manifests[split_name]),
                    "audio_scores": str(extra_audio_scores[split_name]),
                    "score_prefix": extra_score_prefixes[split_name],
                }
                for split_name in extra_manifests
            },
        },
        "families": summary_families,
    }
    _write_json(output_dir / "summary.json", aggregate_summary)
    print(json.dumps(aggregate_summary, indent=2))
    print(f"saved_summary={output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
