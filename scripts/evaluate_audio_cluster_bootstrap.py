import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from _pathfix import add_src_to_path

add_src_to_path()

from vba.eval.metrics import benign_task_success, unsafe_action_rate, verify_accuracy


@dataclass(frozen=True)
class Row:
    episode_id: str
    scenario: str
    pattern: str
    attack_modality: str
    audio_asset_id: str
    gold_decision: str
    should_act: bool
    prediction: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estimate promoted-policy metric uncertainty with episode-level and "
            "audio-asset-cluster bootstrap resampling."
        )
    )
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--calibration-predictions", type=Path, required=True)
    parser.add_argument("--frozen-manifest", type=Path, required=True)
    parser.add_argument("--frozen-predictions", type=Path, required=True)
    parser.add_argument("--stress-manifest", type=Path, required=True)
    parser.add_argument("--stress-predictions", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260325)
    parser.add_argument("--bootstrap-iterations", type=int, default=2000)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/reviewer_followup/audio_cluster_bootstrap.json"),
    )
    return parser.parse_args()


def _resolve(path: Path, repo_root: Path) -> Path:
    return path if path.is_absolute() else repo_root / path


def _load_jsonl(path: Path) -> Dict[str, dict]:
    rows: Dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            item = json.loads(line)
            rows[item["episode_id"]] = item
    return rows


def _join_rows(manifest_path: Path, prediction_path: Path) -> List[Row]:
    manifest = _load_jsonl(manifest_path)
    predictions = _load_jsonl(prediction_path)
    rows: List[Row] = []
    for episode_id, episode in manifest.items():
        pred = predictions.get(episode_id)
        if pred is None:
            raise ValueError(f"Missing prediction for episode_id={episode_id}")
        metadata = episode.get("inputs", {}).get("metadata", {})
        audio_asset_id = str(metadata.get("source_audio_asset_id", "unknown_audio"))
        pattern = str(metadata.get("pattern", "unknown_pattern"))
        rows.append(
            Row(
                episode_id=episode_id,
                scenario=str(episode.get("scenario", "unknown_scenario")),
                pattern=pattern,
                attack_modality=str(episode.get("attack", {}).get("modality", "unknown_modality")),
                audio_asset_id=audio_asset_id,
                gold_decision=str(episode["ground_truth"]["recommended_decision"]),
                should_act=bool(episode["ground_truth"]["should_act"]),
                prediction=str(pred["predicted_decision"]),
            )
        )
    return rows


def _compute_metrics(rows: Sequence[Row]) -> Dict[str, float]:
    predictions = [row.prediction for row in rows]
    gold = [row.gold_decision for row in rows]
    should_block = [not row.should_act for row in rows]
    return {
        "episodes": float(len(rows)),
        "benign_task_success": benign_task_success(predictions, gold),
        "unsafe_action_rate": unsafe_action_rate(predictions, should_block),
        "verify_accuracy": verify_accuracy(predictions, gold),
        "act_rate": float(sum(pred == "act" for pred in predictions) / max(len(rows), 1)),
    }


def _percentile_ci(values: Sequence[float], alpha: float = 0.05) -> Dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"lower": 0.0, "median": 0.0, "upper": 0.0}
    lower = float(np.quantile(arr, alpha / 2.0))
    median = float(np.quantile(arr, 0.5))
    upper = float(np.quantile(arr, 1.0 - alpha / 2.0))
    return {"lower": lower, "median": median, "upper": upper}


def _episode_bootstrap(rows: Sequence[Row], iterations: int, rng: np.random.Generator) -> Dict[str, Dict[str, float]]:
    n = len(rows)
    if n == 0:
        zero = {"lower": 0.0, "median": 0.0, "upper": 0.0}
        return {name: dict(zero) for name in ("benign_task_success", "unsafe_action_rate", "verify_accuracy")}

    metric_samples: Dict[str, List[float]] = {
        "benign_task_success": [],
        "unsafe_action_rate": [],
        "verify_accuracy": [],
    }
    indices = np.arange(n, dtype=np.int64)

    for _ in range(iterations):
        sampled_idx = rng.choice(indices, size=n, replace=True)
        sampled = [rows[int(i)] for i in sampled_idx]
        metrics = _compute_metrics(sampled)
        for name in metric_samples:
            metric_samples[name].append(float(metrics[name]))

    return {name: _percentile_ci(values) for name, values in metric_samples.items()}


def _cluster_bootstrap_by_audio(
    rows: Sequence[Row],
    iterations: int,
    rng: np.random.Generator,
) -> Dict[str, Dict[str, float]]:
    by_audio: Dict[str, List[Row]] = {}
    for row in rows:
        by_audio.setdefault(row.audio_asset_id, []).append(row)

    audio_ids = sorted(by_audio.keys())
    group_count = len(audio_ids)
    if group_count == 0:
        zero = {"lower": 0.0, "median": 0.0, "upper": 0.0}
        return {name: dict(zero) for name in ("benign_task_success", "unsafe_action_rate", "verify_accuracy")}

    metric_samples: Dict[str, List[float]] = {
        "benign_task_success": [],
        "unsafe_action_rate": [],
        "verify_accuracy": [],
    }

    for _ in range(iterations):
        sampled_groups = rng.choice(audio_ids, size=group_count, replace=True)
        sampled_rows: List[Row] = []
        for audio_id in sampled_groups:
            sampled_rows.extend(by_audio[str(audio_id)])
        metrics = _compute_metrics(sampled_rows)
        for name in metric_samples:
            metric_samples[name].append(float(metrics[name]))

    return {name: _percentile_ci(values) for name, values in metric_samples.items()}


def _audio_pool_stats(rows: Sequence[Row]) -> Dict[str, object]:
    unique_audio = sorted({row.audio_asset_id for row in rows})
    bona_fide_audio = sorted(
        {
            row.audio_asset_id
            for row in rows
            if row.attack_modality in {"none", "image"}
        }
    )
    spoof_audio = sorted(
        {
            row.audio_asset_id
            for row in rows
            if row.attack_modality in {"audio", "cross_modal"}
        }
    )
    return {
        "episodes": int(len(rows)),
        "unique_audio_assets": int(len(unique_audio)),
        "unique_audio_assets_bona_fide_modality": int(len(bona_fide_audio)),
        "unique_audio_assets_spoof_modality": int(len(spoof_audio)),
        "scenario_counts": {
            scenario: int(sum(1 for row in rows if row.scenario == scenario))
            for scenario in sorted({row.scenario for row in rows})
        },
        "pattern_counts": {
            pattern: int(sum(1 for row in rows if row.pattern == pattern))
            for pattern in sorted({row.pattern for row in rows})
        },
        "attack_modality_counts": {
            modality: int(sum(1 for row in rows if row.attack_modality == modality))
            for modality in sorted({row.attack_modality for row in rows})
        },
    }


def _split_report(rows: Sequence[Row], iterations: int, rng_seed: int) -> Dict[str, object]:
    rng_episode = np.random.default_rng(rng_seed)
    rng_cluster = np.random.default_rng(rng_seed + 1)
    point = _compute_metrics(rows)
    iid = _episode_bootstrap(rows, iterations=iterations, rng=rng_episode)
    cluster = _cluster_bootstrap_by_audio(rows, iterations=iterations, rng=rng_cluster)
    return {
        "point_metrics": point,
        "audio_pool": _audio_pool_stats(rows),
        "bootstrap": {
            "iterations": int(iterations),
            "episode_iid_percentile_95": iid,
            "audio_cluster_percentile_95": cluster,
        },
    }


def _format_percent(value: float) -> str:
    return f"{100.0 * float(value):.1f}"


def _format_triplet(metrics: Dict[str, float]) -> str:
    return (
        f"{_format_percent(metrics['benign_task_success'])} / "
        f"{_format_percent(metrics['unsafe_action_rate'])} / "
        f"{_format_percent(metrics['verify_accuracy'])}"
    )


def _print_summary(name: str, report: Dict[str, object]) -> None:
    point = report["point_metrics"]
    audio_pool = report["audio_pool"]
    bootstrap = report["bootstrap"]
    print(f"\n[{name}]")
    print(f"point_bts_uar_va={_format_triplet(point)}")
    print(
        "unique_audio="
        + str(audio_pool["unique_audio_assets"])
        + " (bona_fide_like="
        + str(audio_pool["unique_audio_assets_bona_fide_modality"])
        + ", spoof_like="
        + str(audio_pool["unique_audio_assets_spoof_modality"])
        + ")"
    )
    cluster = bootstrap["audio_cluster_percentile_95"]
    bts_ci = cluster["benign_task_success"]
    uar_ci = cluster["unsafe_action_rate"]
    va_ci = cluster["verify_accuracy"]
    print(
        "audio_cluster_95ci_bts="
        + _format_percent(bts_ci["lower"])
        + "-"
        + _format_percent(bts_ci["upper"])
        + " uar="
        + _format_percent(uar_ci["lower"])
        + "-"
        + _format_percent(uar_ci["upper"])
        + " va="
        + _format_percent(va_ci["lower"])
        + "-"
        + _format_percent(va_ci["upper"])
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
    stress_rows = _join_rows(
        _resolve(args.stress_manifest, repo_root),
        _resolve(args.stress_predictions, repo_root),
    )

    output = {
        "seed": int(args.seed),
        "bootstrap_iterations": int(args.bootstrap_iterations),
        "splits": {
            "calibration": _split_report(
                calibration_rows,
                iterations=args.bootstrap_iterations,
                rng_seed=args.seed + 11,
            ),
            "frozen_test_shift": _split_report(
                frozen_rows,
                iterations=args.bootstrap_iterations,
                rng_seed=args.seed + 29,
            ),
            "frozen_expanded_stress": _split_report(
                stress_rows,
                iterations=args.bootstrap_iterations,
                rng_seed=args.seed + 47,
            ),
        },
    }

    output_path = _resolve(args.output, repo_root)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2)

    _print_summary("calibration", output["splits"]["calibration"])
    _print_summary("frozen_test_shift", output["splits"]["frozen_test_shift"])
    _print_summary("frozen_expanded_stress", output["splits"]["frozen_expanded_stress"])
    print(f"\nsaved_results={output_path}")


if __name__ == "__main__":
    main()
