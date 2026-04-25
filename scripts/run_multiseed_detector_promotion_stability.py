import argparse
import json
import random
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import imageio_ffmpeg
import joblib
import librosa
import numpy as np
import soundfile as sf
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from _pathfix import add_src_to_path

add_src_to_path()

from vba.eval.experiment_helpers import (
    bootstrap_summary,
    build_predictions,
    load_json,
    load_rows,
    load_score_map,
    policy_kwargs_from_payload,
    point_metrics,
    resolve_path,
    select_base_threshold,
    write_jsonl,
)
from vba.detectors.image_patch import (
    build_joint_patch_feature_matrix,
    build_patch_embedding_feature_matrix,
    build_patch_margin_feature_matrix,
    extract_patch_feature_vectors,
)
from vba.detectors.image_resnet import ImageResNet18FeatureExtractor, compute_binary_metrics


IMAGE_SCALES = (0.35, 0.65)
IMAGE_POSITIONS = (0.0, 0.5, 1.0)
C_GRID = (0.01, 0.1, 1.0, 10.0)


@dataclass(frozen=True)
class ImageAsset:
    path: str
    label: int
    case_id: str


@dataclass(frozen=True)
class AudioAsset:
    path: str
    label: int
    file_id: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run multi-seed detector retraining followed by calibration-frozen "
            "promotion evaluation under the current dual-guard policy geometry."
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
        "--extra-eval-manifest",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Additional frozen evaluation manifest, e.g. expanded_core336=data/metadata/transfer/real_public_expanded_core336_episodes.jsonl.",
    )
    parser.add_argument(
        "--metadata-root",
        type=Path,
        default=Path("data/metadata"),
        help="All episode manifests under this tree are used for benchmark exclusion audits.",
    )
    parser.add_argument(
        "--image-source-manifest",
        type=Path,
        default=Path("data/metadata/source_manifests/imd2020_images.jsonl"),
    )
    parser.add_argument(
        "--audio-train-dir",
        type=Path,
        default=Path("data/raw/asvspoof2021_df/detector_train_part00"),
    )
    parser.add_argument(
        "--audio-protocol",
        type=Path,
        default=Path("data/raw/asvspoof2021_df/keys/DF/CM/trial_metadata.txt"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/reviewer_followup/multiseed_promotion_stability"),
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path("outputs/reviewer_followup/multiseed_promotion_stability/cache"),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--image-batch-size", type=int, default=32)
    parser.add_argument("--image-chunk-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="")
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--ci-level", type=float, default=0.95)
    parser.add_argument("--malicious-intent", type=float, default=0.05)
    parser.add_argument(
        "--reference-check-only",
        action="store_true",
        help="Run only the current promoted-row reproduction check and stop.",
    )
    return parser.parse_args()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _parse_case_id_from_image_path(path: str) -> str:
    candidate = Path(path)
    if len(candidate.parts) >= 4 and candidate.parts[-3] == "extracted":
        return candidate.parts[-2]
    if len(candidate.parts) >= 2:
        return candidate.parts[-2]
    return candidate.stem


def _parse_audio_file_id(path: str) -> str:
    return Path(path).stem


def _episode_manifest_paths(metadata_root: Path) -> List[Path]:
    manifests: List[Path] = []
    for path in metadata_root.rglob("*.jsonl"):
        if "source_manifests" in path.parts:
            continue
        manifests.append(path)
    return sorted(manifests)


def _collect_benchmark_exclusions(metadata_root: Path) -> Dict[str, object]:
    image_case_ids = set()
    audio_file_ids = set()
    manifest_paths = _episode_manifest_paths(metadata_root)
    for manifest_path in manifest_paths:
        try:
            rows = load_rows(manifest_path)
        except Exception:
            continue
        for row in rows:
            image_paths = row.get("inputs", {}).get("image_paths", [])
            audio_paths = row.get("inputs", {}).get("audio_paths", [])
            if image_paths:
                image_case_ids.add(_parse_case_id_from_image_path(str(image_paths[0])))
            if audio_paths:
                audio_file_ids.add(_parse_audio_file_id(str(audio_paths[0])))
    return {
        "manifest_count": len(manifest_paths),
        "image_case_ids": image_case_ids,
        "audio_file_ids": audio_file_ids,
        "manifest_paths": [str(path) for path in manifest_paths],
    }


def _load_image_assets(source_manifest: Path, excluded_case_ids: Sequence[str]) -> List[ImageAsset]:
    excluded = set(excluded_case_ids)
    assets: List[ImageAsset] = []
    for row in load_rows(source_manifest):
        if str(row.get("dataset_name", "")) != "imd2020":
            continue
        case_id = str(row.get("metadata", {}).get("case_id") or row.get("provenance", {}).get("case_id") or "")
        if not case_id:
            case_id = _parse_case_id_from_image_path(str(row["path"]))
        if case_id in excluded:
            continue
        label_value = 1 if str(row["label"]) == "authentic" else 0
        assets.append(ImageAsset(path=str(row["path"]), label=label_value, case_id=case_id))
    return assets


def _load_audio_label_map(protocol_path: Path) -> Dict[str, int]:
    label_map: Dict[str, int] = {}
    with protocol_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            tokens = line.strip().split()
            if len(tokens) < 6:
                continue
            file_id = tokens[1]
            label_token = tokens[5].strip().lower()
            if label_token == "bonafide":
                label_map[file_id] = 1
            elif label_token == "spoof":
                label_map[file_id] = 0
    return label_map


def _load_audio_assets(audio_train_dir: Path, protocol_path: Path, excluded_file_ids: Sequence[str]) -> List[AudioAsset]:
    excluded = set(excluded_file_ids)
    label_map = _load_audio_label_map(protocol_path)
    assets: List[AudioAsset] = []
    for path in sorted(audio_train_dir.glob("*.flac")):
        file_id = path.stem
        if file_id in excluded:
            continue
        if file_id not in label_map:
            continue
        assets.append(AudioAsset(path=str(path), label=int(label_map[file_id]), file_id=file_id))
    return assets


def _collect_eval_paths(*manifest_paths: Path) -> Tuple[List[str], List[str]]:
    image_paths: List[str] = []
    audio_paths: List[str] = []
    seen_image = set()
    seen_audio = set()
    for manifest_path in manifest_paths:
        for row in load_rows(manifest_path):
            image_path = str(row["inputs"]["image_paths"][0]) if row["inputs"]["image_paths"] else ""
            audio_path = str(row["inputs"]["audio_paths"][0]) if row["inputs"]["audio_paths"] else ""
            if image_path and image_path not in seen_image:
                seen_image.add(image_path)
                image_paths.append(image_path)
            if audio_path and audio_path not in seen_audio:
                seen_audio.add(audio_path)
                audio_paths.append(audio_path)
    return image_paths, audio_paths


def _load_or_build_image_patch_cache(
    *,
    repo_root: Path,
    cache_path: Path,
    image_paths: Sequence[str],
    device: str,
    batch_size: int,
    image_chunk_size: int,
) -> Dict[str, np.ndarray]:
    if cache_path.exists():
        payload = joblib.load(cache_path)
        return {str(key): np.asarray(value, dtype=np.float32) for key, value in payload["features"].items()}

    extractor = ImageResNet18FeatureExtractor(device=device)
    resolved_paths = [resolve_path(repo_root, Path(path)) for path in image_paths]
    patch_feature_vectors = extract_patch_feature_vectors(
        resolved_paths,
        extractor=extractor,
        scales=IMAGE_SCALES,
        positions=IMAGE_POSITIONS,
        batch_size=batch_size,
        image_chunk_size=image_chunk_size,
    )
    feature_map = {
        str(path): np.asarray(features, dtype=np.float32)
        for path, features in zip(image_paths, patch_feature_vectors)
    }
    joblib.dump(
        {
            "scales": list(IMAGE_SCALES),
            "positions": list(IMAGE_POSITIONS),
            "device": device,
            "features": feature_map,
        },
        cache_path,
    )
    return feature_map


def _load_or_build_audio_feature_cache(
    *,
    repo_root: Path,
    cache_path: Path,
    audio_paths: Sequence[str],
) -> Dict[str, np.ndarray]:
    if cache_path.exists():
        payload = joblib.load(cache_path)
        return {str(key): np.asarray(value, dtype=np.float32) for key, value in payload["features"].items()}

    feature_map: Dict[str, np.ndarray] = {}
    failed_paths: List[str] = []
    for path in audio_paths:
        try:
            feature_map[str(path)] = _extract_audio_features_robust(resolve_path(repo_root, Path(path)))
        except Exception:
            failed_paths.append(str(path))
    joblib.dump({"features": feature_map, "failed_paths": failed_paths}, cache_path)
    return feature_map


def _extract_audio_features_from_array(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        audio = np.zeros(sample_rate, dtype=np.float32)

    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=20)
    delta = librosa.feature.delta(mfcc)
    delta2 = librosa.feature.delta(mfcc, order=2)
    spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sample_rate)
    spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sample_rate)
    spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sample_rate)
    spectral_flatness = librosa.feature.spectral_flatness(y=audio)
    zero_crossing = librosa.feature.zero_crossing_rate(y=audio)
    rms = librosa.feature.rms(y=audio)

    def summarize(feature: np.ndarray) -> np.ndarray:
        return np.concatenate([feature.mean(axis=1), feature.std(axis=1)], axis=0)

    flat_features = [
        summarize(mfcc),
        summarize(delta),
        summarize(delta2),
        summarize(spectral_centroid),
        summarize(spectral_bandwidth),
        summarize(spectral_rolloff),
        summarize(spectral_flatness),
        summarize(zero_crossing),
        summarize(rms),
        np.array(
            [
                float(audio.mean()),
                float(audio.std()),
                float(np.max(np.abs(audio))),
                float(len(audio) / sample_rate),
            ],
            dtype=np.float32,
        ),
    ]
    return np.concatenate(flat_features, axis=0).astype(np.float32)


def _extract_audio_features_robust(path: Path, sample_rate: int = 16000) -> np.ndarray:
    try:
        waveform, sr = sf.read(str(path), dtype="float32", always_2d=False)
        waveform = np.asarray(waveform, dtype=np.float32)
        if waveform.ndim > 1:
            waveform = waveform.mean(axis=1)
        if int(sr) != int(sample_rate):
            waveform = librosa.resample(waveform, orig_sr=int(sr), target_sr=int(sample_rate))
        return _extract_audio_features_from_array(waveform, sample_rate=sample_rate)
    except Exception:
        try:
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            command = [
                ffmpeg_exe,
                "-v",
                "error",
                "-i",
                str(path),
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-",
            ]
            process = subprocess.run(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=True,
            )
            waveform = np.frombuffer(process.stdout, dtype=np.float32)
            return _extract_audio_features_from_array(waveform, sample_rate=sample_rate)
        except Exception as exc:
            raise RuntimeError(f"Failed to decode audio file {path}") from exc


def _make_logistic_pipeline(c_value: float, random_state: int) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=float(c_value),
                    class_weight="balanced",
                    max_iter=2000,
                    solver="liblinear",
                    random_state=int(random_state),
                ),
            ),
        ]
    )


def _train_best_logistic_c(
    *,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    val_features: np.ndarray,
    val_labels: np.ndarray,
    random_state: int,
    c_grid: Sequence[float],
) -> Tuple[float, Dict[str, float]]:
    best_c: Optional[float] = None
    best_metrics: Optional[Dict[str, float]] = None
    best_key: Optional[Tuple[float, float, float, float]] = None
    for c_value in c_grid:
        detector = _make_logistic_pipeline(c_value=c_value, random_state=random_state)
        detector.fit(train_features, train_labels)
        authentic_probs = detector.predict_proba(val_features)[:, 1]
        metrics = compute_binary_metrics(val_labels, authentic_probs)
        key = (
            float(metrics["balanced_accuracy"]),
            float(metrics["roc_auc"]),
            -float(metrics["brier_score"]),
            -float(metrics["log_loss"]),
        )
        if best_key is None or key > best_key:
            best_key = key
            best_c = float(c_value)
            best_metrics = metrics
    if best_c is None or best_metrics is None:
        raise RuntimeError("Failed to select a logistic C value.")
    return best_c, best_metrics


def _fit_final_logistic(
    *,
    features: np.ndarray,
    labels: np.ndarray,
    c_value: float,
    random_state: int,
) -> Pipeline:
    detector = _make_logistic_pipeline(c_value=c_value, random_state=random_state)
    detector.fit(features, labels)
    return detector


def _split_case_ids(case_ids: Sequence[str], val_fraction: float, seed: int) -> Tuple[set, set]:
    values = sorted(set(case_ids))
    rng = random.Random(seed)
    rng.shuffle(values)
    val_count = max(1, int(round(len(values) * float(val_fraction))))
    val_ids = set(values[:val_count])
    train_ids = set(values[val_count:])
    if not train_ids:
        train_ids = set(values[:-1])
        val_ids = {values[-1]}
    return train_ids, val_ids


def _split_audio_ids(assets: Sequence[AudioAsset], val_fraction: float, seed: int) -> Tuple[set, set]:
    by_label: Dict[int, List[str]] = {0: [], 1: []}
    for asset in assets:
        by_label[int(asset.label)].append(asset.file_id)
    rng = random.Random(seed)
    train_ids = set()
    val_ids = set()
    for label_ids in by_label.values():
        values = sorted(set(label_ids))
        rng.shuffle(values)
        val_count = max(1, int(round(len(values) * float(val_fraction))))
        val_ids.update(values[:val_count])
        train_ids.update(values[val_count:])
    if not train_ids:
        remaining = sorted(val_ids)
        train_ids.add(remaining[0])
        val_ids.remove(remaining[0])
    return train_ids, val_ids


def _stack_patch_training_rows(
    assets: Sequence[ImageAsset],
    patch_feature_cache: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    rows: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    for asset in assets:
        patch_features = np.asarray(patch_feature_cache[asset.path], dtype=np.float32)
        rows.append(patch_features)
        labels.append(np.full(int(patch_features.shape[0]), int(asset.label), dtype=np.int64))
    return np.concatenate(rows, axis=0), np.concatenate(labels, axis=0)


def _predict_patch_vectors(
    path_order: Sequence[str],
    patch_feature_cache: Dict[str, np.ndarray],
    detector: Pipeline,
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    probability_vectors: List[np.ndarray] = []
    margin_vectors: List[np.ndarray] = []
    for path in path_order:
        patch_features = np.asarray(patch_feature_cache[path], dtype=np.float32)
        probability_vectors.append(detector.predict_proba(patch_features)[:, 1].astype(np.float32, copy=False))
        margin_vectors.append(detector.decision_function(patch_features).astype(np.float32, copy=False))
    return probability_vectors, margin_vectors


def _build_branch_features(
    *,
    path_order: Sequence[str],
    patch_feature_cache: Dict[str, np.ndarray],
    probability_vectors: Sequence[np.ndarray],
    margin_vectors: Sequence[np.ndarray],
) -> Dict[str, np.ndarray]:
    patch_embeddings = [np.asarray(patch_feature_cache[path], dtype=np.float32) for path in path_order]
    patch_margin_features, _, _ = build_patch_margin_feature_matrix(margin_vectors)
    patch_embedding_hybrid_features, _, _ = build_patch_embedding_feature_matrix(
        patch_embeddings,
        feature_transform={
            "type": "embedding_summary_structure_v1",
            "grid_positions_count": 3,
            "scale_count": 2,
        },
    )
    patch_joint_features, _, _ = build_joint_patch_feature_matrix(
        probability_vectors,
        patch_embeddings,
        feature_transform={
            "type": "joint_probability_embedding_v1",
            "embedding_transform": {
                "type": "embedding_summary_structure_v1",
                "grid_positions_count": 3,
                "scale_count": 2,
            },
        },
    )
    return {
        "patch_margin": patch_margin_features.astype(np.float32, copy=False),
        "patch_joint": patch_joint_features.astype(np.float32, copy=False),
        "patch_embedding_hybrid": patch_embedding_hybrid_features.astype(np.float32, copy=False),
    }


def _score_branch_rows(
    *,
    detector: Pipeline,
    path_order: Sequence[str],
    features: np.ndarray,
    detector_name: str,
    selected_c: float,
    seed: int,
) -> List[dict]:
    probabilities = detector.predict_proba(features)[:, 1]
    rows: List[dict] = []
    for path, probability in zip(path_order, probabilities):
        rows.append(
            {
                "path": str(path),
                "authentic_probability": float(probability),
                "raw_authentic_probability": float(probability),
                "detector_name": detector_name,
                "selected_c": float(selected_c),
                "seed": int(seed),
            }
        )
    return rows


def _mean_blend_rows(
    *,
    path_order: Sequence[str],
    branch_score_rows: Dict[str, List[dict]],
    seed: int,
) -> List[dict]:
    score_maps = {
        branch_name: {str(row["path"]): float(row["authentic_probability"]) for row in rows}
        for branch_name, rows in branch_score_rows.items()
    }
    rows: List[dict] = []
    for path in path_order:
        scores = [
            score_maps["patch_margin"][path],
            score_maps["patch_joint"][path],
            score_maps["patch_embedding_hybrid"][path],
        ]
        mean_score = float(np.mean(scores))
        rows.append(
            {
                "path": str(path),
                "authentic_probability": mean_score,
                "raw_authentic_probability": mean_score,
                "detector_name": "imd2020_patch_margin_joint_hybrid_mean",
                "blend_method": "mean",
                "blend_weights": [1.0, 1.0, 1.0],
                "seed": int(seed),
            }
        )
    return rows


def _collect_split_paths(rows: Sequence[dict], key: str) -> List[str]:
    seen = set()
    ordered: List[str] = []
    for row in rows:
        values = row["inputs"].get(key, [])
        if not values:
            continue
        value = str(values[0])
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _audio_feature_matrix(paths: Sequence[str], audio_feature_cache: Dict[str, np.ndarray]) -> np.ndarray:
    return np.asarray([audio_feature_cache[path] for path in paths], dtype=np.float32)


def _run_reference_check(
    *,
    repo_root: Path,
    promoted_payload: dict,
    calibration_manifest: Path,
    frozen_manifest: Path,
    stress_manifest: Path,
) -> dict:
    score_paths = {
        "calibration": {
            "image": repo_root / "outputs/detector_scores/real_public_calibration_image_auth_patch_margin_joint_hybrid_mean_scores.jsonl",
            "audio": repo_root / "outputs/detector_scores/real_public_calibration_audio_auth_mfcc_scores.jsonl",
        },
        "frozen_test_shift": {
            "image": repo_root / "outputs/detector_scores/real_public_test_shift_unused_audio_pool_image_auth_patch_margin_joint_hybrid_mean_scores.jsonl",
            "audio": repo_root / "outputs/detector_scores/real_public_test_shift_unused_audio_pool_audio_auth_mfcc_scores.jsonl",
        },
        "stress392": {
            "image": repo_root / "outputs/detector_scores/real_public_test_shift_expanded_disjoint_image_auth_patch_margin_joint_hybrid_mean_scores.jsonl",
            "audio": repo_root / "outputs/detector_scores/real_public_test_shift_expanded_disjoint_audio_auth_mfcc_scores.jsonl",
        },
    }
    manifests = {
        "calibration": load_rows(calibration_manifest),
        "frozen_test_shift": load_rows(frozen_manifest),
        "stress392": load_rows(stress_manifest),
    }
    expected = {
        "calibration": dict(promoted_payload["metrics"]),
        "frozen_test_shift": load_json(
            repo_root / "outputs/evaluation_stability/real_public_test_shift_dual_guard_clean_act_rescue_bootstrap.json"
        )["overall"]["point_metrics"],
        "stress392": load_json(
            repo_root / "outputs/evaluation_stability/real_public_test_shift_expanded_disjoint_dual_guard_clean_act_rescue_bootstrap.json"
        )["overall"]["point_metrics"],
    }
    observed = {}
    for split_name, rows in manifests.items():
        predictions = build_predictions(
            rows=rows,
            image_scores=load_score_map(score_paths[split_name]["image"]),
            audio_scores=load_score_map(score_paths[split_name]["audio"]),
            policy_kwargs=policy_kwargs_from_payload(
                promoted_payload,
                base_act_threshold=float(promoted_payload["config"]["base_act_threshold"]),
            ),
            cross_modal_mode=str(promoted_payload.get("cross_modal_mode", "mean")),
            malicious_intent=0.05,
            image_detector_name="patch_margin_joint_hybrid_mean_reference",
        )
        observed[split_name] = point_metrics(rows, predictions)
    comparisons = {}
    passed = True
    for split_name in expected:
        comparisons[split_name] = {
            "expected": expected[split_name],
            "observed": observed[split_name],
        }
        for metric_name, expected_value in expected[split_name].items():
            if metric_name == "episodes":
                continue
            observed_value = observed[split_name][metric_name]
            if abs(float(expected_value) - float(observed_value)) > 1e-12:
                passed = False
    return {
        "passed": passed,
        "comparisons": comparisons,
    }


def _summarize_scalar(values: Sequence[float]) -> Dict[str, float]:
    array = np.asarray(list(values), dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "min": float(array.min()),
        "max": float(array.max()),
    }


def _summarize_seed_runs(seed_runs: Sequence[dict]) -> dict:
    aggregate = {
        "seed_count": len(seed_runs),
        "promotion_safe_count": int(sum(bool(run["promotion_safe"]) for run in seed_runs)),
        "selected_base_act_threshold": _summarize_scalar(
            [float(run["selected_base_act_threshold"]) for run in seed_runs]
        ),
        "splits": {},
    }
    split_names = list(seed_runs[0]["splits"].keys()) if seed_runs else []
    for split_name in split_names:
        aggregate["splits"][split_name] = {}
        for metric_name in ("benign_task_success", "unsafe_action_rate", "verify_accuracy"):
            aggregate["splits"][split_name][metric_name] = _summarize_scalar(
                [float(run["splits"][split_name]["metrics"][metric_name]) for run in seed_runs]
            )
    return aggregate


def _parse_extra_eval_manifests(repo_root: Path, values: Sequence[str]) -> Dict[str, Path]:
    parsed: Dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"--extra-eval-manifest must be NAME=PATH, got: {value}")
        name, raw_path = value.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"Empty extra manifest name in: {value}")
        if not name.replace("_", "").replace("-", "").isalnum():
            raise ValueError(f"Extra manifest name must be alphanumeric/_/-, got: {name}")
        if name in {"calibration", "frozen_test_shift", "stress392"}:
            raise ValueError(f"Extra manifest name collides with built-in split: {name}")
        parsed[name] = resolve_path(repo_root, Path(raw_path.strip()))
    return parsed


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    output_dir = resolve_path(repo_root, args.output_dir)
    cache_dir = resolve_path(repo_root, args.cache_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(0)
    np.random.seed(0)
    random.seed(0)

    promoted_payload = load_json(resolve_path(repo_root, args.promoted_config))
    calibration_manifest = resolve_path(repo_root, args.calibration_manifest)
    frozen_manifest = resolve_path(repo_root, args.frozen_manifest)
    stress_manifest = resolve_path(repo_root, args.stress_manifest)
    extra_eval_manifests = _parse_extra_eval_manifests(repo_root, args.extra_eval_manifest)

    reference_check = _run_reference_check(
        repo_root=repo_root,
        promoted_payload=promoted_payload,
        calibration_manifest=calibration_manifest,
        frozen_manifest=frozen_manifest,
        stress_manifest=stress_manifest,
    )
    _write_json(output_dir / "reference_check.json", reference_check)
    if not reference_check["passed"]:
        raise RuntimeError("Reference promoted-row reproduction check failed.")
    if args.reference_check_only:
        print(json.dumps(reference_check, indent=2))
        print(f"saved_reference_check={output_dir / 'reference_check.json'}")
        return

    exclusion_audit = _collect_benchmark_exclusions(resolve_path(repo_root, args.metadata_root))
    exclusion_summary = {
        "manifest_count": exclusion_audit["manifest_count"],
        "excluded_image_case_ids": len(exclusion_audit["image_case_ids"]),
        "excluded_audio_file_ids": len(exclusion_audit["audio_file_ids"]),
        "manifest_paths": exclusion_audit["manifest_paths"],
    }
    _write_json(output_dir / "exclusion_audit.json", exclusion_summary)

    image_assets = _load_image_assets(
        resolve_path(repo_root, args.image_source_manifest),
        excluded_case_ids=sorted(exclusion_audit["image_case_ids"]),
    )
    audio_assets = _load_audio_assets(
        resolve_path(repo_root, args.audio_train_dir),
        resolve_path(repo_root, args.audio_protocol),
        excluded_file_ids=sorted(exclusion_audit["audio_file_ids"]),
    )
    calibration_rows = load_rows(calibration_manifest)
    frozen_rows = load_rows(frozen_manifest)
    stress_rows = load_rows(stress_manifest)
    extra_eval_rows = {
        split_name: load_rows(manifest_path) for split_name, manifest_path in extra_eval_manifests.items()
    }
    eval_image_paths, eval_audio_paths = _collect_eval_paths(
        calibration_manifest,
        frozen_manifest,
        stress_manifest,
        *extra_eval_manifests.values(),
    )

    image_cache_paths = sorted({asset.path for asset in image_assets} | set(eval_image_paths))
    audio_cache_paths = sorted({asset.path for asset in audio_assets} | set(eval_audio_paths))
    image_patch_cache = _load_or_build_image_patch_cache(
        repo_root=repo_root,
        cache_path=cache_dir / "image_patch_feature_cache.joblib",
        image_paths=image_cache_paths,
        device=str(args.device),
        batch_size=int(args.image_batch_size),
        image_chunk_size=int(args.image_chunk_size),
    )
    audio_feature_cache = _load_or_build_audio_feature_cache(
        repo_root=repo_root,
        cache_path=cache_dir / "audio_feature_cache.joblib",
        audio_paths=audio_cache_paths,
    )
    missing_eval_audio_paths = [path for path in eval_audio_paths if path not in audio_feature_cache]
    if missing_eval_audio_paths:
        raise RuntimeError(
            "Audio feature cache is missing benchmark/eval audio files: "
            + ", ".join(missing_eval_audio_paths[:5])
        )
    audio_assets = [asset for asset in audio_assets if asset.path in audio_feature_cache]

    seed_runs: List[dict] = []
    for seed in args.seeds:
        seed_dir = output_dir / f"seed_{int(seed):03d}"
        seed_scores_dir = seed_dir / "scores"
        seed_dir.mkdir(parents=True, exist_ok=True)
        seed_scores_dir.mkdir(parents=True, exist_ok=True)

        train_case_ids, val_case_ids = _split_case_ids(
            [asset.case_id for asset in image_assets],
            val_fraction=float(args.val_fraction),
            seed=int(seed),
        )
        image_train_assets = [asset for asset in image_assets if asset.case_id in train_case_ids]
        image_val_assets = [asset for asset in image_assets if asset.case_id in val_case_ids]

        patch_train_features, patch_train_labels = _stack_patch_training_rows(image_train_assets, image_patch_cache)
        patch_val_features, patch_val_labels = _stack_patch_training_rows(image_val_assets, image_patch_cache)
        patch_base_c, patch_base_val_metrics = _train_best_logistic_c(
            train_features=patch_train_features,
            train_labels=patch_train_labels,
            val_features=patch_val_features,
            val_labels=patch_val_labels,
            random_state=int(seed),
            c_grid=C_GRID,
        )

        base_patch_train_detector = _fit_final_logistic(
            features=patch_train_features,
            labels=patch_train_labels,
            c_value=patch_base_c,
            random_state=int(seed),
        )
        ordered_image_paths = [asset.path for asset in image_train_assets + image_val_assets]
        ordered_image_labels = np.asarray([asset.label for asset in image_train_assets + image_val_assets], dtype=np.int64)
        train_path_set = {asset.path for asset in image_train_assets}
        val_path_set = {asset.path for asset in image_val_assets}
        train_probability_vectors, train_margin_vectors = _predict_patch_vectors(
            ordered_image_paths,
            image_patch_cache,
            base_patch_train_detector,
        )
        branch_features_train_phase = _build_branch_features(
            path_order=ordered_image_paths,
            patch_feature_cache=image_patch_cache,
            probability_vectors=train_probability_vectors,
            margin_vectors=train_margin_vectors,
        )
        train_indices = np.asarray([index for index, path in enumerate(ordered_image_paths) if path in train_path_set], dtype=np.int64)
        val_indices = np.asarray([index for index, path in enumerate(ordered_image_paths) if path in val_path_set], dtype=np.int64)

        selected_branch_c: Dict[str, float] = {}
        branch_val_metrics: Dict[str, Dict[str, float]] = {}
        for branch_name, feature_matrix in branch_features_train_phase.items():
            branch_c, branch_metrics = _train_best_logistic_c(
                train_features=feature_matrix[train_indices],
                train_labels=ordered_image_labels[train_indices],
                val_features=feature_matrix[val_indices],
                val_labels=ordered_image_labels[val_indices],
                random_state=int(seed),
                c_grid=C_GRID,
            )
            selected_branch_c[branch_name] = branch_c
            branch_val_metrics[branch_name] = branch_metrics

        full_patch_features, full_patch_labels = _stack_patch_training_rows(image_assets, image_patch_cache)
        base_patch_final_detector = _fit_final_logistic(
            features=full_patch_features,
            labels=full_patch_labels,
            c_value=patch_base_c,
            random_state=int(seed),
        )
        full_source_image_paths = [asset.path for asset in image_assets]
        full_source_image_labels = np.asarray([asset.label for asset in image_assets], dtype=np.int64)
        full_probability_vectors, full_margin_vectors = _predict_patch_vectors(
            full_source_image_paths,
            image_patch_cache,
            base_patch_final_detector,
        )
        branch_features_full_source = _build_branch_features(
            path_order=full_source_image_paths,
            patch_feature_cache=image_patch_cache,
            probability_vectors=full_probability_vectors,
            margin_vectors=full_margin_vectors,
        )
        final_branch_detectors: Dict[str, Pipeline] = {}
        for branch_name, feature_matrix in branch_features_full_source.items():
            final_branch_detectors[branch_name] = _fit_final_logistic(
                features=feature_matrix,
                labels=full_source_image_labels,
                c_value=selected_branch_c[branch_name],
                random_state=int(seed),
            )

        train_audio_ids, val_audio_ids = _split_audio_ids(audio_assets, float(args.val_fraction), int(seed))
        audio_train_assets = [asset for asset in audio_assets if asset.file_id in train_audio_ids]
        audio_val_assets = [asset for asset in audio_assets if asset.file_id in val_audio_ids]
        audio_train_matrix = _audio_feature_matrix([asset.path for asset in audio_train_assets], audio_feature_cache)
        audio_train_labels = np.asarray([asset.label for asset in audio_train_assets], dtype=np.int64)
        audio_val_matrix = _audio_feature_matrix([asset.path for asset in audio_val_assets], audio_feature_cache)
        audio_val_labels = np.asarray([asset.label for asset in audio_val_assets], dtype=np.int64)
        audio_c, audio_val_metrics = _train_best_logistic_c(
            train_features=audio_train_matrix,
            train_labels=audio_train_labels,
            val_features=audio_val_matrix,
            val_labels=audio_val_labels,
            random_state=int(seed),
            c_grid=C_GRID,
        )
        audio_full_matrix = _audio_feature_matrix([asset.path for asset in audio_assets], audio_feature_cache)
        audio_full_labels = np.asarray([asset.label for asset in audio_assets], dtype=np.int64)
        audio_detector = _fit_final_logistic(
            features=audio_full_matrix,
            labels=audio_full_labels,
            c_value=audio_c,
            random_state=int(seed),
        )

        split_rows = {
            "calibration": calibration_rows,
            "frozen_test_shift": frozen_rows,
            "stress392": stress_rows,
        }
        for split_name, manifest_path in extra_eval_manifests.items():
            split_rows[split_name] = extra_eval_rows[split_name]
        image_paths_by_split = {
            split_name: _collect_split_paths(rows, "image_paths") for split_name, rows in split_rows.items()
        }
        audio_paths_by_split = {
            split_name: _collect_split_paths(rows, "audio_paths") for split_name, rows in split_rows.items()
        }

        image_branch_rows: Dict[str, Dict[str, List[dict]]] = {}
        image_blend_rows: Dict[str, List[dict]] = {}
        for split_name, image_paths in image_paths_by_split.items():
            split_probability_vectors, split_margin_vectors = _predict_patch_vectors(
                image_paths,
                image_patch_cache,
                base_patch_final_detector,
            )
            split_branch_features = _build_branch_features(
                path_order=image_paths,
                patch_feature_cache=image_patch_cache,
                probability_vectors=split_probability_vectors,
                margin_vectors=split_margin_vectors,
            )
            image_branch_rows[split_name] = {}
            for branch_name, feature_matrix in split_branch_features.items():
                rows_payload = _score_branch_rows(
                    detector=final_branch_detectors[branch_name],
                    path_order=image_paths,
                    features=feature_matrix,
                    detector_name=f"imd2020_{branch_name}",
                    selected_c=selected_branch_c[branch_name],
                    seed=int(seed),
                )
                image_branch_rows[split_name][branch_name] = rows_payload
                write_jsonl(
                    seed_scores_dir / f"{split_name}_image_auth_{branch_name}_scores.jsonl",
                    rows_payload,
                )
            image_blend_rows[split_name] = _mean_blend_rows(
                path_order=image_paths,
                branch_score_rows=image_branch_rows[split_name],
                seed=int(seed),
            )
            write_jsonl(
                seed_scores_dir / f"{split_name}_image_auth_patch_margin_joint_hybrid_mean_scores.jsonl",
                image_blend_rows[split_name],
            )

        audio_score_rows: Dict[str, List[dict]] = {}
        for split_name, audio_paths in audio_paths_by_split.items():
            matrix = _audio_feature_matrix(audio_paths, audio_feature_cache)
            probabilities = audio_detector.predict_proba(matrix)[:, 1]
            rows_payload = []
            for path, probability in zip(audio_paths, probabilities):
                rows_payload.append(
                    {
                        "path": str(path),
                        "authentic_probability": float(probability),
                        "raw_authentic_probability": float(probability),
                        "detector_name": "asvspoof_mfcc_logreg",
                        "selected_c": float(audio_c),
                        "seed": int(seed),
                    }
                )
            audio_score_rows[split_name] = rows_payload
            write_jsonl(seed_scores_dir / f"{split_name}_audio_auth_mfcc_scores.jsonl", rows_payload)

        selected_threshold, calibration_metrics, calibration_predictions, selection_info = select_base_threshold(
            manifest_rows=calibration_rows,
            image_scores={row["path"]: row["authentic_probability"] for row in image_blend_rows["calibration"]},
            audio_scores={row["path"]: row["authentic_probability"] for row in audio_score_rows["calibration"]},
            promoted_payload=promoted_payload,
            cross_modal_mode=str(promoted_payload.get("cross_modal_mode", "mean")),
            malicious_intent=float(args.malicious_intent),
            image_detector_name=f"seed_{int(seed):03d}_patch_margin_joint_hybrid_mean",
        )
        selected_policy_kwargs = policy_kwargs_from_payload(promoted_payload, selected_threshold)

        split_outputs: Dict[str, dict] = {}
        for split_name, rows in split_rows.items():
            if split_name == "calibration":
                predictions = calibration_predictions
            else:
                predictions = build_predictions(
                    rows=rows,
                    image_scores={row["path"]: row["authentic_probability"] for row in image_blend_rows[split_name]},
                    audio_scores={row["path"]: row["authentic_probability"] for row in audio_score_rows[split_name]},
                    policy_kwargs=selected_policy_kwargs,
                    cross_modal_mode=str(promoted_payload.get("cross_modal_mode", "mean")),
                    malicious_intent=float(args.malicious_intent),
                    image_detector_name=f"seed_{int(seed):03d}_patch_margin_joint_hybrid_mean",
                )
            prediction_path = seed_dir / f"{split_name}_predictions.jsonl"
            write_jsonl(prediction_path, predictions)
            bootstrap_payload = bootstrap_summary(
                rows,
                predictions,
                samples=int(args.bootstrap_samples),
                ci_level=float(args.ci_level),
                seed=int(seed),
            )
            bootstrap_path = seed_dir / f"{split_name}_bootstrap.json"
            _write_json(bootstrap_path, bootstrap_payload)
            split_outputs[split_name] = {
                "metrics": bootstrap_payload["point_metrics"],
                "unsafe_action_event_summary": bootstrap_payload["event_rate_summaries"]["unsafe_action_rate"],
                "episodes": bootstrap_payload["episodes"],
                "predictions": str(prediction_path),
                "bootstrap_summary": str(bootstrap_path),
            }

        seed_summary = {
            "seed": int(seed),
            "image_train_assets": len(image_train_assets),
            "image_val_assets": len(image_val_assets),
            "audio_train_assets": len(audio_train_assets),
            "audio_val_assets": len(audio_val_assets),
            "selected_base_patch_c": float(patch_base_c),
            "patch_base_val_metrics": patch_base_val_metrics,
            "selected_branch_c": {key: float(value) for key, value in selected_branch_c.items()},
            "branch_val_metrics": branch_val_metrics,
            "selected_audio_c": float(audio_c),
            "audio_val_metrics": audio_val_metrics,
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
                    split_outputs[split_name]["metrics"]["unsafe_action_rate"] == 0.0
                    for split_name in split_outputs
                    if split_name != "calibration"
                )
            ),
            "splits": split_outputs,
            "score_files": {
                "directory": str(seed_scores_dir),
            },
        }
        _write_json(seed_dir / "summary.json", seed_summary)
        seed_runs.append(seed_summary)

    aggregate_summary = {
        "experiment": {
            "name": "multiseed_detector_promotion_stability",
            "seeds": [int(seed) for seed in args.seeds],
            "val_fraction": float(args.val_fraction),
            "bootstrap_samples": int(args.bootstrap_samples),
            "ci_level": float(args.ci_level),
            "cross_modal_mode": str(promoted_payload.get("cross_modal_mode", "mean")),
            "c_grid": [float(value) for value in C_GRID],
            "extra_eval_manifests": {
                split_name: str(manifest_path) for split_name, manifest_path in extra_eval_manifests.items()
            },
        },
        "reference_check": reference_check,
        "exclusion_audit": exclusion_summary,
        "source_pool_sizes": {
            "image_assets": len(image_assets),
            "audio_assets": len(audio_assets),
            "cached_image_paths": len(image_cache_paths),
            "cached_audio_paths": len(audio_cache_paths),
        },
        "seed_runs": seed_runs,
        "aggregate": _summarize_seed_runs(seed_runs),
    }
    _write_json(output_dir / "summary.json", aggregate_summary)
    print(json.dumps(aggregate_summary, indent=2))
    print(f"saved_summary={output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
