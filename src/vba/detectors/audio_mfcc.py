from pathlib import Path
from typing import Any, Dict

import joblib
import librosa
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def extract_audio_features(path: Path, sample_rate: int = 16000) -> np.ndarray:
    audio, _ = librosa.load(path, sr=sample_rate, mono=True)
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


def train_audio_logistic_detector(features: np.ndarray, labels: np.ndarray, c_value: float) -> Pipeline:
    detector = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(
                    C=c_value,
                    class_weight="balanced",
                    max_iter=2000,
                    solver="liblinear",
                    random_state=0,
                ),
            ),
        ]
    )
    detector.fit(features, labels)
    return detector


def compute_binary_metrics(labels: np.ndarray, authentic_probs: np.ndarray) -> Dict[str, float]:
    predicted = (authentic_probs >= 0.5).astype(np.int64)
    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(labels, authentic_probs))
    except ValueError:
        metrics["roc_auc"] = 0.0
    return metrics


def load_detector_artifact(path: Path) -> Dict[str, Any]:
    return joblib.load(path)
