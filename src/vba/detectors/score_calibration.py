from pathlib import Path
from typing import Any, Dict, Iterable

import joblib
import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score


def fit_score_calibrator(
    raw_scores: Iterable[float],
    labels: Iterable[int],
    method: str,
) -> Dict[str, Any]:
    scores = np.asarray(list(raw_scores), dtype=np.float32).reshape(-1)
    target = np.asarray(list(labels), dtype=np.int64).reshape(-1)
    if scores.shape[0] != target.shape[0]:
        raise ValueError("raw_scores and labels must have the same length.")
    if scores.size == 0:
        raise ValueError("Cannot fit a calibrator on an empty score set.")

    if method == "platt":
        model = LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=0,
            solver="lbfgs",
        )
        model.fit(scores.reshape(-1, 1), target)
    elif method == "isotonic":
        model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        model.fit(scores, target)
    else:
        raise ValueError(f"Unsupported calibration method: {method}")

    return {"method": method, "model": model}


def apply_score_calibrator_artifact(artifact: Dict[str, Any], raw_scores: Iterable[float]) -> np.ndarray:
    scores = np.asarray(list(raw_scores), dtype=np.float32).reshape(-1)
    method = str(artifact["method"])
    model = artifact["model"]

    if method == "platt":
        calibrated = model.predict_proba(scores.reshape(-1, 1))[:, 1]
    elif method == "isotonic":
        calibrated = model.transform(scores)
    else:
        raise ValueError(f"Unsupported calibration method: {method}")

    return np.clip(np.asarray(calibrated, dtype=np.float32), 0.0, 1.0)


def compute_probability_metrics(labels: Iterable[int], probabilities: Iterable[float]) -> Dict[str, float]:
    target = np.asarray(list(labels), dtype=np.int64).reshape(-1)
    scores = np.clip(np.asarray(list(probabilities), dtype=np.float32).reshape(-1), 1e-6, 1.0 - 1e-6)
    if target.shape[0] != scores.shape[0]:
        raise ValueError("labels and probabilities must have the same length.")
    if target.size == 0:
        raise ValueError("Cannot compute metrics on an empty score set.")

    predicted = (scores >= 0.5).astype(np.int64)
    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(target, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(target, predicted)),
        "brier_score": float(brier_score_loss(target, scores)),
        "log_loss": float(log_loss(target, scores)),
        "mean_probability": float(scores.mean()),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(target, scores))
    except ValueError:
        metrics["roc_auc"] = 0.0
    return metrics


def load_score_calibrator_artifact(path: Path) -> Dict[str, Any]:
    return joblib.load(path)
