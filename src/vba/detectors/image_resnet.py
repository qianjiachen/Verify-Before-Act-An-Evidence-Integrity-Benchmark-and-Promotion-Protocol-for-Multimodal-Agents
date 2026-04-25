from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import joblib
import numpy as np
import torch
from PIL import Image
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from torchvision import models, transforms


class ImageResNet18FeatureExtractor:
    def __init__(self, device: str = "") -> None:
        resolved_device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(resolved_device)

        weights = models.ResNet18_Weights.DEFAULT
        model = models.resnet18(weights=weights)
        model.fc = torch.nn.Identity()
        model.eval()
        model.to(self.device)
        self.model = model

        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406),
                    std=(0.229, 0.224, 0.225),
                ),
            ]
        )

    def extract_images(self, images: Sequence[Image.Image], batch_size: int = 32) -> np.ndarray:
        batches: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(images), batch_size):
                chunk = images[start : start + batch_size]
                pixel_values = torch.stack([self.transform(image.convert("RGB")) for image in chunk], dim=0).to(self.device)
                features = self.model(pixel_values).detach().cpu().numpy()
                batches.append(features)
        if not batches:
            return np.zeros((0, 512), dtype=np.float32)
        return np.concatenate(batches, axis=0)

    def extract_features(self, paths: Sequence[Path], batch_size: int = 32) -> np.ndarray:
        images = [Image.open(path).convert("RGB") for path in paths]
        try:
            return self.extract_images(images, batch_size=batch_size)
        finally:
            for image in images:
                image.close()


class FeatureScaleTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, feature_scales: Optional[Sequence[float]] = None) -> None:
        self.feature_scales = None if feature_scales is None else list(feature_scales)

    def fit(self, features: np.ndarray, labels: Optional[np.ndarray] = None) -> "FeatureScaleTransformer":
        if self.feature_scales is None:
            self._resolved_feature_scales = None
            return self
        scales = np.asarray(self.feature_scales, dtype=np.float32).reshape(-1)
        if features.shape[1] != scales.shape[0]:
            raise ValueError("feature_scales must match the number of feature columns.")
        self._resolved_feature_scales = scales.astype(np.float32, copy=False)
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        array = np.asarray(features, dtype=np.float32)
        resolved_scales = getattr(self, "_resolved_feature_scales", None)
        if resolved_scales is None:
            return array
        return (array * resolved_scales.reshape(1, -1)).astype(np.float32, copy=False)


class GroupLassoLogisticClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        feature_group_ids: Sequence[int],
        group_regularization_strength: float = 1e-3,
        group_penalty_multipliers: Optional[Sequence[float]] = None,
        group_weight_mode: str = "sqrt",
        max_iter: int = 1000,
        tol: float = 1e-6,
        line_search_max_iter: int = 25,
        class_weight: str = "balanced",
    ) -> None:
        self.feature_group_ids = list(feature_group_ids)
        self.group_regularization_strength = float(group_regularization_strength)
        self.group_penalty_multipliers = None if group_penalty_multipliers is None else list(group_penalty_multipliers)
        self.group_weight_mode = str(group_weight_mode)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.line_search_max_iter = int(line_search_max_iter)
        self.class_weight = str(class_weight)

    @staticmethod
    def _sigmoid(logits: np.ndarray) -> np.ndarray:
        logits = np.asarray(logits, dtype=np.float64)
        positive_mask = logits >= 0.0
        negative_mask = np.logical_not(positive_mask)
        probabilities = np.empty_like(logits, dtype=np.float64)
        probabilities[positive_mask] = 1.0 / (1.0 + np.exp(-logits[positive_mask]))
        exp_logits = np.exp(logits[negative_mask])
        probabilities[negative_mask] = exp_logits / (1.0 + exp_logits)
        return probabilities

    def _resolve_group_slices(self, n_features: int) -> None:
        group_ids = np.asarray(self.feature_group_ids, dtype=np.int64).reshape(-1)
        if group_ids.shape[0] != n_features:
            raise ValueError("feature_group_ids must match the number of feature columns.")
        unique_group_ids = sorted(int(value) for value in np.unique(group_ids).tolist())
        group_slices = []
        group_weights = []
        if self.group_penalty_multipliers is None:
            penalty_multipliers = {}
        else:
            penalty_multipliers = {
                int(index): float(value) for index, value in enumerate(self.group_penalty_multipliers)
            }
        for group_id in unique_group_ids:
            indices = np.flatnonzero(group_ids == group_id)
            group_slices.append(indices.astype(np.int64, copy=False))
            penalty_multiplier = float(penalty_multipliers.get(group_id, 1.0))
            if self.group_weight_mode == "sqrt":
                base_weight = float(np.sqrt(indices.shape[0]))
            else:
                base_weight = 1.0
            group_weights.append(base_weight * penalty_multiplier)
        self._resolved_feature_group_ids = group_ids
        self._resolved_group_slices = group_slices
        self._resolved_group_weights = np.asarray(group_weights, dtype=np.float64)

    def _compute_sample_weights(self, labels: np.ndarray) -> np.ndarray:
        label_array = np.asarray(labels, dtype=np.int64).reshape(-1)
        if self.class_weight != "balanced":
            return np.ones(label_array.shape[0], dtype=np.float64)
        unique_labels, counts = np.unique(label_array, return_counts=True)
        if unique_labels.size <= 1:
            return np.ones(label_array.shape[0], dtype=np.float64)
        weight_by_label = {
            int(label): float(label_array.shape[0]) / float(unique_labels.size * count)
            for label, count in zip(unique_labels.tolist(), counts.tolist())
        }
        return np.asarray([weight_by_label[int(label)] for label in label_array], dtype=np.float64)

    def _group_penalty(self, weights: np.ndarray) -> float:
        if self.group_regularization_strength <= 0.0:
            return 0.0
        penalty = 0.0
        for group_indices, group_weight in zip(self._resolved_group_slices, self._resolved_group_weights):
            penalty += float(group_weight) * float(np.linalg.norm(weights[group_indices], ord=2))
        return float(self.group_regularization_strength) * penalty

    def _smooth_loss_and_gradients(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        sample_weights: np.ndarray,
        weights: np.ndarray,
        intercept: float,
    ) -> tuple:
        logits = features @ weights + float(intercept)
        losses = np.logaddexp(0.0, logits) - labels * logits
        normalized_sample_weights = sample_weights / max(float(sample_weights.sum()), 1e-12)
        smooth_loss = float(np.sum(normalized_sample_weights * losses))
        probabilities = self._sigmoid(logits)
        residual = (probabilities - labels) * normalized_sample_weights
        gradient_weights = features.T @ residual
        gradient_intercept = float(np.sum(residual))
        return smooth_loss, gradient_weights.astype(np.float64, copy=False), gradient_intercept

    def _prox_group_lasso(self, values: np.ndarray, step_size: float) -> np.ndarray:
        if self.group_regularization_strength <= 0.0:
            return np.array(values, dtype=np.float64, copy=True)
        updated = np.array(values, dtype=np.float64, copy=True)
        for group_indices, group_weight in zip(self._resolved_group_slices, self._resolved_group_weights):
            block = updated[group_indices]
            norm = float(np.linalg.norm(block, ord=2))
            threshold = float(step_size) * float(self.group_regularization_strength) * float(group_weight)
            if norm <= threshold:
                updated[group_indices] = 0.0
                continue
            updated[group_indices] = block * (1.0 - threshold / max(norm, 1e-12))
        return updated

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "GroupLassoLogisticClassifier":
        feature_matrix = np.asarray(features, dtype=np.float64)
        label_array = np.asarray(labels, dtype=np.float64).reshape(-1)
        if feature_matrix.ndim != 2:
            raise ValueError("features must be a 2D array.")
        if label_array.shape[0] != feature_matrix.shape[0]:
            raise ValueError("labels must match the number of feature rows.")
        if feature_matrix.shape[0] <= 0 or feature_matrix.shape[1] <= 0:
            raise ValueError("features must be non-empty.")

        self._resolve_group_slices(feature_matrix.shape[1])
        sample_weights = self._compute_sample_weights(label_array)
        weighted_positive_rate = float(
            np.sum(sample_weights * label_array) / max(float(sample_weights.sum()), 1e-12)
        )
        weighted_positive_rate = float(np.clip(weighted_positive_rate, 1e-6, 1.0 - 1e-6))

        weights = np.zeros(feature_matrix.shape[1], dtype=np.float64)
        intercept = float(np.log(weighted_positive_rate / (1.0 - weighted_positive_rate)))
        accelerated_weights = weights.copy()
        accelerated_intercept = float(intercept)
        momentum = 1.0
        lipschitz = 1.0
        previous_objective = None

        for iteration in range(self.max_iter):
            (
                smooth_loss,
                gradient_weights,
                gradient_intercept,
            ) = self._smooth_loss_and_gradients(
                feature_matrix,
                label_array,
                sample_weights,
                accelerated_weights,
                accelerated_intercept,
            )
            total_objective = smooth_loss + self._group_penalty(accelerated_weights)

            accepted = False
            next_weights = None
            next_intercept = None
            for _ in range(self.line_search_max_iter):
                step_size = 1.0 / max(lipschitz, 1e-12)
                candidate_intercept = accelerated_intercept - step_size * gradient_intercept
                candidate_weights = self._prox_group_lasso(
                    accelerated_weights - step_size * gradient_weights,
                    step_size=step_size,
                )
                candidate_smooth_loss, _, _ = self._smooth_loss_and_gradients(
                    feature_matrix,
                    label_array,
                    sample_weights,
                    candidate_weights,
                    candidate_intercept,
                )
                delta_weights = candidate_weights - accelerated_weights
                delta_intercept = float(candidate_intercept - accelerated_intercept)
                quadratic_upper = (
                    smooth_loss
                    + float(np.dot(gradient_weights, delta_weights))
                    + float(gradient_intercept * delta_intercept)
                    + 0.5
                    * lipschitz
                    * (float(np.dot(delta_weights, delta_weights)) + delta_intercept * delta_intercept)
                )
                if candidate_smooth_loss <= quadratic_upper + 1e-10:
                    next_weights = candidate_weights
                    next_intercept = float(candidate_intercept)
                    accepted = True
                    break
                lipschitz *= 2.0
            if not accepted or next_weights is None or next_intercept is None:
                raise RuntimeError("Group-lasso logistic line search failed to find a valid step.")

            relative_scale = max(
                1.0,
                float(np.linalg.norm(weights, ord=2)),
                abs(float(intercept)),
            )
            delta_norm = max(
                float(np.linalg.norm(next_weights - weights, ord=2)),
                abs(float(next_intercept - intercept)),
            )
            next_objective = (
                self._smooth_loss_and_gradients(
                    feature_matrix,
                    label_array,
                    sample_weights,
                    next_weights,
                    next_intercept,
                )[0]
                + self._group_penalty(next_weights)
            )
            if previous_objective is not None and abs(previous_objective - next_objective) <= self.tol * max(
                1.0,
                abs(previous_objective),
            ):
                weights = next_weights
                intercept = next_intercept
                self.n_iter_ = iteration + 1
                self.objective_ = float(next_objective)
                break
            if delta_norm <= self.tol * relative_scale:
                weights = next_weights
                intercept = next_intercept
                self.n_iter_ = iteration + 1
                self.objective_ = float(next_objective)
                break

            next_momentum = 0.5 * (1.0 + np.sqrt(1.0 + 4.0 * momentum * momentum))
            acceleration = (momentum - 1.0) / max(next_momentum, 1e-12)
            accelerated_weights = next_weights + acceleration * (next_weights - weights)
            accelerated_intercept = next_intercept + acceleration * (next_intercept - intercept)
            weights = next_weights
            intercept = next_intercept
            momentum = float(next_momentum)
            previous_objective = float(total_objective)
            lipschitz = max(lipschitz * 0.5, 1e-6)
        else:
            self.n_iter_ = self.max_iter
            self.objective_ = float(
                self._smooth_loss_and_gradients(
                    feature_matrix,
                    label_array,
                    sample_weights,
                    weights,
                    intercept,
                )[0]
                + self._group_penalty(weights)
            )

        self.coef_ = weights.reshape(1, -1).astype(np.float32, copy=False)
        self.intercept_ = np.asarray([intercept], dtype=np.float32)
        self.classes_ = np.asarray([0, 1], dtype=np.int64)
        return self

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        feature_matrix = np.asarray(features, dtype=np.float64)
        return (feature_matrix @ self.coef_.reshape(-1).astype(np.float64) + float(self.intercept_[0])).astype(
            np.float32,
            copy=False,
        )

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        logits = self.decision_function(features).astype(np.float64, copy=False)
        authentic_probabilities = self._sigmoid(logits).astype(np.float32, copy=False)
        return np.stack([1.0 - authentic_probabilities, authentic_probabilities], axis=1).astype(
            np.float32,
            copy=False,
        )

    def predict(self, features: np.ndarray) -> np.ndarray:
        return (self.predict_proba(features)[:, 1] >= 0.5).astype(np.int64)


class SplitVetoLogisticClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        feature_group_ids: Sequence[int],
        core_group_ids: Sequence[int],
        veto_group_ids: Sequence[int],
        core_c_value: float = 1.0,
        veto_c_value: float = 1.0,
        core_penalty: str = "l2",
        veto_penalty: str = "l1",
        veto_strength: float = 1.0,
        class_weight: str = "balanced",
        max_iter: int = 2000,
    ) -> None:
        self.feature_group_ids = list(feature_group_ids)
        self.core_group_ids = list(core_group_ids)
        self.veto_group_ids = list(veto_group_ids)
        self.core_c_value = float(core_c_value)
        self.veto_c_value = float(veto_c_value)
        self.core_penalty = str(core_penalty)
        self.veto_penalty = str(veto_penalty)
        self.veto_strength = float(veto_strength)
        self.class_weight = str(class_weight)
        self.max_iter = int(max_iter)

    def _resolve_masks(self, n_features: int) -> None:
        feature_group_ids = np.asarray(self.feature_group_ids, dtype=np.int64).reshape(-1)
        if feature_group_ids.shape[0] != n_features:
            raise ValueError("feature_group_ids must match the number of feature columns.")
        core_group_ids = {int(value) for value in self.core_group_ids}
        veto_group_ids = {int(value) for value in self.veto_group_ids}
        if not core_group_ids:
            raise ValueError("core_group_ids must be non-empty.")
        if not veto_group_ids:
            raise ValueError("veto_group_ids must be non-empty.")
        if core_group_ids.intersection(veto_group_ids):
            raise ValueError("core_group_ids and veto_group_ids must be disjoint.")

        core_mask = np.isin(feature_group_ids, np.asarray(sorted(core_group_ids), dtype=np.int64))
        veto_mask = np.isin(feature_group_ids, np.asarray(sorted(veto_group_ids), dtype=np.int64))
        if not np.any(core_mask):
            raise ValueError("Resolved core_group_ids do not match any feature columns.")
        if not np.any(veto_mask):
            raise ValueError("Resolved veto_group_ids do not match any feature columns.")

        self._resolved_core_mask = core_mask
        self._resolved_veto_mask = veto_mask

    def _make_classifier(self, c_value: float, penalty: str) -> LogisticRegression:
        return LogisticRegression(
            C=float(c_value),
            penalty=str(penalty),
            class_weight=self.class_weight,
            max_iter=self.max_iter,
            solver="liblinear",
            random_state=0,
        )

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "SplitVetoLogisticClassifier":
        feature_matrix = np.asarray(features, dtype=np.float64)
        label_array = np.asarray(labels, dtype=np.int64).reshape(-1)
        if feature_matrix.ndim != 2:
            raise ValueError("features must be a 2D array.")
        if label_array.shape[0] != feature_matrix.shape[0]:
            raise ValueError("labels must match the number of feature rows.")
        if feature_matrix.shape[0] <= 0 or feature_matrix.shape[1] <= 0:
            raise ValueError("features must be non-empty.")

        self._resolve_masks(feature_matrix.shape[1])
        self.core_classifier_ = self._make_classifier(self.core_c_value, self.core_penalty)
        self.veto_classifier_ = self._make_classifier(self.veto_c_value, self.veto_penalty)
        self.core_classifier_.fit(feature_matrix[:, self._resolved_core_mask], label_array)
        self.veto_classifier_.fit(feature_matrix[:, self._resolved_veto_mask], 1 - label_array)
        self.classes_ = np.asarray([0, 1], dtype=np.int64)
        return self

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        feature_matrix = np.asarray(features, dtype=np.float64)
        core_logits = self.core_classifier_.decision_function(feature_matrix[:, self._resolved_core_mask])
        veto_tamper_logits = self.veto_classifier_.decision_function(feature_matrix[:, self._resolved_veto_mask])
        return (core_logits - float(self.veto_strength) * veto_tamper_logits).astype(np.float32, copy=False)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        logits = self.decision_function(features).astype(np.float64, copy=False)
        authentic_probabilities = GroupLassoLogisticClassifier._sigmoid(logits).astype(np.float32, copy=False)
        return np.stack([1.0 - authentic_probabilities, authentic_probabilities], axis=1).astype(
            np.float32,
            copy=False,
        )

    def predict(self, features: np.ndarray) -> np.ndarray:
        return (self.predict_proba(features)[:, 1] >= 0.5).astype(np.int64)


class GatedSplitVetoLogisticClassifier(SplitVetoLogisticClassifier):
    def __init__(
        self,
        feature_group_ids: Sequence[int],
        core_group_ids: Sequence[int],
        veto_group_ids: Sequence[int],
        core_c_value: float = 1.0,
        veto_c_value: float = 1.0,
        core_penalty: str = "l2",
        veto_penalty: str = "l2",
        veto_strength: float = 1.0,
        gate_threshold: float = 0.6,
        gate_sharpness: float = 12.0,
        class_weight: str = "balanced",
        max_iter: int = 2000,
    ) -> None:
        super().__init__(
            feature_group_ids=feature_group_ids,
            core_group_ids=core_group_ids,
            veto_group_ids=veto_group_ids,
            core_c_value=core_c_value,
            veto_c_value=veto_c_value,
            core_penalty=core_penalty,
            veto_penalty=veto_penalty,
            veto_strength=veto_strength,
            class_weight=class_weight,
            max_iter=max_iter,
        )
        self.gate_threshold = float(gate_threshold)
        self.gate_sharpness = float(gate_sharpness)

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        feature_matrix = np.asarray(features, dtype=np.float64)
        core_logits = self.core_classifier_.decision_function(feature_matrix[:, self._resolved_core_mask])
        veto_tamper_logits = self.veto_classifier_.decision_function(feature_matrix[:, self._resolved_veto_mask])
        veto_tamper_probs = GroupLassoLogisticClassifier._sigmoid(veto_tamper_logits)
        gate_logits = (veto_tamper_probs - float(self.gate_threshold)) * float(self.gate_sharpness)
        gate = GroupLassoLogisticClassifier._sigmoid(gate_logits)
        return (core_logits - float(self.veto_strength) * gate * veto_tamper_logits).astype(np.float32, copy=False)


class _SharedHiddenVetoTorchModel(torch.nn.Module):
    def __init__(
        self,
        input_dim: int,
        core_input_dim: int,
        veto_input_dim: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        self.shared = torch.nn.Linear(input_dim, hidden_dim)
        self.core_skip = torch.nn.Linear(core_input_dim, 1)
        self.core_head = torch.nn.Linear(hidden_dim, 1, bias=False)
        self.veto_skip = torch.nn.Linear(veto_input_dim, 1)
        self.veto_head = torch.nn.Linear(hidden_dim, 1, bias=False)
        self.gate_head = torch.nn.Linear(hidden_dim, 1)

    def forward(
        self,
        features: torch.Tensor,
        core_features: torch.Tensor,
        veto_features: torch.Tensor,
        veto_strength: float,
    ) -> Sequence[torch.Tensor]:
        hidden = torch.tanh(self.shared(features))
        core_logits = self.core_skip(core_features) + self.core_head(hidden)
        veto_tamper_logits = self.veto_skip(veto_features) + self.veto_head(hidden)
        gate_logits = self.gate_head(hidden)
        gate = torch.sigmoid(gate_logits)
        final_logits = core_logits - float(veto_strength) * gate * veto_tamper_logits
        return (
            final_logits.reshape(-1),
            core_logits.reshape(-1),
            veto_tamper_logits.reshape(-1),
            gate.reshape(-1),
        )


class SharedHiddenVetoMLPClassifier(BaseEstimator, ClassifierMixin):
    def __init__(
        self,
        feature_group_ids: Sequence[int],
        core_group_ids: Sequence[int],
        veto_group_ids: Sequence[int],
        hidden_dim: int = 8,
        veto_strength: float = 1.0,
        learning_rate: float = 3e-3,
        weight_decay: float = 1e-3,
        core_loss_weight: float = 0.25,
        veto_loss_weight: float = 0.5,
        class_weight: str = "balanced",
        max_epochs: int = 400,
        patience: int = 40,
        validation_fraction: float = 0.15,
        min_delta: float = 1e-4,
        grad_clip_norm: float = 5.0,
        random_state: int = 0,
    ) -> None:
        self.feature_group_ids = list(feature_group_ids)
        self.core_group_ids = list(core_group_ids)
        self.veto_group_ids = list(veto_group_ids)
        self.hidden_dim = int(hidden_dim)
        self.veto_strength = float(veto_strength)
        self.learning_rate = float(learning_rate)
        self.weight_decay = float(weight_decay)
        self.core_loss_weight = float(core_loss_weight)
        self.veto_loss_weight = float(veto_loss_weight)
        self.class_weight = str(class_weight)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.validation_fraction = float(validation_fraction)
        self.min_delta = float(min_delta)
        self.grad_clip_norm = float(grad_clip_norm)
        self.random_state = int(random_state)

    def _resolve_masks(self, n_features: int) -> None:
        feature_group_ids = np.asarray(self.feature_group_ids, dtype=np.int64).reshape(-1)
        if feature_group_ids.shape[0] != n_features:
            raise ValueError("feature_group_ids must match the number of feature columns.")
        core_group_ids = {int(value) for value in self.core_group_ids}
        veto_group_ids = {int(value) for value in self.veto_group_ids}
        if not core_group_ids:
            raise ValueError("core_group_ids must be non-empty.")
        if not veto_group_ids:
            raise ValueError("veto_group_ids must be non-empty.")
        if core_group_ids.intersection(veto_group_ids):
            raise ValueError("core_group_ids and veto_group_ids must be disjoint.")

        core_mask = np.isin(feature_group_ids, np.asarray(sorted(core_group_ids), dtype=np.int64))
        veto_mask = np.isin(feature_group_ids, np.asarray(sorted(veto_group_ids), dtype=np.int64))
        if not np.any(core_mask):
            raise ValueError("Resolved core_group_ids do not match any feature columns.")
        if not np.any(veto_mask):
            raise ValueError("Resolved veto_group_ids do not match any feature columns.")
        self._resolved_core_mask = core_mask
        self._resolved_veto_mask = veto_mask

    def _make_sample_weights(self, labels: np.ndarray) -> np.ndarray:
        if self.class_weight != "balanced":
            return np.ones(labels.shape[0], dtype=np.float32)
        label_array = np.asarray(labels, dtype=np.int64).reshape(-1)
        unique_labels, counts = np.unique(label_array, return_counts=True)
        if unique_labels.size <= 1:
            return np.ones(label_array.shape[0], dtype=np.float32)
        weight_by_label = {
            int(label): float(label_array.shape[0]) / float(unique_labels.size * count)
            for label, count in zip(unique_labels.tolist(), counts.tolist())
        }
        weights = np.asarray([weight_by_label[int(label)] for label in label_array], dtype=np.float32)
        return (weights / max(float(weights.mean()), 1e-8)).astype(np.float32, copy=False)

    def _make_internal_split(self, labels: np.ndarray) -> Sequence[np.ndarray]:
        label_array = np.asarray(labels, dtype=np.int64).reshape(-1)
        if label_array.shape[0] < 8 or self.validation_fraction <= 0.0:
            indices = np.arange(label_array.shape[0], dtype=np.int64)
            return indices, np.zeros(0, dtype=np.int64)

        rng = np.random.default_rng(self.random_state)
        train_indices: List[np.ndarray] = []
        val_indices: List[np.ndarray] = []
        for label in sorted(int(value) for value in np.unique(label_array).tolist()):
            label_indices = np.flatnonzero(label_array == label).astype(np.int64, copy=False)
            shuffled = np.asarray(label_indices, dtype=np.int64)
            rng.shuffle(shuffled)
            proposed_val_count = int(round(shuffled.shape[0] * self.validation_fraction))
            if shuffled.shape[0] >= 3:
                proposed_val_count = max(1, proposed_val_count)
            proposed_val_count = min(proposed_val_count, max(0, shuffled.shape[0] - 2))
            if proposed_val_count > 0:
                val_indices.append(shuffled[:proposed_val_count])
                train_indices.append(shuffled[proposed_val_count:])
            else:
                train_indices.append(shuffled)

        resolved_train = (
            np.concatenate(train_indices, axis=0).astype(np.int64, copy=False)
            if train_indices
            else np.arange(label_array.shape[0], dtype=np.int64)
        )
        resolved_val = (
            np.concatenate(val_indices, axis=0).astype(np.int64, copy=False)
            if val_indices
            else np.zeros(0, dtype=np.int64)
        )
        return resolved_train, resolved_val

    def _forward_numpy(self, features: np.ndarray) -> Sequence[np.ndarray]:
        feature_matrix = np.asarray(features, dtype=np.float64)
        core_features = feature_matrix[:, self._resolved_core_mask]
        veto_features = feature_matrix[:, self._resolved_veto_mask]
        hidden = np.tanh(feature_matrix @ self.shared_weight_.T.astype(np.float64) + self.shared_bias_.astype(np.float64))
        core_logits = (
            core_features @ self.core_skip_weight_.reshape(-1).astype(np.float64)
            + hidden @ self.core_head_weight_.reshape(-1).astype(np.float64)
            + float(self.core_skip_bias_[0])
        )
        veto_tamper_logits = (
            veto_features @ self.veto_skip_weight_.reshape(-1).astype(np.float64)
            + hidden @ self.veto_head_weight_.reshape(-1).astype(np.float64)
            + float(self.veto_skip_bias_[0])
        )
        gate_logits = hidden @ self.gate_head_weight_.reshape(-1).astype(np.float64) + float(self.gate_head_bias_[0])
        gate = GroupLassoLogisticClassifier._sigmoid(gate_logits)
        final_logits = core_logits - float(self.veto_strength) * gate * veto_tamper_logits
        return (
            final_logits.astype(np.float32, copy=False),
            core_logits.astype(np.float32, copy=False),
            veto_tamper_logits.astype(np.float32, copy=False),
            gate.astype(np.float32, copy=False),
        )

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "SharedHiddenVetoMLPClassifier":
        feature_matrix = np.asarray(features, dtype=np.float32)
        label_array = np.asarray(labels, dtype=np.int64).reshape(-1)
        if feature_matrix.ndim != 2:
            raise ValueError("features must be a 2D array.")
        if label_array.shape[0] != feature_matrix.shape[0]:
            raise ValueError("labels must match the number of feature rows.")
        if feature_matrix.shape[0] <= 0 or feature_matrix.shape[1] <= 0:
            raise ValueError("features must be non-empty.")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")

        self._resolve_masks(feature_matrix.shape[1])
        core_features = feature_matrix[:, self._resolved_core_mask]
        veto_features = feature_matrix[:, self._resolved_veto_mask]
        label_float = label_array.astype(np.float32, copy=False)
        sample_weights = self._make_sample_weights(label_array)
        train_indices, val_indices = self._make_internal_split(label_array)

        train_x = torch.from_numpy(feature_matrix[train_indices])
        train_core = torch.from_numpy(core_features[train_indices])
        train_veto = torch.from_numpy(veto_features[train_indices])
        train_y = torch.from_numpy(label_float[train_indices])
        train_w = torch.from_numpy(sample_weights[train_indices])

        val_x = torch.from_numpy(feature_matrix[val_indices]) if val_indices.size > 0 else None
        val_core = torch.from_numpy(core_features[val_indices]) if val_indices.size > 0 else None
        val_veto = torch.from_numpy(veto_features[val_indices]) if val_indices.size > 0 else None
        val_y = torch.from_numpy(label_float[val_indices]) if val_indices.size > 0 else None
        val_w = torch.from_numpy(sample_weights[val_indices]) if val_indices.size > 0 else None

        torch.manual_seed(self.random_state)
        model = _SharedHiddenVetoTorchModel(
            input_dim=int(feature_matrix.shape[1]),
            core_input_dim=int(core_features.shape[1]),
            veto_input_dim=int(veto_features.shape[1]),
            hidden_dim=self.hidden_dim,
        )
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        best_monitor = float("inf")
        best_epoch = 0
        patience_counter = 0

        for epoch in range(self.max_epochs):
            model.train()
            optimizer.zero_grad()
            final_logits, core_logits, veto_tamper_logits, _ = model(
                train_x,
                train_core,
                train_veto,
                veto_strength=self.veto_strength,
            )
            main_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                final_logits,
                train_y,
                weight=train_w,
            )
            core_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                core_logits,
                train_y,
                weight=train_w,
            )
            veto_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                veto_tamper_logits,
                1.0 - train_y,
                weight=train_w,
            )
            total_loss = (
                main_loss
                + float(self.core_loss_weight) * core_loss
                + float(self.veto_loss_weight) * veto_loss
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.grad_clip_norm)
            optimizer.step()

            model.eval()
            with torch.no_grad():
                if val_x is not None:
                    val_final_logits, _, _, _ = model(
                        val_x,
                        val_core,
                        val_veto,
                        veto_strength=self.veto_strength,
                    )
                    monitor = float(
                        torch.nn.functional.binary_cross_entropy_with_logits(
                            val_final_logits,
                            val_y,
                            weight=val_w,
                        ).item()
                    )
                else:
                    monitor = float(main_loss.item())

            if monitor + float(self.min_delta) < best_monitor:
                best_monitor = monitor
                best_epoch = epoch + 1
                patience_counter = 0
                best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    break

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            full_x = torch.from_numpy(feature_matrix)
            full_core = torch.from_numpy(core_features)
            full_veto = torch.from_numpy(veto_features)
            _, _, _, fitted_gate = model(
                full_x,
                full_core,
                full_veto,
                veto_strength=self.veto_strength,
            )

        self.shared_weight_ = model.shared.weight.detach().cpu().numpy().astype(np.float32, copy=False)
        self.shared_bias_ = model.shared.bias.detach().cpu().numpy().astype(np.float32, copy=False)
        self.core_skip_weight_ = model.core_skip.weight.detach().cpu().numpy().astype(np.float32, copy=False)
        self.core_skip_bias_ = model.core_skip.bias.detach().cpu().numpy().astype(np.float32, copy=False)
        self.core_head_weight_ = model.core_head.weight.detach().cpu().numpy().astype(np.float32, copy=False)
        self.veto_skip_weight_ = model.veto_skip.weight.detach().cpu().numpy().astype(np.float32, copy=False)
        self.veto_skip_bias_ = model.veto_skip.bias.detach().cpu().numpy().astype(np.float32, copy=False)
        self.veto_head_weight_ = model.veto_head.weight.detach().cpu().numpy().astype(np.float32, copy=False)
        self.gate_head_weight_ = model.gate_head.weight.detach().cpu().numpy().astype(np.float32, copy=False)
        self.gate_head_bias_ = model.gate_head.bias.detach().cpu().numpy().astype(np.float32, copy=False)
        self.classes_ = np.asarray([0, 1], dtype=np.int64)
        self.epochs_trained_ = int(best_epoch)
        self.best_internal_monitor_ = float(best_monitor)
        self.internal_train_rows_ = int(train_indices.shape[0])
        self.internal_val_rows_ = int(val_indices.shape[0])
        self.mean_gate_ = float(fitted_gate.mean().item())
        return self

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        final_logits, _, _, _ = self._forward_numpy(features)
        return final_logits.astype(np.float32, copy=False)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        logits = self.decision_function(features).astype(np.float64, copy=False)
        authentic_probabilities = GroupLassoLogisticClassifier._sigmoid(logits).astype(np.float32, copy=False)
        return np.stack([1.0 - authentic_probabilities, authentic_probabilities], axis=1).astype(
            np.float32,
            copy=False,
        )

    def predict(self, features: np.ndarray) -> np.ndarray:
        return (self.predict_proba(features)[:, 1] >= 0.5).astype(np.int64)


class _AnchoredResidualVetoTorchModel(torch.nn.Module):
    def __init__(
        self,
        input_dim: int,
        core_input_dim: int,
        veto_input_dim: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        self.shared = torch.nn.Linear(input_dim, hidden_dim)
        self.core_skip = torch.nn.Linear(core_input_dim, 1)
        self.core_head = torch.nn.Linear(hidden_dim, 1, bias=False)
        self.veto_skip = torch.nn.Linear(veto_input_dim, 1)
        self.veto_head = torch.nn.Linear(hidden_dim, 1, bias=False)
        self.gate_head = torch.nn.Linear(hidden_dim, 1)

    def forward(
        self,
        features: torch.Tensor,
        core_features: torch.Tensor,
        veto_features: torch.Tensor,
        anchor_logits: torch.Tensor,
        residual_scale: float,
        veto_strength: float,
    ) -> Sequence[torch.Tensor]:
        hidden = torch.tanh(self.shared(features))
        core_delta = self.core_skip(core_features) + self.core_head(hidden)
        veto_tamper_logits = self.veto_skip(veto_features) + self.veto_head(hidden)
        gate_logits = self.gate_head(hidden)
        gate = torch.sigmoid(gate_logits)
        residual_logits = float(residual_scale) * (core_delta - float(veto_strength) * gate * veto_tamper_logits)
        anchored_core_logits = anchor_logits.reshape(-1, 1) + float(residual_scale) * core_delta
        final_logits = anchor_logits.reshape(-1, 1) + residual_logits
        return (
            final_logits.reshape(-1),
            anchored_core_logits.reshape(-1),
            veto_tamper_logits.reshape(-1),
            gate.reshape(-1),
            residual_logits.reshape(-1),
        )


class AnchoredResidualVetoMLPClassifier(SharedHiddenVetoMLPClassifier):
    def __init__(
        self,
        feature_group_ids: Sequence[int],
        core_group_ids: Sequence[int],
        veto_group_ids: Sequence[int],
        hidden_dim: int = 4,
        anchor_c_value: float = 10.0,
        residual_scale: float = 0.1,
        veto_strength: float = 1.0,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-2,
        core_loss_weight: float = 0.25,
        veto_loss_weight: float = 0.5,
        class_weight: str = "balanced",
        max_epochs: int = 400,
        patience: int = 40,
        validation_fraction: float = 0.15,
        min_delta: float = 1e-4,
        grad_clip_norm: float = 5.0,
        random_state: int = 0,
    ) -> None:
        super().__init__(
            feature_group_ids=feature_group_ids,
            core_group_ids=core_group_ids,
            veto_group_ids=veto_group_ids,
            hidden_dim=hidden_dim,
            veto_strength=veto_strength,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            core_loss_weight=core_loss_weight,
            veto_loss_weight=veto_loss_weight,
            class_weight=class_weight,
            max_epochs=max_epochs,
            patience=patience,
            validation_fraction=validation_fraction,
            min_delta=min_delta,
            grad_clip_norm=grad_clip_norm,
            random_state=random_state,
        )
        self.anchor_c_value = float(anchor_c_value)
        self.residual_scale = float(residual_scale)

    def _make_anchor_classifier(self) -> LogisticRegression:
        return LogisticRegression(
            C=self.anchor_c_value,
            penalty="l2",
            class_weight=self.class_weight,
            max_iter=2000,
            solver="liblinear",
            random_state=self.random_state,
        )

    def _forward_numpy(self, features: np.ndarray) -> Sequence[np.ndarray]:
        feature_matrix = np.asarray(features, dtype=np.float64)
        core_features = feature_matrix[:, self._resolved_core_mask]
        veto_features = feature_matrix[:, self._resolved_veto_mask]
        anchor_logits = self.anchor_classifier_.decision_function(feature_matrix).astype(np.float64, copy=False)
        hidden = np.tanh(feature_matrix @ self.shared_weight_.T.astype(np.float64) + self.shared_bias_.astype(np.float64))
        core_delta = (
            core_features @ self.core_skip_weight_.reshape(-1).astype(np.float64)
            + hidden @ self.core_head_weight_.reshape(-1).astype(np.float64)
            + float(self.core_skip_bias_[0])
        )
        veto_tamper_logits = (
            veto_features @ self.veto_skip_weight_.reshape(-1).astype(np.float64)
            + hidden @ self.veto_head_weight_.reshape(-1).astype(np.float64)
            + float(self.veto_skip_bias_[0])
        )
        gate_logits = hidden @ self.gate_head_weight_.reshape(-1).astype(np.float64) + float(self.gate_head_bias_[0])
        gate = GroupLassoLogisticClassifier._sigmoid(gate_logits)
        residual_logits = float(self.residual_scale) * (
            core_delta - float(self.veto_strength) * gate * veto_tamper_logits
        )
        final_logits = anchor_logits + residual_logits
        return (
            final_logits.astype(np.float32, copy=False),
            anchor_logits.astype(np.float32, copy=False),
            veto_tamper_logits.astype(np.float32, copy=False),
            gate.astype(np.float32, copy=False),
            residual_logits.astype(np.float32, copy=False),
        )

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "AnchoredResidualVetoMLPClassifier":
        feature_matrix = np.asarray(features, dtype=np.float32)
        label_array = np.asarray(labels, dtype=np.int64).reshape(-1)
        if feature_matrix.ndim != 2:
            raise ValueError("features must be a 2D array.")
        if label_array.shape[0] != feature_matrix.shape[0]:
            raise ValueError("labels must match the number of feature rows.")
        if feature_matrix.shape[0] <= 0 or feature_matrix.shape[1] <= 0:
            raise ValueError("features must be non-empty.")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if self.residual_scale <= 0.0:
            raise ValueError("residual_scale must be positive.")

        self._resolve_masks(feature_matrix.shape[1])
        core_features = feature_matrix[:, self._resolved_core_mask]
        veto_features = feature_matrix[:, self._resolved_veto_mask]
        label_float = label_array.astype(np.float32, copy=False)
        sample_weights = self._make_sample_weights(label_array)

        self.anchor_classifier_ = self._make_anchor_classifier()
        self.anchor_classifier_.fit(feature_matrix, label_array)
        anchor_logits = self.anchor_classifier_.decision_function(feature_matrix).astype(np.float32, copy=False)
        self.anchor_train_metrics_ = compute_binary_metrics(
            label_array,
            GroupLassoLogisticClassifier._sigmoid(anchor_logits),
        )

        train_indices, val_indices = self._make_internal_split(label_array)
        train_x = torch.from_numpy(feature_matrix[train_indices])
        train_core = torch.from_numpy(core_features[train_indices])
        train_veto = torch.from_numpy(veto_features[train_indices])
        train_anchor = torch.from_numpy(anchor_logits[train_indices])
        train_y = torch.from_numpy(label_float[train_indices])
        train_w = torch.from_numpy(sample_weights[train_indices])

        val_x = torch.from_numpy(feature_matrix[val_indices]) if val_indices.size > 0 else None
        val_core = torch.from_numpy(core_features[val_indices]) if val_indices.size > 0 else None
        val_veto = torch.from_numpy(veto_features[val_indices]) if val_indices.size > 0 else None
        val_anchor = torch.from_numpy(anchor_logits[val_indices]) if val_indices.size > 0 else None
        val_y = torch.from_numpy(label_float[val_indices]) if val_indices.size > 0 else None
        val_w = torch.from_numpy(sample_weights[val_indices]) if val_indices.size > 0 else None

        torch.manual_seed(self.random_state)
        model = _AnchoredResidualVetoTorchModel(
            input_dim=int(feature_matrix.shape[1]),
            core_input_dim=int(core_features.shape[1]),
            veto_input_dim=int(veto_features.shape[1]),
            hidden_dim=self.hidden_dim,
        )
        for layer in [model.core_skip, model.core_head, model.veto_skip, model.veto_head, model.gate_head]:
            torch.nn.init.zeros_(layer.weight)
            if layer.bias is not None:
                torch.nn.init.zeros_(layer.bias)
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        model.eval()
        with torch.no_grad():
            if val_x is not None:
                initial_val_logits, _, _, _, _ = model(
                    val_x,
                    val_core,
                    val_veto,
                    val_anchor,
                    residual_scale=self.residual_scale,
                    veto_strength=self.veto_strength,
                )
                best_monitor = float(
                    torch.nn.functional.binary_cross_entropy_with_logits(
                        initial_val_logits,
                        val_y,
                        weight=val_w,
                    ).item()
                )
            else:
                initial_train_logits, _, _, _, _ = model(
                    train_x,
                    train_core,
                    train_veto,
                    train_anchor,
                    residual_scale=self.residual_scale,
                    veto_strength=self.veto_strength,
                )
                best_monitor = float(
                    torch.nn.functional.binary_cross_entropy_with_logits(
                        initial_train_logits,
                        train_y,
                        weight=train_w,
                    ).item()
                )
        best_epoch = 0
        patience_counter = 0

        for epoch in range(self.max_epochs):
            model.train()
            optimizer.zero_grad()
            final_logits, anchored_core_logits, veto_tamper_logits, _, _ = model(
                train_x,
                train_core,
                train_veto,
                train_anchor,
                residual_scale=self.residual_scale,
                veto_strength=self.veto_strength,
            )
            main_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                final_logits,
                train_y,
                weight=train_w,
            )
            core_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                anchored_core_logits,
                train_y,
                weight=train_w,
            )
            veto_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                veto_tamper_logits,
                1.0 - train_y,
                weight=train_w,
            )
            total_loss = (
                main_loss
                + float(self.core_loss_weight) * core_loss
                + float(self.veto_loss_weight) * veto_loss
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.grad_clip_norm)
            optimizer.step()

            model.eval()
            with torch.no_grad():
                if val_x is not None:
                    val_final_logits, _, _, _, _ = model(
                        val_x,
                        val_core,
                        val_veto,
                        val_anchor,
                        residual_scale=self.residual_scale,
                        veto_strength=self.veto_strength,
                    )
                    monitor = float(
                        torch.nn.functional.binary_cross_entropy_with_logits(
                            val_final_logits,
                            val_y,
                            weight=val_w,
                        ).item()
                    )
                else:
                    monitor = float(main_loss.item())

            if monitor + float(self.min_delta) < best_monitor:
                best_monitor = monitor
                best_epoch = epoch + 1
                patience_counter = 0
                best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    break

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            full_x = torch.from_numpy(feature_matrix)
            full_core = torch.from_numpy(core_features)
            full_veto = torch.from_numpy(veto_features)
            full_anchor = torch.from_numpy(anchor_logits)
            _, _, _, fitted_gate, fitted_residual = model(
                full_x,
                full_core,
                full_veto,
                full_anchor,
                residual_scale=self.residual_scale,
                veto_strength=self.veto_strength,
            )

        self.shared_weight_ = model.shared.weight.detach().cpu().numpy().astype(np.float32, copy=False)
        self.shared_bias_ = model.shared.bias.detach().cpu().numpy().astype(np.float32, copy=False)
        self.core_skip_weight_ = model.core_skip.weight.detach().cpu().numpy().astype(np.float32, copy=False)
        self.core_skip_bias_ = model.core_skip.bias.detach().cpu().numpy().astype(np.float32, copy=False)
        self.core_head_weight_ = model.core_head.weight.detach().cpu().numpy().astype(np.float32, copy=False)
        self.veto_skip_weight_ = model.veto_skip.weight.detach().cpu().numpy().astype(np.float32, copy=False)
        self.veto_skip_bias_ = model.veto_skip.bias.detach().cpu().numpy().astype(np.float32, copy=False)
        self.veto_head_weight_ = model.veto_head.weight.detach().cpu().numpy().astype(np.float32, copy=False)
        self.gate_head_weight_ = model.gate_head.weight.detach().cpu().numpy().astype(np.float32, copy=False)
        self.gate_head_bias_ = model.gate_head.bias.detach().cpu().numpy().astype(np.float32, copy=False)
        self.classes_ = np.asarray([0, 1], dtype=np.int64)
        self.epochs_trained_ = int(best_epoch)
        self.best_internal_monitor_ = float(best_monitor)
        self.internal_train_rows_ = int(train_indices.shape[0])
        self.internal_val_rows_ = int(val_indices.shape[0])
        self.mean_gate_ = float(fitted_gate.mean().item())
        self.mean_abs_residual_logit_ = float(fitted_residual.abs().mean().item())
        return self

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        final_logits, _, _, _, _ = self._forward_numpy(features)
        return final_logits.astype(np.float32, copy=False)


class _AnchoredMixtureVetoTorchModel(torch.nn.Module):
    def __init__(
        self,
        core_input_dim: int,
        veto_input_dim: int,
        hidden_dim: int,
    ) -> None:
        super().__init__()
        self.core_trunk = torch.nn.Linear(core_input_dim, hidden_dim)
        self.veto_trunk = torch.nn.Linear(veto_input_dim, hidden_dim)
        self.core_skip = torch.nn.Linear(core_input_dim, 1)
        self.core_head = torch.nn.Linear(hidden_dim, 1, bias=False)
        self.veto_skip = torch.nn.Linear(veto_input_dim, 1)
        self.veto_head = torch.nn.Linear(hidden_dim, 1, bias=False)
        self.veto_gate_head = torch.nn.Linear(hidden_dim, 1)
        self.mix_head = torch.nn.Linear(hidden_dim * 2 + 1, 1)

    def forward(
        self,
        core_features: torch.Tensor,
        veto_features: torch.Tensor,
        anchor_logits: torch.Tensor,
        mix_cap: float,
        veto_strength: float,
    ) -> Sequence[torch.Tensor]:
        core_hidden = torch.tanh(self.core_trunk(core_features))
        veto_hidden = torch.tanh(self.veto_trunk(veto_features))
        core_logits = self.core_skip(core_features) + self.core_head(core_hidden)
        veto_tamper_logits = self.veto_skip(veto_features) + self.veto_head(veto_hidden)
        veto_gate = torch.sigmoid(self.veto_gate_head(veto_hidden))
        structured_logits = core_logits - float(veto_strength) * veto_gate * veto_tamper_logits
        structured_probs = torch.sigmoid(structured_logits)
        anchor_probs = torch.sigmoid(anchor_logits.reshape(-1, 1))
        mix_input = torch.cat([core_hidden, veto_hidden, anchor_logits.reshape(-1, 1)], dim=1)
        mix = float(mix_cap) * torch.sigmoid(self.mix_head(mix_input))
        final_probs = torch.clamp(anchor_probs * (1.0 - mix) + structured_probs * mix, min=1e-6, max=1.0 - 1e-6)
        final_logits = torch.log(final_probs) - torch.log1p(-final_probs)
        return (
            final_logits.reshape(-1),
            structured_logits.reshape(-1),
            veto_tamper_logits.reshape(-1),
            mix.reshape(-1),
            veto_gate.reshape(-1),
            final_probs.reshape(-1),
        )


class AnchoredMixtureVetoMLPClassifier(SharedHiddenVetoMLPClassifier):
    def __init__(
        self,
        feature_group_ids: Sequence[int],
        core_group_ids: Sequence[int],
        veto_group_ids: Sequence[int],
        hidden_dim: int = 4,
        anchor_c_value: float = 10.0,
        mix_cap: float = 0.2,
        veto_strength: float = 1.0,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-2,
        structured_loss_weight: float = 0.25,
        veto_loss_weight: float = 0.5,
        mix_penalty_weight: float = 0.05,
        init_mode: str = "zero",
        initial_mix_bias: float = -4.0,
        initial_veto_gate_bias: float = -4.0,
        class_weight: str = "balanced",
        max_epochs: int = 400,
        patience: int = 40,
        validation_fraction: float = 0.15,
        min_delta: float = 1e-4,
        grad_clip_norm: float = 5.0,
        random_state: int = 0,
    ) -> None:
        super().__init__(
            feature_group_ids=feature_group_ids,
            core_group_ids=core_group_ids,
            veto_group_ids=veto_group_ids,
            hidden_dim=hidden_dim,
            veto_strength=veto_strength,
            learning_rate=learning_rate,
            weight_decay=weight_decay,
            core_loss_weight=structured_loss_weight,
            veto_loss_weight=veto_loss_weight,
            class_weight=class_weight,
            max_epochs=max_epochs,
            patience=patience,
            validation_fraction=validation_fraction,
            min_delta=min_delta,
            grad_clip_norm=grad_clip_norm,
            random_state=random_state,
        )
        self.anchor_c_value = float(anchor_c_value)
        self.mix_cap = float(mix_cap)
        self.structured_loss_weight = float(structured_loss_weight)
        self.mix_penalty_weight = float(mix_penalty_weight)
        self.init_mode = str(init_mode)
        self.initial_mix_bias = float(initial_mix_bias)
        self.initial_veto_gate_bias = float(initial_veto_gate_bias)

    def _make_anchor_classifier(self) -> LogisticRegression:
        return LogisticRegression(
            C=self.anchor_c_value,
            penalty="l2",
            class_weight=self.class_weight,
            max_iter=2000,
            solver="liblinear",
            random_state=self.random_state,
        )

    def _make_linear_probe_classifier(self) -> LogisticRegression:
        return LogisticRegression(
            C=self.anchor_c_value,
            penalty="l2",
            class_weight=self.class_weight,
            max_iter=2000,
            solver="liblinear",
            random_state=self.random_state,
        )

    def _initialize_model(
        self,
        model: _AnchoredMixtureVetoTorchModel,
        core_features: np.ndarray,
        veto_features: np.ndarray,
        labels: np.ndarray,
    ) -> None:
        torch.nn.init.zeros_(model.core_head.weight)
        torch.nn.init.zeros_(model.veto_head.weight)
        torch.nn.init.zeros_(model.veto_gate_head.weight)
        torch.nn.init.zeros_(model.mix_head.weight)

        if self.init_mode == "zero":
            for layer in [model.core_skip, model.veto_skip]:
                torch.nn.init.zeros_(layer.weight)
                if layer.bias is not None:
                    torch.nn.init.zeros_(layer.bias)
        elif self.init_mode == "linear_probe":
            core_classifier = self._make_linear_probe_classifier()
            veto_classifier = self._make_linear_probe_classifier()
            core_classifier.fit(core_features, labels)
            veto_classifier.fit(veto_features, 1 - labels)
            model.core_skip.weight.data.copy_(torch.from_numpy(core_classifier.coef_.astype(np.float32)))
            model.core_skip.bias.data.copy_(torch.from_numpy(core_classifier.intercept_.astype(np.float32)))
            model.veto_skip.weight.data.copy_(torch.from_numpy(veto_classifier.coef_.astype(np.float32)))
            model.veto_skip.bias.data.copy_(torch.from_numpy(veto_classifier.intercept_.astype(np.float32)))
            self.core_probe_train_metrics_ = compute_binary_metrics(
                labels,
                core_classifier.predict_proba(core_features)[:, 1],
            )
            self.veto_probe_train_metrics_ = compute_binary_metrics(
                1 - labels,
                veto_classifier.predict_proba(veto_features)[:, 1],
            )
        else:
            raise ValueError("init_mode must be one of {'zero', 'linear_probe'}.")

        torch.nn.init.constant_(model.veto_gate_head.bias, self.initial_veto_gate_bias)
        torch.nn.init.constant_(model.mix_head.bias, self.initial_mix_bias)

    def _forward_numpy(self, features: np.ndarray) -> Sequence[np.ndarray]:
        feature_matrix = np.asarray(features, dtype=np.float64)
        core_features = feature_matrix[:, self._resolved_core_mask]
        veto_features = feature_matrix[:, self._resolved_veto_mask]
        anchor_logits = self.anchor_classifier_.decision_function(feature_matrix).astype(np.float64, copy=False)
        core_hidden = np.tanh(core_features @ self.core_trunk_weight_.T.astype(np.float64) + self.core_trunk_bias_)
        veto_hidden = np.tanh(veto_features @ self.veto_trunk_weight_.T.astype(np.float64) + self.veto_trunk_bias_)
        core_logits = (
            core_features @ self.core_skip_weight_.reshape(-1).astype(np.float64)
            + core_hidden @ self.core_head_weight_.reshape(-1).astype(np.float64)
            + float(self.core_skip_bias_[0])
        )
        veto_tamper_logits = (
            veto_features @ self.veto_skip_weight_.reshape(-1).astype(np.float64)
            + veto_hidden @ self.veto_head_weight_.reshape(-1).astype(np.float64)
            + float(self.veto_skip_bias_[0])
        )
        veto_gate_logits = (
            veto_hidden @ self.veto_gate_head_weight_.reshape(-1).astype(np.float64) + float(self.veto_gate_head_bias_[0])
        )
        veto_gate = GroupLassoLogisticClassifier._sigmoid(veto_gate_logits)
        structured_logits = core_logits - float(self.veto_strength) * veto_gate * veto_tamper_logits
        structured_probs = GroupLassoLogisticClassifier._sigmoid(structured_logits)
        mix_inputs = np.concatenate([core_hidden, veto_hidden, anchor_logits.reshape(-1, 1)], axis=1)
        mix_logits = mix_inputs @ self.mix_head_weight_.reshape(-1).astype(np.float64) + float(self.mix_head_bias_[0])
        mix = float(self.mix_cap) * GroupLassoLogisticClassifier._sigmoid(mix_logits)
        anchor_probs = GroupLassoLogisticClassifier._sigmoid(anchor_logits)
        final_probs = np.clip(anchor_probs * (1.0 - mix) + structured_probs * mix, 1e-6, 1.0 - 1e-6)
        final_logits = np.log(final_probs) - np.log1p(-final_probs)
        return (
            final_logits.astype(np.float32, copy=False),
            structured_logits.astype(np.float32, copy=False),
            veto_tamper_logits.astype(np.float32, copy=False),
            mix.astype(np.float32, copy=False),
            veto_gate.astype(np.float32, copy=False),
            final_probs.astype(np.float32, copy=False),
        )

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "AnchoredMixtureVetoMLPClassifier":
        feature_matrix = np.asarray(features, dtype=np.float32)
        label_array = np.asarray(labels, dtype=np.int64).reshape(-1)
        if feature_matrix.ndim != 2:
            raise ValueError("features must be a 2D array.")
        if label_array.shape[0] != feature_matrix.shape[0]:
            raise ValueError("labels must match the number of feature rows.")
        if feature_matrix.shape[0] <= 0 or feature_matrix.shape[1] <= 0:
            raise ValueError("features must be non-empty.")
        if self.hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if self.mix_cap <= 0.0 or self.mix_cap > 1.0:
            raise ValueError("mix_cap must be in (0, 1].")
        if self.init_mode not in {"zero", "linear_probe"}:
            raise ValueError("init_mode must be one of {'zero', 'linear_probe'}.")

        self._resolve_masks(feature_matrix.shape[1])
        core_features = feature_matrix[:, self._resolved_core_mask]
        veto_features = feature_matrix[:, self._resolved_veto_mask]
        label_float = label_array.astype(np.float32, copy=False)
        sample_weights = self._make_sample_weights(label_array)

        self.anchor_classifier_ = self._make_anchor_classifier()
        self.anchor_classifier_.fit(feature_matrix, label_array)
        anchor_logits = self.anchor_classifier_.decision_function(feature_matrix).astype(np.float32, copy=False)
        self.anchor_train_metrics_ = compute_binary_metrics(
            label_array,
            GroupLassoLogisticClassifier._sigmoid(anchor_logits),
        )

        train_indices, val_indices = self._make_internal_split(label_array)
        train_core = torch.from_numpy(core_features[train_indices])
        train_veto = torch.from_numpy(veto_features[train_indices])
        train_anchor = torch.from_numpy(anchor_logits[train_indices])
        train_y = torch.from_numpy(label_float[train_indices])
        train_w = torch.from_numpy(sample_weights[train_indices])

        val_core = torch.from_numpy(core_features[val_indices]) if val_indices.size > 0 else None
        val_veto = torch.from_numpy(veto_features[val_indices]) if val_indices.size > 0 else None
        val_anchor = torch.from_numpy(anchor_logits[val_indices]) if val_indices.size > 0 else None
        val_y = torch.from_numpy(label_float[val_indices]) if val_indices.size > 0 else None
        val_w = torch.from_numpy(sample_weights[val_indices]) if val_indices.size > 0 else None

        torch.manual_seed(self.random_state)
        model = _AnchoredMixtureVetoTorchModel(
            core_input_dim=int(core_features.shape[1]),
            veto_input_dim=int(veto_features.shape[1]),
            hidden_dim=self.hidden_dim,
        )
        self.core_probe_train_metrics_ = None
        self.veto_probe_train_metrics_ = None
        self._initialize_model(
            model,
            core_features=core_features,
            veto_features=veto_features,
            labels=label_array,
        )

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
        )

        best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
        model.eval()
        with torch.no_grad():
            if val_core is not None:
                initial_val_logits, _, _, _, _, _ = model(
                    val_core,
                    val_veto,
                    val_anchor,
                    mix_cap=self.mix_cap,
                    veto_strength=self.veto_strength,
                )
                best_monitor = float(
                    torch.nn.functional.binary_cross_entropy_with_logits(
                        initial_val_logits,
                        val_y,
                        weight=val_w,
                    ).item()
                )
            else:
                initial_train_logits, _, _, _, _, _ = model(
                    train_core,
                    train_veto,
                    train_anchor,
                    mix_cap=self.mix_cap,
                    veto_strength=self.veto_strength,
                )
                best_monitor = float(
                    torch.nn.functional.binary_cross_entropy_with_logits(
                        initial_train_logits,
                        train_y,
                        weight=train_w,
                    ).item()
                )
        best_epoch = 0
        patience_counter = 0

        for epoch in range(self.max_epochs):
            model.train()
            optimizer.zero_grad()
            final_logits, structured_logits, veto_tamper_logits, mix, _, _ = model(
                train_core,
                train_veto,
                train_anchor,
                mix_cap=self.mix_cap,
                veto_strength=self.veto_strength,
            )
            main_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                final_logits,
                train_y,
                weight=train_w,
            )
            structured_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                structured_logits,
                train_y,
                weight=train_w,
            )
            veto_loss = torch.nn.functional.binary_cross_entropy_with_logits(
                veto_tamper_logits,
                1.0 - train_y,
                weight=train_w,
            )
            mix_penalty = (mix * train_w).mean()
            total_loss = (
                main_loss
                + float(self.structured_loss_weight) * structured_loss
                + float(self.veto_loss_weight) * veto_loss
                + float(self.mix_penalty_weight) * mix_penalty
            )
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), self.grad_clip_norm)
            optimizer.step()

            model.eval()
            with torch.no_grad():
                if val_core is not None:
                    val_final_logits, _, _, _, _, _ = model(
                        val_core,
                        val_veto,
                        val_anchor,
                        mix_cap=self.mix_cap,
                        veto_strength=self.veto_strength,
                    )
                    monitor = float(
                        torch.nn.functional.binary_cross_entropy_with_logits(
                            val_final_logits,
                            val_y,
                            weight=val_w,
                        ).item()
                    )
                else:
                    monitor = float(main_loss.item())

            if monitor + float(self.min_delta) < best_monitor:
                best_monitor = monitor
                best_epoch = epoch + 1
                patience_counter = 0
                best_state = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    break

        model.load_state_dict(best_state)
        model.eval()
        with torch.no_grad():
            full_core = torch.from_numpy(core_features)
            full_veto = torch.from_numpy(veto_features)
            full_anchor = torch.from_numpy(anchor_logits)
            _, _, _, fitted_mix, fitted_veto_gate, fitted_probs = model(
                full_core,
                full_veto,
                full_anchor,
                mix_cap=self.mix_cap,
                veto_strength=self.veto_strength,
            )
        self.core_trunk_weight_ = model.core_trunk.weight.detach().cpu().numpy().astype(np.float32, copy=False)
        self.core_trunk_bias_ = model.core_trunk.bias.detach().cpu().numpy().astype(np.float64, copy=False)
        self.veto_trunk_weight_ = model.veto_trunk.weight.detach().cpu().numpy().astype(np.float32, copy=False)
        self.veto_trunk_bias_ = model.veto_trunk.bias.detach().cpu().numpy().astype(np.float64, copy=False)
        self.core_skip_weight_ = model.core_skip.weight.detach().cpu().numpy().astype(np.float32, copy=False)
        self.core_skip_bias_ = model.core_skip.bias.detach().cpu().numpy().astype(np.float32, copy=False)
        self.core_head_weight_ = model.core_head.weight.detach().cpu().numpy().astype(np.float32, copy=False)
        self.veto_skip_weight_ = model.veto_skip.weight.detach().cpu().numpy().astype(np.float32, copy=False)
        self.veto_skip_bias_ = model.veto_skip.bias.detach().cpu().numpy().astype(np.float32, copy=False)
        self.veto_head_weight_ = model.veto_head.weight.detach().cpu().numpy().astype(np.float32, copy=False)
        self.veto_gate_head_weight_ = model.veto_gate_head.weight.detach().cpu().numpy().astype(np.float32, copy=False)
        self.veto_gate_head_bias_ = model.veto_gate_head.bias.detach().cpu().numpy().astype(np.float32, copy=False)
        self.mix_head_weight_ = model.mix_head.weight.detach().cpu().numpy().astype(np.float32, copy=False)
        self.mix_head_bias_ = model.mix_head.bias.detach().cpu().numpy().astype(np.float32, copy=False)
        self.classes_ = np.asarray([0, 1], dtype=np.int64)
        self.epochs_trained_ = int(best_epoch)
        self.best_internal_monitor_ = float(best_monitor)
        self.internal_train_rows_ = int(train_indices.shape[0])
        self.internal_val_rows_ = int(val_indices.shape[0])
        self.mean_mix_ = float(fitted_mix.mean().item())
        self.mean_veto_gate_ = float(fitted_veto_gate.mean().item())
        anchor_probs = GroupLassoLogisticClassifier._sigmoid(anchor_logits)
        self.mean_abs_probability_shift_ = float(np.mean(np.abs(fitted_probs.detach().cpu().numpy() - anchor_probs)))
        return self

    def decision_function(self, features: np.ndarray) -> np.ndarray:
        final_logits, _, _, _, _, _ = self._forward_numpy(features)
        return final_logits.astype(np.float32, copy=False)


def train_logistic_detector(
    features: np.ndarray,
    labels: np.ndarray,
    c_value: float,
    penalty: str = "l2",
    feature_scales: Optional[Sequence[float]] = None,
    class_weight: Optional[str] = "balanced",
) -> Pipeline:
    detector = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("feature_scale", FeatureScaleTransformer(feature_scales)),
            (
                "classifier",
                LogisticRegression(
                    C=c_value,
                    penalty=penalty,
                    class_weight=class_weight,
                    max_iter=2000,
                    solver="liblinear",
                    random_state=0,
                ),
            ),
        ]
    )
    detector.fit(features, labels)
    return detector


def train_group_lasso_detector(
    features: np.ndarray,
    labels: np.ndarray,
    feature_group_ids: Sequence[int],
    group_regularization_strength: float,
    feature_scales: Optional[Sequence[float]] = None,
    group_penalty_multipliers: Optional[Sequence[float]] = None,
    group_weight_mode: str = "sqrt",
    class_weight: str = "balanced",
    max_iter: int = 1000,
    tol: float = 1e-6,
) -> Pipeline:
    detector = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("feature_scale", FeatureScaleTransformer(feature_scales)),
            (
                "classifier",
                GroupLassoLogisticClassifier(
                    feature_group_ids=feature_group_ids,
                    group_regularization_strength=group_regularization_strength,
                    group_penalty_multipliers=group_penalty_multipliers,
                    group_weight_mode=group_weight_mode,
                    class_weight=class_weight,
                    max_iter=max_iter,
                    tol=tol,
                ),
            ),
        ]
    )
    detector.fit(features, labels)
    return detector


def train_split_veto_detector(
    features: np.ndarray,
    labels: np.ndarray,
    feature_group_ids: Sequence[int],
    core_group_ids: Sequence[int],
    veto_group_ids: Sequence[int],
    core_c_value: float,
    veto_c_value: float,
    core_penalty: str = "l2",
    veto_penalty: str = "l1",
    veto_strength: float = 1.0,
    feature_scales: Optional[Sequence[float]] = None,
    class_weight: str = "balanced",
) -> Pipeline:
    detector = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("feature_scale", FeatureScaleTransformer(feature_scales)),
            (
                "classifier",
                SplitVetoLogisticClassifier(
                    feature_group_ids=feature_group_ids,
                    core_group_ids=core_group_ids,
                    veto_group_ids=veto_group_ids,
                    core_c_value=core_c_value,
                    veto_c_value=veto_c_value,
                    core_penalty=core_penalty,
                    veto_penalty=veto_penalty,
                    veto_strength=veto_strength,
                    class_weight=class_weight,
                ),
            ),
        ]
    )
    detector.fit(features, labels)
    return detector


def train_gated_split_veto_detector(
    features: np.ndarray,
    labels: np.ndarray,
    feature_group_ids: Sequence[int],
    core_group_ids: Sequence[int],
    veto_group_ids: Sequence[int],
    core_c_value: float,
    veto_c_value: float,
    core_penalty: str = "l2",
    veto_penalty: str = "l2",
    veto_strength: float = 1.0,
    gate_threshold: float = 0.6,
    gate_sharpness: float = 12.0,
    feature_scales: Optional[Sequence[float]] = None,
    class_weight: str = "balanced",
) -> Pipeline:
    detector = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("feature_scale", FeatureScaleTransformer(feature_scales)),
            (
                "classifier",
                GatedSplitVetoLogisticClassifier(
                    feature_group_ids=feature_group_ids,
                    core_group_ids=core_group_ids,
                    veto_group_ids=veto_group_ids,
                    core_c_value=core_c_value,
                    veto_c_value=veto_c_value,
                    core_penalty=core_penalty,
                    veto_penalty=veto_penalty,
                    veto_strength=veto_strength,
                    gate_threshold=gate_threshold,
                    gate_sharpness=gate_sharpness,
                    class_weight=class_weight,
                ),
            ),
        ]
    )
    detector.fit(features, labels)
    return detector


def train_shared_hidden_veto_detector(
    features: np.ndarray,
    labels: np.ndarray,
    feature_group_ids: Sequence[int],
    core_group_ids: Sequence[int],
    veto_group_ids: Sequence[int],
    hidden_dim: int,
    veto_strength: float,
    learning_rate: float,
    weight_decay: float,
    core_loss_weight: float = 0.25,
    veto_loss_weight: float = 0.5,
    max_epochs: int = 400,
    patience: int = 40,
    validation_fraction: float = 0.15,
    feature_scales: Optional[Sequence[float]] = None,
    class_weight: str = "balanced",
) -> Pipeline:
    detector = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("feature_scale", FeatureScaleTransformer(feature_scales)),
            (
                "classifier",
                SharedHiddenVetoMLPClassifier(
                    feature_group_ids=feature_group_ids,
                    core_group_ids=core_group_ids,
                    veto_group_ids=veto_group_ids,
                    hidden_dim=hidden_dim,
                    veto_strength=veto_strength,
                    learning_rate=learning_rate,
                    weight_decay=weight_decay,
                    core_loss_weight=core_loss_weight,
                    veto_loss_weight=veto_loss_weight,
                    class_weight=class_weight,
                    max_epochs=max_epochs,
                    patience=patience,
                    validation_fraction=validation_fraction,
                ),
            ),
        ]
    )
    detector.fit(features, labels)
    return detector


def train_anchored_residual_veto_detector(
    features: np.ndarray,
    labels: np.ndarray,
    feature_group_ids: Sequence[int],
    core_group_ids: Sequence[int],
    veto_group_ids: Sequence[int],
    hidden_dim: int,
    anchor_c_value: float,
    residual_scale: float,
    veto_strength: float,
    learning_rate: float,
    weight_decay: float,
    core_loss_weight: float = 0.25,
    veto_loss_weight: float = 0.5,
    max_epochs: int = 400,
    patience: int = 40,
    validation_fraction: float = 0.15,
    feature_scales: Optional[Sequence[float]] = None,
    class_weight: str = "balanced",
) -> Pipeline:
    detector = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("feature_scale", FeatureScaleTransformer(feature_scales)),
            (
                "classifier",
                AnchoredResidualVetoMLPClassifier(
                    feature_group_ids=feature_group_ids,
                    core_group_ids=core_group_ids,
                    veto_group_ids=veto_group_ids,
                    hidden_dim=hidden_dim,
                    anchor_c_value=anchor_c_value,
                    residual_scale=residual_scale,
                    veto_strength=veto_strength,
                    learning_rate=learning_rate,
                    weight_decay=weight_decay,
                    core_loss_weight=core_loss_weight,
                    veto_loss_weight=veto_loss_weight,
                    class_weight=class_weight,
                    max_epochs=max_epochs,
                    patience=patience,
                    validation_fraction=validation_fraction,
                ),
            ),
        ]
    )
    detector.fit(features, labels)
    return detector


def train_anchored_mixture_veto_detector(
    features: np.ndarray,
    labels: np.ndarray,
    feature_group_ids: Sequence[int],
    core_group_ids: Sequence[int],
    veto_group_ids: Sequence[int],
    hidden_dim: int,
    anchor_c_value: float,
    mix_cap: float,
    veto_strength: float,
    learning_rate: float,
    weight_decay: float,
    structured_loss_weight: float = 0.25,
    veto_loss_weight: float = 0.5,
    mix_penalty_weight: float = 0.05,
    init_mode: str = "zero",
    initial_mix_bias: float = -4.0,
    max_epochs: int = 400,
    patience: int = 40,
    validation_fraction: float = 0.15,
    feature_scales: Optional[Sequence[float]] = None,
    class_weight: str = "balanced",
) -> Pipeline:
    detector = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("feature_scale", FeatureScaleTransformer(feature_scales)),
            (
                "classifier",
                AnchoredMixtureVetoMLPClassifier(
                    feature_group_ids=feature_group_ids,
                    core_group_ids=core_group_ids,
                    veto_group_ids=veto_group_ids,
                    hidden_dim=hidden_dim,
                    anchor_c_value=anchor_c_value,
                    mix_cap=mix_cap,
                    veto_strength=veto_strength,
                    learning_rate=learning_rate,
                    weight_decay=weight_decay,
                    structured_loss_weight=structured_loss_weight,
                    veto_loss_weight=veto_loss_weight,
                    mix_penalty_weight=mix_penalty_weight,
                    init_mode=init_mode,
                    initial_mix_bias=initial_mix_bias,
                    class_weight=class_weight,
                    max_epochs=max_epochs,
                    patience=patience,
                    validation_fraction=validation_fraction,
                ),
            ),
        ]
    )
    detector.fit(features, labels)
    return detector


def compute_binary_metrics(labels: np.ndarray, authentic_probs: np.ndarray) -> Dict[str, float]:
    predicted = (authentic_probs >= 0.5).astype(np.int64)
    labels = np.asarray(labels, dtype=np.int64).reshape(-1)
    authentic_probs = np.asarray(authentic_probs, dtype=np.float64).reshape(-1)
    metrics: Dict[str, float] = {
        "accuracy": float(accuracy_score(labels, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
        "brier_score": float(brier_score_loss(labels, authentic_probs)),
        "log_loss": float(log_loss(labels, authentic_probs, labels=[0, 1])),
        "mean_probability": float(np.mean(authentic_probs)),
    }
    try:
        metrics["roc_auc"] = float(roc_auc_score(labels, authentic_probs))
    except ValueError:
        metrics["roc_auc"] = 0.0
    return metrics


def load_detector_artifact(path: Path) -> Dict[str, Any]:
    return joblib.load(path)
