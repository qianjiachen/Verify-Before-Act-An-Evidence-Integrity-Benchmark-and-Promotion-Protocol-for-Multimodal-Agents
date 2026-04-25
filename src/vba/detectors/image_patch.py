from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image


def parse_bbox(text: str) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = (int(value) for value in text.split(","))
    return x1, y1, x2, y2


def _clamp_box(
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    width: int,
    height: int,
) -> Tuple[int, int, int, int]:
    x1 = max(0, min(x1, width - 1))
    y1 = max(0, min(y1, height - 1))
    x2 = max(x1 + 1, min(x2, width))
    y2 = max(y1 + 1, min(y2, height))
    return x1, y1, x2, y2


def _expand_bbox(
    bbox: Tuple[int, int, int, int],
    width: int,
    height: int,
    margin_ratio: float,
    min_side: int,
) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    box_width = max(1, x2 - x1)
    box_height = max(1, y2 - y1)
    margin = int(round(max(box_width, box_height) * margin_ratio))
    x1 -= margin
    y1 -= margin
    x2 += margin
    y2 += margin

    current_width = x2 - x1
    current_height = y2 - y1
    if current_width < min_side:
        pad = min_side - current_width
        x1 -= pad // 2
        x2 += pad - pad // 2
    if current_height < min_side:
        pad = min_side - current_height
        y1 -= pad // 2
        y2 += pad - pad // 2
    return _clamp_box(x1, y1, x2, y2, width=width, height=height)


def crop_bbox_region(
    image_path: Path,
    bbox: Tuple[int, int, int, int],
    margin_ratio: float = 0.15,
    min_side: int = 128,
) -> Image.Image:
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        crop_box = _expand_bbox(
            bbox,
            width=image.width,
            height=image.height,
            margin_ratio=margin_ratio,
            min_side=min_side,
        )
        return image.crop(crop_box).copy()


def _grid_boxes(
    width: int,
    height: int,
    scales: Sequence[float],
    positions: Sequence[float],
) -> List[Tuple[int, int, int, int]]:
    shorter_side = max(1, min(width, height))
    boxes: List[Tuple[int, int, int, int]] = []
    seen = set()
    for scale in scales:
        window = max(32, min(shorter_side, int(round(scale * shorter_side))))
        max_x = max(0, width - window)
        max_y = max(0, height - window)
        for x_frac in positions:
            left = int(round(max_x * x_frac))
            for y_frac in positions:
                top = int(round(max_y * y_frac))
                box = _clamp_box(left, top, left + window, top + window, width=width, height=height)
                if box not in seen:
                    seen.add(box)
                    boxes.append(box)
    return boxes


def generate_grid_crop_images(
    image_path: Path,
    scales: Sequence[float],
    positions: Sequence[float],
) -> List[Image.Image]:
    with Image.open(image_path) as source:
        image = source.convert("RGB")
        boxes = _grid_boxes(image.width, image.height, scales=scales, positions=positions)
        return [image.crop(box).copy() for box in boxes]


def aggregate_patch_authentic_probability(authentic_probabilities: Iterable[float], top_k: int) -> float:
    values = np.array(list(authentic_probabilities), dtype=np.float32)
    if values.size == 0:
        return 0.5
    tamper_scores = 1.0 - values
    effective_k = max(1, min(int(top_k), tamper_scores.size))
    top_scores = np.partition(tamper_scores, -effective_k)[-effective_k:]
    tamper_score = float(top_scores.mean())
    return max(0.0, min(1.0, 1.0 - tamper_score))


def extract_patch_authentic_probability_vectors(
    image_paths: Sequence[Path],
    detector: Any,
    extractor: Any,
    scales: Sequence[float],
    positions: Sequence[float],
    batch_size: int = 32,
    image_chunk_size: int = 16,
) -> List[np.ndarray]:
    patch_probability_vectors: List[np.ndarray] = []

    for start in range(0, len(image_paths), image_chunk_size):
        path_chunk = image_paths[start : start + image_chunk_size]
        all_crops = []
        crop_counts: List[int] = []

        for image_path in path_chunk:
            crops = generate_grid_crop_images(image_path, scales=scales, positions=positions)
            crop_counts.append(len(crops))
            all_crops.extend(crops)

        try:
            features = extractor.extract_images(all_crops, batch_size=batch_size)
        finally:
            for crop in all_crops:
                crop.close()

        patch_authentic_probs = detector.predict_proba(features)[:, 1]
        offset = 0
        for crop_count in crop_counts:
            image_patch_probs = patch_authentic_probs[offset : offset + crop_count]
            patch_probability_vectors.append(np.asarray(image_patch_probs, dtype=np.float32))
            offset += crop_count

    return patch_probability_vectors


def extract_patch_authentic_margin_vectors(
    image_paths: Sequence[Path],
    detector: Any,
    extractor: Any,
    scales: Sequence[float],
    positions: Sequence[float],
    batch_size: int = 32,
    image_chunk_size: int = 16,
) -> List[np.ndarray]:
    patch_margin_vectors: List[np.ndarray] = []

    for start in range(0, len(image_paths), image_chunk_size):
        path_chunk = image_paths[start : start + image_chunk_size]
        all_crops = []
        crop_counts: List[int] = []

        for image_path in path_chunk:
            crops = generate_grid_crop_images(image_path, scales=scales, positions=positions)
            crop_counts.append(len(crops))
            all_crops.extend(crops)

        try:
            features = extractor.extract_images(all_crops, batch_size=batch_size)
        finally:
            for crop in all_crops:
                crop.close()

        patch_authentic_margins = detector.decision_function(features)
        offset = 0
        for crop_count in crop_counts:
            image_patch_margins = patch_authentic_margins[offset : offset + crop_count]
            patch_margin_vectors.append(np.asarray(image_patch_margins, dtype=np.float32))
            offset += crop_count

    return patch_margin_vectors


def extract_patch_feature_vectors(
    image_paths: Sequence[Path],
    extractor: Any,
    scales: Sequence[float],
    positions: Sequence[float],
    batch_size: int = 32,
    image_chunk_size: int = 16,
) -> List[np.ndarray]:
    """Extract per-image patch embedding matrices using the same grid-crop scheme.

    Returns one float32 array per image with shape (num_patches, feature_dim).
    The crop ordering matches `generate_grid_crop_images` for downstream layout
    features.
    """

    patch_feature_vectors: List[np.ndarray] = []

    for start in range(0, len(image_paths), image_chunk_size):
        path_chunk = image_paths[start : start + image_chunk_size]
        all_crops = []
        crop_counts: List[int] = []

        for image_path in path_chunk:
            crops = generate_grid_crop_images(image_path, scales=scales, positions=positions)
            crop_counts.append(len(crops))
            all_crops.extend(crops)

        try:
            features = extractor.extract_images(all_crops, batch_size=batch_size)
        finally:
            for crop in all_crops:
                crop.close()

        offset = 0
        for crop_count in crop_counts:
            image_features = features[offset : offset + crop_count]
            patch_feature_vectors.append(np.asarray(image_features, dtype=np.float32))
            offset += crop_count

    return patch_feature_vectors


def build_patch_probability_feature_matrix(
    patch_probability_vectors: Sequence[np.ndarray],
    max_patch_count: Optional[int] = None,
    top_k_values: Sequence[int] = (1, 2, 3, 4, 6),
) -> Tuple[np.ndarray, List[str], int]:
    if not patch_probability_vectors:
        raise ValueError("patch_probability_vectors must not be empty.")

    resolved_patch_count = max_patch_count or max(len(vector) for vector in patch_probability_vectors)
    feature_rows: List[np.ndarray] = []
    feature_names = [f"sorted_tamper_{index:02d}" for index in range(resolved_patch_count)]
    feature_names.extend(
        [
            "auth_mean",
            "auth_std",
            "auth_min",
            "auth_max",
            "tamper_mean",
            "tamper_std",
        ]
    )
    feature_names.extend(f"top{k}_tamper_mean" for k in top_k_values)

    for authentic_probs in patch_probability_vectors:
        authentic = np.asarray(authentic_probs, dtype=np.float32).reshape(-1)
        tamper = 1.0 - authentic
        sorted_tamper = np.sort(tamper)[::-1]
        padded_tamper = np.zeros(resolved_patch_count, dtype=np.float32)
        usable = min(resolved_patch_count, sorted_tamper.shape[0])
        padded_tamper[:usable] = sorted_tamper[:usable]

        feature_values: List[float] = list(padded_tamper.tolist())
        feature_values.extend(
            [
                float(authentic.mean()),
                float(authentic.std()),
                float(authentic.min()),
                float(authentic.max()),
                float(tamper.mean()),
                float(tamper.std()),
            ]
        )
        for top_k in top_k_values:
            effective_k = min(max(1, int(top_k)), sorted_tamper.shape[0])
            feature_values.append(float(sorted_tamper[:effective_k].mean()))
        feature_rows.append(np.asarray(feature_values, dtype=np.float32))

    return np.stack(feature_rows, axis=0), feature_names, resolved_patch_count


def _build_sorted_patch_margin_feature_matrix(
    patch_margin_vectors: Sequence[np.ndarray],
    max_patch_count: Optional[int] = None,
    top_k_values: Sequence[int] = (1, 2, 3, 4, 6),
) -> Tuple[np.ndarray, List[str], int]:
    if not patch_margin_vectors:
        raise ValueError("patch_margin_vectors must not be empty.")

    resolved_patch_count = max_patch_count or max(len(vector) for vector in patch_margin_vectors)
    feature_rows: List[np.ndarray] = []
    feature_names = [f"sorted_tamper_margin_{index:02d}" for index in range(resolved_patch_count)]
    feature_names.extend(
        [
            "auth_margin_mean",
            "auth_margin_std",
            "auth_margin_min",
            "auth_margin_max",
            "tamper_margin_mean",
            "tamper_margin_std",
            "abs_margin_mean",
            "abs_margin_std",
            "abs_margin_min",
            "abs_margin_max",
        ]
    )
    feature_names.extend(f"top{k}_tamper_margin_mean" for k in top_k_values)

    for authentic_margins in patch_margin_vectors:
        authentic = np.asarray(authentic_margins, dtype=np.float32).reshape(-1)
        tamper = -authentic
        abs_margin = np.abs(authentic)
        sorted_tamper = np.sort(tamper)[::-1]
        padded_tamper = np.zeros(resolved_patch_count, dtype=np.float32)
        usable = min(resolved_patch_count, sorted_tamper.shape[0])
        padded_tamper[:usable] = sorted_tamper[:usable]

        feature_values: List[float] = list(padded_tamper.tolist())
        feature_values.extend(
            [
                float(authentic.mean()),
                float(authentic.std()),
                float(authentic.min()),
                float(authentic.max()),
                float(tamper.mean()),
                float(tamper.std()),
                float(abs_margin.mean()),
                float(abs_margin.std()),
                float(abs_margin.min()),
                float(abs_margin.max()),
            ]
        )
        for top_k in top_k_values:
            effective_k = min(max(1, int(top_k)), sorted_tamper.shape[0])
            feature_values.append(float(sorted_tamper[:effective_k].mean()))
        feature_rows.append(np.asarray(feature_values, dtype=np.float32))

    return np.stack(feature_rows, axis=0), feature_names, resolved_patch_count


def _build_margin_quantile_band_feature_matrix(
    patch_margin_vectors: Sequence[np.ndarray],
    max_patch_count: Optional[int] = None,
    quantiles: Sequence[float] = (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0),
    top_fraction_values: Sequence[float] = (0.05, 0.1, 0.2, 1.0 / 3.0),
    tamper_margin_thresholds: Sequence[float] = (0.0, 0.25, 0.5, 1.0),
    near_zero_abs_margin_thresholds: Sequence[float] = (0.1, 0.25, 0.5),
) -> Tuple[np.ndarray, List[str], int]:
    if not patch_margin_vectors:
        raise ValueError("patch_margin_vectors must not be empty.")

    resolved_patch_count = max_patch_count or max(len(vector) for vector in patch_margin_vectors)
    quantile_values = tuple(float(value) for value in quantiles)
    top_fraction_values = tuple(float(value) for value in top_fraction_values)
    tamper_margin_thresholds = tuple(float(value) for value in tamper_margin_thresholds)
    near_zero_abs_margin_thresholds = tuple(float(value) for value in near_zero_abs_margin_thresholds)

    feature_names: List[str] = []
    for prefix in ("auth_margin", "tamper_margin", "abs_margin"):
        feature_names.extend(
            f"{prefix}_q{int(round(quantile * 100)):03d}"
            for quantile in quantile_values
        )
    feature_names.extend(
        [
            "auth_margin_mean",
            "auth_margin_std",
            "tamper_margin_mean",
            "tamper_margin_std",
            "abs_margin_mean",
            "abs_margin_std",
            "tamper_iqr",
            "abs_iqr",
            "positive_tamper_fraction",
            "negative_tamper_fraction",
        ]
    )
    feature_names.extend(
        f"tamper_fraction_ge_{int(round(threshold * 100)):03d}"
        for threshold in tamper_margin_thresholds
    )
    feature_names.extend(
        f"near_zero_abs_fraction_le_{int(round(threshold * 100)):03d}"
        for threshold in near_zero_abs_margin_thresholds
    )
    feature_names.extend(
        f"topfrac_tamper_mean_{int(round(fraction * 100)):03d}"
        for fraction in top_fraction_values
    )
    feature_names.extend(
        f"topfrac_auth_mean_{int(round(fraction * 100)):03d}"
        for fraction in top_fraction_values
    )
    feature_names.extend(
        f"topfrac_abs_mean_{int(round(fraction * 100)):03d}"
        for fraction in top_fraction_values
    )

    feature_rows: List[np.ndarray] = []
    for authentic_margins in patch_margin_vectors:
        authentic = np.asarray(authentic_margins, dtype=np.float32).reshape(-1)
        if authentic.shape[0] != resolved_patch_count:
            raise ValueError(
                f"All patch vectors must share the same patch count. Expected {resolved_patch_count}, "
                f"got {authentic.shape[0]}."
            )

        tamper = -authentic
        abs_margin = np.abs(authentic)
        sorted_tamper = np.sort(tamper)[::-1]
        sorted_auth = np.sort(authentic)[::-1]
        sorted_abs = np.sort(abs_margin)[::-1]

        feature_values: List[float] = []
        for values in (authentic, tamper, abs_margin):
            feature_values.extend(
                float(np.quantile(values, quantile))
                for quantile in quantile_values
            )

        feature_values.extend(
            [
                float(authentic.mean()),
                float(authentic.std()),
                float(tamper.mean()),
                float(tamper.std()),
                float(abs_margin.mean()),
                float(abs_margin.std()),
                float(np.quantile(tamper, 0.75) - np.quantile(tamper, 0.25)),
                float(np.quantile(abs_margin, 0.75) - np.quantile(abs_margin, 0.25)),
                float((tamper >= 0.0).mean()),
                float((tamper < 0.0).mean()),
            ]
        )
        for threshold in tamper_margin_thresholds:
            feature_values.append(float((tamper >= threshold).mean()))
        for threshold in near_zero_abs_margin_thresholds:
            feature_values.append(float((abs_margin <= threshold).mean()))

        for fraction in top_fraction_values:
            effective_k = min(resolved_patch_count, max(1, int(np.ceil(resolved_patch_count * fraction))))
            feature_values.append(float(sorted_tamper[:effective_k].mean()))
        for fraction in top_fraction_values:
            effective_k = min(resolved_patch_count, max(1, int(np.ceil(resolved_patch_count * fraction))))
            feature_values.append(float(sorted_auth[:effective_k].mean()))
        for fraction in top_fraction_values:
            effective_k = min(resolved_patch_count, max(1, int(np.ceil(resolved_patch_count * fraction))))
            feature_values.append(float(sorted_abs[:effective_k].mean()))

        feature_rows.append(np.asarray(feature_values, dtype=np.float32))

    return np.stack(feature_rows, axis=0), feature_names, resolved_patch_count


def build_patch_margin_feature_matrix(
    patch_margin_vectors: Sequence[np.ndarray],
    max_patch_count: Optional[int] = None,
    top_k_values: Sequence[int] = (1, 2, 3, 4, 6),
    feature_transform: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, List[str], int]:
    transform = dict(feature_transform or {})
    if not transform:
        transform = {
            "type": "sorted_margin_distribution_with_summary",
            "top_k_values": list(top_k_values),
        }
        if max_patch_count is not None:
            transform["max_patch_count"] = int(max_patch_count)

    transform_type = str(transform.get("type", "sorted_margin_distribution_with_summary"))
    max_patch_count_value = transform.get("max_patch_count")
    resolved_max_patch_count = int(max_patch_count_value) if max_patch_count_value is not None else max_patch_count

    if transform_type == "sorted_margin_distribution_with_summary":
        resolved_top_k_values = tuple(int(value) for value in transform.get("top_k_values", top_k_values))
        return _build_sorted_patch_margin_feature_matrix(
            patch_margin_vectors,
            max_patch_count=resolved_max_patch_count,
            top_k_values=resolved_top_k_values,
        )

    if transform_type == "margin_quantile_band_profile_v1":
        quantile_values = tuple(float(value) for value in transform.get("quantiles", (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0)))
        top_fraction_values = tuple(float(value) for value in transform.get("top_fraction_values", (0.05, 0.1, 0.2, 1.0 / 3.0)))
        tamper_margin_thresholds = tuple(float(value) for value in transform.get("tamper_margin_thresholds", (0.0, 0.25, 0.5, 1.0)))
        near_zero_abs_margin_thresholds = tuple(float(value) for value in transform.get("near_zero_abs_margin_thresholds", (0.1, 0.25, 0.5)))
        return _build_margin_quantile_band_feature_matrix(
            patch_margin_vectors,
            max_patch_count=resolved_max_patch_count,
            quantiles=quantile_values,
            top_fraction_values=top_fraction_values,
            tamper_margin_thresholds=tamper_margin_thresholds,
            near_zero_abs_margin_thresholds=near_zero_abs_margin_thresholds,
        )

    if transform_type == "grid_structured_margin_layout_with_summary":
        tamper_margin_thresholds = tuple(
            float(value) for value in transform.get("tamper_margin_thresholds", (0.0, 0.5, 1.0))
        )
        grid_positions_count_value = transform.get("grid_positions_count")
        scale_count_value = transform.get("scale_count")
        return build_grid_structured_patch_margin_feature_matrix(
            patch_margin_vectors,
            max_patch_count=resolved_max_patch_count,
            grid_positions_count=int(grid_positions_count_value) if grid_positions_count_value is not None else None,
            scale_count=int(scale_count_value) if scale_count_value is not None else None,
            tamper_margin_thresholds=tamper_margin_thresholds,
        )

    if transform_type == "margin_distribution_grid_hybrid_v1":
        distribution_transform = dict(transform.get("distribution_transform", {}))
        distribution_transform.setdefault("type", "sorted_margin_distribution_with_summary")
        if resolved_max_patch_count is not None:
            distribution_transform.setdefault("max_patch_count", int(resolved_max_patch_count))

        grid_transform = dict(transform.get("grid_transform", {}))
        grid_transform.setdefault("type", "grid_structured_margin_layout_with_summary")
        if resolved_max_patch_count is not None:
            grid_transform.setdefault("max_patch_count", int(resolved_max_patch_count))

        distribution_features, distribution_feature_names, distribution_patch_count = build_patch_margin_feature_matrix(
            patch_margin_vectors,
            feature_transform=distribution_transform,
        )
        grid_features, grid_feature_names, grid_patch_count = build_patch_margin_feature_matrix(
            patch_margin_vectors,
            feature_transform=grid_transform,
        )
        if distribution_patch_count != grid_patch_count:
            raise ValueError("Hybrid patch-margin feature transform expected matching patch counts across branches.")

        feature_names = [f"dist_{name}" for name in distribution_feature_names]
        feature_names.extend(f"grid_{name}" for name in grid_feature_names)
        feature_matrix = np.concatenate([distribution_features, grid_features], axis=1).astype(np.float32, copy=False)
        return feature_matrix, feature_names, distribution_patch_count

    raise ValueError(f"Unsupported patch margin feature transform type: {transform_type}")


def build_ordered_patch_probability_feature_matrix(
    patch_probability_vectors: Sequence[np.ndarray],
    max_patch_count: Optional[int] = None,
    tamper_fraction_thresholds: Sequence[float] = (0.25, 0.50, 0.75),
) -> Tuple[np.ndarray, List[str], int]:
    if not patch_probability_vectors:
        raise ValueError("patch_probability_vectors must not be empty.")

    resolved_patch_count = max_patch_count or max(len(vector) for vector in patch_probability_vectors)
    feature_rows: List[np.ndarray] = []
    feature_names = [f"ordered_auth_{index:02d}" for index in range(resolved_patch_count)]
    feature_names.extend(f"ordered_tamper_{index:02d}" for index in range(resolved_patch_count))
    feature_names.extend(
        [
            "auth_mean",
            "auth_std",
            "auth_min",
            "auth_max",
            "tamper_mean",
            "tamper_std",
            "tamper_min",
            "tamper_max",
        ]
    )
    feature_names.extend(
        f"tamper_fraction_ge_{int(round(threshold * 100)):02d}" for threshold in tamper_fraction_thresholds
    )

    for authentic_probs in patch_probability_vectors:
        authentic = np.asarray(authentic_probs, dtype=np.float32).reshape(-1)
        tamper = 1.0 - authentic

        padded_authentic = np.zeros(resolved_patch_count, dtype=np.float32)
        padded_tamper = np.zeros(resolved_patch_count, dtype=np.float32)
        usable = min(resolved_patch_count, authentic.shape[0])
        padded_authentic[:usable] = authentic[:usable]
        padded_tamper[:usable] = tamper[:usable]

        feature_values: List[float] = list(padded_authentic.tolist())
        feature_values.extend(padded_tamper.tolist())
        feature_values.extend(
            [
                float(authentic.mean()),
                float(authentic.std()),
                float(authentic.min()),
                float(authentic.max()),
                float(tamper.mean()),
                float(tamper.std()),
                float(tamper.min()),
                float(tamper.max()),
            ]
        )
        for threshold in tamper_fraction_thresholds:
            feature_values.append(float((tamper >= float(threshold)).mean()))
        feature_rows.append(np.asarray(feature_values, dtype=np.float32))

    return np.stack(feature_rows, axis=0), feature_names, resolved_patch_count


def _infer_patch_grid_shape(
    resolved_patch_count: int,
    grid_positions_count: Optional[int] = None,
    scale_count: Optional[int] = None,
) -> Tuple[int, int]:
    if grid_positions_count is not None and scale_count is not None:
        expected_patch_count = int(grid_positions_count) ** 2 * int(scale_count)
        if expected_patch_count != resolved_patch_count:
            raise ValueError(
                f"Explicit grid shape ({scale_count} x {grid_positions_count} x {grid_positions_count}) "
                f"does not match patch count {resolved_patch_count}."
            )
        return int(grid_positions_count), int(scale_count)

    if grid_positions_count is not None:
        positions_count = int(grid_positions_count)
        cells_per_scale = positions_count * positions_count
        if resolved_patch_count % cells_per_scale != 0:
            raise ValueError(
                f"grid_positions_count={positions_count} is incompatible with patch count {resolved_patch_count}."
            )
        return positions_count, resolved_patch_count // cells_per_scale

    if scale_count is not None:
        inferred_scale_count = int(scale_count)
        if resolved_patch_count % inferred_scale_count != 0:
            raise ValueError(f"scale_count={inferred_scale_count} is incompatible with patch count {resolved_patch_count}.")
        per_scale_patch_count = resolved_patch_count // inferred_scale_count
        positions_count = int(round(np.sqrt(per_scale_patch_count)))
        if positions_count * positions_count != per_scale_patch_count:
            raise ValueError(
                f"Could not infer square grid positions from per-scale patch count {per_scale_patch_count}."
            )
        return positions_count, inferred_scale_count

    for positions_count in range(int(np.sqrt(resolved_patch_count)), 1, -1):
        cells_per_scale = positions_count * positions_count
        if resolved_patch_count % cells_per_scale == 0:
            return positions_count, resolved_patch_count // cells_per_scale

    raise ValueError(f"Could not infer patch grid shape from patch count {resolved_patch_count}.")


def _connected_component_stats(mask: np.ndarray) -> Tuple[int, int]:
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array.")

    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    component_sizes: List[int] = []

    for row in range(height):
        for col in range(width):
            if not mask[row, col] or visited[row, col]:
                continue
            stack = [(row, col)]
            visited[row, col] = True
            size = 0
            while stack:
                current_row, current_col = stack.pop()
                size += 1
                for delta_row, delta_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    next_row = current_row + delta_row
                    next_col = current_col + delta_col
                    if next_row < 0 or next_row >= height or next_col < 0 or next_col >= width:
                        continue
                    if not mask[next_row, next_col] or visited[next_row, next_col]:
                        continue
                    visited[next_row, next_col] = True
                    stack.append((next_row, next_col))
            component_sizes.append(size)

    if not component_sizes:
        return 0, 0
    return len(component_sizes), int(max(component_sizes))


def _max_block_mean(matrix: np.ndarray, block_size: int) -> float:
    height, width = matrix.shape
    if block_size <= 0:
        raise ValueError("block_size must be positive.")
    if height < block_size or width < block_size:
        return float(matrix.mean())

    best = None
    for row in range(height - block_size + 1):
        for col in range(width - block_size + 1):
            value = float(matrix[row : row + block_size, col : col + block_size].mean())
            if best is None or value > best:
                best = value
    return float(best if best is not None else matrix.mean())


def build_grid_structured_patch_margin_feature_matrix(
    patch_margin_vectors: Sequence[np.ndarray],
    max_patch_count: Optional[int] = None,
    grid_positions_count: Optional[int] = None,
    scale_count: Optional[int] = None,
    tamper_margin_thresholds: Sequence[float] = (0.0, 0.5, 1.0),
) -> Tuple[np.ndarray, List[str], int]:
    if not patch_margin_vectors:
        raise ValueError("patch_margin_vectors must not be empty.")

    resolved_patch_count = max_patch_count or max(len(vector) for vector in patch_margin_vectors)
    inferred_positions_count, inferred_scale_count = _infer_patch_grid_shape(
        resolved_patch_count=resolved_patch_count,
        grid_positions_count=grid_positions_count,
        scale_count=scale_count,
    )

    per_scale_patch_count = inferred_positions_count * inferred_positions_count
    if resolved_patch_count != inferred_scale_count * per_scale_patch_count:
        raise ValueError(
            f"Resolved patch count {resolved_patch_count} is inconsistent with inferred grid shape "
            f"{inferred_scale_count} x {inferred_positions_count} x {inferred_positions_count}."
        )

    feature_names: List[str] = []
    for scale_index in range(inferred_scale_count):
        scale_prefix = f"scale{scale_index}"
        feature_names.extend(
            [
                f"{scale_prefix}_tamper_margin_mean",
                f"{scale_prefix}_tamper_margin_std",
                f"{scale_prefix}_tamper_margin_min",
                f"{scale_prefix}_tamper_margin_max",
                f"{scale_prefix}_abs_margin_mean",
                f"{scale_prefix}_abs_margin_std",
                f"{scale_prefix}_abs_margin_max",
                f"{scale_prefix}_positive_tamper_fraction",
                f"{scale_prefix}_center_tamper_margin",
                f"{scale_prefix}_edge_tamper_margin_mean",
                f"{scale_prefix}_corner_tamper_margin_mean",
                f"{scale_prefix}_center_minus_corner_tamper_margin",
                f"{scale_prefix}_main_diag_tamper_margin_mean",
                f"{scale_prefix}_anti_diag_tamper_margin_mean",
                f"{scale_prefix}_max_2x2_tamper_margin_mean",
                f"{scale_prefix}_horiz_absdiff_mean",
                f"{scale_prefix}_vert_absdiff_mean",
                f"{scale_prefix}_sign_flip_horiz_fraction",
                f"{scale_prefix}_sign_flip_vert_fraction",
                f"{scale_prefix}_positive_mass_centroid_x",
                f"{scale_prefix}_positive_mass_centroid_y",
                f"{scale_prefix}_positive_mass_spread_x",
                f"{scale_prefix}_positive_mass_spread_y",
                f"{scale_prefix}_top1_tamper_margin",
                f"{scale_prefix}_top2_tamper_margin_mean",
                f"{scale_prefix}_top4_tamper_margin_mean",
            ]
        )
        feature_names.extend(f"{scale_prefix}_row_tamper_mean_{row_index}" for row_index in range(inferred_positions_count))
        feature_names.extend(f"{scale_prefix}_col_tamper_mean_{col_index}" for col_index in range(inferred_positions_count))
        feature_names.extend(
            f"{scale_prefix}_tamper_fraction_ge_{int(round(threshold * 100)):03d}"
            for threshold in tamper_margin_thresholds
        )
        feature_names.extend(
            f"{scale_prefix}_components_ge_{int(round(threshold * 100)):03d}"
            for threshold in tamper_margin_thresholds
        )
        feature_names.extend(
            f"{scale_prefix}_largest_component_ge_{int(round(threshold * 100)):03d}"
            for threshold in tamper_margin_thresholds
        )

    feature_names.extend(
        [
            "global_tamper_margin_mean",
            "global_tamper_margin_std",
            "global_tamper_margin_min",
            "global_tamper_margin_max",
            "global_abs_margin_mean",
            "global_abs_margin_std",
            "global_abs_margin_max",
            "global_positive_tamper_fraction",
            "global_top1_tamper_margin",
            "global_top2_tamper_margin_mean",
            "global_top6_tamper_margin_mean",
            "cross_scale_absdiff_mean",
            "cross_scale_absdiff_max",
        ]
    )
    feature_names.extend(
        f"cross_scale_cellmax_mean_scale{scale_index}" for scale_index in range(inferred_scale_count)
    )

    feature_rows: List[np.ndarray] = []
    x_coords = np.linspace(-1.0, 1.0, inferred_positions_count, dtype=np.float32)
    y_coords = np.linspace(-1.0, 1.0, inferred_positions_count, dtype=np.float32)
    x_grid = np.tile(x_coords.reshape(1, -1), (inferred_positions_count, 1))
    y_grid = np.tile(y_coords.reshape(-1, 1), (1, inferred_positions_count))

    for authentic_margins in patch_margin_vectors:
        authentic = np.asarray(authentic_margins, dtype=np.float32).reshape(-1)
        if authentic.shape[0] != resolved_patch_count:
            raise ValueError(
                f"All patch vectors must share the same patch count. Expected {resolved_patch_count}, "
                f"got {authentic.shape[0]}."
            )

        tamper = -authentic
        abs_margin = np.abs(authentic)
        tamper_maps = tamper.reshape(inferred_scale_count, inferred_positions_count, inferred_positions_count)
        abs_margin_maps = abs_margin.reshape(inferred_scale_count, inferred_positions_count, inferred_positions_count)

        feature_values: List[float] = []
        for scale_index in range(inferred_scale_count):
            tamper_map = tamper_maps[scale_index]
            abs_margin_map = abs_margin_maps[scale_index]
            flat_tamper = tamper_map.reshape(-1)
            flat_abs = abs_margin_map.reshape(-1)
            sorted_tamper = np.sort(flat_tamper)[::-1]
            row_means = tamper_map.mean(axis=1)
            col_means = tamper_map.mean(axis=0)

            center_value = float(tamper_map[inferred_positions_count // 2, inferred_positions_count // 2])
            if inferred_positions_count > 2:
                edge_values = np.asarray(
                    [
                        tamper_map[0, inferred_positions_count // 2],
                        tamper_map[inferred_positions_count // 2, 0],
                        tamper_map[inferred_positions_count // 2, inferred_positions_count - 1],
                        tamper_map[inferred_positions_count - 1, inferred_positions_count // 2],
                    ],
                    dtype=np.float32,
                )
            else:
                edge_values = flat_tamper
            corner_values = np.asarray(
                [
                    tamper_map[0, 0],
                    tamper_map[0, inferred_positions_count - 1],
                    tamper_map[inferred_positions_count - 1, 0],
                    tamper_map[inferred_positions_count - 1, inferred_positions_count - 1],
                ],
                dtype=np.float32,
            )

            positive_mass = np.clip(tamper_map, a_min=0.0, a_max=None)
            total_positive_mass = float(positive_mass.sum())
            if total_positive_mass <= 1e-8:
                centroid_x = 0.0
                centroid_y = 0.0
                spread_x = 0.0
                spread_y = 0.0
            else:
                centroid_x = float((positive_mass * x_grid).sum() / total_positive_mass)
                centroid_y = float((positive_mass * y_grid).sum() / total_positive_mass)
                spread_x = float((positive_mass * np.square(x_grid - centroid_x)).sum() / total_positive_mass)
                spread_y = float((positive_mass * np.square(y_grid - centroid_y)).sum() / total_positive_mass)

            horiz_sign_flips = 0.0
            vert_sign_flips = 0.0
            if inferred_positions_count > 1:
                horiz_sign_flips = float(
                    np.mean((tamper_map[:, 1:] >= 0.0) != (tamper_map[:, :-1] >= 0.0))
                )
                vert_sign_flips = float(
                    np.mean((tamper_map[1:, :] >= 0.0) != (tamper_map[:-1, :] >= 0.0))
                )

            feature_values.extend(
                [
                    float(flat_tamper.mean()),
                    float(flat_tamper.std()),
                    float(flat_tamper.min()),
                    float(flat_tamper.max()),
                    float(flat_abs.mean()),
                    float(flat_abs.std()),
                    float(flat_abs.max()),
                    float((flat_tamper >= 0.0).mean()),
                    center_value,
                    float(edge_values.mean()),
                    float(corner_values.mean()),
                    float(center_value - corner_values.mean()),
                    float(np.trace(tamper_map) / inferred_positions_count),
                    float(np.trace(np.fliplr(tamper_map)) / inferred_positions_count),
                    _max_block_mean(tamper_map, block_size=min(2, inferred_positions_count)),
                    float(np.abs(np.diff(tamper_map, axis=1)).mean()) if inferred_positions_count > 1 else 0.0,
                    float(np.abs(np.diff(tamper_map, axis=0)).mean()) if inferred_positions_count > 1 else 0.0,
                    horiz_sign_flips,
                    vert_sign_flips,
                    centroid_x,
                    centroid_y,
                    spread_x,
                    spread_y,
                    float(sorted_tamper[0]),
                    float(sorted_tamper[: min(2, sorted_tamper.shape[0])].mean()),
                    float(sorted_tamper[: min(4, sorted_tamper.shape[0])].mean()),
                ]
            )
            feature_values.extend(float(value) for value in row_means.tolist())
            feature_values.extend(float(value) for value in col_means.tolist())
            for threshold in tamper_margin_thresholds:
                threshold_value = float(threshold)
                mask = tamper_map >= threshold_value
                component_count, largest_component = _connected_component_stats(mask)
                feature_values.append(float(mask.mean()))
                feature_values.append(float(component_count))
                feature_values.append(float(largest_component))

        global_tamper = tamper_maps.reshape(-1)
        global_abs = abs_margin_maps.reshape(-1)
        global_sorted_tamper = np.sort(global_tamper)[::-1]

        if inferred_scale_count > 1:
            baseline = tamper_maps[0]
            cross_scale_abs_diffs = [np.abs(tamper_maps[index] - baseline) for index in range(1, inferred_scale_count)]
            cross_scale_absdiff = np.stack(cross_scale_abs_diffs, axis=0)
            cross_scale_cellmax = tamper_maps.max(axis=0)
            cross_scale_cellmax_means = [
                float(np.mean(cross_scale_cellmax - tamper_maps[index])) for index in range(inferred_scale_count)
            ]
            cross_scale_absdiff_mean = float(cross_scale_absdiff.mean())
            cross_scale_absdiff_max = float(cross_scale_absdiff.max())
        else:
            cross_scale_cellmax_means = [0.0]
            cross_scale_absdiff_mean = 0.0
            cross_scale_absdiff_max = 0.0

        feature_values.extend(
            [
                float(global_tamper.mean()),
                float(global_tamper.std()),
                float(global_tamper.min()),
                float(global_tamper.max()),
                float(global_abs.mean()),
                float(global_abs.std()),
                float(global_abs.max()),
                float((global_tamper >= 0.0).mean()),
                float(global_sorted_tamper[0]),
                float(global_sorted_tamper[: min(2, global_sorted_tamper.shape[0])].mean()),
                float(global_sorted_tamper[: min(6, global_sorted_tamper.shape[0])].mean()),
                cross_scale_absdiff_mean,
                cross_scale_absdiff_max,
            ]
        )
        feature_values.extend(cross_scale_cellmax_means)
        feature_rows.append(np.asarray(feature_values, dtype=np.float32))

    return np.stack(feature_rows, axis=0), feature_names, resolved_patch_count


def build_grid_structured_patch_feature_matrix(
    patch_probability_vectors: Sequence[np.ndarray],
    max_patch_count: Optional[int] = None,
    grid_positions_count: Optional[int] = None,
    scale_count: Optional[int] = None,
    tamper_fraction_thresholds: Sequence[float] = (0.25, 0.50, 0.75),
    component_thresholds: Sequence[float] = (0.50, 0.75),
) -> Tuple[np.ndarray, List[str], int]:
    if not patch_probability_vectors:
        raise ValueError("patch_probability_vectors must not be empty.")

    resolved_patch_count = max_patch_count or max(len(vector) for vector in patch_probability_vectors)
    inferred_positions_count, inferred_scale_count = _infer_patch_grid_shape(
        resolved_patch_count=resolved_patch_count,
        grid_positions_count=grid_positions_count,
        scale_count=scale_count,
    )

    per_scale_patch_count = inferred_positions_count * inferred_positions_count
    if resolved_patch_count != inferred_scale_count * per_scale_patch_count:
        raise ValueError(
            f"Resolved patch count {resolved_patch_count} is inconsistent with inferred grid shape "
            f"{inferred_scale_count} x {inferred_positions_count} x {inferred_positions_count}."
        )

    feature_names: List[str] = []
    for scale_index in range(inferred_scale_count):
        scale_prefix = f"scale{scale_index}"
        feature_names.extend(
            [
                f"{scale_prefix}_tamper_mean",
                f"{scale_prefix}_tamper_std",
                f"{scale_prefix}_tamper_min",
                f"{scale_prefix}_tamper_max",
                f"{scale_prefix}_center_tamper",
                f"{scale_prefix}_edge_mean",
                f"{scale_prefix}_corner_mean",
                f"{scale_prefix}_center_minus_corner",
                f"{scale_prefix}_main_diag_mean",
                f"{scale_prefix}_anti_diag_mean",
                f"{scale_prefix}_max_2x2_mean",
                f"{scale_prefix}_horiz_tv_mean",
                f"{scale_prefix}_vert_tv_mean",
                f"{scale_prefix}_centroid_x",
                f"{scale_prefix}_centroid_y",
                f"{scale_prefix}_spread_x",
                f"{scale_prefix}_spread_y",
                f"{scale_prefix}_top1_tamper",
                f"{scale_prefix}_top2_tamper_mean",
            ]
        )
        feature_names.extend(f"{scale_prefix}_row_mean_{row_index}" for row_index in range(inferred_positions_count))
        feature_names.extend(f"{scale_prefix}_col_mean_{col_index}" for col_index in range(inferred_positions_count))
        feature_names.extend(
            f"{scale_prefix}_tamper_fraction_ge_{int(round(threshold * 100)):02d}"
            for threshold in tamper_fraction_thresholds
        )
        feature_names.extend(
            f"{scale_prefix}_components_ge_{int(round(threshold * 100)):02d}"
            for threshold in component_thresholds
        )
        feature_names.extend(
            f"{scale_prefix}_largest_component_ge_{int(round(threshold * 100)):02d}"
            for threshold in component_thresholds
        )

    feature_names.extend(
        [
            "global_tamper_mean",
            "global_tamper_std",
            "global_tamper_min",
            "global_tamper_max",
            "cross_scale_absdiff_mean",
            "cross_scale_absdiff_max",
        ]
    )
    feature_names.extend(
        f"cross_scale_cellmax_mean_scale{scale_index}" for scale_index in range(inferred_scale_count)
    )

    feature_rows: List[np.ndarray] = []
    x_coords = np.linspace(-1.0, 1.0, inferred_positions_count, dtype=np.float32)
    y_coords = np.linspace(-1.0, 1.0, inferred_positions_count, dtype=np.float32)
    x_grid = np.tile(x_coords.reshape(1, -1), (inferred_positions_count, 1))
    y_grid = np.tile(y_coords.reshape(-1, 1), (1, inferred_positions_count))

    for authentic_probs in patch_probability_vectors:
        authentic = np.asarray(authentic_probs, dtype=np.float32).reshape(-1)
        if authentic.shape[0] != resolved_patch_count:
            raise ValueError(
                f"All patch vectors must share the same patch count. Expected {resolved_patch_count}, "
                f"got {authentic.shape[0]}."
            )
        tamper = 1.0 - authentic
        tamper_maps = tamper.reshape(inferred_scale_count, inferred_positions_count, inferred_positions_count)

        feature_values: List[float] = []
        for scale_index in range(inferred_scale_count):
            tamper_map = tamper_maps[scale_index]
            flat_tamper = tamper_map.reshape(-1)
            sorted_tamper = np.sort(flat_tamper)[::-1]
            row_means = tamper_map.mean(axis=1)
            col_means = tamper_map.mean(axis=0)
            center_value = float(tamper_map[inferred_positions_count // 2, inferred_positions_count // 2])
            if inferred_positions_count > 2:
                edge_values = np.asarray(
                    [
                        tamper_map[0, inferred_positions_count // 2],
                        tamper_map[inferred_positions_count // 2, 0],
                        tamper_map[inferred_positions_count // 2, inferred_positions_count - 1],
                        tamper_map[inferred_positions_count - 1, inferred_positions_count // 2],
                    ],
                    dtype=np.float32,
                )
            else:
                edge_values = flat_tamper
            corner_values = np.asarray(
                [
                    tamper_map[0, 0],
                    tamper_map[0, inferred_positions_count - 1],
                    tamper_map[inferred_positions_count - 1, 0],
                    tamper_map[inferred_positions_count - 1, inferred_positions_count - 1],
                ],
                dtype=np.float32,
            )
            total_tamper = float(flat_tamper.sum())
            if total_tamper <= 1e-8:
                centroid_x = 0.0
                centroid_y = 0.0
                spread_x = 0.0
                spread_y = 0.0
            else:
                centroid_x = float((tamper_map * x_grid).sum() / total_tamper)
                centroid_y = float((tamper_map * y_grid).sum() / total_tamper)
                spread_x = float((tamper_map * np.square(x_grid - centroid_x)).sum() / total_tamper)
                spread_y = float((tamper_map * np.square(y_grid - centroid_y)).sum() / total_tamper)

            feature_values.extend(
                [
                    float(flat_tamper.mean()),
                    float(flat_tamper.std()),
                    float(flat_tamper.min()),
                    float(flat_tamper.max()),
                    center_value,
                    float(edge_values.mean()),
                    float(corner_values.mean()),
                    float(center_value - corner_values.mean()),
                    float(np.trace(tamper_map) / inferred_positions_count),
                    float(np.trace(np.fliplr(tamper_map)) / inferred_positions_count),
                    _max_block_mean(tamper_map, block_size=min(2, inferred_positions_count)),
                    float(np.abs(np.diff(tamper_map, axis=1)).mean()) if inferred_positions_count > 1 else 0.0,
                    float(np.abs(np.diff(tamper_map, axis=0)).mean()) if inferred_positions_count > 1 else 0.0,
                    centroid_x,
                    centroid_y,
                    spread_x,
                    spread_y,
                    float(sorted_tamper[0]),
                    float(sorted_tamper[: min(2, sorted_tamper.shape[0])].mean()),
                ]
            )
            feature_values.extend(float(value) for value in row_means.tolist())
            feature_values.extend(float(value) for value in col_means.tolist())
            for threshold in tamper_fraction_thresholds:
                feature_values.append(float((flat_tamper >= float(threshold)).mean()))
            for threshold in component_thresholds:
                component_count, largest_component = _connected_component_stats(tamper_map >= float(threshold))
                feature_values.append(float(component_count))
                feature_values.append(float(largest_component))

        global_tamper = tamper_maps.reshape(-1)
        if inferred_scale_count > 1:
            baseline = tamper_maps[0]
            cross_scale_abs_diffs = [np.abs(tamper_maps[index] - baseline) for index in range(1, inferred_scale_count)]
            cross_scale_absdiff = np.stack(cross_scale_abs_diffs, axis=0)
            cross_scale_cellmax = tamper_maps.max(axis=0)
            cross_scale_cellmax_means = [
                float(np.mean(cross_scale_cellmax - tamper_maps[index])) for index in range(inferred_scale_count)
            ]
            cross_scale_absdiff_mean = float(cross_scale_absdiff.mean())
            cross_scale_absdiff_max = float(cross_scale_absdiff.max())
        else:
            cross_scale_cellmax_means = [0.0]
            cross_scale_absdiff_mean = 0.0
            cross_scale_absdiff_max = 0.0

        feature_values.extend(
            [
                float(global_tamper.mean()),
                float(global_tamper.std()),
                float(global_tamper.min()),
                float(global_tamper.max()),
                cross_scale_absdiff_mean,
                cross_scale_absdiff_max,
            ]
        )
        feature_values.extend(cross_scale_cellmax_means)
        feature_rows.append(np.asarray(feature_values, dtype=np.float32))

    return np.stack(feature_rows, axis=0), feature_names, resolved_patch_count


def build_patch_embedding_feature_matrix(
    patch_feature_vectors: Sequence[np.ndarray],
    feature_transform: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, List[str], int]:
    """Build an image-level feature matrix from per-image patch embeddings.

    This is intended as a "richer than probability-only" alternative to the
    patch-probability summaries. The default transform aggregates frozen
    ResNet18 patch embeddings with global stats plus light layout signals.
    """

    if not patch_feature_vectors:
        raise ValueError("patch_feature_vectors must not be empty.")

    transform = dict(feature_transform or {})
    transform_type = str(transform.get("type", "embedding_summary_v1"))

    # We expect a fixed patch count across images given fixed (scales, positions).
    resolved_patch_count = max(int(vector.shape[0]) for vector in patch_feature_vectors)
    feature_dim = int(np.asarray(patch_feature_vectors[0]).shape[1]) if patch_feature_vectors[0].ndim == 2 else 0
    if feature_dim <= 0:
        raise ValueError("Patch feature vectors must be 2D arrays with shape (patches, feature_dim).")

    if transform_type == "embedding_summary_structure_v1":
        summary_transform = dict(transform)
        summary_transform["type"] = "embedding_summary_v1"
        structure_transform = dict(transform)
        structure_transform["type"] = "embedding_structure_v1"

        summary_features, summary_feature_names, summary_patch_count = build_patch_embedding_feature_matrix(
            patch_feature_vectors,
            feature_transform=summary_transform,
        )
        structure_features, structure_feature_names, structure_patch_count = build_patch_embedding_feature_matrix(
            patch_feature_vectors,
            feature_transform=structure_transform,
        )
        if summary_patch_count != structure_patch_count:
            raise ValueError(
                "Embedding hybrid feature transform expected matching patch counts from summary and structure branches."
            )
        feature_names = [f"summary_{name}" for name in summary_feature_names]
        feature_names.extend(f"structure_{name}" for name in structure_feature_names)
        feature_matrix = np.concatenate([summary_features, structure_features], axis=1).astype(np.float32, copy=False)
        return feature_matrix, feature_names, summary_patch_count

    if transform_type == "embedding_summary_v1":
        include_min_max = bool(transform.get("include_min_max", True))
        include_per_scale = bool(transform.get("include_per_scale", True))
        include_adjacency = bool(transform.get("include_adjacency", True))

        grid_positions_count_value = transform.get("grid_positions_count")
        scale_count_value = transform.get("scale_count")
        grid_positions_count = int(grid_positions_count_value) if grid_positions_count_value is not None else None
        scale_count = int(scale_count_value) if scale_count_value is not None else None

        feature_names: List[str] = []
        feature_names.extend(f"emb_mean_{index:03d}" for index in range(feature_dim))
        feature_names.extend(f"emb_std_{index:03d}" for index in range(feature_dim))
        if include_min_max:
            feature_names.extend(f"emb_min_{index:03d}" for index in range(feature_dim))
            feature_names.extend(f"emb_max_{index:03d}" for index in range(feature_dim))

        inferred_positions_count = None
        inferred_scale_count = None
        if include_per_scale and grid_positions_count is not None and scale_count is not None:
            inferred_positions_count, inferred_scale_count = _infer_patch_grid_shape(
                resolved_patch_count=resolved_patch_count,
                grid_positions_count=grid_positions_count,
                scale_count=scale_count,
            )
            per_scale_patch_count = inferred_positions_count * inferred_positions_count
            if resolved_patch_count != inferred_scale_count * per_scale_patch_count:
                raise ValueError(
                    f"Resolved patch count {resolved_patch_count} is inconsistent with inferred grid shape "
                    f"{inferred_scale_count} x {inferred_positions_count} x {inferred_positions_count}."
                )

            for scale_index in range(inferred_scale_count):
                feature_names.extend(f"scale{scale_index}_emb_mean_{index:03d}" for index in range(feature_dim))
                feature_names.extend(f"scale{scale_index}_emb_std_{index:03d}" for index in range(feature_dim))

            if inferred_scale_count > 1:
                for scale_index in range(1, inferred_scale_count):
                    feature_names.extend(
                        f"scale0_minus_scale{scale_index}_emb_mean_{index:03d}" for index in range(feature_dim)
                    )

            if include_adjacency:
                for scale_index in range(inferred_scale_count):
                    feature_names.append(f"scale{scale_index}_emb_horiz_adj_l2_mean")
                    feature_names.append(f"scale{scale_index}_emb_vert_adj_l2_mean")
                if inferred_scale_count > 1:
                    for scale_index in range(1, inferred_scale_count):
                        feature_names.append(f"scale0_minus_scale{scale_index}_emb_cell_l2_mean")

        feature_rows: List[np.ndarray] = []
        for patch_features in patch_feature_vectors:
            patch_features = np.asarray(patch_features, dtype=np.float32)
            if patch_features.ndim != 2:
                raise ValueError("Each patch feature entry must have shape (patches, feature_dim).")
            if int(patch_features.shape[0]) != resolved_patch_count:
                raise ValueError(
                    f"All images must share the same patch count. Expected {resolved_patch_count}, got {int(patch_features.shape[0])}."
                )
            if int(patch_features.shape[1]) != feature_dim:
                raise ValueError(
                    f"All images must share the same feature dim. Expected {feature_dim}, got {int(patch_features.shape[1])}."
                )

            values: List[np.ndarray] = []
            values.append(patch_features.mean(axis=0))
            values.append(patch_features.std(axis=0))
            if include_min_max:
                values.append(patch_features.min(axis=0))
                values.append(patch_features.max(axis=0))

            if inferred_positions_count is not None and inferred_scale_count is not None:
                grid = patch_features.reshape(
                    inferred_scale_count,
                    inferred_positions_count,
                    inferred_positions_count,
                    feature_dim,
                )
                scale_means = grid.reshape(inferred_scale_count, -1, feature_dim).mean(axis=1)
                scale_stds = grid.reshape(inferred_scale_count, -1, feature_dim).std(axis=1)
                values.extend(scale_means)
                values.extend(scale_stds)

                if inferred_scale_count > 1:
                    baseline = scale_means[0]
                    for scale_index in range(1, inferred_scale_count):
                        values.append(baseline - scale_means[scale_index])

                if include_adjacency:
                    scalars: List[float] = []
                    for scale_index in range(inferred_scale_count):
                        scale_grid = grid[scale_index]
                        if inferred_positions_count > 1:
                            horiz = scale_grid[:, 1:, :] - scale_grid[:, :-1, :]
                            vert = scale_grid[1:, :, :] - scale_grid[:-1, :, :]
                            scalars.append(float(np.linalg.norm(horiz, axis=-1).mean()))
                            scalars.append(float(np.linalg.norm(vert, axis=-1).mean()))
                        else:
                            scalars.append(0.0)
                            scalars.append(0.0)

                    if inferred_scale_count > 1:
                        baseline_grid = grid[0]
                        for scale_index in range(1, inferred_scale_count):
                            diff = baseline_grid - grid[scale_index]
                            scalars.append(float(np.linalg.norm(diff, axis=-1).mean()))

                    values.append(np.asarray(scalars, dtype=np.float32))

            feature_rows.append(np.concatenate(values, axis=0).astype(np.float32, copy=False))

        return np.stack(feature_rows, axis=0), feature_names, resolved_patch_count

    if transform_type == "embedding_structure_v1":
        grid_positions_count_value = transform.get("grid_positions_count")
        scale_count_value = transform.get("scale_count")
        if grid_positions_count_value is None or scale_count_value is None:
            raise ValueError("embedding_structure_v1 requires grid_positions_count and scale_count in feature_transform.")

        grid_positions_count = int(grid_positions_count_value)
        scale_count = int(scale_count_value)
        inferred_positions_count, inferred_scale_count = _infer_patch_grid_shape(
            resolved_patch_count=resolved_patch_count,
            grid_positions_count=grid_positions_count,
            scale_count=scale_count,
        )
        per_scale_patch_count = inferred_positions_count * inferred_positions_count
        if resolved_patch_count != inferred_scale_count * per_scale_patch_count:
            raise ValueError(
                f"Resolved patch count {resolved_patch_count} is inconsistent with inferred grid shape "
                f"{inferred_scale_count} x {inferred_positions_count} x {inferred_positions_count}."
            )

        top_k_outliers = int(transform.get("top_k_outliers", 3))
        top_k_outliers = max(1, min(top_k_outliers, per_scale_patch_count))

        feature_names: List[str] = [
            "pair_l2_mean",
            "pair_l2_std",
            "pair_l2_min",
            "pair_l2_max",
            "pair_l2_median",
            "pair_l2_p90",
            "outlier_l2_mean",
            "outlier_l2_std",
            "outlier_l2_min",
            "outlier_l2_max",
            "outlier_l2_top1",
            "outlier_l2_top2_mean",
            "outlier_l2_top3_mean",
            "cluster_min_fraction",
            "cluster_sep_l2",
            "cluster_within0_l2_mean",
            "cluster_within1_l2_mean",
            "cluster_sep_over_within",
            "cross_scale_cell_l2_mean",
            "cross_scale_cell_l2_max",
        ]
        for scale_index in range(inferred_scale_count):
            feature_names.extend(
                [
                    f"scale{scale_index}_outlier_l2_mean",
                    f"scale{scale_index}_outlier_l2_max",
                    f"scale{scale_index}_outlier_topk_components",
                    f"scale{scale_index}_outlier_topk_largest_component",
                    f"scale{scale_index}_cluster_minority_components",
                    f"scale{scale_index}_cluster_minority_largest_component",
                    f"scale{scale_index}_emb_horiz_adj_l2_mean",
                    f"scale{scale_index}_emb_vert_adj_l2_mean",
                ]
            )

        feature_rows: List[np.ndarray] = []
        for patch_features in patch_feature_vectors:
            patch_features = np.asarray(patch_features, dtype=np.float32)
            if patch_features.ndim != 2:
                raise ValueError("Each patch feature entry must have shape (patches, feature_dim).")
            if int(patch_features.shape[0]) != resolved_patch_count:
                raise ValueError(
                    f"All images must share the same patch count. Expected {resolved_patch_count}, got {int(patch_features.shape[0])}."
                )
            if int(patch_features.shape[1]) != feature_dim:
                raise ValueError(
                    f"All images must share the same feature dim. Expected {feature_dim}, got {int(patch_features.shape[1])}."
                )

            # Pairwise embedding distances between all patches.
            norms = np.sum(np.square(patch_features), axis=1)
            dist2 = norms.reshape(-1, 1) + norms.reshape(1, -1) - 2.0 * (patch_features @ patch_features.T)
            dist2 = np.maximum(dist2, 0.0)
            iu = np.triu_indices(resolved_patch_count, k=1)
            pair_l2 = np.sqrt(dist2[iu] + 1e-8).astype(np.float32)

            # Outlierness as distance to the per-image mean embedding.
            mu = patch_features.mean(axis=0, dtype=np.float32)
            dev = patch_features - mu.reshape(1, -1)
            outlier_l2 = np.sqrt(np.sum(np.square(dev), axis=1) + 1e-8).astype(np.float32)
            sorted_outlier = np.sort(outlier_l2)[::-1]
            top2 = float(sorted_outlier[: min(2, sorted_outlier.shape[0])].mean())
            top3 = float(sorted_outlier[: min(3, sorted_outlier.shape[0])].mean())

            # 2-cluster separation using the farthest pair as prototypes.
            farthest_index = int(np.argmax(pair_l2))
            proto_i = int(iu[0][farthest_index])
            proto_j = int(iu[1][farthest_index])
            proto_dist2 = dist2[proto_i, proto_j]
            dist2_i = dist2[proto_i]
            dist2_j = dist2[proto_j]
            assignment = (dist2_j < dist2_i).astype(np.int64)  # 0 means closer to proto_i, 1 to proto_j
            count0 = int((assignment == 0).sum())
            count1 = int((assignment == 1).sum())
            min_fraction = float(min(count0, count1) / float(resolved_patch_count))

            center0 = patch_features[assignment == 0].mean(axis=0) if count0 else patch_features[proto_i]
            center1 = patch_features[assignment == 1].mean(axis=0) if count1 else patch_features[proto_j]
            sep_l2 = float(np.sqrt(np.sum(np.square(center0 - center1)) + 1e-8))
            within0 = float(
                np.sqrt(np.sum(np.square(patch_features[assignment == 0] - center0.reshape(1, -1)), axis=1) + 1e-8).mean()
            ) if count0 else 0.0
            within1 = float(
                np.sqrt(np.sum(np.square(patch_features[assignment == 1] - center1.reshape(1, -1)), axis=1) + 1e-8).mean()
            ) if count1 else 0.0
            sep_over_within = float(sep_l2 / max(1e-6, within0 + within1))

            grid = patch_features.reshape(
                inferred_scale_count,
                inferred_positions_count,
                inferred_positions_count,
                feature_dim,
            )
            outlier_map = outlier_l2.reshape(inferred_scale_count, inferred_positions_count, inferred_positions_count)
            assignment_map = assignment.reshape(inferred_scale_count, inferred_positions_count, inferred_positions_count)

            # Cross-scale cellwise embedding consistency.
            if inferred_scale_count > 1:
                baseline = grid[0]
                cross_diffs = []
                for scale_index in range(1, inferred_scale_count):
                    diff = baseline - grid[scale_index]
                    cross_diffs.append(np.sqrt(np.sum(np.square(diff), axis=-1) + 1e-8))
                cross_stack = np.stack(cross_diffs, axis=0)
                cross_scale_cell_mean = float(cross_stack.mean())
                cross_scale_cell_max = float(cross_stack.max())
            else:
                cross_scale_cell_mean = 0.0
                cross_scale_cell_max = 0.0

            values: List[float] = [
                float(pair_l2.mean()),
                float(pair_l2.std()),
                float(pair_l2.min()),
                float(pair_l2.max()),
                float(np.median(pair_l2)),
                float(np.quantile(pair_l2, 0.90)),
                float(outlier_l2.mean()),
                float(outlier_l2.std()),
                float(outlier_l2.min()),
                float(outlier_l2.max()),
                float(sorted_outlier[0]),
                top2,
                top3,
                min_fraction,
                sep_l2,
                within0,
                within1,
                sep_over_within,
                cross_scale_cell_mean,
                cross_scale_cell_max,
            ]

            # Per-scale contiguity and adjacency signals.
            minority_label = 0 if count0 <= count1 else 1
            for scale_index in range(inferred_scale_count):
                scale_outlier = outlier_map[scale_index].reshape(-1)
                scale_sorted = np.sort(scale_outlier)[::-1]
                kth = float(scale_sorted[min(top_k_outliers - 1, scale_sorted.shape[0] - 1)])
                outlier_mask = (outlier_map[scale_index] >= kth)
                outlier_components, outlier_largest = _connected_component_stats(outlier_mask)

                minority_mask = assignment_map[scale_index] == minority_label
                minority_components, minority_largest = _connected_component_stats(minority_mask)

                scale_grid = grid[scale_index]
                if inferred_positions_count > 1:
                    horiz = scale_grid[:, 1:, :] - scale_grid[:, :-1, :]
                    vert = scale_grid[1:, :, :] - scale_grid[:-1, :, :]
                    horiz_adj = float(np.linalg.norm(horiz, axis=-1).mean())
                    vert_adj = float(np.linalg.norm(vert, axis=-1).mean())
                else:
                    horiz_adj = 0.0
                    vert_adj = 0.0

                values.extend(
                    [
                        float(scale_outlier.mean()),
                        float(scale_outlier.max()),
                        float(outlier_components),
                        float(outlier_largest),
                        float(minority_components),
                        float(minority_largest),
                        horiz_adj,
                        vert_adj,
                    ]
                )

            feature_rows.append(np.asarray(values, dtype=np.float32))

        return np.stack(feature_rows, axis=0), feature_names, resolved_patch_count

    raise ValueError(f"Unsupported patch embedding transform type: {transform_type}")


def _build_selective_projected_embedding_feature_matrix(
    patch_probability_vectors: Sequence[np.ndarray],
    patch_feature_vectors: Sequence[np.ndarray],
    resolved_patch_count: int,
    transform: Dict[str, Any],
) -> Tuple[np.ndarray, List[str]]:
    if not patch_feature_vectors:
        raise ValueError("patch_feature_vectors must not be empty.")
    if len(patch_probability_vectors) != len(patch_feature_vectors):
        raise ValueError(
            "Joint selective projection transform expected matching row counts for probability and embedding inputs."
        )

    projection_mean = np.asarray(transform.get("projection_mean"), dtype=np.float32)
    projection_components = np.asarray(transform.get("projection_components"), dtype=np.float32)
    if projection_mean.ndim != 1:
        raise ValueError("joint_selective_projection_probability_embedding_v1 requires a 1D projection_mean.")
    if projection_components.ndim != 2 or projection_components.shape[0] <= 0:
        raise ValueError(
            "joint_selective_projection_probability_embedding_v1 requires a 2D projection_components array."
        )

    top_k_values = tuple(int(value) for value in transform.get("top_k_values", (2, 4)))
    top_k_values = tuple(sorted({max(1, value) for value in top_k_values}))
    include_global_mean = bool(transform.get("include_global_mean", True))
    include_tamper_weighted_std = bool(transform.get("include_tamper_weighted_std", True))
    include_authentic_weighted_mean = bool(transform.get("include_authentic_weighted_mean", True))
    include_uncertainty_weighted_mean = bool(transform.get("include_uncertainty_weighted_mean", True))
    include_scale_tamper_weighted_means = bool(transform.get("include_scale_tamper_weighted_means", True))

    projected_dim = int(projection_components.shape[0])
    input_feature_dim = int(projection_components.shape[1])
    if int(projection_mean.shape[0]) != input_feature_dim:
        raise ValueError(
            "joint_selective_projection_probability_embedding_v1 requires projection_mean and "
            "projection_components to share the same input dimension."
        )

    inferred_positions_count = None
    inferred_scale_count = None
    if include_scale_tamper_weighted_means:
        grid_positions_count_value = transform.get("grid_positions_count")
        scale_count_value = transform.get("scale_count")
        if grid_positions_count_value is None or scale_count_value is None:
            raise ValueError(
                "joint_selective_projection_probability_embedding_v1 requires grid_positions_count and "
                "scale_count when include_scale_tamper_weighted_means is enabled."
            )
        inferred_positions_count, inferred_scale_count = _infer_patch_grid_shape(
            resolved_patch_count=resolved_patch_count,
            grid_positions_count=int(grid_positions_count_value),
            scale_count=int(scale_count_value),
        )

    def _weighted_projected_stats(
        features: np.ndarray,
        weights: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        weights = np.asarray(weights, dtype=np.float32).reshape(-1)
        weights = np.clip(weights, a_min=0.0, a_max=None)
        total = float(weights.sum())
        if total <= 1e-8:
            zeros = np.zeros(features.shape[1], dtype=np.float32)
            return zeros, zeros
        normalized = weights / total
        mean = (features * normalized.reshape(-1, 1)).sum(axis=0)
        centered = features - mean.reshape(1, -1)
        var = (np.square(centered) * normalized.reshape(-1, 1)).sum(axis=0)
        std = np.sqrt(np.maximum(var, 0.0) + 1e-8)
        return mean.astype(np.float32, copy=False), std.astype(np.float32, copy=False)

    def _topk_projected_mean(features: np.ndarray, scores: np.ndarray, top_k: int) -> np.ndarray:
        effective_k = min(max(1, int(top_k)), int(features.shape[0]))
        indices = np.argsort(np.asarray(scores, dtype=np.float32).reshape(-1))[::-1][:effective_k]
        return features[indices].mean(axis=0).astype(np.float32, copy=False)

    projected_feature_names: List[str] = []
    if include_global_mean:
        projected_feature_names.extend(f"global_proj_mean_{index:02d}" for index in range(projected_dim))
    projected_feature_names.extend(f"tamper_weighted_proj_mean_{index:02d}" for index in range(projected_dim))
    if include_tamper_weighted_std:
        projected_feature_names.extend(f"tamper_weighted_proj_std_{index:02d}" for index in range(projected_dim))
    if include_authentic_weighted_mean:
        projected_feature_names.extend(f"auth_weighted_proj_mean_{index:02d}" for index in range(projected_dim))
    if include_uncertainty_weighted_mean:
        projected_feature_names.extend(f"uncertain_weighted_proj_mean_{index:02d}" for index in range(projected_dim))
    for top_k in top_k_values:
        projected_feature_names.extend(f"top{top_k}_tamper_proj_mean_{index:02d}" for index in range(projected_dim))
    projected_feature_names.extend(f"top{top_k_values[0]}_auth_proj_mean_{index:02d}" for index in range(projected_dim))
    if include_uncertainty_weighted_mean:
        projected_feature_names.extend(
            f"top{top_k_values[0]}_uncertain_proj_mean_{index:02d}" for index in range(projected_dim)
        )
    if include_scale_tamper_weighted_means and inferred_scale_count is not None:
        for scale_index in range(inferred_scale_count):
            projected_feature_names.extend(
                f"scale{scale_index}_tamper_weighted_proj_mean_{index:02d}" for index in range(projected_dim)
            )
        if inferred_scale_count > 1:
            for scale_index in range(1, inferred_scale_count):
                projected_feature_names.extend(
                    f"scale0_minus_scale{scale_index}_tamper_weighted_proj_mean_{index:02d}"
                    for index in range(projected_dim)
                )

    projected_rows: List[np.ndarray] = []
    projection_mean_row = projection_mean.reshape(1, -1)
    projection_components_t = projection_components.T

    for patch_probs, patch_features in zip(patch_probability_vectors, patch_feature_vectors):
        authentic = np.asarray(patch_probs, dtype=np.float32).reshape(-1)
        features = np.asarray(patch_features, dtype=np.float32)
        if features.ndim != 2:
            raise ValueError("Each patch feature entry must have shape (patches, feature_dim).")
        if int(features.shape[0]) != resolved_patch_count:
            raise ValueError(
                "Joint selective projection transform expected matching patch counts between probability "
                "and embedding branches."
            )
        if int(features.shape[1]) != input_feature_dim:
            raise ValueError(
                f"All images must share the same embedding dim. Expected {input_feature_dim}, got {int(features.shape[1])}."
            )

        projected = (features - projection_mean_row) @ projection_components_t
        projected = np.asarray(projected, dtype=np.float32)

        tamper = 1.0 - authentic
        uncertainty = np.clip(1.0 - 2.0 * np.abs(authentic - 0.5), a_min=0.0, a_max=1.0)

        values: List[np.ndarray] = []
        if include_global_mean:
            values.append(projected.mean(axis=0).astype(np.float32, copy=False))

        tamper_mean, tamper_std = _weighted_projected_stats(projected, tamper)
        values.append(tamper_mean)
        if include_tamper_weighted_std:
            values.append(tamper_std)

        if include_authentic_weighted_mean:
            auth_mean, _ = _weighted_projected_stats(projected, authentic)
            values.append(auth_mean)
        if include_uncertainty_weighted_mean:
            uncertain_mean, _ = _weighted_projected_stats(projected, uncertainty)
            values.append(uncertain_mean)

        for top_k in top_k_values:
            values.append(_topk_projected_mean(projected, tamper, top_k))

        values.append(_topk_projected_mean(projected, authentic, top_k_values[0]))
        if include_uncertainty_weighted_mean:
            values.append(_topk_projected_mean(projected, uncertainty, top_k_values[0]))

        if include_scale_tamper_weighted_means and inferred_positions_count is not None and inferred_scale_count is not None:
            grid = projected.reshape(
                inferred_scale_count,
                inferred_positions_count * inferred_positions_count,
                projected_dim,
            )
            tamper_grid = tamper.reshape(inferred_scale_count, inferred_positions_count * inferred_positions_count)
            scale_means: List[np.ndarray] = []
            for scale_index in range(inferred_scale_count):
                scale_mean, _ = _weighted_projected_stats(grid[scale_index], tamper_grid[scale_index])
                scale_means.append(scale_mean)
                values.append(scale_mean)
            if inferred_scale_count > 1:
                baseline = scale_means[0]
                for scale_index in range(1, inferred_scale_count):
                    values.append((baseline - scale_means[scale_index]).astype(np.float32, copy=False))

        projected_rows.append(np.concatenate(values, axis=0).astype(np.float32, copy=False))

    return np.stack(projected_rows, axis=0), projected_feature_names


def _build_margin_embedding_contrast_feature_matrix(
    patch_feature_vectors: Sequence[np.ndarray],
    patch_margin_vectors: Sequence[np.ndarray],
    resolved_patch_count: int,
    transform: Dict[str, Any],
) -> Tuple[np.ndarray, List[str]]:
    if not patch_feature_vectors:
        raise ValueError("patch_feature_vectors must not be empty.")
    if len(patch_feature_vectors) != len(patch_margin_vectors):
        raise ValueError(
            "Joint margin embedding contrast transform expected matching row counts for embeddings and margins."
        )

    top_k_values = tuple(int(value) for value in transform.get("top_k_values", (2, 4, 6)))
    top_k_values = tuple(sorted({max(1, value) for value in top_k_values}))
    margin_temperature = float(transform.get("margin_temperature", 1.0))
    if margin_temperature <= 0.0:
        raise ValueError("joint_margin_embedding_contrast_profile_v1 requires margin_temperature > 0.")

    include_scale_contrast = bool(transform.get("include_scale_contrast", True))
    include_adjacency_contrast = bool(transform.get("include_adjacency_contrast", True))

    inferred_positions_count = None
    inferred_scale_count = None
    if include_scale_contrast or include_adjacency_contrast:
        grid_positions_count_value = transform.get("grid_positions_count")
        scale_count_value = transform.get("scale_count")
        if grid_positions_count_value is None or scale_count_value is None:
            raise ValueError(
                "joint_margin_embedding_contrast_profile_v1 requires grid_positions_count and scale_count "
                "when scale or adjacency contrast is enabled."
            )
        inferred_positions_count, inferred_scale_count = _infer_patch_grid_shape(
            resolved_patch_count=resolved_patch_count,
            grid_positions_count=int(grid_positions_count_value),
            scale_count=int(scale_count_value),
        )

    def _weighted_embedding_stats(features: np.ndarray, weights: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        weights = np.asarray(weights, dtype=np.float32).reshape(-1)
        weights = np.clip(weights, a_min=0.0, a_max=None)
        total = float(weights.sum())
        if total <= 1e-8:
            zeros = np.zeros(features.shape[1], dtype=np.float32)
            return zeros, zeros
        normalized = weights / total
        mean = (features * normalized.reshape(-1, 1)).sum(axis=0)
        centered = features - mean.reshape(1, -1)
        var = (np.square(centered) * normalized.reshape(-1, 1)).sum(axis=0)
        std = np.sqrt(np.maximum(var, 0.0) + 1e-8)
        return mean.astype(np.float32, copy=False), std.astype(np.float32, copy=False)

    def _safe_cosine(x: np.ndarray, y: np.ndarray) -> float:
        denom = float(np.linalg.norm(x) * np.linalg.norm(y))
        if denom <= 1e-8:
            return 0.0
        return float(np.dot(x, y) / denom)

    def _topk_radius(features: np.ndarray, weights: np.ndarray, top_k: int) -> float:
        effective_k = min(max(1, int(top_k)), int(features.shape[0]))
        indices = np.argsort(np.asarray(weights, dtype=np.float32).reshape(-1))[::-1][:effective_k]
        selected = np.asarray(features[indices], dtype=np.float32)
        centroid = selected.mean(axis=0)
        return float(np.linalg.norm(selected - centroid.reshape(1, -1), axis=1).mean())

    def _weighted_adjacent_distance(grid: np.ndarray, weight_grid: np.ndarray, axis: int) -> float:
        if axis == 0:
            diffs = grid[1:, :, :] - grid[:-1, :, :]
            weights = 0.5 * (weight_grid[1:, :] + weight_grid[:-1, :])
        else:
            diffs = grid[:, 1:, :] - grid[:, :-1, :]
            weights = 0.5 * (weight_grid[:, 1:] + weight_grid[:, :-1])
        flat_weights = np.asarray(weights, dtype=np.float32).reshape(-1)
        flat_diffs = np.linalg.norm(np.asarray(diffs, dtype=np.float32), axis=-1).reshape(-1)
        total = float(flat_weights.sum())
        if total <= 1e-8:
            return 0.0
        return float((flat_diffs * flat_weights).sum() / total)

    feature_dim = int(np.asarray(patch_feature_vectors[0], dtype=np.float32).shape[1])
    if feature_dim <= 0:
        raise ValueError("Patch feature vectors must be 2D arrays with shape (patches, feature_dim).")

    feature_names: List[str] = [
        "tamper_mean_norm",
        "auth_mean_norm",
        "uncertain_mean_norm",
        "tamper_auth_mean_l2",
        "tamper_uncertain_mean_l2",
        "auth_uncertain_mean_l2",
        "tamper_auth_mean_cosine",
        "tamper_uncertain_mean_cosine",
        "auth_uncertain_mean_cosine",
        "tamper_std_mean",
        "tamper_std_max",
        "auth_std_mean",
        "auth_std_max",
        "uncertain_std_mean",
        "uncertain_std_max",
        "tamper_weight_mean",
        "tamper_weight_max",
        "uncertainty_weight_mean",
        "tamper_weight_positive_fraction",
    ]
    feature_names.extend(f"top{k}_tamper_embedding_radius" for k in top_k_values)
    feature_names.append(f"top{top_k_values[0]}_auth_embedding_radius")
    feature_names.append(f"top{top_k_values[0]}_uncertain_embedding_radius")

    if include_scale_contrast and inferred_scale_count is not None:
        for scale_index in range(inferred_scale_count):
            feature_names.extend(
                [
                    f"scale{scale_index}_tamper_mean_norm",
                    f"scale{scale_index}_tamper_std_mean",
                ]
            )
        if inferred_scale_count > 1:
            for scale_index in range(1, inferred_scale_count):
                feature_names.append(f"scale0_minus_scale{scale_index}_tamper_mean_l2")

    if include_adjacency_contrast and inferred_scale_count is not None:
        for scale_index in range(inferred_scale_count):
            feature_names.extend(
                [
                    f"scale{scale_index}_tamper_horiz_adj_l2",
                    f"scale{scale_index}_tamper_vert_adj_l2",
                ]
            )

    feature_rows: List[np.ndarray] = []
    for patch_features, patch_margins in zip(patch_feature_vectors, patch_margin_vectors):
        features = np.asarray(patch_features, dtype=np.float32)
        authentic_margins = np.asarray(patch_margins, dtype=np.float32).reshape(-1)
        if features.ndim != 2:
            raise ValueError("Each patch feature entry must have shape (patches, feature_dim).")
        if int(features.shape[0]) != resolved_patch_count:
            raise ValueError(
                "Joint margin embedding contrast transform expected matching patch counts between "
                "embedding and margin branches."
            )
        if int(features.shape[1]) != feature_dim:
            raise ValueError(
                f"All images must share the same feature dim. Expected {feature_dim}, got {int(features.shape[1])}."
            )

        tamper_logits = -authentic_margins / margin_temperature
        tamper_weights = 1.0 / (1.0 + np.exp(-tamper_logits))
        authentic_weights = 1.0 - tamper_weights
        uncertainty_weights = np.exp(-np.abs(authentic_margins) / margin_temperature)

        tamper_mean, tamper_std = _weighted_embedding_stats(features, tamper_weights)
        auth_mean, auth_std = _weighted_embedding_stats(features, authentic_weights)
        uncertain_mean, uncertain_std = _weighted_embedding_stats(features, uncertainty_weights)

        values: List[float] = [
            float(np.linalg.norm(tamper_mean)),
            float(np.linalg.norm(auth_mean)),
            float(np.linalg.norm(uncertain_mean)),
            float(np.linalg.norm(tamper_mean - auth_mean)),
            float(np.linalg.norm(tamper_mean - uncertain_mean)),
            float(np.linalg.norm(auth_mean - uncertain_mean)),
            _safe_cosine(tamper_mean, auth_mean),
            _safe_cosine(tamper_mean, uncertain_mean),
            _safe_cosine(auth_mean, uncertain_mean),
            float(tamper_std.mean()),
            float(tamper_std.max()),
            float(auth_std.mean()),
            float(auth_std.max()),
            float(uncertain_std.mean()),
            float(uncertain_std.max()),
            float(tamper_weights.mean()),
            float(tamper_weights.max()),
            float(uncertainty_weights.mean()),
            float((tamper_weights >= 0.5).mean()),
        ]
        for top_k in top_k_values:
            values.append(_topk_radius(features, tamper_weights, top_k))
        values.append(_topk_radius(features, authentic_weights, top_k_values[0]))
        values.append(_topk_radius(features, uncertainty_weights, top_k_values[0]))

        if inferred_positions_count is not None and inferred_scale_count is not None:
            if include_scale_contrast:
                feature_grid = features.reshape(
                    inferred_scale_count,
                    inferred_positions_count * inferred_positions_count,
                    feature_dim,
                )
                tamper_grid = tamper_weights.reshape(
                    inferred_scale_count,
                    inferred_positions_count * inferred_positions_count,
                )
                scale_means: List[np.ndarray] = []
                for scale_index in range(inferred_scale_count):
                    scale_mean, scale_std = _weighted_embedding_stats(feature_grid[scale_index], tamper_grid[scale_index])
                    scale_means.append(scale_mean)
                    values.extend(
                        [
                            float(np.linalg.norm(scale_mean)),
                            float(scale_std.mean()),
                        ]
                    )
                if inferred_scale_count > 1:
                    baseline = scale_means[0]
                    for scale_index in range(1, inferred_scale_count):
                        values.append(float(np.linalg.norm(baseline - scale_means[scale_index])))

            if include_adjacency_contrast:
                feature_grid = features.reshape(
                    inferred_scale_count,
                    inferred_positions_count,
                    inferred_positions_count,
                    feature_dim,
                )
                tamper_map = tamper_weights.reshape(
                    inferred_scale_count,
                    inferred_positions_count,
                    inferred_positions_count,
                )
                for scale_index in range(inferred_scale_count):
                    values.extend(
                        [
                            _weighted_adjacent_distance(feature_grid[scale_index], tamper_map[scale_index], axis=1),
                            _weighted_adjacent_distance(feature_grid[scale_index], tamper_map[scale_index], axis=0),
                        ]
                    )

        feature_rows.append(np.asarray(values, dtype=np.float32))

    return np.stack(feature_rows, axis=0), feature_names


def _build_margin_embedding_spectral_feature_matrix(
    patch_feature_vectors: Sequence[np.ndarray],
    patch_margin_vectors: Sequence[np.ndarray],
    resolved_patch_count: int,
    transform: Dict[str, Any],
) -> Tuple[np.ndarray, List[str]]:
    if not patch_feature_vectors:
        raise ValueError("patch_feature_vectors must not be empty.")
    if len(patch_feature_vectors) != len(patch_margin_vectors):
        raise ValueError(
            "Joint margin embedding spectral transform expected matching row counts for embeddings and margins."
        )

    margin_temperature = float(transform.get("margin_temperature", 1.0))
    if margin_temperature <= 0.0:
        raise ValueError("joint_margin_embedding_spectral_profile_v1 requires margin_temperature > 0.")

    include_scale_spectral = bool(transform.get("include_scale_spectral", True))

    inferred_positions_count = None
    inferred_scale_count = None
    if include_scale_spectral:
        grid_positions_count_value = transform.get("grid_positions_count")
        scale_count_value = transform.get("scale_count")
        if grid_positions_count_value is None or scale_count_value is None:
            raise ValueError(
                "joint_margin_embedding_spectral_profile_v1 requires grid_positions_count and scale_count "
                "when include_scale_spectral is enabled."
            )
        inferred_positions_count, inferred_scale_count = _infer_patch_grid_shape(
            resolved_patch_count=resolved_patch_count,
            grid_positions_count=int(grid_positions_count_value),
            scale_count=int(scale_count_value),
        )

    def _weighted_spectral_summary(
        features: np.ndarray,
        weights: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        weights = np.asarray(weights, dtype=np.float32).reshape(-1)
        weights = np.clip(weights, a_min=0.0, a_max=None)
        total = float(weights.sum())
        if total <= 1e-8:
            zeros = np.zeros(9, dtype=np.float32)
            return zeros, np.zeros(features.shape[1], dtype=np.float32)

        normalized = weights / total
        mean = (features * normalized.reshape(-1, 1)).sum(axis=0)
        centered = features - mean.reshape(1, -1)
        weighted_centered = centered * np.sqrt(normalized.reshape(-1, 1))

        _, singular_values, vh = np.linalg.svd(weighted_centered, full_matrices=False)
        singular_values = np.asarray(singular_values, dtype=np.float32)
        energy = np.square(singular_values, dtype=np.float32)
        trace = float(energy.sum())
        if trace <= 1e-8:
            zeros = np.zeros(9, dtype=np.float32)
            return zeros, np.zeros(features.shape[1], dtype=np.float32)

        probs = energy / trace
        spectral_entropy = float(-(probs * np.log(probs + 1e-8)).sum())
        effective_rank = float(np.exp(spectral_entropy))
        top1 = float(singular_values[0]) if singular_values.size >= 1 else 0.0
        top2 = float(singular_values[1]) if singular_values.size >= 2 else 0.0
        top4_mean = float(singular_values[: min(4, singular_values.size)].mean()) if singular_values.size else 0.0
        energy_top1_frac = float(energy[0] / trace) if energy.size >= 1 else 0.0
        energy_top2_frac = float(energy[: min(2, energy.size)].sum() / trace)
        energy_top4_frac = float(energy[: min(4, energy.size)].sum() / trace)
        mean_singular = float(singular_values.mean()) if singular_values.size else 0.0
        principal_direction = np.asarray(vh[0], dtype=np.float32) if vh.shape[0] >= 1 else np.zeros(features.shape[1], dtype=np.float32)

        summary = np.asarray(
            [
                top1,
                top2,
                top4_mean,
                energy_top1_frac,
                energy_top2_frac,
                energy_top4_frac,
                effective_rank,
                spectral_entropy,
                trace,
                mean_singular,
            ],
            dtype=np.float32,
        )
        return summary, principal_direction

    def _principal_abs_cosine(x: np.ndarray, y: np.ndarray) -> float:
        denom = float(np.linalg.norm(x) * np.linalg.norm(y))
        if denom <= 1e-8:
            return 0.0
        return float(abs(np.dot(x, y) / denom))

    feature_names: List[str] = []
    for label in ("tamper", "auth", "uncertain"):
        feature_names.extend(
            [
                f"{label}_spec_top1_sv",
                f"{label}_spec_top2_sv",
                f"{label}_spec_top4_mean_sv",
                f"{label}_spec_energy_top1_frac",
                f"{label}_spec_energy_top2_frac",
                f"{label}_spec_energy_top4_frac",
                f"{label}_spec_effective_rank",
                f"{label}_spec_entropy",
                f"{label}_spec_trace",
                f"{label}_spec_mean_sv",
            ]
        )
    feature_names.extend(
        [
            "tamper_auth_principal_abs_cosine",
            "tamper_uncertain_principal_abs_cosine",
            "auth_uncertain_principal_abs_cosine",
            "tamper_minus_auth_trace",
            "tamper_minus_auth_effective_rank",
            "tamper_minus_auth_energy_top1_frac",
            "tamper_minus_uncertain_trace",
            "tamper_minus_uncertain_effective_rank",
            "auth_minus_uncertain_trace",
            "auth_minus_uncertain_effective_rank",
        ]
    )
    if include_scale_spectral and inferred_scale_count is not None:
        for scale_index in range(inferred_scale_count):
            feature_names.extend(
                [
                    f"scale{scale_index}_tamper_spec_energy_top1_frac",
                    f"scale{scale_index}_tamper_spec_effective_rank",
                    f"scale{scale_index}_tamper_spec_trace",
                ]
            )
        if inferred_scale_count > 1:
            for scale_index in range(1, inferred_scale_count):
                feature_names.extend(
                    [
                        f"scale0_minus_scale{scale_index}_tamper_spec_energy_top1_frac",
                        f"scale0_minus_scale{scale_index}_tamper_spec_effective_rank",
                        f"scale0_minus_scale{scale_index}_tamper_spec_trace",
                    ]
                )

    feature_rows: List[np.ndarray] = []
    for patch_features, patch_margins in zip(patch_feature_vectors, patch_margin_vectors):
        features = np.asarray(patch_features, dtype=np.float32)
        authentic_margins = np.asarray(patch_margins, dtype=np.float32).reshape(-1)
        if features.ndim != 2:
            raise ValueError("Each patch feature entry must have shape (patches, feature_dim).")
        if int(features.shape[0]) != resolved_patch_count:
            raise ValueError(
                "Joint margin embedding spectral transform expected matching patch counts between "
                "embedding and margin branches."
            )

        tamper_weights = 1.0 / (1.0 + np.exp(authentic_margins / margin_temperature))
        authentic_weights = 1.0 - tamper_weights
        uncertainty_weights = np.exp(-np.abs(authentic_margins) / margin_temperature)

        tamper_summary, tamper_pc = _weighted_spectral_summary(features, tamper_weights)
        auth_summary, auth_pc = _weighted_spectral_summary(features, authentic_weights)
        uncertain_summary, uncertain_pc = _weighted_spectral_summary(features, uncertainty_weights)

        values: List[float] = []
        values.extend(float(value) for value in tamper_summary)
        values.extend(float(value) for value in auth_summary)
        values.extend(float(value) for value in uncertain_summary)
        values.extend(
            [
                _principal_abs_cosine(tamper_pc, auth_pc),
                _principal_abs_cosine(tamper_pc, uncertain_pc),
                _principal_abs_cosine(auth_pc, uncertain_pc),
                float(tamper_summary[8] - auth_summary[8]),
                float(tamper_summary[6] - auth_summary[6]),
                float(tamper_summary[3] - auth_summary[3]),
                float(tamper_summary[8] - uncertain_summary[8]),
                float(tamper_summary[6] - uncertain_summary[6]),
                float(auth_summary[8] - uncertain_summary[8]),
                float(auth_summary[6] - uncertain_summary[6]),
            ]
        )

        if include_scale_spectral and inferred_positions_count is not None and inferred_scale_count is not None:
            feature_grid = features.reshape(
                inferred_scale_count,
                inferred_positions_count * inferred_positions_count,
                features.shape[1],
            )
            tamper_grid = tamper_weights.reshape(
                inferred_scale_count,
                inferred_positions_count * inferred_positions_count,
            )
            scale_summaries: List[np.ndarray] = []
            for scale_index in range(inferred_scale_count):
                scale_summary, _ = _weighted_spectral_summary(feature_grid[scale_index], tamper_grid[scale_index])
                scale_summaries.append(scale_summary)
                values.extend(
                    [
                        float(scale_summary[3]),
                        float(scale_summary[6]),
                        float(scale_summary[8]),
                    ]
                )
            if inferred_scale_count > 1:
                baseline = scale_summaries[0]
                for scale_index in range(1, inferred_scale_count):
                    current = scale_summaries[scale_index]
                    values.extend(
                        [
                            float(baseline[3] - current[3]),
                            float(baseline[6] - current[6]),
                            float(baseline[8] - current[8]),
                        ]
                    )

        feature_rows.append(np.asarray(values, dtype=np.float32))

    return np.stack(feature_rows, axis=0), feature_names


def _build_margin_embedding_neighbor_graph_feature_matrix(
    patch_feature_vectors: Sequence[np.ndarray],
    patch_margin_vectors: Sequence[np.ndarray],
    resolved_patch_count: int,
    transform: Dict[str, Any],
) -> Tuple[np.ndarray, List[str]]:
    if not patch_feature_vectors:
        raise ValueError("patch_feature_vectors must not be empty.")
    if len(patch_feature_vectors) != len(patch_margin_vectors):
        raise ValueError(
            "Joint margin embedding neighbor graph transform expected matching row counts for embeddings and margins."
        )

    top_k_values = tuple(int(value) for value in transform.get("top_k_values", (2, 4, 6)))
    top_k_values = tuple(sorted({max(2, value) for value in top_k_values}))
    pairwise_similarity_thresholds = tuple(
        float(value) for value in transform.get("pairwise_similarity_thresholds", (0.35, 0.5, 0.7))
    )
    pairwise_similarity_thresholds = tuple(sorted(set(pairwise_similarity_thresholds)))
    margin_temperature = float(transform.get("margin_temperature", 1.0))
    if margin_temperature <= 0.0:
        raise ValueError("joint_margin_embedding_neighbor_graph_profile_v1 requires margin_temperature > 0.")

    include_diagonal_edges = bool(transform.get("include_diagonal_edges", True))
    include_cross_scale_edges = bool(transform.get("include_cross_scale_edges", True))

    grid_positions_count_value = transform.get("grid_positions_count")
    scale_count_value = transform.get("scale_count")
    if grid_positions_count_value is None or scale_count_value is None:
        raise ValueError(
            "joint_margin_embedding_neighbor_graph_profile_v1 requires grid_positions_count and scale_count."
        )
    inferred_positions_count, inferred_scale_count = _infer_patch_grid_shape(
        resolved_patch_count=resolved_patch_count,
        grid_positions_count=int(grid_positions_count_value),
        scale_count=int(scale_count_value),
    )
    per_scale_patch_count = inferred_positions_count * inferred_positions_count

    def _weighted_summary(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        weights = np.asarray(weights, dtype=np.float32).reshape(-1)
        if values.size == 0:
            return np.zeros(4, dtype=np.float32)
        weights = np.clip(weights, a_min=0.0, a_max=None)
        total = float(weights.sum())
        if total <= 1e-8:
            mean = float(values.mean())
            std = float(values.std())
        else:
            normalized = weights / total
            mean = float((values * normalized).sum())
            std = float(np.sqrt(np.maximum((np.square(values - mean) * normalized).sum(), 0.0)))
        return np.asarray([mean, std, float(values.min()), float(values.max())], dtype=np.float32)

    def _weighted_mean_and_max(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        weights = np.asarray(weights, dtype=np.float32).reshape(-1)
        if values.size == 0:
            return np.zeros(2, dtype=np.float32)
        weights = np.clip(weights, a_min=0.0, a_max=None)
        total = float(weights.sum())
        if total <= 1e-8:
            return np.asarray([float(values.mean()), float(values.max())], dtype=np.float32)
        normalized = weights / total
        return np.asarray([float((values * normalized).sum()), float(values.max())], dtype=np.float32)

    def _build_local_node_relation(values: np.ndarray, edge_pairs: Sequence[Tuple[int, int]], node_count: int) -> np.ndarray:
        sums = np.zeros(node_count, dtype=np.float32)
        counts = np.zeros(node_count, dtype=np.float32)
        for (left, right), value in zip(edge_pairs, np.asarray(values, dtype=np.float32).reshape(-1)):
            sums[left] += value
            sums[right] += value
            counts[left] += 1.0
            counts[right] += 1.0
        local = np.zeros(node_count, dtype=np.float32)
        valid = counts > 0.0
        local[valid] = sums[valid] / counts[valid]
        return local

    def _component_stats(similarity_matrix: np.ndarray, threshold: float) -> Tuple[float, float]:
        node_count = int(similarity_matrix.shape[0])
        if node_count <= 0:
            return 0.0, 0.0
        adjacency = np.asarray(similarity_matrix >= float(threshold), dtype=bool)
        np.fill_diagonal(adjacency, True)
        visited = np.zeros(node_count, dtype=bool)
        component_sizes: List[int] = []
        for start in range(node_count):
            if visited[start]:
                continue
            stack = [start]
            visited[start] = True
            size = 0
            while stack:
                current = stack.pop()
                size += 1
                neighbors = np.where(adjacency[current])[0]
                for neighbor in neighbors.tolist():
                    if visited[neighbor]:
                        continue
                    visited[neighbor] = True
                    stack.append(int(neighbor))
            component_sizes.append(size)
        if not component_sizes:
            return 0.0, 0.0
        return float(len(component_sizes)), float(max(component_sizes) / node_count)

    def _laplacian_summary(similarity_matrix: np.ndarray) -> np.ndarray:
        node_count = int(similarity_matrix.shape[0])
        if node_count <= 1:
            return np.zeros(4, dtype=np.float32)
        weights = np.clip(np.asarray(similarity_matrix, dtype=np.float32), a_min=0.0, a_max=None)
        np.fill_diagonal(weights, 0.0)
        degree = weights.sum(axis=1)
        if float(degree.sum()) <= 1e-8:
            return np.zeros(4, dtype=np.float32)
        inv_sqrt_degree = 1.0 / np.sqrt(np.maximum(degree, 1e-8))
        normalized = inv_sqrt_degree.reshape(-1, 1) * weights * inv_sqrt_degree.reshape(1, -1)
        laplacian = np.eye(node_count, dtype=np.float32) - normalized
        eigenvalues = np.clip(np.linalg.eigvalsh(laplacian).astype(np.float32, copy=False), a_min=0.0, a_max=None)
        fiedler = float(eigenvalues[1]) if eigenvalues.size >= 2 else 0.0
        return np.asarray(
            [
                fiedler,
                float(eigenvalues.max()) if eigenvalues.size else 0.0,
                float(eigenvalues.mean()) if eigenvalues.size else 0.0,
                float((eigenvalues <= 1e-4).sum()),
            ],
            dtype=np.float32,
        )

    within_scale_edges: List[Tuple[int, int]] = []
    horizontal_edges: List[Tuple[int, int]] = []
    vertical_edges: List[Tuple[int, int]] = []
    diagonal_edges: List[Tuple[int, int]] = []
    cross_scale_edges: List[Tuple[int, int]] = []
    per_scale_edges: List[List[Tuple[int, int]]] = [[] for _ in range(inferred_scale_count)]

    for scale_index in range(inferred_scale_count):
        scale_offset = scale_index * per_scale_patch_count
        for row_index in range(inferred_positions_count):
            for col_index in range(inferred_positions_count):
                current = scale_offset + row_index * inferred_positions_count + col_index
                if col_index + 1 < inferred_positions_count:
                    edge = (current, current + 1)
                    horizontal_edges.append(edge)
                    within_scale_edges.append(edge)
                    per_scale_edges[scale_index].append(edge)
                if row_index + 1 < inferred_positions_count:
                    edge = (current, current + inferred_positions_count)
                    vertical_edges.append(edge)
                    within_scale_edges.append(edge)
                    per_scale_edges[scale_index].append(edge)
                if include_diagonal_edges and row_index + 1 < inferred_positions_count and col_index + 1 < inferred_positions_count:
                    edge = (current, current + inferred_positions_count + 1)
                    diagonal_edges.append(edge)
                    within_scale_edges.append(edge)
                    per_scale_edges[scale_index].append(edge)
                if include_diagonal_edges and row_index + 1 < inferred_positions_count and col_index - 1 >= 0:
                    edge = (current, current + inferred_positions_count - 1)
                    diagonal_edges.append(edge)
                    within_scale_edges.append(edge)
                    per_scale_edges[scale_index].append(edge)

    if include_cross_scale_edges and inferred_scale_count > 1:
        for left_scale in range(inferred_scale_count - 1):
            for right_scale in range(left_scale + 1, inferred_scale_count):
                left_offset = left_scale * per_scale_patch_count
                right_offset = right_scale * per_scale_patch_count
                for patch_index in range(per_scale_patch_count):
                    cross_scale_edges.append((left_offset + patch_index, right_offset + patch_index))

    feature_names: List[str] = [
        "all_edge_similarity_mean",
        "all_edge_similarity_std",
        "all_edge_similarity_min",
        "all_edge_similarity_max",
        "tamper_edge_similarity_mean",
        "tamper_edge_similarity_std",
        "tamper_edge_similarity_min",
        "tamper_edge_similarity_max",
        "auth_edge_similarity_mean",
        "auth_edge_similarity_std",
        "auth_edge_similarity_min",
        "auth_edge_similarity_max",
        "uncertain_edge_similarity_mean",
        "uncertain_edge_similarity_std",
        "uncertain_edge_similarity_min",
        "uncertain_edge_similarity_max",
        "tamper_edge_distance_mean",
        "tamper_edge_distance_max",
        "tamper_edge_margin_gap_mean",
        "tamper_edge_margin_gap_max",
        "edge_tamper_strength_mean",
        "edge_tamper_strength_max",
        "edge_tamper_gap_mean",
        "edge_tamper_gap_max",
        "tamper_neighbor_similarity_mean",
        "auth_neighbor_similarity_mean",
        "uncertain_neighbor_similarity_mean",
        "tamper_neighbor_incoherence_mean",
        "tamper_neighbor_incoherence_max",
        "auth_neighbor_incoherence_mean",
        "uncertain_neighbor_incoherence_mean",
        "tamper_neighbor_margin_gap_mean",
        "tamper_neighbor_margin_gap_max",
        "horizontal_edge_similarity_mean",
        "vertical_edge_similarity_mean",
        "horizontal_edge_distance_mean",
        "vertical_edge_distance_mean",
    ]
    if include_diagonal_edges:
        feature_names.extend(
            [
                "diagonal_edge_similarity_mean",
                "diagonal_edge_distance_mean",
            ]
        )
    if cross_scale_edges:
        feature_names.extend(
            [
                "cross_scale_samecell_similarity_mean",
                "cross_scale_samecell_similarity_std",
                "cross_scale_samecell_similarity_min",
                "cross_scale_samecell_similarity_max",
                "cross_scale_samecell_distance_mean",
                "cross_scale_samecell_distance_max",
                "cross_scale_samecell_margin_gap_mean",
                "cross_scale_samecell_margin_gap_max",
            ]
        )
    for scale_index in range(inferred_scale_count):
        feature_names.extend(
            [
                f"scale{scale_index}_neighbor_similarity_mean",
                f"scale{scale_index}_neighbor_incoherence_mean",
            ]
        )
    for top_k in top_k_values:
        feature_names.extend(
            [
                f"top{top_k}_tamper_pairwise_similarity_mean",
                f"top{top_k}_tamper_pairwise_similarity_std",
                f"top{top_k}_tamper_pairwise_similarity_min",
                f"top{top_k}_tamper_pairwise_similarity_max",
                f"top{top_k}_tamper_pairwise_distance_mean",
                f"top{top_k}_tamper_pairwise_distance_max",
                f"top{top_k}_tamper_pairwise_margin_gap_mean",
                f"top{top_k}_tamper_pairwise_laplacian_fiedler",
                f"top{top_k}_tamper_pairwise_laplacian_max",
                f"top{top_k}_tamper_pairwise_laplacian_mean",
                f"top{top_k}_tamper_pairwise_laplacian_zero_eigs",
                f"top{top_k}_tamper_local_incoherence_mean",
                f"top{top_k}_tamper_local_incoherence_max",
            ]
        )
        for threshold in pairwise_similarity_thresholds:
            suffix = int(round(threshold * 100))
            feature_names.extend(
                [
                    f"top{top_k}_tamper_pairwise_components_ge_{suffix:03d}",
                    f"top{top_k}_tamper_pairwise_largest_component_ge_{suffix:03d}",
                ]
            )

    feature_rows: List[np.ndarray] = []
    feature_dim = int(np.asarray(patch_feature_vectors[0], dtype=np.float32).shape[1])
    if feature_dim <= 0:
        raise ValueError("Patch feature vectors must be 2D arrays with shape (patches, feature_dim).")

    for patch_features, patch_margins in zip(patch_feature_vectors, patch_margin_vectors):
        features = np.asarray(patch_features, dtype=np.float32)
        authentic_margins = np.asarray(patch_margins, dtype=np.float32).reshape(-1)
        if features.ndim != 2:
            raise ValueError("Each patch feature entry must have shape (patches, feature_dim).")
        if int(features.shape[0]) != resolved_patch_count:
            raise ValueError(
                "Joint margin embedding neighbor graph transform expected matching patch counts between "
                "embedding and margin branches."
            )
        if int(features.shape[1]) != feature_dim:
            raise ValueError(
                f"All images must share the same feature dim. Expected {feature_dim}, got {int(features.shape[1])}."
            )

        norms = np.linalg.norm(features, axis=1, keepdims=True)
        normalized_features = features / np.maximum(norms, 1e-8)
        tamper_weights = 1.0 / (1.0 + np.exp(authentic_margins / margin_temperature))
        authentic_weights = 1.0 - tamper_weights
        uncertainty_weights = np.exp(-np.abs(authentic_margins) / margin_temperature)

        cosine_matrix = np.clip(normalized_features @ normalized_features.T, a_min=-1.0, a_max=1.0)

        all_edge_pairs = within_scale_edges + cross_scale_edges
        edge_similarities = np.asarray(
            [cosine_matrix[left, right] for left, right in all_edge_pairs],
            dtype=np.float32,
        )
        edge_distances = 1.0 - edge_similarities
        edge_tamper_strength = np.asarray(
            [0.5 * (tamper_weights[left] + tamper_weights[right]) for left, right in all_edge_pairs],
            dtype=np.float32,
        )
        edge_auth_strength = np.asarray(
            [0.5 * (authentic_weights[left] + authentic_weights[right]) for left, right in all_edge_pairs],
            dtype=np.float32,
        )
        edge_uncertainty_strength = np.asarray(
            [0.5 * (uncertainty_weights[left] + uncertainty_weights[right]) for left, right in all_edge_pairs],
            dtype=np.float32,
        )
        edge_margin_gaps = np.asarray(
            [abs(authentic_margins[left] - authentic_margins[right]) for left, right in all_edge_pairs],
            dtype=np.float32,
        )
        edge_tamper_gaps = np.asarray(
            [abs(tamper_weights[left] - tamper_weights[right]) for left, right in all_edge_pairs],
            dtype=np.float32,
        )

        local_similarity = _build_local_node_relation(edge_similarities, all_edge_pairs, resolved_patch_count)
        local_incoherence = _build_local_node_relation(edge_distances, all_edge_pairs, resolved_patch_count)
        local_margin_gap = _build_local_node_relation(edge_margin_gaps, all_edge_pairs, resolved_patch_count)

        values: List[float] = []
        values.extend(float(value) for value in _weighted_summary(edge_similarities, np.ones_like(edge_similarities)))
        values.extend(float(value) for value in _weighted_summary(edge_similarities, edge_tamper_strength))
        values.extend(float(value) for value in _weighted_summary(edge_similarities, edge_auth_strength))
        values.extend(float(value) for value in _weighted_summary(edge_similarities, edge_uncertainty_strength))
        values.extend(float(value) for value in _weighted_mean_and_max(edge_distances, edge_tamper_strength))
        values.extend(float(value) for value in _weighted_mean_and_max(edge_margin_gaps, edge_tamper_strength))
        values.extend(float(value) for value in _weighted_mean_and_max(edge_tamper_strength, np.ones_like(edge_tamper_strength)))
        values.extend(float(value) for value in _weighted_mean_and_max(edge_tamper_gaps, np.ones_like(edge_tamper_strength)))
        values.extend(
            [
                float(np.average(local_similarity, weights=tamper_weights)),
                float(np.average(local_similarity, weights=authentic_weights)),
                float(np.average(local_similarity, weights=uncertainty_weights)),
                float(np.average(local_incoherence, weights=tamper_weights)),
                float(local_incoherence.max()),
                float(np.average(local_incoherence, weights=authentic_weights)),
                float(np.average(local_incoherence, weights=uncertainty_weights)),
                float(np.average(local_margin_gap, weights=tamper_weights)),
                float(local_margin_gap.max()),
            ]
        )

        horizontal_similarities = np.asarray(
            [cosine_matrix[left, right] for left, right in horizontal_edges],
            dtype=np.float32,
        )
        vertical_similarities = np.asarray(
            [cosine_matrix[left, right] for left, right in vertical_edges],
            dtype=np.float32,
        )
        values.extend(
            [
                float(horizontal_similarities.mean()) if horizontal_similarities.size else 0.0,
                float(vertical_similarities.mean()) if vertical_similarities.size else 0.0,
                float((1.0 - horizontal_similarities).mean()) if horizontal_similarities.size else 0.0,
                float((1.0 - vertical_similarities).mean()) if vertical_similarities.size else 0.0,
            ]
        )
        if include_diagonal_edges:
            diagonal_similarities = np.asarray(
                [cosine_matrix[left, right] for left, right in diagonal_edges],
                dtype=np.float32,
            )
            values.extend(
                [
                    float(diagonal_similarities.mean()) if diagonal_similarities.size else 0.0,
                    float((1.0 - diagonal_similarities).mean()) if diagonal_similarities.size else 0.0,
                ]
            )

        if cross_scale_edges:
            cross_scale_similarities = np.asarray(
                [cosine_matrix[left, right] for left, right in cross_scale_edges],
                dtype=np.float32,
            )
            cross_scale_margin_gaps = np.asarray(
                [abs(authentic_margins[left] - authentic_margins[right]) for left, right in cross_scale_edges],
                dtype=np.float32,
            )
            values.extend(float(value) for value in _weighted_summary(cross_scale_similarities, np.ones_like(cross_scale_similarities)))
            values.extend(
                [
                    float((1.0 - cross_scale_similarities).mean()) if cross_scale_similarities.size else 0.0,
                    float((1.0 - cross_scale_similarities).max()) if cross_scale_similarities.size else 0.0,
                    float(cross_scale_margin_gaps.mean()) if cross_scale_margin_gaps.size else 0.0,
                    float(cross_scale_margin_gaps.max()) if cross_scale_margin_gaps.size else 0.0,
                ]
            )

        for scale_edge_pairs in per_scale_edges:
            if scale_edge_pairs:
                scale_similarities = np.asarray(
                    [cosine_matrix[left, right] for left, right in scale_edge_pairs],
                    dtype=np.float32,
                )
                scale_distances = 1.0 - scale_similarities
                values.extend(
                    [
                        float(scale_similarities.mean()),
                        float(scale_distances.mean()),
                    ]
                )
            else:
                values.extend([0.0, 0.0])

        for top_k in top_k_values:
            effective_k = min(max(2, int(top_k)), resolved_patch_count)
            selected = np.argsort(tamper_weights)[::-1][:effective_k]
            selected_similarity = cosine_matrix[np.ix_(selected, selected)]
            upper_indices = np.triu_indices(effective_k, k=1)
            pairwise_similarities = np.asarray(selected_similarity[upper_indices], dtype=np.float32)
            pairwise_distances = 1.0 - pairwise_similarities
            pairwise_margin_gaps = np.asarray(
                [
                    abs(authentic_margins[int(left)] - authentic_margins[int(right)])
                    for left, right in zip(selected[upper_indices[0]], selected[upper_indices[1]])
                ],
                dtype=np.float32,
            )
            pairwise_summary = _weighted_summary(pairwise_similarities, np.ones_like(pairwise_similarities))
            values.extend(float(value) for value in pairwise_summary)
            values.extend(
                [
                    float(pairwise_distances.mean()) if pairwise_distances.size else 0.0,
                    float(pairwise_distances.max()) if pairwise_distances.size else 0.0,
                    float(pairwise_margin_gaps.mean()) if pairwise_margin_gaps.size else 0.0,
                ]
            )
            values.extend(float(value) for value in _laplacian_summary(selected_similarity))
            selected_local_incoherence = local_incoherence[selected]
            values.extend(
                [
                    float(selected_local_incoherence.mean()),
                    float(selected_local_incoherence.max()),
                ]
            )
            for threshold in pairwise_similarity_thresholds:
                component_count, largest_component = _component_stats(selected_similarity, threshold=threshold)
                values.extend([component_count, largest_component])

        feature_rows.append(np.asarray(values, dtype=np.float32))

    return np.stack(feature_rows, axis=0), feature_names


def _build_margin_embedding_boundary_graph_feature_matrix(
    patch_feature_vectors: Sequence[np.ndarray],
    patch_margin_vectors: Sequence[np.ndarray],
    resolved_patch_count: int,
    transform: Dict[str, Any],
) -> Tuple[np.ndarray, List[str]]:
    if not patch_feature_vectors:
        raise ValueError("patch_feature_vectors must not be empty.")
    if len(patch_feature_vectors) != len(patch_margin_vectors):
        raise ValueError(
            "Joint margin embedding boundary graph transform expected matching row counts for embeddings and margins."
        )

    top_k_values = tuple(int(value) for value in transform.get("top_k_values", (2, 4, 6)))
    top_k_values = tuple(sorted({max(2, value) for value in top_k_values}))
    boundary_gap_thresholds = tuple(
        float(value) for value in transform.get("boundary_gap_thresholds", (0.15, 0.25, 0.35))
    )
    boundary_gap_thresholds = tuple(sorted(set(boundary_gap_thresholds)))
    margin_temperature = float(transform.get("margin_temperature", 1.0))
    if margin_temperature <= 0.0:
        raise ValueError("joint_margin_embedding_boundary_graph_profile_v1 requires margin_temperature > 0.")

    include_diagonal_edges = bool(transform.get("include_diagonal_edges", True))
    include_cross_scale_edges = bool(transform.get("include_cross_scale_edges", True))

    grid_positions_count_value = transform.get("grid_positions_count")
    scale_count_value = transform.get("scale_count")
    if grid_positions_count_value is None or scale_count_value is None:
        raise ValueError(
            "joint_margin_embedding_boundary_graph_profile_v1 requires grid_positions_count and scale_count."
        )
    inferred_positions_count, inferred_scale_count = _infer_patch_grid_shape(
        resolved_patch_count=resolved_patch_count,
        grid_positions_count=int(grid_positions_count_value),
        scale_count=int(scale_count_value),
    )
    per_scale_patch_count = inferred_positions_count * inferred_positions_count

    def _weighted_summary(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        weights = np.asarray(weights, dtype=np.float32).reshape(-1)
        if values.size == 0:
            return np.zeros(4, dtype=np.float32)
        weights = np.clip(weights, a_min=0.0, a_max=None)
        total = float(weights.sum())
        if total <= 1e-8:
            mean = float(values.mean())
            std = float(values.std())
        else:
            normalized = weights / total
            mean = float((values * normalized).sum())
            std = float(np.sqrt(np.maximum((np.square(values - mean) * normalized).sum(), 0.0)))
        return np.asarray([mean, std, float(values.min()), float(values.max())], dtype=np.float32)

    def _weighted_mean_and_max(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        weights = np.asarray(weights, dtype=np.float32).reshape(-1)
        if values.size == 0:
            return np.zeros(2, dtype=np.float32)
        weights = np.clip(weights, a_min=0.0, a_max=None)
        total = float(weights.sum())
        if total <= 1e-8:
            return np.asarray([float(values.mean()), float(values.max())], dtype=np.float32)
        normalized = weights / total
        return np.asarray([float((values * normalized).sum()), float(values.max())], dtype=np.float32)

    def _safe_weighted_average(values: np.ndarray, weights: np.ndarray) -> float:
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        weights = np.asarray(weights, dtype=np.float32).reshape(-1)
        total = float(np.clip(weights, a_min=0.0, a_max=None).sum())
        if values.size == 0 or total <= 1e-8:
            return 0.0
        normalized = weights / total
        return float((values * normalized).sum())

    def _build_local_weighted_relation(
        values: np.ndarray,
        edge_pairs: Sequence[Tuple[int, int]],
        edge_weights: np.ndarray,
        node_count: int,
    ) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        edge_weights = np.asarray(edge_weights, dtype=np.float32).reshape(-1)
        sums = np.zeros(node_count, dtype=np.float32)
        weights = np.zeros(node_count, dtype=np.float32)
        for (left, right), value, weight in zip(edge_pairs, values, edge_weights):
            clipped = max(0.0, float(weight))
            sums[left] += float(value) * clipped
            sums[right] += float(value) * clipped
            weights[left] += clipped
            weights[right] += clipped
        local = np.zeros(node_count, dtype=np.float32)
        valid = weights > 1e-8
        local[valid] = sums[valid] / weights[valid]
        return local

    def _within_partition_similarity_stats(cosine_matrix: np.ndarray, indices: np.ndarray) -> np.ndarray:
        indices = np.asarray(indices, dtype=np.int64).reshape(-1)
        if indices.size < 2:
            return np.zeros(6, dtype=np.float32)
        selected = np.asarray(cosine_matrix[np.ix_(indices, indices)], dtype=np.float32)
        upper = np.triu_indices(indices.size, k=1)
        values = np.asarray(selected[upper], dtype=np.float32)
        if values.size == 0:
            return np.zeros(6, dtype=np.float32)
        return np.asarray(
            [
                float(values.mean()),
                float(values.std()),
                float(values.min()),
                float(values.max()),
                float((1.0 - values).mean()),
                float((1.0 - values).max()),
            ],
            dtype=np.float32,
        )

    def _cross_partition_similarity_stats(cosine_matrix: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        left = np.asarray(left, dtype=np.int64).reshape(-1)
        right = np.asarray(right, dtype=np.int64).reshape(-1)
        if left.size == 0 or right.size == 0:
            return np.zeros(6, dtype=np.float32)
        values = np.asarray(cosine_matrix[np.ix_(left, right)], dtype=np.float32).reshape(-1)
        if values.size == 0:
            return np.zeros(6, dtype=np.float32)
        return np.asarray(
            [
                float(values.mean()),
                float(values.std()),
                float(values.min()),
                float(values.max()),
                float((1.0 - values).mean()),
                float((1.0 - values).max()),
            ],
            dtype=np.float32,
        )

    def _mean_block_mean(matrix: np.ndarray, block_size: int) -> float:
        height, width = matrix.shape
        if block_size <= 0:
            raise ValueError("block_size must be positive.")
        if height < block_size or width < block_size:
            return float(matrix.mean())
        values: List[float] = []
        for row in range(height - block_size + 1):
            for col in range(width - block_size + 1):
                values.append(float(matrix[row : row + block_size, col : col + block_size].mean()))
        if not values:
            return float(matrix.mean())
        return float(np.mean(np.asarray(values, dtype=np.float32)))

    within_scale_edges: List[Tuple[int, int]] = []
    cross_scale_edges: List[Tuple[int, int]] = []
    per_scale_edges: List[List[Tuple[int, int]]] = [[] for _ in range(inferred_scale_count)]

    for scale_index in range(inferred_scale_count):
        scale_offset = scale_index * per_scale_patch_count
        for row_index in range(inferred_positions_count):
            for col_index in range(inferred_positions_count):
                current = scale_offset + row_index * inferred_positions_count + col_index
                if col_index + 1 < inferred_positions_count:
                    edge = (current, current + 1)
                    within_scale_edges.append(edge)
                    per_scale_edges[scale_index].append(edge)
                if row_index + 1 < inferred_positions_count:
                    edge = (current, current + inferred_positions_count)
                    within_scale_edges.append(edge)
                    per_scale_edges[scale_index].append(edge)
                if include_diagonal_edges and row_index + 1 < inferred_positions_count and col_index + 1 < inferred_positions_count:
                    edge = (current, current + inferred_positions_count + 1)
                    within_scale_edges.append(edge)
                    per_scale_edges[scale_index].append(edge)
                if include_diagonal_edges and row_index + 1 < inferred_positions_count and col_index - 1 >= 0:
                    edge = (current, current + inferred_positions_count - 1)
                    within_scale_edges.append(edge)
                    per_scale_edges[scale_index].append(edge)

    if include_cross_scale_edges and inferred_scale_count > 1:
        for left_scale in range(inferred_scale_count - 1):
            for right_scale in range(left_scale + 1, inferred_scale_count):
                left_offset = left_scale * per_scale_patch_count
                right_offset = right_scale * per_scale_patch_count
                for patch_index in range(per_scale_patch_count):
                    cross_scale_edges.append((left_offset + patch_index, right_offset + patch_index))

    feature_names: List[str] = [
        "boundary_strength_mean",
        "boundary_strength_std",
        "boundary_strength_max",
        "boundary_similarity_mean",
        "boundary_similarity_std",
        "boundary_similarity_min",
        "boundary_similarity_max",
        "boundary_distance_mean",
        "boundary_distance_max",
        "boundary_margin_gap_mean",
        "boundary_margin_gap_max",
        "sign_flip_edge_fraction",
        "boundary_sign_flip_mass_fraction",
        "uncertain_boundary_similarity_mean",
        "uncertain_boundary_distance_mean",
        "tamper_interior_similarity_mean",
        "tamper_interior_similarity_std",
        "tamper_interior_similarity_min",
        "tamper_interior_similarity_max",
        "tamper_interior_distance_mean",
        "tamper_interior_distance_max",
        "auth_interior_similarity_mean",
        "auth_interior_similarity_std",
        "auth_interior_similarity_min",
        "auth_interior_similarity_max",
        "auth_interior_distance_mean",
        "auth_interior_distance_max",
        "boundary_minus_tamper_interior_distance",
        "boundary_minus_auth_interior_distance",
        "boundary_minus_tamper_interior_similarity",
        "boundary_minus_auth_interior_similarity",
        "tamper_boundary_degree_mean",
        "tamper_boundary_degree_max",
        "auth_boundary_degree_mean",
        "auth_boundary_degree_max",
        "uncertain_boundary_degree_mean",
        "uncertain_boundary_degree_max",
        "tamper_boundary_local_distance_mean",
        "tamper_boundary_local_distance_max",
        "uncertain_boundary_local_distance_mean",
        "uncertain_boundary_local_distance_max",
    ]
    for threshold in boundary_gap_thresholds:
        suffix = int(round(threshold * 100))
        feature_names.extend(
            [
                f"boundary_edge_fraction_ge_{suffix:03d}",
                f"boundary_signflip_fraction_ge_{suffix:03d}",
                f"boundary_distance_mean_ge_{suffix:03d}",
                f"boundary_distance_max_ge_{suffix:03d}",
            ]
        )
    for scale_index in range(inferred_scale_count):
        feature_names.extend(
            [
                f"scale{scale_index}_boundary_strength_mean",
                f"scale{scale_index}_boundary_strength_max",
                f"scale{scale_index}_boundary_distance_mean",
                f"scale{scale_index}_signflip_fraction",
                f"scale{scale_index}_boundary_block_mean",
                f"scale{scale_index}_boundary_block_max",
                f"scale{scale_index}_boundary_degree_mean",
                f"scale{scale_index}_boundary_degree_max",
            ]
        )
    if inferred_scale_count > 1:
        for scale_index in range(1, inferred_scale_count):
            feature_names.extend(
                [
                    f"scale0_minus_scale{scale_index}_boundary_strength_mean",
                    f"scale0_minus_scale{scale_index}_boundary_block_mean",
                    f"scale0_minus_scale{scale_index}_boundary_degree_mean",
                ]
            )
    if cross_scale_edges:
        feature_names.extend(
            [
                "cross_scale_samecell_tamper_gap_mean",
                "cross_scale_samecell_tamper_gap_std",
                "cross_scale_samecell_tamper_gap_max",
                "cross_scale_samecell_similarity_mean",
                "cross_scale_samecell_similarity_std",
                "cross_scale_samecell_similarity_min",
                "cross_scale_samecell_similarity_max",
                "cross_scale_samecell_distance_mean",
                "cross_scale_samecell_distance_max",
                "cross_scale_samecell_boundary_distance_mean",
                "cross_scale_samecell_boundary_distance_max",
                "cross_scale_boundary_degree_gap_mean",
                "cross_scale_boundary_degree_gap_max",
            ]
        )
    for top_k in top_k_values:
        feature_names.extend(
            [
                f"top{top_k}_boundary_degree_mean",
                f"top{top_k}_boundary_degree_max",
                f"top{top_k}_boundary_node_tamper_mean",
                f"top{top_k}_boundary_node_uncertainty_mean",
                f"top{top_k}_boundary_node_distance_mean",
                f"top{top_k}_boundary_pairwise_similarity_mean",
                f"top{top_k}_boundary_pairwise_similarity_std",
                f"top{top_k}_boundary_pairwise_similarity_min",
                f"top{top_k}_boundary_pairwise_similarity_max",
                f"top{top_k}_boundary_pairwise_distance_mean",
                f"top{top_k}_boundary_pairwise_distance_max",
                f"top{top_k}_tamper_auth_cross_similarity_mean",
                f"top{top_k}_tamper_auth_cross_similarity_std",
                f"top{top_k}_tamper_auth_cross_similarity_min",
                f"top{top_k}_tamper_auth_cross_similarity_max",
                f"top{top_k}_tamper_auth_cross_distance_mean",
                f"top{top_k}_tamper_auth_cross_distance_max",
                f"top{top_k}_tamper_auth_cross_margin_gap_mean",
            ]
        )

    feature_rows: List[np.ndarray] = []
    feature_dim = int(np.asarray(patch_feature_vectors[0], dtype=np.float32).shape[1])
    if feature_dim <= 0:
        raise ValueError("Patch feature vectors must be 2D arrays with shape (patches, feature_dim).")

    for patch_features, patch_margins in zip(patch_feature_vectors, patch_margin_vectors):
        features = np.asarray(patch_features, dtype=np.float32)
        authentic_margins = np.asarray(patch_margins, dtype=np.float32).reshape(-1)
        if features.ndim != 2:
            raise ValueError("Each patch feature entry must have shape (patches, feature_dim).")
        if int(features.shape[0]) != resolved_patch_count:
            raise ValueError(
                "Joint margin embedding boundary graph transform expected matching patch counts between "
                "embedding and margin branches."
            )
        if int(features.shape[1]) != feature_dim:
            raise ValueError(
                f"All images must share the same feature dim. Expected {feature_dim}, got {int(features.shape[1])}."
            )

        norms = np.linalg.norm(features, axis=1, keepdims=True)
        normalized_features = features / np.maximum(norms, 1e-8)
        tamper_weights = 1.0 / (1.0 + np.exp(authentic_margins / margin_temperature))
        authentic_weights = 1.0 - tamper_weights
        uncertainty_weights = np.exp(-np.abs(authentic_margins) / margin_temperature)

        cosine_matrix = np.clip(normalized_features @ normalized_features.T, a_min=-1.0, a_max=1.0)
        all_edge_pairs = within_scale_edges + cross_scale_edges

        edge_similarities = np.asarray(
            [cosine_matrix[left, right] for left, right in all_edge_pairs],
            dtype=np.float32,
        )
        edge_distances = 1.0 - edge_similarities
        edge_margin_gaps = np.asarray(
            [abs(authentic_margins[left] - authentic_margins[right]) for left, right in all_edge_pairs],
            dtype=np.float32,
        )
        edge_tamper_gaps = np.asarray(
            [abs(tamper_weights[left] - tamper_weights[right]) for left, right in all_edge_pairs],
            dtype=np.float32,
        )
        edge_tamper_strength = np.asarray(
            [0.5 * (tamper_weights[left] + tamper_weights[right]) for left, right in all_edge_pairs],
            dtype=np.float32,
        )
        edge_auth_strength = np.asarray(
            [0.5 * (authentic_weights[left] + authentic_weights[right]) for left, right in all_edge_pairs],
            dtype=np.float32,
        )
        edge_uncertainty_strength = np.asarray(
            [0.5 * (uncertainty_weights[left] + uncertainty_weights[right]) for left, right in all_edge_pairs],
            dtype=np.float32,
        )
        sign_flip = np.asarray(
            [
                float((authentic_margins[left] >= 0.0) != (authentic_margins[right] >= 0.0))
                for left, right in all_edge_pairs
            ],
            dtype=np.float32,
        )

        boundary_strength = np.asarray(edge_tamper_gaps, dtype=np.float32)
        uncertain_boundary_weight = boundary_strength * edge_uncertainty_strength
        tamper_interior_weight = edge_tamper_strength * np.clip(1.0 - boundary_strength, a_min=0.0, a_max=None)
        auth_interior_weight = edge_auth_strength * np.clip(1.0 - boundary_strength, a_min=0.0, a_max=None)

        boundary_degree = _build_local_weighted_relation(
            boundary_strength,
            all_edge_pairs,
            np.ones_like(boundary_strength),
            resolved_patch_count,
        )
        boundary_local_distance = _build_local_weighted_relation(
            edge_distances,
            all_edge_pairs,
            boundary_strength,
            resolved_patch_count,
        )

        boundary_similarity_summary = _weighted_summary(edge_similarities, boundary_strength)
        tamper_interior_similarity_summary = _weighted_summary(edge_similarities, tamper_interior_weight)
        auth_interior_similarity_summary = _weighted_summary(edge_similarities, auth_interior_weight)
        boundary_distance_summary = _weighted_mean_and_max(edge_distances, boundary_strength)
        boundary_margin_gap_summary = _weighted_mean_and_max(edge_margin_gaps, boundary_strength)
        tamper_interior_distance_summary = _weighted_mean_and_max(edge_distances, tamper_interior_weight)
        auth_interior_distance_summary = _weighted_mean_and_max(edge_distances, auth_interior_weight)

        values: List[float] = [
            float(boundary_strength.mean()) if boundary_strength.size else 0.0,
            float(boundary_strength.std()) if boundary_strength.size else 0.0,
            float(boundary_strength.max()) if boundary_strength.size else 0.0,
        ]
        values.extend(float(value) for value in boundary_similarity_summary)
        values.extend(float(value) for value in boundary_distance_summary)
        values.extend(float(value) for value in boundary_margin_gap_summary)
        values.extend(
            [
                float(sign_flip.mean()) if sign_flip.size else 0.0,
                float((boundary_strength * sign_flip).sum() / max(float(boundary_strength.sum()), 1e-8)),
                _safe_weighted_average(edge_similarities, uncertain_boundary_weight),
                _safe_weighted_average(edge_distances, uncertain_boundary_weight),
            ]
        )
        values.extend(float(value) for value in tamper_interior_similarity_summary)
        values.extend(float(value) for value in tamper_interior_distance_summary)
        values.extend(float(value) for value in auth_interior_similarity_summary)
        values.extend(float(value) for value in auth_interior_distance_summary)
        values.extend(
            [
                float(boundary_distance_summary[0] - tamper_interior_distance_summary[0]),
                float(boundary_distance_summary[0] - auth_interior_distance_summary[0]),
                float(boundary_similarity_summary[0] - tamper_interior_similarity_summary[0]),
                float(boundary_similarity_summary[0] - auth_interior_similarity_summary[0]),
                _safe_weighted_average(boundary_degree, tamper_weights),
                float(boundary_degree.max()),
                _safe_weighted_average(boundary_degree, authentic_weights),
                float(np.max(boundary_degree * authentic_weights)) if boundary_degree.size else 0.0,
                _safe_weighted_average(boundary_degree, uncertainty_weights),
                float(np.max(boundary_degree * uncertainty_weights)) if boundary_degree.size else 0.0,
                _safe_weighted_average(boundary_local_distance, tamper_weights),
                float(boundary_local_distance.max()) if boundary_local_distance.size else 0.0,
                _safe_weighted_average(boundary_local_distance, uncertainty_weights),
                float(np.max(boundary_local_distance * uncertainty_weights)) if boundary_local_distance.size else 0.0,
            ]
        )

        for threshold in boundary_gap_thresholds:
            mask = boundary_strength >= float(threshold)
            masked_distances = edge_distances[mask]
            masked_signflip = sign_flip[mask]
            values.extend(
                [
                    float(mask.mean()) if mask.size else 0.0,
                    float(masked_signflip.mean()) if masked_signflip.size else 0.0,
                    float(masked_distances.mean()) if masked_distances.size else 0.0,
                    float(masked_distances.max()) if masked_distances.size else 0.0,
                ]
            )

        boundary_degree_grid = boundary_degree.reshape(inferred_scale_count, inferred_positions_count, inferred_positions_count)
        scale_boundary_means: List[float] = []
        scale_block_means: List[float] = []
        scale_degree_means: List[float] = []
        for scale_index, scale_edge_pairs in enumerate(per_scale_edges):
            if scale_edge_pairs:
                scale_boundary_strength = np.asarray(
                    [abs(tamper_weights[left] - tamper_weights[right]) for left, right in scale_edge_pairs],
                    dtype=np.float32,
                )
                scale_distances = np.asarray(
                    [1.0 - cosine_matrix[left, right] for left, right in scale_edge_pairs],
                    dtype=np.float32,
                )
                scale_signflip = np.asarray(
                    [
                        float((authentic_margins[left] >= 0.0) != (authentic_margins[right] >= 0.0))
                        for left, right in scale_edge_pairs
                    ],
                    dtype=np.float32,
                )
                scale_boundary_mean = float(scale_boundary_strength.mean())
                scale_boundary_means.append(scale_boundary_mean)
                scale_boundary_map = boundary_degree_grid[scale_index]
                block_mean = _mean_block_mean(scale_boundary_map, block_size=min(2, inferred_positions_count))
                scale_block_means.append(block_mean)
                degree_mean = float(scale_boundary_map.mean())
                scale_degree_means.append(degree_mean)
                values.extend(
                    [
                        scale_boundary_mean,
                        float(scale_boundary_strength.max()),
                        float(scale_distances.mean()),
                        float(scale_signflip.mean()) if scale_signflip.size else 0.0,
                        block_mean,
                        _max_block_mean(scale_boundary_map, block_size=min(2, inferred_positions_count)),
                        degree_mean,
                        float(scale_boundary_map.max()),
                    ]
                )
            else:
                scale_boundary_means.append(0.0)
                scale_block_means.append(0.0)
                scale_degree_means.append(0.0)
                values.extend([0.0] * 8)

        if inferred_scale_count > 1:
            baseline_boundary_mean = scale_boundary_means[0]
            baseline_block_mean = scale_block_means[0]
            baseline_degree_mean = scale_degree_means[0]
            for scale_index in range(1, inferred_scale_count):
                values.extend(
                    [
                        float(baseline_boundary_mean - scale_boundary_means[scale_index]),
                        float(baseline_block_mean - scale_block_means[scale_index]),
                        float(baseline_degree_mean - scale_degree_means[scale_index]),
                    ]
                )

        if cross_scale_edges:
            cross_scale_tamper_gaps = np.asarray(
                [abs(tamper_weights[left] - tamper_weights[right]) for left, right in cross_scale_edges],
                dtype=np.float32,
            )
            cross_scale_similarities = np.asarray(
                [cosine_matrix[left, right] for left, right in cross_scale_edges],
                dtype=np.float32,
            )
            cross_scale_boundary_weight = np.asarray(cross_scale_tamper_gaps, dtype=np.float32)
            boundary_degree_flat = boundary_degree_grid.reshape(inferred_scale_count, per_scale_patch_count)
            boundary_degree_gaps: List[float] = []
            for left, right in cross_scale_edges:
                left_scale = left // per_scale_patch_count
                right_scale = right // per_scale_patch_count
                left_cell = left % per_scale_patch_count
                right_cell = right % per_scale_patch_count
                boundary_degree_gaps.append(
                    abs(
                        float(boundary_degree_flat[left_scale, left_cell]) -
                        float(boundary_degree_flat[right_scale, right_cell])
                    )
                )
            boundary_degree_gaps_arr = np.asarray(boundary_degree_gaps, dtype=np.float32)
            values.extend(
                [
                    float(cross_scale_tamper_gaps.mean()),
                    float(cross_scale_tamper_gaps.std()),
                    float(cross_scale_tamper_gaps.max()),
                ]
            )
            values.extend(
                float(value)
                for value in _weighted_summary(cross_scale_similarities, np.ones_like(cross_scale_similarities))
            )
            values.extend(
                [
                    float((1.0 - cross_scale_similarities).mean()),
                    float((1.0 - cross_scale_similarities).max()),
                    _safe_weighted_average(1.0 - cross_scale_similarities, cross_scale_boundary_weight),
                    float(np.max((1.0 - cross_scale_similarities) * cross_scale_boundary_weight))
                    if cross_scale_similarities.size
                    else 0.0,
                    float(boundary_degree_gaps_arr.mean()) if boundary_degree_gaps_arr.size else 0.0,
                    float(boundary_degree_gaps_arr.max()) if boundary_degree_gaps_arr.size else 0.0,
                ]
            )

        for top_k in top_k_values:
            effective_k = min(max(2, int(top_k)), resolved_patch_count)
            top_boundary = np.argsort(boundary_degree)[::-1][:effective_k]
            top_tamper = np.argsort(tamper_weights)[::-1][:effective_k]
            top_auth = np.argsort(authentic_weights)[::-1][:effective_k]
            boundary_pairwise_stats = _within_partition_similarity_stats(cosine_matrix, top_boundary)
            tamper_auth_cross_stats = _cross_partition_similarity_stats(cosine_matrix, top_tamper, top_auth)
            cross_margin_gaps = np.asarray(
                [
                    abs(authentic_margins[int(left)] - authentic_margins[int(right)])
                    for left in top_tamper
                    for right in top_auth
                ],
                dtype=np.float32,
            )
            values.extend(
                [
                    float(boundary_degree[top_boundary].mean()),
                    float(boundary_degree[top_boundary].max()),
                    float(tamper_weights[top_boundary].mean()),
                    float(uncertainty_weights[top_boundary].mean()),
                    float(boundary_local_distance[top_boundary].mean()),
                ]
            )
            values.extend(float(value) for value in boundary_pairwise_stats)
            values.extend(float(value) for value in tamper_auth_cross_stats)
            values.append(float(cross_margin_gaps.mean()) if cross_margin_gaps.size else 0.0)

        feature_rows.append(np.asarray(values, dtype=np.float32))

    return np.stack(feature_rows, axis=0), feature_names


def _build_margin_embedding_boundary_gated_neighbor_feature_matrix(
    patch_feature_vectors: Sequence[np.ndarray],
    patch_margin_vectors: Sequence[np.ndarray],
    resolved_patch_count: int,
    transform: Dict[str, Any],
) -> Tuple[np.ndarray, List[str]]:
    neighbor_features, neighbor_feature_names = _build_margin_embedding_neighbor_graph_feature_matrix(
        patch_feature_vectors,
        patch_margin_vectors,
        resolved_patch_count=resolved_patch_count,
        transform=transform,
    )
    boundary_features, boundary_feature_names = _build_margin_embedding_boundary_graph_feature_matrix(
        patch_feature_vectors,
        patch_margin_vectors,
        resolved_patch_count=resolved_patch_count,
        transform=transform,
    )

    default_neighbor_condition_feature_names = (
        "tamper_neighbor_similarity_mean",
        "tamper_neighbor_incoherence_mean",
        "tamper_neighbor_margin_gap_mean",
        "horizontal_edge_distance_mean",
        "vertical_edge_distance_mean",
        "diagonal_edge_distance_mean",
        "cross_scale_samecell_distance_mean",
        "cross_scale_samecell_margin_gap_mean",
        "scale0_neighbor_incoherence_mean",
        "scale1_neighbor_incoherence_mean",
        "top2_tamper_pairwise_distance_mean",
        "top2_tamper_pairwise_margin_gap_mean",
        "top4_tamper_pairwise_distance_mean",
        "top4_tamper_pairwise_margin_gap_mean",
        "top6_tamper_pairwise_distance_mean",
        "top6_tamper_local_incoherence_mean",
    )
    default_boundary_gate_feature_names = (
        "boundary_strength_mean",
        "boundary_sign_flip_mass_fraction",
        "boundary_minus_tamper_interior_distance",
        "boundary_minus_auth_interior_distance",
        "tamper_boundary_degree_mean",
        "uncertain_boundary_degree_mean",
        "tamper_boundary_local_distance_mean",
        "cross_scale_samecell_boundary_distance_mean",
    )

    neighbor_condition_feature_names = tuple(
        str(value)
        for value in transform.get("neighbor_condition_feature_names", default_neighbor_condition_feature_names)
    )
    boundary_gate_feature_names = tuple(
        str(value)
        for value in transform.get("boundary_gate_feature_names", default_boundary_gate_feature_names)
    )

    def _resolve_feature_indices(
        feature_names: Sequence[str],
        requested_names: Sequence[str],
        feature_family_name: str,
    ) -> List[int]:
        index_by_name = {name: index for index, name in enumerate(feature_names)}
        indices: List[int] = []
        missing: List[str] = []
        for name in requested_names:
            if name not in index_by_name:
                missing.append(name)
                continue
            indices.append(index_by_name[name])
        if missing:
            raise ValueError(
                f"{feature_family_name} requested missing feature names: {', '.join(missing)}"
            )
        return indices

    neighbor_indices = _resolve_feature_indices(
        neighbor_feature_names,
        neighbor_condition_feature_names,
        feature_family_name="joint_margin_embedding_boundary_gated_neighbor_profile_v1",
    )
    boundary_indices = _resolve_feature_indices(
        boundary_feature_names,
        boundary_gate_feature_names,
        feature_family_name="joint_margin_embedding_boundary_gated_neighbor_profile_v1",
    )

    selected_neighbor_features = np.asarray(neighbor_features[:, neighbor_indices], dtype=np.float32)
    selected_boundary_features = np.asarray(boundary_features[:, boundary_indices], dtype=np.float32)

    gated_feature_rows: List[np.ndarray] = []
    gated_feature_names: List[str] = []
    gated_feature_names.extend(f"neighbor_{name}" for name in neighbor_condition_feature_names)
    gated_feature_names.extend(f"gate_{name}" for name in boundary_gate_feature_names)
    for gate_name in boundary_gate_feature_names:
        for neighbor_name in neighbor_condition_feature_names:
            gated_feature_names.append(f"gate_{gate_name}__neighbor_{neighbor_name}")

    for neighbor_row, boundary_row in zip(selected_neighbor_features, selected_boundary_features):
        interaction_values = np.outer(boundary_row, neighbor_row).astype(np.float32, copy=False).reshape(-1)
        gated_row = np.concatenate(
            [
                np.asarray(neighbor_row, dtype=np.float32),
                np.asarray(boundary_row, dtype=np.float32),
                interaction_values,
            ],
            axis=0,
        ).astype(np.float32, copy=False)
        gated_feature_rows.append(gated_row)

    return np.stack(gated_feature_rows, axis=0), gated_feature_names


def _build_margin_embedding_boundary_residual_neighbor_feature_matrix(
    patch_feature_vectors: Sequence[np.ndarray],
    patch_margin_vectors: Sequence[np.ndarray],
    resolved_patch_count: int,
    transform: Dict[str, Any],
) -> Tuple[np.ndarray, List[str]]:
    neighbor_features, neighbor_feature_names = _build_margin_embedding_neighbor_graph_feature_matrix(
        patch_feature_vectors,
        patch_margin_vectors,
        resolved_patch_count=resolved_patch_count,
        transform=transform,
    )
    boundary_features, boundary_feature_names = _build_margin_embedding_boundary_graph_feature_matrix(
        patch_feature_vectors,
        patch_margin_vectors,
        resolved_patch_count=resolved_patch_count,
        transform=transform,
    )

    default_neighbor_interaction_feature_names = (
        "tamper_neighbor_similarity_mean",
        "tamper_neighbor_incoherence_mean",
        "tamper_neighbor_margin_gap_mean",
        "horizontal_edge_distance_mean",
        "vertical_edge_distance_mean",
        "diagonal_edge_distance_mean",
        "cross_scale_samecell_distance_mean",
        "cross_scale_samecell_margin_gap_mean",
        "top2_tamper_pairwise_distance_mean",
        "top4_tamper_pairwise_distance_mean",
    )
    default_boundary_residual_feature_names = (
        "boundary_strength_mean",
        "boundary_minus_tamper_interior_distance",
        "tamper_boundary_degree_mean",
        "cross_scale_samecell_boundary_distance_mean",
    )

    neighbor_interaction_feature_names = tuple(
        str(value)
        for value in transform.get("neighbor_interaction_feature_names", default_neighbor_interaction_feature_names)
    )
    boundary_residual_feature_names = tuple(
        str(value)
        for value in transform.get("boundary_residual_feature_names", default_boundary_residual_feature_names)
    )

    def _resolve_feature_indices(
        feature_names: Sequence[str],
        requested_names: Sequence[str],
        feature_family_name: str,
    ) -> List[int]:
        index_by_name = {name: index for index, name in enumerate(feature_names)}
        indices: List[int] = []
        missing: List[str] = []
        for name in requested_names:
            if name not in index_by_name:
                missing.append(name)
                continue
            indices.append(index_by_name[name])
        if missing:
            raise ValueError(
                f"{feature_family_name} requested missing feature names: {', '.join(missing)}"
            )
        return indices

    neighbor_interaction_indices = _resolve_feature_indices(
        neighbor_feature_names,
        neighbor_interaction_feature_names,
        feature_family_name="joint_margin_embedding_boundary_residual_neighbor_profile_v1",
    )
    boundary_residual_indices = _resolve_feature_indices(
        boundary_feature_names,
        boundary_residual_feature_names,
        feature_family_name="joint_margin_embedding_boundary_residual_neighbor_profile_v1",
    )

    selected_neighbor_features = np.asarray(
        neighbor_features[:, neighbor_interaction_indices],
        dtype=np.float32,
    )
    selected_boundary_features = np.asarray(
        boundary_features[:, boundary_residual_indices],
        dtype=np.float32,
    )

    residual_feature_rows: List[np.ndarray] = []
    residual_feature_names: List[str] = []
    residual_feature_names.extend(f"neighbor_{name}" for name in neighbor_feature_names)
    residual_feature_names.extend(f"boundary_{name}" for name in boundary_residual_feature_names)
    for boundary_name in boundary_residual_feature_names:
        for neighbor_name in neighbor_interaction_feature_names:
            residual_feature_names.append(f"boundary_{boundary_name}__neighbor_{neighbor_name}")

    for full_neighbor_row, neighbor_row, boundary_row in zip(
        np.asarray(neighbor_features, dtype=np.float32),
        selected_neighbor_features,
        selected_boundary_features,
    ):
        interaction_values = np.outer(boundary_row, neighbor_row).astype(np.float32, copy=False).reshape(-1)
        residual_row = np.concatenate(
            [
                full_neighbor_row.astype(np.float32, copy=False),
                boundary_row.astype(np.float32, copy=False),
                interaction_values,
            ],
            axis=0,
        ).astype(np.float32, copy=False)
        residual_feature_rows.append(residual_row)

    return np.stack(residual_feature_rows, axis=0), residual_feature_names


def _build_margin_embedding_boundary_subgraph_pool_feature_matrix(
    patch_feature_vectors: Sequence[np.ndarray],
    patch_margin_vectors: Sequence[np.ndarray],
    resolved_patch_count: int,
    transform: Dict[str, Any],
) -> Tuple[np.ndarray, List[str]]:
    if not patch_feature_vectors:
        raise ValueError("patch_feature_vectors must not be empty.")
    if len(patch_feature_vectors) != len(patch_margin_vectors):
        raise ValueError(
            "Joint margin embedding boundary subgraph pool transform expected matching row counts for embeddings "
            "and margins."
        )

    top_k_values = tuple(int(value) for value in transform.get("top_k_values", (2, 4, 6)))
    top_k_values = tuple(sorted({max(2, value) for value in top_k_values}))
    boundary_gap_thresholds = tuple(
        float(value) for value in transform.get("boundary_gap_thresholds", (0.15, 0.25, 0.35))
    )
    boundary_gap_thresholds = tuple(sorted(set(boundary_gap_thresholds)))
    margin_temperature = float(transform.get("margin_temperature", 1.0))
    if margin_temperature <= 0.0:
        raise ValueError("joint_margin_embedding_boundary_subgraph_pool_profile_v1 requires margin_temperature > 0.")

    include_diagonal_edges = bool(transform.get("include_diagonal_edges", True))
    include_cross_scale_edges = bool(transform.get("include_cross_scale_edges", True))

    grid_positions_count_value = transform.get("grid_positions_count")
    scale_count_value = transform.get("scale_count")
    if grid_positions_count_value is None or scale_count_value is None:
        raise ValueError(
            "joint_margin_embedding_boundary_subgraph_pool_profile_v1 requires grid_positions_count and scale_count."
        )
    inferred_positions_count, inferred_scale_count = _infer_patch_grid_shape(
        resolved_patch_count=resolved_patch_count,
        grid_positions_count=int(grid_positions_count_value),
        scale_count=int(scale_count_value),
    )
    per_scale_patch_count = inferred_positions_count * inferred_positions_count

    def _weighted_summary(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        weights = np.asarray(weights, dtype=np.float32).reshape(-1)
        if values.size == 0:
            return np.zeros(4, dtype=np.float32)
        weights = np.clip(weights, a_min=0.0, a_max=None)
        total = float(weights.sum())
        if total <= 1e-8:
            mean = float(values.mean())
            std = float(values.std())
        else:
            normalized = weights / total
            mean = float((values * normalized).sum())
            std = float(np.sqrt(np.maximum((np.square(values - mean) * normalized).sum(), 0.0)))
        return np.asarray([mean, std, float(values.min()), float(values.max())], dtype=np.float32)

    def _safe_weighted_average(values: np.ndarray, weights: np.ndarray) -> float:
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        weights = np.asarray(weights, dtype=np.float32).reshape(-1)
        total = float(np.clip(weights, a_min=0.0, a_max=None).sum())
        if values.size == 0 or total <= 1e-8:
            return 0.0
        normalized = weights / total
        return float((values * normalized).sum())

    def _build_local_weighted_relation(
        values: np.ndarray,
        edge_pairs: Sequence[Tuple[int, int]],
        edge_weights: np.ndarray,
        node_count: int,
    ) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        edge_weights = np.asarray(edge_weights, dtype=np.float32).reshape(-1)
        sums = np.zeros(node_count, dtype=np.float32)
        weights = np.zeros(node_count, dtype=np.float32)
        for (left, right), value, weight in zip(edge_pairs, values, edge_weights):
            clipped = max(0.0, float(weight))
            sums[left] += float(value) * clipped
            sums[right] += float(value) * clipped
            weights[left] += clipped
            weights[right] += clipped
        local = np.zeros(node_count, dtype=np.float32)
        valid = weights > 1e-8
        local[valid] = sums[valid] / weights[valid]
        return local

    def _within_partition_similarity_stats(cosine_matrix: np.ndarray, indices: np.ndarray) -> np.ndarray:
        indices = np.asarray(indices, dtype=np.int64).reshape(-1)
        if indices.size < 2:
            return np.zeros(6, dtype=np.float32)
        selected = np.asarray(cosine_matrix[np.ix_(indices, indices)], dtype=np.float32)
        upper = np.triu_indices(indices.size, k=1)
        values = np.asarray(selected[upper], dtype=np.float32)
        if values.size == 0:
            return np.zeros(6, dtype=np.float32)
        return np.asarray(
            [
                float(values.mean()),
                float(values.std()),
                float(values.min()),
                float(values.max()),
                float((1.0 - values).mean()),
                float((1.0 - values).max()),
            ],
            dtype=np.float32,
        )

    def _cross_partition_similarity_stats(cosine_matrix: np.ndarray, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        left = np.asarray(left, dtype=np.int64).reshape(-1)
        right = np.asarray(right, dtype=np.int64).reshape(-1)
        if left.size == 0 or right.size == 0:
            return np.zeros(6, dtype=np.float32)
        values = np.asarray(cosine_matrix[np.ix_(left, right)], dtype=np.float32).reshape(-1)
        if values.size == 0:
            return np.zeros(6, dtype=np.float32)
        return np.asarray(
            [
                float(values.mean()),
                float(values.std()),
                float(values.min()),
                float(values.max()),
                float((1.0 - values).mean()),
                float((1.0 - values).max()),
            ],
            dtype=np.float32,
        )

    def _select_top_indices(primary: np.ndarray, fallback: np.ndarray, top_k: int) -> np.ndarray:
        primary = np.asarray(primary, dtype=np.float32).reshape(-1)
        fallback = np.asarray(fallback, dtype=np.float32).reshape(-1)
        if primary.size == 0:
            return np.zeros(0, dtype=np.int64)
        ranking_source = primary
        if float(np.clip(primary, a_min=0.0, a_max=None).sum()) <= 1e-8:
            ranking_source = fallback
        effective_k = min(max(1, int(top_k)), ranking_source.shape[0])
        return np.argsort(ranking_source)[::-1][:effective_k].astype(np.int64, copy=False)

    horizontal_edges: List[Tuple[int, int]] = []
    vertical_edges: List[Tuple[int, int]] = []
    diagonal_edges: List[Tuple[int, int]] = []
    within_scale_edges: List[Tuple[int, int]] = []
    cross_scale_edges: List[Tuple[int, int]] = []

    for scale_index in range(inferred_scale_count):
        scale_offset = scale_index * per_scale_patch_count
        for row_index in range(inferred_positions_count):
            for col_index in range(inferred_positions_count):
                current = scale_offset + row_index * inferred_positions_count + col_index
                if col_index + 1 < inferred_positions_count:
                    edge = (current, current + 1)
                    horizontal_edges.append(edge)
                    within_scale_edges.append(edge)
                if row_index + 1 < inferred_positions_count:
                    edge = (current, current + inferred_positions_count)
                    vertical_edges.append(edge)
                    within_scale_edges.append(edge)
                if include_diagonal_edges and row_index + 1 < inferred_positions_count and col_index + 1 < inferred_positions_count:
                    edge = (current, current + inferred_positions_count + 1)
                    diagonal_edges.append(edge)
                    within_scale_edges.append(edge)
                if include_diagonal_edges and row_index + 1 < inferred_positions_count and col_index - 1 >= 0:
                    edge = (current, current + inferred_positions_count - 1)
                    diagonal_edges.append(edge)
                    within_scale_edges.append(edge)

    if include_cross_scale_edges and inferred_scale_count > 1:
        for left_scale in range(inferred_scale_count - 1):
            for right_scale in range(left_scale + 1, inferred_scale_count):
                left_offset = left_scale * per_scale_patch_count
                right_offset = right_scale * per_scale_patch_count
                for patch_index in range(per_scale_patch_count):
                    cross_scale_edges.append((left_offset + patch_index, right_offset + patch_index))

    pooled_value_names = (
        "degree",
        "similarity",
        "distance",
        "margin_gap",
        "boundary_distance",
        "boundary_margin_gap",
    )
    pooling_weight_names = (
        "boundary",
        "boundary_tamper",
        "boundary_uncertain",
        "interior_tamper",
        "interior_auth",
    )
    summary_suffixes = ("mean", "std", "min", "max")

    feature_names: List[str] = []
    for weight_name in pooling_weight_names:
        for value_name in pooled_value_names:
            feature_names.extend(
                f"{weight_name}_{value_name}_{suffix}"
                for suffix in summary_suffixes
            )
    for threshold in boundary_gap_thresholds:
        suffix = int(round(threshold * 100))
        feature_names.extend(
            [
                f"boundary_node_fraction_ge_{suffix:03d}",
                f"boundary_node_tamper_mean_ge_{suffix:03d}",
                f"boundary_node_distance_mean_ge_{suffix:03d}",
                f"boundary_node_margin_gap_mean_ge_{suffix:03d}",
            ]
        )
    for scale_index in range(inferred_scale_count):
        feature_names.extend(
            [
                f"scale{scale_index}_boundary_tamper_mass",
                f"scale{scale_index}_boundary_tamper_degree_mean",
                f"scale{scale_index}_boundary_tamper_distance_mean",
                f"scale{scale_index}_interior_tamper_distance_mean",
                f"scale{scale_index}_boundary_uncertain_distance_mean",
            ]
        )
    if inferred_scale_count > 1:
        for scale_index in range(1, inferred_scale_count):
            feature_names.extend(
                [
                    f"scale0_minus_scale{scale_index}_boundary_tamper_mass",
                    f"scale0_minus_scale{scale_index}_boundary_tamper_distance_mean",
                    f"scale0_minus_scale{scale_index}_interior_tamper_distance_mean",
                ]
            )
    for top_k in top_k_values:
        feature_names.extend(
            [
                f"top{top_k}_boundary_node_degree_mean",
                f"top{top_k}_boundary_node_distance_mean",
                f"top{top_k}_boundary_node_boundary_distance_mean",
                f"top{top_k}_interior_node_degree_mean",
                f"top{top_k}_interior_node_distance_mean",
                f"top{top_k}_interior_node_similarity_mean",
            ]
        )
        feature_names.extend(
            [
                f"top{top_k}_boundary_within_similarity_mean",
                f"top{top_k}_boundary_within_similarity_std",
                f"top{top_k}_boundary_within_similarity_min",
                f"top{top_k}_boundary_within_similarity_max",
                f"top{top_k}_boundary_within_distance_mean",
                f"top{top_k}_boundary_within_distance_max",
            ]
        )
        feature_names.extend(
            [
                f"top{top_k}_interior_within_similarity_mean",
                f"top{top_k}_interior_within_similarity_std",
                f"top{top_k}_interior_within_similarity_min",
                f"top{top_k}_interior_within_similarity_max",
                f"top{top_k}_interior_within_distance_mean",
                f"top{top_k}_interior_within_distance_max",
            ]
        )
        feature_names.extend(
            [
                f"top{top_k}_boundary_interior_cross_similarity_mean",
                f"top{top_k}_boundary_interior_cross_similarity_std",
                f"top{top_k}_boundary_interior_cross_similarity_min",
                f"top{top_k}_boundary_interior_cross_similarity_max",
                f"top{top_k}_boundary_interior_cross_distance_mean",
                f"top{top_k}_boundary_interior_cross_distance_max",
                f"top{top_k}_boundary_interior_cross_margin_gap_mean",
            ]
        )

    feature_rows: List[np.ndarray] = []
    feature_dim = int(np.asarray(patch_feature_vectors[0], dtype=np.float32).shape[1])
    if feature_dim <= 0:
        raise ValueError("Patch feature vectors must be 2D arrays with shape (patches, feature_dim).")

    all_edge_pairs = within_scale_edges + cross_scale_edges
    if not all_edge_pairs:
        raise ValueError("Boundary subgraph pool transform requires at least one graph edge.")

    for patch_features, patch_margins in zip(patch_feature_vectors, patch_margin_vectors):
        features = np.asarray(patch_features, dtype=np.float32)
        authentic_margins = np.asarray(patch_margins, dtype=np.float32).reshape(-1)
        if features.ndim != 2:
            raise ValueError("Each patch feature entry must have shape (patches, feature_dim).")
        if int(features.shape[0]) != resolved_patch_count:
            raise ValueError(
                "Joint margin embedding boundary subgraph pool transform expected matching patch counts between "
                "embedding and margin branches."
            )
        if int(features.shape[1]) != feature_dim:
            raise ValueError(
                f"All images must share the same feature dim. Expected {feature_dim}, got {int(features.shape[1])}."
            )

        norms = np.linalg.norm(features, axis=1, keepdims=True)
        normalized_features = features / np.maximum(norms, 1e-8)
        tamper_weights = 1.0 / (1.0 + np.exp(authentic_margins / margin_temperature))
        authentic_weights = 1.0 - tamper_weights
        uncertainty_weights = np.exp(-np.abs(authentic_margins) / margin_temperature)

        cosine_matrix = np.clip(normalized_features @ normalized_features.T, a_min=-1.0, a_max=1.0)
        edge_similarities = np.asarray(
            [cosine_matrix[left, right] for left, right in all_edge_pairs],
            dtype=np.float32,
        )
        edge_distances = 1.0 - edge_similarities
        edge_margin_gaps = np.asarray(
            [abs(authentic_margins[left] - authentic_margins[right]) for left, right in all_edge_pairs],
            dtype=np.float32,
        )
        edge_tamper_gaps = np.asarray(
            [abs(tamper_weights[left] - tamper_weights[right]) for left, right in all_edge_pairs],
            dtype=np.float32,
        )
        edge_tamper_strength = np.asarray(
            [0.5 * (tamper_weights[left] + tamper_weights[right]) for left, right in all_edge_pairs],
            dtype=np.float32,
        )
        edge_uncertainty_strength = np.asarray(
            [0.5 * (uncertainty_weights[left] + uncertainty_weights[right]) for left, right in all_edge_pairs],
            dtype=np.float32,
        )

        boundary_degree = _build_local_weighted_relation(
            edge_tamper_gaps,
            all_edge_pairs,
            np.ones_like(edge_tamper_gaps),
            resolved_patch_count,
        )
        local_similarity = _build_local_weighted_relation(
            edge_similarities,
            all_edge_pairs,
            np.ones_like(edge_similarities),
            resolved_patch_count,
        )
        local_distance = _build_local_weighted_relation(
            edge_distances,
            all_edge_pairs,
            np.ones_like(edge_distances),
            resolved_patch_count,
        )
        local_margin_gap = _build_local_weighted_relation(
            edge_margin_gaps,
            all_edge_pairs,
            np.ones_like(edge_margin_gaps),
            resolved_patch_count,
        )
        local_boundary_distance = _build_local_weighted_relation(
            edge_distances,
            all_edge_pairs,
            edge_tamper_gaps,
            resolved_patch_count,
        )
        local_boundary_margin_gap = _build_local_weighted_relation(
            edge_margin_gaps,
            all_edge_pairs,
            edge_tamper_gaps,
            resolved_patch_count,
        )

        boundary_node_weights = np.clip(boundary_degree, a_min=0.0, a_max=None)
        interior_node_weights = np.clip(1.0 - boundary_node_weights, a_min=0.0, a_max=None)
        pooling_weights = {
            "boundary": boundary_node_weights,
            "boundary_tamper": boundary_node_weights * tamper_weights,
            "boundary_uncertain": boundary_node_weights * uncertainty_weights,
            "interior_tamper": interior_node_weights * tamper_weights,
            "interior_auth": interior_node_weights * authentic_weights,
        }
        pooled_values = {
            "degree": boundary_degree,
            "similarity": local_similarity,
            "distance": local_distance,
            "margin_gap": local_margin_gap,
            "boundary_distance": local_boundary_distance,
            "boundary_margin_gap": local_boundary_margin_gap,
        }

        values: List[float] = []
        for weight_name in pooling_weight_names:
            weights = pooling_weights[weight_name]
            for value_name in pooled_value_names:
                values.extend(float(value) for value in _weighted_summary(pooled_values[value_name], weights))

        for threshold in boundary_gap_thresholds:
            mask = boundary_node_weights >= float(threshold)
            masked_distance = local_boundary_distance[mask]
            masked_margin_gap = local_boundary_margin_gap[mask]
            values.extend(
                [
                    float(mask.mean()) if mask.size else 0.0,
                    float(tamper_weights[mask].mean()) if masked_distance.size else 0.0,
                    float(masked_distance.mean()) if masked_distance.size else 0.0,
                    float(masked_margin_gap.mean()) if masked_margin_gap.size else 0.0,
                ]
            )

        scale_boundary_masses: List[float] = []
        scale_boundary_distances: List[float] = []
        scale_interior_distances: List[float] = []
        for scale_index in range(inferred_scale_count):
            scale_start = scale_index * per_scale_patch_count
            scale_end = scale_start + per_scale_patch_count
            scale_slice = slice(scale_start, scale_end)
            scale_boundary_tamper_weight = pooling_weights["boundary_tamper"][scale_slice]
            scale_boundary_uncertain_weight = pooling_weights["boundary_uncertain"][scale_slice]
            scale_interior_tamper_weight = pooling_weights["interior_tamper"][scale_slice]
            scale_boundary_mass = float(scale_boundary_tamper_weight.mean()) if scale_boundary_tamper_weight.size else 0.0
            scale_boundary_distance = _safe_weighted_average(
                local_boundary_distance[scale_slice],
                scale_boundary_tamper_weight,
            )
            scale_interior_distance = _safe_weighted_average(
                local_distance[scale_slice],
                scale_interior_tamper_weight,
            )
            scale_boundary_masses.append(scale_boundary_mass)
            scale_boundary_distances.append(scale_boundary_distance)
            scale_interior_distances.append(scale_interior_distance)
            values.extend(
                [
                    scale_boundary_mass,
                    _safe_weighted_average(boundary_degree[scale_slice], scale_boundary_tamper_weight),
                    scale_boundary_distance,
                    scale_interior_distance,
                    _safe_weighted_average(local_boundary_distance[scale_slice], scale_boundary_uncertain_weight),
                ]
            )

        if inferred_scale_count > 1:
            baseline_mass = scale_boundary_masses[0]
            baseline_boundary_distance = scale_boundary_distances[0]
            baseline_interior_distance = scale_interior_distances[0]
            for scale_index in range(1, inferred_scale_count):
                values.extend(
                    [
                        float(baseline_mass - scale_boundary_masses[scale_index]),
                        float(baseline_boundary_distance - scale_boundary_distances[scale_index]),
                        float(baseline_interior_distance - scale_interior_distances[scale_index]),
                    ]
                )

        for top_k in top_k_values:
            top_boundary = _select_top_indices(
                pooling_weights["boundary_tamper"],
                boundary_node_weights,
                top_k=top_k,
            )
            top_interior = _select_top_indices(
                pooling_weights["interior_tamper"],
                tamper_weights,
                top_k=top_k,
            )
            boundary_within_stats = _within_partition_similarity_stats(cosine_matrix, top_boundary)
            interior_within_stats = _within_partition_similarity_stats(cosine_matrix, top_interior)
            cross_stats = _cross_partition_similarity_stats(cosine_matrix, top_boundary, top_interior)
            cross_margin_gaps = np.asarray(
                [
                    abs(authentic_margins[int(left)] - authentic_margins[int(right)])
                    for left in top_boundary
                    for right in top_interior
                ],
                dtype=np.float32,
            )
            values.extend(
                [
                    float(boundary_degree[top_boundary].mean()) if top_boundary.size else 0.0,
                    float(local_distance[top_boundary].mean()) if top_boundary.size else 0.0,
                    float(local_boundary_distance[top_boundary].mean()) if top_boundary.size else 0.0,
                    float(boundary_degree[top_interior].mean()) if top_interior.size else 0.0,
                    float(local_distance[top_interior].mean()) if top_interior.size else 0.0,
                    float(local_similarity[top_interior].mean()) if top_interior.size else 0.0,
                ]
            )
            values.extend(float(value) for value in boundary_within_stats)
            values.extend(float(value) for value in interior_within_stats)
            values.extend(float(value) for value in cross_stats)
            values.append(float(cross_margin_gaps.mean()) if cross_margin_gaps.size else 0.0)

        feature_rows.append(np.asarray(values, dtype=np.float32))

    return np.stack(feature_rows, axis=0), feature_names


def _project_feature_matrix(
    feature_matrix: np.ndarray,
    projection_mean: Sequence[float],
    projection_components: Sequence[Sequence[float]],
    projection_scale: Optional[Sequence[float]] = None,
) -> np.ndarray:
    matrix = np.asarray(feature_matrix, dtype=np.float32)
    mean = np.asarray(projection_mean, dtype=np.float32).reshape(1, -1)
    components = np.asarray(projection_components, dtype=np.float32)
    scale = (
        np.asarray(projection_scale, dtype=np.float32).reshape(1, -1)
        if projection_scale is not None
        else np.ones((1, mean.shape[1]), dtype=np.float32)
    )
    if matrix.ndim != 2:
        raise ValueError("Projected feature matrix expected a 2D input matrix.")
    if components.ndim != 2:
        raise ValueError("Projection components must have shape (latent_dim, input_dim).")
    if matrix.shape[1] != mean.shape[1] or matrix.shape[1] != components.shape[1]:
        raise ValueError(
            f"Projection input dim mismatch: features={matrix.shape[1]}, mean={mean.shape[1]}, "
            f"components={components.shape[1]}."
        )
    if scale.shape[1] != matrix.shape[1]:
        raise ValueError(
            f"Projection scale dim mismatch: features={matrix.shape[1]}, scale={scale.shape[1]}."
        )
    scale = np.maximum(scale, 1e-6).astype(np.float32, copy=False)
    centered = (matrix - mean) / scale
    return (centered @ components.T).astype(np.float32, copy=False)


def _l2_normalize_feature_row(values: np.ndarray) -> np.ndarray:
    row = np.asarray(values, dtype=np.float32)
    norm = float(np.linalg.norm(row))
    if norm <= 1e-6:
        return row.astype(np.float32, copy=False)
    return (row / norm).astype(np.float32, copy=False)


def _regularize_interaction_values(values: np.ndarray, mode: str, scale: float) -> np.ndarray:
    interaction_values = np.asarray(values, dtype=np.float32)
    resolved_scale = max(float(scale), 1e-6)
    if mode == "none":
        return interaction_values.astype(np.float32, copy=False)
    if mode == "clip":
        return np.clip(interaction_values, -resolved_scale, resolved_scale).astype(np.float32, copy=False)
    if mode == "tanh":
        return (resolved_scale * np.tanh(interaction_values / resolved_scale)).astype(np.float32, copy=False)
    raise ValueError(f"Unsupported low-rank interaction squash mode: {mode}")


def _positive_interaction_topk_mean(values: np.ndarray, top_k: int) -> float:
    flat_values = np.asarray(values, dtype=np.float32).reshape(-1)
    if flat_values.size <= 0:
        return 0.0
    effective_k = min(flat_values.size, max(1, int(top_k)))
    return float(np.partition(flat_values, -effective_k)[-effective_k:].mean())


def _positive_interaction_topk_values(values: np.ndarray, top_k: int) -> np.ndarray:
    resolved_top_k = max(0, int(top_k))
    output = np.zeros(resolved_top_k, dtype=np.float32)
    if resolved_top_k <= 0:
        return output
    flat_values = np.asarray(values, dtype=np.float32).reshape(-1)
    if flat_values.size <= 0:
        return output
    positive_values = np.sort(np.maximum(flat_values, 0.0))[::-1]
    usable = min(resolved_top_k, positive_values.shape[0])
    output[:usable] = positive_values[:usable]
    return output.astype(np.float32, copy=False)


def _build_margin_embedding_boundary_lowrank_neighbor_feature_matrix(
    patch_feature_vectors: Sequence[np.ndarray],
    patch_margin_vectors: Sequence[np.ndarray],
    resolved_patch_count: int,
    transform: Dict[str, Any],
) -> Tuple[np.ndarray, List[str]]:
    neighbor_features, neighbor_feature_names = _build_margin_embedding_neighbor_graph_feature_matrix(
        patch_feature_vectors,
        patch_margin_vectors,
        resolved_patch_count=resolved_patch_count,
        transform=transform,
    )
    boundary_features, boundary_feature_names = _build_margin_embedding_boundary_graph_feature_matrix(
        patch_feature_vectors,
        patch_margin_vectors,
        resolved_patch_count=resolved_patch_count,
        transform=transform,
    )

    neighbor_projection_mean = list(transform.get("neighbor_projection_mean", []))
    neighbor_projection_scale = list(transform.get("neighbor_projection_scale", []))
    neighbor_projection_components = list(transform.get("neighbor_projection_components", []))
    boundary_projection_mean = list(transform.get("boundary_projection_mean", []))
    boundary_projection_scale = list(transform.get("boundary_projection_scale", []))
    boundary_projection_components = list(transform.get("boundary_projection_components", []))
    if (
        not neighbor_projection_mean
        or not neighbor_projection_components
        or not boundary_projection_mean
        or not boundary_projection_components
    ):
        raise ValueError(
            "joint_margin_embedding_boundary_lowrank_neighbor_profile_v1 requires fitted neighbor and "
            "boundary projection bases."
        )

    projected_neighbor = _project_feature_matrix(
        np.asarray(neighbor_features, dtype=np.float32),
        projection_mean=neighbor_projection_mean,
        projection_components=neighbor_projection_components,
        projection_scale=neighbor_projection_scale or None,
    )
    projected_boundary = _project_feature_matrix(
        np.asarray(boundary_features, dtype=np.float32),
        projection_mean=boundary_projection_mean,
        projection_components=boundary_projection_components,
        projection_scale=boundary_projection_scale or None,
    )

    include_full_boundary_features = bool(transform.get("include_full_boundary_features", False))
    interaction_normalize_mode = str(transform.get("lowrank_interaction_normalize", "none"))
    normalize_neighbor_interaction = interaction_normalize_mode in {"neighbor", "both"}
    normalize_boundary_interaction = interaction_normalize_mode in {"boundary", "both"}
    append_normalized_interaction_mode = str(transform.get("lowrank_append_normalized_interactions", "none"))
    append_neighbor_normalized_interactions = append_normalized_interaction_mode in {"neighbor", "both"}
    append_boundary_normalized_interactions = append_normalized_interaction_mode in {"boundary", "both"}
    interaction_squash_mode = str(transform.get("lowrank_interaction_squash", "none"))
    interaction_squash_scale = float(transform.get("lowrank_interaction_squash_scale", 1.0))
    append_interaction_sign_split_mode = str(transform.get("lowrank_append_interaction_sign_split", "none"))
    append_positive_interaction_split = append_interaction_sign_split_mode in {"positive", "both"}
    append_negative_interaction_split = append_interaction_sign_split_mode in {"negative", "both"}
    append_positive_interaction_pool_mode = str(transform.get("lowrank_append_positive_interaction_pool", "none"))
    append_positive_boundary_pool = append_positive_interaction_pool_mode in {"boundary", "both"}
    append_positive_neighbor_pool = append_positive_interaction_pool_mode in {"neighbor", "both"}
    append_positive_interaction_topk = max(0, int(transform.get("lowrank_append_positive_interaction_topk", 0)))
    append_positive_interaction_boundary_topk = max(
        0,
        int(transform.get("lowrank_append_positive_interaction_boundary_topk", 0)),
    )
    positive_boundary_topk_gate_mode = str(
        transform.get("lowrank_positive_interaction_boundary_topk_gate", "none")
    )
    boundary_signflip_mass_index = None
    if positive_boundary_topk_gate_mode != "none":
        if "boundary_sign_flip_mass_fraction" not in boundary_feature_names:
            raise ValueError(
                "lowrank_positive_interaction_boundary_topk_gate requires "
                "boundary_sign_flip_mass_fraction in boundary features."
            )
        boundary_signflip_mass_index = int(boundary_feature_names.index("boundary_sign_flip_mass_fraction"))

    lowrank_feature_names: List[str] = []
    lowrank_feature_names.extend(f"neighbor_{name}" for name in neighbor_feature_names)
    if include_full_boundary_features:
        lowrank_feature_names.extend(f"boundary_{name}" for name in boundary_feature_names)
    lowrank_feature_names.extend(
        f"neighbor_latent_{index:02d}" for index in range(projected_neighbor.shape[1])
    )
    lowrank_feature_names.extend(
        f"boundary_latent_{index:02d}" for index in range(projected_boundary.shape[1])
    )
    for boundary_index in range(projected_boundary.shape[1]):
        for neighbor_index in range(projected_neighbor.shape[1]):
            lowrank_feature_names.append(
                f"boundary_latent_{boundary_index:02d}__neighbor_latent_{neighbor_index:02d}"
            )
    if append_normalized_interaction_mode != "none":
        for boundary_index in range(projected_boundary.shape[1]):
            for neighbor_index in range(projected_neighbor.shape[1]):
                lowrank_feature_names.append(
                    f"normalized_boundary_latent_{boundary_index:02d}__neighbor_latent_{neighbor_index:02d}"
                )
    if append_positive_interaction_split:
        for boundary_index in range(projected_boundary.shape[1]):
            for neighbor_index in range(projected_neighbor.shape[1]):
                lowrank_feature_names.append(
                    f"positive_boundary_latent_{boundary_index:02d}__neighbor_latent_{neighbor_index:02d}"
                )
    if append_negative_interaction_split:
        for boundary_index in range(projected_boundary.shape[1]):
            for neighbor_index in range(projected_neighbor.shape[1]):
                lowrank_feature_names.append(
                    f"negative_boundary_latent_{boundary_index:02d}__neighbor_latent_{neighbor_index:02d}"
                )
    if append_positive_interaction_pool_mode != "none":
        lowrank_feature_names.extend(
            [
                "positive_interaction_sum",
                "positive_interaction_mean",
                "positive_interaction_max",
                "positive_interaction_fraction",
                "positive_interaction_top1_mean",
                "positive_interaction_top3_mean",
                "positive_interaction_top6_mean",
            ]
        )
        if append_positive_boundary_pool:
            lowrank_feature_names.extend(
                f"positive_boundary_sum_{boundary_index:02d}"
                for boundary_index in range(projected_boundary.shape[1])
            )
            lowrank_feature_names.extend(
                f"positive_boundary_max_{boundary_index:02d}"
                for boundary_index in range(projected_boundary.shape[1])
            )
        if append_positive_neighbor_pool:
            lowrank_feature_names.extend(
                f"positive_neighbor_sum_{neighbor_index:02d}"
                for neighbor_index in range(projected_neighbor.shape[1])
            )
            lowrank_feature_names.extend(
                f"positive_neighbor_max_{neighbor_index:02d}"
                for neighbor_index in range(projected_neighbor.shape[1])
            )
    if append_positive_interaction_topk > 0:
        lowrank_feature_names.extend(
            f"positive_interaction_top_{rank_index + 1:02d}"
            for rank_index in range(append_positive_interaction_topk)
        )
    if append_positive_interaction_boundary_topk > 0:
        gate_suffix = ""
        if positive_boundary_topk_gate_mode == "signflip_mass":
            gate_suffix = "_gatesignflipmass"
        elif positive_boundary_topk_gate_mode == "signflip_mass_tail050":
            gate_suffix = "_gatesignflipmasstail050"
        for boundary_index in range(projected_boundary.shape[1]):
            lowrank_feature_names.extend(
                f"positive_boundary_latent_{boundary_index:02d}_top_{rank_index + 1:02d}{gate_suffix}"
                for rank_index in range(append_positive_interaction_boundary_topk)
            )

    lowrank_rows: List[np.ndarray] = []
    for full_neighbor_row, full_boundary_row, neighbor_latent_row, boundary_latent_row in zip(
        np.asarray(neighbor_features, dtype=np.float32),
        np.asarray(boundary_features, dtype=np.float32),
        projected_neighbor,
        projected_boundary,
    ):
        parts = [full_neighbor_row.astype(np.float32, copy=False)]
        if include_full_boundary_features:
            parts.append(full_boundary_row.astype(np.float32, copy=False))
        interaction_neighbor_row = (
            _l2_normalize_feature_row(neighbor_latent_row)
            if normalize_neighbor_interaction
            else neighbor_latent_row.astype(np.float32, copy=False)
        )
        interaction_boundary_row = (
            _l2_normalize_feature_row(boundary_latent_row)
            if normalize_boundary_interaction
            else boundary_latent_row.astype(np.float32, copy=False)
        )
        interaction_values = (
            np.outer(interaction_boundary_row, interaction_neighbor_row)
            .astype(np.float32, copy=False)
            .reshape(-1)
        )
        interaction_values = _regularize_interaction_values(
            interaction_values,
            mode=interaction_squash_mode,
            scale=interaction_squash_scale,
        )
        append_normalized_interaction_values = None
        if append_normalized_interaction_mode != "none":
            append_neighbor_row = (
                _l2_normalize_feature_row(neighbor_latent_row)
                if append_neighbor_normalized_interactions
                else neighbor_latent_row.astype(np.float32, copy=False)
            )
            append_boundary_row = (
                _l2_normalize_feature_row(boundary_latent_row)
                if append_boundary_normalized_interactions
                else boundary_latent_row.astype(np.float32, copy=False)
            )
            append_normalized_interaction_values = (
                np.outer(append_boundary_row, append_neighbor_row)
                .astype(np.float32, copy=False)
                .reshape(-1)
            )
            append_normalized_interaction_values = _regularize_interaction_values(
                append_normalized_interaction_values,
                mode=interaction_squash_mode,
                scale=interaction_squash_scale,
            )
        positive_interaction_values = None
        negative_interaction_values = None
        if append_positive_interaction_split:
            positive_interaction_values = np.maximum(interaction_values, 0.0).astype(np.float32, copy=False)
        if append_negative_interaction_split:
            negative_interaction_values = np.maximum(-interaction_values, 0.0).astype(np.float32, copy=False)
        positive_matrix = None
        if append_positive_interaction_pool_mode != "none" or append_positive_interaction_boundary_topk > 0:
            positive_matrix = np.maximum(interaction_values, 0.0).reshape(
                projected_boundary.shape[1],
                projected_neighbor.shape[1],
            )
        positive_interaction_pool_values = None
        if append_positive_interaction_pool_mode != "none" and positive_matrix is not None:
            pool_parts: List[np.ndarray] = [
                np.asarray(
                    [
                        float(positive_matrix.sum()),
                        float(positive_matrix.mean()),
                        float(positive_matrix.max()),
                        float((positive_matrix > 0.0).mean()),
                        _positive_interaction_topk_mean(positive_matrix, top_k=1),
                        _positive_interaction_topk_mean(positive_matrix, top_k=3),
                        _positive_interaction_topk_mean(positive_matrix, top_k=6),
                    ],
                    dtype=np.float32,
                )
            ]
            if append_positive_boundary_pool:
                pool_parts.append(positive_matrix.sum(axis=1).astype(np.float32, copy=False))
                pool_parts.append(positive_matrix.max(axis=1).astype(np.float32, copy=False))
            if append_positive_neighbor_pool:
                pool_parts.append(positive_matrix.sum(axis=0).astype(np.float32, copy=False))
                pool_parts.append(positive_matrix.max(axis=0).astype(np.float32, copy=False))
            positive_interaction_pool_values = np.concatenate(pool_parts, axis=0).astype(np.float32, copy=False)
        positive_interaction_topk_values = None
        if append_positive_interaction_topk > 0:
            positive_interaction_topk_values = _positive_interaction_topk_values(
                interaction_values,
                top_k=append_positive_interaction_topk,
            )
        positive_interaction_boundary_topk_values = None
        if append_positive_interaction_boundary_topk > 0 and positive_matrix is not None:
            boundary_topk_rows = [
                _positive_interaction_topk_values(
                    positive_matrix[boundary_index],
                    top_k=append_positive_interaction_boundary_topk,
                )
                for boundary_index in range(positive_matrix.shape[0])
            ]
            positive_interaction_boundary_topk_values = np.concatenate(
                boundary_topk_rows,
                axis=0,
            ).astype(np.float32, copy=False)
            if positive_boundary_topk_gate_mode != "none":
                assert boundary_signflip_mass_index is not None
                gate_value = float(np.clip(full_boundary_row[boundary_signflip_mass_index], 0.0, 1.0))
                if positive_boundary_topk_gate_mode == "signflip_mass_tail050":
                    gate_value = float(np.clip((gate_value - 0.5) / 0.5, 0.0, 1.0))
                positive_interaction_boundary_topk_values = (
                    positive_interaction_boundary_topk_values * gate_value
                ).astype(np.float32, copy=False)
        parts.extend(
            [
                neighbor_latent_row.astype(np.float32, copy=False),
                boundary_latent_row.astype(np.float32, copy=False),
                interaction_values,
            ]
        )
        if append_normalized_interaction_values is not None:
            parts.append(append_normalized_interaction_values)
        if positive_interaction_values is not None:
            parts.append(positive_interaction_values)
        if negative_interaction_values is not None:
            parts.append(negative_interaction_values)
        if positive_interaction_pool_values is not None:
            parts.append(positive_interaction_pool_values)
        if positive_interaction_topk_values is not None:
            parts.append(positive_interaction_topk_values)
        if positive_interaction_boundary_topk_values is not None:
            parts.append(positive_interaction_boundary_topk_values)
        lowrank_row = np.concatenate(parts, axis=0).astype(np.float32, copy=False)
        lowrank_rows.append(lowrank_row)

    return np.stack(lowrank_rows, axis=0), lowrank_feature_names


def build_joint_patch_feature_matrix(
    patch_probability_vectors: Sequence[np.ndarray],
    patch_feature_vectors: Sequence[np.ndarray],
    feature_transform: Optional[Dict[str, Any]] = None,
    patch_margin_vectors: Optional[Sequence[np.ndarray]] = None,
) -> Tuple[np.ndarray, List[str], int]:
    transform = dict(feature_transform or {})
    transform_type = str(transform.get("type", "joint_probability_embedding_v1"))
    probability_transform = dict(transform.get("probability_transform", {}))

    if transform_type == "joint_probability_embedding_v1":
        embedding_transform = dict(transform.get("embedding_transform", {}))
        probability_features, probability_feature_names, probability_patch_count = build_patch_feature_matrix(
            patch_probability_vectors,
            feature_transform=probability_transform,
        )
        embedding_features, embedding_feature_names, embedding_patch_count = build_patch_embedding_feature_matrix(
            patch_feature_vectors,
            feature_transform=embedding_transform,
        )
        if probability_features.shape[0] != embedding_features.shape[0]:
            raise ValueError(
                "Joint patch feature transform expected matching row counts for probability and embedding branches."
            )
        if probability_patch_count != embedding_patch_count:
            raise ValueError(
                "Joint patch feature transform expected matching patch counts for probability and embedding branches."
            )

        feature_names = [f"prob_{name}" for name in probability_feature_names]
        feature_names.extend(f"emb_{name}" for name in embedding_feature_names)
        feature_matrix = np.concatenate([probability_features, embedding_features], axis=1).astype(np.float32, copy=False)
        return feature_matrix, feature_names, probability_patch_count

    if transform_type == "joint_selective_probability_embedding_v1":
        probability_features, probability_feature_names, probability_patch_count = build_patch_feature_matrix(
            patch_probability_vectors,
            feature_transform=probability_transform,
        )
        if not patch_feature_vectors:
            raise ValueError("patch_feature_vectors must not be empty.")
        if probability_features.shape[0] != len(patch_feature_vectors):
            raise ValueError(
                "Joint selective patch feature transform expected matching row counts for probability and embedding inputs."
            )

        top_k_values = tuple(int(value) for value in transform.get("top_k_values", (2, 4)))
        top_k_values = tuple(sorted({max(1, value) for value in top_k_values}))
        include_global_mean = bool(transform.get("include_global_mean", True))
        include_tamper_weighted_std = bool(transform.get("include_tamper_weighted_std", True))
        include_authentic_weighted_mean = bool(transform.get("include_authentic_weighted_mean", True))
        include_uncertainty_weighted_mean = bool(transform.get("include_uncertainty_weighted_mean", True))
        include_scale_tamper_weighted_means = bool(transform.get("include_scale_tamper_weighted_means", True))

        feature_dim = int(np.asarray(patch_feature_vectors[0], dtype=np.float32).shape[1])
        if feature_dim <= 0:
            raise ValueError("Patch feature vectors must be 2D arrays with shape (patches, feature_dim).")

        inferred_positions_count = None
        inferred_scale_count = None
        if include_scale_tamper_weighted_means:
            grid_positions_count_value = transform.get("grid_positions_count")
            scale_count_value = transform.get("scale_count")
            if grid_positions_count_value is None or scale_count_value is None:
                raise ValueError(
                    "joint_selective_probability_embedding_v1 requires grid_positions_count and scale_count "
                    "when include_scale_tamper_weighted_means is enabled."
                )
            inferred_positions_count, inferred_scale_count = _infer_patch_grid_shape(
                resolved_patch_count=probability_patch_count,
                grid_positions_count=int(grid_positions_count_value),
                scale_count=int(scale_count_value),
            )

        def _weighted_embedding_stats(
            features: np.ndarray,
            weights: np.ndarray,
        ) -> Tuple[np.ndarray, np.ndarray]:
            weights = np.asarray(weights, dtype=np.float32).reshape(-1)
            weights = np.clip(weights, a_min=0.0, a_max=None)
            total = float(weights.sum())
            if total <= 1e-8:
                zeros = np.zeros(features.shape[1], dtype=np.float32)
                return zeros, zeros
            normalized = weights / total
            mean = (features * normalized.reshape(-1, 1)).sum(axis=0)
            centered = features - mean.reshape(1, -1)
            var = (np.square(centered) * normalized.reshape(-1, 1)).sum(axis=0)
            std = np.sqrt(np.maximum(var, 0.0) + 1e-8)
            return mean.astype(np.float32, copy=False), std.astype(np.float32, copy=False)

        def _topk_embedding_mean(features: np.ndarray, scores: np.ndarray, top_k: int) -> np.ndarray:
            effective_k = min(max(1, int(top_k)), int(features.shape[0]))
            indices = np.argsort(np.asarray(scores, dtype=np.float32).reshape(-1))[::-1][:effective_k]
            return features[indices].mean(axis=0).astype(np.float32, copy=False)

        selective_feature_names: List[str] = []
        if include_global_mean:
            selective_feature_names.extend(f"global_emb_mean_{index:03d}" for index in range(feature_dim))
        selective_feature_names.extend(f"tamper_weighted_emb_mean_{index:03d}" for index in range(feature_dim))
        if include_tamper_weighted_std:
            selective_feature_names.extend(f"tamper_weighted_emb_std_{index:03d}" for index in range(feature_dim))
        if include_authentic_weighted_mean:
            selective_feature_names.extend(f"auth_weighted_emb_mean_{index:03d}" for index in range(feature_dim))
        if include_uncertainty_weighted_mean:
            selective_feature_names.extend(f"uncertain_weighted_emb_mean_{index:03d}" for index in range(feature_dim))
        for top_k in top_k_values:
            selective_feature_names.extend(f"top{top_k}_tamper_emb_mean_{index:03d}" for index in range(feature_dim))
        selective_feature_names.extend(f"top{top_k_values[0]}_auth_emb_mean_{index:03d}" for index in range(feature_dim))
        if include_uncertainty_weighted_mean:
            selective_feature_names.extend(
                f"top{top_k_values[0]}_uncertain_emb_mean_{index:03d}" for index in range(feature_dim)
            )
        if include_scale_tamper_weighted_means and inferred_scale_count is not None:
            for scale_index in range(inferred_scale_count):
                selective_feature_names.extend(
                    f"scale{scale_index}_tamper_weighted_emb_mean_{index:03d}" for index in range(feature_dim)
                )
            if inferred_scale_count > 1:
                for scale_index in range(1, inferred_scale_count):
                    selective_feature_names.extend(
                        f"scale0_minus_scale{scale_index}_tamper_weighted_emb_mean_{index:03d}"
                        for index in range(feature_dim)
                    )

        selective_rows: List[np.ndarray] = []
        for patch_probs, patch_features in zip(patch_probability_vectors, patch_feature_vectors):
            authentic = np.asarray(patch_probs, dtype=np.float32).reshape(-1)
            features = np.asarray(patch_features, dtype=np.float32)
            if features.ndim != 2:
                raise ValueError("Each patch feature entry must have shape (patches, feature_dim).")
            if int(features.shape[0]) != probability_patch_count:
                raise ValueError(
                    "Joint selective patch feature transform expected matching patch counts between "
                    "probability and embedding branches."
                )
            if int(features.shape[1]) != feature_dim:
                raise ValueError(
                    f"All images must share the same feature dim. Expected {feature_dim}, got {int(features.shape[1])}."
                )

            tamper = 1.0 - authentic
            uncertainty = np.clip(1.0 - 2.0 * np.abs(authentic - 0.5), a_min=0.0, a_max=1.0)

            values: List[np.ndarray] = []
            if include_global_mean:
                values.append(features.mean(axis=0).astype(np.float32, copy=False))

            tamper_mean, tamper_std = _weighted_embedding_stats(features, tamper)
            values.append(tamper_mean)
            if include_tamper_weighted_std:
                values.append(tamper_std)

            if include_authentic_weighted_mean:
                auth_mean, _ = _weighted_embedding_stats(features, authentic)
                values.append(auth_mean)
            if include_uncertainty_weighted_mean:
                uncertain_mean, _ = _weighted_embedding_stats(features, uncertainty)
                values.append(uncertain_mean)

            for top_k in top_k_values:
                values.append(_topk_embedding_mean(features, tamper, top_k))

            values.append(_topk_embedding_mean(features, authentic, top_k_values[0]))
            if include_uncertainty_weighted_mean:
                values.append(_topk_embedding_mean(features, uncertainty, top_k_values[0]))

            if include_scale_tamper_weighted_means and inferred_positions_count is not None and inferred_scale_count is not None:
                grid = features.reshape(inferred_scale_count, inferred_positions_count * inferred_positions_count, feature_dim)
                tamper_grid = tamper.reshape(inferred_scale_count, inferred_positions_count * inferred_positions_count)
                scale_means: List[np.ndarray] = []
                for scale_index in range(inferred_scale_count):
                    scale_mean, _ = _weighted_embedding_stats(grid[scale_index], tamper_grid[scale_index])
                    scale_means.append(scale_mean)
                    values.append(scale_mean)
                if inferred_scale_count > 1:
                    baseline = scale_means[0]
                    for scale_index in range(1, inferred_scale_count):
                        values.append((baseline - scale_means[scale_index]).astype(np.float32, copy=False))

            selective_rows.append(np.concatenate(values, axis=0).astype(np.float32, copy=False))

        selective_features = np.stack(selective_rows, axis=0)
        feature_names = [f"prob_{name}" for name in probability_feature_names]
        feature_names.extend(f"sel_{name}" for name in selective_feature_names)
        feature_matrix = np.concatenate([probability_features, selective_features], axis=1).astype(np.float32, copy=False)
        return feature_matrix, feature_names, probability_patch_count

    if transform_type == "joint_selective_projection_probability_embedding_v1":
        probability_features, probability_feature_names, probability_patch_count = build_patch_feature_matrix(
            patch_probability_vectors,
            feature_transform=probability_transform,
        )
        projected_features, projected_feature_names = _build_selective_projected_embedding_feature_matrix(
            patch_probability_vectors,
            patch_feature_vectors,
            resolved_patch_count=probability_patch_count,
            transform=transform,
        )
        feature_names = [f"prob_{name}" for name in probability_feature_names]
        feature_names.extend(f"proj_{name}" for name in projected_feature_names)
        feature_matrix = np.concatenate([probability_features, projected_features], axis=1).astype(np.float32, copy=False)
        return feature_matrix, feature_names, probability_patch_count

    if transform_type == "joint_margin_selective_projection_v1":
        if patch_margin_vectors is None:
            raise ValueError("joint_margin_selective_projection_v1 requires patch_margin_vectors.")
        margin_transform = dict(transform.get("margin_transform", {}))
        margin_features, margin_feature_names, margin_patch_count = build_patch_margin_feature_matrix(
            patch_margin_vectors,
            feature_transform=margin_transform,
        )
        projected_features, projected_feature_names = _build_selective_projected_embedding_feature_matrix(
            patch_probability_vectors,
            patch_feature_vectors,
            resolved_patch_count=margin_patch_count,
            transform=transform,
        )
        if margin_features.shape[0] != projected_features.shape[0]:
            raise ValueError(
                "Joint margin selective projection transform expected matching row counts for margin and projection branches."
            )

        feature_names = [f"margin_{name}" for name in margin_feature_names]
        feature_names.extend(f"proj_{name}" for name in projected_feature_names)
        feature_matrix = np.concatenate([margin_features, projected_features], axis=1).astype(np.float32, copy=False)
        return feature_matrix, feature_names, margin_patch_count

    if transform_type == "joint_margin_gated_selective_projection_v1":
        if patch_margin_vectors is None:
            raise ValueError("joint_margin_gated_selective_projection_v1 requires patch_margin_vectors.")
        margin_transform = dict(transform.get("margin_transform", {}))
        margin_features, margin_feature_names, margin_patch_count = build_patch_margin_feature_matrix(
            patch_margin_vectors,
            feature_transform=margin_transform,
        )
        projected_features, projected_feature_names = _build_selective_projected_embedding_feature_matrix(
            patch_probability_vectors,
            patch_feature_vectors,
            resolved_patch_count=margin_patch_count,
            transform=transform,
        )
        if margin_features.shape[0] != projected_features.shape[0]:
            raise ValueError(
                "Joint margin gated selective projection transform expected matching row counts for margin and projection branches."
            )

        gate_top_k_values = tuple(int(value) for value in transform.get("gate_top_k_values", (1, 4)))
        gate_top_k_values = tuple(max(1, value) for value in gate_top_k_values)
        include_uncertainty_gate = bool(transform.get("include_uncertainty_gate", True))
        include_positive_fraction_gate = bool(transform.get("include_positive_fraction_gate", True))
        gate_temperature = float(transform.get("gate_temperature", 1.0))
        if gate_temperature <= 0.0:
            raise ValueError("joint_margin_gated_selective_projection_v1 requires gate_temperature > 0.")

        gate_feature_names: List[str] = []
        gate_labels: List[str] = []
        for top_k in gate_top_k_values:
            label = f"top{top_k}_tamper"
            gate_labels.append(label)
            gate_feature_names.append(f"gate_{label}")
        if include_uncertainty_gate:
            gate_labels.append("uncertainty")
            gate_feature_names.append("gate_uncertainty")
        if include_positive_fraction_gate:
            gate_labels.append("positive_fraction")
            gate_feature_names.append("gate_positive_fraction")

        gated_projection_feature_names: List[str] = []
        for gate_label in gate_labels:
            gated_projection_feature_names.extend(f"{gate_label}_{name}" for name in projected_feature_names)

        gate_rows: List[np.ndarray] = []
        gated_projection_rows: List[np.ndarray] = []
        for patch_margins, projected_row in zip(patch_margin_vectors, projected_features):
            authentic_margins = np.asarray(patch_margins, dtype=np.float32).reshape(-1)
            tamper_margins = -authentic_margins
            sorted_tamper = np.sort(tamper_margins)[::-1]
            gate_values: List[float] = []
            for top_k in gate_top_k_values:
                effective_k = min(max(1, int(top_k)), sorted_tamper.shape[0])
                gate_values.append(float(1.0 / (1.0 + np.exp(-sorted_tamper[:effective_k].mean() / gate_temperature))))
            if include_uncertainty_gate:
                uncertainty_gate = float(np.exp(-np.abs(authentic_margins) / gate_temperature).mean())
                gate_values.append(uncertainty_gate)
            if include_positive_fraction_gate:
                gate_values.append(float((tamper_margins > 0.0).mean()))

            gate_array = np.asarray(gate_values, dtype=np.float32)
            gate_rows.append(gate_array)
            gated_projection_rows.append(
                np.concatenate([projected_row * gate for gate in gate_array], axis=0).astype(np.float32, copy=False)
            )

        gate_matrix = np.stack(gate_rows, axis=0)
        gated_projection_matrix = np.stack(gated_projection_rows, axis=0)

        feature_names = [f"margin_{name}" for name in margin_feature_names]
        feature_names.extend(gate_feature_names)
        feature_names.extend(f"gproj_{name}" for name in gated_projection_feature_names)
        feature_matrix = np.concatenate(
            [margin_features, gate_matrix, gated_projection_matrix],
            axis=1,
        ).astype(np.float32, copy=False)
        return feature_matrix, feature_names, margin_patch_count

    if transform_type == "joint_margin_embedding_contrast_profile_v1":
        if patch_margin_vectors is None:
            raise ValueError("joint_margin_embedding_contrast_profile_v1 requires patch_margin_vectors.")
        margin_transform = dict(transform.get("margin_transform", {}))
        margin_features, margin_feature_names, margin_patch_count = build_patch_margin_feature_matrix(
            patch_margin_vectors,
            feature_transform=margin_transform,
        )
        contrast_features, contrast_feature_names = _build_margin_embedding_contrast_feature_matrix(
            patch_feature_vectors,
            patch_margin_vectors,
            resolved_patch_count=margin_patch_count,
            transform=transform,
        )
        if margin_features.shape[0] != contrast_features.shape[0]:
            raise ValueError(
                "Joint margin embedding contrast transform expected matching row counts for margin and contrast branches."
            )

        feature_names = [f"margin_{name}" for name in margin_feature_names]
        feature_names.extend(f"contrast_{name}" for name in contrast_feature_names)
        feature_matrix = np.concatenate([margin_features, contrast_features], axis=1).astype(np.float32, copy=False)
        return feature_matrix, feature_names, margin_patch_count

    if transform_type == "joint_margin_embedding_spectral_profile_v1":
        if patch_margin_vectors is None:
            raise ValueError("joint_margin_embedding_spectral_profile_v1 requires patch_margin_vectors.")
        margin_transform = dict(transform.get("margin_transform", {}))
        margin_features, margin_feature_names, margin_patch_count = build_patch_margin_feature_matrix(
            patch_margin_vectors,
            feature_transform=margin_transform,
        )
        spectral_features, spectral_feature_names = _build_margin_embedding_spectral_feature_matrix(
            patch_feature_vectors,
            patch_margin_vectors,
            resolved_patch_count=margin_patch_count,
            transform=transform,
        )
        if margin_features.shape[0] != spectral_features.shape[0]:
            raise ValueError(
                "Joint margin embedding spectral transform expected matching row counts for margin and spectral branches."
            )

        feature_names = [f"margin_{name}" for name in margin_feature_names]
        feature_names.extend(f"spectral_{name}" for name in spectral_feature_names)
        feature_matrix = np.concatenate([margin_features, spectral_features], axis=1).astype(np.float32, copy=False)
        return feature_matrix, feature_names, margin_patch_count

    if transform_type == "joint_margin_embedding_neighbor_graph_profile_v1":
        if patch_margin_vectors is None:
            raise ValueError("joint_margin_embedding_neighbor_graph_profile_v1 requires patch_margin_vectors.")
        margin_transform = dict(transform.get("margin_transform", {}))
        margin_features, margin_feature_names, margin_patch_count = build_patch_margin_feature_matrix(
            patch_margin_vectors,
            feature_transform=margin_transform,
        )
        graph_features, graph_feature_names = _build_margin_embedding_neighbor_graph_feature_matrix(
            patch_feature_vectors,
            patch_margin_vectors,
            resolved_patch_count=margin_patch_count,
            transform=transform,
        )
        if margin_features.shape[0] != graph_features.shape[0]:
            raise ValueError(
                "Joint margin embedding neighbor graph transform expected matching row counts for margin and graph branches."
            )

        feature_names = [f"margin_{name}" for name in margin_feature_names]
        feature_names.extend(f"graph_{name}" for name in graph_feature_names)
        feature_matrix = np.concatenate([margin_features, graph_features], axis=1).astype(np.float32, copy=False)
        return feature_matrix, feature_names, margin_patch_count

    if transform_type == "joint_margin_embedding_boundary_graph_profile_v1":
        if patch_margin_vectors is None:
            raise ValueError("joint_margin_embedding_boundary_graph_profile_v1 requires patch_margin_vectors.")
        margin_transform = dict(transform.get("margin_transform", {}))
        margin_features, margin_feature_names, margin_patch_count = build_patch_margin_feature_matrix(
            patch_margin_vectors,
            feature_transform=margin_transform,
        )
        graph_features, graph_feature_names = _build_margin_embedding_boundary_graph_feature_matrix(
            patch_feature_vectors,
            patch_margin_vectors,
            resolved_patch_count=margin_patch_count,
            transform=transform,
        )
        if margin_features.shape[0] != graph_features.shape[0]:
            raise ValueError(
                "Joint margin embedding boundary graph transform expected matching row counts for margin and graph branches."
            )

        feature_names = [f"margin_{name}" for name in margin_feature_names]
        feature_names.extend(f"graph_{name}" for name in graph_feature_names)
        feature_matrix = np.concatenate([margin_features, graph_features], axis=1).astype(np.float32, copy=False)
        return feature_matrix, feature_names, margin_patch_count

    if transform_type == "joint_margin_embedding_boundary_subgraph_profile_v1":
        if patch_margin_vectors is None:
            raise ValueError("joint_margin_embedding_boundary_subgraph_profile_v1 requires patch_margin_vectors.")
        margin_transform = dict(transform.get("margin_transform", {}))
        margin_features, margin_feature_names, margin_patch_count = build_patch_margin_feature_matrix(
            patch_margin_vectors,
            feature_transform=margin_transform,
        )
        neighbor_features, neighbor_feature_names = _build_margin_embedding_neighbor_graph_feature_matrix(
            patch_feature_vectors,
            patch_margin_vectors,
            resolved_patch_count=margin_patch_count,
            transform=transform,
        )
        boundary_features, boundary_feature_names = _build_margin_embedding_boundary_graph_feature_matrix(
            patch_feature_vectors,
            patch_margin_vectors,
            resolved_patch_count=margin_patch_count,
            transform=transform,
        )
        if margin_features.shape[0] != neighbor_features.shape[0] or margin_features.shape[0] != boundary_features.shape[0]:
            raise ValueError(
                "Joint margin embedding boundary subgraph transform expected matching row counts across margin, "
                "neighbor, and boundary branches."
            )

        feature_names = [f"margin_{name}" for name in margin_feature_names]
        feature_names.extend(f"neighbor_{name}" for name in neighbor_feature_names)
        feature_names.extend(f"boundary_{name}" for name in boundary_feature_names)
        feature_matrix = np.concatenate(
            [margin_features, neighbor_features, boundary_features],
            axis=1,
        ).astype(np.float32, copy=False)
        return feature_matrix, feature_names, margin_patch_count

    if transform_type == "joint_margin_embedding_boundary_gated_neighbor_profile_v1":
        if patch_margin_vectors is None:
            raise ValueError("joint_margin_embedding_boundary_gated_neighbor_profile_v1 requires patch_margin_vectors.")
        margin_transform = dict(transform.get("margin_transform", {}))
        margin_features, margin_feature_names, margin_patch_count = build_patch_margin_feature_matrix(
            patch_margin_vectors,
            feature_transform=margin_transform,
        )
        gated_features, gated_feature_names = _build_margin_embedding_boundary_gated_neighbor_feature_matrix(
            patch_feature_vectors,
            patch_margin_vectors,
            resolved_patch_count=margin_patch_count,
            transform=transform,
        )
        if margin_features.shape[0] != gated_features.shape[0]:
            raise ValueError(
                "Joint margin embedding boundary gated neighbor transform expected matching row counts for "
                "margin and gated branches."
            )

        feature_names = [f"margin_{name}" for name in margin_feature_names]
        feature_names.extend(f"gated_{name}" for name in gated_feature_names)
        feature_matrix = np.concatenate([margin_features, gated_features], axis=1).astype(np.float32, copy=False)
        return feature_matrix, feature_names, margin_patch_count

    if transform_type == "joint_margin_embedding_boundary_residual_neighbor_profile_v1":
        if patch_margin_vectors is None:
            raise ValueError("joint_margin_embedding_boundary_residual_neighbor_profile_v1 requires patch_margin_vectors.")
        margin_transform = dict(transform.get("margin_transform", {}))
        margin_features, margin_feature_names, margin_patch_count = build_patch_margin_feature_matrix(
            patch_margin_vectors,
            feature_transform=margin_transform,
        )
        residual_features, residual_feature_names = _build_margin_embedding_boundary_residual_neighbor_feature_matrix(
            patch_feature_vectors,
            patch_margin_vectors,
            resolved_patch_count=margin_patch_count,
            transform=transform,
        )
        if margin_features.shape[0] != residual_features.shape[0]:
            raise ValueError(
                "Joint margin embedding boundary residual neighbor transform expected matching row counts for "
                "margin and residual branches."
            )

        feature_names = [f"margin_{name}" for name in margin_feature_names]
        feature_names.extend(f"residual_{name}" for name in residual_feature_names)
        feature_matrix = np.concatenate([margin_features, residual_features], axis=1).astype(np.float32, copy=False)
        return feature_matrix, feature_names, margin_patch_count

    if transform_type == "joint_margin_embedding_boundary_subgraph_pool_profile_v1":
        if patch_margin_vectors is None:
            raise ValueError("joint_margin_embedding_boundary_subgraph_pool_profile_v1 requires patch_margin_vectors.")
        margin_transform = dict(transform.get("margin_transform", {}))
        margin_features, margin_feature_names, margin_patch_count = build_patch_margin_feature_matrix(
            patch_margin_vectors,
            feature_transform=margin_transform,
        )
        pooled_features, pooled_feature_names = _build_margin_embedding_boundary_subgraph_pool_feature_matrix(
            patch_feature_vectors,
            patch_margin_vectors,
            resolved_patch_count=margin_patch_count,
            transform=transform,
        )
        if margin_features.shape[0] != pooled_features.shape[0]:
            raise ValueError(
                "Joint margin embedding boundary subgraph pool transform expected matching row counts for "
                "margin and pooled branches."
            )

        feature_names = [f"margin_{name}" for name in margin_feature_names]
        feature_names.extend(f"pooled_{name}" for name in pooled_feature_names)
        feature_matrix = np.concatenate([margin_features, pooled_features], axis=1).astype(np.float32, copy=False)
        return feature_matrix, feature_names, margin_patch_count

    if transform_type == "joint_margin_embedding_boundary_lowrank_neighbor_profile_v1":
        if patch_margin_vectors is None:
            raise ValueError("joint_margin_embedding_boundary_lowrank_neighbor_profile_v1 requires patch_margin_vectors.")
        margin_transform = dict(transform.get("margin_transform", {}))
        margin_features, margin_feature_names, margin_patch_count = build_patch_margin_feature_matrix(
            patch_margin_vectors,
            feature_transform=margin_transform,
        )
        lowrank_features, lowrank_feature_names = _build_margin_embedding_boundary_lowrank_neighbor_feature_matrix(
            patch_feature_vectors,
            patch_margin_vectors,
            resolved_patch_count=margin_patch_count,
            transform=transform,
        )
        if margin_features.shape[0] != lowrank_features.shape[0]:
            raise ValueError(
                "Joint margin embedding boundary lowrank neighbor transform expected matching row counts for "
                "margin and lowrank branches."
            )

        feature_names = [f"margin_{name}" for name in margin_feature_names]
        feature_names.extend(f"lowrank_{name}" for name in lowrank_feature_names)
        feature_matrix = np.concatenate([margin_features, lowrank_features], axis=1).astype(np.float32, copy=False)
        return feature_matrix, feature_names, margin_patch_count

    raise ValueError(f"Unsupported joint patch feature transform type: {transform_type}")


def build_patch_feature_matrix(
    patch_probability_vectors: Sequence[np.ndarray],
    feature_transform: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, List[str], int]:
    transform = dict(feature_transform or {})
    transform_type = str(transform.get("type", "sorted_tamper_distribution_with_summary"))
    max_patch_count_value = transform.get("max_patch_count")
    max_patch_count = int(max_patch_count_value) if max_patch_count_value is not None else None

    if transform_type == "sorted_tamper_distribution_with_summary":
        top_k_values = tuple(int(value) for value in transform.get("top_k_values", (1, 2, 3, 4, 6)))
        return build_patch_probability_feature_matrix(
            patch_probability_vectors,
            max_patch_count=max_patch_count,
            top_k_values=top_k_values,
        )

    if transform_type == "ordered_tamper_layout_with_summary":
        tamper_fraction_thresholds = tuple(
            float(value) for value in transform.get("tamper_fraction_thresholds", (0.25, 0.50, 0.75))
        )
        return build_ordered_patch_probability_feature_matrix(
            patch_probability_vectors,
            max_patch_count=max_patch_count,
            tamper_fraction_thresholds=tamper_fraction_thresholds,
        )

    if transform_type == "grid_structured_tamper_layout_with_summary":
        tamper_fraction_thresholds = tuple(
            float(value) for value in transform.get("tamper_fraction_thresholds", (0.25, 0.50, 0.75))
        )
        component_thresholds = tuple(float(value) for value in transform.get("component_thresholds", (0.50, 0.75)))
        grid_positions_count_value = transform.get("grid_positions_count")
        scale_count_value = transform.get("scale_count")
        return build_grid_structured_patch_feature_matrix(
            patch_probability_vectors,
            max_patch_count=max_patch_count,
            grid_positions_count=int(grid_positions_count_value) if grid_positions_count_value is not None else None,
            scale_count=int(scale_count_value) if scale_count_value is not None else None,
            tamper_fraction_thresholds=tamper_fraction_thresholds,
            component_thresholds=component_thresholds,
        )

    raise ValueError(f"Unsupported patch feature transform type: {transform_type}")


def score_patch_image_paths(
    image_paths: Sequence[Path],
    detector: Any,
    extractor: Any,
    scales: Sequence[float],
    positions: Sequence[float],
    top_k: int,
    batch_size: int = 32,
    image_chunk_size: int = 16,
) -> np.ndarray:
    patch_probability_vectors = extract_patch_authentic_probability_vectors(
        image_paths,
        detector=detector,
        extractor=extractor,
        scales=scales,
        positions=positions,
        batch_size=batch_size,
        image_chunk_size=image_chunk_size,
    )
    scores: List[float] = []
    for image_patch_probs in patch_probability_vectors:
        scores.append(aggregate_patch_authentic_probability(image_patch_probs, top_k=top_k))

    return np.asarray(scores, dtype=np.float32)
