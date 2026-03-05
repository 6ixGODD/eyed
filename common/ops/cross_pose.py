from __future__ import annotations

import typing as t

import numpy as np
import numpy.typing as npt
from scipy.spatial.distance import cosine
from scipy.stats import variation


def inter_pose_variance(
    pose_features: dict[str, npt.NDArray[np.float32]],
    feature_prefix: t.Literal["geo", "tex"] = "geo",
) -> dict[str, float]:
    """Calculate variance of features across different poses.

    Args:
        pose_features: Dictionary mapping pose names to feature vectors.
        feature_prefix: Prefix of features to analyze ("geo" or "tex").

    Returns:
        Dictionary of inter-pose variance features.
    """
    features = {}

    if not pose_features:
        features[f"inter_pose_{feature_prefix}_var"] = 0.0
        return features

    # Stack all feature vectors
    feature_matrix = np.array(list(pose_features.values()))

    if feature_matrix.size == 0:
        features[f"inter_pose_{feature_prefix}_var"] = 0.0
        return features

    # Calculate variance across poses for each feature dimension
    variances = np.var(feature_matrix, axis=0)

    # Use mean variance as overall stability metric
    features[f"inter_pose_{feature_prefix}_var"] = float(np.mean(variances))

    return features


def left_right_symmetry(
    left_features: dict[str, float],
    right_features: dict[str, float],
    feature_type: t.Literal["geo", "tex"] = "geo",
) -> float:
    """Calculate symmetry between left and right eye features.

    Args:
        left_features: Features from left eye poses.
        right_features: Features from right eye poses.
        feature_type: Type of features ("geo" or "tex").

    Returns:
        Symmetry score (0-1, 1 is perfectly symmetric).
    """
    # Extract matching features
    left_keys = sorted([k for k in left_features if feature_type in k])
    right_keys = sorted([k for k in right_features if feature_type in k])

    if not left_keys or not right_keys:
        return 0.0

    # Build feature vectors
    left_vec = np.array([left_features[k] for k in left_keys])
    right_vec = np.array([right_features[k] for k in right_keys[: len(left_keys)]])

    # Normalize
    left_norm = np.linalg.norm(left_vec)
    right_norm = np.linalg.norm(right_vec)

    if left_norm == 0 or right_norm == 0:
        return 0.0

    left_vec = left_vec / left_norm
    right_vec = right_vec / right_norm

    # Calculate cosine similarity
    similarity = 1 - cosine(left_vec, right_vec)

    return float(max(0.0, similarity))


def gaze_direction_consistency(pose_features: dict[str, npt.NDArray[np.float32]]) -> float:
    """Calculate consistency of features across gaze directions.

    Args:
        pose_features: Dictionary mapping pose names to feature vectors.
        same_eye: Whether poses are from the same eye.

    Returns:
        Consistency score (0-1, 1 is perfectly consistent).
    """
    if len(pose_features) < 2:
        return 0.0

    # Stack all feature vectors
    feature_matrix = np.array(list(pose_features.values()))

    # Calculate coefficient of variation for each feature
    cv_values = []
    for i in range(feature_matrix.shape[1]):
        col = feature_matrix[:, i]
        if np.std(col) == 0:
            cv_values.append(0.0)
        else:
            cv = variation(col)
            cv_values.append(cv)

    # Lower CV means higher consistency
    mean_cv = np.mean(cv_values)
    consistency = 1 / (1 + mean_cv)

    return float(consistency)


def pose_change_magnitude(pose_features: dict[str, npt.NDArray[np.float32]]) -> float:
    """Calculate magnitude of feature changes across poses.

    Args:
        pose_features: Dictionary mapping pose names to feature vectors.

    Returns:
        Change magnitude value.
    """
    if len(pose_features) < 2:
        return 0.0

    feature_matrix = np.array(list(pose_features.values()))

    # Calculate pairwise distances
    distances = []
    n_poses = len(feature_matrix)

    for i in range(n_poses):
        for j in range(i + 1, n_poses):
            dist = np.linalg.norm(feature_matrix[i] - feature_matrix[j])
            distances.append(dist)

    if not distances:
        return 0.0

    return float(np.mean(distances))


def dominant_pose_feature(pose_features: dict[str, npt.NDArray[np.float32]]) -> int:
    """Identify pose with maximum feature variation.

    Args:
        pose_features: Dictionary mapping pose names to feature vectors.

    Returns:
        Index of dominant pose (most variable).
    """
    if not pose_features:
        return 0

    feature_matrix = np.array(list(pose_features.values()))

    # Calculate variance of each pose from mean
    mean_features = np.mean(feature_matrix, axis=0)
    variances = np.sum((feature_matrix - mean_features) ** 2, axis=1)

    dominant_idx = int(np.argmax(variances))

    return dominant_idx


def stable_pose_feature(pose_features: dict[str, npt.NDArray[np.float32]]) -> int:
    """Identify most stable pose (least variation).

    Args:
        pose_features: Dictionary mapping pose names to feature vectors.

    Returns:
        Index of most stable pose.
    """
    if not pose_features:
        return 0

    feature_matrix = np.array(list(pose_features.values()))

    # Calculate variance of each pose from mean
    mean_features = np.mean(feature_matrix, axis=0)
    variances = np.sum((feature_matrix - mean_features) ** 2, axis=1)

    stable_idx = int(np.argmin(variances))

    return stable_idx


def gaze_pattern_entropy(pose_features: dict[str, npt.NDArray[np.float32]]) -> float:
    """Calculate entropy of gaze pattern changes.

    Args:
        pose_features: Dictionary mapping pose names to feature vectors.

    Returns:
        Pattern entropy value.
    """
    if len(pose_features) < 2:
        return 0.0

    feature_matrix = np.array(list(pose_features.values()))

    # Calculate change vectors between consecutive poses
    changes = np.diff(feature_matrix, axis=0)

    # Quantize changes into bins
    n_bins = 10
    change_magnitudes = np.linalg.norm(changes, axis=1)

    if len(change_magnitudes) == 0:
        return 0.0

    hist, _ = np.histogram(change_magnitudes, bins=n_bins)
    hist = hist / (np.sum(hist) + 1e-10)

    # Calculate entropy
    hist = hist[hist > 0]
    # noinspection PyUnresolvedReferences
    entropy = -np.sum(hist * np.log2(hist + 1e-10))

    return float(entropy)


def abnormal_pose_count(pose_features: dict[str, npt.NDArray[np.float32]], threshold: float = 3.0) -> int:
    """Count poses with abnormal features (beyond threshold std devs).

    Args:
        pose_features: Dictionary mapping pose names to feature vectors.
        threshold: Number of standard deviations for outlier detection.

    Returns:
        Number of abnormal poses.
    """
    if len(pose_features) < 2:
        return 0

    feature_matrix = np.array(list(pose_features.values()))

    # Calculate z-scores
    mean_features = np.mean(feature_matrix, axis=0)
    std_features = np.std(feature_matrix, axis=0) + 1e-10

    z_scores = np.abs((feature_matrix - mean_features) / std_features)

    # Count poses with any feature beyond threshold
    abnormal = np.any(z_scores > threshold, axis=1)

    return int(np.sum(abnormal))


def pose_completeness(available_poses: list[str], total_poses: int = 10) -> float:
    """Calculate pose data completeness.

    Args:
        available_poses: List of available pose names.
        total_poses: Total number of expected poses.

    Returns:
        Completeness ratio (0-1).
    """
    return float(len(available_poses) / total_poses)


def missing_pose_pattern(available_poses: list[str], all_poses: list[str]) -> int:
    """Encode missing pose pattern as binary.

    Args:
        available_poses: List of available pose names.
        all_poses: List of all expected pose names.

    Returns:
        Binary encoded missing pattern.
    """
    pattern = 0
    for i, pose in enumerate(all_poses):
        if pose not in available_poses:
            pattern |= 1 << i

    return pattern


def gaze_horizontal_variance(left_features: dict[str, float], right_features: dict[str, float]) -> float:
    """Calculate variance in horizontal gaze direction features.

    Args:
        left_features: Features from left gaze poses.
        right_features: Features from right gaze poses.

    Returns:
        Horizontal variance value.
    """
    # Combine left and right horizontal gaze features
    horizontal_values = []

    for features in [left_features, right_features]:
        horizontal_values.append(np.mean(list(features.values())))

    if len(horizontal_values) < 2:
        return 0.0

    return float(np.var(horizontal_values))


def gaze_vertical_variance(up_features: dict[str, float], down_features: dict[str, float]) -> float:
    """Calculate variance in vertical gaze direction features.

    Args:
        up_features: Features from upward gaze poses.
        down_features: Features from downward gaze poses.

    Returns:
        Vertical variance value.
    """
    # Combine up and down vertical gaze features
    vertical_values = []

    for features in [up_features, down_features]:
        vertical_values.append(np.mean(list(features.values())))

    if len(vertical_values) < 2:
        return 0.0

    return float(np.var(vertical_values))


def gaze_transition_smoothness(pose_features: dict[str, npt.NDArray[np.float32]]) -> float:
    """Calculate smoothness of transitions between poses.

    Args:
        pose_features: Dictionary mapping pose names to feature vectors.

    Returns:
        Smoothness score (0-1, 1 is perfectly smooth).
    """
    if len(pose_features) < 2:
        return 1.0

    feature_matrix = np.array(list(pose_features.values()))

    # Calculate differences between consecutive poses
    diffs = np.diff(feature_matrix, axis=0)
    diff_magnitudes = np.linalg.norm(diffs, axis=1)

    # Lower variance in differences means smoother transitions
    if len(diff_magnitudes) == 0:
        return 1.0

    smoothness = 1 / (1 + np.std(diff_magnitudes))

    return float(smoothness)


def asymmetry_index(
    left_features: dict[str, npt.NDArray[np.float32]],
    right_features: dict[str, npt.NDArray[np.float32]],
) -> float:
    """Calculate overall asymmetry between left and right eyes.

    Args:
        left_features: All features from left eye poses.
        right_features: All features from right eye poses.

    Returns:
        Asymmetry index (0-1, 0 is perfectly symmetric).
    """
    if not left_features or not right_features:
        return 0.0

    # Flatten all features
    left_all = np.concatenate([v.flatten() for v in left_features.values()])
    right_all = np.concatenate([v.flatten() for v in right_features.values()])

    # Take minimum length
    min_len = min(len(left_all), len(right_all))
    left_all = left_all[:min_len]
    right_all = right_all[:min_len]

    # Normalize
    left_norm = np.linalg.norm(left_all)
    right_norm = np.linalg.norm(right_all)

    if left_norm == 0 or right_norm == 0:
        return 1.0

    left_all = left_all / left_norm
    right_all = right_all / right_norm

    # Calculate dissimilarity
    asymmetry = np.linalg.norm(left_all - right_all) / np.sqrt(2)

    return float(min(1.0, asymmetry))


def extract_all_cross_pose_features(
    all_pose_features: dict[str, dict[str, float]],
    available_poses: list[str],
) -> dict[str, float]:
    """Extract all cross-pose features.

    Args:
        all_pose_features: Dictionary mapping pose names to their feature dictionaries.
        available_poses: List of available pose names.

    Returns:
        Dictionary of cross-pose features.
    """
    features = {}

    # Separate left and right eyes
    left_poses = {k: v for k, v in all_pose_features.items() if k.startswith("L")}
    right_poses = {k: v for k, v in all_pose_features.items() if k.startswith("R")}

    # Convert feature dicts to arrays for analysis
    def features_to_array(feat_dict: dict[str, float]) -> npt.NDArray:
        return np.array(list(feat_dict.values()), dtype=np.float32)

    left_arrays = {k: features_to_array(v) for k, v in left_poses.items() if v}
    right_arrays = {k: features_to_array(v) for k, v in right_poses.items() if v}

    # Inter-pose variance
    if left_arrays or right_arrays:
        all_arrays = {**left_arrays, **right_arrays}
        features.update(inter_pose_variance(all_arrays, "geo"))
        features.update(inter_pose_variance(all_arrays, "tex"))

    # Left-right symmetry
    if left_poses and right_poses:
        # Use neutral poses for symmetry
        left_neutral = left_poses.get("LN", {})
        right_neutral = right_poses.get("RN", {})

        if left_neutral and right_neutral:
            features["left_right_geo_sym"] = left_right_symmetry(left_neutral, right_neutral, "geo")
            features["left_right_tex_sym"] = left_right_symmetry(left_neutral, right_neutral, "tex")

    # Gaze direction consistency
    if left_arrays:
        features["gaze_dir_consistency"] = gaze_direction_consistency(left_arrays)

    # Pose change magnitude
    if left_arrays or right_arrays:
        all_arrays = {**left_arrays, **right_arrays}
        features["pose_change_magnitude"] = pose_change_magnitude(all_arrays)

    # Dominant and stable poses
    if left_arrays or right_arrays:
        all_arrays = {**left_arrays, **right_arrays}
        features["dominant_pose_feature"] = float(dominant_pose_feature(all_arrays))
        features["stable_pose_feature"] = float(stable_pose_feature(all_arrays))

    # Gaze pattern entropy
    if left_arrays or right_arrays:
        all_arrays = {**left_arrays, **right_arrays}
        features["gaze_pattern_entropy"] = gaze_pattern_entropy(all_arrays)

    # Abnormal pose count
    if left_arrays or right_arrays:
        all_arrays = {**left_arrays, **right_arrays}
        features["abnormal_pose_count"] = float(abnormal_pose_count(all_arrays))

    # Pose completeness
    all_expected_poses = [
        "LDown",
        "LLeft",
        "LN",
        "LRight",
        "LUp",
        "RDown",
        "RLeft",
        "RN",
        "RRight",
        "RUp",
    ]
    features["pose_completeness"] = pose_completeness(available_poses)
    features["effective_pose_count"] = float(len(available_poses))
    features["missing_pose_pattern"] = float(missing_pose_pattern(available_poses, all_expected_poses))

    # Horizontal and vertical variance
    left_left = left_poses.get("LLeft", {})
    left_right = left_poses.get("LRight", {})
    if left_left and left_right:
        features["gaze_horizontal_var"] = gaze_horizontal_variance(left_left, left_right)

    left_up = left_poses.get("LUp", {})
    left_down = left_poses.get("LDown", {})
    if left_up and left_down:
        features["gaze_vertical_var"] = gaze_vertical_variance(left_up, left_down)

    # Transition smoothness
    if left_arrays or right_arrays:
        all_arrays = {**left_arrays, **right_arrays}
        features["gaze_transition_smoothness"] = gaze_transition_smoothness(all_arrays)

    # Asymmetry index
    if left_arrays and right_arrays:
        features["asymmetry_index"] = asymmetry_index(left_arrays, right_arrays)

    # Quality metrics (placeholder - would need actual quality assessment)
    features["outlier_pose_ratio"] = features.get("abnormal_pose_count", 0) / max(1, len(available_poses))
    features["confidence_score"] = features.get("pose_completeness", 0.0)

    # Fill in missing values with 0
    default_features = [
        "inter_pose_geo_var",
        "inter_pose_tex_var",
        "left_right_geo_sym",
        "left_right_tex_sym",
        "gaze_dir_consistency",
        "pose_change_magnitude",
        "dominant_pose_feature",
        "stable_pose_feature",
        "gaze_pattern_entropy",
        "abnormal_pose_count",
        "pose_completeness",
        "effective_pose_count",
        "missing_pose_pattern",
        "gaze_horizontal_var",
        "gaze_vertical_var",
        "gaze_transition_smoothness",
        "asymmetry_index",
        "outlier_pose_ratio",
        "confidence_score",
    ]

    for feat_name in default_features:
        if feat_name not in features:
            features[feat_name] = 0.0

    return features
