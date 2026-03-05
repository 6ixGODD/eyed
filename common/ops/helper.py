"""High-level feature extraction helper for eye images."""

from __future__ import annotations

import numpy.typing as npt

from .cross_pose import extract_all_cross_pose_features
from .geometric import extract_all_geometric_features
from .texture import extract_all_texture_features


def extract_all_features_from_images(images: dict[str, npt.NDArray], pixel_size: float = 1.0) -> dict[str, float]:
    """Extract all features from 10 eye pose images.

    This function extracts geometric, texture, and cross-pose features from
    a complete set of eye images across different gaze directions.

    Args:
        images: Dictionary mapping pose names to image arrays.
            Expected keys: LDown, LLeft, LN, LRight, LUp,
                           RDown, RLeft, RN, RRight, RUp
        pixel_size: Physical size of one pixel (mm).

    Returns:
        Dictionary containing all extracted features with their values.
        Includes geometric features, texture features, and cross-pose features.
    """
    all_features = {}
    pose_features = {}
    available_poses = []

    # Expected pose names
    expected_poses = [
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

    # Extract features for each available pose
    for pose in expected_poses:
        if pose not in images:
            continue

        image = images[pose]
        if image is None or image.size == 0:
            continue

        available_poses.append(pose)

        # Extract geometric features
        geo_features = extract_all_geometric_features(
            image=image,
            pose=pose,
            pixel_size=pixel_size,
        )
        all_features.update(geo_features)

        # Extract texture features
        tex_features = extract_all_texture_features(
            image=image,
            pose=pose,
        )
        all_features.update(tex_features)

        # Store combined features for cross-pose analysis
        pose_features[pose] = {**geo_features, **tex_features}

    # Extract cross-pose features if we have any poses
    if pose_features:
        cross_pose_features = extract_all_cross_pose_features(
            all_pose_features=pose_features,
            available_poses=available_poses,
        )
        all_features.update(cross_pose_features)

    return all_features


def extract_features_by_category(
    images: dict[str, npt.NDArray],
    pixel_size: float = 1.0,
) -> dict[str, dict[str, float]]:
    """Extract features organized by category.

    Args:
        images: Dictionary mapping pose names to image arrays.
        pixel_size: Physical size of one pixel (mm).

    Returns:
        Dictionary with three categories:
        - "geometric": All geometric features
        - "texture": All texture features
        - "cross_pose": All cross-pose features
    """
    geometric_features = {}
    texture_features = {}
    pose_features = {}
    available_poses = []

    expected_poses = [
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

    # Extract features for each pose
    for pose in expected_poses:
        if pose not in images:
            continue

        image = images[pose]
        if image is None or image.size == 0:
            continue

        available_poses.append(pose)

        # Geometric features
        geo_feats = extract_all_geometric_features(
            image=image,
            pose=pose,
            pixel_size=pixel_size,
        )
        geometric_features.update(geo_feats)

        # Texture features
        tex_feats = extract_all_texture_features(
            image=image,
            pose=pose,
        )
        texture_features.update(tex_feats)

        # Store for cross-pose
        pose_features[pose] = {**geo_feats, **tex_feats}

    # Cross-pose features
    cross_pose_features = {}
    if pose_features:
        cross_pose_features = extract_all_cross_pose_features(
            all_pose_features=pose_features,
            available_poses=available_poses,
        )

    return {
        "geometric": geometric_features,
        "texture": texture_features,
        "cross_pose": cross_pose_features,
    }
