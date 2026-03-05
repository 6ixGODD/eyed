from __future__ import annotations

import cv2
import numpy as np
import numpy.typing as npt


def extract_contour(image: npt.NDArray, threshold: int = 127) -> npt.NDArray | None:
    """Extract the main contour from an eye image.

    Args:
        image: Input image (grayscale or RGB).
        threshold: Threshold value for binarization.

    Returns:
        Largest contour as a numpy array, or None if no contour found.
    """
    # Convert to grayscale if needed
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    else:
        gray = image.copy()

    # Threshold
    _, binary = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)

    # Find contours
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return None

    # Return the largest contour
    return max(contours, key=cv2.contourArea)


def geo_area(contour: npt.NDArray, pixel_size: float = 1.0) -> float:
    """Calculate contour area.

    Args:
        contour: Input contour.
        pixel_size: Physical size of one pixel (mm).

    Returns:
        Area in physical units squared.
    """
    return cv2.contourArea(contour) * (pixel_size**2)


def geo_perimeter(contour: npt.NDArray, pixel_size: float = 1.0) -> float:
    """Calculate contour perimeter.

    Args:
        contour: Input contour.
        pixel_size: Physical size of one pixel (mm).

    Returns:
        Perimeter in physical units.
    """
    return cv2.arcLength(contour, True) * pixel_size


def geo_compactness(contour: npt.NDArray) -> float:
    """Calculate compactness: P²/(4πA).

    Measures how tightly the shape is packed. Circle has minimum value of 1.

    Args:
        contour: Input contour.

    Returns:
        Compactness value (≥1, lower is more compact).
    """
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    if area == 0:
        return 0.0

    return (perimeter**2) / (4 * np.pi * area)


def geo_circularity(contour: npt.NDArray) -> float:
    """Calculate circularity: 4πA/P².

    Measures how close the shape is to a perfect circle.

    Args:
        contour: Input contour.

    Returns:
        Circularity value (0-1, 1 is perfect circle).
    """
    area = cv2.contourArea(contour)
    perimeter = cv2.arcLength(contour, True)

    if perimeter == 0:
        return 0.0

    return (4 * np.pi * area) / (perimeter**2)


def geo_aspect_ratio(contour: npt.NDArray) -> float:
    """Calculate aspect ratio of bounding rectangle.

    Args:
        contour: Input contour.

    Returns:
        Aspect ratio (width/height).
    """
    _, _, w, h = cv2.boundingRect(contour)

    if h == 0:
        return 0.0

    return w / h


def geo_rectangularity(contour: npt.NDArray) -> float:
    """Calculate rectangularity: A/(bounding rectangle area).

    Args:
        contour: Input contour.

    Returns:
        Rectangularity value (0-1).
    """
    area = cv2.contourArea(contour)
    _, _, w, h = cv2.boundingRect(contour)

    rect_area = w * h
    if rect_area == 0:
        return 0.0

    return area / rect_area


def geo_solidity(contour: npt.NDArray) -> float:
    """Calculate solidity: A/(convex hull area).

    Args:
        contour: Input contour.

    Returns:
        Solidity value (0-1, 1 means convex).
    """
    area = cv2.contourArea(contour)
    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)

    if hull_area == 0:
        return 0.0

    return area / hull_area


def geo_convexity(contour: npt.NDArray) -> float:
    """Calculate convexity: convex hull perimeter / perimeter.

    Args:
        contour: Input contour.

    Returns:
        Convexity value (0-1).
    """
    perimeter = cv2.arcLength(contour, True)
    hull = cv2.convexHull(contour)
    hull_perimeter = cv2.arcLength(hull, True)

    if perimeter == 0:
        return 0.0

    return hull_perimeter / perimeter


def geo_elongation(contour: npt.NDArray) -> float:
    """Calculate elongation: (major_axis - minor_axis) / (major_axis + minor_axis).

    Args:
        contour: Input contour.

    Returns:
        Elongation value (0-1, 0 is circle).
    """
    if len(contour) < 5:
        return 0.0

    ellipse = cv2.fitEllipse(contour)
    major_axis = max(ellipse[1])
    minor_axis = min(ellipse[1])

    if major_axis + minor_axis == 0:
        return 0.0

    return (major_axis - minor_axis) / (major_axis + minor_axis)


def geo_form_factor(contour: npt.NDArray) -> float:
    """Calculate form factor: 4πA/(convex hull perimeter)².

    Args:
        contour: Input contour.

    Returns:
        Form factor value (0-1).
    """
    area = cv2.contourArea(contour)
    hull = cv2.convexHull(contour)
    hull_perimeter = cv2.arcLength(hull, True)

    if hull_perimeter == 0:
        return 0.0

    return (4 * np.pi * area) / (hull_perimeter**2)


def geo_hu_moments(contour: npt.NDArray) -> npt.NDArray[np.float64]:
    """Calculate Hu moments (7 values).

    Hu moments are invariant to translation, rotation, and scale.

    Args:
        contour: Input contour.

    Returns:
        Array of 7 Hu moments (log-transformed).
    """
    moments = cv2.moments(contour)
    hu_moments = cv2.HuMoments(moments).flatten()

    # Log transform to handle large ranges
    hu_moments = -np.sign(hu_moments) * np.log10(np.abs(hu_moments) + 1e-10)

    return hu_moments


def geo_symmetry_horizontal(
    contour: npt.NDArray,
    image_shape: tuple[int, int],
) -> float:
    """Calculate horizontal symmetry.

    Args:
        contour: Input contour.
        image_shape: Shape of the image (height, width).

    Returns:
        Horizontal symmetry value (0-1, 1 is perfectly symmetric).
    """
    moments = cv2.moments(contour)

    if moments["m00"] == 0:
        return 0.0

    centroid_x = moments["m10"] / moments["m00"]
    center_x = image_shape[1] / 2

    return 1 - abs(centroid_x - center_x) / (image_shape[1] / 2)


def geo_symmetry_vertical(contour: npt.NDArray, image_shape: tuple[int, int]) -> float:
    """Calculate vertical symmetry.

    Args:
        contour: Input contour.
        image_shape: Shape of the image (height, width).

    Returns:
        Vertical symmetry value (0-1, 1 is perfectly symmetric).
    """
    moments = cv2.moments(contour)

    if moments["m00"] == 0:
        return 0.0

    centroid_y = moments["m01"] / moments["m00"]
    center_y = image_shape[0] / 2

    return 1 - abs(centroid_y - center_y) / (image_shape[0] / 2)


def geo_centroid_offset(contour: npt.NDArray, image_shape: tuple[int, int]) -> tuple[float, float]:
    """Calculate centroid offset from image center.

    Args:
        contour: Input contour.
        image_shape: Shape of the image (height, width).

    Returns:
        Tuple of (offset_x, offset_y) normalized by image dimensions.
    """
    moments = cv2.moments(contour)

    if moments["m00"] == 0:
        return 0.0, 0.0

    centroid_x = moments["m10"] / moments["m00"]
    centroid_y = moments["m01"] / moments["m00"]

    center_x = image_shape[1] / 2
    center_y = image_shape[0] / 2

    offset_x = (centroid_x - center_x) / image_shape[1]
    offset_y = (centroid_y - center_y) / image_shape[0]

    return offset_x, offset_y


def geo_edge_curvature_stats(contour: npt.NDArray) -> tuple[float, float]:
    """Calculate edge curvature statistics.

    Args:
        contour: Input contour.

    Returns:
        Tuple of (mean_curvature, variance_curvature).
    """
    if len(contour) < 3:
        return 0.0, 0.0

    # Reshape contour for easier processing
    points = contour.reshape(-1, 2).astype(np.float32)

    # Calculate curvature at each point
    curvatures = []
    n = len(points)

    for i in range(n):
        p1 = points[(i - 1) % n]
        p2 = points[i]
        p3 = points[(i + 1) % n]

        # Calculate vectors
        v1 = p2 - p1
        v2 = p3 - p2

        # Calculate angle change (approximation of curvature)
        angle1 = np.arctan2(v1[1], v1[0])
        angle2 = np.arctan2(v2[1], v2[0])

        curvature = abs(angle2 - angle1)
        if curvature > np.pi:
            curvature = 2 * np.pi - curvature

        curvatures.append(curvature)

    curvatures = np.array(curvatures)

    return float(np.mean(curvatures)), float(np.var(curvatures))


def geo_fractal_dimension(contour: npt.NDArray, max_box_size: int = 32) -> float:
    """Calculate fractal dimension using box-counting method.

    Args:
        contour: Input contour.
        max_box_size: Maximum box size for counting.

    Returns:
        Fractal dimension value.
    """
    # Create binary image from contour
    x, y, w, h = cv2.boundingRect(contour)
    size = max(w, h)

    if size == 0:
        return 0.0

    # Draw contour on binary image
    binary = np.zeros((size, size), dtype=np.uint8)
    shifted_contour = contour - [x, y]
    cv2.drawContours(binary, [shifted_contour], -1, 255, 1)

    # Box counting
    box_sizes = []
    counts = []

    for box_size in range(1, min(max_box_size, size // 2) + 1, 2):
        count = 0
        for i in range(0, size, box_size):
            for j in range(0, size, box_size):
                box = binary[i : i + box_size, j : j + box_size]
                if np.any(box):
                    count += 1

        if count > 0:
            box_sizes.append(box_size)
            counts.append(count)

    if len(box_sizes) < 2:
        return 0.0

    # Fit line in log-log space
    coeffs = np.polyfit(np.log(box_sizes), np.log(counts), 1)

    return -coeffs[0]


def geo_edge_direction_entropy(contour: npt.NDArray, n_bins: int = 8) -> float:
    """Calculate entropy of edge direction distribution.

    Args:
        contour: Input contour.
        n_bins: Number of direction bins.

    Returns:
        Direction entropy value.
    """
    if len(contour) < 2:
        return 0.0

    points = contour.reshape(-1, 2).astype(np.float32)
    n = len(points)

    # Calculate edge directions
    directions = []
    for i in range(n):
        p1 = points[i]
        p2 = points[(i + 1) % n]

        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]

        angle = np.arctan2(dy, dx)
        directions.append(angle)

    # Histogram of directions
    hist, _ = np.histogram(directions, bins=n_bins, range=(-np.pi, np.pi))

    # Calculate entropy
    hist = hist / (np.sum(hist) + 1e-10)
    hist = hist[hist > 0]

    # noinspection PyUnresolvedReferences
    entropy = -np.sum(hist * np.log2(hist + 1e-10))

    return float(entropy)


def pupil_area_ratio(pupil_contour: npt.NDArray, eye_contour: npt.NDArray) -> float:
    """Calculate pupil to eye area ratio.

    Args:
        pupil_contour: Pupil contour.
        eye_contour: Eye contour.

    Returns:
        Pupil area ratio (0-1).
    """
    pupil_area = cv2.contourArea(pupil_contour)
    eye_area = cv2.contourArea(eye_contour)

    if eye_area == 0:
        return 0.0

    return pupil_area / eye_area


def pupil_eccentricity(pupil_contour: npt.NDArray, eye_contour: npt.NDArray) -> float:
    """Calculate pupil eccentricity (distance from eye center).

    Args:
        pupil_contour: Pupil contour.
        eye_contour: Eye contour.

    Returns:
        Normalized eccentricity distance.
    """
    # Get centroids
    pupil_moments = cv2.moments(pupil_contour)
    eye_moments = cv2.moments(eye_contour)

    if pupil_moments["m00"] == 0 or eye_moments["m00"] == 0:
        return 0.0

    pupil_cx = pupil_moments["m10"] / pupil_moments["m00"]
    pupil_cy = pupil_moments["m01"] / pupil_moments["m00"]

    eye_cx = eye_moments["m10"] / eye_moments["m00"]
    eye_cy = eye_moments["m01"] / eye_moments["m00"]

    # Calculate distance
    distance = np.sqrt((pupil_cx - eye_cx) ** 2 + (pupil_cy - eye_cy) ** 2)

    # Normalize by eye size
    eye_radius = np.sqrt(cv2.contourArea(eye_contour) / np.pi)

    if eye_radius == 0:
        return 0.0

    return distance / eye_radius


def pupil_circularity(pupil_contour: npt.NDArray) -> float:
    """Calculate pupil circularity.

    Args:
        pupil_contour: Pupil contour.

    Returns:
        Circularity value (0-1).
    """
    return geo_circularity(pupil_contour)


def pupil_iris_concentric(pupil_contour: npt.NDArray, iris_contour: npt.NDArray) -> float:
    """Calculate how concentric the pupil is with iris.

    Args:
        pupil_contour: Pupil contour.
        iris_contour: Iris contour.

    Returns:
        Concentricity value (0-1, 1 is perfectly concentric).
    """
    # Get centroids
    pupil_moments = cv2.moments(pupil_contour)
    iris_moments = cv2.moments(iris_contour)

    if pupil_moments["m00"] == 0 or iris_moments["m00"] == 0:
        return 0.0

    pupil_cx = pupil_moments["m10"] / pupil_moments["m00"]
    pupil_cy = pupil_moments["m01"] / pupil_moments["m00"]

    iris_cx = iris_moments["m10"] / iris_moments["m00"]
    iris_cy = iris_moments["m01"] / iris_moments["m00"]

    # Calculate distance
    distance = np.sqrt((pupil_cx - iris_cx) ** 2 + (pupil_cy - iris_cy) ** 2)

    # Get iris radius
    iris_radius = np.sqrt(cv2.contourArea(iris_contour) / np.pi)

    if iris_radius == 0:
        return 0.0

    return 1 - (distance / iris_radius)


def extract_all_geometric_features(image: npt.NDArray, pose: str, pixel_size: float = 1.0) -> dict[str, float]:
    """Extract all geometric features from an eye image.

    Args:
        image: Input eye image.
        pose: Pose name (e.g., "LN", "RUp").
        pixel_size: Physical size of one pixel (mm).

    Returns:
        Dictionary mapping feature names to values.
    """
    features = {}

    # Extract contour
    contour = extract_contour(image)

    if contour is None:
        # Return zero features if no contour found
        feature_names = [
            "area",
            "perimeter",
            "compactness",
            "circularity",
            "aspect_ratio",
            "rectangularity",
            "solidity",
            "convexity",
            "elongation",
            "form_factor",
            "hu_moment_1",
            "hu_moment_2",
            "hu_moment_3",
            "hu_moment_4",
            "hu_moment_5",
            "hu_moment_6",
            "hu_moment_7",
            "sym_horizontal",
            "sym_vertical",
            "centroid_offset_x",
            "centroid_offset_y",
            "edge_length",
            "edge_curv_mean",
            "edge_curv_var",
            "fractal_dim",
            "edge_dir_entropy",
        ]
        for name in feature_names:
            features[f"{pose}_geo_{name}"] = 0.0
        return features

    # Basic morphology
    features[f"{pose}_geo_area"] = geo_area(contour, pixel_size)
    features[f"{pose}_geo_perimeter"] = geo_perimeter(contour, pixel_size)
    features[f"{pose}_geo_compactness"] = geo_compactness(contour)
    features[f"{pose}_geo_circularity"] = geo_circularity(contour)
    features[f"{pose}_geo_aspect_ratio"] = geo_aspect_ratio(contour)
    features[f"{pose}_geo_rectangularity"] = geo_rectangularity(contour)
    features[f"{pose}_geo_solidity"] = geo_solidity(contour)
    features[f"{pose}_geo_convexity"] = geo_convexity(contour)
    features[f"{pose}_geo_elongation"] = geo_elongation(contour)
    features[f"{pose}_geo_form_factor"] = geo_form_factor(contour)

    # Hu moments
    hu_moments = geo_hu_moments(contour)
    for i, hu_val in enumerate(hu_moments, 1):
        features[f"{pose}_geo_hu_moment_{i}"] = float(hu_val)

    # Symmetry
    image_shape = image.shape[:2]
    features[f"{pose}_geo_sym_horizontal"] = geo_symmetry_horizontal(contour, image_shape)
    features[f"{pose}_geo_sym_vertical"] = geo_symmetry_vertical(contour, image_shape)

    offset_x, offset_y = geo_centroid_offset(contour, image_shape)
    features[f"{pose}_geo_centroid_offset_x"] = offset_x
    features[f"{pose}_geo_centroid_offset_y"] = offset_y

    # Edge features
    features[f"{pose}_geo_edge_length"] = geo_perimeter(contour, pixel_size)
    curv_mean, curv_var = geo_edge_curvature_stats(contour)
    features[f"{pose}_geo_edge_curv_mean"] = curv_mean
    features[f"{pose}_geo_edge_curv_var"] = curv_var
    features[f"{pose}_geo_fractal_dim"] = geo_fractal_dimension(contour)
    features[f"{pose}_geo_edge_dir_entropy"] = geo_edge_direction_entropy(contour)

    return features
