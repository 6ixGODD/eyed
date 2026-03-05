from __future__ import annotations

import typing as t

import cv2
import numpy as np
import numpy.typing as npt
from scipy import stats
from skimage.feature import graycomatrix
from skimage.feature import graycoprops
from skimage.feature import local_binary_pattern


def prepare_grayscale(image: npt.NDArray) -> npt.NDArray:
    """Convert image to grayscale if needed.

    Args:
        image: Input image.

    Returns:
        Grayscale image.
    """
    if len(image.shape) == 3:
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    return image.copy()


def tex_glcm_features(
    image: npt.NDArray,
    distances: t.Sequence[int] = (1,),
    angles: t.Sequence[float] = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4),
    levels: int = 256,
) -> dict[str, float]:
    """Extract Gray Level Co-occurrence Matrix (GLCM) features.

    Args:
        image: Input grayscale image.
        distances: List of pixel pair distances.
        angles: List of angles for pixel pairs.
        levels: Number of gray levels.

    Returns:
        Dictionary of GLCM features.
    """
    gray = prepare_grayscale(image)

    # Normalize to levels
    if levels < 256:
        gray = (gray / 256 * levels).astype(np.uint8)

    # Compute GLCM
    glcm = graycomatrix(
        gray,
        distances=distances,
        angles=angles,
        levels=levels,
        symmetric=True,
        normed=True,
    )

    # Extract properties (averaged over distances and angles)
    features = {}

    props = {
        "contrast": "contrast",
        "correlation": "correlation",
        "energy": "energy",
        "homogeneity": "homogeneity",
        "dissimilarity": "dissimilarity",
        "ASM": "ASM",
    }

    for prop_name, prop_key in props.items():
        try:
            values = graycoprops(glcm, prop_key)
            features[f"glcm_{prop_name}"] = float(np.mean(values))
        except:
            features[f"glcm_{prop_name}"] = 0.0

    # Calculate additional GLCM features manually
    glcm_mean = np.mean(glcm, axis=(2, 3))

    # Entropy
    glcm_norm = glcm_mean / (np.sum(glcm_mean) + 1e-10)
    # noinspection PyUnresolvedReferences
    entropy = -np.sum(glcm_norm * np.log2(glcm_norm + 1e-10))
    features["glcm_entropy"] = float(entropy)

    # Variance
    i, j = np.meshgrid(
        range(glcm_mean.shape[0]), range(glcm_mean.shape[1]), indexing="ij"
    )
    mean_i = np.sum(i * glcm_norm)
    variance = np.sum(glcm_norm * ((i - mean_i) ** 2))
    features["glcm_variance"] = float(variance)

    # Autocorrelation
    autocorr = np.sum(glcm_norm * i * j)
    features["glcm_autocorr"] = float(autocorr)

    # Cluster shade and prominence
    mu_i = np.sum(i * glcm_norm)
    mu_j = np.sum(j * glcm_norm)
    cluster_shade = np.sum(glcm_norm * ((i + j - mu_i - mu_j) ** 3))
    cluster_prom = np.sum(glcm_norm * ((i + j - mu_i - mu_j) ** 4))
    features["glcm_cluster_shade"] = float(cluster_shade)
    features["glcm_cluster_prom"] = float(cluster_prom)

    # Max probability
    max_prob = np.max(glcm_norm)
    features["glcm_max_prob"] = float(max_prob)

    # Inverse difference moment
    idm = np.sum(glcm_norm / (1 + (i - j) ** 2))
    features["glcm_inv_diff_mom"] = float(idm)

    return features


def tex_lbp_features(
    image: npt.NDArray,
    radius: int = 1,
    n_points: int = 8,
    method: str = "uniform",
) -> dict[str, float]:
    """Extract Local Binary Pattern (LBP) features.

    Args:
        image: Input grayscale image.
        radius: Radius of circle.
        n_points: Number of circularly symmetric neighbor points.
        method: Method for LBP calculation ('uniform', 'default', 'ror', 'var').

    Returns:
        Dictionary of LBP features.
    """
    gray = prepare_grayscale(image)

    # Compute LBP
    lbp = local_binary_pattern(gray, n_points, radius, method=method)

    features = {
        "lbp_mean": float(np.mean(lbp)),
        "lbp_variance": float(np.var(lbp)),
        "lbp_skewness": float(stats.skew(lbp.flatten())),
        "lbp_kurtosis": float(stats.kurtosis(lbp.flatten()))
    }

    # Basic statistics

    # Histogram-based features
    n_bins = int(lbp.max() + 1)
    hist, _ = np.histogram(lbp, bins=n_bins, range=(0, n_bins), density=True)

    # Top 10 modes
    top_indices = np.argsort(hist)[-10:][::-1]
    for i, idx in enumerate(top_indices, 1):
        features[f"lbp_mode_{i}"] = float(hist[idx])

    # Fill remaining modes with 0 if less than 10
    for i in range(len(top_indices) + 1, 11):
        features[f"lbp_mode_{i}"] = 0.0

    # Uniformity
    hist_nonzero = hist[hist > 0]
    uniformity = np.sum(hist_nonzero**2)
    features["lbp_uniformity"] = float(uniformity)

    return features


def tex_gabor_features(
    image: npt.NDArray,
    frequencies: t.Sequence[float] = (0.1, 0.2, 0.3, 0.4),
    thetas: t.Sequence[float] = (0, np.pi / 3, 2 * np.pi / 3),
    sigma: float = 3.0,
) -> dict[str, float]:
    """Extract Gabor filter bank features.

    Args:
        image: Input grayscale image.
        frequencies: List of frequencies for Gabor filters.
        thetas: List of orientations for Gabor filters.
        sigma: Standard deviation of Gaussian envelope.

    Returns:
        Dictionary of Gabor features (mean responses).
    """
    gray = prepare_grayscale(image)
    gray = gray.astype(np.float32)

    features = {}
    idx = 1

    for frequency in frequencies:
        for theta in thetas:
            # Create Gabor kernel
            kernel = cv2.getGaborKernel(
                ksize=(31, 31),
                sigma=sigma,
                theta=theta,
                lambd=1.0 / frequency,
                gamma=0.5,
                psi=0,
            )

            # Apply filter
            filtered = cv2.filter2D(gray, cv2.CV_32F, kernel)

            # Extract mean response
            features[f"gabor_mean_{idx}"] = float(np.mean(np.abs(filtered)))
            idx += 1

    return features


def tex_wavelet_features(
    image: npt.NDArray,
    level: int = 3,
) -> dict[str, float]:
    """Extract wavelet decomposition features.

    Args:
        image: Input grayscale image.
        level: Decomposition level.

    Returns:
        Dictionary of wavelet features.
    """
    gray = prepare_grayscale(image)

    features = {}

    # Simple Haar wavelet decomposition using OpenCV
    current = gray.astype(np.float32)

    for lvl in range(1, level + 1):
        h, w = current.shape

        # Make dimensions even
        if h % 2 != 0:
            current = current[: h - 1, :]
        if w % 2 != 0:
            current = current[:, : w - 1]

        # Apply simple Haar transform
        # Approximation (LL)
        approx = (
            current[::2, ::2]
            + current[1::2, ::2]
            + current[::2, 1::2]
            + current[1::2, 1::2]
        ) / 4

        # Horizontal detail (LH)
        detail_h = (
            current[::2, ::2]
            + current[1::2, ::2]
            - current[::2, 1::2]
            - current[1::2, 1::2]
        ) / 4

        # Vertical detail (HL)
        detail_v = (
            current[::2, ::2]
            - current[1::2, ::2]
            + current[::2, 1::2]
            - current[1::2, 1::2]
        ) / 4

        # Diagonal detail (HH)
        detail_d = (
            current[::2, ::2]
            - current[1::2, ::2]
            - current[::2, 1::2]
            + current[1::2, 1::2]
        ) / 4

        # Energy features
        features[f"wavelet_approx_{lvl}"] = float(np.sum(approx**2))
        features[f"wavelet_detail_H_{lvl}"] = float(np.sum(detail_h**2))
        features[f"wavelet_detail_V_{lvl}"] = float(np.sum(detail_v**2))
        features[f"wavelet_detail_D_{lvl}"] = float(np.sum(detail_d**2))

        # Use approximation for next level
        current = approx

    # Wavelet entropy
    all_energies = [features[k] for k in features if "wavelet" in k]
    total_energy = sum(all_energies) + 1e-10
    energy_probs = np.array(all_energies) / total_energy
    # noinspection PyUnresolvedReferences
    entropy = -np.sum(energy_probs * np.log2(energy_probs + 1e-10))
    features["wavelet_entropy"] = float(entropy)

    return features


def tex_statistical_features(image: npt.NDArray) -> dict[str, float]:
    """Extract basic statistical texture features.

    Args:
        image: Input grayscale image.

    Returns:
        Dictionary of statistical features.
    """
    gray = prepare_grayscale(image)

    features = {
        "stat_mean": float(np.mean(gray)),
        "stat_variance": float(np.var(gray)),
        "stat_skewness": float(stats.skew(gray.flatten())),
        "stat_kurtosis": float(stats.kurtosis(gray.flatten()))
    }

    # Basic statistics

    return features


def tex_gradient_features(image: npt.NDArray) -> dict[str, float]:
    """Extract gradient-based texture features.

    Args:
        image: Input grayscale image.

    Returns:
        Dictionary of gradient features.
    """
    gray = prepare_grayscale(image)

    # Compute gradients
    grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)

    # Gradient magnitude
    grad_mag = np.sqrt(grad_x**2 + grad_y**2)

    # Gradient direction
    grad_dir = np.arctan2(grad_y, grad_x)

    features = {"gradient_mean": float(np.mean(grad_mag)), "gradient_var": float(np.var(grad_mag))}

    # Edge density (percentage of pixels with high gradient)
    threshold = np.mean(grad_mag) + np.std(grad_mag)
    edge_density = np.sum(grad_mag > threshold) / grad_mag.size
    features["edge_density"] = float(edge_density)

    # Direction consistency
    # Compute circular variance of gradient directions
    mean_dir = np.arctan2(np.mean(np.sin(grad_dir)), np.mean(np.cos(grad_dir)))
    angular_diff = np.abs(grad_dir - mean_dir)
    angular_diff = np.minimum(angular_diff, 2 * np.pi - angular_diff)
    dir_consistency = 1 - (np.mean(angular_diff) / np.pi)
    features["dir_consistency"] = float(dir_consistency)

    return features


def tex_color_features(image: npt.NDArray) -> dict[str, float]:
    """Extract color-based texture features.

    Args:
        image: Input RGB image.

    Returns:
        Dictionary of color features.
    """
    features = {}

    # If grayscale, create dummy RGB
    if len(image.shape) == 2:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
    else:
        image_rgb = image.copy()

    # Convert to HSV
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)

    # Entropy of each channel
    for i, channel_name in enumerate(["hue", "sat", "val"]):
        channel = hsv[:, :, i]
        hist, _ = np.histogram(channel, bins=256, range=(0, 256), density=True)
        hist = hist[hist > 0]
        # noinspection PyUnresolvedReferences
        entropy = -np.sum(hist * np.log2(hist + 1e-10))
        features[f"color_{channel_name}_entropy"] = float(entropy)

    # RGB channel contrasts
    for i, channel_name in enumerate(["red", "green", "blue"]):
        channel = image_rgb[:, :, i]
        contrast = np.std(channel)
        features[f"color_{channel_name}_contrast"] = float(contrast)

    # Color richness
    # Reshape to list of colors
    pixels = image_rgb.reshape(-1, 3)
    unique_colors = np.unique(pixels, axis=0)
    features["color_richness"] = float(len(unique_colors) / len(pixels))
    features["color_unique_count"] = float(len(unique_colors))

    return features


def extract_all_texture_features(
    image: npt.NDArray,
    pose: str,
) -> dict[str, float]:
    """Extract all texture features from an eye image.

    Args:
        image: Input eye image.
        pose: Pose name (e.g., "LN", "RUp").

    Returns:
        Dictionary mapping feature names to values.
    """
    all_features = {}

    # GLCM features
    glcm_feats = tex_glcm_features(image)
    for k, v in glcm_feats.items():
        all_features[f"{pose}_tex_{k}"] = v

    # LBP features
    lbp_feats = tex_lbp_features(image)
    for k, v in lbp_feats.items():
        all_features[f"{pose}_tex_{k}"] = v

    # Gabor features
    gabor_feats = tex_gabor_features(image)
    for k, v in gabor_feats.items():
        all_features[f"{pose}_tex_{k}"] = v

    # Wavelet features
    wavelet_feats = tex_wavelet_features(image)
    for k, v in wavelet_feats.items():
        all_features[f"{pose}_tex_{k}"] = v

    # Statistical features
    stat_feats = tex_statistical_features(image)
    for k, v in stat_feats.items():
        all_features[f"{pose}_tex_{k}"] = v

    # Gradient features
    grad_feats = tex_gradient_features(image)
    for k, v in grad_feats.items():
        all_features[f"{pose}_tex_{k}"] = v

    # Color features
    color_feats = tex_color_features(image)
    for k, v in color_feats.items():
        all_features[f"{pose}_tex_{k}"] = v

    return all_features
