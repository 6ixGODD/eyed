"""Example script for extracting eye image features from a directory.

This script demonstrates how to:
1. Load 10 eye pose images from a directory
2. Extract all features (geometric, texture, cross-pose)
3. Print the results to console

Usage:
    python examples/extract_features_example.py <directory_path>
    python examples/extract_features_example.py /path/to/images

Directory structure:
    <directory_path>/
        ├── LDown.jpg
        ├── LLeft.jpg
        ├── LN.jpg
        ├── LRight.jpg
        ├── LUp.jpg
        ├── RDown.jpg
        ├── RLeft.jpg
        ├── RN.jpg
        ├── RRight.jpg
        └── RUp.jpg
"""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
import numpy.typing as npt

# ROOT
ROOT_DIR = Path(__file__).parent.parent

# Add ROOT to sys.path for imports
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from common.ops import extract_all_features_from_images


def load_images_from_directory(directory: str | Path) -> dict[str, npt.NDArray]:
    """Load all 10 pose images from a directory.

    Args:
        directory: Path to directory containing pose images.

    Returns:
        Dictionary mapping pose names to image arrays.

    Raises:
        FileNotFoundError: If directory doesn't exist.
        ValueError: If no valid images are found.
    """
    dir_path = Path(directory)

    if not dir_path.exists():
        raise FileNotFoundError(f"Directory not found: {directory}")

    if not dir_path.is_dir():
        raise ValueError(f"Path is not a directory: {directory}")

    # Expected pose names
    pose_names = [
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

    images = {}
    loaded_count = 0

    print(f"Loading images from: {dir_path}")
    print("-" * 60)

    for pose in pose_names:
        # Try common image extensions
        found = False
        for ext in [".jpg", ".jpeg", ".png", ".bmp", ".tiff"]:
            image_path = dir_path / f"{pose}{ext}"

            if image_path.exists():
                # Load image
                img = cv2.imread(str(image_path))

                if img is not None:
                    # Convert BGR to RGB
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    images[pose] = img
                    loaded_count += 1
                    print(f"✓ Loaded {pose:8s} - Shape: {img.shape}")
                    found = True
                    break

        if not found:
            print(f"✗ Missing {pose:8s}")

    print("-" * 60)
    print(f"Successfully loaded {loaded_count}/10 images\n")

    if loaded_count == 0:
        raise ValueError("No valid images found in directory")

    return images


def print_features_summary(features: dict[str, float]) -> None:
    """Print a summary of extracted features.

    Args:
        features: Dictionary of feature names and values.
    """
    print("=" * 80)
    print("FEATURE EXTRACTION RESULTS")
    print("=" * 80)
    print(f"Total features extracted: {len(features)}")
    print()

    # Group features by category
    geometric_feats = {k: v for k, v in features.items() if "_geo_" in k}
    texture_feats = {k: v for k, v in features.items() if "_tex_" in k}
    cross_pose_feats = {k: v for k, v in features.items() if k not in geometric_feats and k not in texture_feats}

    print(f"├─ Geometric features:  {len(geometric_feats)}")
    print(f"├─ Texture features:    {len(texture_feats)}")
    print(f"└─ Cross-pose features: {len(cross_pose_feats)}")
    print()


def print_features_detailed(features: dict[str, float], max_display: int = 50) -> None:
    """Print detailed feature values.

    Args:
        features: Dictionary of feature names and values.
        max_display: Maximum number of features to display.
    """
    print("=" * 80)
    print("DETAILED FEATURE VALUES")
    print("=" * 80)

    # Group by category
    categories = {
        "Geometric Features": {k: v for k, v in features.items() if "_geo_" in k},
        "Texture Features": {k: v for k, v in features.items() if "_tex_" in k},
        "Cross-Pose Features": {k: v for k, v in features.items() if "_geo_" not in k and "_tex_" not in k},
    }

    for category_name, category_features in categories.items():
        if not category_features:
            continue

        print(f"\n{category_name} ({len(category_features)} features)")
        print("-" * 80)

        # Sort features by name
        sorted_features = sorted(category_features.items())

        # Display first N features
        display_count = min(max_display, len(sorted_features))

        for i, (name, value) in enumerate(sorted_features[:display_count]):
            # Format value
            if abs(value) < 0.0001 and value != 0:
                value_str = f"{value:.6e}"
            else:
                value_str = f"{value:.6f}"

            print(f"  {name:50s} = {value_str:>15s}")

        if len(sorted_features) > display_count:
            remaining = len(sorted_features) - display_count
            print(f"  ... and {remaining} more features")

    print("=" * 80)


def print_features_statistics(features: dict[str, float]) -> None:
    """Print statistical summary of feature values.

    Args:
        features: Dictionary of feature names and values.
    """
    values = np.array(list(features.values()))

    print("\n" + "=" * 80)
    print("FEATURE VALUE STATISTICS")
    print("=" * 80)
    print(f"Count:    {len(values)}")
    print(f"Mean:     {np.mean(values):.6f}")
    print(f"Std:      {np.std(values):.6f}")
    print(f"Min:      {np.min(values):.6f}")
    print(f"Max:      {np.max(values):.6f}")
    print(f"Median:   {np.median(values):.6f}")
    print("=" * 80)
    print()


def save_features_to_file(features: dict[str, float], output_path: str | Path) -> None:
    """Save features to a text file.

    Args:
        features: Dictionary of feature names and values.
        output_path: Path to output file.
    """
    output_path = Path(output_path)

    with open(output_path, "w") as f:
        f.write("Feature Name,Value\n")
        for name, value in sorted(features.items()):
            f.write(f"{name},{value}\n")

    print(f"Features saved to: {output_path}")


def main() -> None:
    """Main function."""
    # Parse command line arguments
    if len(sys.argv) < 2:
        print("Usage: python extract_features_example.py <directory_path>")
        print()
        print("Example:")
        print("  python extract_features_example.py ./sample_images")
        print("  python extract_features_example.py /path/to/eye/images")
        sys.exit(1)

    directory = sys.argv[1]

    try:
        # Load images
        images = load_images_from_directory(directory)

        # Extract all features
        print("Extracting features...")
        print("-" * 60)
        features = extract_all_features_from_images(images, pixel_size=1.0)
        print("✓ Feature extraction complete!")
        print()

        # Print summary
        print_features_summary(features)

        # Print detailed features (first 50 per category)
        print_features_detailed(features, max_display=20)

        # Print statistics
        print_features_statistics(features)

        # Optionally save to file
        output_file = Path(directory) / "extracted_features.csv"
        save_features_to_file(features, output_file)
        print()

    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
