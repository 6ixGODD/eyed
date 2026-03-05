#!/usr/bin/env python3
"""Feature Extraction Script.

This script extracts features for eye image datasets and serializes them
to CSV, PKL, or both formats.

Usage:
    python extract.py --dataset data/dataset_dir --output outputs --format csv
    python extract.py --dataset data/dataset_dir --output outputs --format pkl
    python extract.py --dataset data/dataset_dir --output outputs --format all
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import numpy as np
import pandas as pd
import PIL.Image as Image

from common.cli.console import error
from common.cli.console import info
from common.cli.console import separator
from common.cli.console import success
from common.cli.console import table_dict
from common.cli.console import warning
from common.dataset import Dataset
from common.dataset import EyeImageDataset
from common.ops import extract_all_features_from_images


def extract_features(
    dataset_dir: pathlib.Path,
    output_dir: pathlib.Path,
    output_format: str = "all",
) -> None:
    """
    Extract features from a dataset directory and serialize them.

    Args:
        dataset_dir: Path to directory containing input samples.
        output_dir: Path to the output directory for saving results.
        output_format: Output format: "csv", "pkl", or "all".

    Raises:
        ValueError: If an invalid output format is specified.
    """
    # Ensure output directory exists
    output_dir.mkdir(parents=True, exist_ok=True)

    # Initialize results
    results = []
    sample_ids = []

    # Prepare CSV and PKL output paths
    output_csv_path = output_dir / "features.csv"
    output_pkl_path = output_dir / "features.pkl"

    # Scan dataset directory
    sample_dirs = sorted([d for d in dataset_dir.iterdir() if d.is_dir()])
    info(f"Scanning dataset directory: {dataset_dir}")
    info(f"Found {len(sample_dirs)} sample directories")

    # Extract features from each sample
    for sample_dir in sample_dirs:
        sample_id = sample_dir.name
        images = {}

        # Load images for each pose
        for pose in EyeImageDataset.POSES:
            image_path = sample_dir / f"{pose}.jpg"
            if image_path.exists():
                images[pose] = np.array(Image.open(image_path))
            else:
                warning(f"Missing image for pose '{pose}' in '{sample_dir}'")

        # Skip samples with incomplete data
        if len(images) < len(EyeImageDataset.POSES):
            error(f"Skipping sample '{sample_id}' due to missing images")
            continue

        # Extract all features for the sample
        try:
            features = extract_all_features_from_images(images)
            results.append(features)
            sample_ids.append(sample_id)
            success(f"Extracted features from sample '{sample_id}'")
        except Exception as e:
            error(f"Failed to extract features from sample '{sample_id}': {e}")

    if not results:
        error("No valid samples processed. Exiting.")
        return

    # Convert results to DataFrame
    df = pd.DataFrame(results)
    df.insert(0, "id", sample_ids)  # Add sample IDs as the first column

    # Standardize feature names for info property
    feature_names = [col for col in df.columns if col != "id"]

    # Save to CSV
    if output_format in {"csv", "all"}:
        df.to_csv(output_csv_path, index=False)
        success(f"Features saved to CSV: {output_csv_path}")

    # Save to PKL
    if output_format in {"pkl", "all"}:
        dataset = Dataset(
            ids=np.array(sample_ids, dtype=np.str_),
            data=df[feature_names].to_numpy(dtype=np.float32),
            target=np.zeros(len(sample_ids), dtype=np.uint8),  # No target labels provided
            info=feature_names,
        )
        dataset.dump(output_pkl_path)
        success(f"Features saved to PKL: {output_pkl_path}")

    # Summary statistics
    separator()
    info("Feature Extraction Summary:")
    stats = {
        "Total samples processed": len(sample_ids),
        "Total features extracted": len(feature_names),
        "Output directory": str(output_dir),
        "Output CSV": str(output_csv_path) if output_format in {"csv", "all"} else "N/A",
        "Output PKL": str(output_pkl_path) if output_format in {"pkl", "all"} else "N/A",
    }
    table_dict(stats)
    separator()


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Extract features from structured eye image datasets.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python extract.py --dataset data/dataset_dir --output outputs --format csv
  python extract.py --dataset data/dataset_dir --output outputs --format pkl
  python extract.py --dataset data/dataset_dir --output outputs --format all
        """,
    )
    parser.add_argument(
        "--dataset",
        "-d",
        type=pathlib.Path,
        required=True,
        help="Path to the dataset directory.",
    )
    parser.add_argument(
        "--output",
        "-o",
        type=pathlib.Path,
        required=True,
        help="Directory to save extracted features.",
    )
    parser.add_argument(
        "--format",
        "-f",
        type=str,
        choices=["csv", "pkl", "all"],
        default="all",
        help="Output format: csv, pkl, or all (default: all).",
    )
    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    # Parse arguments
    args = parse_args()

    try:
        # Run extraction
        extract_features(
            dataset_dir=args.dataset,
            output_dir=args.output,
            output_format=args.format,
        )
    except Exception as e:
        error(f"An error occurred: {e}")
        if "--verbose" in sys.argv:
            import traceback

            traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
