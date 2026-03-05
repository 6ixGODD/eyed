from __future__ import annotations

import os
import pathlib
import typing as t

import PIL.Image as Image
import joblib
import numpy as np
import numpy.typing as npt


class Dataset:
    __slots__ = ("data", "ids", "info", "target")

    ids: npt.NDArray[np.str_]
    data: npt.NDArray[np.float32]
    target: npt.NDArray[np.uint8]
    info: list[str]

    def __init__(
        self,
        *,
        ids: npt.NDArray[np.str_],
        data: npt.NDArray[np.float32],
        target: npt.NDArray[np.uint8],
        info: list[str],
    ):
        self.ids = ids
        self.data = data
        self.target = target
        self.info = info

    @classmethod
    def deserialize(cls, data: dict[str, t.Any]) -> Dataset:
        # validate keys
        required_keys = {"ids", "data", "target"}
        if not required_keys.issubset(data.keys()):
            missing = required_keys - data.keys()
            raise ValueError(f"Missing keys in data: {missing}")

        ids = np.array(data["ids"], dtype=np.str_)
        data_array = np.array(data["data"], dtype=np.float32)
        target = np.array(data["target"], dtype=np.uint8)
        info = list(data.get("info", []))
        return cls(ids=ids, data=data_array, target=target, info=info)

    @classmethod
    def load(cls, filepath: str | os.PathLike[str]) -> Dataset:
        data = joblib.load(filepath)
        return cls.deserialize(data)

    def serialize(self) -> dict[str, t.Any]:
        return {
            "ids": self.ids.tolist(),
            "data": self.data.tolist(),
            "target": self.target.tolist(),
            "info": self.info,
        }

    def dump(self, filepath: str | os.PathLike[str]) -> None:
        joblib.dump(self.serialize(), filepath)


class EyeImageDataset:
    """Dataset class for loading and processing eye images.

    This class handles loading eye images from a structured directory,
    where each sample contains multiple poses (LDown, LLeft, LN, LRight, LUp,
    RDown, RLeft, RN, RRight, RUp).

    Attributes:
        ids: Array of sample identifiers.
        data: Array of processed features (shape: [n_samples, n_features]).
        target: Array of target labels.
        info: List of feature names/descriptions.
        images: Dictionary mapping sample_id -> pose -> image array.
        poses: List of valid pose names.
    """

    __slots__ = ("data", "ids", "images", "info", "poses", "target")

    # Valid pose names
    POSES = [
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

    def __init__(
        self,
        *,
        ids: npt.NDArray[np.str_],
        data: npt.NDArray[np.float32],
        target: npt.NDArray[np.uint8],
        info: list[str],
        images: dict[str, dict[str, npt.NDArray]] | None = None,
    ):
        """Initialize the EyeImageDataset.

        Args:
            ids: Sample identifiers.
            data: Feature matrix.
            target: Target labels.
            info: Feature names/descriptions.
            images: Optional dictionary of loaded images.
        """
        self.ids = ids
        self.data = data
        self.target = target
        self.info = info
        self.images = images if images is not None else {}
        self.poses = self.POSES

    @classmethod
    def from_dir(
        cls,
        root_dir: str | os.PathLike[str],
        target_mapping: dict[str, int] | None = None,
        load_images: bool = True,
    ) -> EyeImageDataset:
        """Load dataset from a directory structure.

        Args:
            root_dir: Root directory containing sample subdirectories.
            target_mapping: Optional mapping from sample_id to target label.
                If None, all targets are set to 0.
            load_images: Whether to load and store images in memory.

        Returns:
            An EyeImageDataset instance with loaded images.

        Raises:
            ValueError: If root directory doesn't exist or is invalid.
        """
        root_path = pathlib.Path(root_dir)
        if not root_path.exists():
            raise ValueError(f"Directory does not exist: {root_dir}")

        sample_dirs = sorted([d for d in root_path.iterdir() if d.is_dir()])
        if not sample_dirs:
            raise ValueError(f"No sample directories found in: {root_dir}")

        ids_list = []
        images_dict = {}

        for sample_dir in sample_dirs:
            sample_id = sample_dir.name
            ids_list.append(sample_id)

            if load_images:
                images_dict[sample_id] = {}
                for pose in cls.POSES:
                    image_path = sample_dir / f"{pose}.jpg"
                    if image_path.exists():
                        img = np.array(Image.open(image_path))
                        images_dict[sample_id][pose] = img

        ids = np.array(ids_list, dtype=np.str_)

        # Initialize with empty data (to be filled by feature extraction)
        data = np.zeros((len(ids), 0), dtype=np.float32)

        # Set targets
        if target_mapping is not None:
            target = np.array([target_mapping.get(sid, 0) for sid in ids_list], dtype=np.uint8)
        else:
            target = np.zeros(len(ids), dtype=np.uint8)

        return cls(
            ids=ids,
            data=data,
            target=target,
            info=[],
            images=images_dict if load_images else None,
        )

    @classmethod
    def deserialize(cls, data: dict[str, t.Any]) -> EyeImageDataset:
        """Deserialize dataset from a dictionary.

        Args:
            data: Dictionary containing serialized dataset.

        Returns:
            Deserialized EyeImageDataset instance.

        Raises:
            ValueError: If required keys are missing.
        """
        required_keys = {"ids", "data", "target"}
        if not required_keys.issubset(data.keys()):
            missing = required_keys - data.keys()
            raise ValueError(f"Missing keys in data: {missing}")

        ids = np.array(data["ids"], dtype=np.str_)
        data_array = np.array(data["data"], dtype=np.float32)
        target = np.array(data["target"], dtype=np.uint8)
        info = list(data.get("info", []))

        # Deserialize images if present
        images = None
        if "images" in data:
            images = {
                sample_id: {pose: np.array(img_data) for pose, img_data in poses.items()}
                for sample_id, poses in data["images"].items()
            }

        return cls(ids=ids, data=data_array, target=target, info=info, images=images)

    @classmethod
    def load(cls, filepath: str | os.PathLike[str]) -> EyeImageDataset:
        """Load dataset from a file.

        Args:
            filepath: Path to the serialized dataset file.

        Returns:
            Loaded EyeImageDataset instance.
        """
        data = joblib.load(filepath)
        return cls.deserialize(data)

    def serialize(self, include_images: bool = False) -> dict[str, t.Any]:
        """Serialize dataset to a dictionary.

        Args:
            include_images: Whether to include raw images in serialization.

        Returns:
            Dictionary containing serialized dataset.
        """
        result = {
            "ids": self.ids.tolist(),
            "data": self.data.tolist(),
            "target": self.target.tolist(),
            "info": self.info,
        }

        if include_images and self.images:
            result["images"] = {
                sample_id: {pose: img.tolist() for pose, img in poses.items()}
                for sample_id, poses in self.images.items()
            }

        return result

    def dump(
        self,
        filepath: str | os.PathLike[str],
        include_images: bool = False,
    ) -> None:
        """Dump dataset to a file.

        Args:
            filepath: Path where the dataset will be saved.
            include_images: Whether to include raw images in the saved file.
        """
        joblib.dump(self.serialize(include_images=include_images), filepath)

    def get_image(self, sample_id: str, pose: str) -> npt.NDArray | None:
        """Get image for a specific sample and pose.

        Args:
            sample_id: Sample identifier.
            pose: Pose name (e.g., "LN", "RUp").

        Returns:
            Image array if available, None otherwise.
        """
        if self.images and sample_id in self.images:
            return self.images[sample_id].get(pose)
        return None

    def has_pose(self, sample_id: str, pose: str) -> bool:
        """Check if a sample has a specific pose image.

        Args:
            sample_id: Sample identifier.
            pose: Pose name.

        Returns:
            True if the pose image exists for the sample.
        """
        return self.images is not None and sample_id in self.images and pose in self.images[sample_id]

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.ids)

    def __repr__(self) -> str:
        """Return string representation of the dataset."""
        return f"EyeImageDataset(n_samples={len(self.ids)}, n_features={self.data.shape[1]}, n_poses={len(self.poses)})"
