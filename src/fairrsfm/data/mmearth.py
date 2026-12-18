from __future__ import annotations

import argparse
import json
from datetime import date
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
import torch.nn.functional as F
from lightning.pytorch import LightningDataModule
from torch.utils.data import DataLoader, Dataset, Subset


DEFAULT_DATA_ROOT = "data/mmearth"

SENTINEL2_BANDS = [
    "B1",
    "B2",
    "B3",
    "B4",
    "B5",
    "B6",
    "B7",
    "B8A",
    "B8",
    "B9",
    "B10",
    "B11",
    "B12",
]

DEFAULT_SENTINEL2_BANDS = [
    "B1",
    "B2",
    "B3",
    "B4",
    "B5",
    "B6",
    "B7",
    "B8A",
    "B8",
    "B9",
    "B11",
    "B12",
]

DYNAMIC_WORLD_CLASSES = [
    "water",
    "trees",
    "grass",
    "flooded_vegetation",
    "crops",
    "shrub_and_scrub",
    "built",
    "bare",
    "snow_and_ice",
]


def find_one(root: Path, pattern: str) -> Path:
    """Resolve exactly one file inside the explicitly supplied directory."""
    root = Path(root)
    matches = sorted(root.glob(pattern)) if root.is_dir() else []
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one {pattern!r} in {root}, found {len(matches)}")
    return matches[0]


def validate_indices(name: str, indices: Sequence[int], num_rows: int) -> list[int]:
    normalized = [int(index) for index in indices]
    invalid = [index for index in normalized if index < 0 or index >= num_rows]
    if invalid:
        preview = invalid[:5]
        raise ValueError(
            f"Split {name!r} contains indices outside HDF5 row range 0..{num_rows - 1}: {preview}"
        )
    return normalized


def _sentinel2_product_level(value: bytes | str) -> str:
    level = value.decode("utf-8") if isinstance(value, bytes) else str(value)
    if level not in ("l1c", "l2a"):
        raise ValueError(f"Unknown MMEarth S2_type {level!r}; expected 'l1c' or 'l2a'.")
    return level


def load_sentinel2_product_levels(h5_path: str | Path) -> dict[str, str]:
    """Read per-tile product levels without loading imagery or guessing a stem."""
    with h5py.File(h5_path, "r") as h5:
        metadata = h5["metadata"][:]
    levels = {}
    for row in metadata:
        value = row["tile_id"]
        tile_id = value.decode("utf-8") if isinstance(value, bytes) else str(value)
        level = _sentinel2_product_level(row["S2_type"])
        if tile_id in levels and levels[tile_id] != level:
            raise ValueError(f"Conflicting Sentinel-2 product levels for tile {tile_id!r}.")
        levels[tile_id] = level
    return levels


class MMEarthDynamicWorldSegmentationDataset(Dataset):
    """MMEarth Sentinel-2 to Dynamic World semantic segmentation dataset."""

    def __init__(
        self,
        data_root: str | Path,
        split: str = "train",
        sentinel2_bands: Sequence[str] | None = None,
        image_size: int | None = None,
        normalize: bool = True,
        indices: Sequence[int] | None = None,
        metadata_root: str | Path | None = None,
        splits_json: str | Path | None = None,
        band_stats_json: str | Path | None = None,
        tile_info_json: str | Path | None = None,
    ) -> None:
        self.data_root = Path(data_root)
        metadata_root = Path(metadata_root) if metadata_root is not None else self.data_root
        fixed_matches = sorted(self.data_root.glob("*fixed.h5"))
        if len(fixed_matches) == 1:
            self.h5_path = fixed_matches[0]
        else:
            self.h5_path = find_one(self.data_root, "*.h5")
        self.splits_path = Path(splits_json) if splits_json else find_one(metadata_root, "*balanced_splits.json")
        self.band_stats_path = Path(band_stats_json) if band_stats_json else find_one(metadata_root, "*band_stats.json")

        self.splits = json.loads(self.splits_path.read_text(encoding="utf-8"))
        if indices is None:
            if split not in self.splits:
                raise ValueError(f"Unknown split {split!r}; expected one of {sorted(self.splits)}.")
            self.indices = list(self.splits[split])
        else:
            self.indices = list(indices)

        self.sentinel2_bands = list(sentinel2_bands or DEFAULT_SENTINEL2_BANDS)
        unknown_bands = [band for band in self.sentinel2_bands if band not in SENTINEL2_BANDS]
        if unknown_bands:
            raise ValueError(f"Unknown Sentinel-2 bands {unknown_bands}; expected subset of {SENTINEL2_BANDS}.")
        self.band_indices = [SENTINEL2_BANDS.index(band) for band in self.sentinel2_bands]
        self.image_size = image_size
        self.normalize = normalize
        self.band_stats = json.loads(self.band_stats_path.read_text(encoding="utf-8"))
        self.tile_info_path = Path(tile_info_json) if tile_info_json else find_one(metadata_root, "*tile_info.json")
        self.tile_info = json.loads(self.tile_info_path.read_text(encoding="utf-8"))
        self._h5: h5py.File | None = None

    def __len__(self) -> int:
        return len(self.indices)

    def _file(self) -> h5py.File:
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")
        return self._h5

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row_index = self.indices[index]
        h5 = self._file()

        metadata = h5["metadata"][row_index]
        tile_id = metadata["tile_id"].decode("utf-8")
        s2_type = _sentinel2_product_level(metadata["S2_type"])
        tile_info = self.tile_info[tile_id]

        image = np.asarray(h5["sentinel2"][row_index], dtype=np.float32)[self.band_indices]
        if self.normalize:
            stats_key = "sentinel2_l2a" if s2_type == "l2a" else "sentinel2_l1c"
            means = np.asarray(self.band_stats[stats_key]["mean"], dtype=np.float32)[self.band_indices]
            stds = np.asarray(self.band_stats[stats_key]["std"], dtype=np.float32)[self.band_indices]
            image = (image - means[:, None, None]) / stds[:, None, None]

        # MMEarth convention: raw Dynamic World 0 is no-data, 1..9 become classes 0..8.
        mask = np.asarray(h5["dynamic_world"][row_index, 0], dtype=np.int64)
        mask = np.where(mask == 0, -1, mask - 1)
        mask = np.where(mask > 8, -1, mask)

        image_tensor = torch.from_numpy(image)
        mask_tensor = torch.from_numpy(mask).unsqueeze(0)

        if self.image_size is not None and image_tensor.shape[-1] != self.image_size:
            image_tensor = F.interpolate(
                image_tensor.unsqueeze(0),
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
            mask_tensor = F.interpolate(
                mask_tensor.unsqueeze(0).float(),
                size=(self.image_size, self.image_size),
                mode="nearest",
            ).squeeze(0).long()

        return {
            "image": image_tensor,
            "mask": mask_tensor,
            "temporal_coords": self._temporal_coords(tile_info["S2_DATE"]),
            "location_coords": torch.tensor([tile_info["lat"], tile_info["lon"]], dtype=torch.float32),
            "filename": tile_id,
            "s2_type": s2_type,
        }

    @staticmethod
    def _temporal_coords(s2_date: str) -> torch.Tensor:
        parsed = date.fromisoformat(s2_date)
        return torch.tensor([[parsed.year, parsed.timetuple().tm_yday - 1]], dtype=torch.float32)

    def close(self) -> None:
        if self._h5 is not None:
            self._h5.close()
            self._h5 = None


class MMEarthDynamicWorldSegmentationDataModule(LightningDataModule):
    def __init__(
        self,
        data_root: str | Path = DEFAULT_DATA_ROOT,
        sentinel2_bands: Sequence[str] | None = None,
        batch_size: int = 8,
        num_workers: int = 0,
        image_size: int | None = None,
        normalize: bool = True,
        metadata_root: str | Path | None = None,
        splits_json: str | Path | None = None,
        band_stats_json: str | Path | None = None,
        tile_info_json: str | Path | None = None,
    ) -> None:
        super().__init__()
        self.data_root = data_root
        self.sentinel2_bands = list(sentinel2_bands or DEFAULT_SENTINEL2_BANDS)
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.image_size = image_size
        self.normalize = normalize
        self.metadata_root = Path(metadata_root) if metadata_root is not None else Path(data_root)
        self.splits_json = splits_json
        self.band_stats_json = band_stats_json
        self.tile_info_json = tile_info_json
        self._split_indices: dict[str, list[int]] | None = None
        self.train_dataset: MMEarthDynamicWorldSegmentationDataset | None = None
        self.val_dataset: MMEarthDynamicWorldSegmentationDataset | None = None
        self.test_dataset: MMEarthDynamicWorldSegmentationDataset | None = None
        self.predict_dataset: MMEarthDynamicWorldSegmentationDataset | None = None

    def setup(self, stage: str | None = None) -> None:
        self._split_indices = self._make_split_indices()
        if stage in (None, "fit"):
            self.train_dataset = self._dataset("train")
            if hasattr(self, "known_training_ids"):
                from fairrsfm.training.protocol import dataset_sample_ids, KnownBiomeSubset
                allowed = set(self.known_training_ids)
                ids = dataset_sample_ids(self.train_dataset)
                self.train_dataset = KnownBiomeSubset(self.train_dataset,
                    [i for i, sid in enumerate(ids) if sid in allowed])
            self.val_dataset = self._dataset("val")
        if stage in (None, "validate"):
            self.val_dataset = self._dataset("val")
        if stage in (None, "test"):
            self.test_dataset = self._dataset("test")
        if stage in (None, "predict"):
            self.predict_dataset = self._dataset("test")

    def _dataset(self, split: str) -> MMEarthDynamicWorldSegmentationDataset:
        indices = None if self._split_indices is None else self._split_indices[split]
        return MMEarthDynamicWorldSegmentationDataset(
            data_root=self.data_root,
            split=split,
            sentinel2_bands=self.sentinel2_bands,
            image_size=self.image_size,
            normalize=self.normalize,
            indices=indices, metadata_root=self.metadata_root, splits_json=self.splits_json,
            band_stats_json=self.band_stats_json, tile_info_json=self.tile_info_json,
        )

    def _make_split_indices(self) -> dict[str, list[int]]:
        data_root = Path(self.data_root)
        splits_path = Path(self.splits_json) if self.splits_json else find_one(self.metadata_root, "*balanced_splits.json")
        splits = json.loads(splits_path.read_text(encoding="utf-8"))
        fixed_matches = sorted(data_root.glob("*fixed.h5"))
        h5_path = fixed_matches[0] if len(fixed_matches) == 1 else find_one(data_root, "*.h5")
        with h5py.File(h5_path, "r") as h5:
            num_rows = int(h5["metadata"].shape[0])

        train_indices = validate_indices("train", splits.get("train", []), num_rows)
        val_indices = validate_indices("val", splits.get("val", []), num_rows)
        test_indices = validate_indices("test", splits.get("test", []), num_rows)

        splits = {"train": train_indices, "val": val_indices, "test": test_indices}
        for name, indices in splits.items():
            if not indices or len(indices) != len(set(indices)):
                raise ValueError(f"Split {name} must be nonempty with unique HDF5 rows")
        if (set(train_indices) & set(val_indices) or set(train_indices) & set(test_indices)
                or set(val_indices) & set(test_indices)):
            raise ValueError("MMEarth split rows overlap")
        return splits

    def teardown(self, stage: str | None = None) -> None:
        closed = set()
        for dataset in (self.train_dataset, self.val_dataset, self.test_dataset, self.predict_dataset):
            while isinstance(dataset, Subset):
                dataset = dataset.dataset
            if dataset is not None and id(dataset) not in closed:
                dataset.close()
                closed.add(id(dataset))

    @staticmethod
    def _collate(batch: list[dict[str, torch.Tensor | str]]) -> dict[str, torch.Tensor | list[str]]:
        return {
            "image": torch.stack([item["image"] for item in batch]),
            "mask": torch.stack([item["mask"] for item in batch]),
            "temporal_coords": torch.stack([item["temporal_coords"] for item in batch]),
            "location_coords": torch.stack([item["location_coords"] for item in batch]),
            "filename": [str(item["filename"]) for item in batch],
            "s2_type": [str(item["s2_type"]) for item in batch],
        }

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            collate_fn=self._collate,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            collate_fn=self._collate,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            persistent_workers=self.num_workers > 0,
            collate_fn=self._collate,
        )

    def predict_dataloader(self) -> DataLoader:
        return self.test_dataloader()
