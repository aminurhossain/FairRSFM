"""One GEO-Bench input pipeline for the three regional tasks.

EuroSAT's GEO-Bench band *labels* are shifted relative to the physical TIFF
channels after B08. Select data and statistics by storage position together.
All other supported tasks use the canonical Sentinel-2 ordering below.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset

from fairrsfm.biomes.taxonomy import MACRO_GROUPS, RAW_TO_MACRO_ID

TASKS = {
    "eurosat": ("classification_v1.0", "m-eurosat", 10),
    "bigearthnet": ("classification_v1.0", "m-bigearthnet", 43),
    "sa_crop": ("segmentation_v1.0", "m-SA-crop-type", 10),
}
S2_BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12")
EUROSAT_STORAGE_BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B09", "B10", "B11", "B12", "B8A")
MODEL_BANDS = {
    "prithvi": ("B02", "B03", "B04", "B8A", "B11", "B12"),
    "satmae": ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12"),
    "terrafm": S2_BANDS,
}
WAVELENGTHS = dict(zip(S2_BANDS, (.443, .49, .56, .665, .705, .74, .783, .842, .865, .945, 1.61, 2.19)))
PRITHVI_MEAN = (1087., 1342., 1433., 2734., 1958., 1363.)
PRITHVI_STD = (2248., 2179., 2178., 1850., 1242., 1049.)


def selected_bands(dataset: str, model: str) -> tuple[str, ...]:
    if model == "dofa":
        return S2_BANDS
    return MODEL_BANDS[model]


def physical_band_indices(dataset: str, model: str) -> list[int]:
    storage = EUROSAT_STORAGE_BANDS if dataset == "eurosat" else S2_BANDS
    return [storage.index(band) for band in selected_bands(dataset, model)]


def load_regional_metadata(path: str | Path):
    """Validate canonical released IDs, splits and raw-to-macro assignments."""
    mapping, splits = {}, {"train": [], "val": [], "test": []}
    with Path(path).open(newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"sample_id", "split", "resolve_biome_id", "macro6_id"}
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError(f"Regional samples.csv requires columns {sorted(required)}")
        for row in reader:
            sid, split = row["sample_id"], row["split"]
            split = "val" if split == "valid" else split
            if not sid or sid in mapping or split not in splits:
                raise ValueError(f"Duplicate/invalid regional sample or split: {sid!r}/{split!r}")
            raw, macro = row["resolve_biome_id"], row["macro6_id"]
            raw_id = (int(raw) or None) if raw else None
            macro_id = (int(macro) or None) if macro else None
            expected = RAW_TO_MACRO_ID.get(raw_id)
            if expected != macro_id:
                raise ValueError(f"Inconsistent raw/macro biome for sample {sid}: {raw}/{macro}")
            mapping[sid] = MACRO_GROUPS.get(macro_id, "Unknown")
            splits[split].append(sid)
    if not mapping or any(not ids for ids in splits.values()):
        raise ValueError("Regional metadata must contain nonempty train, val and test splits")
    return mapping, splits


class RegionalDataset(Dataset):
    """GEO-Bench samples with explicit channels and model-specific scaling.

    Returned dictionary names intentionally match the shared training protocol:
    ``mask`` stores either a dense mask, a class index or a multi-hot vector.
    Statistics are supplied by GEO-Bench, never estimated from validation/test.
    """
    def __init__(self, dataset, dataset_name: str, model: str, image_size: int = 224,
                 augment: bool = False, band_stats: dict | None = None):
        if dataset_name not in TASKS:
            raise ValueError(f"Unsupported regional dataset: {dataset_name}")
        self.dataset, self.dataset_name, self.model = dataset, dataset_name, model
        self.image_size, self.augment = int(image_size), bool(augment)
        if self.image_size < 1:
            raise ValueError("image_size must be positive")
        self.band_names = list(getattr(dataset, "band_names", ()) or dataset[0].band_names)
        self.band_indices = physical_band_indices(dataset_name, model)
        expected = 13 if dataset_name in {"eurosat", "sa_crop"} else 12
        if len(self.band_names) != expected:
            raise ValueError(f"{dataset_name} requires all {expected} stored bands; found {len(self.band_names)}")
        self.mean = self.std = None
        if model == "prithvi":
            mean, std = PRITHVI_MEAN, PRITHVI_STD
            normalization = "prithvi_v2_pretraining_zscore"
        elif model in {"satmae", "dofa"}:
            if band_stats is None:
                raise ValueError(f"{model} requires GEO-Bench band_stats.json")
            names = [self.band_names[i] for i in self.band_indices]
            mean = [float(band_stats[name]["mean"]) for name in names]
            std = [float(band_stats[name]["std"]) for name in names]
            normalization = "geobench_clipped_mean_2std" if model == "satmae" else "geobench_zscore"
        else:
            mean = std = None
            normalization = "raw_values_normalized_once_inside_terrafm"
        if mean is not None:
            self.mean = torch.tensor(mean, dtype=torch.float32)[:, None, None]
            self.std = torch.tensor(std, dtype=torch.float32)[:, None, None]
            if not torch.isfinite(self.mean).all() or not torch.isfinite(self.std).all() or (self.std <= 0).any():
                raise ValueError("Normalization statistics must be finite, with positive standard deviations")
        self.input_protocol = {
            "version": "regional_physical_bands_v1", "dataset": dataset_name,
            "model": model, "physical_bands": list(selected_bands(dataset_name, model)),
            "storage_indices": self.band_indices, "image_size": self.image_size,
            "normalization": normalization,
            "mean": list(mean) if mean is not None else None,
            "std": list(std) if std is not None else None,
            "sensor": "s2_l1c" if dataset_name == "eurosat" else "s2_l2a",
            "spatial_train": "horizontal_vertical_flip_then_bilinear_resize",
            "spatial_eval": "bilinear_resize", "mask_resize": "nearest",
            "sa_crop_radiometry": "stored_GEO_Bench_values_no_inferred_rescaling" if dataset_name == "sa_crop" else None,
        }

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        sample = self.dataset[index]
        array, _ = sample.pack_to_3d(band_names=self.band_names, resample=False,
                                    fill_value=None, resample_order=3)
        image = torch.from_numpy(np.asarray(array[:, :, self.band_indices], dtype=np.float32)).permute(2, 0, 1)
        if not torch.isfinite(image).all():
            raise ValueError(f"Nonfinite pixels in sample {sample.sample_name}")
        if self.dataset_name == "sa_crop":
            target = torch.as_tensor(np.asarray(sample.label.data, dtype=np.int64).copy())
            if target.ndim != 2:
                raise ValueError("SA Crop label must be a two-dimensional class mask")
        elif self.dataset_name == "bigearthnet":
            target = torch.as_tensor(np.asarray(sample.label, dtype=np.float32).copy())
            if target.shape != (43,) or not ((target == 0) | (target == 1)).all():
                raise ValueError("BigEarthNet label must be a 43-class multi-hot vector")
        else:
            target = torch.tensor(int(sample.label), dtype=torch.long)
        for axis in (-1, -2):
            if self.augment and torch.rand(()) < .5:
                image = image.flip(axis)
                if self.dataset_name == "sa_crop":
                    target = target.flip(axis)
        image = F.interpolate(image[None], size=(self.image_size, self.image_size),
                              mode="bilinear", align_corners=False)[0]
        if self.dataset_name == "sa_crop":
            target = F.interpolate(target[None, None].float(), size=(self.image_size, self.image_size),
                                   mode="nearest")[0, 0].long()
        if self.mean is not None:
            image = ((image - self.mean) / self.std)
            if self.model == "satmae":
                image = ((image + 2.) / 4.).clamp(0., 1.)
        return {"image": image, "mask": target, "filename": str(sample.sample_name)}


def build_regional_datasets(data_root, dataset_name, model, biome_map, image_size=224):
    """Load only local GEO-Bench files and verify released split membership."""
    # GEO-Bench imports rasterio, which caches PROJ configuration at import.
    # Resolve from the installed package before loading rasterio/TerraTorch.
    import os
    import pyproj.datadir
    os.environ["PROJ_DATA"] = pyproj.datadir.get_data_dir()
    os.environ["PROJ_LIB"] = pyproj.datadir.get_data_dir()
    from geobench.dataset import GeobenchDataset

    benchmark, folder, _ = TASKS[dataset_name]
    directory = Path(data_root) / benchmark / folder
    mapping, metadata_splits = load_regional_metadata(biome_map)
    stats_path = directory / "band_stats.json"
    stats = json.loads(stats_path.read_text())
    datasets = {}
    for split in ("train", "val", "test"):
        source = GeobenchDataset(directory, split="valid" if split == "val" else split, band_names=None)
        ids = list(map(str, source.active_partition.partition_dict[source.split]))
        if len(set(ids)) != len(ids) or set(ids) != set(metadata_splits[split]):
            raise ValueError(f"Local {dataset_name}/{split} does not match released sample IDs")
        datasets[split] = RegionalDataset(source, dataset_name, model, image_size,
                                           augment=split == "train", band_stats=stats)
    datasets["fit"] = RegionalDataset(datasets["train"].dataset, dataset_name, model, image_size,
                                       augment=False, band_stats=stats)
    protocol = dict(datasets["train"].input_protocol)
    protocol["band_stats_sha256"] = hashlib.sha256(stats_path.read_bytes()).hexdigest()
    protocol["samples_csv_sha256"] = hashlib.sha256(Path(biome_map).read_bytes()).hexdigest()
    return datasets, mapping, protocol
