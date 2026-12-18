#!/usr/bin/env python3
"""Reconstruct the released MMEarth subset by original tile ID, never resampling.

The original MMEarth100k v001 HDF5 is opened read-only. The destination must
not exist. All modalities are copied with the identical selected row mapping.
Use --check-only to scan IDs and validate sidecars without writing imagery.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import h5py
import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_id(value):
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def source_rows_for_ids(metadata, wanted_ids, chunk_size=1024):
    """Bounded metadata scans; also reject duplicated selected source IDs."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    if not metadata.dtype.names or "tile_id" not in metadata.dtype.names:
        raise ValueError("Source metadata must have a tile_id field")
    wanted = set(wanted_ids)
    if len(wanted) != len(wanted_ids):
        raise ValueError("Subset manifest has duplicate tile IDs")
    found = {}
    for start in range(0, len(metadata), chunk_size):
        for offset, raw in enumerate(metadata.fields("tile_id")[start:start + chunk_size]):
            tile_id = text_id(raw)
            if tile_id in wanted:
                if tile_id in found:
                    raise ValueError(f"Duplicate source tile ID: {tile_id}")
                found[tile_id] = start + offset
        if start % (chunk_size * 10) == 0:
            print(f"Scanned {min(start + chunk_size, len(metadata))}/{len(metadata)} source IDs; found {len(found)}/{len(wanted)}", flush=True)
    missing = wanted - set(found)
    if missing:
        raise ValueError(f"Source is missing {len(missing)} selected IDs, including {sorted(missing)[:5]}")
    return [found[sid] for sid in wanted_ids]


def copy_rows(source, destination, row_indices):
    """Copy every sample-aligned top-level dataset with the same row order."""
    count = len(source["metadata"])
    for key, value in source.attrs.items():
        destination.attrs[key] = value
    for name, dataset in source.items():
        if not isinstance(dataset, h5py.Dataset) or not dataset.shape or dataset.shape[0] != count:
            raise ValueError(f"Unexpected non-sample-aligned source object: {name}")
        options = {}
        if dataset.chunks:
            options["chunks"] = (min(dataset.chunks[0], len(row_indices)), *dataset.chunks[1:])
        if dataset.compression:
            options["compression"] = dataset.compression
            options["compression_opts"] = dataset.compression_opts
        if dataset.shuffle:
            options["shuffle"] = True
        if dataset.fletcher32:
            options["fletcher32"] = True
        if dataset.scaleoffset is not None:
            options["scaleoffset"] = dataset.scaleoffset
        target = destination.create_dataset(name, shape=(len(row_indices), *dataset.shape[1:]), dtype=dataset.dtype, **options)
        for key, value in dataset.attrs.items():
            target.attrs[key] = value
        # Per-row copying limits memory even for large multimodal raster arrays.
        for target_index, source_index in enumerate(row_indices):
            target[target_index] = dataset[source_index]
        print(f"Copied {name}: {target.shape}", flush=True)


def load_manifest(metadata_dir):
    with (metadata_dir / "samples.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    if [int(row["subset_index"]) for row in rows] != list(range(len(rows))):
        raise ValueError("samples.csv must be in consecutive subset_index order")
    ids = [row["source_tile_id"] for row in rows]
    if any(row["sample_id"] != tile_id for row, tile_id in zip(rows, ids)):
        raise ValueError("sample_id and original source_tile_id disagree")
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate subset tile IDs")
    splits = json.loads((metadata_dir / "data_20k_balanced_splits.json").read_text())
    indices = [index for values in splits.values() for index in values]
    if sorted(indices) != list(range(len(rows))):
        raise ValueError("Subset row splits must cover each selected row exactly once")
    ids_splits = json.loads((metadata_dir / "splits.json").read_text())
    for split, selected in splits.items():
        if [ids[index] for index in selected] != ids_splits[split]:
            raise ValueError(f"ID and row-index split manifests disagree: {split}")
        for position, index in enumerate(selected):
            if rows[index]["split"] != split or int(rows[index]["split_index"]) != position:
                raise ValueError(f"Sample split assignment disagrees at row {index}")
    manifest = json.loads((metadata_dir.parent / "manifest.json").read_text())["datasets"]["mmearth"]
    digest = hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()
    if len(ids) != manifest["sample_count"] or digest != manifest["ordered_tile_ids_sha256"]:
        raise ValueError("Subset count or ordered tile ID digest disagrees with release manifest")
    return rows, ids, splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, type=Path, help="Directory containing original data_100k_v001 files")
    parser.add_argument("--output-root", type=Path, help="New directory for reconstructed data_20k_balanced files")
    parser.add_argument("--metadata-dir", type=Path, default=Path(__file__).resolve().parents[1] / "metadata/mmearth")
    parser.add_argument("--scan-chunk-size", type=int, default=1024)
    parser.add_argument("--check-only", action="store_true", help="Validate source IDs and metadata without copying imagery")
    args = parser.parse_args()
    if args.scan_chunk_size < 1:
        parser.error("--scan-chunk-size must be positive")
    if not args.check_only and args.output_root is None:
        parser.error("--output-root is required unless --check-only is set")
    if args.output_root is not None and args.output_root.exists():
        parser.error("Destination already exists; choose a new output directory")
    source_root, metadata_dir = args.source_root.resolve(), args.metadata_dir.resolve()
    rows, ids, splits = load_manifest(metadata_dir)
    provenance = json.loads((metadata_dir.parent / "provenance.json").read_text())["inputs"]
    for suffix, label in [("tile_info", "upstream_tile_info"), ("band_stats", "upstream_band_stats"), ("splits", "upstream_splits")]:
        path = source_root / f"data_100k_v001_{suffix}.json"
        if sha256(path) != provenance[f"mmearth/{label}"]["sha256"]:
            raise ValueError(f"Source version/sidecar checksum mismatch: {path.name}")
    source_info = json.loads((source_root / "data_100k_v001_tile_info.json").read_text())
    taxonomy = json.loads((metadata_dir.parent / "taxonomy.json").read_text())
    for row in rows:
        info = source_info.get(row["source_tile_id"])
        if info is None or int(info["biome"]) != int(row["source_biome_code"]):
            raise ValueError(f"Source tile info is missing or differs: {row['source_tile_id']}")
        if int(taxonomy["mmearth_native_to_resolve"][row["source_biome_code"]]) != int(row["resolve_biome_id"]):
            raise ValueError(f"Native/canonical biome mapping disagrees: {row['source_tile_id']}")
        if info["S2_type"] != row["sentinel2_type"]:
            raise ValueError(f"Sentinel-2 product type differs: {row['source_tile_id']}")
    with h5py.File(source_root / "data_100k_v001.h5", "r") as source:
        source_indices = source_rows_for_ids(source["metadata"], ids, args.scan_chunk_size)
        schema = json.loads((metadata_dir / "h5_schema.json").read_text())
        if set(source) != set(schema):
            raise ValueError("Source HDF5 modality names differ from the released subset schema")
        for name, expected in schema.items():
            array = source[name]
            if list(array.shape[1:]) != expected["shape"][1:] or str(array.dtype) != expected["dtype"]:
                raise ValueError(f"Source HDF5 schema differs: {name}")
            if array.shape[0] != len(source["metadata"]):
                raise ValueError(f"Source modality does not align with metadata rows: {name}")
        for row, index in zip(rows, source_indices):
            value = source["biome"][index]
            if value.sum() != 1 or int(value.argmax()) != int(row["source_biome_code"]):
                raise ValueError(f"HDF5 biome differs from tile-info / manifest: {row['source_tile_id']}")
            if text_id(source["metadata"][index]["S2_type"]) != row["sentinel2_type"]:
                raise ValueError(f"HDF5 product type differs: {row['source_tile_id']}")
        print(f"Validated {len(ids)} exact original tile IDs and all modality shapes.", flush=True)
        if args.check_only:
            return
        output_root = args.output_root.resolve()
        output_root.parent.mkdir(parents=True, exist_ok=True)
        staging = Path(tempfile.mkdtemp(prefix=f".{output_root.name}.preparing-", dir=output_root.parent))
        try:
            with h5py.File(staging / "data_20k_balanced.h5", "w") as destination:
                copy_rows(source, destination, source_indices)
            with h5py.File(staging / "data_20k_balanced.h5", "r") as result:
                actual = [text_id(x) for x in result["metadata"].fields("tile_id")[:]]
                if actual != ids:
                    raise ValueError("Reconstructed HDF5 row IDs do not match released order")
            (staging / "data_20k_balanced_tile_info.json").write_text(json.dumps({sid: source_info[sid] for sid in ids}, indent=2) + "\n")
            shutil.copyfile(metadata_dir / "data_20k_balanced_splits.json", staging / "data_20k_balanced_splits.json")
            shutil.copyfile(source_root / "data_100k_v001_band_stats.json", staging / "data_20k_balanced_band_stats.json")
            reconstruction = {"source_version": "data_100k_v001", "selected_count": len(ids),
                              "ordered_tile_ids_sha256": hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest(),
                              "source_row_indices_in_subset_order": source_indices,
                              "source_sidecar_sha256": {suffix: sha256(source_root / f"data_100k_v001_{suffix}.json") for suffix in ["tile_info", "band_stats", "splits"]},
                              "selection_method": "Exact released tile IDs; no random resampling",
                              "source_imagery_checksum": "Not computed"}
            (staging / "data_20k_balanced_reconstruction.json").write_text(json.dumps(reconstruction, indent=2) + "\n")
            if output_root.exists():
                raise FileExistsError(f"Destination appeared during preparation: {output_root}")
            staging.rename(output_root)
        except BaseException:
            shutil.rmtree(staging)
            raise
    print(f"Created {output_root}")


if __name__ == "__main__":
    main()
