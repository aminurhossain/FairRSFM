#!/usr/bin/env python3
"""Validate released IDs, exact ordered splits, group mappings and checksums.

The default check uses only Python's standard library and lightweight release
metadata. Optional dataset checks are read-only. A metadata PASS verifies
reproducibility and consistency, not geographic correctness of legacy groups.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def load_json(path):
    return json.loads(Path(path).read_text())


def validate_coordinates(row, dataset):
    """Missing coordinates require explicit unresolved provenance, never zero fill."""
    lon, lat = row["longitude"], row["latitude"]
    if lon == "" or lat == "":
        require(lon == lat == "", f"{dataset}: incomplete coordinate pair")
        require(dataset in {"eurosat", "sa_crop"} and row.get("coordinate_status") == "unresolved_per_sample_georeferencing", f"{dataset}: unexplained missing per-sample coordinates")
        require(row.get("h5_header_longitude") not in {None, ""} and row.get("h5_header_latitude") not in {None, ""}, f"{dataset}: missing header evidence for unresolved coordinates")
    else:
        require(-180 <= float(lon) <= 180 and -90 <= float(lat) <= 90, f"{dataset}: non-WGS84 coordinate in longitude/latitude")
        require(row.get("coordinate_status") != "unresolved_per_sample_georeferencing", f"{dataset}: unresolved coordinates must not be presented as canonical")
    if "h5_header_longitude" in row:
        require(-180 <= float(row["h5_header_longitude"]) <= 180 and -90 <= float(row["h5_header_latitude"]) <= 90, f"{dataset}: invalid transformed header coordinate")


def validate_group(row, dataset, mapping):
    raw, macro = int(row["resolve_biome_id"]), int(row["macro6_id"])
    require(raw in mapping or (raw == 0 and dataset in {"eurosat", "bigearthnet", "sa_crop"}), f"{dataset}: invalid biome {raw}")
    require(macro == mapping.get(raw, 0), f"{dataset}/{row['sample_id']}: macro group differs")
    if "group_eligible" in row:
        require(row["group_eligible"].lower() == str(raw != 0).lower(), f"{dataset}: unknown eligibility differs")


def validate_release(root):
    manifest = load_json(root / "manifest.json")
    taxonomy = load_json(root / "taxonomy.json")
    mapping = {int(k): int(v) for k, v in taxonomy["resolve_to_macro6"].items()}
    native_mapping = {int(k): int(v) for k, v in taxonomy["mmearth_native_to_resolve"].items()}
    require(set(mapping) == set(range(1, 15)), "Taxonomy must define all 14 RESOLVE biomes")
    require(set(mapping.values()) == set(range(1, 7)), "Taxonomy must cover all six macro groups")
    require([native_mapping[i] for i in range(14)] == [11, 1, 12, 13, 8, 6, 5, 4, 10, 14, 9, 7, 2, 3], "MMEarth native ordering changed")
    require(set(manifest["datasets"]) == {"eurosat", "bigearthnet", "sa_crop", "cloudsen12", "mmearth"}, "Unexpected dataset inventory")
    all_rows = {}
    for dataset, summary in manifest["datasets"].items():
        folder = root / dataset
        rows = read_csv(folder / "samples.csv")
        all_rows[dataset] = rows
        ids = [row["sample_id"] for row in rows]
        require(len(ids) == len(set(ids)) == summary["sample_count"], f"{dataset}: duplicate IDs or wrong sample count")
        indices = [int(row["source_row_index"]) for row in rows]
        require(len(indices) == len(set(indices)), f"{dataset}: duplicate source row indices")
        splits = load_json(folder / "splits.json")
        require(set(splits) == {"train", "val", "test"}, f"{dataset}: missing or extra splits")
        flattened = [sid for values in splits.values() for sid in values]
        require(len(flattened) == len(set(flattened)) and set(flattened) == set(ids), f"{dataset}: splits overlap or do not cover all samples")
        for split, selected in splits.items():
            split_rows = sorted((row for row in rows if row["split"] == split), key=lambda row: int(row["split_index"]))
            require([int(row["split_index"]) for row in split_rows] == list(range(len(selected))), f"{dataset}/{split}: invalid split positions")
            require([row["sample_id"] for row in split_rows] == selected, f"{dataset}/{split}: split ID order differs")
            require(len(selected) == summary["split_counts"][split], f"{dataset}/{split}: count differs")
            for field, label in [("resolve_biome_id", "resolve14"), ("macro6_id", "macro6")]:
                require(dict(Counter(row[field] for row in split_rows)) == summary["group_counts_by_split"][split][label], f"{dataset}/{split}: group count summary differs")
        for row in rows:
            validate_group(row, dataset, mapping)
            validate_coordinates(row, dataset)
        if dataset in {"eurosat", "bigearthnet", "sa_crop"}:
            native = load_json(folder / "default_partition.json")
            require({"val" if key == "valid" else key: value for key, value in native.items()} == splits, f"{dataset}: upstream partition differs")
            legacy = load_json(root / "data_mappings" / f"{dataset}_biome_mapping.json")
            legacy_by_id = {item["geobench_id"]: item for item in legacy}
            require(len(legacy) == len(legacy_by_id) and set(legacy_by_id) == set(ids), f"{dataset}: mapping coverage differs")
            require(all(int(row["resolve_biome_id"]) == int(legacy_by_id[row["sample_id"]]["biome_code"]) for row in rows), f"{dataset}: legacy biome assignment changed")
        if dataset == "cloudsen12":
            native = load_json(folder / "cloudsen12_stratified_14biomes_splits.json")
            by_index = {int(row["source_row_index"]): row for row in rows}
            for split in ["train", "validation", "test"]:
                normalized = "val" if split == "validation" else split
                require([by_index[index]["sample_id"] for index in native[split]] == splits[normalized], "CloudSEN12: native index split differs")
            source_rows = read_csv(folder / "cloudsen12_samples_with_biomes.csv")
            source_by_index = {int(row["index"]): row for row in source_rows}
            require(len(source_by_index) == len(source_rows) == summary["source_sample_count"], "CloudSEN12: source row coverage differs")
            for index, row in by_index.items():
                require(row["sample_id"] == source_by_index[index]["sample_id"] and int(row["resolve_biome_id"]) == int(source_by_index[index]["BIOME_NUM"]), "CloudSEN12: source ID/biome mapping differs")
            excluded = read_csv(folder / "excluded_samples.csv")
            require(len(excluded) == summary["excluded_count"] == 11, "CloudSEN12: exclusions differ")
            require(set(by_index).isdisjoint(int(row["source_row_index"]) for row in excluded), "CloudSEN12: selected/excluded overlap")
            require(set(by_index) | {int(row["source_row_index"]) for row in excluded} == set(source_by_index), "CloudSEN12: unexplained source exclusions")
            require(all(int(source_by_index[int(row["source_row_index"])]["BIOME_NUM"]) == 0 for row in excluded), "CloudSEN12: excluded sample has a terrestrial biome")
        if dataset == "mmearth":
            require(indices == list(range(len(rows))), "MMEarth: subset row order changed")
            native = load_json(folder / "data_20k_balanced_splits.json")
            info = load_json(folder / "data_20k_balanced_tile_info.json")
            require(set(info) == set(ids), "MMEarth: tile_info ID coverage differs")
            for split, positions in native.items():
                require([ids[index] for index in positions] == splits[split], "MMEarth: native row split differs")
            for row in rows:
                require(row["source_tile_id"] == row["sample_id"], "MMEarth: source and subset tile IDs differ")
                code = int(row["source_biome_code"])
                require(code == int(info[row["sample_id"]]["biome"]) and native_mapping[code] == int(row["resolve_biome_id"]), "MMEarth: native biome mapping differs")
            digest = hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()
            require(digest == summary["ordered_tile_ids_sha256"], "MMEarth: ordered tile ID hash differs")
        print(f"PASS {dataset}: {len(rows)} unique IDs, exact disjoint ordered splits {summary['split_counts']}")
    checksum_file = root / "checksums.json"
    require(checksum_file.is_file(), "Missing metadata/checksums.json")
    for relative, expected in load_json(checksum_file).items():
        path = root / relative
        require(path.resolve().is_relative_to(root.resolve()), "Checksum path escapes metadata directory")
        require(sha256(path) == expected, f"Checksum mismatch: {relative}")
    print("PASS metadata file checksums")
    return all_rows


def validate_mmearth_data(folder, rows, metadata_root):
    import h5py
    with h5py.File(folder / "data_20k_balanced.h5", "r") as data:
        expected = [row["source_tile_id"] for row in rows]
        actual = [value.decode("utf-8") for value in data["metadata"].fields("tile_id")[:]]
        require(actual == expected, "MMEarth data: HDF5 row tile IDs differ from released order")
        require(all(len(value) == len(expected) for value in data.values()), "MMEarth data: modality rows differ")
        biomes = data["biome"][:]
        require(all(value.sum() == 1 and int(value.argmax()) == int(row["source_biome_code"]) for row, value in zip(rows, biomes)), "MMEarth data: native HDF5 biome values differ")
    for name in ["data_20k_balanced_splits.json", "data_20k_balanced_band_stats.json"]:
        require(sha256(folder / name) == sha256(metadata_root / "mmearth" / name), f"MMEarth data: {name} differs")
    print("PASS MMEarth HDF5 ordered IDs, native biomes, modality alignment and split/statistics sidecars")


def check_geography(shapefile, datasets, limit):
    import geopandas as gpd
    polygons = gpd.read_file(shapefile).to_crs("EPSG:4326")
    mismatch = 0
    for dataset in ["eurosat", "bigearthnet", "sa_crop"]:
        selected = []
        seen = Counter()
        for row in sorted(datasets[dataset], key=lambda r: r["sample_id"]):
            key = row["split"], row["resolve_biome_id"]
            if seen[key] < limit:
                selected.append(row)
                seen[key] += 1
        points = gpd.GeoDataFrame(selected, geometry=gpd.points_from_xy([float(r["h5_header_longitude"]) for r in selected], [float(r["h5_header_latitude"]) for r in selected]), crs="EPSG:4326")
        joined = gpd.sjoin(points, polygons[["BIOME_NUM", "geometry"]], how="left", predicate="intersects")
        count = sum(int(row.resolve_biome_id) != (int(row.BIOME_NUM) if row.BIOME_NUM == row.BIOME_NUM else 0) for _, row in joined.iterrows())
        mismatch += count
        print(f"GEOGRAPHY {dataset}: {count}/{len(joined)} retained labels differ from HEADER-center intersection; repeated headers can be unreliable, so these are not verified label errors. Assignments unchanged.")
    return mismatch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata-dir", type=Path, default=Path(__file__).resolve().parents[1] / "metadata")
    parser.add_argument("--mmearth-root", type=Path, help="Also check a reconstructed or original experiment subset HDF5")
    parser.add_argument("--geobench-root", type=Path, help="Also check original GEO-Bench partitions and sample-file existence")
    parser.add_argument("--resolve-shapefile", type=Path, help="Optional diagnostic check of retained regional groups against saved WGS84 coordinates")
    parser.add_argument("--geography-samples-per-stratum", type=int, default=1, help="First sorted IDs per split and retained biome; not a random estimate")
    args = parser.parse_args()
    rows = validate_release(args.metadata_dir)
    if args.mmearth_root:
        validate_mmearth_data(args.mmearth_root, rows["mmearth"], args.metadata_dir)
    if args.geobench_root:
        paths = {"eurosat": "classification_v1.0/m-eurosat", "bigearthnet": "classification_v1.0/m-bigearthnet", "sa_crop": "segmentation_v1.0/m-SA-crop-type"}
        for dataset, relative in paths.items():
            root = args.geobench_root / relative
            require(load_json(root / "default_partition.json") == load_json(args.metadata_dir / dataset / "default_partition.json"), f"{dataset}: downloaded partition differs")
            require(all((root / f"{row['sample_id']}.hdf5").is_file() for row in rows[dataset]), f"{dataset}: missing sample file")
        print("PASS GEO-Bench downloaded partitions and all selected sample-file IDs")
    if args.resolve_shapefile:
        require(args.geography_samples_per_stratum >= 1, "Geography sample limit must be positive")
        if check_geography(args.resolve_shapefile, rows, args.geography_samples_per_stratum):
            raise SystemExit(2)
    print("Metadata validation complete.")


if __name__ == "__main__":
    main()
