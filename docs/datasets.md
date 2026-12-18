# Dataset preparation

Download imagery separately. The repository supplies sample IDs, fixed splits, biome labels, and normalization metadata. Keep the same splits for every training seed.

## Sources and directory layout

| Dataset | Source artifact | Train / validation / test |
|---|---|---:|
| m-EuroSAT | GEO-Bench 1.0 `classification_v1.0/m-eurosat` | 2,000 / 1,000 / 1,000 |
| m-BigEarthNet | GEO-Bench 1.0 `classification_v1.0/m-bigearthnet` | 20,000 / 1,000 / 1,000 |
| m-SA-Crop-Type | GEO-Bench 1.0 `segmentation_v1.0/m-SA-crop-type` | 3,000 / 1,000 / 1,000 |
| CloudSEN12 | GEO-Bench-2 `geobench_cloudsen12.tortilla` | 3,849 / 825 / 825 |
| MMEarth20K Balanced | MMEarth100k `data_100k_v001` subset | 15,960 / 2,016 / 2,016 |

Direct download URLs, pinned revisions, upstream attribution, and available archive checksums are in [`metadata/sources.json`](../metadata/sources.json). These pins identify the download targets; the original local download revisions were not recorded. Dataset licenses remain those of their providers.

**Regional tasks:** download the task archives and corresponding `normalizer.json` files from [GEO-Bench 1.0](https://huggingface.co/datasets/recursix/geo-bench-1.0/tree/1e5754337032f097396db62cc15a5ff88f4618e8). Extract them under a common directory containing `classification_v1.0/` and `segmentation_v1.0/`; use that directory as `DATA_ROOT`. BigEarthNet here is the 43-label GEO-Bench task.

**CloudSEN12:** download the [GEO-Bench-2 export](https://huggingface.co/datasets/aialliance/cloudsen12/tree/7b72e755b787231c2263ad70c9d04eba38bdbb93) and place `geobench_cloudsen12.tortilla` under `DATA_ROOT`. Use the supplied biome-stratified split, not the upstream CSV's `split` column. Eleven samples with unknown biome (`BIOME_NUM=0`) are excluded from the 5,510 source records and listed in `excluded_samples.csv`.

**MMEarth20K Balanced:** download the original MMEarth100k v001 HDF5 and JSON sidecars from [MMEarth](https://sid.erda.dk/sharelink/CoaUojVXzu), then reconstruct the subset below. This dataset is separate from GEO-Bench.

## Reconstruct MMEarth20K Balanced

The subset contains 1,428 tiles per raw biome: 1,140 training, 144 validation, and 144 test tiles, for 19,992 tiles in total. Use the supplied original tile IDs and split files to reproduce the exact selection.

```bash
python scripts/prepare_mmearth.py \
  --source-root /path/to/data_100k_v001 \
  --output-root /path/to/MMEarth20k_balanced
```

The source directory must contain `data_100k_v001.h5`, `data_100k_v001_tile_info.json`, `data_100k_v001_band_stats.json`, and `data_100k_v001_splits.json`. The command matches original `metadata.tile_id` strings, copies all modalities in manifest order, and retains the source band statistics. It requires a new output directory and leaves the source unchanged. Set `DATA_ROOT` to the resulting directory.

## Sample identities and splits

Each `metadata/<dataset>/samples.csv` records sample identity, split, split index, source index, canonical RESOLVE biome, and macro-group. `splits.json` lists the exact ordered IDs. Original regional biome JSONs are in [`metadata/data_mappings/`](../metadata/data_mappings/).

- **Regional datasets:** sample IDs are the GEO-Bench HDF5 filename stems. `default_partition.json` preserves upstream IDs and ordering. A crosswalk to original provider filenames is not supplied.
- **CloudSEN12:** sample IDs retain the full ROI/date/product identifier; `source_row_index` identifies the tortilla row. The stratified split JSON defines experiment membership.
- **MMEarth:** `source_tile_id` is the original MMEarth tile ID. Manifest `subset_index` and `source_row_index` refer to the prepared subset; original100k row indices are recovered by tile-ID lookup during preparation.

Counts above precede unknown-biome training filtering. The regional manifests contain 68 EuroSAT, 2,329 BigEarthNet, and 5 SA-Crop unknown assignments across all splits. Every method excludes unknown samples from training; validation/test retain them in pooled scores and exclude them from group scores. [`manifest.json`](../metadata/manifest.json) records the effective counts by split.

## Targets and biome labels

CloudSEN12 targets are 0 clear, 1 thick cloud, 2 thin cloud, and 3 cloud shadow. MMEarth Dynamic World values 1–9 map to model targets 0–8: water, trees, grass, flooded vegetation, crops, shrub/scrub, built, bare, and snow/ice. Stored 0 and out-of-range values are ignored (`-1`). SA-Crop uses all ten GEO-Bench targets 0–9, including class 0; only `-1` is ignored.

[`taxonomy.json`](../metadata/taxonomy.json) defines the canonical mapping:

| Macro-group | RESOLVE biome IDs |
|---|---|
| Aseasonal High-Biomass | 1, 3, 5 |
| High-Amplitude Phenological | 2, 4, 6 |
| Transitional Herbaceous and Scrub | 7, 8, 12 |
| Cryospheric and Short-Cycle | 10, 11 |
| Xeric and Mineralogical | 13 |
| Hydrologically Modulated | 9, 14 |

RESOLVE IDs are 1–14; macro-group IDs follow the table order, 1–6. ID 0 is unknown. MMEarth native one-hot indices 0–13 map to RESOLVE `[11, 1, 12, 13, 8, 6, 5, 4, 10, 14, 9, 7, 2, 3]`; adding one to the native index is incorrect. Both native and canonical codes are retained in the metadata.

## Coordinates to biomes

For the regional datasets, patch coordinates were obtained from the TIFF files using the [GEO-Bench dataset-processing code](https://github.com/ServiceNow/geo-bench/tree/main/make_benchmark), then joined to RESOLVE Ecoregions 2017 to assign biomes. Use the supplied sample-ID biome mappings to run this benchmark; coordinates are not required during training.

For new coordinates, download the [RESOLVE Ecoregions 2017 shapefile](https://ecoregions.appspot.com/) and run:

```bash
python scripts/lookup_biome.py --latitude 23.03 --longitude 72.58 \
  --ecoregions /path/to/Ecoregions2017.shp
```

Inputs are patch-centroid coordinates in WGS84 degrees (convert projected TIFF coordinates first). The script returns the biome and macro-group IDs and names as JSON. Unmatched locations or boundaries shared by different biomes return `Unknown` with a status explaining why.

## Check prepared data

```bash
python scripts/validate_metadata.py
python scripts/validate_metadata.py --geobench-root /path/to/geobench
python scripts/validate_metadata.py --mmearth-root /path/to/MMEarth20k_balanced
```

These commands check IDs, ordered splits, biome crosswalks, sidecars, and checksums.
