# Biome Taxonomy and Labeling

[Back to the main README](../README.md)

## Why Biomes?

Earth observation data are spatially and ecologically structured. The same semantic class can have different spectral, textural, phenological, and hydrological signatures across forests, grasslands, deserts, tundra, Mediterranean regions, and wetlands.

FairRSFM defines **biome bias** as a systematic disparity in downstream RSFM performance across biome-derived ecological groups. Biomes provide a globally defined and physically interpretable grouping variable for evaluating this disparity.

## Labeling Pipeline

1. Read the sample's georeferenced patch extent.
2. Compute its centroid latitude and longitude.
3. Spatially join the centroid with the [RESOLVE Ecoregions 2017](https://developers.google.com/earth-engine/datasets/catalog/RESOLVE_ECOREGIONS_2017) reference map.
4. Store the resulting raw biome ID as sample metadata.
5. Map the raw biome ID to one of six macro-groups.

For segmentation, the entire patch receives the biome label of its centroid. This keeps the protocol consistent across classification and dense prediction, but it can introduce noise for patches crossing ecological boundaries.

Use the supplied [sample metadata](../metadata/) for the benchmark. For new coordinates, see the [coordinate-to-biome lookup](datasets.md#coordinates-to-biomes). MMEarth's native biome indices are converted to RESOLVE IDs using [`taxonomy.json`](../metadata/taxonomy.json).

## Fourteen Raw Terrestrial Biomes

| ID | Raw terrestrial biome |
|---:|---|
| 1 | Tropical and Subtropical Moist Broadleaf Forests |
| 2 | Tropical and Subtropical Dry Broadleaf Forests |
| 3 | Tropical and Subtropical Coniferous Forests |
| 4 | Temperate Broadleaf and Mixed Forests |
| 5 | Temperate Conifer Forests |
| 6 | Boreal Forests / Taiga |
| 7 | Tropical and Subtropical Grasslands, Savannas, and Shrublands |
| 8 | Temperate Grasslands, Savannas, and Shrublands |
| 9 | Flooded Grasslands and Savannas |
| 10 | Montane Grasslands and Shrublands |
| 11 | Tundra |
| 12 | Mediterranean Forests, Woodlands, and Scrub |
| 13 | Deserts and Xeric Shrublands |
| 14 | Mangroves |

Directly treating all 14 labels as primary groups can produce unstable estimates when a downstream dataset contains very few samples from some biomes. FairRSFM therefore retains the raw labels for diagnosis and uses six consolidated macro-groups for primary evaluation.

## Six Macro-Groups

| ID | Macro-group | Included raw biomes | Physical and remote sensing rationale |
|---:|---|---|---|
| 1 | Aseasonal High-Biomass | 1 Tropical Moist Forests; 3 Tropical Conifer Forests; 5 Temperate Conifer Forests | Dense, high-biomass vegetation with relatively persistent canopy structure. |
| 2 | High-Amplitude Phenological | 2 Tropical Dry Forests; 4 Temperate Broadleaf and Mixed Forests; 6 Boreal Forests / Taiga | Forested regions characterized by strong seasonal or phenological variation. |
| 3 | Transitional Herbaceous and Scrub | 7 Tropical Grasslands / Savannas / Shrublands; 8 Temperate Grasslands / Savannas / Shrublands; 12 Mediterranean Forests / Woodlands / Scrub | Open or mixed vegetation with strong grass, shrub, soil, and canopy heterogeneity. |
| 4 | Cryospheric and Short-Cycle | 10 Montane Grasslands and Shrublands; 11 Tundra | Temperature-restricted ecosystems with short growing periods or cryospheric influence. |
| 5 | Xeric and Mineralogical | 13 Deserts and Xeric Shrublands | Vegetation-sparse surfaces dominated by albedo, exposed soil, and mineral background. |
| 6 | Hydrologically Modulated | 9 Flooded Grasslands and Savannas; 14 Mangroves | Water-influenced ecosystems where inundation strongly affects spectral response. |

## Global Distribution

<p align="center">
  <img src="../assets/global-biome-macro-groups.png" alt="Global distribution of FairRSFM biome macro-groups" width="100%">
</p>

The macro-groups are intended as ecological analysis strata rather than administrative or demographic groups. They capture important environmental variation but do not constitute a complete geographic fairness audit.

## MMEarth20K Balanced Group Composition

Each raw biome contributes 1,140 training, 144 validation and 144 test tiles. Macro-group sizes reflect the number of raw biomes pooled into each group.

| Macro-group | Total | Train | Validation | Test |
|---|---:|---:|---:|---:|
| Aseasonal High-Biomass | 4,284 | 3,420 | 432 | 432 |
| High-Amplitude Phenological | 4,284 | 3,420 | 432 | 432 |
| Transitional Herbaceous and Scrub | 4,284 | 3,420 | 432 | 432 |
| Cryospheric and Short-Cycle | 2,856 | 2,280 | 288 | 288 |
| Xeric and Mineralogical | 1,428 | 1,140 | 144 | 144 |
| Hydrologically Modulated | 2,856 | 2,280 | 288 | 288 |
| **Total** | **19,992** | **15,960** | **2,016** | **2,016** |

## Dataset Coverage

Not every downstream dataset covers every macro-group:

- m-EuroSAT and m-BigEarthNet primarily cover the two forest groups and Transitional Herbaceous and Scrub.
- m-SA-Crop-Type covers Transitional Herbaceous and Scrub plus Xeric and Mineralogical.
- MMEarth20K Balanced and CloudSEN12 cover all six macro-groups and support separate `raw14` experiments.

All worst-group and disparity metrics are computed over the active matched groups present in the relevant dataset split.

## Interpretation Boundaries

- Centroid labeling may be noisy near biome boundaries.
- A patch can contain mixed ecological conditions even when assigned one label.
- Sparse raw biome classes motivate macro-group consolidation but reduce fine-grained resolution.
- Biome groups do not capture country, sensor, resolution, temporal, socio-economic, or imagery-availability bias.
- Worst-group scores are dataset-specific and should be interpreted relative to the groups actually covered.

## Related Documentation

- [Training protocol](protocol.md)
- [Dataset preparation](datasets.md)
- [Methods and evaluation metrics](methods.md)
- [Paper results](../README.md#headline-results)
