<div align="center">

<h1>FairRSFM: A Biome-Aware Benchmark and Debiasing Framework for Remote Sensing Foundation Models</h1>

<p>
  <a href="https://aminurhossain.github.io/">Md Aminur Hossain</a>,
  <a href="https://om-vaghasiya.netlify.app/">Omkumar Vaghasiya</a>,
  <a href="https://rajeev-dw9.github.io/">Rajeev Ranjan Dwivedi</a>,<br>
  <a href="https://vinodkkurmi.github.io/">Vinod K. Kurmi</a>,
  <a href="https://www.researchgate.net/profile/Sanjay-Singh-65">Sanjay K. Singh</a>,
  <a href="https://biplab-banerjee.github.io/">Biplab Banerjee</a>
</p>

<p>
  <a href="https://arxiv.org/abs/2610.05790"><img src="https://img.shields.io/badge/arXiv-2610.05790-B31B1B.svg" alt="arXiv 2610.05790"></a>
  <a href="#benchmark"><img src="https://img.shields.io/badge/Benchmark-5%20datasets%20%7C%204%20encoders-316998.svg" alt="Benchmark with 5 datasets and 4 encoders"></a>
  <a href="https://github.com/aminurhossain/FairRSFM"><img src="https://img.shields.io/badge/Code-GitHub-2F6F3E.svg" alt="FairRSFM code on GitHub"></a>
</p>

**[Overview](#overview) | [Getting started](#getting-started) | [Benchmark](#benchmark) | [Methods](#debiasing-methods) | [Results](#headline-results) | [Code](#code) | [Documentation](#documentation) | [Citation](#citation)**

</div>

<p align="center">
  <img src="assets/model_diagram_final.png" alt="FairRSFM workflow from patch coordinates and biome assignment to frozen encoders, task heads, group evaluation and mitigation" width="100%">
  <br>
  <sub>Figure 1 from the manuscript illustrates the workflow with example datasets and encoders. The full comparison also includes CloudSEN12 and TerraFM. All four encoders use an MLP for classification and UPerNet for segmentation.</sub>
</p>

<details>
<summary>Full model diagram for the revised benchmark</summary>

```mermaid
flowchart TB
    C["Classification<br/>m-EuroSAT · m-BigEarthNet"] --> E
    S["Segmentation<br/>m-SA-Crop-Type · MMEarth20K Balanced · CloudSEN12"] --> E
    E["Frozen encoder<br/>Prithvi-EO-2.0 · SatMAE · DOFA · TerraFM"]
    E -->|Pooled embeddings| M["MLP classifier"]
    E -->|Four feature levels| U["UPerNet decoder"]
    G["Patch centroid → RESOLVE<br/>14 terrestrial biomes → 6 macro-groups"] --> T
    M --> T["Train the task head<br/>ERM · DBR · BOLP · GroupDRO"]
    U --> T
    T --> R["Pooled and worst-group scores<br/>Macro-F1 · F1@opt · mIoU"]
    G --> R
    classDef data fill:#eaf1fb,stroke:#47668a,color:#162d44
    classDef model fill:#e2f2ed,stroke:#397868,color:#123b35
    classDef result fill:#fff2db,stroke:#a86a19,color:#543408
    class C,S,G data
    class E,M,U model
    class T,R result
```

</details>

> **Key finding** — Under empirical risk minimization (ERM), worst-group scores fall **1.16–20.87 percentage points** below pooled scores. Compared with ERM, Dynamic Biome Reweighting (DBR) improves the mean worst-group score in **18 of 20** comparisons and lowers the pooled score in **15 of 20**.

## News

- **Revised manuscript** — The author list, figures and results on this page reflect the expanded benchmark with TerraFM, CloudSEN12 and MMEarth20K Balanced. All 20 encoder–dataset pairs use three seeds per method.
- **October 2026** — The [original preprint](https://arxiv.org/abs/2610.05790) appeared on arXiv. Use the [citation below](#citation) for the revised manuscript.

## Overview

A pooled score can hide large performance differences across ecological regions. On MMEarth20K Balanced, TerraFM achieves 56.45% mean intersection over union (mIoU) across the test set under ERM. Its worst-group mIoU is 35.58%.

<p align="center">
  <a href="assets/figures/erm-gap.png"><img src="assets/figures/erm-gap.png" alt="Pooled and worst-group ERM scores for four encoders across five datasets. TerraFM has the smallest gap on m-EuroSAT and the largest on MMEarth20K Balanced." width="100%"></a>
  <br>
  <sub>Blue circles show pooled scores and orange diamonds show worst-group scores, averaged over three seeds. Each label gives the gap in percentage points. The horizontal scale varies by task. MMEarth20K denotes the balanced subset.</sub>
</p>

**FairRSFM** measures how remote sensing foundation models (RSFMs) transfer across biomes.

1. Match each image centroid to a [RESOLVE Ecoregions 2017](https://developers.google.com/earth-engine/datasets/catalog/RESOLVE_ECOREGIONS_2017) polygon to identify its terrestrial biome.
2. Map the 14 biomes to six macro-groups for the main evaluation.
3. Freeze the encoder and train a common task head for classification or segmentation.
4. Compare pooled performance, worst-group performance, calibration and cross-group disparity under four training strategies.

### What FairRSFM contributes

- A biome assignment protocol for georeferenced satellite images that preserves the original biome labels for finer analysis.
- A controlled comparison of four frozen encoders across single-label classification, multi-label classification and three segmentation tasks.
- A comparison of mitigation methods that shows when gains for the weakest group come at a cost to pooled performance.

## Project at a Glance

| Component | Scope |
|---|---:|
| Raw terrestrial biomes | 14 |
| Ecological macro-groups | 6 |
| Downstream datasets | 5 |
| Frozen RSFM backbones | 4 |
| Encoder–dataset pairs | 20 |
| Training strategies | 4 |
| Independent seeds per method and pair | 3 |

## Benchmark

### Downstream tasks

| Dataset | Task | Classes | Train | Val | Test | Active groups | Metric |
|---|---|---:|---:|---:|---:|---:|---|
| m-EuroSAT | Single-label land-cover classification | 10 | 2,000 | 1,000 | 1,000 | 3 | Macro-F1 |
| m-BigEarthNet | Multi-label land-cover classification | 43 | 20,000 | 1,000 | 1,000 | 3 | F1@opt |
| m-SA-Crop-Type | Crop-type segmentation | 10 | 3,000 | 1,000 | 1,000 | 2 | mIoU |
| MMEarth20K Balanced | Land-cover segmentation | 9 | 15,960 | 2,016 | 2,016 | 6 | mIoU |
| CloudSEN12 | Cloud and shadow segmentation | 4 | 3,849 | 825 | 825 | 6 | mIoU |

- **Regional tasks.** The first three datasets use the [GEO-Bench](https://github.com/ServiceNow/geo-bench) splits. The two classification tasks cover Europe and the crop-type task covers South Africa.
- **MMEarth20K Balanced.** The study samples 1,428 tiles without replacement from each of the 14 biomes in the [MMEarth](https://github.com/vishalned/MMEarth-data) 100K pool using seed 42. Each biome contributes 1,140 training, 144 validation and 144 test tiles, for **19,992 tiles** with [Dynamic World](https://developers.google.com/earth-engine/datasets/catalog/GOOGLE_DYNAMICWORLD_V1) labels. Group sizes vary because the groups contain different numbers of biomes.
- **CloudSEN12.** Of 5,510 patches in the [GEO-Bench-2](https://arxiv.org/abs/2511.15658) version of [CloudSEN12](https://www.nature.com/articles/s41597-022-01878-2), 11 lack a terrestrial biome assignment. The study uses a custom split of the remaining **5,499 patches**, stratified by biome with seed 42. All 14 biomes appear in validation and testing. The four labels are clear sky, thin cloud, thick cloud and cloud shadow.

### Frozen foundation models

| Encoder | Backbone | Input bands | Patch size | Embedding size |
|---|---|---|---:|---:|
| [Prithvi-EO-2.0](https://github.com/NASA-IMPACT/Prithvi-EO-2.0) | Spatiotemporal ViT (300M) | 6 HLS | 16 × 16 | 1,024 |
| [SatMAE](https://github.com/sustainlab-group/SatMAE) | ViT-Base | 10 Sentinel-2 | 8 × 8 | 768 |
| [DOFA](https://github.com/zhu-xlab/DOFA) | ViT-Base (86M) | 12 wavelength bands | 16 × 16 | 768 |
| [TerraFM](https://github.com/mbzuai-oryx/TerraFM) | ViT-Base | 12 Sentinel-2 | 16 × 16 | 768 |

Only the task head is trained. Both classification tasks use an **MLP** on pooled embeddings. All three segmentation tasks use **UPerNet** with features from four encoder stages.

The study uses 224 × 224 inputs, batches of 64 for classification and 32 for segmentation, and AdamW with weight decay 10⁻⁴. The learning rate follows a cosine schedule from 10⁻³ toward 10⁻⁶ over 50 epochs. The primary validation metric determines checkpoint selection and early stopping with a patience of 15 epochs.

## Biome-Aware Evaluation

<p align="center">
  <img src="assets/global-biome-macro-groups.png" alt="Global distribution of the six FairRSFM terrestrial biome macro-groups" width="100%">
</p>

| ID | Macro-group | Raw biome IDs | Dominant remote sensing regime |
|---:|---|---|---|
| 1 | Aseasonal High-Biomass | 1, 3, 5 | Persistent dense forest canopy |
| 2 | High-Amplitude Phenological | 2, 4, 6 | Strong seasonal forest dynamics |
| 3 | Transitional Herbaceous and Scrub | 7, 8, 12 | Mixed grass, shrub, soil, and canopy signals |
| 4 | Cryospheric and Short-Cycle | 10, 11 | Temperature-limited and short growing cycles |
| 5 | Xeric and Mineralogical | 13 | Sparse vegetation, exposed soil, and mineral background |
| 6 | Hydrologically Modulated | 9, 14 | Water-driven spectral response and inundation |

All four methods train on samples with known biome labels. Unmatched regional samples remain in pooled validation and test evaluation and are excluded from group-specific metrics, group-weight updates and BOLP centroid estimation.

<details>
<summary>Test-set class composition by biome group across all five datasets</summary>

Each bar sums to 100% within a biome group. The shares count images for m-EuroSAT, positive labels for m-BigEarthNet and pixels for segmentation. The chart excludes unmatched samples. The m-SA-Crop-Type panel includes the class-0 “No Data” category; the code uses all ten GEO-Bench targets and ignores only pixels labeled −1.

[![Stacked bars showing class composition within each biome group. The land-cover mix varies substantially across MMEarth20K Balanced groups.](assets/figures/class-composition.png)](assets/figures/class-composition.png)

</details>

<details>
<summary>MMEarth20K Balanced sample counts by macro-group</summary>

| Macro-group | Train | Val | Test |
|---|---:|---:|---:|
| Aseasonal High-Biomass | 3,420 | 432 | 432 |
| High-Amplitude Phenological | 3,420 | 432 | 432 |
| Transitional Herbaceous and Scrub | 3,420 | 432 | 432 |
| Cryospheric and Short-Cycle | 2,280 | 288 | 288 |
| Xeric and Mineralogical | 1,140 | 144 | 144 |
| Hydrologically Modulated | 2,280 | 288 | 288 |
| **Total** | **15,960** | **2,016** | **2,016** |

</details>

## Debiasing Methods

| Method | Intervention | Description | Backbone updates | Extra trainable parameters |
|---|---|---|---:|---:|
| ERM | Baseline | Standard task loss on frozen RSFM features | No | No |
| DBR | Loss level | Adjusts biome weights from smoothed group validation scores | No | No |
| BOLP | Representation level | Recenters group embeddings and projects out dominant biome-associated directions | No | No |
| GroupDRO | Objective level | Increases the weights of high-loss groups during training | No | No |

**Dynamic Biome Reweighting (DBR)** starts with inverse-frequency weights. Each epoch, groups scoring below the smoothed validation mean receive a larger multiplier. The study uses feedback strength α = 0.5, smoothing factor β = 0.9 and ε = 10⁻⁴. Raw updated weights have a positive floor of 10⁻⁸ before normalization to unit mean.

**Biome-Orthogonal Linear Probing (BOLP)** estimates group centroids from training features. With *K* active groups, the study removes the subspace spanned by the centroid differences using *K* − 1 directions. At this rank, inference requires no biome label. For UPerNet, BOLP transforms only the deepest feature map.

**Group Distributionally Robust Optimization (GroupDRO)** starts with uniform group weights. After each batch, it applies an exponentiated-gradient update using the group training losses and a step size of 0.01.

## Headline Results

The main comparison uses the six-group taxonomy and averages scores over three seeds. Only groups present in each dataset enter the worst-group score. All values are percentages. The best pooled and worst-group scores can come from different methods.

| Encoder | Dataset | ERM pooled / worst-group | Best pooled | Best worst-group |
|---|---|---:|---:|---:|
| Prithvi-EO-2.0 | m-EuroSAT | 94.30 / 83.79 | **94.30** (ERM) | **85.00** (DBR) |
|  | m-BigEarthNet | 60.09 / 46.12 | **62.75** (BOLP) | **50.27** (BOLP) |
|  | m-SA-Crop-Type | 27.30 / 18.47 | **28.27** (BOLP) | **19.81** (DBR) |
|  | MMEarth20K Balanced | 55.12 / 36.31 | **56.08** (BOLP) | **38.49** (BOLP) |
|  | CloudSEN12 | 69.08 / 63.47 | **69.57** (DBR) | **64.49** (DBR) |
| SatMAE | m-EuroSAT | 93.89 / 74.45 | **93.89** (ERM) | **89.71** (GroupDRO) |
|  | m-BigEarthNet | 53.30 / 41.33 | **53.30** (ERM) | **43.07** (BOLP) |
|  | m-SA-Crop-Type | 29.04 / 21.11 | **29.78** (DBR) | **22.07** (BOLP) |
|  | MMEarth20K Balanced | 50.86 / 30.75 | **50.86** (ERM) | **30.90** (BOLP) |
|  | CloudSEN12 | 63.21 / 54.49 | **63.21** (ERM) | **54.59** (DBR) |
| DOFA | m-EuroSAT | 89.63 / 79.88 | **90.98** (DBR) | **88.27** (DBR) |
|  | m-BigEarthNet | 47.67 / 37.90 | **47.67** (ERM) | **38.74** (GroupDRO) |
|  | m-SA-Crop-Type | 27.40 / 19.91 | **28.20** (DBR) | **21.91** (DBR) |
|  | MMEarth20K Balanced | 49.93 / 31.91 | **49.95** (BOLP) | **32.19** (DBR) |
|  | CloudSEN12 | 65.54 / 58.61 | **65.54** (ERM) | **60.18** (DBR) |
| TerraFM | m-EuroSAT | 96.48 / 95.32 | **96.55** (BOLP) | **95.58** (BOLP) |
|  | m-BigEarthNet | 61.98 / 50.70 | **61.98** (ERM) | **52.87** (GroupDRO) |
|  | m-SA-Crop-Type | 32.61 / 20.20 | **32.61** (ERM) | **21.36** (DBR) |
|  | MMEarth20K Balanced | 56.45 / 35.58 | **57.27** (GroupDRO) | **38.90** (BOLP) |
|  | CloudSEN12 | 69.65 / 62.99 | **70.05** (DBR) | **63.03** (DBR) |

<details>
<summary>All four methods across the 20 encoder–dataset pairs</summary>

Each cell shows **pooled / worst-group** scores in percent, averaged over three seeds. Bold marks the highest mean for each metric within a row. The two best scores can come from different methods.

| Dataset | Encoder | ERM | DBR | BOLP | GroupDRO |
|---|---|---:|---:|---:|---:|
| m-EuroSAT | Prithvi-EO-2.0 | **94.30** / 83.79 | 92.52 / **85.00** | 93.42 / 84.34 | 94.14 / 84.34 |
| m-EuroSAT | SatMAE | **93.89** / 74.45 | 91.75 / 81.46 | 90.82 / 76.63 | 91.26 / **89.71** |
| m-EuroSAT | DOFA | 89.63 / 79.88 | **90.98** / **88.27** | 84.46 / 76.80 | 89.40 / 87.61 |
| m-EuroSAT | TerraFM | 96.48 / 95.32 | 96.18 / 95.37 | **96.55** / **95.58** | 95.95 / 95.07 |
| m-BigEarthNet | Prithvi-EO-2.0 | 60.09 / 46.12 | 58.05 / 48.04 | **62.75** / **50.27** | 54.42 / 46.82 |
| m-BigEarthNet | SatMAE | **53.30** / 41.33 | 52.74 / 42.68 | 51.55 / **43.07** | 51.63 / 41.45 |
| m-BigEarthNet | DOFA | **47.67** / 37.90 | 45.89 / 38.25 | 42.79 / 36.18 | 42.97 / **38.74** |
| m-BigEarthNet | TerraFM | **61.98** / 50.70 | 61.04 / 51.97 | 61.00 / 50.60 | 60.65 / **52.87** |
| m-SA-Crop-Type | Prithvi-EO-2.0 | 27.30 / 18.47 | 27.18 / **19.81** | **28.27** / 19.38 | 28.26 / 19.09 |
| m-SA-Crop-Type | SatMAE | 29.04 / 21.11 | **29.78** / 20.45 | 29.05 / **22.07** | 28.15 / 18.31 |
| m-SA-Crop-Type | DOFA | 27.40 / 19.91 | **28.20** / **21.91** | 27.18 / 20.53 | 26.45 / 19.20 |
| m-SA-Crop-Type | TerraFM | **32.61** / 20.20 | 32.17 / **21.36** | 32.52 / 20.85 | 32.08 / 18.82 |
| MMEarth20K Balanced | Prithvi-EO-2.0 | 55.12 / 36.31 | 53.78 / 38.43 | **56.08** / **38.49** | 55.25 / 34.98 |
| MMEarth20K Balanced | SatMAE | **50.86** / 30.75 | 41.65 / 27.09 | 50.65 / **30.90** | 48.78 / 30.52 |
| MMEarth20K Balanced | DOFA | 49.93 / 31.91 | 47.85 / **32.19** | **49.95** / 31.81 | 48.98 / 31.78 |
| MMEarth20K Balanced | TerraFM | 56.45 / 35.58 | 56.29 / 38.44 | 56.92 / **38.90** | **57.27** / 37.58 |
| CloudSEN12 | Prithvi-EO-2.0 | 69.08 / 63.47 | **69.57** / **64.49** | 68.87 / 63.52 | 69.24 / 64.28 |
| CloudSEN12 | SatMAE | **63.21** / 54.49 | 60.63 / **54.59** | 61.18 / 52.96 | 60.28 / 51.46 |
| CloudSEN12 | DOFA | **65.54** / 58.61 | 64.83 / **60.18** | 63.81 / 54.89 | 65.17 / 57.73 |
| CloudSEN12 | TerraFM | 69.65 / 62.99 | **70.05** / **63.03** | 69.09 / 60.77 | 69.87 / 62.76 |

</details>

### Main findings

<p align="center">
  <a href="assets/figures/mitigation-tradeoffs.png"><img src="assets/figures/mitigation-tradeoffs.png" alt="Changes from ERM in pooled and worst-group scores. Many points lie above and to the left of zero, indicating a worst-group gain and a pooled loss." width="100%"></a>
  <br>
  <sub>Each point shows the change from ERM for one method and encoder. Points in the upper right improve both scores. Points in the upper left improve the worst-group score at a cost to pooled performance.</sub>
</p>

Filled markers indicate that the absolute change in worst-group score exceeds $\sqrt{\sigma_{\mathrm{ERM}}^2 + \sigma_{\mathrm{method}}^2}$, where each σ is the standard deviation of the worst-group score across seeds. Hollow markers fall within this threshold. The comparison is descriptive and does not establish statistical significance.

- **The weakest group varies by task.** Under ERM, all four encoders have their lowest mean mIoU in Cryospheric and Short-Cycle on both global datasets and in Xeric and Mineralogical on m-SA-Crop-Type.
- **DBR leads in 10 of 20 comparisons** by mean worst-group score. BOLP leads in 7 and GroupDRO in 3. DBR leads for all four encoders on CloudSEN12.
- **The best method depends on the metric.** For TerraFM on MMEarth20K Balanced, GroupDRO gives the highest pooled mIoU (57.27%), while BOLP gives the highest worst-group mIoU (38.90%).
- **Some methods improve both scores.** On m-BigEarthNet with Prithvi-EO-2.0, BOLP raises pooled F1@opt from 60.09% to 62.75% and worst-group F1@opt from 46.12% to 50.27%.

<details>
<summary>Appendix experiments and diagnostics</summary>

- **Appendix A** compares a CNN decoder with UPerNet for SatMAE on m-SA-Crop-Type.
- **Appendix B** reports separate training runs using all 14 individual biomes on MMEarth20K Balanced and CloudSEN12.
- **Appendix C** examines [class-specific IoU and pixel support](#class-specific-iou-and-pixel-support). The 14-biome diagnostic reuses the six-group ERM checkpoints from Figure C1 without additional training.

The main results and method counts above exclude these additional analyses.

</details>

## Evaluation Metrics

- **Pooled score.** Combine all eligible test samples or pixels before computing per-class scores. Average those scores over the classes present in the test ground truth.
- **Worst-group score.** Compute each group's score over the classes present in its own ground truth. Take the lowest group score separately for each seed, then average those minima. The weakest group can change between seeds.
- **Classification** uses macro-F1 on m-EuroSAT and macro-F1 with per-label thresholds selected on validation data (F1@opt) on m-BigEarthNet.
- **Segmentation** pools valid pixels across patches before computing class IoU. On m-SA-Crop-Type, all ten targets, including class 0, enter pooled and group-specific mIoU when present in the ground truth; pixels labeled −1 are ignored.
- **Additional metrics** include normalized failure range (NFR), expected calibration error (ECE), disparity in Youden’s J (EOdd) and prediction-rate disparity (DPM). NFR measures the spread between the best and worst groups relative to the group mean.

**Interpreting small groups.** The smallest test groups contain 25 images in m-EuroSAT, 14 in m-BigEarthNet and 13 patches in CloudSEN12. Variation across training seeds does not capture the uncertainty from these small test sets. Each class present in a group carries equal weight in mIoU, so rare classes can affect group rankings.

### Class-specific IoU and pixel support

These Appendix C heatmaps use ERM checkpoints from **seed 42**. Gray cells mark classes absent from a group's ground truth. Select any heatmap to view it at full resolution.

<details>
<summary>MMEarth20K Balanced · Six macro-groups (Figure C1)</summary>

In the Cryospheric and Short-Cycle group, snow and ice cover 40.8% of labeled pixels, while flooded vegetation covers less than 0.1%. Both classes carry equal weight in that group's mIoU.

[![MMEarth20K Balanced class IoU for each encoder across six groups, with ground-truth pixel counts and percentages below.](assets/figures/mmearth20k-balanced-iou.png)](assets/figures/mmearth20k-balanced-iou.png)

</details>

<details>
<summary>CloudSEN12 · Six macro-groups (Figure C2)</summary>

The Hydrologically Modulated group has no thin-cloud pixels in its test masks. Its mIoU therefore averages the other three classes.

[![CloudSEN12 class IoU and ground-truth pixel support. Thin cloud is absent from the Hydrologically Modulated group for all four encoders.](assets/figures/cloudsen12-iou.png)](assets/figures/cloudsen12-iou.png)

</details>

<details>
<summary>MMEarth20K Balanced · 14 individual biomes (Figure C3)</summary>

This view regroups the predictions from Figure C1 by individual biome. A dagger (†) marks classes with fewer than 10,000 ground-truth pixels or fewer than five positive test tiles. These cells remain in the evaluation.

[![Class-specific IoU for all four encoders across 14 individual biomes using the same MMEarth20K Balanced checkpoints as Figure C1.](assets/figures/mmearth20k-balanced-iou-14-biomes.png)](assets/figures/mmearth20k-balanced-iou-14-biomes.png)

</details>

## Documentation

Dataset preparation, pretrained checkpoints and training settings are documented below.

| Document | Contents |
|---|---|
| [Dataset preparation](docs/datasets.md) | Download links, exact splits, sample IDs, biome mappings and MMEarth subset reconstruction |
| [Pretrained weights](docs/weights.md) | Checkpoint sources, required encoder variants and filenames |
| [Training protocol](docs/protocol.md) | Shared settings, heads, preprocessing and checkpoint selection |
| [Biome taxonomy](docs/biome-groups.md) | 14 raw biomes, six macro-groups, rationales, labeling, and distributions |
| [Methods and metrics](docs/methods.md) | DBR, BOLP, GroupDRO, task metrics, robustness, calibration, and parity |
| [Metric definitions](docs/metric-definitions.md) | Metric formulas and evaluation conventions |

## Code

One launcher supports all **five datasets × four encoders × four methods** with six macro-groups, plus the 14-biome experiments on MMEarth20K Balanced and CloudSEN12. The repository includes the [sample IDs, fixed splits and biome mappings](metadata/) for all five datasets. Download imagery and pretrained encoder weights separately.

| Resource | What it covers |
|---|---|
| [Launcher](train.sh) and [configuration](configs/benchmark.json) | Choose the dataset, model, method, grouping, seed, GPU and paths. |
| [Task runners](src/fairrsfm/runners/) and [models](src/fairrsfm/models/) | Frozen encoders with MLP classification heads or UPerNet segmentation heads. |
| [Biome taxonomy](src/fairrsfm/biomes/taxonomy.py) | The mapping from 14 RESOLVE biome IDs to six macro-groups. |
| [Methods](src/fairrsfm/methods/) and [evaluation](src/fairrsfm/evaluation/) | Mitigation implementations and checkpoint evaluation scripts. |
| [Data preparation](scripts/) | Reconstruct MMEarth by original tile ID, verify metadata and map coordinates to biomes. |

### Getting started

Use Linux, Python 3.12 and a CUDA-capable GPU. Install PyTorch for your GPU driver; the commands below use CUDA 11.8.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu118
python -m pip install -r requirements.txt -c constraints-tested.txt
python -m pip install -e . --no-deps
```

Download the [datasets](docs/datasets.md) and [pretrained weights](docs/weights.md), then edit the variables at the top of `train.sh` or supply them directly:

```bash
MODEL=terrafm DATASET=mmearth METHOD=dbr GROUPING=macro6 SEED=42 GPU=0 \
DATA_ROOT=/path/to/MMEarth20k_balanced \
PRETRAINED_CHECKPOINT=/path/to/TerraFM-B.pth bash train.sh
```

| Variable | Choices |
|---|---|
| `MODEL` | `prithvi`, `satmae`, `dofa`, `terrafm` |
| `DATASET` | `eurosat`, `bigearthnet`, `sa_crop`, `mmearth`, `cloudsen12` |
| `METHOD` | `erm`, `dbr`, `bolp`, `groupdro` |
| `GROUPING` | `macro6`; `raw14` for MMEarth and CloudSEN12 |

Each process uses one GPU. Outputs default to `outputs/<dataset>/<grouping>/<model>/<method>/seed_<seed>/train/`; set `OUTPUT_DIR` to choose another directory. Inspect options with `bash train.sh --help`. Add `--dry-run` to print a resolved configuration without starting training.

### Evaluation

```bash
MODE=eval MODEL=terrafm DATASET=mmearth METHOD=dbr GROUPING=macro6 SEED=42 GPU=0 \
DATA_ROOT=/path/to/MMEarth20k_balanced \
PRETRAINED_CHECKPOINT=/path/to/TerraFM-B.pth \
EVAL_CHECKPOINT=/path/to/run/checkpoints/best_val_miou.ckpt \
OUTPUT_DIR=/path/to/evaluation bash train.sh
```

Use the training run's model, method, grouping and head settings. `test_selected.json` reports the best overall-validation checkpoint; `test_selected_worst.json` reports the best worst-group-validation checkpoint. Standalone evaluation writes `test_evaluated.json`. Keep BigEarthNet's `val_results.json` beside `checkpoints/` to restore the checkpoint's validation-fitted thresholds.

### Data and checkpoints

- **Regional datasets:** set `DATA_ROOT` to the GEO-Bench directory containing `classification_v1.0/` and `segmentation_v1.0/`.
- **MMEarth20K Balanced:** reconstruct the exact subset with [`scripts/prepare_mmearth.py`](scripts/prepare_mmearth.py), using the supplied original MMEarth tile IDs, and set `DATA_ROOT` to that output directory.
- **CloudSEN12:** set `DATA_ROOT` to the directory containing `geobench_cloudsen12.tortilla`. The supplied biome-stratified split is loaded from `metadata/cloudsen12/`.
- **All models:** set `PRETRAINED_CHECKPOINT` to the file listed in [pretrained weights](docs/weights.md).

For new sample coordinates, use [`scripts/lookup_biome.py`](scripts/lookup_biome.py) with the RESOLVE map. See [coordinate preparation](docs/datasets.md#coordinates-to-biomes).

## Repository Structure

```text
FairRSFM/
|-- README.md
|-- train.sh
|-- configs/benchmark.json
|-- pyproject.toml
|-- requirements.txt
|-- constraints-tested.txt
|-- assets/
|   |-- figures/
|   |-- model_diagram_final.png
|   |-- fairrsfm-architecture.png
|   `-- global-biome-macro-groups.png
|-- docs/
|-- metadata/
|-- scripts/
|-- src/fairrsfm/
|   |-- cli.py
|   |-- biomes/
|   |-- data/
|   |-- evaluation/
|   |-- methods/
|   |-- models/
|   |-- runners/
|   `-- training/
|-- LICENSE
`-- THIRD_PARTY.md
```

## Citation

For the revised manuscript described here, use the following entry.

```bibtex
@unpublished{hossain2026fairrsfm,
  title  = {{FairRSFM}: A Biome-Aware Benchmark and Debiasing Framework for Remote Sensing Foundation Models},
  author = {Hossain, Md Aminur and Vaghasiya, Omkumar and Dwivedi, Rajeev Ranjan and
            Kurmi, Vinod K. and Singh, Sanjay K. and Banerjee, Biplab},
  year   = {2026},
  note   = {Revised manuscript}
}
```

## Acknowledgements

We thank the teams behind the datasets, ecological maps and pretrained encoders linked above.

This work was supported by a TCS Research Fellowship (TCS RSP Cycle 18) awarded to Rajeev Ranjan Dwivedi for the period 2024–2028.

Project-owned code is MIT-licensed. Bundled components retain their upstream licenses, including SatMAE's CC BY-NC 4.0 license. See [third-party notices](THIRD_PARTY.md). Datasets and pretrained weights retain their respective terms.
