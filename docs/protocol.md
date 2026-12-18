# Training and evaluation

## Shared defaults

- Frozen encoders, 224×224 inputs, FP32; batch size 64 for classification and 32 for segmentation.
- AdamW: learning rate 1e-3, weight decay 1e-4; 50 epochs, cosine decay to 1e-6, early-stopping patience 15.
- Defaults: [`configs/benchmark.json`](../configs/benchmark.json). Launch: [`train.sh`](../train.sh).

## Task heads

- **Classification:** MLP with 256 hidden units and GELU.
- **Segmentation:** UPerNet with four feature levels; decoder width 256 for Prithvi/TerraFM and 512 for SatMAE/DOFA. Prithvi uses TerraTorch's implementation.

## Methods

- **ERM:** unweighted task loss.
- **DBR:** inverse-frequency initialization and per-epoch validation feedback; alpha 0.5, EMA beta 0.9, epsilon 1e-4.
- **GroupDRO:** inverse-frequency sampling with replacement; exponentiated weight updates, eta 0.01.
- **BOLP:** training-fitted centroids and rank K−1 projection. For segmentation, only the deepest feature level is transformed.

## Input processing

- **Bands:** Prithvi 6, SatMAE 10, DOFA/TerraFM 12. Normalization follows the dataset and encoder; see the [regional](../src/fairrsfm/runners/regional.py) and [segmentation](../src/fairrsfm/runners/segmentation.py) implementations.
- **Augmentation:** training-only horizontal/vertical flips; bilinear image resizing and nearest-neighbor mask resizing.
- **Unknown biomes:** excluded from training and group metrics, retained in pooled validation/test scores. See [dataset labels](datasets.md#targets-and-biome-labels).

## Metrics and checkpoint selection

- **Task scores:** macro-F1; BigEarthNet F1 at per-class validation thresholds (0.10–0.90, step 0.05); segmentation mIoU over ground-truth-present classes.
- **Diagnostics:** worst-group score, NFR (group range / group mean), ten-bin ECE, J-index disparity (EOdd), and prediction-rate disparity (DPM). Scores are fractions; multiply by 100 for percentages.
- **Primary selection:** best overall validation score → `test_selected.json`. Best worst-group validation score → `test_selected_worst.json`. Test scores do not select checkpoints.
- **Evaluation:** restores BOLP and BigEarthNet thresholds; keep `val_results.json` beside the training run's `checkpoints/` directory.
