# Metric definitions

Implementation: [`evaluation/metrics.py`](../src/fairrsfm/evaluation/metrics.py) and [`training/reporting.py`](../src/fairrsfm/training/reporting.py).

Evaluation JSON files contain one run's scores as fractions; multiply by 100 for percentages. NFR can exceed one. Undefined metrics are stored as `null`. Compute each metric separately for each seed before aggregating runs.

## Observation units and class support

Classification uses images; segmentation pools valid pixels over patches. Each patch has one biome label. Overall scores pool all retained validation/test observations; group scores exclude unknown-biome samples. Ignore-index pixels are removed before any segmentation metric is computed. See [dataset targets](datasets.md#targets-and-biome-labels) for label handling.

Let `C_g` be the classes present in group `g`'s ground truth. Group macro-F1 and mIoU average over `C_g`; an absent class is excluded. Overall scores use classes present in the pooled ground truth. The pooled score is not an average of group scores and need not lie between them. Group support and confusion-count diagnostics are included in the reports.

## Task scores

| Metric | Definition |
|---|---|
| Class F1 | `2 TP / (2 TP + FP + FN)` |
| Class IoU | `TP / (TP + FP + FN)` |
| Macro-F1 | Mean class F1 over ground-truth-present classes |
| mIoU | Mean class IoU over ground-truth-present classes |
| Accuracy | Fraction of correct image or valid-pixel predictions |
| Micro-F1 | `2 sum(TP) / (2 sum(TP) + sum(FP) + sum(FN))` |

EuroSAT uses softmax argmax predictions. BigEarthNet uses sigmoid probabilities with per-label thresholds selected to maximize validation F1 on the grid `0.10, 0.15, ..., 0.90`. The selected checkpoint's threshold vector is applied unchanged to test data. Keep `val_results.json` beside the training run's `checkpoints/` directory for standalone evaluation. Segmentation uses softmax argmax predictions at each valid pixel.

## Group robustness

For active known groups, let `M_g` be the primary task score and `K` the number of finite group scores.

| Metric | Definition |
|---|---|
| Worst / best group | Minimum / maximum `M_g` |
| Group mean | Unweighted mean of `M_g` |
| PER | Worst / best, when best is positive |
| NFR | `(best - worst) / group_mean`, when group mean is positive |
| Group standard deviation | `sqrt(sum_g (M_g - group_mean)^2 / (K-1))` for `K>1`; zero for one group |
| Gini | `sum_i (2i-K-1) M_(i) / (K sum_i M_(i))`, for sorted nonnegative scores with positive sum |

Within-run group standard deviation describes variation across groups, not across training seeds. For a multi-seed worst-group result, take the minimum independently for each run before averaging those minima.

## Calibration

ECE uses ten equal-width bins over `[0,1]`, including both endpoints exactly once:

`ECE = sum_b (n_b/N) * abs(mean outcome_b - mean confidence_b)`.

- **EuroSAT:** confidence is the maximum softmax probability; outcome is prediction correctness.
- **BigEarthNet:** bin each label's sigmoid probability against its binary target, then average label-wise ECE over ground-truth-present labels.
- **Segmentation:** confidence is the maximum softmax probability per valid pixel; outcome is pixel correctness.

ECE disparity is the maximum minus minimum group ECE over groups with defined values.

## Ecological group disparities

For class `c` in group `g`, compute one-vs-rest `TPR=TP/(TP+FN)`, `FPR=FP/(FP+TN)` and `J=TPR-FPR`.

`EOdd = max_{g != h} mean_c abs(J_(g,c) - J_(h,c))`.

The class mean for a pair uses classes present in both groups with finite TPR and FPR. Pairs without eligible classes are skipped. EOdd measures **Youden J-index disparity**; matching J does not imply matching TPR and FPR separately.

Let `PPR_(g,c)` be the fraction of observations predicted as class `c` (or positive for label `c` in BigEarthNet).

`DPM = max_{g != h} mean_{c=1..C} abs(PPR_(g,c) - PPR_(h,c))`.

DPM averages over all task classes and also reflects ecological differences in class prevalence. For segmentation, rates pool valid pixels within each group. The final maximum over group pairs does not weight pairs by group size.
