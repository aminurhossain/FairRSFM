# Mitigation methods

[Training settings](protocol.md) · [Metric definitions](metric-definitions.md)

All methods freeze the pretrained encoder and train only the task head on the same known-biome training subset. The head is an MLP for classification and UPerNet for segmentation.

The per-image loss is cross-entropy for EuroSAT, binary cross-entropy averaged over labels for BigEarthNet, and cross-entropy averaged over valid pixels within each segmentation patch. Patches with no valid pixels do not contribute to the loss. Unknown-biome images remain in pooled validation/test evaluation but not group summaries.

## ERM

ERM minimizes the unweighted mean per-image task loss. It uses ordinary shuffled training samples.

## Dynamic Biome Reweighting (DBR)

DBR initializes group weights from inverse training frequency and updates them once per epoch using per-group validation scores. Let `p_g = n_g/N` and let `M_g` be validation macro-F1 or mIoU, as appropriate for the task. Scores are fractions.

$$
w_g^{(0)}=\frac{1/p_g}{\operatorname{mean}_{g'}(1/p_{g'})}.
$$

Smooth each observed group's validation score, initializing its EMA with its first score:

$$
\widehat M_g^{(t)}=\beta\widehat M_g^{(t-1)}+(1-\beta)M_g^{(t)}.
$$

Let `M_bar` be the mean EMA over known training groups observed in the current validation epoch. Update the weights by

$$
\widetilde w_g^{(t+1)}=
\max\left(10^{-8},\;w_g^{(t)}
\left[1+\alpha\frac{\widehat{\bar M}^{(t)}-\widehat M_g^{(t)}}{\widehat{\bar M}^{(t)}+\epsilon}\right]\right),
\qquad
w_g^{(t+1)}=\frac{\widetilde w_g^{(t+1)}}{\operatorname{mean}_{g'}\widetilde w_{g'}^{(t+1)}}.
$$

Defaults are `alpha=0.5`, `beta=0.9`, and `epsilon=1e-4`. A group missing from the current validation epoch keeps its EMA and receives a multiplier of one before normalization. Training averages the group-weighted per-image losses. Checkpoints retain the weights, EMA scores and update epoch. Neither training loss nor test scores update DBR weights.

Implementation: [`methods/dbr.py`](../src/fairrsfm/methods/dbr.py).

## Biome-Orthogonal Linear Probing (BOLP)

From training embeddings, compute each group centroid `mu_g` and the unweighted mean of group centroids `mu_0`. Form

$$
B=[\mu_1-\mu_0,\ldots,\mu_K-\mu_0]=U\Sigma V^\top,
\qquad P_k=I-U_kU_k^\top.
$$

The default rank is `k=min(K-1,d)`, where `d` is the feature dimension. For a sample with a known group, apply

$$
\widehat z_i=P_k(z_i-\mu_{g_i}+\mu_0).
$$

For classification, BOLP transforms the pooled embedding. For segmentation, fit centroids from image-level spatial averages of the deepest encoder feature, giving each image equal weight within its group. Apply the transform at every position of that feature map; the other three UPerNet inputs pass through unchanged.

Centroids and the projector are fixed after fitting and saved in checkpoints. If a sample's group is unavailable, apply `P_k z_i`. At the default full centroid-difference rank, this equals the group-conditioned transform up to numerical precision because `P_k(mu_g-mu_0)=0`.

Implementation: [`methods/bolp.py`](../src/fairrsfm/methods/bolp.py).

## GroupDRO

GroupDRO samples training images with weight `1/n_g`, with replacement, for `N` draws per epoch. Initialize adversarial group probabilities uniformly. For each batch, calculate mean losses `L_g` for the training groups, using zero for groups absent from that batch, then update

$$
q'_g=q_g\exp(\eta L_g),\qquad q_g=\frac{q'_g}{\sum_{g'}q'_{g'}},
\qquad\mathcal L=\sum_g q_g L_g.
$$

The default step size is `eta=0.01`, with no generalization adjustment or loss normalization. Use the updated probabilities for the batch objective. Group probabilities are checkpointed and remain fixed during validation and test evaluation.

Implementation: [`methods/group_dro.py`](../src/fairrsfm/methods/group_dro.py), following the [official GroupDRO implementation](https://github.com/kohpangwei/group_DRO/blob/master/loss.py).

## Shared training and evaluation

[`training/protocol.py`](../src/fairrsfm/training/protocol.py) applies the common task losses and method objectives across all models and datasets. Best overall validation performance selects the primary checkpoint; the best worst-group validation checkpoint is also saved. Test scores do not select checkpoints. See [training and evaluation](protocol.md) for defaults and output files.
