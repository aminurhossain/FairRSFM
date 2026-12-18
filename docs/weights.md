# Pretrained model weights

Download the original pretrained encoder checkpoints separately and set `PRETRAINED_CHECKPOINT` in `train.sh`. All four encoders are frozen; downstream heads are initialized and trained by this release.

| Launcher model | Required architecture | Expected file | Source |
|---|---|---|---|
| `prithvi` | Prithvi-EO-2.0 300M, temporal/location variant; 1024-dimensional tokens; patch 16 | `Prithvi_EO_V2_300M_TL.pt` | [IBM Granite model repository](https://huggingface.co/ibm-granite/granite-geospatial-prithvi) |
| `satmae` | Grouped-channel multispectral ViT-Base; 768-dimensional tokens; patch 8 | `pretrain-vit-base-e199.pth` | [SatMAE official repository](https://github.com/sustainlab-group/SatMAE), [published Base checkpoint](https://zenodo.org/record/7338613/files/pretrain-vit-base-e199.pth) |
| `dofa` | DOFA ViT-Base; 768-dimensional tokens; patch 16 | `dofa_base_patch16_224.pth` (also distributed as `DOFA_ViT_base_e100.pth`) | [DOFA official repository](https://github.com/zhu-xlab/DOFA), [Hugging Face mirror](https://huggingface.co/earth-chris/DOFA) |
| `terrafm` | TerraFM-Base; 768-dimensional tokens; patch 16 | `TerraFM-B.pth` | [MBZUAI model repository](https://huggingface.co/MBZUAI/TerraFM) |

Use the listed variants; loaders check encoder compatibility. Prithvi uses TerraTorch, while the other encoder components are included under their upstream licenses.

<details>
<summary>Checkpoint file identifiers</summary>

These file sizes and SHA-256 digests identify the checkpoints used by this release. Repackaged checkpoint files can have different digests even when their model parameters match.

| File | Bytes | SHA-256 |
|---|---:|---|
| `Prithvi_EO_V2_300M_TL.pt` | 1326660716 | `3629cedfbb350faafcb0dac902ae0d3c927e25ce8d9e0024aa1276ec66956ddb` |
| `pretrain-vit-base-e199.pth` | 1338694433 | `cfce145a0c88ee7f85ab639158d2456319b264d1560185af4f8f021c79d4ed19` |
| `dofa_base_patch16_224.pth` | 447669164 | `4720985e42b918ac0307009eb06121a3435d9bbce6fd95446f84824a538165b1` |
| `TerraFM-B.pth` | 451862010 | `8bdb6a4cfd707a09d79f4790119daa9d76bb316b6ea756c6eb305f99d1797a06` |

Use `sha256sum /path/to/checkpoint` to compare.

</details>

Standalone evaluation needs both pretrained weights and the trained FairRSFM checkpoint. Keep the run configuration, validation history, and checkpoints together.

See [input processing and training settings](protocol.md) before running. TerraFM preprocessing uses the selected sensor's pretraining statistics once, following the [official model instructions](https://huggingface.co/MBZUAI/TerraFM#input-preprocessing); MMEarth's per-tile L1C/L2A metadata controls the stem and statistics. SA-Crop retains the stored benchmark radiometry.
