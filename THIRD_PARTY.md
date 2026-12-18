# Third-party code and assets

This release includes project wrappers plus the minimal upstream model code needed to load the specified pretrained encoders. Upstream licenses apply to those components separately from project-owned code.

| Component | Source | License / included notice |
|---|---|---|
| SatMAE model definitions and positional embeddings | https://github.com/sustainlab-group/SatMAE | CC BY-NC 4.0; `src/fairrsfm/models/upstream/SatMAE/LICENSE` |
| TerraFM architecture | https://huggingface.co/MBZUAI/TerraFM | MIT; `src/fairrsfm/models/upstream/terrafm/LICENSE` |
| DINO portions referenced by TerraFM | https://github.com/facebookresearch/dino | Apache 2.0; `src/fairrsfm/models/upstream/terrafm/LICENSE.DINO` |
| DOFA implementation adapted by the wrapper | https://github.com/zhu-xlab/DOFA | MIT; `src/fairrsfm/models/LICENSE.DOFA` |
| Prithvi implementation | https://github.com/IBM/terratorch | Installed dependency; retain its upstream attribution and terms |

In particular, SatMAE's noncommercial license remains applicable to its bundled code. Do not describe every bundled file as MIT-licensed. Downloaded pretrained weights and datasets retain their own upstream licenses. No model weights or raw imagery are redistributed here.

Project adaptations change import paths, explicit checkpoint loading, configuration and orchestration, with corrected dataset/group adapters documented in the release. Preserve the upstream copyright notices when redistributing these files.
