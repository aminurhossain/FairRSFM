"""
SatMAE Model Wrapper for FairRSFM Benchmark
============================================
Provides a unified PyTorch nn.Module for SatMAE (ViT-Base / ViT-Large),
handling input channel adaptation, weight loading, and feature extraction
for downstream classification (EuroSAT, BigEarthNet, So2Sat) and segmentation.
"""

from pathlib import Path
from typing import Optional
import torch
import torch.nn as nn

# Vendored model definitions are package-relative; no global sys.path mutation.
from .upstream.SatMAE import models_vit_group_channels
UPSTREAM_SATMAE_DIR = Path(__file__).resolve().parent / "upstream" / "SatMAE"


class SatMAEUperNetSegmentationClassifier(nn.Module):
    """
    SatMAE Semantic Segmentation Model with Official UPerNet Decoder.
    Extracts multi-stage features from blocks [2, 5, 8, 11] and decodes via UPerNet.
    """
    def __init__(
        self,
        num_classes: int = 10,
        model_type: str = "vit_base_patch16",
        checkpoint_path: Optional[str] = None,
        freeze_backbone: bool = True,
        fpn_dim: int = 512,
        out_indices: Optional[list] = None,
        img_size: int = 224,
        patch_size: Optional[int] = None,
    ):
        super().__init__()
        self.num_classes = num_classes
        self.out_indices = out_indices if out_indices is not None else [2, 5, 8, 11]
        self.freeze_backbone = freeze_backbone
        self.G = 3
        self.channel_groups = ((0, 1, 2, 6), (3, 4, 5, 7), (8, 9))

        pretrained_state = None
        if checkpoint_path:
            if not Path(checkpoint_path).is_file():
                raise FileNotFoundError(checkpoint_path)
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            pretrained_state = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
            kernels = [pretrained_state[f"patch_embed.{i}.proj.weight"] for i in range(self.G)]
            kernel_sizes = {tuple(kernel.shape[-2:]) for kernel in kernels}
            if len(kernel_sizes) != 1:
                raise ValueError(f"Inconsistent SatMAE pretrained patch kernels: {kernel_sizes}")
            pretrained_patch = kernels[0].shape[-1]
            if kernels[0].shape[-2] != pretrained_patch:
                raise ValueError("SatMAE requires square pretrained patch kernels")
            if patch_size is not None and patch_size != pretrained_patch:
                raise ValueError(
                    f"SatMAE checkpoint uses patch_size={pretrained_patch}, requested {patch_size}. "
                    "Refusing to freeze randomly initialized input embeddings."
                )
            patch_size = pretrained_patch
        patch_size = 16 if patch_size is None else int(patch_size)
        if img_size % patch_size:
            raise ValueError("SatMAE image size must be divisible by its pretrained patch size")
        self.patch_size = patch_size
        self.grid_size = img_size // patch_size

        if models_vit_group_channels is None:
            raise ImportError(
                f"SatMAE group channels module not found at {UPSTREAM_SATMAE_DIR}. "
                "Ensure upstream/SatMAE is populated."
            )

        fn = getattr(models_vit_group_channels, model_type)
        self.backbone = fn(
            img_size=img_size,
            patch_size=patch_size,
            in_chans=10,
            channel_groups=self.channel_groups,
            global_pool=False,
        )
        self.embed_dim = self.backbone.embed_dim

        if pretrained_state is not None:
            self.load_pretrained_weights(checkpoint_path, state_dict=pretrained_state)

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()

        from fairrsfm.models.dofa_wrapper import UPerNetHead
        d = self.embed_dim
        self.head = UPerNetHead(
            in_channels=[d, d, d, d],
            fpn_dim=fpn_dim,
            num_classes=num_classes,
            dropout_ratio=0.1,
        )

    def load_pretrained_weights(self, ckpt_path: str, state_dict=None):
        print(f"[SatMAE] Loading pretrained weights from {ckpt_path}...")
        if state_dict is None:
            ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
            state_dict = ckpt.get("model", ckpt.get("state_dict", ckpt))
        state_dict = dict(state_dict)

        model_dict = self.backbone.state_dict()
        # Preserve the pretrained spatial positions when adapting the 96-pixel
        # pretraining grid to the benchmark's 224-pixel inputs. Patch kernels
        # themselves are loaded exactly, never resized or silently discarded.
        pos = state_dict["pos_embed"]
        target_pos = model_dict["pos_embed"]
        if pos.shape != target_pos.shape:
            old_grid = int((pos.shape[1] - 1) ** 0.5)
            if old_grid ** 2 != pos.shape[1] - 1 or pos.shape[-1] != target_pos.shape[-1]:
                raise ValueError(f"Unsupported SatMAE positional embedding shape {tuple(pos.shape)}")
            grid = pos[:, 1:].reshape(1, old_grid, old_grid, pos.shape[-1]).permute(0, 3, 1, 2)
            grid = torch.nn.functional.interpolate(
                grid, size=(self.grid_size, self.grid_size), mode="bicubic", align_corners=False
            )
            state_dict["pos_embed"] = torch.cat(
                [pos[:, :1], grid.flatten(2).transpose(1, 2)], dim=1
            )

        # The MAE checkpoint has no channel component for its CLS position.
        # The downstream architecture defines it as zero; it is not random.
        if "channel_cls_embed" not in state_dict:
            state_dict["channel_cls_embed"] = torch.zeros_like(model_dict["channel_cls_embed"])
        required = {k for k in model_dict if not k.startswith("head.")}
        incompatible = sorted(k for k in required
                              if k not in state_dict or state_dict[k].shape != model_dict[k].shape)
        if incompatible:
            raise ValueError(f"SatMAE pretrained encoder tensors missing or incompatible: {incompatible}")
        filtered_dict = {k: v for k, v in state_dict.items() if k in model_dict and v.shape == model_dict[k].shape}
        missing, unexpected = self.backbone.load_state_dict(filtered_dict, strict=False)
        if set(missing) - {"head.weight", "head.bias"} or unexpected:
            raise ValueError(f"Incomplete SatMAE encoder load: missing={missing}, unexpected={unexpected}")
        print(f"[SatMAE] Loaded all encoder tensors; patch_size={self.patch_size}, grid={self.grid_size}x{self.grid_size}.")

    def forward_intermediates(self, x: torch.Tensor) -> list:
        b, c, h, w = x.shape
        bb = self.backbone

        x_c_embed = []
        for i, group in enumerate(self.channel_groups):
            x_c = x[:, group, :, :]
            x_c_embed.append(bb.patch_embed[i](x_c))

        x_tokens = torch.stack(x_c_embed, dim=1)  # (b, G, L, D)
        _, G_bb, L, D_bb = x_tokens.shape

        channel_embed = bb.channel_embed.unsqueeze(2)
        pos_embed = bb.pos_embed[:, 1:, :].unsqueeze(1)

        channel_embed = channel_embed.expand(-1, -1, pos_embed.shape[2], -1)
        pos_embed = pos_embed.expand(-1, channel_embed.shape[1], -1, -1)
        pos_channel = torch.cat((pos_embed, channel_embed), dim=-1)

        x_tokens = x_tokens + pos_channel
        x_tokens = x_tokens.view(b, -1, D_bb)

        cls_pos_channel = torch.cat((bb.pos_embed[:, :1, :], bb.channel_cls_embed), dim=-1)
        cls_tokens = cls_pos_channel + bb.cls_token.expand(b, -1, -1)
        x_tokens = torch.cat((cls_tokens, x_tokens), dim=1)
        x_tokens = bb.pos_drop(x_tokens)

        features = []
        for i, blk in enumerate(bb.blocks):
            x_tokens = blk(x_tokens)
            if i in self.out_indices:
                patches = x_tokens[:, 1:, :]  # (b, G*L, d)
                patches_grouped = patches.view(b, self.G, self.grid_size * self.grid_size, self.embed_dim).mean(dim=1)
                feat = patches_grouped.permute(0, 2, 1).reshape(b, self.embed_dim, self.grid_size, self.grid_size)
                features.append(feat)
        return features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        if self.freeze_backbone:
            self.backbone.eval()
            with torch.no_grad():
                feats = self.forward_intermediates(x)
        else:
            feats = self.forward_intermediates(x)

        logits = self.head(feats)  # (b, num_classes, 56, 56)
        logits = torch.nn.functional.interpolate(logits, size=(h, w), mode="bilinear", align_corners=False)
        return logits

