"""
TerraFM Model Wrapper for FairRSFM Benchmark
=============================================
Provides a unified PyTorch nn.Module for TerraFM (MBZUAI Oryx ViT-Base / ViT-Large),
handling input channel adaptation, weight loading, and feature extraction
for downstream classification (EuroSAT, BigEarthNet, So2Sat) and dense
semantic segmentation (m-SA-Crop-Type, MMEarth-20k, CloudSEN12).

References:
- TerraFM: A Scalable Foundation Model for Unified Multisensor Earth Observation (ICLR 2026, arXiv:2506.06281)
- MBZUAI Oryx: https://github.com/mbzuai-oryx/TerraFM
"""

import os
from pathlib import Path
from typing import List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .upstream.terrafm.terrafm import terrafm_base, terrafm_large, normalize, S2_BANDS, STATS
UPSTREAM_TERRAFM_DIR = Path(__file__).resolve().parent / "upstream" / "terrafm"

from fairrsfm.models.dofa_wrapper import UPerNetHead


class TerraFMFeatureExtractor(nn.Module):
    """
    TerraFM Backbone Feature Extractor.
    Extracts high-level feature representations and multi-scale feature maps
    using pre-trained TerraFM weights.
    """
    def __init__(
        self,
        model_size: str = "base",
        checkpoint_path: Optional[str] = None,
        freeze_backbone: bool = True,
        sensor: str = "s2_l2a",
        is_l2a: Optional[bool] = None,
        out_indices: List[int] = [3, 5, 7, 11],
    ):
        super().__init__()
        if terrafm_base is None:
            raise ImportError(
                f"TerraFM module not found at {UPSTREAM_TERRAFM_DIR}. "
                "Ensure upstream/terrafm is populated."
            )

        self.model_size = model_size.lower()
        if sensor not in ("s2_l1c", "s2_l2a", "s1"):
            raise ValueError(f"Unsupported TerraFM sensor {sensor!r}")
        expected_l2a = sensor == "s2_l2a"
        if is_l2a is not None and (not isinstance(is_l2a, bool) or is_l2a != expected_l2a):
            raise ValueError(f"sensor={sensor!r} requires is_l2a={expected_l2a}")
        self.sensor = sensor
        self.is_l2a = expected_l2a
        self.out_indices = out_indices
        self.freeze_backbone = freeze_backbone

        if self.model_size == "large":
            self.backbone = terrafm_large()
            self.embed_dim = 1024
        else:
            self.backbone = terrafm_base()
            self.embed_dim = 768

        # Load weights if checkpoint is provided
        if checkpoint_path and os.path.exists(checkpoint_path):
            self.load_pretrained_weights(checkpoint_path)
        elif checkpoint_path:
            print(f"[TerraFM] Warning: Checkpoint path '{checkpoint_path}' does not exist.")

        # Freeze backbone parameters if requested
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()

    def load_pretrained_weights(self, checkpoint_path: str):
        print(f"[TerraFM] Loading pretrained weights from: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        state_dict = ckpt["model"] if "model" in ckpt else ckpt
        msg = self.backbone.load_state_dict(state_dict, strict=False)
        if msg.missing_keys:
            raise ValueError(f"TerraFM checkpoint lacks encoder tensors: {msg.missing_keys}")
        print(f"[TerraFM] Weights loaded successfully: {msg}")

    def _prepare_input(self, x: Tensor, sensor: Optional[str] = None) -> Tensor:
        """Normalize raw DN in canonical S2_BANDS order (or explicit S1 dB)."""
        sensor = self.sensor if sensor is None else sensor
        channels = 2 if sensor == "s1" else 12
        if x.ndim != 4 or x.shape[1] != channels:
            raise ValueError(
                f"TerraFM {sensor} expects [B, {channels}, H, W], got {tuple(x.shape)}; "
                "provide the explicit pretrained band order without padding or truncation."
            )
        if not x.is_floating_point():
            raise ValueError("TerraFM inputs must be floating-point raw DN (S2) or dB (S1).")
        return normalize(x, sensor)

    def _extract(self, x: Tensor, product_levels: Optional[Sequence[str]], spatial: bool):
        if self.freeze_backbone:
            self.backbone.eval()

        def extract(images: Tensor, sensor: str):
            normalized = self._prepare_input(images, sensor)
            if spatial:
                return self.backbone.extract_feature(
                    normalized, out_indices=self.out_indices, is_l2a=sensor == "s2_l2a"
                )
            return self.backbone(normalized, is_l2a=sensor == "s2_l2a")

        # Omitted metadata intentionally retains the configured product level,
        # with L2A as the optical default for datasets using that product.
        if product_levels is None:
            return extract(x, self.sensor)
        if self.sensor == "s1":
            raise ValueError("product_levels applies only to Sentinel-2 inputs.")
        if isinstance(product_levels, (str, bytes)):
            raise ValueError("product_levels must contain one 'l1c'/'l2a' value per image.")
        levels = list(product_levels)
        if x.ndim != 4 or len(levels) != x.shape[0] or not levels:
            raise ValueError("product_levels must contain one 'l1c'/'l2a' value per image.")
        if any(level not in ("l1c", "l2a") for level in levels):
            raise ValueError(f"Unknown Sentinel-2 product level in {levels!r}; expected 'l1c'/'l2a'.")

        indices, features = [], []
        for level in ("l1c", "l2a"):
            positions = [i for i, value in enumerate(levels) if value == level]
            if positions:
                index = torch.tensor(positions, dtype=torch.long, device=x.device)
                indices.append(index)
                features.append(extract(x.index_select(0, index), f"s2_{level}"))
        # Concatenate rather than assigning into a fresh tensor so gradients
        # remain connected when the wrapper is used with an unfrozen encoder.
        restore_order = torch.argsort(torch.cat(indices))
        if spatial:
            return [
                torch.cat([group[layer] for group in features], dim=0).index_select(0, restore_order)
                for layer in range(len(features[0]))
            ]
        return torch.cat(features, dim=0).index_select(0, restore_order)

    def forward(self, x: Tensor, product_levels: Optional[Sequence[str]] = None) -> Tensor:
        """Extract CLS embeddings, routing mixed L1C/L2A batches to their stems."""
        return self._extract(x, product_levels, spatial=False)

    def extract_features(self, x: Tensor, product_levels: Optional[Sequence[str]] = None) -> List[Tensor]:
        """Extract four spatial feature maps in the original image batch order."""
        return self._extract(x, product_levels, spatial=True)


class TerraFMClassificationClassifier(nn.Module):
    """
    Standard Linear Probe classifier for TerraFM on frozen representations.
    """
    def __init__(
        self,
        num_classes: int,
        model_size: str = "base",
        checkpoint_path: Optional[str] = None,
        freeze_backbone: bool = True,
        dropout: float = 0.0,
        sensor: str = "s2_l2a",
        is_l2a: Optional[bool] = None,
    ):
        super().__init__()
        self.feature_extractor = TerraFMFeatureExtractor(
            model_size=model_size,
            checkpoint_path=checkpoint_path,
            freeze_backbone=freeze_backbone,
            sensor=sensor,
            is_l2a=is_l2a,
        )
        embed_dim = self.feature_extractor.embed_dim
        layers = []
        if dropout > 0.0:
            layers.append(nn.Dropout(p=dropout))
        layers.append(nn.Linear(embed_dim, num_classes))
        self.head = nn.Sequential(*layers)

    def forward(self, x: Tensor, product_levels: Optional[Sequence[str]] = None) -> Tensor:
        cls_feat = self.feature_extractor(x, product_levels=product_levels)
        return self.head(cls_feat)


class TerraFMUPerNetSegmentationClassifier(nn.Module):
    """
    Standard UPerNet semantic segmentation model for TerraFM on frozen representations.
    """
    def __init__(
        self,
        num_classes: int,
        model_size: str = "base",
        checkpoint_path: Optional[str] = None,
        freeze_backbone: bool = True,
        fpn_dim: int = 256,
        sensor: str = "s2_l2a",
        is_l2a: Optional[bool] = None,
    ):
        super().__init__()
        self.feature_extractor = TerraFMFeatureExtractor(
            model_size=model_size,
            checkpoint_path=checkpoint_path,
            freeze_backbone=freeze_backbone,
            sensor=sensor,
            is_l2a=is_l2a,
        )
        embed_dim = self.feature_extractor.embed_dim
        self.upernet_head = UPerNetHead(
            in_channels=[embed_dim, embed_dim, embed_dim, embed_dim],
            fpn_dim=fpn_dim,
            num_classes=num_classes,
        )

    def forward(self, x: Tensor, product_levels: Optional[Sequence[str]] = None) -> Tensor:
        H, W = x.shape[2], x.shape[3]
        feats = self.feature_extractor.extract_features(x, product_levels=product_levels)
        logits = self.upernet_head(feats)
        if logits.shape[2:] != (H, W):
            logits = F.interpolate(logits, size=(H, W), mode="bilinear", align_corners=False)
        return logits
