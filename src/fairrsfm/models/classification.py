"""Frozen pooled encoders with a common, explicitly configured probe head."""
from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from fairrsfm.data.regional import WAVELENGTHS, selected_bands


class PooledEncoder(nn.Module):
    def __init__(self, encoder, model_name, embed_dim):
        super().__init__()
        self.encoder, self.model_name, self.embed_dim = encoder, model_name, embed_dim
        self.encoder.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def forward(self, images):
        self.encoder.eval()
        with torch.no_grad():
            if self.model_name == "prithvi":
                # Prithvi exposes all transformer layers, including CLS tokens.
                return self.encoder(images)[-1][:, 1:].mean(dim=1)
            if self.model_name == "satmae":
                return self.encoder.forward_features(images)
            return self.encoder(images)


class FrozenClassifier(nn.Module):
    def __init__(self, encoder, num_classes, classification_head, hidden_dim=256, dropout=0.):
        super().__init__()
        if classification_head not in {"mlp", "linear"}:
            raise ValueError("classification_head must explicitly be mlp or linear")
        if hidden_dim < 1 or not 0. <= dropout < 1.:
            raise ValueError("Invalid classifier hidden dimension or dropout")
        self.feature_extractor = encoder
        dim = encoder.embed_dim
        self.head = (nn.Sequential(nn.Linear(dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
                                   nn.Linear(hidden_dim, num_classes))
                     if classification_head == "mlp" else nn.Linear(dim, num_classes))
        self.head_protocol = {
            "type": classification_head, "input_dim": dim, "num_classes": num_classes,
            "hidden_dim": hidden_dim if classification_head == "mlp" else None,
            "activation": "GELU" if classification_head == "mlp" else None,
            "dropout": dropout if classification_head == "mlp" else 0.,
            "pooling": "cls" if encoder.model_name == "terrafm" else "patch_mean",
            "encoder_frozen": True,
        }

    def train(self, mode=True):
        super().train(mode)
        self.feature_extractor.eval()
        return self

    def forward(self, images):
        return self.head(self.feature_extractor(images))


def build_classification_model(model_name, num_classes, checkpoint_path, dataset,
                               classification_head, image_size=224, hidden_dim=256, dropout=0.):
    """Use the same strictly loaded encoder implementations as segmentation."""
    if not checkpoint_path or not Path(checkpoint_path).is_file():
        raise FileNotFoundError(f"Supply an existing pretrained checkpoint: {checkpoint_path}")
    if model_name in {"prithvi", "satmae"}:
        from .factory import build_segmentation_model
        model = build_segmentation_model(model_name, num_classes, checkpoint_path,
                                          dataset=dataset, image_size=image_size)
        if model_name == "prithvi":
            encoder = model.model.encoder
        else:
            encoder = model.backbone
            # Reuse the loaded pretrained final LayerNorm for pooled patches.
            # The old linear probe silently created an uninitialized fc_norm.
            encoder.fc_norm = encoder.norm
            del encoder.norm
            encoder.global_pool = True
        dim = encoder.embed_dim
    elif model_name == "dofa":
        if image_size != 224:
            raise ValueError("The preserved DOFA encoder requires image_size=224")
        from .dofa_wrapper import DOFAFeatureExtractor
        encoder = DOFAFeatureExtractor(checkpoint_path=str(checkpoint_path), freeze_backbone=True,
                                       wavelengths=[WAVELENGTHS[b] for b in selected_bands(dataset, model_name)])
        dim = encoder.embed_dim
    elif model_name == "terrafm":
        from .terrafm_wrapper import TerraFMFeatureExtractor
        encoder = TerraFMFeatureExtractor(checkpoint_path=str(checkpoint_path), freeze_backbone=True,
                                           sensor="s2_l1c" if dataset == "eurosat" else "s2_l2a")
        dim = encoder.embed_dim
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return FrozenClassifier(PooledEncoder(encoder, model_name, dim), num_classes,
                             classification_head, hidden_dim, dropout)
