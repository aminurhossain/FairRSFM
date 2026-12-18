"""Shared frozen UPerNet adapters and reporting for dense prediction tasks.

Every backbone uses the same objective, final-feature BOLP transform, GT-present
metrics and validation selections. Backbone-specific code only extracts features.
"""
from __future__ import annotations

from collections import defaultdict
from contextlib import nullcontext
from itertools import islice
from pathlib import Path
from typing import Optional

import lightning as L
import torch
from torch import nn
from torch.nn import functional as F
from lightning.pytorch.callbacks import Callback

from fairrsfm.methods.bolp import BOLPProjector, fit_bolp_layers
from fairrsfm.training.protocol import MethodTrainingMixin, forward_with_sample_ids
from fairrsfm.training.reporting import evaluating, report_epoch


def freeze_encoders(model):
    for name, child in model.named_modules():
        if name.split(".")[-1] in {"encoder", "backbone", "feature_extractor"}:
            child.requires_grad_(False)
            child.eval()


def extract_segmentation_features(model, model_name, images, product_levels=None):
    """Extract the same ordered feature pyramid consumed by the model's decoder."""
    freeze_encoders(model)
    if model_name == "terrafm":
        return list(model.feature_extractor.extract_features(images, product_levels=product_levels))
    if model_name == "dofa":
        return list(model.encoder.forward_intermediates(images, model.wavelengths, out_indices=model.out_indices))
    if model_name == "satmae":
        return list(model.forward_intermediates(images))
    if model_name == "prithvi":
        return list(model.model.encoder(images))
    raise ValueError(f"Unsupported segmentation backbone: {model_name}")


def forward_with_spatial_projector(model, model_name, images, projector, biome_ids=None, product_levels=None):
    """Apply a fitted final-layer transform before the existing UPerNet decoder."""
    freeze_encoders(model)
    if model_name == "prithvi":
        def hook(_module, _args, output):
            if isinstance(output, (tuple, list)):
                values = list(output)
                values[-1] = projector(values[-1], biome_ids)
                return tuple(values) if isinstance(output, tuple) else values
            return projector(output, biome_ids)
        handle = model.model.encoder.register_forward_hook(hook)
        try:
            result = model(images)
            return result.output if hasattr(result, "output") else result
        finally:
            handle.remove()
    features = extract_segmentation_features(model, model_name, images, product_levels)
    features[-1] = projector(features[-1], biome_ids)
    head = getattr(model, "upernet_head", getattr(model, "head", None))
    if head is None:
        raise ValueError(f"No UPerNet decoder found on {model_name}")
    logits = head(features)
    return F.interpolate(logits, size=images.shape[-2:], mode="bilinear", align_corners=False)


def fit_segmentation_bolp(model, model_name, dataloader, lookup, device,
                          product_level_lookup=None, max_batches=None):
    """Fit only training features, retaining per-sample sensor-level metadata."""
    current = {"levels": None}
    def batches():
        source = dataloader if max_batches is None else islice(dataloader, max_batches)
        for batch in source:
            current["levels"] = ([product_level_lookup(str(sid)) for sid in batch["filename"]]
                                 if product_level_lookup else None)
            yield batch
    fitted = fit_bolp_layers(
        lambda images: extract_segmentation_features(model, model_name, images, current["levels"]),
        batches(), lookup, device, all_layers=False,
    )
    return fitted.layers[0]


def restore_bolp_projector(state_dict, prefix="projector."):
    """Reconstruct the saved transform without re-fitting on any dataset."""
    metadata = state_dict.get(prefix + "_extra_state")
    if not isinstance(metadata, dict):
        raise ValueError(f"Checkpoint is missing BOLP group/rank metadata at {prefix}")
    table = state_dict[prefix + "mu_table"]
    centroids = {group: table[index].clone() for group, index in metadata["biome_index"].items()}
    projector = BOLPProjector(
        centroids, state_dict[prefix + "mu0"].clone(), state_dict[prefix + "Pk"].clone(),
        metadata["k"], metadata["skip_residualization"],
    )
    projector.load_state_dict({k[len(prefix):]: v for k, v in state_dict.items() if k.startswith(prefix)}, strict=True)
    return projector


class FrozenSegmentationModule(MethodTrainingMixin, L.LightningModule):
    """One train/evaluation adapter, with complete reproducible checkpoint state."""
    def __init__(self, model: nn.Module, model_name: str, task: str, num_classes: int,
                 lr=1e-3, weight_decay=1e-4, max_epochs=50,
                 projector: Optional[BOLPProjector] = None, product_level_lookup=None, eta_min=1e-6):
        super().__init__()
        self.save_hyperparameters(ignore=["model", "projector", "product_level_lookup"])
        self.model = model
        self.model_name, self.task, self.num_classes = model_name.lower(), task, num_classes
        self.projector = projector
        self.product_level_lookup = product_level_lookup
        freeze_encoders(self.model)

    def forward(self, images, sample_ids=None):
        freeze_encoders(self.model)
        if self.product_level_lookup is not None and sample_ids is None:
            raise ValueError("Per-tile Sentinel-2 processing levels require sample_ids for every forward")
        levels = ([self.product_level_lookup(str(sid)) for sid in sample_ids]
                  if self.product_level_lookup is not None and sample_ids is not None else None)
        if self.projector is not None:
            lookup = getattr(self, "_protocol_lookup", None)
            groups = ([lookup(str(sid)) or "Unknown" for sid in sample_ids]
                      if lookup is not None and sample_ids is not None
                      else getattr(self.projector, "_sample_biomes", None))
            return forward_with_spatial_projector(self.model, self.model_name, images, self.projector, groups, levels)
        result = (self.model(images, product_levels=levels) if self.model_name == "terrafm"
                  else self.model(images))
        return result.output if hasattr(result, "output") else result

    def configure_optimizers(self):
        parameters = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.AdamW(parameters, lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=self.hparams.max_epochs, eta_min=self.hparams.eta_min)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}


class SegmentationBiomeLogger(Callback):
    """Canonical per-epoch validation/test metrics for every segmentation dataset."""
    def __init__(self, biome_map, num_classes, class_names, task, output_dir,
                 test_loader=None, limit_test_batches=None):
        super().__init__()
        self.biome_map, self.num_classes = biome_map, num_classes
        self.class_names, self.task = class_names, task
        self.output_dir, self.test_loader = Path(output_dir), test_loader
        self.limit_test_batches = limit_test_batches
        self.val_history, self.test_history = [], []
        self._val_data = None

    def _lookup(self, sid):
        return self.biome_map.get(str(sid), "Unknown")

    def _compute_and_log(self, data_dict, epoch, tb, tb_prefix, label, pl_module=None, persist=True):
        return report_epoch(self, data_dict, epoch, tb, tb_prefix, label, pl_module=pl_module,
                              task=self.task, ignore_index=-1, persist=persist)

    @staticmethod
    def _empty():
        return defaultdict(lambda: {"true": [], "pred": [], "probs_max": [], "sample_ids": []})

    def _accumulate(self, destination, logits, labels, sample_ids):
        probabilities = logits.detach().float().softmax(dim=1)
        confidence, predictions = probabilities.max(dim=1)
        labels = labels.detach().cpu().numpy()
        predictions, confidence = predictions.cpu().numpy(), confidence.cpu().numpy()
        for sid, truth, prediction, prob in zip(sample_ids, labels, predictions, confidence):
            row = destination[self._lookup(sid)]
            row["true"].append(truth.ravel())
            row["pred"].append(prediction.ravel())
            row["probs_max"].append(prob.ravel())
            row["sample_ids"].append(str(sid))

    def on_validation_epoch_start(self, trainer, pl_module):
        self._val_data = self._empty()

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if dataloader_idx == 0 and outputs is not None:
            self._accumulate(self._val_data, outputs["logits"], outputs["y"], outputs["sample_ids"])

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking or not self._val_data:
            return
        tb = pl_module.logger.experiment if pl_module.logger else None
        self._compute_and_log(self._val_data, trainer.current_epoch, tb, "val", "val", pl_module=pl_module)
        self._val_data = None
        if self.test_loader is not None:
            self._run_test_evaluation(trainer, pl_module, trainer.current_epoch, tb)

    def _run_test_evaluation(self, trainer, pl_module, epoch, tb=None, persist=True):
        data = self._empty()
        device = next(pl_module.parameters()).device
        source = self.test_loader if self.limit_test_batches is None else islice(self.test_loader, self.limit_test_batches)
        plugin = getattr(trainer, "precision_plugin", None)
        precision_context = plugin.forward_context() if plugin is not None else nullcontext()
        with evaluating(pl_module), precision_context:
            for batch in source:
                images = batch["image"].to(device, non_blocking=True)
                ids = list(map(str, batch["filename"]))
                logits = forward_with_sample_ids(pl_module, images, ids)
                self._accumulate(data, logits, batch["mask"], ids)
        return self._compute_and_log(data, epoch, tb, "test", "test", persist=persist)
