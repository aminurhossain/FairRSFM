"""Shared frozen classification optimization and validation/test reporting."""
from collections import defaultdict
from contextlib import nullcontext
from itertools import islice
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import Callback

from fairrsfm.training.protocol import MethodTrainingMixin, forward_with_sample_ids, lookup_biome
from fairrsfm.training.reporting import evaluating, report_epoch


class FrozenClassificationModule(MethodTrainingMixin, L.LightningModule):
    def __init__(self, model, lr, weight_decay, max_epochs, eta_min=1e-6, projector=None):
        super().__init__()
        self.save_hyperparameters(ignore=["model", "projector"])
        self.model, self.projector = model, projector

    def forward(self, images, sample_ids=None):
        features = self.model.feature_extractor(images)
        if self.projector is not None:
            lookup = getattr(self, "_protocol_lookup", None)
            groups = ([lookup(str(sid)) or "Unknown" for sid in sample_ids]
                      if lookup is not None and sample_ids is not None else None)
            features = self.projector(features, groups)
        return self.model.head(features)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad],
                                       lr=self.hparams.lr, weight_decay=self.hparams.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.hparams.max_epochs, eta_min=self.hparams.eta_min)
        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "epoch"}}


class ClassificationBiomeLogger(Callback):
    def __init__(self, biome_map, num_classes, task, output_dir, test_loader=None,
                 limit_test_batches=None):
        self.biome_map, self.num_classes, self.task = biome_map, num_classes, task
        self.class_names = [f"class_{i}" for i in range(num_classes)]
        self.output_dir, self.test_loader = Path(output_dir), test_loader
        self.limit_test_batches = limit_test_batches
        self.val_history, self.test_history = [], []
        self._val_data = None
        if task == "bigearthnet":
            self.opt_thresholds, self.threshold_epoch = None, None

    @staticmethod
    def _empty():
        return defaultdict(lambda: {"true": [], "pred": [], "probs": [], "sample_ids": []})

    def _accumulate(self, data, logits, labels, sample_ids):
        logits = logits.detach().float()
        probabilities = (logits.sigmoid() if self.task == "bigearthnet" else logits.softmax(dim=-1)).cpu().numpy()
        labels = labels.detach().cpu().numpy()
        for sid, truth, probability in zip(sample_ids, labels, probabilities):
            row = data[lookup_biome(self.biome_map, sid)]
            row["true"].append(truth.tolist())
            row["probs"].append(probability.tolist())
            if self.task != "bigearthnet":
                row["pred"].append(int(probability.argmax()))
            row["sample_ids"].append(str(sid))

    def _compute_and_log(self, data, epoch, tb, tb_prefix, label, pl_module=None, persist=True):
        return report_epoch(self, data, epoch, tb, tb_prefix, label, pl_module=pl_module,
                              task=self.task, ignore_index=-1, persist=persist)

    def on_validation_epoch_start(self, trainer, pl_module):
        self._val_data = self._empty()

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        if dataloader_idx == 0 and outputs is not None:
            self._accumulate(self._val_data, outputs["logits"], outputs["y"], outputs["sample_ids"])

    def on_validation_epoch_end(self, trainer, pl_module):
        if trainer.sanity_checking or not self._val_data:
            return
        tb = pl_module.logger.experiment if pl_module.logger else None
        self._compute_and_log(self._val_data, trainer.current_epoch, tb, "val", "val", pl_module)
        self._val_data = None
        if self.test_loader is not None:
            self._run_test_evaluation(trainer, pl_module, trainer.current_epoch, tb)

    def _run_test_evaluation(self, trainer, pl_module, epoch, tb=None, persist=True):
        data = self._empty()
        device = next(pl_module.parameters()).device
        source = self.test_loader if self.limit_test_batches is None else islice(self.test_loader, self.limit_test_batches)
        precision = trainer.precision_plugin.forward_context() if trainer is not None else nullcontext()
        with evaluating(pl_module), precision:
            for batch in source:
                ids = list(map(str, batch["filename"]))
                logits = forward_with_sample_ids(pl_module, batch["image"].to(device), ids)
                self._accumulate(data, logits, batch["mask"], ids)
        return self._compute_and_log(data, epoch, tb, "test", "test", persist=persist)
