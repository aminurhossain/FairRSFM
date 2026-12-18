"""Unified train/evaluate entry point for EuroSAT, BigEarthNet and SA Crop."""
from __future__ import annotations

from pathlib import Path
from itertools import islice
from contextlib import nullcontext

import lightning as L
import torch
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.plugins.environments import LightningEnvironment
from torch.utils.data import DataLoader

from fairrsfm.data.regional import TASKS, build_regional_datasets
from fairrsfm.methods.bolp import fit_bolp_layers
from fairrsfm.models.classification import build_classification_model
from fairrsfm.models.factory import build_segmentation_model
from fairrsfm.training.classification import ClassificationBiomeLogger, FrozenClassificationModule
from fairrsfm.training.protocol import configure_numerics, configure_training_protocol, known_training_dataset, lookup_biome, training_loader
from fairrsfm.training.reporting import finalize_selected, record_config, restore_validation_thresholds, write_json
from fairrsfm.training.run_safety import prepare_training_output, smoke_group_subset
from fairrsfm.training.segmentation import (FrozenSegmentationModule, SegmentationBiomeLogger,
                                            fit_segmentation_bolp, restore_bolp_projector)


class RegionalCheckpointProtocol:
    """Fail closed when loading a head with incompatible channels or scaling."""
    def on_save_checkpoint(self, checkpoint):
        checkpoint["regional_input_protocol"] = self.input_protocol
        checkpoint["classification_head_protocol"] = getattr(self.model, "head_protocol", None)
        super().on_save_checkpoint(checkpoint)

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get("regional_input_protocol") != self.input_protocol:
            raise ValueError("Checkpoint uses a different regional physical-band/normalization/split protocol")
        if checkpoint.get("classification_head_protocol") != getattr(self.model, "head_protocol", None):
            raise ValueError("Checkpoint classification head differs from the configured architecture")
        super().on_load_checkpoint(checkpoint)


class RegionalClassificationModule(RegionalCheckpointProtocol, FrozenClassificationModule):
    pass


class RegionalSegmentationModule(RegionalCheckpointProtocol, FrozenSegmentationModule):
    pass


def run(args):
    """Execute a resolved CLI/config Namespace; all data/checkpoint paths are explicit."""
    if args.dataset not in TASKS:
        raise ValueError(f"Not a regional dataset: {args.dataset}")
    if getattr(args, "group_scheme", "macro6") != "macro6":
        raise ValueError("The regional benchmark uses the macro6 grouping")
    if args.mode not in {"train", "eval"}:
        raise ValueError("mode must be train or eval")
    if args.mode == "eval" and not getattr(args, "eval_checkpoint", None):
        raise ValueError("Standalone evaluation requires an explicit eval_checkpoint")
    L.seed_everything(args.seed, workers=True)
    args.numerical_policy = configure_numerics()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable; choose device=cpu explicitly")
    out_dir = Path(args.output_dir)
    if args.mode == "train":
        prepare_training_output(out_dir)
    else:
        if (out_dir / "test_evaluated.json").exists():
            raise FileExistsError(f"Evaluation report already exists: {out_dir / 'test_evaluated.json'}")
        out_dir.mkdir(parents=True, exist_ok=True)

    datasets, biome_map, input_protocol = build_regional_datasets(
        args.data_root, args.dataset, args.model, args.biome_map, args.image_size)
    lookup = lambda sid: lookup_biome(biome_map, sid)
    smoke = getattr(args, "smoke_samples_per_group", None)
    if smoke is not None:
        if args.epochs > 2 and args.mode == "train":
            raise ValueError("Smoke subsets require epochs <= 2")
        args.smoke_only = True
        datasets = {name: smoke_group_subset(ds, lookup, smoke) for name, ds in datasets.items()}
    datasets["train"], groups = known_training_dataset(datasets["train"], lookup)
    segmentation = args.dataset == "sa_crop"
    if args.mode == "train" and segmentation and (args.batch_size < 2 or len(datasets["train"]) < args.batch_size):
        raise ValueError("SA Crop UPerNet needs batch_size >= 2 and at least one complete training batch")
    workers = getattr(args, "workers", getattr(args, "num_workers", 0))
    loader_args = {"batch_size": args.batch_size, "num_workers": workers,
                   "pin_memory": device.type == "cuda"}
    train_loader = training_loader(datasets["train"], method=args.method, groups=groups,
                                    shuffle=True, drop_last=segmentation, **loader_args)
    val_loader = DataLoader(datasets["val"], shuffle=False, **loader_args)
    test_loader = DataLoader(datasets["test"], shuffle=False, **loader_args)
    num_classes = TASKS[args.dataset][2]
    if segmentation:
        model = build_segmentation_model(args.model, num_classes, args.checkpoint,
                                          dataset=args.dataset, image_size=args.image_size)
    else:
        model = build_classification_model(args.model, num_classes, args.checkpoint, args.dataset,
                                            args.classification_head, image_size=args.image_size,
                                            hidden_dim=getattr(args, "head_hidden_dim", 256),
                                            dropout=getattr(args, "head_dropout", 0.))
    saved = None
    if args.mode == "eval":
        saved = torch.load(args.eval_checkpoint, map_location="cpu", weights_only=False)
        if not isinstance(saved, dict) or "state_dict" not in saved or "epoch" not in saved:
            raise ValueError("eval_checkpoint must be a complete trained Lightning checkpoint")
    projector = None
    if args.method == "bolp":
        if saved is not None:
            projector = restore_bolp_projector(saved["state_dict"])
        else:
            fit_ds, _ = known_training_dataset(datasets["fit"], lookup)
            fit_loader = DataLoader(fit_ds, shuffle=False, **loader_args)
            model.to(device).eval()
            fit_limit = getattr(args, "bolp_fit_batches", None)
            if fit_limit is not None and fit_limit < 1:
                raise ValueError("bolp_fit_batches must be positive")
            if segmentation:
                projector = fit_segmentation_bolp(model, args.model, fit_loader, lookup, device,
                                                   max_batches=fit_limit)
            else:
                batches = fit_loader if fit_limit is None else islice(fit_loader, fit_limit)
                projector = fit_bolp_layers(model.feature_extractor, batches, lookup, device).layers[0]
    module_kwargs = {"model": model, "lr": args.lr, "weight_decay": args.weight_decay,
                     "max_epochs": args.epochs, "eta_min": args.eta_min, "projector": projector}
    if segmentation:
        module = RegionalSegmentationModule(model_name=args.model, task=args.dataset,
                                              num_classes=num_classes, **module_kwargs)
        reporter = SegmentationBiomeLogger(biome_map, num_classes,
            [f"class_{i}" for i in range(num_classes)], args.dataset, out_dir, test_loader,
            limit_test_batches=getattr(args, "limit_test_batches", None))
    else:
        module = RegionalClassificationModule(**module_kwargs)
        reporter = ClassificationBiomeLogger(biome_map, num_classes, args.dataset, out_dir,
            test_loader, limit_test_batches=getattr(args, "limit_test_batches", None))
    module.input_protocol = input_protocol
    configure_training_protocol(module, args.method, args.dataset, groups, args, lookup=lookup)
    args.input_protocol = input_protocol
    args.head_protocol = getattr(model, "head_protocol", {"type": "UPerNet"})
    module.to(device)
    if args.mode == "eval":
        module.on_load_checkpoint(saved)
        module.load_state_dict(saved["state_dict"], strict=True)
        epoch = int(saved["epoch"])
        if args.dataset == "bigearthnet":
            restore_validation_thresholds(reporter, args.eval_checkpoint, epoch)
        amp_dtype = {"16-mixed": torch.float16, "bf16-mixed": torch.bfloat16}.get(args.precision)
        precision = (torch.autocast(device_type=device.type, dtype=amp_dtype)
                     if amp_dtype is not None else nullcontext())
        with precision:
            metrics = reporter._run_test_evaluation(None, module, epoch, persist=False)
        write_json(out_dir / "test_evaluated.json", {
            "checkpoint": str(args.eval_checkpoint), "checkpoint_epoch": epoch,
            "selection": "explicit_checkpoint", "metrics": metrics,
            "input_protocol": input_protocol, "head_protocol": args.head_protocol,
        })
        return out_dir / "test_evaluated.json"

    metric = "miou" if segmentation else "macro_f1"
    checkpoint_dir = out_dir / "checkpoints"
    primary = ModelCheckpoint(dirpath=checkpoint_dir, monitor=f"val/benchmark_{metric}",
        mode="max", filename=f"best_val_{metric}", save_top_k=1, save_last=True)
    worst = ModelCheckpoint(dirpath=checkpoint_dir, monitor=f"val/worst_case_{metric}",
        mode="max", filename=f"best_val_worst_{metric}", save_top_k=1)
    callbacks = [reporter, primary, worst]
    if getattr(args, "patience", None) is not None:
        callbacks.append(EarlyStopping(monitor=primary.monitor, patience=args.patience, mode="max"))
    trainer_kwargs = dict(accelerator="gpu" if device.type == "cuda" else "cpu",
        devices=[device.index or 0] if device.type == "cuda" else 1,
        max_epochs=args.epochs, precision=args.precision, callbacks=callbacks,
        logger=False, num_sanity_val_steps=0, log_every_n_steps=10,
        plugins=[LightningEnvironment()])
    for field in ("limit_train_batches", "limit_val_batches"):
        if getattr(args, field, None) is not None:
            trainer_kwargs[field] = getattr(args, field)
    record_config(out_dir, __file__, args)
    trainer = L.Trainer(**trainer_kwargs)
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader)
    module.to(device)
    finalize_selected(trainer, module)
    return out_dir / "test_selected.json"
