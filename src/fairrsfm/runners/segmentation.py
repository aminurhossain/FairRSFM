"""One train/evaluation runner for CloudSEN12 and MMEarth segmentation.

GPU visibility must be selected by the CLI before importing this module.
Hyperparameters are supplied by the resolved benchmark configuration.
"""
from contextlib import nullcontext
from pathlib import Path

import lightning as L
import torch
from lightning.pytorch.callbacks import EarlyStopping, LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
from lightning.pytorch.plugins.environments import LightningEnvironment
from torch.utils.data import DataLoader

from fairrsfm.biomes.taxonomy import load_sample_groups
from fairrsfm.models.factory import MODEL_BAND_INDICES, MMEARTH_BANDS, build_segmentation_model
from fairrsfm.training.protocol import configure_numerics, configure_training_protocol, dataset_sample_ids, known_training_dataset, training_loader
from fairrsfm.training.reporting import finalize_selected, metadata_fingerprints, record_config, write_json
from fairrsfm.training.run_safety import prepare_training_output, smoke_group_subset
from fairrsfm.training.segmentation import FrozenSegmentationModule, SegmentationBiomeLogger, fit_segmentation_bolp, restore_bolp_projector


class GlobalSegmentationModule(FrozenSegmentationModule):
    """Keep preprocessing and grouping identity with every complete checkpoint."""
    def on_save_checkpoint(self, checkpoint):
        checkpoint["global_input_protocol"] = self.input_protocol
        super().on_save_checkpoint(checkpoint)

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get("global_input_protocol") != self.input_protocol:
            raise ValueError("Checkpoint model/dataset/method/grouping/input protocol differs from this run")
        super().on_load_checkpoint(checkpoint)


def _input_protocol(args, dm, scheme):
    files = {"samples_csv": args.biome_map}
    dataset = dm.train_dataset
    for field in ("splits_path", "band_stats_path", "tile_info_path", "splits_json", "biomes_csv"):
        value = getattr(dataset, field, getattr(dm, field, None))
        if value is not None:
            files[field] = str(value)
    args.metadata_files = files
    return {"model": args.model, "dataset": args.dataset, "method": args.method,
        "group_scheme": scheme, "image_size": args.image_size,
        "bands": MMEARTH_BANDS[args.model] if args.dataset == "mmearth" else MODEL_BAND_INDICES[args.model],
        "normalization": "terrafm_product_statistics" if args.model == "terrafm" else "dataset_band_zscore",
        "product_levels": "per_tile_h5_sentinel2_type" if args.dataset == "mmearth" else "s2_l2a",
        "metadata_sha256": {key: row["sha256"] for key, row in metadata_fingerprints(args).items()
                            if key in files}}


def _option(args, name, default=None):
    value = getattr(args, name, None)
    return default if value is None else value


def build_datamodule(args):
    """Use explicit data and metadata roots, preserving native spectral order."""
    dataset_root = Path(args.data_root)
    metadata_root = Path(_option(args, "metadata_dir", Path(_option(args, "metadata_root", "metadata")) / args.dataset))
    workers = _option(args, "workers", _option(args, "num_workers", 0))
    if args.dataset == "cloudsen12":
        from fairrsfm.data.cloudsen12_datamodule import CloudSEN12SegmentationDataModule, CLOUDSEN12_CLASSES
        tortilla = _option(args, "tortilla_path", dataset_root / "geobench_cloudsen12.tortilla")
        dm = CloudSEN12SegmentationDataModule(tortilla_path=str(tortilla),
            splits_json=str(_option(args, "splits_json", metadata_root / "cloudsen12_stratified_14biomes_splits.json")),
            biomes_csv=str(_option(args, "biomes_csv", metadata_root / "cloudsen12_samples_with_biomes.csv")),
            band_indices=MODEL_BAND_INDICES[args.model], image_size=args.image_size,
            batch_size=args.batch_size, num_workers=workers, normalize=args.model != "terrafm",
            pin_memory=args.device != "cpu")
        return dm, CLOUDSEN12_CLASSES
    if args.dataset == "mmearth":
        from fairrsfm.data.mmearth import MMEarthDynamicWorldSegmentationDataModule, DYNAMIC_WORLD_CLASSES
        dm = MMEarthDynamicWorldSegmentationDataModule(data_root=dataset_root,
            metadata_root=metadata_root, splits_json=_option(args, "splits_json"),
            band_stats_json=_option(args, "band_stats_json"), tile_info_json=_option(args, "tile_info_json"),
            sentinel2_bands=MMEARTH_BANDS[args.model], image_size=args.image_size,
            batch_size=args.batch_size, num_workers=workers, normalize=args.model != "terrafm")
        return dm, DYNAMIC_WORLD_CLASSES
    raise ValueError(f"Unsupported global segmentation dataset: {args.dataset}")


def _check_metadata(dm, biome_map, metadata_path=None):
    """Fail on broken joins before silently dropping training samples."""
    expected = None
    if metadata_path is not None:
        import csv
        expected = {"train": set(), "val": set(), "test": set()}
        with Path(metadata_path).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                split = "val" if row["split"] in {"validation", "valid"} else row["split"]
                expected[split].add(row["sample_id"])
    seen = set()
    for split in ("train", "val", "test"):
        ids = dataset_sample_ids(getattr(dm, split + "_dataset"))
        if not ids or len(ids) != len(set(ids)):
            raise ValueError(f"{split} requires unique nonempty sample IDs")
        if expected is not None and set(ids) != expected[split]:
            raise ValueError(f"Local {split} sample IDs differ from the released split membership")
        missing = set(ids) - biome_map.keys()
        if missing:
            raise ValueError(f"{split} samples missing biome metadata: {sorted(missing)[:5]}")
        if seen.intersection(ids):
            raise ValueError(f"Sample IDs overlap across {split} and preceding splits")
        seen.update(ids)


def run(args):
    """Train or evaluate from a CLI Namespace; return the resulting output path."""
    L.seed_everything(args.seed, workers=True)
    args.numerical_policy = configure_numerics()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu for small verification runs")
    if args.mode not in {"train", "eval"}:
        raise ValueError("mode must be train or eval")
    output = Path(args.output_dir).resolve()
    eval_checkpoint = _option(args, "eval_checkpoint")
    if args.mode == "eval" and not eval_checkpoint:
        raise ValueError("Evaluation requires eval_checkpoint")
    if args.mode == "train":
        if args.batch_size < 2:
            raise ValueError("UPerNet training requires batch_size >= 2 for pooled BatchNorm")
        # Resuming into a new directory keeps the previous run's reports intact.
        prepare_training_output(output)
    else:
        output.mkdir(parents=True, exist_ok=True)
        target = "test_evaluated.json"
        if (output / target).exists():
            raise FileExistsError(f"Evaluation report already exists: {output / target}")
    scheme = _option(args, "group_scheme", _option(args, "grouping", "macro6"))
    biome_map = load_sample_groups(args.biome_map, scheme)
    lookup = lambda sid: biome_map.get(str(sid), "Unknown")
    dm, class_names = build_datamodule(args)
    dm.setup(None)
    _check_metadata(dm, biome_map, args.biome_map)
    input_protocol = _input_protocol(args, dm, scheme)
    args.input_protocol = input_protocol
    levels = None
    if args.dataset == "mmearth" and args.model == "terrafm":
        from fairrsfm.data.mmearth import load_sentinel2_product_levels
        levels = load_sentinel2_product_levels(dm.train_dataset.h5_path)
    product_lookup = levels.__getitem__ if levels is not None else None
    smoke_samples = _option(args, "smoke_samples_per_group")
    if smoke_samples is not None and args.epochs > 2 and args.mode == "train":
        raise ValueError("Smoke subsets require epochs <= 2")
    for split in ("train", "val", "test"):
        name = split + "_dataset"
        setattr(dm, name, smoke_group_subset(getattr(dm, name), lookup, smoke_samples))
    known_train, groups = known_training_dataset(dm.train_dataset, lookup)
    workers = _option(args, "workers", _option(args, "num_workers", 0))
    collate = getattr(dm, "_collate", None)
    train_loader = training_loader(known_train, args.method, groups=groups, batch_size=args.batch_size,
        num_workers=workers, collate_fn=collate, shuffle=True, drop_last=True,
        pin_memory=device.type == "cuda", persistent_workers=args.dataset == "mmearth" and workers > 0)
    if args.mode == "train" and not len(train_loader):
        raise ValueError("Training split is smaller than batch_size with drop_last=True")
    val_loader, test_loader = dm.val_dataloader(), dm.test_dataloader()
    callback = SegmentationBiomeLogger(biome_map, len(class_names), class_names, args.dataset, output,
        test_loader=test_loader, limit_test_batches=_option(args, "limit_test_batches"))
    checkpoint = torch.load(eval_checkpoint, map_location="cpu", weights_only=False) if eval_checkpoint else None
    if checkpoint is not None and (not isinstance(checkpoint, dict) or "state_dict" not in checkpoint or "epoch" not in checkpoint):
        raise ValueError("eval_checkpoint must be a complete trained Lightning checkpoint")
    core = build_segmentation_model(args.model, len(class_names), args.checkpoint,
                                    dataset=args.dataset, image_size=args.image_size).to(device)
    projector = None
    if args.method == "bolp":
        if checkpoint is not None:
            projector = restore_bolp_projector(checkpoint["state_dict"])
        else:
            fit_loader = DataLoader(known_train, batch_size=args.batch_size, shuffle=False,
                                   num_workers=workers, collate_fn=collate)
            projector = fit_segmentation_bolp(core, args.model, fit_loader, lookup, device,
                product_lookup, _option(args, "bolp_fit_batches"))
    module = GlobalSegmentationModule(core, args.model, args.dataset, len(class_names),
        lr=args.lr, weight_decay=args.weight_decay, max_epochs=args.epochs,
        projector=projector, product_level_lookup=product_lookup, eta_min=args.eta_min)
    configure_training_protocol(module, args.method, args.dataset, groups, args, ignore_index=-1, lookup=lookup)
    module.input_protocol = input_protocol
    if checkpoint is not None:
        module.on_load_checkpoint(checkpoint)
        module.load_state_dict(checkpoint["state_dict"], strict=True)
    module.to(device)
    args.smoke_only = any(_option(args, name) is not None for name in (
        "limit_train_batches", "limit_val_batches", "limit_test_batches", "bolp_fit_batches", "smoke_samples_per_group"))
    args.preprocessing = {"dataset_normalize": args.model != "terrafm", "group_scheme": scheme,
        "bands": MMEARTH_BANDS[args.model] if args.dataset == "mmearth" else MODEL_BAND_INDICES[args.model],
        "terrafm_product_levels": "per_tile_h5_sentinel2_type" if levels is not None else "s2_l2a" if args.model == "terrafm" else None}
    if args.mode == "eval":
        callback.bootstrap_replicates = 1000
        precision = args.precision
        context = (torch.autocast("cuda", dtype=torch.bfloat16 if precision == "bf16-mixed" else torch.float16)
                   if device.type == "cuda" and precision in {"16-mixed", "bf16-mixed"} else nullcontext())
        with context:
            record = callback._run_test_evaluation(None, module, int(checkpoint["epoch"]), persist=False)
        write_json(output / target, {"checkpoint": str(eval_checkpoint), "checkpoint_epoch": int(checkpoint["epoch"]),
                                    "selection": "explicit_checkpoint", "metric_protocol": "present_gt_v1", "metrics": record})
        record_config(output, __file__, args)
        dm.teardown(None)
        return output
    checkpoint_dir = output / "checkpoints"
    overall = ModelCheckpoint(monitor="val/benchmark_miou", mode="max", dirpath=checkpoint_dir,
                              filename="best_val_miou", save_top_k=1, save_last=True)
    worst = ModelCheckpoint(monitor="val/worst_case_miou", mode="max", dirpath=checkpoint_dir,
                            filename="best_val_worst_miou", save_top_k=1)
    callbacks = [callback, overall, worst, LearningRateMonitor(logging_interval="epoch")]
    if args.patience is not None:
        callbacks.append(EarlyStopping(monitor="val/benchmark_miou", mode="max", patience=args.patience))
    record_config(output, __file__, args)
    trainer = L.Trainer(accelerator="gpu" if device.type == "cuda" else "cpu", devices=1,
        precision=args.precision, max_epochs=args.epochs, callbacks=callbacks,
        benchmark=False,
        plugins=[LightningEnvironment()],
        logger=TensorBoardLogger(str(output), name="tb_logs"),
        limit_train_batches=_option(args, "limit_train_batches", 1.0),
        limit_val_batches=_option(args, "limit_val_batches", 1.0),
        num_sanity_val_steps=0, log_every_n_steps=10)
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader, ckpt_path=eval_checkpoint)
    module.to(device)
    finalize_selected(trainer, module)
    dm.teardown(None)
    return output
