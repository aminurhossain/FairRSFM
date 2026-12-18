"""Portable entry point. Resolve and validate configuration before importing torch."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def resolve_config(dataset, model, method, grouping="macro6", config_path=None):
    source = Path(config_path or ROOT / "configs/benchmark.json")
    conf = json.loads(source.read_text())
    for value, choices, name in [(dataset, conf["datasets"], "dataset"),
                                  (model, conf["models"], "model"),
                                  (method, conf["methods"], "method")]:
        if value not in choices:
            raise ValueError(f"Unknown {name}: {value!r}; expected {list(choices)}")
    if grouping not in {"macro6", "raw14"}:
        raise ValueError("Grouping must be macro6 or raw14")
    if grouping == "raw14" and dataset not in {"mmearth", "cloudsen12"}:
        raise ValueError("raw14 grouping is supported for MMEarth20K and CloudSEN12 only")
    result = dict(conf["common"])
    spec = conf["datasets"][dataset]
    result.update(conf.get("task_training", {}).get(spec["task"], {}))
    result.update(spec.get("training", {}))
    result.update(spec.get("model_overrides", {}).get(model, {}))
    result.update(dataset=dataset, model=model, method=method,
                  grouping=grouping, group_scheme=grouping, task=conf["datasets"][dataset]["task"],
                  num_classes=conf["datasets"][dataset]["num_classes"])
    return result


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=["eurosat", "bigearthnet", "sa_crop", "mmearth", "cloudsen12"])
    p.add_argument("--model", required=True, choices=["prithvi", "satmae", "dofa", "terrafm"])
    p.add_argument("--method", default="erm", choices=["erm", "groupdro", "dbr", "bolp"])
    p.add_argument("--grouping", "--group-scheme", default="macro6", choices=["macro6", "raw14"])
    p.add_argument("--mode", default="train", choices=["train", "eval"])
    p.add_argument("--config", type=Path, default=ROOT / "configs/benchmark.json")
    p.add_argument("--data-root", type=Path, help="GEO-Bench root, prepared MMEarth directory, or CloudSEN12 directory")
    p.add_argument("--metadata-root", type=Path, default=ROOT / "metadata")
    p.add_argument("--checkpoint", type=Path, help="Original pretrained backbone checkpoint")
    p.add_argument("--eval-checkpoint", type=Path, help="Trained release checkpoint for standalone evaluation")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("--gpu", default="0", help="One physical GPU ID; selected before importing torch")
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    p.add_argument("--precision", choices=["32-true", "16-mixed", "bf16-mixed"])
    p.add_argument("--seed", type=int)
    p.add_argument("--workers", type=int)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--weight-decay", type=float)
    p.add_argument("--eta-min", type=float)
    p.add_argument("--patience", type=int, help="Override early-stopping patience; zero disables it")
    p.add_argument("--classification-head", choices=["mlp", "linear"])
    p.add_argument("--head-hidden-dim", type=int)
    p.add_argument("--head-dropout", type=float)
    p.add_argument("--dbr-alpha", type=float)
    p.add_argument("--dbr-ema", type=float)
    p.add_argument("--eta-q", type=float)
    p.add_argument("--tortilla-path", type=Path)
    p.add_argument("--splits-json", type=Path)
    p.add_argument("--tile-info-json", type=Path)
    p.add_argument("--band-stats-json", type=Path)
    p.add_argument("--smoke", action="store_true", help="Short diagnostic run; explicitly recorded as non-benchmark")
    p.add_argument("--smoke-samples-per-group", type=int)
    for flag in ["limit-train-batches", "limit-val-batches", "limit-test-batches", "bolp-fit-batches"]:
        p.add_argument("--" + flag, type=int)
    p.add_argument("--dry-run", action="store_true", help="Print resolved configuration without loading data or models")
    p.add_argument("--check", action="store_true", help="Check paths, installed package presence and device availability without training")
    return p


def resolve_args(argv=None):
    p = parser()
    parsed = p.parse_args(argv)
    try:
        cfg = resolve_config(parsed.dataset, parsed.model, parsed.method,
                             parsed.grouping, parsed.config)
    except ValueError as e:
        p.error(str(e))
    overrides = {}
    for k, v in vars(parsed).items():
        if v is not None:
            if k in cfg and cfg[k] != v:
                overrides[k] = {"default_value": cfg[k], "requested_value": v}
            cfg[k] = v
    for name in ["tortilla_path", "splits_json", "tile_info_json", "band_stats_json", "eval_checkpoint",
                 "smoke_samples_per_group", "limit_train_batches", "limit_val_batches", "limit_test_batches", "bolp_fit_batches"]:
        cfg.setdefault(name, None)
    cfg["metadata_root"] = Path(cfg["metadata_root"]).resolve()
    cfg["metadata_dir"] = cfg["metadata_root"] / cfg["dataset"]
    cfg["biome_map"] = cfg["metadata_dir"] / "samples.csv"
    cfg["checkpoint"] = (parsed.checkpoint or ROOT / "weights" / f"{parsed.model}.pth").resolve()
    cfg["data_root"] = (parsed.data_root or ROOT / "data" / ("geobench" if cfg["dataset"] in {"eurosat", "bigearthnet", "sa_crop"} else cfg["dataset"])).resolve()
    cfg["output_dir"] = (parsed.output_dir or ROOT / "outputs" / cfg["dataset"] / cfg["grouping"] / cfg["model"] / cfg["method"] / f"seed_{cfg['seed']}" / cfg["mode"]).resolve()
    if parsed.smoke:
        cfg.update(epochs=1, smoke_samples_per_group=cfg["smoke_samples_per_group"] or 2,
                   limit_train_batches=cfg["limit_train_batches"] or 1,
                   limit_val_batches=cfg["limit_val_batches"] or 1,
                   limit_test_batches=cfg["limit_test_batches"] or 1,
                   bolp_fit_batches=cfg["bolp_fit_batches"] or 2)
        if parsed.output_dir is None:
            cfg["output_dir"] = cfg["output_dir"].with_name(cfg["mode"] + "_smoke")
    cfg["smoke_only"] = any(cfg[x] is not None for x in ["smoke_samples_per_group", "limit_train_batches", "limit_val_batches", "limit_test_batches", "bolp_fit_batches"])
    if cfg["patience"] == 0:
        cfg["patience"] = None
    for name in ["epochs", "batch_size", "head_hidden_dim"]:
        if cfg[name] < 1:
            p.error(f"--{name.replace('_', '-')} must be positive")
    if cfg["workers"] < 0 or cfg["lr"] <= 0 or cfg["weight_decay"] < 0:
        p.error("workers/weight-decay must be nonnegative and lr positive")
    if cfg["patience"] is not None and cfg["patience"] < 1:
        p.error("--patience must be positive, or zero to disable early stopping")
    for name in ["smoke_samples_per_group", "limit_train_batches", "limit_val_batches", "limit_test_batches", "bolp_fit_batches"]:
        if cfg[name] is not None and cfg[name] < 1:
            p.error(f"--{name.replace('_', '-')} must be positive")
    if not (0 <= cfg["dbr_ema"] < 1) or cfg["dbr_alpha"] < 0 or cfg["eta_q"] <= 0:
        p.error("DBR EMA must be in [0,1), DBR alpha nonnegative, and GroupDRO eta positive")
    if not (0 <= cfg["head_dropout"] < 1) or cfg["eta_min"] < 0:
        p.error("head-dropout must be in [0,1) and eta-min nonnegative")
    if cfg["mode"] == "train" and cfg["eval_checkpoint"] is not None:
        p.error("--eval-checkpoint is for --mode eval only; this launcher starts new training runs")
    if cfg["device"] == "cpu" and cfg["precision"] == "16-mixed":
        if parsed.smoke or parsed.check:
            cfg["precision"] = "32-true"
        else:
            p.error("CPU float16 is unsupported; explicitly use --precision 32-true")
    if ',' in cfg['gpu'] or not cfg['gpu'].strip():
        p.error("This release uses one GPU per run; supply one --gpu ID")
    cfg["overrides"] = overrides
    cfg["alpha"], cfg["beta"], cfg["group_lr"] = cfg["dbr_alpha"], cfg["dbr_ema"], cfg["eta_q"]
    return argparse.Namespace(**cfg)


def check_environment(args):
    errors = []
    for name, path in [("dataset", args.data_root), ("biome manifest", args.biome_map), ("pretrained checkpoint", args.checkpoint)]:
        if not Path(path).exists():
            errors.append(f"Missing {name}: {path}")
    if args.mode == "eval" and (args.eval_checkpoint is None or not args.eval_checkpoint.is_file()):
        errors.append("Evaluation requires an existing --eval-checkpoint")
    for pkg in ["torch", "lightning", "timm", "terratorch", "geobench", "tacoreader", "h5py", "rasterio"]:
        try:
            importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            errors.append(f"Missing dependency: {pkg}; see requirements.txt")
    if errors:
        raise ValueError("\n".join(errors))
    import torch
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Check the driver and PyTorch installation; use --device cpu for diagnostics only.")
    return True


def main(argv=None):
    args = resolve_args(argv)
    print(json.dumps(vars(args), indent=2, default=str), flush=True)
    if args.dry_run:
        return 0
    if args.device == "cuda":
        os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        check_environment(args)
        if args.check:
            print("Configuration, paths, package presence and requested device checks passed.")
            return 0
        if args.dataset in {"mmearth", "cloudsen12"}:
            from fairrsfm.runners.segmentation import run
        else:
            from fairrsfm.runners.regional import run
        run(args)
    except (ValueError, FileNotFoundError) as e:
        print(f"FairRSFM: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
