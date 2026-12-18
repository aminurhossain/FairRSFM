"""One reporting protocol for every backbone and method.

Per-epoch test evaluation is intentional. Only validation scores select
checkpoints and multi-label thresholds. Undefined JSON values are null.
"""

from contextlib import contextmanager
import csv
import json
import hashlib
from importlib import metadata as package_metadata
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score

from fairrsfm.evaluation import metrics as m
from fairrsfm.evaluation.serialization import json_safe


EPOCH_METRIC_FIELDS = (
    "overall_macro_f1", "overall_micro_f1", "overall_accuracy", "overall_miou",
    "overall_mAP", "overall_ece", "ece_disparity", "worst_case_macro_f1",
    "best_case_macro_f1", "worst_case_miou", "best_case_miou", "worst_case", "best_case",
    "group_mean", "group_std", "performance_equity_ratio", "normalized_fairness_range",
    "gini_coefficient", "disparity", "equalized_odds_disparity", "demographic_parity_disparity",
)


def validate_epoch_metrics(record):
    """Require the complete export schema, allowing explicitly explained nulls."""
    missing = set(EPOCH_METRIC_FIELDS) - record.keys()
    if missing:
        raise ValueError(f"Missing epoch metrics: {sorted(missing)}")
    for field in EPOCH_METRIC_FIELDS:
        if record[field] is None:
            if not record.get("metric_unavailability", {}).get(field):
                raise ValueError(f"Unexplained unavailable metric: {field}")
        elif not np.isfinite(record[field]):
            raise ValueError(f"Nonfinite epoch metric: {field}")
    group_fields = {"macro_f1", "micro_f1", "accuracy", "ece", "mAP", "miou"}
    for group, scores in record["per_group_metrics"].items():
        if group_fields - scores.keys():
            raise ValueError(f"Missing group metrics for {group}")
        for field in group_fields:
            if scores[field] is None and field not in scores.get("metric_unavailability", {}):
                raise ValueError(f"Unexplained unavailable group metric: {group}/{field}")


def write_epoch_history(callback):
    """Keep full JSON and CSV histories for every task, with no metric whitelist.

    CSV expands nested mappings into dotted columns and stores lists as JSON.
    An epoch with only one evaluated split remains visible, with the other null.
    """
    histories = {}
    output = Path(callback.output_dir)
    for split in ("val", "test"):
        rows = getattr(callback, f"{split}_history", [])
        path = output / f"{split}_results.json"
        if not rows and path.exists():
            rows = json.loads(path.read_text())
            if isinstance(rows, dict):
                rows = [rows] if "epoch" in rows else [r.get(split, r) for r in rows.values()]
        histories[split] = {r["epoch"]: r for r in rows}
    joined = [{"epoch": epoch, **{split: rows.get(epoch) for split, rows in histories.items()}}
              for epoch in sorted(set(histories["val"]) | set(histories["test"]))]
    write_json(output / "epoch_eval_history.json", joined)

    def flatten(value, prefix=""):
        if isinstance(value, dict) and value:
            return {key: leaf for name, child in value.items()
                    for key, leaf in flatten(child, f"{prefix}.{name}" if prefix else name).items()}
        return {prefix: json.dumps(value, allow_nan=False) if isinstance(value, (list, dict)) else value}

    rows = []
    for item in joined:
        row = {"epoch": item["epoch"]}
        for split in ("val", "test"):
            if item[split] is not None:
                row.update({f"{split}_{key}": value for key, value in flatten(item[split]).items()})
        rows.append(row)
    columns = ["epoch"] + sorted({key for row in rows for key in row} - {"epoch"})
    temporary = output / "epoch_eval_history.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output / "epoch_eval_history.csv")


def metadata_fingerprints(args):
    """Hash only explicitly selected small metadata/configuration artifacts."""
    candidates = dict(getattr(args, "metadata_files", {}) or {})
    for name in ("biome_map", "config", "splits_json", "band_stats_json", "tile_info_json", "biomes_csv"):
        value = getattr(args, name, None)
        if value is not None:
            candidates[name] = value
    fingerprints = {}
    for label, value in candidates.items():
        path = Path(value)
        if path.is_file():
            fingerprints[label] = {"path": str(path.resolve()),
                                   "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return fingerprints


def dependency_versions():
    versions = {}
    for package in ("torch", "torchvision", "lightning", "torchmetrics", "timm", "terratorch", "numpy",
                    "scipy", "scikit-learn", "pandas", "h5py", "rasterio", "pyproj", "tacoreader", "geobench"):
        try:
            versions[package] = package_metadata.version(package)
        except package_metadata.PackageNotFoundError:
            versions[package] = None
    return versions


def record_config(output_dir, script, args):
    script = Path(script)
    package = Path(__file__).resolve().parents[1]
    sources = [p for folder in ("training", "methods", "data", "evaluation", "models", "biomes", "runners")
               for p in sorted((package / folder).rglob("*.py"))
               if p.resolve().is_relative_to(package)]
    write_json(Path(output_dir) / "training_config.json", {
        "script": str(script.resolve()), "script_sha256": hashlib.sha256(script.read_bytes()).hexdigest(),
        "shared_source_sha256": {str(p.relative_to(package)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
        "metadata_fingerprints": metadata_fingerprints(args),
        "dependency_versions": dependency_versions(),
        "arguments": vars(args), "metric_protocol": "present_gt_v1", "per_epoch_test": True,
    })


def write_json(path, payload):
    """Replace a complete JSON document atomically; keep the previous on failure."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(json_safe(payload), indent=2, allow_nan=False))
    temporary.replace(path)


@contextmanager
def evaluating(model):
    # Preserve individual submodule modes, including the frozen encoder.
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        for module, training in modes:
            module.training = training


def macro_f1_present(truth, prediction, **kwargs):
    truth, prediction = np.asarray(truth), np.asarray(prediction)
    if truth.ndim == 2:
        return m.compute_subgroup_macro_f1_multilabel(truth, prediction, truth.shape[1])
    return m.compute_subgroup_macro_f1(truth, prediction)


def restore_validation_thresholds(callback, checkpoint_path, epoch):
    """Restore BigEarthNet thresholds from the selected checkpoint's own run.

    The caller supplies the checkpoint's stored epoch, never an inferred epoch
    from its filename. Missing same-epoch validation thresholds are an error;
    test probabilities must not be used to reconstruct them.
    """
    checkpoint_path = Path(checkpoint_path)
    run_dir = checkpoint_path.parent
    if run_dir.name == "checkpoints":
        run_dir = run_dir.parent
    history_path = run_dir / "val_results.json"
    stored = json.loads(history_path.read_text())
    if isinstance(stored, list):
        history = stored
    elif isinstance(stored, dict) and "epoch" in stored:
        history = [stored]
    elif isinstance(stored, dict):
        history = [row.get("val", row) for row in stored.values() if isinstance(row, dict)]
    else:
        raise ValueError(f"Invalid validation history in {history_path}")
    matches = [row for row in history if row.get("epoch") == int(epoch)
               and "optimal_thresholds" in row]
    if not matches:
        raise ValueError(f"No saved validation thresholds for checkpoint epoch {epoch} in {history_path}")
    record = matches[-1]
    if record.get("threshold_epoch", int(epoch)) != int(epoch):
        raise ValueError("Saved validation thresholds have a mismatched source epoch")
    thresholds = np.asarray(record["optimal_thresholds"], dtype=float)
    if (thresholds.shape != (callback.num_classes,) or not np.isfinite(thresholds).all()
            or (thresholds < 0.1).any() or (thresholds > 0.95).any()):
        raise ValueError("Saved validation thresholds have invalid class count or values")
    callback.opt_thresholds = thresholds
    callback.threshold_epoch = int(epoch)
    callback.threshold_source = str(history_path)
    return thresholds


def finalize_selected(trainer, model):
    """Evaluate validation-selected checkpoints without restoring callback state.

    Snapshot every path first. Lightning callback state in older checkpoints
    can refer to files subsequently removed by top-k retention.
    """
    callbacks = [c for c in trainer.callbacks if getattr(c, "test_loader", None) is not None
                 and hasattr(c, "_compute_and_log")]
    if len(callbacks) != 1:
        raise RuntimeError(f"Expected one test-reporting callback, found {len(callbacks)}")
    callback = callbacks[0]
    callback.bootstrap_replicates = 1000
    choices = [(str(c.monitor), str(c.best_model_path)) for c in trainer.callbacks
               if getattr(c, "best_model_path", "") and
               (str(c.monitor).startswith("val/benchmark_") or str(c.monitor).startswith("val/worst_case_"))]
    choices.sort(key=lambda item: not item[0].startswith("val/benchmark_"))
    if not choices:
        raise RuntimeError("No validation-selected checkpoint was saved")
    run_test = next(getattr(callback, name) for name in
                    ("_eval_test_split_and_log", "_eval_test_split", "_run_test_evaluation")
                    if hasattr(callback, name))

    def restore(path):
        checkpoint = trainer.strategy.load_checkpoint(path)
        model.on_load_checkpoint(checkpoint)
        model.load_state_dict(checkpoint["state_dict"], strict=model.strict_loading)
        return checkpoint

    for monitor, path in choices:
        checkpoint = restore(path)
        epoch = int(checkpoint["epoch"])
        history = getattr(callback, "val_history", [])
        if hasattr(callback, "opt_thresholds"):
            matches = [r for r in history if r.get("epoch") == epoch and "optimal_thresholds" in r]
            if not matches:
                raise ValueError(f"No saved validation thresholds for checkpoint epoch {epoch}")
            callback.opt_thresholds = np.asarray(matches[-1]["optimal_thresholds"])
            callback.threshold_epoch = epoch
        tb = trainer.logger.experiment if trainer.logger else None
        with evaluating(model), trainer.precision_plugin.forward_context():
            run_test(trainer, model, epoch, tb)
        record = callback.test_history[-1]
        target = "test_selected.json" if monitor.startswith("val/benchmark_") else "test_selected_worst.json"
        write_json(Path(callback.output_dir) / target,
                   {"checkpoint": path, "checkpoint_epoch": epoch, "selection": monitor, "metrics": record})
    # Keep the model and any subsequent weight export on the primary checkpoint.
    restore(choices[0][1])


def bootstrap_group_f1(source, truth, pred, num_classes, task, ignore_index, replicates):
    """Resample images/patches using cached counts, never independent pixels."""
    if task == "bigearthnet":
        gt, predicted = truth.astype(int), pred.astype(int)
        true_positive = gt * predicted
    elif task == "eurosat":
        gt = np.eye(num_classes, dtype=int)[truth.astype(int)]
        predicted = np.eye(num_classes, dtype=int)[pred.astype(int)]
        true_positive = gt * predicted
    else:
        gt, predicted, true_positive = [], [], []
        for yt, yp in zip(source["true"], source["pred"]):
            yt, yp = np.asarray(yt).ravel(), np.asarray(yp).ravel()
            valid = yt != ignore_index
            yt, yp = yt[valid].astype(int), yp[valid].astype(int)
            gt.append(np.bincount(yt, minlength=num_classes))
            predicted.append(np.bincount(yp, minlength=num_classes))
            true_positive.append(np.bincount(yt[yt == yp], minlength=num_classes))
        gt, predicted, true_positive = map(np.asarray, (gt, predicted, true_positive))
    rng = np.random.default_rng(42)
    scores = []
    for _ in range(replicates):
        idx = rng.integers(0, len(gt), size=len(gt))
        g, p, tp = gt[idx].sum(0), predicted[idx].sum(0), true_positive[idx].sum(0)
        active = g > 0
        if active.any():
            scores.append(float(np.mean(2 * tp[active] / (g[active] + p[active]))))
    return np.percentile(scores, [2.5, 97.5]).tolist() if scores else [None, None]


def _array(value, multilabel=False):
    a = np.asarray(value)
    return a.reshape(-1, a.shape[-1]) if multilabel else a.reshape(-1)


def support_diagnostics(truth, pred, num_classes, *, multilabel=False, sample_count=None):
    """Confusion counts, GT/union F1, and support without a per-pixel Python loop."""
    if multilabel:
        true_count = truth.sum(axis=0).astype(np.int64)
        pred_count = pred.sum(axis=0).astype(np.int64)
        tp = ((truth == 1) & (pred == 1)).sum(axis=0)
    else:
        true_count = np.bincount(truth.astype(int), minlength=num_classes)
        pred_count = np.bincount(pred.astype(int), minlength=num_classes)
        tp = np.bincount(truth[truth == pred].astype(int), minlength=num_classes)
    den = true_count + pred_count
    fp, fn = pred_count - tp, true_count - tp
    iou_den = tp + fp + fn
    scores = np.divide(2 * tp, den, out=np.zeros(num_classes, dtype=float), where=den > 0)
    active, union = true_count > 0, den > 0
    return {
        "sample_count": sample_count if sample_count is not None else len(truth),
        "low_support": sample_count is not None and sample_count < 30,
        "ground_truth_class_ids": np.flatnonzero(active).tolist(),
        "union_class_ids": np.flatnonzero(union).tolist(),
        "ground_truth_class_count": int(active.sum()),
        "union_class_count": int(union.sum()),
        "macro_f1_gt_present": float(scores[active].mean()) if active.any() else None,
        "macro_f1_union": float(scores[union].mean()) if union.any() else None,
        "per_class": [
            {"class_id": c, "true_count": int(true_count[c]), "predicted_count": int(pred_count[c]),
             "true_positive_count": int(tp[c]), "false_positive_count": int(fp[c]),
             "false_negative_count": int(fn[c]), "true_negative_count": int(len(truth) - tp[c] - fp[c] - fn[c]),
             "f1": float(scores[c]) if union[c] else None,
             "iou": float(tp[c] / iou_den[c]) if iou_den[c] else None,
             "precision": float(tp[c] / pred_count[c]) if pred_count[c] else None,
             "recall": float(tp[c] / true_count[c]) if true_count[c] else None}
            for c in range(num_classes)
        ],
    }


def report_epoch(callback, biome_data, epoch, tb, tb_prefix, label, pl_module=None,
                 *, task, ignore_index=-1, persist=True):
    """Score a validation or test split and persist one consistent epoch record."""
    if label not in {"val", "test"}:
        raise ValueError(f"Unsupported split {label}")
    multilabel, segmentation = task == "bigearthnet", task in {"sa_crop", "mmearth", "cloudsen12"}
    num_classes = callback.num_classes
    data = {}
    for group, source in biome_data.items():
        if not len(source["true"]):
            continue
        truth = _array(source["true"], multilabel)
        row = {"true": truth}
        if "pred" in source and len(source["pred"]):
            row["pred"] = _array(source["pred"], multilabel)
        if "probs" in source and len(source["probs"]):
            probs = np.asarray(source["probs"])
            row["probs"] = probs.reshape(-1, num_classes)
        elif "probs_max" in source:
            row["probs"] = _array(source["probs_max"])
        row["sample_count"] = len(source.get("sample_ids", source["true"]))
        if segmentation:
            valid = truth != ignore_index
            row = {k: (v[valid] if isinstance(v, np.ndarray) else v) for k, v in row.items()}
        data[group] = row
    if not data:
        raise ValueError(f"No observations for {task} {label}, epoch {epoch}")
    all_true = np.concatenate([d["true"] for d in data.values()])
    if multilabel:
        if label == "val":
            callback.opt_thresholds = m.find_optimal_thresholds(
                all_true, np.concatenate([d["probs"] for d in data.values()]), num_classes)
            callback.threshold_epoch = int(epoch)
        if getattr(callback, "threshold_epoch", None) != int(epoch):
            raise ValueError("Test thresholds must come from validation of the same epoch")
        for row in data.values():
            row["pred"] = (row["probs"] >= callback.opt_thresholds).astype(int)
    all_pred = np.concatenate([d["pred"] for d in data.values()])

    def score(row):
        yt, yp = row["true"], row["pred"]
        if multilabel:
            f1 = m.compute_subgroup_macro_f1_multilabel(yt, yp, num_classes)
            acc = float((yt == yp).all(axis=1).mean())
        else:
            f1 = m.compute_subgroup_macro_f1(yt, yp, num_classes)
            acc = float((yt == yp).mean()) if len(yt) else float("nan")
        result = {"macro_f1": f1, "accuracy": acc, "sample_count": row["sample_count"],
                  "miou": None, "mAP": None, "ece": None}
        if segmentation:
            result["miou"] = m.compute_miou(yt, yp, num_classes, ignore_index)
            result["valid_pixel_count"] = len(yt)
        pr = row.get("probs")
        if pr is not None:
            if segmentation:
                confidence = pr.max(axis=-1) if pr.ndim == 2 else pr
                result["ece"] = m.compute_ece_seg(yt, confidence, yp, ignore_index)
            elif multilabel:
                result["ece"] = m.compute_ece_multilabel(yt, pr)
                result["mAP"] = m.compute_map_multilabel(yt, pr, num_classes)
            else:
                result["ece"] = m.compute_ece_single_label(yt, pr, yp)
                result["mAP"] = m.compute_map_score_single_label(yt, pr, num_classes)
        result["micro_f1"] = float(f1_score(yt, yp, average="micro", zero_division=0)) if len(yt) else None
        result["metric_unavailability"] = {
            key: ("Not part of the segmentation reporting protocol; only maximum class confidence is retained."
                  if key == "mAP" and segmentation else
                  "Not part of the classification reporting protocol." if key == "miou" and not segmentation else
                  "Probabilities unavailable." if key in {"ece", "mAP"} and pr is None else
                  "Undefined for the observed ground-truth support.")
            for key in ("macro_f1", "micro_f1", "accuracy", "miou", "mAP", "ece")
            if result[key] is None or not np.isfinite(result[key])
        }
        return result

    pooled = {"true": all_true, "pred": all_pred,
              "sample_count": sum(d["sample_count"] for d in data.values())}
    if all("probs" in d for d in data.values()):
        pooled["probs"] = np.concatenate([d["probs"] for d in data.values()])
    overall = score(pooled)
    groups, diagnostics = {}, {}
    for group, row in data.items():
        if group == "Unknown":
            continue
        groups[group] = score(row)
        diagnostics[group] = support_diagnostics(row["true"], row["pred"], num_classes,
                                               multilabel=multilabel, sample_count=row["sample_count"])
        replicates = getattr(callback, "bootstrap_replicates", 0)
        if replicates:
            diagnostics[group]["macro_f1_gt_present_ci95"] = bootstrap_group_f1(
                biome_data[group], row["true"], row["pred"], num_classes, task, ignore_index, replicates)
            diagnostics[group]["bootstrap_replicates"] = replicates
            diagnostics[group]["bootstrap_unit"] = "patch" if segmentation else "image"
    shared = sorted(set.intersection(*(set(d["ground_truth_class_ids"]) for d in diagnostics.values()))) if diagnostics else []
    for group, diag in diagnostics.items():
        diag["class_matched_ids"] = shared
        diag["macro_f1_class_matched"] = float(np.mean([diag["per_class"][c]["f1"] for c in shared])) if shared else None
        groups[group]["diagnostics"] = diag
    primary = "miou" if segmentation else "macro_f1"
    primary_scores = {g: v[primary] for g, v in groups.items()}
    fairness = m.compute_fairness_summary(primary_scores)
    group_eces = [v["ece"] for v in groups.values()
                  if v.get("ece") is not None and np.isfinite(v["ece"])]
    ece_disparity = max(group_eces) - min(group_eces) if group_eces else None
    known = {g: {"true": d["true"], "pred": d["pred"]}
             for g, d in data.items() if g != "Unknown"}
    if segmentation:
        eq, dp = m.compute_eqodds_seg(known, num_classes, ignore_index), m.compute_demographic_parity_seg(known, num_classes, ignore_index)
    elif multilabel:
        eq, dp = m.compute_equalized_odds_multilabel(known, num_classes), m.compute_demographic_parity_multilabel(known, num_classes)
    else:
        eq, dp = m.compute_equalized_odds_single_label(known, num_classes), m.compute_demographic_parity_single_label(known, num_classes)
    record = {
        "epoch": int(epoch), "split": label, "task": task, "metric_protocol": "present_gt_v1",
        "report_schema": "complete_epoch_v1", "primary_metric": primary,
        "overall_macro_f1": overall["macro_f1"], "global_macro_f1": overall["macro_f1"],
        "overall_accuracy": overall["accuracy"], "global_accuracy": overall["accuracy"],
        "overall_micro_f1": overall["micro_f1"],
        "overall_ece": overall.get("ece"), "ece_disparity": ece_disparity,
        "overall_mAP": overall.get("mAP"), "global_map": overall.get("mAP"),
        "overall_miou": overall.get("miou"), "global_miou": overall.get("miou"),
        "sample_count": pooled["sample_count"], "per_group_metrics": groups,
        "worst_case_macro_f1": min((v["macro_f1"] for v in groups.values()), default=float("nan")),
        "best_case_macro_f1": max((v["macro_f1"] for v in groups.values()), default=float("nan")),
        "worst_case_miou": fairness["worst_case"] if segmentation else None,
        "best_case_miou": fairness["best_case"] if segmentation else None,
        "worst_case": fairness["worst_case"], "best_case": fairness["best_case"],
        "group_mean": fairness["mean"], "group_std": fairness["std"],
        "performance_equity_ratio": fairness["per"], "normalized_fairness_range": fairness["nfr"],
        "gini_coefficient": fairness["gini"], "disparity": fairness["disparity"],
        "equalized_odds_disparity": eq, "demographic_parity_disparity": dp,
        "per_biome_miou": primary_scores if segmentation else {},
        "per_biome_macro_f1": {g: v["macro_f1"] for g, v in groups.items()},
        "overall_diagnostics": support_diagnostics(all_true, all_pred, num_classes,
            multilabel=multilabel, sample_count=pooled["sample_count"]),
        "valid_pixel_count": len(all_true) if segmentation else None,
    }
    record = json_safe(record)
    record["metric_unavailability"] = {
        key: (overall["metric_unavailability"].get(key.removeprefix("overall_")) or
              ("Not part of the classification reporting protocol." if "miou" in key and not segmentation else
               "Undefined for the observed group scores or ground-truth support."))
        for key in EPOCH_METRIC_FIELDS if record[key] is None
    }
    validate_epoch_metrics(record)
    if multilabel:
        record.update(optimal_thresholds=callback.opt_thresholds.tolist(), threshold_epoch=int(epoch),
                      overall_macro_f1_opt=overall["macro_f1"])
    if label == "val" and pl_module is not None:
        pl_module.val_biome_metrics = primary_scores
        pl_module._val_biome_metrics_epoch = int(epoch)
        from fairrsfm.training.protocol import apply_validation_feedback
        if apply_validation_feedback(pl_module, primary_scores, epoch):
            dbr = getattr(getattr(pl_module, "method_protocol", None), "dbr", None)
            if dbr is None:
                dbr = pl_module.reweighter
            record["dbr_feedback"] = {
                "protocol": dbr.get_extra_state()["protocol"],
                "epoch": int(dbr.last_update_epoch),
                "metric": primary,
                "weights_for_next_epoch": dict(zip(dbr.biomes, dbr.weights.cpu().tolist())),
                "ema_validation_metric": dict(zip(dbr.biomes, dbr.ema_metric.cpu().tolist())),
            }
        pl_module.log(f"val/benchmark_{primary}", overall[primary], on_step=False, on_epoch=True)
        pl_module.log(f"val/worst_case_{primary}", fairness["worst_case"], on_step=False, on_epoch=True)
    history_name = f"{label}_history"
    history = getattr(callback, history_name, [])
    if not isinstance(history, list):
        history = []
    if not history and persist:
        history_path = Path(callback.output_dir) / f"{label}_results.json"
        if history_path.exists():
            stored = json.loads(history_path.read_text())
            if isinstance(stored, list):
                history = stored
            elif isinstance(stored, dict):
                history = [row.get(label, row) for row in stored.values()]
    history = [r for r in history if r.get("epoch") != int(epoch)] + [json_safe(record)]
    setattr(callback, history_name, history)
    if persist:
        write_json(Path(callback.output_dir) / f"{label}_results.json", history)
        write_epoch_history(callback)
    print(f"\n[{task} {label}] epoch={epoch} overall {primary}={overall[primary]:.4f} worst={fairness['worst_case']:.4f}")
    for group, v in groups.items():
        diag = diagnostics[group]
        print(f"  {group}: n={v['sample_count']} F1(GT)={v['macro_f1']:.4f} F1(union)={diag['macro_f1_union']} low_support={diag['low_support']}")
        for cls in diag["per_class"]:
            if cls["true_count"] or cls["predicted_count"]:
                print(f"    class {cls['class_id']}: true={cls['true_count']} pred={cls['predicted_count']} F1={cls['f1']:.4f}")
    if tb is not None and hasattr(tb, "add_scalar"):
        for key, value in overall.items():
            if isinstance(value, (int, float)) and np.isfinite(value):
                tb.add_scalar(f"{tb_prefix}/{key}", value, epoch)
        for key, value in record.items():
            if isinstance(value, (int, float)) and np.isfinite(value):
                tb.add_scalar(f"{tb_prefix}/{key}", value, epoch)
        for group, values in groups.items():
            tb.add_scalar(f"{tb_prefix}/{group}/{primary}", values[primary], epoch)
    return record
