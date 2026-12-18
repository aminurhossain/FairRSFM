"""Non-destructive output preparation and explicitly labelled smoke subsets."""
from pathlib import Path
from collections import Counter

from torch.utils.data import Subset

from fairrsfm.training.protocol import dataset_sample_ids


def prepare_training_output(output_dir):
    """Refuse to erase or mix previous experiment artifacts with a new run."""
    output_dir = Path(output_dir)
    if output_dir.exists():
        previous = [p.name for p in output_dir.iterdir()
                    if p.name not in {"train.log", "launch.json"}]
        if previous:
            raise FileExistsError(
                f"Training output already contains artifacts: {output_dir}: {previous}. "
                "Choose a new output directory; existing runs are never cleaned automatically."
            )
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def smoke_group_subset(dataset, lookup, samples_per_group):
    """Select real samples deterministically without reading their image arrays."""
    if samples_per_group is None:
        return dataset
    if samples_per_group < 1:
        raise ValueError("Smoke samples per group must be positive")
    counts, indices = Counter(), []
    for index, sid in enumerate(dataset_sample_ids(dataset)):
        group = lookup(str(sid)) or "Unknown"
        if group != "Unknown" and counts[group] < samples_per_group:
            indices.append(index)
            counts[group] += 1
    if not indices:
        raise ValueError("No known-group samples available for smoke verification")
    print(f"[SMOKE ONLY] {len(indices)} real samples: {dict(counts)}")
    return Subset(dataset, indices)
