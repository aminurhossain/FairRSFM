"""Validation-feedback multiplicative DBR with the shared positive weight floor."""

from collections import Counter
from collections.abc import Mapping
import math

import torch
from torch import nn


class DynamicBiomeReweighter(nn.Module):
    """Persist validation-score EMA and multiplicative weights in checkpoints.

    Scores are fractions in [0, 1]: GT-present macro-F1 for classification,
    GT-present mIoU for segmentation. Only known training groups with a finite
    score in the current validation split enter the feedback mean. A missing
    group's EMA is retained and its multiplier is one before global mean-one
    normalization. Raw updated weights are floored at 1e-8 before normalization.
    Unknown groups receive neutral sample weight one.
    """

    def __init__(self, train_biomes, alpha=0.5, beta=0.9, epsilon=1e-4):
        super().__init__()
        if (not all(math.isfinite(float(v)) for v in (alpha, beta, epsilon))
                or alpha < 0 or not 0 <= beta < 1 or epsilon <= 0):
            raise ValueError("DBR requires finite alpha >= 0, 0 <= beta < 1, epsilon > 0")
        counts = dict(train_biomes) if isinstance(train_biomes, Mapping) else Counter(train_biomes)
        counts = {g: int(n) for g, n in counts.items() if g and g != "Unknown" and n > 0}
        if not counts:
            raise ValueError("DBR requires at least one known training group")
        self.biomes = sorted(counts)
        self.group_counts = {g: counts[g] for g in self.biomes}
        self.group_to_idx = {g: i for i, g in enumerate(self.biomes)}
        self.alpha, self.beta, self.epsilon = float(alpha), float(beta), float(epsilon)
        self.weight_floor = 1e-8
        frequency = torch.tensor([counts[g] for g in self.biomes], dtype=torch.float64)
        initial = frequency.reciprocal()
        initial /= initial.mean()
        self.register_buffer("weights", initial)
        self.register_buffer("ema_metric", torch.full_like(initial, float("nan")))
        self.register_buffer("last_validation_metrics", torch.full_like(initial, float("nan")))
        self.register_buffer("last_update_epoch", torch.tensor(-1, dtype=torch.long))

    def get_extra_state(self):
        return {"protocol": "validation_metric_ema_multiplicative_floor_v2", "groups": self.biomes,
                "group_counts": self.group_counts,
                "alpha": self.alpha, "beta": self.beta, "epsilon": self.epsilon,
                "metric_scale": "fraction_0_1",
                "missing_validation_group": "retain_ema_multiplier_one",
                "feedback_mean": "currently_observed_known_training_groups",
                "weight_floor": self.weight_floor,
                "clipping": "raw_weight_min_before_mean_normalization"}

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("DBR checkpoint protocol, groups, counts or hyperparameters differ from this run; "
                             "legacy training-loss or unfloored DBR cannot resume as the floored validation-feedback protocol")

    def weights_for_groups(self, groups, device=None, dtype=torch.float32):
        target = device if device is not None else self.weights.device
        indices = torch.tensor([self.group_to_idx.get(g, -1) for g in groups],
                               device=self.weights.device, dtype=torch.long)
        values = self.weights.new_ones(len(groups))
        known = indices >= 0
        values[known] = self.weights[indices[known]]
        return values.to(device=target, dtype=dtype)

    def get_weights_tensor(self, sample_ids, biome_map, device):
        return self.weights_for_groups([biome_map.get(str(s), "Unknown") for s in sample_ids], device)

    @torch.no_grad()
    def update_from_validation(self, scores, epoch):
        """Apply validation feedback and the approved raw-weight positivity floor.

        No training loss or test metric is accepted as an implicit fallback.
        Finite raw weights below 1e-8 are floored before mean-one normalization.
        Nonfinite multipliers or weights still raise instead of being masked.
        A failed update leaves the checkpoint state unchanged.
        """
        if int(epoch) < 0 or int(epoch) <= int(self.last_update_epoch):
            raise ValueError("DBR validation epoch was already updated or is out of order")
        if not isinstance(scores, Mapping):
            raise TypeError("DBR feedback must map group names to validation scores")
        current = torch.full_like(self.weights, float("nan"))
        for group, value in scores.items():
            idx = self.group_to_idx.get(group)
            if idx is None or value is None:
                continue
            value = float(value)
            if not math.isfinite(value):
                continue
            if not 0 <= value <= 1:
                raise ValueError("DBR validation metrics must be fractions in [0, 1], not percentages")
            current[idx] = value
        active = torch.isfinite(current)
        if not active.any():
            raise ValueError("DBR received no finite validation metric for a known training group")
        updated_ema = self.ema_metric.clone()
        first = active & ~torch.isfinite(updated_ema)
        previous = active & ~first
        updated_ema[first] = current[first]
        updated_ema[previous] = (self.beta * updated_ema[previous]
                                 + (1 - self.beta) * current[previous])
        mean_metric = updated_ema[active].mean()
        multipliers = torch.ones_like(self.weights)
        multipliers[active] += self.alpha * (mean_metric - updated_ema[active]) / (mean_metric + self.epsilon)
        if not torch.isfinite(multipliers).all():
            invalid = ~torch.isfinite(multipliers)
            details = {group: {"validation_metric": float(current[index]),
                               "ema_metric": float(updated_ema[index]),
                               "multiplier": float(multipliers[index])}
                       for index, group in enumerate(self.biomes) if bool(invalid[index])}
            raise ValueError("DBR validation-feedback formula produced a nonfinite weight multiplier. "
                             f"epoch={int(epoch)}, mean_ema_metric={float(mean_metric):.10g}, "
                             f"alpha={self.alpha}, epsilon={self.epsilon}, invalid_groups={details}")
        raw = self.weights * multipliers
        if not torch.isfinite(raw).all():
            raise ValueError("DBR validation-feedback raw weights are nonfinite")
        raw = raw.clamp_min(self.weight_floor)
        normalizer = raw.mean()
        if not torch.isfinite(normalizer) or normalizer <= 0:
            raise ValueError("DBR validation-feedback weights cannot be normalized")
        normalized = raw / normalizer
        if not torch.isfinite(normalized).all() or (normalized <= 0).any():
            raise ValueError("DBR normalized weights must be finite and strictly positive")
        self.weights.copy_(normalized)
        self.ema_metric.copy_(updated_ema)
        self.last_validation_metrics.copy_(current)
        self.last_update_epoch.fill_(int(epoch))
