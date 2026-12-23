"""Temporary backbone learning-rate scaling for RL optimizer steps."""

from __future__ import annotations

from contextlib import contextmanager
import math
from typing import Iterator

import torch
from torch import nn


_NEXT_FACTOR = "rl_next_backbone_lr_factor"
_MIN_FACTOR = 0.75


def backbone_factor(optimizer, *, enabled: bool) -> float:
    """Read the previous validation decision, including after AdamW RESUME."""
    if not enabled:
        return 1.0
    value = float(optimizer.param_groups[0].get(_NEXT_FACTOR, 1.0))
    if not math.isfinite(value) or not _MIN_FACTOR <= value <= 1.0:
        raise ValueError("Invalid backbone LR factor in optimizer checkpoint")
    return value


def update_backbone_factor(optimizer, transfer, *, enabled: bool) -> float:
    """Use only the last completed update's game-disjoint validation cohort.

    Compare lost confirmed winners with net gains on search corrections.
    Require deterioration of overall top-1 or target KL as corroboration.
    Keep the validation state in AdamW's group metadata, never its active LR.
    """
    group = optimizer.param_groups[0]
    if not enabled:
        group.pop(_NEXT_FACTOR, None)
        return 1.0
    current = backbone_factor(optimizer, enabled=True)
    all_rows = transfer.get("all", {})
    prior = transfer.get("prior_agreement", {})
    fixes = transfer.get("corrections", {})
    if (all_rows.get("games", 0) < 20 or prior.get("correct_before", 0) < 256
            or fixes.get("rows", 0) < 64 or not all_rows.get("rows")):
        return current
    se = float(all_rows.get("top1_game_cluster_se", math.nan))
    kl_gain = float(all_rows.get("kl_reduction", math.nan))
    if not math.isfinite(se) or not math.isfinite(kl_gain):
        return current
    rows = all_rows["rows"]
    net = (all_rows["gained"] - all_rows["lost"]) / rows
    losses = prior["lost"] - prior["gained"]
    gains = fixes["gained"] - fixes["lost"]
    # Ignore sub-noise changes. One percentage point of excess loss
    # beyond this band can reduce the next step by at most 25%.
    excess = (losses - gains) / rows - se
    if excess > 0 and (net < -se or kl_gain < 0):
        value = max(_MIN_FACTOR, current - min(0.25, 25.0 * excess))
    elif net >= 0 and kl_gain >= 0:
        value = min(1.0, current + 0.125)
    else:
        value = current
    group[_NEXT_FACTOR] = value
    return value


def _is_full_rate_head(name: str) -> bool:
    """Keep prediction and auxiliary heads at the configured full learning rate."""
    parts = name.split(".")
    return any(
        part.startswith((
            "policy", "soft_policy", "bn_soft_policy", "value", "reply_", "aux", "search_q_",
            "moves_left", "bn_policy", "bn_value", "bn_search_q_fc",
            "bn_moves_left",
        ))
        for part in parts
    )


@contextmanager
def backbone_learning_rate(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    factor: float,
) -> Iterator[None]:
    """Scale shared-backbone LR for a step, restoring legacy groups on exit.

    Only AdamW is supported. Temporary groups preserve each original group's
    options and parameter ordering; optimizer state remains keyed to the same
    Parameter objects. The original group objects and layout are restored even
    if the body raises, preserving checkpoints written by older training runs.
    """
    factor = float(factor)
    if not math.isfinite(factor) or factor < 0.0:
        raise ValueError(f"backbone learning-rate factor must be finite and >= 0, got {factor!r}")
    if factor == 1.0:
        yield
        return
    if not isinstance(optimizer, torch.optim.AdamW):
        raise TypeError(
            "backbone learning-rate scaling supports torch.optim.AdamW only; "
            f"received {type(optimizer).__name__}"
        )

    names = {id(parameter): name for name, parameter in model.named_parameters()}
    original_groups = list(optimizer.param_groups)
    temporary_groups: list[dict] = []
    for group in original_groups:
        backbone = []
        full_rate = []
        for parameter in group["params"]:
            name = names.get(id(parameter))
            if name is None:
                raise ValueError("optimizer contains a parameter that is not in the supplied model")
            (full_rate if _is_full_rate_head(name) else backbone).append(parameter)
        for parameters, multiplier in ((backbone, factor), (full_rate, 1.0)):
            if parameters:
                split = dict(group)
                split["params"] = parameters
                split["lr"] = group["lr"] * multiplier
                temporary_groups.append(split)

    optimizer.param_groups[:] = temporary_groups
    try:
        yield
    finally:
        optimizer.param_groups[:] = original_groups

