"""Shared candidate-pool budget resolution for imitation-learning datasets."""

from __future__ import annotations

import math
from collections.abc import Mapping


_MAX_POOL_POSITIONS = (1 << 32) - 1


def resolve_pool_budget(settings, total_epochs, *, legacy_factor=None):
    """Resolve an exposure-based pool size from normalized IL settings.

    ``settings`` accepts ``epoch_positions`` and an optional nested ``sampling``
    mapping. Top-level sampling keys are supported for older callers. A numeric
    ``legacy_factor`` takes precedence over nested settings for compatibility
    with configurations that previously stored a fixed multiplier elsewhere.
    The result shape is shared by the V9 cache builder and V10 curation.
    """
    if not isinstance(settings, Mapping):
        raise TypeError("IL pool budget settings must be a mapping")

    sampling = settings.get("sampling", {}) or {}
    if not isinstance(sampling, Mapping):
        raise TypeError("data.sampling must be a mapping")

    try:
        epochs = int(total_epochs)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("imitation_learning.epochs must be a positive integer for auto-pooling") from error
    if epochs <= 0:
        raise ValueError("imitation_learning.epochs must be positive for auto-pooling")

    # Top-level keys are a compatibility path; a nested common/local sampling
    # section is preferred when present.
    mode = str(sampling.get("pool_mode", settings.get("pool_mode", "auto"))).strip().lower()
    if mode not in {"auto", "fixed"}:
        raise ValueError("data.sampling.pool_mode must be 'auto' or 'fixed'")

    requested_factor = sampling.get("pool_factor", settings.get("pool_factor", "auto"))
    if legacy_factor is None:
        legacy_factor = settings.get("legacy_pool_factor", settings.get("train_pool_multiplier"))
    # Match the previous V10 behavior: an older numeric flat setting overrides
    # the new nested default, even when that default says "auto".
    if legacy_factor is not None:
        try:
            legacy_is_numeric = math.isfinite(float(legacy_factor))
        except (TypeError, ValueError, OverflowError):
            legacy_is_numeric = False
        if legacy_is_numeric:
            requested_factor = legacy_factor
            mode = "fixed"

    if mode == "fixed" or str(requested_factor).strip().lower() != "auto":
        try:
            factor = float(requested_factor)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("data.sampling.pool_factor must be 'auto' or a positive finite number") from error
        if not math.isfinite(factor) or factor <= 0.0:
            raise ValueError("data.sampling.pool_factor must be 'auto' or a positive finite number")
        factor = max(1.0, factor)
        if mode == "auto":
            mode = "fixed"
        mean_exposure = None
    else:
        try:
            mean_exposure = float(sampling.get(
                "target_mean_exposure",
                settings.get("target_mean_exposure", 4.0),
            ))
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("data.sampling.target_mean_exposure must be a positive finite number") from error
        if not math.isfinite(mean_exposure) or mean_exposure <= 0.0:
            raise ValueError("data.sampling.target_mean_exposure must be a positive finite number")
        factor = max(1.0, epochs / mean_exposure)

    try:
        epoch_positions = max(1, int(settings.get("epoch_positions", 17_000_000)))
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("epoch_positions must be a positive integer") from error
    target_value = epoch_positions * factor
    if not math.isfinite(target_value):
        raise ValueError("The derived candidate-pool target is too large")
    target_positions = max(epoch_positions, int(math.ceil(target_value)))
    max_pool_positions = int(settings.get("max_pool_positions", _MAX_POOL_POSITIONS))
    if target_positions > max_pool_positions:
        raise ValueError(
            "The derived candidate-pool target exceeds the sampler's row-index limit"
        )

    return {
        "pool_mode": mode,
        "target_mean_exposure": mean_exposure,
        "planned_total_epochs": epochs,
        "pool_factor": factor,
        "candidate_pool_target": target_positions,
    }
