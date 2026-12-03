"""Shared auto-tuning helpers for IL and RL hyperparameters."""

import gc
import hashlib
import json
import math
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml

from src.common.torch_cache import configure_torch_compile_cache
from src.training.optimizers import (
    build_chess_optimizer,
    normalize_normuon_axis,
    normalize_optimizer_name,
)

try:
    from src.models.data.se_cnn_v9.helpers import ACTION_SIZE as DEFAULT_ACTION_SIZE
except Exception:
    DEFAULT_ACTION_SIZE = 1858

from .loss import CombinedLoss
from .optimizer import build_il_optimizer_param_groups
from .objectives import (
    ILTrainingObjective,
    ILEvaluationObjective,
    prepare_il_soft_policy_objective_target,
)
from src.training.il.trainer import (
    IL_STABILITY_MAX_GRAD_NORM,
    IL_STABILITY_MAX_LOSS,
    IL_STABILITY_MAX_POLICY_BIAS_GRAD_SUM_RATIO,
    IL_STABILITY_MIN_POLICY_BIAS_GRAD_SUM_ABS,
    _prepare_il_aux_row_metadata,
    _task_gradient_probe_enabled,
)
from src.training.il.startup import resolve_il_normuon_axis
from src.training.soft_policy import (
    legal_masked_soft_policy_loss_from_prepared,
    prepare_legal_masked_soft_policy_target,
)


AUTO_TUNE_ALGO_VERSION = 11
V10_AUTOTUNE_CACHE_TAG = "v10-silu-repvgg-joint-il-objective-soft128-v6-optimizer-groups"
MUON_AUTOTUNE_CACHE_TAG = "muon-batched-newton-schulz-v1"
NORMUON_AUTOTUNE_CACHE_TAG = "normuon-rowwise-rms-v1"
NORMUON_COLUMN_AUTOTUNE_CACHE_TAG = "normuon-column-axis-v1"
V10_IL_LR_PROBE_PROFILE = "main-policy-preclip-guard-production-clip-rng-centered-ce-v2"
V10_WSD_IL_LR_PROBE_PROFILE = "wsd-paired-candidates-tail-mean-main-policy-v1"
IL_TASK_GRADIENT_CACHE_PROFILE = "joint-objective-separate-donation-off-diagnostic-v2"
IL_NO_TASK_GRADIENT_CACHE_PROFILE = "joint-objective-no-retained-gradient-v1"
IL_STATIC_COMPILE_CACHE_PROFILE = "fixed-batch-drop-incomplete-v1"
IL_MEMORY_SAFETY_CACHE_PROFILE = "free-vram-capped-allocator-v1"


def _task_gradient_probe_cache_profile(config):
    if _task_gradient_probe_enabled(config):
        return IL_TASK_GRADIENT_CACHE_PROFILE
    return IL_NO_TASK_GRADIENT_CACHE_PROFILE


def _safe_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _safe_bool(value, default=False):
    if isinstance(value, bool):
        return value
    if value is None:
        return bool(default)
    if isinstance(value, (int, float)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y", "on"}:
        return True
    if text in {"0", "false", "no", "n", "off"}:
        return False
    return bool(default)


def _fmt_gib(num_bytes):
    return f"{(float(num_bytes) / (1024.0 ** 3)):.2f} GiB"


def build_model_hash(config, optimizer_name=None, normuon_axis=None):
    """Build model hash used to cache auto-tuned IL hyperparameters."""
    model_cfg = dict(config.get("model", {}) or {})
    inferred_il_policy = optimizer_name is None
    if optimizer_name is None:
        optimizer_name = (config.get("imitation_learning", {}) or {}).get("optimizer", "adamw")
    optimizer_name = normalize_optimizer_name(optimizer_name)
    if normuon_axis is None and inferred_il_policy:
        normuon_axis = resolve_il_normuon_axis(config, optimizer_name)
    normuon_axis = normalize_normuon_axis(normuon_axis)
    architecture_id = str(model_cfg.get("architecture_id", "")).strip().lower()
    is_v10 = architecture_id == "nested_cnn_v10"
    # Optional manual override from config.
    manual_hash = str(model_cfg.get("hash", "")).strip()
    optimizer_cache_tag = {
        "muon": MUON_AUTOTUNE_CACHE_TAG,
        "normuon": NORMUON_AUTOTUNE_CACHE_TAG,
    }.get(optimizer_name)
    normuon_axis_cache_tag = (
        NORMUON_COLUMN_AUTOTUNE_CACHE_TAG
        if optimizer_name == "normuon" and normuon_axis == "column"
        else None
    )
    if manual_hash:
        if is_v10:
            manual_hash = f"{manual_hash}:{V10_AUTOTUNE_CACHE_TAG}"
        if optimizer_cache_tag:
            manual_hash = f"{manual_hash}:{optimizer_cache_tag}"
        if normuon_axis_cache_tag:
            manual_hash = f"{manual_hash}:{normuon_axis_cache_tag}"
        return manual_hash

    # Exclude runtime-only fields from hash.
    model_cfg.pop("print_summary", None)
    model_cfg.pop("version", None)
    # The v10 auto-tuner measures its training-only BN, sparse-policy and
    # action-conditioned reply paths. Include their profile in the cache key.
    if is_v10:
        model_cfg["_auto_tune_training_probe"] = V10_AUTOTUNE_CACHE_TAG
    if optimizer_cache_tag:
        model_cfg["_optimizer_probe_profile"] = optimizer_cache_tag
    if normuon_axis_cache_tag:
        model_cfg["_normuon_axis_probe"] = normuon_axis_cache_tag
    payload = json.dumps(model_cfg, sort_keys=True, ensure_ascii=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def get_dedicated_vram_bytes(device):
    """Return dedicated device VRAM in bytes (CUDA total memory, no shared system RAM)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0
    props = torch.cuda.get_device_properties(device)
    return int(getattr(props, "total_memory", 0) or 0)


def get_cuda_vram_snapshot(device, allow_estimate=True):
    """
    Return current CUDA VRAM snapshot (free, total) in bytes.

    Uses CUDA runtime mem_get_info when available; falls back to allocator stats.
    """
    if device.type != "cuda" or not torch.cuda.is_available():
        return 0, 0

    total_bytes = get_dedicated_vram_bytes(device)
    free_bytes = 0
    try:
        free_raw, total_raw = torch.cuda.mem_get_info(device)
        free_bytes = int(free_raw)
        total_from_api = int(total_raw)
        if total_from_api > 0:
            total_bytes = total_from_api
    except Exception:
        if allow_estimate:
            try:
                reserved = int(torch.cuda.memory_reserved(device))
            except Exception:
                reserved = 0
            free_bytes = max(0, int(total_bytes) - reserved)
        else:
            # Allocator stats cannot account for other processes or WDDM usage.
            free_bytes = 0

    return int(free_bytes), int(total_bytes)


def _cuda_allocator_memory_api():
    memory_api = getattr(torch.cuda, "memory", None)
    getter = getattr(memory_api, "get_per_process_memory_fraction", None)
    setter = getattr(memory_api, "set_per_process_memory_fraction", None)
    if getter is None or setter is None:
        raise RuntimeError(
            "IL auto-tune requires PyTorch's per-process CUDA allocator limit API "
            "(get_per_process_memory_fraction/set_per_process_memory_fraction)."
        )
    return getter, setter


def _get_cuda_allocator_fraction(device):
    getter, _ = _cuda_allocator_memory_api()
    try:
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        fraction = float(getter(device_index))
    except Exception as exc:
        raise RuntimeError(
            f"IL auto-tune could not read the CUDA allocator limit: {exc}"
        ) from exc
    if not math.isfinite(fraction) or fraction <= 0.0 or fraction > 1.0:
        raise RuntimeError(
            f"IL auto-tune received invalid CUDA allocator fraction {fraction!r}."
        )
    return fraction


def _compute_vram_budget(
    total_vram_bytes,
    free_vram_bytes,
    config,
    current_reserved_bytes=0,
    allocator_fraction=1.0,
):
    """Compute an absolute process allocator cap from live dedicated VRAM."""
    auto_cfg = _get_auto_tune_cfg(config)

    dedicated_util = _safe_float(auto_cfg.get("dedicated_vram_utilization"), 0.85)
    dedicated_util = max(0.20, min(0.98, dedicated_util))
    total_vram_bytes = max(0, int(total_vram_bytes))
    free_vram_bytes = max(0, int(free_vram_bytes))
    current_reserved_bytes = max(0, int(current_reserved_bytes))
    allocator_fraction = _safe_float(allocator_fraction, 1.0)
    allocator_fraction = max(0.0, min(1.0, allocator_fraction))

    total_limit_bytes = int(float(total_vram_bytes) * dedicated_util)
    free_growth_bytes = int(float(free_vram_bytes) * dedicated_util)
    free_derived_limit_bytes = current_reserved_bytes + free_growth_bytes
    existing_allocator_limit_bytes = int(float(total_vram_bytes) * allocator_fraction)
    budget_bytes = min(
        total_limit_bytes,
        free_derived_limit_bytes,
        existing_allocator_limit_bytes,
    )
    available_growth_bytes = max(0, budget_bytes - current_reserved_bytes)

    min_budget_gib = _safe_float(auto_cfg.get("min_budget_gib"), 0.50)
    min_budget_gib = max(0.10, min(8.0, min_budget_gib))
    min_budget_bytes = int(min_budget_gib * (1024.0 ** 3))
    safe = (
        total_vram_bytes > 0
        and free_vram_bytes > 0
        and budget_bytes >= current_reserved_bytes
        and available_growth_bytes >= min_budget_bytes
    )

    return {
        "budget_bytes": int(budget_bytes),
        "available_growth_bytes": int(available_growth_bytes),
        "current_reserved_bytes": int(current_reserved_bytes),
        "dedicated_limit_bytes": int(total_limit_bytes),
        "free_derived_limit_bytes": int(free_derived_limit_bytes),
        "existing_allocator_limit_bytes": int(existing_allocator_limit_bytes),
        "dedicated_utilization": float(dedicated_util),
        "min_budget_bytes": int(min_budget_bytes),
        "safe": bool(safe),
        "budget_mode": "free_vram_allocator_cap",
    }


def get_il_cuda_memory_budget(device, config):
    """Take a fresh IL memory snapshot and return its safe process cap."""
    free_bytes, total_bytes = get_cuda_vram_snapshot(
        device, allow_estimate=False
    )
    if device.type != "cuda" or not torch.cuda.is_available():
        return {
            "free_vram_bytes": int(free_bytes),
            "dedicated_vram_bytes": int(total_bytes),
            **_compute_vram_budget(total_bytes, free_bytes, config),
        }
    allocator_fraction = _get_cuda_allocator_fraction(device)
    reserved_bytes = int(torch.cuda.memory_reserved(device))
    return {
        "free_vram_bytes": int(free_bytes),
        "dedicated_vram_bytes": int(total_bytes),
        "allocator_fraction_before": float(allocator_fraction),
        **_compute_vram_budget(
            total_bytes,
            free_bytes,
            config,
            current_reserved_bytes=reserved_bytes,
            allocator_fraction=allocator_fraction,
        ),
    }


def set_il_cuda_allocator_limit(device, total_vram_bytes, budget_bytes):
    """Set a capped PyTorch process fraction; return the exact restore token."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    getter, setter = _cuda_allocator_memory_api()
    total_vram_bytes = max(1, int(total_vram_bytes))
    budget_bytes = max(0, int(budget_bytes))
    try:
        device_index = device.index if device.index is not None else torch.cuda.current_device()
        previous_fraction = float(getter(device_index))
        current_reserved_bytes = int(torch.cuda.memory_reserved(device_index))
        requested_fraction = min(
            previous_fraction,
            float(budget_bytes) / float(total_vram_bytes),
        )
        if requested_fraction * total_vram_bytes < current_reserved_bytes:
            raise RuntimeError(
                "the safe IL CUDA cap is below memory already reserved by this process"
            )
        setter(requested_fraction, device_index)
    except Exception as exc:
        raise RuntimeError(
            "Could not apply the safe IL CUDA allocator cap "
            f"({_fmt_gib(budget_bytes)} process limit): {exc}"
        ) from exc
    return {
        "device": device_index,
        "previous_fraction": previous_fraction,
        "applied_fraction": requested_fraction,
        "total_vram_bytes": total_vram_bytes,
        "budget_bytes": budget_bytes,
    }


def restore_il_cuda_allocator_limit(restore_state):
    if not isinstance(restore_state, dict):
        return
    _, setter = _cuda_allocator_memory_api()
    setter(restore_state["previous_fraction"], restore_state["device"])


@contextmanager
def il_cuda_allocator_limit(device, total_vram_bytes, budget_bytes):
    restore_state = set_il_cuda_allocator_limit(
        device, total_vram_bytes, budget_bytes
    )
    try:
        yield restore_state
    finally:
        restore_il_cuda_allocator_limit(restore_state)


def _build_device_key(config, device):
    props = torch.cuda.get_device_properties(device)
    use_amp = bool(config.get("hardware", {}).get("use_amp", True))
    use_bfloat16 = bool(config.get("hardware", {}).get("use_bfloat16", False))
    return (
        f"{props.name}|cc{props.major}.{props.minor}|vram:{int(props.total_memory)}|"
        f"amp:{int(use_amp)}|bf16:{int(use_bfloat16)}"
    )


def _normalize_runtime_profile(runtime_profile):
    text = str(runtime_profile or "eager").strip().lower()
    if text in {"compiled", "compile", "torch.compile", "torch_compile"}:
        return "compiled"
    return "eager"


def _get_auto_tune_cfg(config):
    """Return the shared top-level auto-tune config."""
    auto_cfg = config.get("auto_tune", {}) or {}
    return auto_cfg if isinstance(auto_cfg, dict) else {}


def _auto_tune_enabled_for(config, target):
    auto_cfg = _get_auto_tune_cfg(config)
    target_key = "use_for_rl" if str(target).strip().lower() == "rl" else "use_for_il"
    return _safe_bool(auto_cfg.get(target_key), True)


def _resolve_cache_path(base_dir, config):
    paths_cfg = config.get("paths", {}) or {}
    auto_cfg = _get_auto_tune_cfg(config)
    rel_path = auto_cfg.get("cache_path")
    if rel_path is None or str(rel_path).strip() == "":
        rel_path = paths_cfg.get("il_auto_tune_cache", "logs/il_auto_tune_cache.yaml")
    rel_path = str(rel_path)
    cache_path = Path(rel_path)
    if cache_path.is_absolute():
        return cache_path
    return Path(base_dir) / cache_path


def _load_cache(cache_path):
    default = {"version": 1, "entries": {}}
    if not cache_path.exists():
        return default

    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except Exception:
        return default

    if not isinstance(data, dict):
        return default
    data.setdefault("version", 1)
    entries = data.get("entries")
    if not isinstance(entries, dict):
        data["entries"] = {}
    return data


def _save_cache(cache_path, data):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=True)


def _ensure_cache_entries(cache):
    entries = cache.get("entries")
    if not isinstance(entries, dict):
        entries = {}
        cache["entries"] = entries
    return entries


def _get_cached_entry_for_device(entries, model_hash, device_key):
    hash_entries = entries.get(model_hash)
    cached_entry = None
    if isinstance(hash_entries, dict):
        maybe_entry = hash_entries.get(device_key)
        if isinstance(maybe_entry, dict):
            cached_entry = maybe_entry
    return cached_entry


def _read_cache_profile(entry, runtime_profile, fallback_to_eager=True):
    if not isinstance(entry, dict):
        return None, None

    requested = _normalize_runtime_profile(runtime_profile)

    def _as_profile_payload(raw, fallback_algo):
        if not isinstance(raw, dict):
            return None
        batch_size = _safe_int(raw.get("batch_size"), 0)
        learning_rate = _safe_float(raw.get("learning_rate"), 0.0)
        if batch_size <= 0 or learning_rate <= 0:
            return None

        payload = {
            "batch_size": int(batch_size),
            "learning_rate": float(learning_rate),
            "estimated_peak_bytes": _safe_int(raw.get("estimated_peak_bytes"), 0) or None,
            "probe_count": _safe_int(raw.get("probe_count"), 0),
            "lr_factor": _safe_float(raw.get("lr_factor", raw.get("lr_scale_factor")), 1.0),
            "lr_mode": raw.get("lr_mode", raw.get("lr_scale_mode")),
            "algo_version": _safe_int(raw.get("algo_version"), fallback_algo),
        }
        for key in (
            "aot_donated_buffer",
            "compile_backend",
            "task_gradient_probe_profile",
            "static_compile_profile",
            "lr_probe_profile",
            "memory_safety_profile",
        ):
            if key in raw:
                payload[key] = raw[key]
        return payload

    fallback_algo = _safe_int(entry.get("algo_version"), 0)
    profiles = entry.get("profiles")
    if isinstance(profiles, dict):
        requested_profile = _as_profile_payload(profiles.get(requested), fallback_algo)
        if requested_profile is not None:
            return requested_profile, requested
        if fallback_to_eager and requested != "eager":
            eager_profile = _as_profile_payload(profiles.get("eager"), fallback_algo)
            if eager_profile is not None:
                return eager_profile, "eager"

    def _flat_profile(profile_key):
        suffix = f"_{profile_key}"
        batch_value = entry.get(f"batch_size{suffix}")
        lr_value = entry.get(f"learning_rate{suffix}")
        if batch_value is None and lr_value is None:
            return None
        raw = {
            "batch_size": batch_value,
            "learning_rate": lr_value,
            "estimated_peak_bytes": entry.get(f"estimated_peak_bytes{suffix}"),
            "probe_count": entry.get(f"probe_count{suffix}"),
            "lr_factor": entry.get(f"lr_factor{suffix}", entry.get(f"lr_scale_factor{suffix}")),
            "lr_mode": entry.get(f"lr_mode{suffix}", entry.get(f"lr_scale_mode{suffix}")),
            "algo_version": entry.get(f"algo_version{suffix}", fallback_algo),
        }
        return _as_profile_payload(raw, fallback_algo)

    requested_flat = _flat_profile(requested)
    if requested_flat is not None:
        return requested_flat, requested

    eager_flat = _flat_profile("eager")
    if fallback_to_eager and requested != "eager" and eager_flat is not None:
        return eager_flat, "eager"

    root_profile = _as_profile_payload(entry, fallback_algo)
    if root_profile is not None and (requested == "eager" or fallback_to_eager):
        return root_profile, "eager"

    return None, None


def _cached_profile_is_usable(
    cached_profile,
    context_label,
    current_budget_bytes=None,
    max_batch_size=None,
    expected_batch_selection=None,
    expected_throughput_tolerance=None,
    expected_aot_donated_buffer=None,
    expected_task_gradient_probe_profile=None,
    expected_static_compile_profile=None,
    expected_lr_probe_profile=None,
    expected_memory_safety_profile=None,
    require_estimated_peak=False,
):
    if not isinstance(cached_profile, dict):
        return False

    cached_batch = _safe_int(cached_profile.get("batch_size"), 0)
    cached_lr = _safe_float(cached_profile.get("learning_rate"), 0.0)
    if cached_batch <= 0 or cached_lr <= 0:
        return False

    if max_batch_size is not None and int(max_batch_size) > 0 and cached_batch > int(max_batch_size):
        print(
            f"{context_label}: cached params skipped "
            f"(batch_size={cached_batch} > max_batch_size={int(max_batch_size)})."
        )
        return False

    cached_algo = _safe_int(cached_profile.get("algo_version"), 0)
    if cached_algo != AUTO_TUNE_ALGO_VERSION:
        print(
            f"{context_label}: cached params skipped "
            f"(algo_version={cached_algo}, expected={AUTO_TUNE_ALGO_VERSION})."
        )
        return False

    if expected_aot_donated_buffer is not None:
        cached_donated_buffer = cached_profile.get("aot_donated_buffer")
        if cached_donated_buffer is not expected_aot_donated_buffer:
            print(
                f"{context_label}: cached params skipped "
                "(AOTAutograd buffer donation setting changed)."
            )
            return False

    if expected_task_gradient_probe_profile is not None:
        if cached_profile.get("task_gradient_probe_profile") != expected_task_gradient_probe_profile:
            print(
                f"{context_label}: cached params skipped "
                "(task-gradient probe profile changed)."
            )
            return False

    if expected_static_compile_profile is not None:
        if cached_profile.get("static_compile_profile") != expected_static_compile_profile:
            print(
                f"{context_label}: cached params skipped "
                "(static compiled batch profile changed)."
            )
            return False

    if expected_lr_probe_profile is not None:
        if cached_profile.get("lr_probe_profile") != expected_lr_probe_profile:
            print(
                f"{context_label}: cached params skipped "
                "(v10 IL learning-rate probe profile changed)."
            )
            return False

    if expected_memory_safety_profile is not None:
        if cached_profile.get("memory_safety_profile") != expected_memory_safety_profile:
            print(
                f"{context_label}: cached params skipped "
                "(IL CUDA memory-safety profile changed)."
            )
            return False

    if expected_batch_selection is not None:
        cached_selection = str(cached_profile.get("batch_selection") or "").strip().lower()
        expected_selection = str(expected_batch_selection or "").strip().lower()
        if cached_selection and cached_selection != expected_selection:
            print(
                f"{context_label}: cached params skipped "
                f"(batch_selection={cached_selection}, expected={expected_selection})."
            )
            return False

    if expected_throughput_tolerance is not None:
        cached_tol = cached_profile.get("throughput_tolerance")
        if cached_tol is not None:
            cached_tol = _safe_float(cached_tol, -1.0)
            expected_tol = _safe_float(expected_throughput_tolerance, -1.0)
            if abs(cached_tol - expected_tol) > 1.0e-6:
                print(
                    f"{context_label}: cached params skipped "
                    f"(throughput_tolerance={cached_tol:.3f}, expected={expected_tol:.3f})."
                )
                return False

    cached_peak = _safe_int(cached_profile.get("estimated_peak_bytes"), 0)
    if require_estimated_peak and cached_peak <= 0:
        print(
            f"{context_label}: cached params skipped "
            "(no measured peak-memory estimate)."
        )
        return False
    if (
        current_budget_bytes is not None
        and current_budget_bytes > 0
        and cached_peak > 0
        and cached_peak > current_budget_bytes
    ):
        print(
            f"{context_label}: cached params skipped "
            f"(cached_peak={_fmt_gib(cached_peak)} > current_budget={_fmt_gib(current_budget_bytes)})."
        )
        return False

    return True


def _write_cache_profile(entry, runtime_profile, profile_payload):
    if not isinstance(entry, dict):
        entry = {}
    if not isinstance(profile_payload, dict):
        return entry

    profile_key = _normalize_runtime_profile(runtime_profile)
    profiles = entry.get("profiles")
    if not isinstance(profiles, dict):
        profiles = {}
    profiles[profile_key] = dict(profile_payload)
    entry["profiles"] = profiles

    suffix = f"_{profile_key}"
    entry[f"batch_size{suffix}"] = int(profile_payload.get("batch_size", 0) or 0)
    entry[f"learning_rate{suffix}"] = float(profile_payload.get("learning_rate", 0.0) or 0.0)
    peak_bytes = profile_payload.get("estimated_peak_bytes")
    entry[f"estimated_peak_bytes{suffix}"] = (
        None if peak_bytes is None else int(peak_bytes)
    )
    entry[f"probe_count{suffix}"] = int(profile_payload.get("probe_count", 0) or 0)
    entry[f"lr_mode{suffix}"] = profile_payload.get("lr_mode")
    entry[f"lr_factor{suffix}"] = float(profile_payload.get("lr_factor", 1.0) or 1.0)
    entry[f"algo_version{suffix}"] = int(
        profile_payload.get("algo_version", AUTO_TUNE_ALGO_VERSION)
    )

    if profile_key == "eager":
        entry["batch_size"] = int(profile_payload.get("batch_size", 0) or 0)
        entry["learning_rate"] = float(profile_payload.get("learning_rate", 0.0) or 0.0)
        entry["estimated_peak_bytes"] = (
            None if peak_bytes is None else int(peak_bytes)
        )
        entry["probe_count"] = int(profile_payload.get("probe_count", 0) or 0)
        entry["lr_mode"] = profile_payload.get("lr_mode")
        entry["lr_factor"] = float(profile_payload.get("lr_factor", 1.0) or 1.0)
        entry["lr_scale_mode"] = profile_payload.get("lr_mode")
        entry["lr_scale_factor"] = float(profile_payload.get("lr_factor", 1.0) or 1.0)
        entry["algo_version"] = int(profile_payload.get("algo_version", AUTO_TUNE_ALGO_VERSION))

    entry["last_runtime_profile"] = profile_key
    return entry


def _is_oom_error(exc):
    pending = [exc]
    seen = set()
    while pending:
        current = pending.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        text = str(current).lower()
        if "out of memory" in text or "cuda error: out of memory" in text:
            return True
        for attribute in ("__cause__", "__context__", "inner_exception", "original_exception"):
            nested = getattr(current, attribute, None)
            if nested is not None:
                pending.append(nested)
    return False


def _clear_probe_state(model, device):
    for param in model.parameters():
        param.grad = None
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()


def _build_il_probe_optimizer(model, config, lr, weight_decay, fused_preferred, optimizer_name):
    probe_model = _unwrap_probe_model(model)
    model_cfg = dict(getattr(probe_model, "model_config", {}) or {})
    il_cfg = config.get("imitation_learning", {}) or {}
    param_groups = build_il_optimizer_param_groups(
        probe_model.named_parameters(),
        lr,
        _safe_float(il_cfg.get("value_head_lr_factor"), 1.0),
        no_decay_bias_norm=bool(
            model_cfg.get(
                "optimizer_no_decay_bias_norm",
                (config.get("model", {}) or {}).get("optimizer_no_decay_bias_norm", False),
            )
        ),
    )
    optimizer_kwargs = {}
    if optimizer_name == "normuon":
        optimizer_kwargs["normuon_axis"] = resolve_il_normuon_axis(
            config, optimizer_name
        )
    return build_chess_optimizer(
        model,
        param_groups,
        optimizer_name=optimizer_name,
        lr=lr,
        weight_decay=weight_decay,
        fused=fused_preferred,
        **optimizer_kwargs,
    )


def _build_synthetic_batch(
    config,
    device,
    batch_size,
    input_planes,
    generator=None,
    include_sparse_policy=False,
    include_reply_policy=False,
    soft_policy_fraction=1.0,
    reply_valid_fraction=1.0,
):
    boards = torch.randn(batch_size, input_planes, 8, 8, device=device, generator=generator)
    boards = boards.to(memory_format=torch.channels_last)

    move_space = int(config.get("imitation_learning", {}).get("probe_action_size", DEFAULT_ACTION_SIZE))
    max_moves = int(config.get("data", {}).get("max_moves_per_game", 200))
    max_moves = max(1, max_moves)

    moves = torch.randint(
        0,
        max(2, move_space),
        (batch_size,),
        device=device,
        dtype=torch.long,
        generator=generator,
    )
    outcomes = torch.randint(
        -1,
        2,
        (batch_size, 1),
        device=device,
        dtype=torch.int32,
        generator=generator,
    ).float()
    total_moves = torch.randint(
        1,
        max_moves + 1,
        (batch_size,),
        device=device,
        dtype=torch.long,
        generator=generator,
    )
    move_indices = (
        torch.rand(batch_size, device=device, generator=generator) * total_moves.float()
    ).long()
    moves_left = (total_moves.float() - move_indices.float()).clamp_min(0.0)

    targets = {
        "moves": moves,
        "values": outcomes,
        "move_indices": move_indices,
        "total_moves": total_moves,
        "moves_left": moves_left,
    }

    if include_sparse_policy:
        # V10 trains its auxiliary policy objectives from empirical sparse
        # targets. Include several supported moves so the soft-policy heads
        # exercise their real non-degenerate loss path during tuning.
        support = 8
        policy_indices = torch.randint(
            0,
            max(2, move_space),
            (batch_size, support),
            device=device,
            dtype=torch.long,
            generator=generator,
        )
        policy_indices[:, 0] = moves
        policy_values = torch.rand(
            (batch_size, support), device=device, generator=generator
        )
        policy_values = policy_values / policy_values.sum(dim=1, keepdim=True).clamp_min(1e-8)
        soft_policy_fraction = max(0.0, min(1.0, float(soft_policy_fraction)))
        if soft_policy_fraction < 1.0:
            row_fraction = torch.arange(batch_size, device=device).float() / max(
                1, batch_size
            )
            soft_rows = row_fraction < soft_policy_fraction
            if batch_size == 1:
                soft_rows.zero_()
            policy_values[~soft_rows] = 0.0
            policy_values[~soft_rows, 0] = 1.0
        targets["policy_indices"] = policy_indices
        targets["policy_values"] = policy_values

    if include_reply_policy:
        targets["reply_action_indices"] = moves.clone()
        targets["reply_target_indices"] = torch.randint(
            0,
            max(2, move_space),
            (batch_size,),
            device=device,
            dtype=torch.long,
            generator=generator,
        )
        reply_valid_fraction = max(0.0, min(1.0, float(reply_valid_fraction)))
        if reply_valid_fraction < 1.0:
            row_fraction = torch.arange(batch_size, device=device).float() / max(
                1, batch_size
            )
            reply_valid_rows = row_fraction < reply_valid_fraction
            if batch_size == 1:
                reply_valid_rows.zero_()
            targets["reply_action_indices"][~reply_valid_rows] = -1

    return boards, targets


def _prepare_v10_probe_aux_inputs(model, targets, reply_loss_weight=0.1):
    """Select the same compact auxiliary rows used by the IL training loop."""
    base_model = _unwrap_probe_model(model)
    model_cfg = dict(getattr(base_model, "model_config", {}) or {})
    metadata_ready = (
        "_il_soft_policy_targets_present" in targets
        and "_il_reply_policy_targets_present" in targets
    )
    soft_enabled = (
        float(model_cfg.get("soft_policy_loss_weight", 0.25)) > 0.0
        and targets.get("policy_indices") is not None
        and targets.get("policy_values") is not None
        and (
            not metadata_ready
            or bool(targets.get("_il_soft_policy_targets_present", False))
        )
    )
    reply_enabled = (
        str(model_cfg.get("reply_policy_head_id", ""))
        == "action_conditioned_spatial_v1"
        and float(reply_loss_weight) > 0.0
        and targets.get("reply_action_indices") is not None
        and targets.get("reply_target_indices") is not None
        and (
            not metadata_ready
            or bool(targets.get("_il_reply_policy_targets_present", False))
        )
    )
    prepared_targets = (
        targets
        if metadata_ready
        else _prepare_il_aux_row_metadata(
            targets,
            include_soft_policy=soft_enabled,
            include_reply_policy=reply_enabled,
        )
    )
    training_kwargs = {"include_soft_policy": soft_enabled}
    if soft_enabled:
        training_kwargs["soft_policy_row_indices"] = prepared_targets[
            "_il_soft_policy_row_indices"
        ]
        if torch.is_tensor(training_kwargs["soft_policy_row_indices"]):
            training_kwargs["soft_policy_row_indices"] = training_kwargs[
                "soft_policy_row_indices"
            ].to(device=targets["policy_indices"].device, non_blocking=True)
    if reply_enabled:
        training_kwargs["reply_action_indices"] = prepared_targets[
            "reply_action_indices"
        ]
        training_kwargs["reply_policy_row_indices"] = prepared_targets[
            "_il_reply_policy_row_indices"
        ]
        if torch.is_tensor(training_kwargs["reply_policy_row_indices"]):
            training_kwargs["reply_policy_row_indices"] = training_kwargs[
                "reply_policy_row_indices"
            ].to(device=targets["reply_action_indices"].device, non_blocking=True)
    return prepared_targets, training_kwargs


def _unwrap_probe_model(model):
    """Return the underlying module when a compile/distribution wrapper is used."""
    current = model
    seen = set()
    while id(current) not in seen:
        seen.add(id(current))
        wrapped = getattr(current, "_orig_mod", None)
        if wrapped is None:
            wrapped = getattr(current, "module", None)
        if wrapped is None and getattr(current, "_il_joint_objective", False):
            wrapped = getattr(current, "model", None)
        if wrapped is None:
            break
        current = wrapped
    return current


def _unwrap_joint_training_objective(model):
    current = model
    seen = set()
    while id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, ILTrainingObjective):
            return current
        wrapped = getattr(current, "_orig_mod", None)
        if wrapped is None:
            wrapped = getattr(current, "module", None)
        if wrapped is None:
            break
        current = wrapped
    return None


def _supports_training_aux_probe(model):
    return bool(getattr(_unwrap_probe_model(model), "supports_training_aux", False))


def _v10_probe_loss(
    model,
    training_outputs,
    targets,
    criterion,
    reply_loss_weight=0.1,
    return_task_objectives=False,
    return_main_policy_loss=False,
):
    """Compute the same supervised and auxiliary objectives used by v10 IL."""
    if not isinstance(training_outputs, dict):
        raise TypeError("v10 auto-tune expects a training-aux output mapping")
    base_model = _unwrap_probe_model(model)
    model_cfg = dict(getattr(base_model, "model_config", {}) or {})
    soft_weight = float(model_cfg.get("soft_policy_loss_weight", 0.25))
    bn_weight = float(model_cfg.get("bn_head_loss_weight", 0.8))
    include_bn_branch = bn_weight > 0.0
    required = {"main"}
    if include_bn_branch:
        required.add("bn")
    if (
        soft_weight > 0.0
        and targets.get("_il_soft_policy_targets_present", False)
    ):
        required.add("soft_policy")
        if include_bn_branch:
            required.add("bn_soft_policy")
    missing = sorted(required.difference(training_outputs))
    if missing:
        raise TypeError(f"v10 auto-tune output is missing keys: {missing}")

    def predictions(branch):
        return {
            "policy": branch[0],
            "value": branch[1],
            "moves_left": branch[2],
        }

    main_loss, main_parts = criterion(
        predictions(training_outputs["main"]), targets, include_scalar_metrics=True
    )
    if include_bn_branch:
        bn_loss, bn_parts = criterion(
            predictions(training_outputs["bn"]),
            targets,
            include_scalar_metrics=False,
        )
    else:
        bn_loss = main_loss.new_zeros(())
        bn_parts = main_parts
    reply_head_enabled = (
        str(model_cfg.get("reply_policy_head_id", ""))
        == "action_conditioned_spatial_v1"
    )
    reply_weight = float(reply_loss_weight) if reply_head_enabled else 0.0
    action_size = int(getattr(base_model, "ACTION_SIZE", DEFAULT_ACTION_SIZE))
    main_weight = 1.0 - bn_weight
    objective_loss = main_loss * main_weight + bn_loss * bn_weight
    policy_objective = (
        main_parts["_policy_objective"] * main_weight
        + bn_parts["_policy_objective"] * bn_weight
    )
    value_objective = (
        main_parts["_value_objective"] * main_weight
        + bn_parts["_value_objective"] * bn_weight
    )

    if (
        soft_weight > 0.0
        and targets.get("policy_indices") is not None
        and targets.get("policy_values") is not None
    ):
        row_indices = targets["_il_soft_policy_row_indices"]
        if row_indices is not None:
            row_indices = row_indices.to(
                device=training_outputs["soft_policy"].device, dtype=torch.long
            )
        row_count = int(targets["_il_soft_policy_row_count"])
        soft_logits = training_outputs["soft_policy"][:row_count]
        bn_soft_logits = (
            training_outputs["bn_soft_policy"][:row_count]
            if include_bn_branch
            else None
        )
        if row_count > 0:
            if row_indices is None:
                sparse_target = (
                    targets["policy_indices"], targets["policy_values"]
                )
                row_weights = targets.get(
                    "policy_sample_weight", targets.get("sample_weight")
                )
            else:
                active_rows = row_indices[:row_count]
                sparse_target = (
                    targets["policy_indices"].index_select(0, active_rows),
                    targets["policy_values"].index_select(0, active_rows),
                )
                row_weights = targets.get(
                    "policy_sample_weight", targets.get("sample_weight")
                )
                if row_weights is not None:
                    row_weights = row_weights.index_select(0, active_rows)
            temperature = float(model_cfg.get("soft_policy_temperature", 4.0))
            prepared_soft_target = prepare_legal_masked_soft_policy_target(
                soft_logits,
                sparse_target,
                row_weights=row_weights,
                temperature=temperature,
            )
            main_soft_loss, _, _ = legal_masked_soft_policy_loss_from_prepared(
                soft_logits, prepared_soft_target
            )
            if include_bn_branch:
                bn_soft_loss, _, _ = legal_masked_soft_policy_loss_from_prepared(
                    bn_soft_logits, prepared_soft_target,
                )
        else:
            main_soft_loss = soft_logits.sum()
            if include_bn_branch:
                bn_soft_loss = bn_soft_logits.sum()
        if include_bn_branch:
            soft_loss = main_soft_loss * main_weight + bn_soft_loss * bn_weight
        else:
            soft_loss = main_soft_loss
        objective_loss = objective_loss + soft_loss * soft_weight
        policy_objective = policy_objective + soft_loss * soft_weight

    reply_logits = training_outputs.get("reply_policy")
    reply_action_indices = targets.get("reply_action_indices")
    reply_target_indices = targets.get("reply_target_indices")
    if (
        reply_head_enabled
        and reply_weight > 0.0
        and reply_action_indices is not None
        and reply_target_indices is not None
    ):
        if reply_logits is None:
            raise TypeError("v10 reply-head probe did not return reply_policy logits")
        row_indices = targets["_il_reply_policy_row_indices"]
        if row_indices is not None:
            row_indices = row_indices.to(device=reply_logits.device, dtype=torch.long)
        row_count = int(targets["_il_reply_policy_row_count"])
        if row_count > 0:
            # Reply metadata pads compacted rows by repeating the last active
            # row, with real rows occupying this prefix. Match the production
            # row mask by dropping the padded logits before CE.
            reply_logits = reply_logits[:row_count]
            active_targets = (
                reply_target_indices
                if row_indices is None
                else reply_target_indices.index_select(0, row_indices[:row_count])
            )
            reply_ce_sum = torch.nn.functional.cross_entropy(
                reply_logits.float(), active_targets, reduction="sum"
            )
            reply_loss = reply_ce_sum / float(row_count)
        else:
            reply_loss = reply_logits.sum()
        objective_loss = objective_loss + reply_loss * reply_weight

    if return_task_objectives:
        return objective_loss, policy_objective, value_objective
    if return_main_policy_loss:
        return objective_loss, float(main_parts["policy"])
    return objective_loss


def _probe_training_loss(
    model,
    criterion,
    boards,
    targets,
    use_amp,
    amp_dtype,
    config=None,
    return_task_objectives=False,
    return_main_policy_loss=False,
):
    """Run one deployment-compatible or full v10 training objective probe."""
    if _unwrap_joint_training_objective(model) is not None:
        if use_amp and boards.device.type == "cuda" and boards.dtype != amp_dtype:
            boards = boards.to(dtype=amp_dtype)
        prepared_targets = targets
        if _supports_training_aux_probe(model):
            reply_loss_weight = float(
                ((config or {}).get("imitation_learning", {}) or {}).get(
                    "reply_head_loss_weight", 0.1
                )
            )
            prepared_targets, _ = _prepare_v10_probe_aux_inputs(
                model, targets, reply_loss_weight=reply_loss_weight
            )
        soft_rows = prepared_targets.get("_il_soft_policy_row_indices")
        soft_mask = prepared_targets.get("_il_soft_policy_row_mask")
        reply_rows = prepared_targets.get("_il_reply_policy_row_indices")
        reply_mask = prepared_targets.get("_il_reply_policy_row_mask")
        model_cfg = dict(getattr(_unwrap_probe_model(model), "model_config", {}) or {})
        tensor_targets = {
            key: value
            for key, value in prepared_targets.items()
            if not key.startswith("_il_")
        }
        prepared_soft_target = (
            prepare_il_soft_policy_objective_target(
                tensor_targets,
                soft_rows,
                soft_mask,
                float(model_cfg.get("soft_policy_temperature", 4.0)),
            )
            if float(model_cfg.get("soft_policy_loss_weight", 0.25)) > 0.0
            else None
        )
        device = boards.device
        row_values = (soft_rows, prepared_soft_target, reply_rows, reply_mask)
        row_values = tuple(
            value.to(device=device, non_blocking=True) if torch.is_tensor(value) else value
            for value in row_values
        )
        outputs = model(boards, tensor_targets, *row_values)
        if return_main_policy_loss:
            return outputs[0], outputs[4]["policy"]
        if return_task_objectives:
            return outputs[0], outputs[5], outputs[6]
        return outputs[0]

    if _supports_training_aux_probe(model):
        base_model = _unwrap_probe_model(model)
        model_cfg = dict(getattr(base_model, "model_config", {}) or {})
        il_cfg = (config or {}).get("imitation_learning", {}) or {}
        reply_loss_weight = float(il_cfg.get("reply_head_loss_weight", 0.1))
        targets, training_kwargs = _prepare_v10_probe_aux_inputs(
            model, targets, reply_loss_weight=reply_loss_weight
        )
        outputs = model(
            boards,
            apply_log_softmax=False,
            return_moves_left=True,
            return_training_aux=True,
            dropout_profile="il",
            include_bn_branch=(
                float(model_cfg.get("bn_head_loss_weight", 0.8)) > 0.0
            ),
            **training_kwargs,
        )
        return _v10_probe_loss(
            model,
            outputs,
            targets,
            criterion,
            reply_loss_weight=reply_loss_weight,
            return_task_objectives=return_task_objectives,
            return_main_policy_loss=return_main_policy_loss,
        )

    policy_pred, value_pred, moves_left_pred = model(
        boards,
        apply_log_softmax=False,
        return_moves_left=True,
    )
    predictions = {
        "policy": policy_pred,
        "value": value_pred,
        "moves_left": moves_left_pred,
    }
    loss, loss_parts = criterion(predictions, targets)
    if return_task_objectives:
        return loss, loss_parts["_policy_objective"], loss_parts["_value_objective"]
    return loss


def _inductor_without_donated_buffers(graph_module, example_inputs):
    from torch._dynamo.backends.registry import lookup_backend

    with torch._functorch.config.patch(donated_buffer=False):
        return lookup_backend("inductor")(graph_module, example_inputs)


def _cudagraphs_without_donated_buffers(graph_module, example_inputs):
    from torch._dynamo.backends.registry import lookup_backend

    with torch._functorch.config.patch(donated_buffer=False):
        return lookup_backend("cudagraphs")(graph_module, example_inputs)


def compile_il_joint_objectives(model, config, backend_name="default"):
    """Compile train/eval graphs and the opt-in retained-gradient graph."""
    backend_name = str(backend_name).strip().lower()
    if backend_name not in {"default", "inductor", "cudagraphs"}:
        raise ValueError(f"Unsupported IL joint compile backend: {backend_name!r}")

    train_objective = ILTrainingObjective(model, config)
    evaluation_objective = ILEvaluationObjective(model, config)
    diagnostic_objective = (
        ILTrainingObjective(model, config)
        if _task_gradient_probe_enabled(config)
        else None
    )
    if backend_name == "cudagraphs":
        compiled_train = torch.compile(train_objective, backend="cudagraphs", dynamic=None)
        compiled_eval = torch.compile(evaluation_objective, backend="cudagraphs", dynamic=None)
        diagnostic_backend = _cudagraphs_without_donated_buffers
    else:
        # The main IL batch is fixed by drop_last, but v10's soft-policy and
        # reply-policy row tensors are padded to data-dependent 128-row buckets.
        # Let Dynamo generalize those changed dimensions after the first shape
        # change instead of compiling a static graph for each bucket until its
        # cache limit forces eager execution.
        compiled_train = torch.compile(train_objective, mode="default", dynamic=None)
        compiled_eval = torch.compile(evaluation_objective, mode="default", dynamic=None)
        diagnostic_backend = _inductor_without_donated_buffers
    compiled_diagnostic = (
        torch.compile(
            diagnostic_objective,
            backend=diagnostic_backend,
            dynamic=None,
        )
        if diagnostic_objective is not None
        else None
    )
    return compiled_train, compiled_diagnostic, compiled_eval


def _joint_objective_inputs(model, config, boards, targets):
    """Return tensor-only target inputs and compact-row metadata for one IL step."""
    if _supports_training_aux_probe(model):
        model_cfg = dict(getattr(_unwrap_probe_model(model), "model_config", {}) or {})
        il_cfg = config.get("imitation_learning", {}) or {}
        targets = _prepare_il_aux_row_metadata(
            targets,
            include_soft_policy=float(model_cfg.get("soft_policy_loss_weight", 0.25)) > 0.0,
            include_reply_policy=(
                str(model_cfg.get("reply_policy_head_id", ""))
                == "action_conditioned_spatial_v1"
                and float(il_cfg.get("reply_head_loss_weight", 0.1)) > 0.0
            ),
        )
        soft_rows = targets.get("_il_soft_policy_row_indices")
        soft_mask = targets.get("_il_soft_policy_row_mask")
        reply_rows = targets.get("_il_reply_policy_row_indices")
        reply_mask = targets.get("_il_reply_policy_row_mask")
    else:
        soft_rows = soft_mask = reply_rows = reply_mask = None
    clean_targets = {key: value for key, value in targets.items() if not key.startswith("_il_")}
    model_cfg = dict(getattr(_unwrap_probe_model(model), "model_config", {}) or {})
    prepared_soft_target = (
        prepare_il_soft_policy_objective_target(
            clean_targets,
            soft_rows,
            soft_mask,
            float(model_cfg.get("soft_policy_temperature", 4.0)),
        )
        if float(model_cfg.get("soft_policy_loss_weight", 0.25)) > 0.0
        else None
    )
    return clean_targets, soft_rows, prepared_soft_target, reply_rows, reply_mask


def validate_joint_il_compile_path(
    model,
    compiled_train,
    compiled_diagnostic,
    compiled_eval,
    config,
    device,
    batch_sizes,
    use_amp,
    use_bfloat16,
):
    """Validate actual joint train, retained-gradient, and validation graphs."""
    from src.training.il.trainer import (
        _il_retained_gradient_runtime_context,
        _task_gradient_probe,
    )

    base_model = _unwrap_probe_model(model)
    sizes = list(dict.fromkeys(max(1, int(size)) for size in batch_sizes)) or [1]
    state_snapshot = _snapshot_model_state_cpu(base_model)
    module_modes = [(module, bool(module.training)) for module in base_model.modules()]
    parameter_grads = [(parameter, parameter.grad) for parameter in base_model.parameters()]
    cpu_rng_state = torch.get_rng_state().clone()
    cuda_rng_states = torch.cuda.get_rng_state_all() if device.type == "cuda" else None
    amp_dtype = torch.bfloat16 if use_bfloat16 else torch.float16
    amp_enabled = bool(use_amp and device.type == "cuda")
    generator = torch.Generator(device=device)
    generator.manual_seed(20261119)
    model_cfg = dict(getattr(base_model, "model_config", {}) or {})
    il_cfg = dict(config.get("imitation_learning", {}) or {})
    reply_enabled = str(model_cfg.get("reply_policy_head_id", "")) == "action_conditioned_spatial_v1"
    probe_config = dict(config)
    probe_config["imitation_learning"] = dict(il_cfg)
    probe_config["imitation_learning"]["probe_action_size"] = int(
        getattr(base_model, "ACTION_SIZE", DEFAULT_ACTION_SIZE)
    )
    results = []
    try:
        for batch_size in sizes:
            boards, raw_targets = _build_synthetic_batch(
                config=probe_config,
                device=device,
                batch_size=batch_size,
                input_planes=int(getattr(base_model, "input_planes", 16)),
                generator=generator,
                include_sparse_policy=_supports_training_aux_probe(base_model),
                include_reply_policy=reply_enabled,
                soft_policy_fraction=0.125,
                reply_valid_fraction=0.875,
            )
            # Match the real collate path (FP16 host boards, then the trainer's
            # configured AMP cast before invoking the compiled objective).
            boards = boards.to(dtype=torch.float16 if amp_enabled else torch.float32)
            if amp_enabled and boards.dtype != amp_dtype:
                boards = boards.to(dtype=amp_dtype)
            targets, soft_rows, prepared_soft_target, reply_rows, reply_mask = _joint_objective_inputs(
                base_model, probe_config, boards, raw_targets
            )
            if soft_rows is not None:
                soft_rows = soft_rows.to(device=device, dtype=torch.long)
            if reply_rows is not None:
                reply_rows = reply_rows.to(device=device, dtype=torch.long)
            if reply_mask is not None:
                reply_mask = reply_mask.to(device=device, dtype=torch.bool)

            with torch.inference_mode(), torch.amp.autocast(
                "cuda", enabled=amp_enabled, dtype=amp_dtype
            ):
                base_model.eval()
                eval_loss, *_ = compiled_eval(boards, targets)
            if not bool(torch.isfinite(eval_loss).all().item()):
                raise RuntimeError(f"IL compiled model+loss validation produced non-finite eval loss at batch {batch_size}")

            objective_paths = [(compiled_train, False)]
            if compiled_diagnostic is not None:
                objective_paths.insert(0, (compiled_diagnostic, True))
            for objective, retained in objective_paths:
                base_model.train()
                for parameter in base_model.parameters():
                    parameter.grad = None
                with torch.enable_grad(), torch.amp.autocast(
                    "cuda", enabled=amp_enabled, dtype=amp_dtype
                ):
                    outputs = objective(
                        boards,
                        targets,
                        soft_rows,
                        prepared_soft_target,
                        reply_rows,
                        reply_mask,
                    )
                    loss, policy_objective, value_objective = outputs[0], outputs[5], outputs[6]
                    if not bool(torch.isfinite(loss.detach()).all().item()):
                        raise RuntimeError(f"IL compiled model+loss validation produced non-finite train loss at batch {batch_size}")
                if retained:
                    with _il_retained_gradient_runtime_context():
                        _task_gradient_probe(policy_objective, value_objective, base_model)
                        loss.backward()
                else:
                    loss.backward()
                if not any(parameter.grad is not None for parameter in base_model.parameters()):
                    raise RuntimeError("IL joint compile validation produced no model gradients")
                if any(
                    parameter.grad is not None
                    and not bool(torch.isfinite(parameter.grad).all().item())
                    for parameter in base_model.parameters()
                ):
                    raise RuntimeError("IL joint compile validation produced non-finite model gradients")
                if _supports_training_aux_probe(base_model):
                    policy_layer = getattr(base_model, "policy_logits_conv", None)
                    policy_bias = getattr(policy_layer, "bias", None)
                    policy_bias_grad = getattr(policy_bias, "grad", None)
                    if policy_bias_grad is None:
                        raise RuntimeError(
                            "IL joint compile validation produced no main policy-bias gradient"
                        )
                    bias_grad = policy_bias_grad.detach().float()
                    bias_sum = float(bias_grad.sum().item())
                    bias_l1 = float(bias_grad.abs().sum().item())
                    bias_ratio = abs(bias_sum) / max(bias_l1, 1.0e-12)
                    if (
                        not math.isfinite(bias_sum)
                        or not math.isfinite(bias_l1)
                        or (
                            bias_ratio > IL_STABILITY_MAX_POLICY_BIAS_GRAD_SUM_RATIO
                            and abs(bias_sum) > IL_STABILITY_MIN_POLICY_BIAS_GRAD_SUM_ABS
                        )
                    ):
                        raise RuntimeError(
                            "IL joint compile validation violated main policy-bias "
                            "cross-entropy gradient conservation: "
                            f"sum={bias_sum:.6g}, l1={bias_l1:.6g}, "
                            f"ratio={bias_ratio:.6g}."
                        )
                results.append({"batch_size": batch_size, "diagnostic": retained, "loss": float(loss.detach().float().item())})
        return results
    finally:
        base_model.load_state_dict(state_snapshot, strict=True)
        for module, was_training in module_modes:
            module.training = was_training
        for parameter, prior_grad in parameter_grads:
            parameter.grad = prior_grad
        torch.set_rng_state(cpu_rng_state)
        if cuda_rng_states is not None:
            torch.cuda.set_rng_state_all(cuda_rng_states)


def _probe_peak_bytes(
    model,
    config,
    device,
    batch_size,
    use_amp,
    use_bfloat16,
    include_task_gradient_diagnostics=False,
):
    """
    Run one realistic synthetic train step and return peak VRAM stats.

    Includes:
    - model forward/backward
    - real IL CombinedLoss computation
    - one AdamW step (allocates optimizer states)
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")

    amp_dtype = torch.bfloat16 if use_bfloat16 else torch.float16
    fused_adamw = bool(device.type == "cuda" and torch.cuda.is_available())
    optimizer_name = normalize_optimizer_name(
        (config.get("imitation_learning", {}) or {}).get("optimizer", "adamw")
    )
    v10_training_aux = _supports_training_aux_probe(model)
    criterion = CombinedLoss(
        config,
        capture_task_objectives=(v10_training_aux or include_task_gradient_diagnostics),
    )
    probe_optimizer = None

    boards = None
    policy_pred = None
    value_pred = None
    moves_left_pred = None
    moves = None
    outcomes = None
    move_indices = None
    total_moves = None
    moves_left = None
    predictions = None
    targets = None
    loss = None
    gradient_check = None
    policy_objective = None
    value_objective = None
    was_training = model.training

    try:
        model.train()
        _clear_probe_state(model, device)
        probe_optimizer = _build_il_probe_optimizer(
            model=model,
            config=config,
            lr=0.0,
            weight_decay=0.0,
            fused_preferred=fused_adamw,
            optimizer_name=optimizer_name,
        )
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

        input_planes = int(getattr(_unwrap_probe_model(model), "input_planes", 16))
        probe_base_model = _unwrap_probe_model(model)
        probe_model_cfg = dict(getattr(probe_base_model, "model_config", {}) or {})
        reply_head_enabled = (
            str(probe_model_cfg.get("reply_policy_head_id", ""))
            == "action_conditioned_spatial_v1"
        )
        boards, synthetic_targets = _build_synthetic_batch(
            config=config,
            device=device,
            batch_size=batch_size,
            input_planes=input_planes,
            include_sparse_policy=v10_training_aux,
            include_reply_policy=reply_head_enabled,
        )
        targets = synthetic_targets
        if v10_training_aux:
            reply_loss_weight = float(
                (config.get("imitation_learning", {}) or {}).get(
                    "reply_head_loss_weight", 0.1
                )
            )
            targets, _ = _prepare_v10_probe_aux_inputs(
                model, targets, reply_loss_weight=reply_loss_weight
            )

        torch.cuda.synchronize(device)
        step_start = time.perf_counter()
        with torch.enable_grad():
            probe_optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                probe_result = _probe_training_loss(
                    model,
                    criterion,
                    boards,
                    targets,
                    use_amp,
                    amp_dtype,
                    config=config,
                    return_task_objectives=include_task_gradient_diagnostics,
                )
                if include_task_gradient_diagnostics:
                    loss, policy_objective, value_objective = probe_result
                else:
                    loss = probe_result
            if include_task_gradient_diagnostics:
                from src.training.il.trainer import (
                    _il_retained_gradient_runtime_context,
                    _task_gradient_probe,
                )

                with _il_retained_gradient_runtime_context():
                    _task_gradient_probe(policy_objective, value_objective, model)
                    loss.backward()
            else:
                loss.backward()
            gradient_check = None
            if v10_training_aux and batch_size == 1:
                probe_bn_enabled = float(
                    probe_model_cfg.get("bn_head_loss_weight", 0.8)
                ) > 0.0
                required_prefixes = []
                if probe_bn_enabled:
                    required_prefixes.extend(
                        (
                            "training_trunk_bn.",
                            "bn_policy_conv.",
                            "bn_policy_global_bias.",
                            "bn_policy_logits_conv.",
                            "bn_value_conv.",
                            "bn_value_norm_flat.",
                            "bn_value_fc1.",
                            "bn_value_fc2.",
                            "bn_moves_left_fc1.",
                            "bn_moves_left_norm.",
                            "bn_moves_left_fc2.",
                        )
                    )
                if float(probe_model_cfg.get("soft_policy_loss_weight", 0.25)) > 0.0:
                    if probe_bn_enabled:
                        required_prefixes.append("bn_soft_policy_logits_conv.")
                    required_prefixes.append("soft_policy_logits_conv.")
                if (
                    str(probe_model_cfg.get("reply_policy_head_id", ""))
                    == "action_conditioned_spatial_v1"
                    and float(
                        (config.get("imitation_learning", {}) or {}).get(
                            "reply_head_loss_weight", 0.1
                        )
                    ) > 0.0
                ):
                    required_prefixes.extend((
                        "reply_action_embedding.",
                        "reply_spatial_projection.",
                        "reply_state_projection.",
                        "reply_action_projection.",
                        "reply_marker_fusion.",
                        "reply_policy_projection.",
                    ))
                checked = [
                    (name, parameter)
                    for name, parameter in _unwrap_probe_model(model).named_parameters()
                    if parameter.requires_grad
                    and any(name.startswith(prefix) for prefix in required_prefixes)
                ]
                missing = [name for name, parameter in checked if parameter.grad is None]
                if missing:
                    raise RuntimeError(
                        "v10 auto-tune did not produce gradients for training-only "
                        f"parameters: {missing[:8]}"
                    )
                gradient_check = {
                    "required_parameter_tensors": len(checked),
                    "gradient_parameter_tensors": len(checked) - len(missing),
                    "missing": missing,
                }
            probe_optimizer.step()

        torch.cuda.synchronize(device)
        elapsed_s = max(1.0e-9, time.perf_counter() - step_start)
        peak_allocated_bytes = int(torch.cuda.max_memory_allocated(device))
        peak_reserved_bytes = int(torch.cuda.max_memory_reserved(device))
        return {
            "ok": True,
            "oom": False,
            "peak_allocated_bytes": peak_allocated_bytes,
            "peak_reserved_bytes": peak_reserved_bytes,
            "elapsed_s": float(elapsed_s),
            "samples_per_second": float(batch_size) / float(elapsed_s),
            "training_aux_gradient_check": gradient_check,
            "error": None,
        }
    except Exception as exc:
        if _is_oom_error(exc):
            return {
                "ok": False,
                "oom": True,
                "peak_allocated_bytes": None,
                "peak_reserved_bytes": None,
                "error": str(exc),
            }
        raise
    finally:
        del (
            boards,
            policy_pred,
            value_pred,
            moves_left_pred,
            moves,
            outcomes,
            move_indices,
            total_moves,
            moves_left,
            predictions,
            targets,
            loss,
            policy_objective,
            value_objective,
            criterion,
            probe_optimizer,
        )
        _clear_probe_state(model, device)
        if not was_training:
            model.eval()


def _round_batch(batch_size, round_to):
    if round_to <= 1:
        return max(1, int(batch_size))
    return max(1, (int(batch_size) // int(round_to)) * int(round_to))


def _select_throughput_candidate(throughput_candidates, batch_selection, throughput_tolerance):
    if not throughput_candidates:
        return None, "no_candidates"

    best_sps = max(float(item["samples_per_second"]) for item in throughput_candidates)
    floor_sps = best_sps * (1.0 - float(throughput_tolerance))
    close = [
        item for item in throughput_candidates
        if float(item["samples_per_second"]) >= floor_sps
    ]
    if not close:
        return None, "no_near_best_candidates"

    if batch_selection == "balanced":
        return min(close, key=lambda item: int(item["batch_size"])), "smallest_near_best"

    return max(close, key=lambda item: int(item["batch_size"])), "largest_near_best"


def _find_max_batch_size(model, config, device, budget_info, diagnostic_model=None):
    il_cfg = config.get("imitation_learning", {}) or {}
    auto_cfg = _get_auto_tune_cfg(config)
    run_task_gradient_probe = _task_gradient_probe_enabled(config)
    retained_gradient_model = diagnostic_model if diagnostic_model is not None else model

    use_amp = bool(config.get("hardware", {}).get("use_amp", True))
    use_bfloat16 = bool(config.get("hardware", {}).get("use_bfloat16", False))

    configured_batch = max(1, _safe_int(il_cfg.get("batch_size"), 1024))
    min_batch = max(1, _safe_int(auto_cfg.get("min_batch_size"), 64))
    max_batch_default = max(32768, configured_batch * 4)
    max_batch = max(min_batch, _safe_int(auto_cfg.get("max_batch_size"), max_batch_default))
    batch_round_to = max(1, _safe_int(auto_cfg.get("batch_round_to"), 64))
    search_step = max(1, int(batch_round_to))
    if search_step > 1:
        max_batch = max(search_step, _round_batch(max_batch, search_step))

    budget_bytes = int(budget_info.get("budget_bytes") or 0)
    probe_peak_metric = str(auto_cfg.get("probe_peak_metric", "reserved")).strip().lower()
    if probe_peak_metric not in {"allocated", "reserved"}:
        probe_peak_metric = "reserved"
    probe_to_train_multiplier = _safe_float(auto_cfg.get("probe_to_train_multiplier"), 1.08)
    probe_to_train_multiplier = max(1.0, min(2.0, probe_to_train_multiplier))
    batch_selection = str(auto_cfg.get("batch_selection", "throughput")).strip().lower()
    if batch_selection not in {"max", "throughput", "balanced"}:
        batch_selection = "throughput"
    throughput_candidate_count = max(3, min(12, _safe_int(auto_cfg.get("throughput_candidate_count"), 6)))
    throughput_tolerance = _safe_float(auto_cfg.get("throughput_tolerance"), 0.02)
    throughput_tolerance = max(0.0, min(0.20, throughput_tolerance))

    probe_fit_cache = {}
    probe_effective_peak_cache = {}
    probe_throughput_cache = {}
    probe_diagnostic_peak_cache = {}
    probe_error_cache = {}

    def fits(batch_size):
        batch_size = max(1, int(batch_size))
        cached = probe_fit_cache.get(batch_size)
        if cached is not None:
            return cached

        print(
            f"  IL CUDA memory probe: batch_size={batch_size}, "
            f"cap={_fmt_gib(budget_bytes)}."
        )
        probe = _probe_peak_bytes(
            model=model,
            config=config,
            device=device,
            batch_size=batch_size,
            use_amp=use_amp,
            use_bfloat16=use_bfloat16,
        )
        if not probe["ok"]:
            probe_fit_cache[batch_size] = False
            probe_effective_peak_cache[batch_size] = None
            probe_diagnostic_peak_cache[batch_size] = None
            probe_error_cache[batch_size] = probe.get("error")
            return False

        if probe_peak_metric == "allocated":
            base_peak = int(probe["peak_allocated_bytes"] or 0)
        else:
            base_peak = int(probe["peak_reserved_bytes"] or 0)

        diagnostic_peak = 0
        if run_task_gradient_probe:
            diagnostic_probe = _probe_peak_bytes(
                model=retained_gradient_model,
                config=config,
                device=device,
                batch_size=batch_size,
                use_amp=use_amp,
                use_bfloat16=use_bfloat16,
                include_task_gradient_diagnostics=True,
            )
            if not diagnostic_probe["ok"]:
                probe_fit_cache[batch_size] = False
                probe_effective_peak_cache[batch_size] = None
                probe_diagnostic_peak_cache[batch_size] = None
                probe_error_cache[batch_size] = diagnostic_probe.get("error")
                return False
            if probe_peak_metric == "allocated":
                diagnostic_peak = int(diagnostic_probe["peak_allocated_bytes"] or 0)
            else:
                diagnostic_peak = int(diagnostic_probe["peak_reserved_bytes"] or 0)
            base_peak = max(base_peak, diagnostic_peak)
        probe_diagnostic_peak_cache[batch_size] = diagnostic_peak or None

        effective_peak = int(float(base_peak) * probe_to_train_multiplier)
        fits_budget = effective_peak <= budget_bytes

        probe_fit_cache[batch_size] = fits_budget
        probe_effective_peak_cache[batch_size] = effective_peak
        probe_throughput_cache[batch_size] = float(probe.get("samples_per_second", 0.0) or 0.0)
        return fits_budget

    if not fits(1):
        reason = probe_error_cache.get(1)
        suffix = f" Probe detail: {reason}" if reason else ""
        raise RuntimeError(
            "IL auto-tune could not validate even batch_size=1 within the safe "
            f"CUDA allocator cap ({_fmt_gib(budget_bytes)}).{suffix} "
            "Free GPU memory or reduce the model/input footprint before retrying."
        )

    raw_best_batch = 1

    # Fast search: probe rounded units (batch_round_to) + warm start near configured batch.
    # This cuts probe count versus full integer binary search while keeping robust fit checks.
    if search_step > 1 and not fits(search_step):
        # If even first rounded step does not fit, binary-search the tiny range [1, step-1].
        low = 1
        high = search_step - 1
        while low < high:
            mid = (low + high + 1) // 2
            if fits(mid):
                low = mid
            else:
                high = mid - 1
        raw_best_batch = int(low)
    else:
        max_units = max(1, int(max_batch // search_step))
        low_units = 1
        high_units = max_units

        warm_units = max(1, min(max_units, int(configured_batch // search_step)))
        if warm_units > 1:
            warm_batch = int(warm_units * search_step)
            if fits(warm_batch):
                low_units = warm_units

                # Find upper region quickly (galloping) starting from configured batch.
                probe_units = min(
                    max_units,
                    max(warm_units + 1, (3 * warm_units + 1) // 2),
                )
                if probe_units > low_units:
                    if fits(int(probe_units * search_step)):
                        low_units = probe_units
                        while low_units < max_units:
                            next_units = min(
                                max_units,
                                max(low_units + 1, (3 * low_units + 1) // 2),
                            )
                            if next_units <= low_units:
                                break
                            if fits(int(next_units * search_step)):
                                low_units = next_units
                            else:
                                high_units = max(low_units, next_units - 1)
                                break
                    else:
                        high_units = max(low_units, probe_units - 1)
            else:
                high_units = max(1, min(high_units, warm_units - 1))

        if low_units < high_units:
            while low_units < high_units:
                mid_units = (low_units + high_units + 1) // 2
                mid_batch = int(mid_units * search_step)
                if fits(mid_batch):
                    low_units = mid_units
                else:
                    high_units = mid_units - 1

        raw_best_batch = int(low_units * search_step)

    rounded_batch = _round_batch(raw_best_batch, batch_round_to)
    if raw_best_batch >= min_batch:
        rounded_min = _round_batch(min_batch, batch_round_to)
        if rounded_min > raw_best_batch:
            rounded_min = raw_best_batch
        rounded_batch = max(rounded_batch, rounded_min)
    rounded_batch = max(1, min(rounded_batch, raw_best_batch))

    if not fits(rounded_batch):
        rounded_batch = raw_best_batch

    throughput_candidates = []
    throughput_selected = None
    if batch_selection in {"throughput", "balanced"} and raw_best_batch > 1:
        ratios = [0.50, 0.625, 0.75, 0.875, 1.0]
        if throughput_candidate_count > len(ratios):
            ratios = [
                0.50 + (0.50 * i / max(1, throughput_candidate_count - 1))
                for i in range(throughput_candidate_count)
            ]
        candidates = set()
        for ratio in ratios:
            candidate = _round_batch(max(min_batch, int(round(raw_best_batch * float(ratio)))), batch_round_to)
            candidate = max(1, min(int(candidate), int(raw_best_batch)))
            if candidate > 0:
                candidates.add(candidate)
        candidates.add(int(rounded_batch))
        candidates.add(int(raw_best_batch))

        for candidate in sorted(candidates):
            if not fits(candidate):
                continue
            throughput = float(probe_throughput_cache.get(candidate, 0.0) or 0.0)
            peak = probe_effective_peak_cache.get(candidate)
            throughput_candidates.append({
                "batch_size": int(candidate),
                "samples_per_second": throughput,
                "estimated_peak_bytes": int(peak) if peak is not None else None,
                "diagnostic_peak_bytes": probe_diagnostic_peak_cache.get(candidate),
            })

        if throughput_candidates:
            throughput_selected, throughput_selection_reason = _select_throughput_candidate(
                throughput_candidates=throughput_candidates,
                batch_selection=batch_selection,
                throughput_tolerance=throughput_tolerance,
            )
            if throughput_selected:
                rounded_batch = int(throughput_selected["batch_size"])
        else:
            throughput_selection_reason = "no_candidates"
    else:
        throughput_selection_reason = "disabled"

    final_peak = probe_effective_peak_cache.get(rounded_batch)
    final_diagnostic_peak = probe_diagnostic_peak_cache.get(rounded_batch)
    if final_peak is None:
        fits(rounded_batch)
        final_peak = probe_effective_peak_cache.get(rounded_batch)
        final_diagnostic_peak = probe_diagnostic_peak_cache.get(rounded_batch)

    return int(rounded_batch), {
        "budget_bytes": budget_bytes,
        "probe_count": len(probe_fit_cache),
        "estimated_peak_bytes": final_peak,
        "diagnostic_peak_bytes": final_diagnostic_peak,
        "probe_peak_metric": probe_peak_metric,
        "probe_to_train_multiplier": probe_to_train_multiplier,
        "min_batch": min_batch,
        "max_batch": max_batch,
        "batch_round_to": batch_round_to,
        "raw_best_batch": raw_best_batch,
        "batch_search_mode": "fast_units",
        "batch_selection": batch_selection,
        "throughput_tolerance": throughput_tolerance,
        "throughput_candidates": throughput_candidates,
        "throughput_selected": throughput_selected,
        "throughput_selection_reason": throughput_selection_reason,
        "dedicated_limit_bytes": budget_info.get("dedicated_limit_bytes"),
        "budget_mode": budget_info.get("budget_mode"),
    }


def _clamp_learning_rate(value, auto_cfg):
    lr_min = _safe_float(auto_cfg.get("lr_min"), 5e-5)
    lr_max = _safe_float(auto_cfg.get("lr_max"), 2e-3)
    if lr_min > lr_max:
        lr_min, lr_max = lr_max, lr_min
    return max(lr_min, min(lr_max, float(value))), float(lr_min), float(lr_max)


def _count_trainable_params(model):
    return int(sum(param.numel() for param in model.parameters() if param.requires_grad))


def _build_lr_test_candidates(config, configured_lr=None, *, include_configured=False):
    auto_cfg = _get_auto_tune_cfg(config)

    manual = auto_cfg.get("lr_test_candidates")
    if isinstance(manual, (list, tuple)):
        values = []
        for raw in manual:
            value = _safe_float(raw, default=-1.0)
            if value > 0:
                values.append(float(value))
        if values:
            candidates = sorted(set(values))
            if include_configured:
                candidates = sorted(
                    set(_clamp_learning_rate(value, auto_cfg)[0] for value in candidates)
                )
            return candidates

    lr_min = _safe_float(auto_cfg.get("lr_test_min"), 8e-5)
    lr_max = _safe_float(auto_cfg.get("lr_test_max"), 1.2e-3)
    if lr_min <= 0:
        lr_min = 8e-5
    if lr_max <= 0:
        lr_max = 1.2e-3
    if lr_min > lr_max:
        lr_min, lr_max = lr_max, lr_min

    points = _safe_int(auto_cfg.get("lr_test_points"), 6)
    points = max(3, min(12, points))

    if abs(lr_max - lr_min) < 1e-12:
        candidates = [float(lr_min)]
    else:
        candidates = torch.logspace(
            math.log10(lr_min),
            math.log10(lr_max),
            steps=points,
            dtype=torch.float64,
        ).tolist()
        candidates = [float(v) for v in candidates]

    if include_configured and configured_lr is not None and candidates:
        configured_candidate = _clamp_learning_rate(configured_lr, auto_cfg)[0]
        if len(candidates) <= 2:
            candidates = sorted(set([*candidates, configured_candidate]))
        else:
            # Keep the generated grid budget and its endpoints while making
            # the configured base an exact, measured candidate.
            interior_index = min(
                range(1, len(candidates) - 1),
                key=lambda index: abs(
                    math.log(max(candidates[index], 1e-30))
                    - math.log(max(configured_candidate, 1e-30))
                ),
            )
            candidates[interior_index] = configured_candidate

    if include_configured:
        candidates = sorted(
            set(_clamp_learning_rate(value, auto_cfg)[0] for value in candidates)
        )
    return candidates


def _is_v10_wsd_lr_probe(config):
    model_cfg = config.get("model", {}) or {}
    il_cfg = config.get("imitation_learning", {}) or {}
    return (
        str(model_cfg.get("architecture_id", "")).strip().lower() == "nested_cnn_v10"
        and str(il_cfg.get("scheduler", "cosine")).strip().lower() == "wsd"
    )


def _v10_lr_probe_profile(config):
    if not _is_v10_wsd_lr_probe(config):
        return V10_IL_LR_PROBE_PROFILE
    return V10_WSD_IL_LR_PROBE_PROFILE


def _select_v10_wsd_lr_candidate(stable_entries, configured_lr, score_tolerance):
    """Rank short paired probes conservatively; this is not a validation metric."""
    if not stable_entries:
        return None, [], "fallback_config_unverified"

    best_entry = max(stable_entries, key=lambda entry: float(entry["score"]))
    best_score = float(best_entry["score"])
    near_best = [
        entry
        for entry in stable_entries
        if float(entry["score"]) >= best_score - float(score_tolerance)
    ]
    configured_entry = next(
        (
            entry
            for entry in stable_entries
            if math.isclose(
                float(entry["lr"]), float(configured_lr), rel_tol=1e-9, abs_tol=1e-15
            )
        ),
        None,
    )
    if configured_entry is not None and configured_entry in near_best:
        return configured_entry, near_best, "configured_base_near_best"

    if len(near_best) == 1:
        reason = "only_stable_candidate" if len(stable_entries) == 1 else "materially_better_candidate"
        return near_best[0], near_best, reason
    if len(near_best) == len(stable_entries):
        return (
            min(near_best, key=lambda entry: float(entry["lr"])),
            near_best,
            "weak_evidence_smallest_near_best",
        )
    return (
        min(near_best, key=lambda entry: float(entry["lr"])),
        near_best,
        "smallest_near_best",
    )


def _snapshot_model_state_cpu(model):
    return {key: tensor.detach().cpu().clone() for key, tensor in model.state_dict().items()}


def _snapshot_probe_rng_state(device):
    state = {"cpu": torch.get_rng_state()}
    if device.type == "cuda" and torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def _restore_probe_rng_state(state, device):
    torch.set_rng_state(state["cpu"])
    if "cuda" in state and device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.set_rng_state(state["cuda"], device)


def _select_learning_rate(model, config, configured_lr, tuned_batch, device, use_amp, use_bfloat16):
    """Find LR by short range test (multiple short train steps on synthetic batches)."""
    auto_cfg = _get_auto_tune_cfg(config)
    v10_wsd_lr_probe = _is_v10_wsd_lr_probe(config)
    lr_test_enabled = _safe_bool(auto_cfg.get("lr_test_enabled"), True)
    if not lr_test_enabled:
        selected_lr, _, _ = _clamp_learning_rate(configured_lr, auto_cfg)
        lr_factor = float(selected_lr / max(1e-12, float(configured_lr)))
        lr_meta = {
            "method": "config",
            "reason": "lr_test_disabled",
            "selected_lr_raw": float(configured_lr),
            "selected_lr": float(selected_lr),
        }
        return float(selected_lr), lr_factor, "config", lr_meta

    lr_candidates = _build_lr_test_candidates(
        config,
        configured_lr=configured_lr,
        include_configured=v10_wsd_lr_probe,
    )
    test_steps = _safe_int(auto_cfg.get("lr_test_steps"), 5)
    test_steps_cap = _safe_int(auto_cfg.get("lr_test_steps_cap"), 20)
    test_steps_cap = max(3, min(50, test_steps_cap))
    test_steps = max(3, min(test_steps_cap, test_steps))
    test_seed = _safe_int(auto_cfg.get("lr_test_seed"), 12345)
    early_stop_patience = max(0, _safe_int(auto_cfg.get("lr_test_early_stop_patience"), 3))
    early_stop_min_candidates = max(
        1, _safe_int(auto_cfg.get("lr_test_early_stop_min_candidates"), 4)
    )
    early_stop_score_margin = max(
        0.0, _safe_float(auto_cfg.get("lr_test_early_stop_score_margin"), 2e-4)
    )

    il_cfg = config.get("imitation_learning", {}) or {}
    weight_decay = _safe_float(il_cfg.get("weight_decay"), 0.0)
    fused_adamw = bool(device.type == "cuda" and torch.cuda.is_available())
    optimizer_name = normalize_optimizer_name(il_cfg.get("optimizer", "adamw"))
    v10_training_aux = _supports_training_aux_probe(model)
    v10_main_policy_guard = (
        str((config.get("model", {}) or {}).get("architecture_id", "")).strip().lower()
        == "nested_cnn_v10"
    )
    grad_clip = _safe_float(il_cfg.get("grad_clip"), 1.0)
    clip_limit = grad_clip if grad_clip > 0.0 else float("inf")
    base_model = _unwrap_probe_model(model)
    input_planes = int(getattr(base_model, "input_planes", 16))
    amp_dtype = torch.bfloat16 if use_bfloat16 else torch.float16

    baseline_state = _snapshot_model_state_cpu(model)
    baseline_rng_state = _snapshot_probe_rng_state(device) if v10_main_policy_guard else None
    criterion = CombinedLoss(config, capture_task_objectives=v10_training_aux)
    was_training = model.training

    best_entry = None
    lr_test_results = []
    consecutive_clearly_worse = 0
    configured_base_candidate = (
        _clamp_learning_rate(configured_lr, auto_cfg)[0]
        if v10_wsd_lr_probe
        else None
    )
    configured_base_in_grid = bool(
        v10_wsd_lr_probe
        and any(
            math.isclose(float(candidate), configured_base_candidate, rel_tol=1e-9, abs_tol=1e-15)
            for candidate in lr_candidates
        )
    )
    configured_base_attempted = False

    try:
        model.train()
        for lr in lr_candidates:
            optimizer = None
            stable = True
            first_loss = None
            last_loss = None
            first_main_policy_loss = None
            last_main_policy_loss = None
            probe_loss_values = []
            probe_main_policy_values = []
            steps_done = 0
            mean_loss = 0.0
            predictions = None
            targets = None
            synthetic_targets = None
            loss = None
            moves_left_pred = None
            failure_reason = None

            try:
                if baseline_rng_state is not None:
                    _restore_probe_rng_state(baseline_rng_state, device)
                model.load_state_dict(baseline_state, strict=True)
                _clear_probe_state(model, device)
                optimizer = _build_il_probe_optimizer(
                    model=model,
                    config=config,
                    lr=float(lr),
                    weight_decay=weight_decay,
                    fused_preferred=fused_adamw,
                    optimizer_name=optimizer_name,
                )
                if device.type == "cuda":
                    device_idx = device.index
                    if device_idx is None:
                        device_idx = torch.cuda.current_device()
                    generator = torch.Generator(device=f"cuda:{device_idx}")
                else:
                    generator = torch.Generator()
                generator.manual_seed(int(test_seed))

                for step_idx in range(test_steps):
                    probe_base_model = _unwrap_probe_model(model)
                    probe_model_cfg = dict(getattr(probe_base_model, "model_config", {}) or {})
                    reply_head_enabled = (
                        str(probe_model_cfg.get("reply_policy_head_id", ""))
                        == "action_conditioned_spatial_v1"
                    )
                    boards, synthetic_targets = _build_synthetic_batch(
                        config=config,
                        device=device,
                        batch_size=tuned_batch,
                        input_planes=input_planes,
                        generator=generator,
                        include_sparse_policy=v10_training_aux,
                        include_reply_policy=reply_head_enabled,
                    )

                    optimizer.zero_grad(set_to_none=True)
                    with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                        targets = synthetic_targets
                        loss = _probe_training_loss(
                            model,
                            criterion,
                            boards,
                            targets,
                            use_amp,
                            amp_dtype,
                            config=config,
                            return_main_policy_loss=v10_main_policy_guard,
                        )
                    if v10_main_policy_guard:
                        loss, main_policy_loss = loss
                        main_policy_loss_value = float(
                            main_policy_loss.detach().float().item()
                            if torch.is_tensor(main_policy_loss)
                            else main_policy_loss
                        )
                    else:
                        main_policy_loss_value = None
                    loss_value = float(loss.detach().item())
                    if not math.isfinite(loss_value) or (
                        v10_main_policy_guard
                        and (
                            not math.isfinite(main_policy_loss_value)
                            or abs(main_policy_loss_value) > IL_STABILITY_MAX_LOSS
                            or abs(loss_value) > IL_STABILITY_MAX_LOSS
                        )
                    ):
                        stable = False
                        break

                    if first_loss is None:
                        first_loss = loss_value
                    last_loss = loss_value
                    if v10_wsd_lr_probe:
                        probe_loss_values.append(loss_value)
                    if not v10_main_policy_guard:
                        mean_loss += loss_value
                    if v10_main_policy_guard:
                        if first_main_policy_loss is None:
                            first_main_policy_loss = main_policy_loss_value
                        last_main_policy_loss = main_policy_loss_value
                        if v10_wsd_lr_probe:
                            probe_main_policy_values.append(main_policy_loss_value)

                    if v10_main_policy_guard and (
                        loss_value > (first_loss * 1.8)
                        or main_policy_loss_value > (first_main_policy_loss * 1.8)
                    ):
                        stable = False
                        break

                    loss.backward()
                    if v10_main_policy_guard:
                        preclip_grad_norm = torch.nn.utils.clip_grad_norm_(
                            model.parameters(), clip_limit
                        )
                        grad_norm_value = float(preclip_grad_norm.detach().float().item())
                        if (
                            not math.isfinite(grad_norm_value)
                            or grad_norm_value > IL_STABILITY_MAX_GRAD_NORM
                        ):
                            stable = False
                            break
                    optimizer.step()
                    steps_done += 1
                    if v10_main_policy_guard:
                        mean_loss += loss_value
                    if (
                        not v10_main_policy_guard
                        and first_loss is not None
                        and loss_value > (first_loss * 1.8)
                    ):
                        stable = False
                        break
            except Exception as exc:
                if _is_oom_error(exc):
                    stable = False
                    failure_reason = "oom"
                else:
                    raise
            finally:
                del optimizer, predictions, targets, synthetic_targets, loss, moves_left_pred
                _clear_probe_state(model, device)

            if steps_done > 0 and first_loss is not None and last_loss is not None:
                mean_loss /= float(steps_done)
                improvement = (first_loss - last_loss) / max(abs(first_loss), 1e-6)
            else:
                mean_loss = float("inf")
                improvement = float("-inf")
                stable = False

            score = float(improvement)
            tail_mean_loss = None
            tail_mean_main_policy_loss = None
            main_policy_improvement = None
            if v10_wsd_lr_probe and stable and len(probe_loss_values) >= 3:
                tail_count = min(3, len(probe_loss_values) - 1)
                tail_mean_loss = sum(probe_loss_values[-tail_count:]) / tail_count
                tail_mean_main_policy_loss = (
                    sum(probe_main_policy_values[-tail_count:]) / tail_count
                )
                improvement = (first_loss - tail_mean_loss) / max(abs(first_loss), 1e-6)
                main_policy_improvement = (
                    (first_main_policy_loss - tail_mean_main_policy_loss)
                    / max(abs(first_main_policy_loss), 1e-6)
                )
                # Rank with equal weight on the full training objective and the
                # deployment main-policy objective, both measured on the same
                # deterministic synthetic batch sequence.
                score = 0.5 * (float(improvement) + float(main_policy_improvement))
            if not stable:
                score -= 1.0

            entry = {
                "lr": float(lr),
                "stable": bool(stable),
                "steps_done": int(steps_done),
                "first_loss": None if first_loss is None else float(first_loss),
                "last_loss": None if last_loss is None else float(last_loss),
                "first_main_policy_loss": (
                    None if first_main_policy_loss is None else float(first_main_policy_loss)
                ),
                "last_main_policy_loss": (
                    None if last_main_policy_loss is None else float(last_main_policy_loss)
                ),
                "tail_mean_loss": (
                    None if tail_mean_loss is None else float(tail_mean_loss)
                ),
                "tail_mean_main_policy_loss": (
                    None
                    if tail_mean_main_policy_loss is None
                    else float(tail_mean_main_policy_loss)
                ),
                "mean_loss": None if not math.isfinite(mean_loss) else float(mean_loss),
                "improvement": float(improvement),
                "main_policy_improvement": (
                    None
                    if main_policy_improvement is None
                    else float(main_policy_improvement)
                ),
                "score": float(score),
                "failure_reason": failure_reason,
            }
            lr_test_results.append(entry)
            if configured_base_in_grid and math.isclose(
                float(lr), float(configured_base_candidate), rel_tol=1e-9, abs_tol=1e-15
            ):
                configured_base_attempted = True

            if stable and (best_entry is None or entry["score"] > best_entry["score"]):
                best_entry = entry
                consecutive_clearly_worse = 0
            elif early_stop_patience > 0 and best_entry is not None:
                best_score = float(best_entry["score"])
                clearly_worse = (
                    (not stable)
                    or (
                        float(entry["score"]) < (best_score - early_stop_score_margin)
                        and float(entry.get("improvement", float("-inf"))) <= 0.0
                    )
                )
                if clearly_worse:
                    consecutive_clearly_worse += 1
                else:
                    consecutive_clearly_worse = 0

                if (
                    len(lr_test_results) >= early_stop_min_candidates
                    and consecutive_clearly_worse >= early_stop_patience
                    and (not configured_base_in_grid or configured_base_attempted)
                ):
                    break
    finally:
        model.load_state_dict(baseline_state, strict=True)
        _clear_probe_state(model, device)
        if baseline_rng_state is not None:
            _restore_probe_rng_state(baseline_rng_state, device)
        del baseline_state, criterion
        if not was_training:
            model.eval()

    auto_cfg = _get_auto_tune_cfg(config)
    stable_entries = [entry for entry in lr_test_results if bool(entry.get("stable"))]
    score_tolerance = max(0.0, _safe_float(auto_cfg.get("lr_score_tolerance"), 2e-4))
    flat_score_threshold = _safe_float(auto_cfg.get("lr_flat_score_threshold"), 0.0)
    max_non_improving_drift = max(
        0.0, _safe_float(auto_cfg.get("lr_non_improving_drift_max"), 1.5e-3)
    )
    flat_max_factor = max(1.0, _safe_float(auto_cfg.get("lr_flat_max_factor"), 3.0))
    prefer_high_lr = bool(auto_cfg.get("lr_prefer_high_lr_within_tolerance", True))

    selected_entry = best_entry
    selection_reason = "best_score"
    near_best_entries = []

    if v10_wsd_lr_probe:
        selected_entry, near_best_entries, selection_reason = (
            _select_v10_wsd_lr_candidate(
                stable_entries=stable_entries,
                configured_lr=_clamp_learning_rate(configured_lr, auto_cfg)[0],
                score_tolerance=score_tolerance,
            )
        )
        best_entry = (
            max(stable_entries, key=lambda entry: float(entry["score"]))
            if stable_entries
            else None
        )
    elif best_entry is not None and stable_entries:
        best_score = float(best_entry["score"])
        near_best_entries = [
            entry
            for entry in stable_entries
            if float(entry["score"]) >= (best_score - score_tolerance)
        ]

        if best_score <= float(flat_score_threshold):
            near_best_guarded = [
                entry
                for entry in near_best_entries
                if float(entry.get("improvement", float("-inf"))) >= -max_non_improving_drift
                and float(entry["lr"]) <= float(configured_lr) * flat_max_factor
            ]
            if near_best_guarded:
                selected_entry = max(near_best_guarded, key=lambda entry: float(entry["lr"]))
                selection_reason = "flat_near_best_guarded_high_lr"
            elif near_best_entries:
                selected_entry = max(near_best_entries, key=lambda entry: float(entry["lr"]))
                selection_reason = "flat_near_best_high_lr"
        elif prefer_high_lr and near_best_entries:
            selected_entry = max(near_best_entries, key=lambda entry: float(entry["lr"]))
            if selected_entry is not best_entry:
                selection_reason = "near_best_high_lr"

    if selected_entry is not None:
        selected_lr_raw = float(selected_entry["lr"])
    else:
        selected_lr_raw = float(configured_lr)
        selection_reason = (
            "fallback_config_unverified"
            if v10_main_policy_guard
            else "fallback_config"
        )

    selected_lr, lr_min, lr_max = _clamp_learning_rate(selected_lr_raw, auto_cfg)

    lr_factor = float(selected_lr / max(1e-12, float(configured_lr)))
    lr_meta = {
        "method": "lr_range_test",
        "selected_lr_raw": float(selected_lr_raw),
        "lr_min": float(lr_min),
        "lr_max": float(lr_max),
        "test_steps": int(test_steps),
        "test_seed": int(test_seed),
        "early_stop_patience": int(early_stop_patience),
        "early_stop_min_candidates": int(early_stop_min_candidates),
        "early_stop_score_margin": float(early_stop_score_margin),
        "candidates": [float(v) for v in lr_candidates],
        "results": lr_test_results,
        "best_entry": best_entry,
        "selected_entry": selected_entry,
        "selection_reason": selection_reason,
        "stable_count": int(len(stable_entries)),
        "near_best_count": int(len(near_best_entries)),
        "score_tolerance": float(score_tolerance),
        "flat_score_threshold": float(flat_score_threshold),
        "non_improving_drift_max": float(max_non_improving_drift),
        "flat_max_factor": float(flat_max_factor),
        "prefer_high_lr_within_tolerance": bool(prefer_high_lr),
        "score_method": (
            "paired_start_vs_tail_mean_combined_and_main_policy"
            if v10_wsd_lr_probe
            else "first_vs_last"
        ),
        "model_params_millions": float(_count_trainable_params(model) / 1e6),
    }
    if v10_main_policy_guard and best_entry is None:
        lr_meta["probe_status"] = "unverified"
        lr_meta["fallback_reason"] = "all_v10_lr_probe_candidates_failed"
        print(
            "IL LR range test: all v10 candidates failed stability checks; "
            f"using configured learning rate {selected_lr:.6g} (unverified)."
        )
    if lr_test_results and all(entry.get("failure_reason") == "oom" for entry in lr_test_results):
        lr_meta["all_candidates_oom"] = True
    return float(selected_lr), lr_factor, "lr_range_test", lr_meta


def _compile_model_for_auto_tune(model, config, device):
    """
    Try compiling model for probe-only runtime profiling.

    Returns joint model+loss train/eval callables and, when opted in, the
    retained-gradient diagnostic callable on success.
    """
    if device.type != "cuda" or not torch.cuda.is_available():
        return None, None, None, None, "CUDA not available"

    configure_torch_compile_cache(torch, device, "il_autotune")

    use_amp = bool(config.get("hardware", {}).get("use_amp", True))
    use_bfloat16 = bool(config.get("hardware", {}).get("use_bfloat16", False))
    amp_enabled = bool(use_amp)
    backends = ("default", "cudagraphs")
    last_error = None

    for backend_or_mode in backends:
        try:
            compiled_train, diagnostic_model, compiled_eval = compile_il_joint_objectives(
                model, config, backend_name=backend_or_mode
            )
            validate_joint_il_compile_path(
                model,
                compiled_train,
                diagnostic_model,
                compiled_eval,
                config,
                device,
                batch_sizes=(1,),
                use_amp=amp_enabled,
                use_bfloat16=use_bfloat16,
            )
            return compiled_train, diagnostic_model, compiled_eval, backend_or_mode, None
        except Exception as exc:
            last_error = exc

    if last_error is None:
        return None, None, None, None, "unknown compile error"
    return None, None, None, None, f"{type(last_error).__name__}: {last_error}"


def resolve_il_hyperparameters(
    config,
    model,
    device,
    base_dir,
    mode="config",
    runtime_profile="eager",
    fixed_learning_rate=None,
    fallback_to_eager_profile=True,
):
    """
    Resolve IL hyperparameters from config or from auto-tune cache/probe.

    Returns dict with selected values and source metadata.
    """
    il_cfg = config.setdefault("imitation_learning", {})
    optimizer_name = normalize_optimizer_name(il_cfg.get("optimizer", "adamw"))
    il_cfg["optimizer"] = optimizer_name
    normuon_axis = resolve_il_normuon_axis(config, optimizer_name)
    configured_batch = max(1, _safe_int(il_cfg.get("batch_size"), 1024))
    configured_lr = _safe_float(il_cfg.get("learning_rate"), 5e-4)
    if configured_lr <= 0:
        configured_lr = 5e-4

    selected_mode = str(mode or "config").strip().lower()
    if selected_mode not in {"auto", "config"}:
        selected_mode = "config"

    requested_profile = _normalize_runtime_profile(runtime_profile)
    task_gradient_probe_profile = _task_gradient_probe_cache_profile(config)
    v10_il_probe = (
        str((config.get("model", {}) or {}).get("architecture_id", "")).strip().lower()
        == "nested_cnn_v10"
    )

    model_hash = build_model_hash(
        config,
        optimizer_name=optimizer_name,
        normuon_axis=normuon_axis,
    )

    result = {
        "algo_version": AUTO_TUNE_ALGO_VERSION,
        "mode": selected_mode,
        "source": "config",
        "optimizer_policy": optimizer_name,
        "normuon_axis": normuon_axis,
        "batch_size": configured_batch,
        "learning_rate": configured_lr,
        "model_hash": model_hash,
        "cache_path": str(_resolve_cache_path(base_dir, config)),
        "cache_hit": False,
        "dedicated_vram_bytes": 0,
        "budget_bytes": None,
        "estimated_peak_bytes": None,
        "probe_count": 0,
        "lr_scale_factor": 1.0,
        "lr_scale_mode": None,
        "runtime_profile_requested": requested_profile,
        "runtime_profile_used": requested_profile,
        "task_gradient_probe_profile": task_gradient_probe_profile,
    }

    if selected_mode != "auto":
        il_cfg["batch_size"] = configured_batch
        il_cfg["learning_rate"] = configured_lr
        print(
            "IL hyperparameters: using config values "
            f"(optimizer={optimizer_name}, batch_size={configured_batch}, "
            f"learning_rate={configured_lr:.6g})."
        )
        return result

    if not _auto_tune_enabled_for(config, target="il"):
        il_cfg["batch_size"] = configured_batch
        il_cfg["learning_rate"] = configured_lr
        result["mode"] = "config"
        result["source"] = "config (auto disabled for IL)"
        print("IL auto-tune disabled by config (auto_tune.use_for_il=false); using config values.")
        return result

    if device.type != "cuda" or not torch.cuda.is_available():
        il_cfg["batch_size"] = configured_batch
        il_cfg["learning_rate"] = configured_lr
        result["mode"] = "config"
        result["source"] = "config (auto unavailable: non-CUDA)"
        print("IL auto-tune unavailable on non-CUDA device; using config values.")
        return result

    budget_info = get_il_cuda_memory_budget(device, config)
    free_vram_bytes = int(budget_info.get("free_vram_bytes", 0) or 0)
    dedicated_vram_bytes = int(budget_info.get("dedicated_vram_bytes", 0) or 0)
    result["dedicated_vram_bytes"] = dedicated_vram_bytes
    result["free_vram_bytes"] = free_vram_bytes
    if dedicated_vram_bytes <= 0:
        raise RuntimeError(
            "IL auto-tune stopped because dedicated CUDA memory could not be "
            "detected. Select config mode explicitly or restore CUDA memory reporting."
        )

    current_budget_bytes = int(budget_info.get("budget_bytes", 0) or 0)
    result["budget_bytes"] = current_budget_bytes
    result["available_growth_bytes"] = int(
        budget_info.get("available_growth_bytes", 0) or 0
    )
    if not budget_info.get("safe"):
        min_budget = _fmt_gib(budget_info.get("min_budget_bytes", 0))
        available = _fmt_gib(budget_info.get("available_growth_bytes", 0))
        raise RuntimeError(
            "IL auto-tune stopped before probing: dedicated CUDA free memory "
            f"provides only {available} of safe allocator headroom; at least "
            f"{min_budget} is required. Close GPU workloads or lower "
            "auto_tune.min_budget_gib after reviewing the training memory needs."
        )

    cache_path = _resolve_cache_path(base_dir, config)
    cache = _load_cache(cache_path)
    entries = _ensure_cache_entries(cache)

    device_key = _build_device_key(config, device)
    cached_entry = _get_cached_entry_for_device(entries, model_hash, device_key)
    hash_entries = entries.get(model_hash)

    cached_profile, cached_profile_key = _read_cache_profile(
        cached_entry,
        runtime_profile=requested_profile,
        fallback_to_eager=fallback_to_eager_profile,
    )
    if _cached_profile_is_usable(
        cached_profile,
        context_label="IL auto-tune",
        current_budget_bytes=current_budget_bytes,
        max_batch_size=_safe_int(_get_auto_tune_cfg(config).get("max_batch_size"), 0),
        expected_batch_selection=_get_auto_tune_cfg(config).get("batch_selection", "throughput"),
        expected_throughput_tolerance=_get_auto_tune_cfg(config).get("throughput_tolerance", 0.02),
        expected_aot_donated_buffer=(
            bool(torch._functorch.config.donated_buffer)
            if cached_profile_key == "compiled"
            else None
        ),
        expected_task_gradient_probe_profile=task_gradient_probe_profile,
        expected_static_compile_profile=(
            IL_STATIC_COMPILE_CACHE_PROFILE
            if cached_profile_key == "compiled"
            else None
        ),
        expected_lr_probe_profile=(
            _v10_lr_probe_profile(config) if v10_il_probe else None
        ),
        expected_memory_safety_profile=IL_MEMORY_SAFETY_CACHE_PROFILE,
        require_estimated_peak=True,
    ):
        cached_batch = _safe_int(cached_profile.get("batch_size"), 0)
        cached_lr = _safe_float(cached_profile.get("learning_rate"), 0.0)
        cached_peak = _safe_int(cached_profile.get("estimated_peak_bytes"), 0) or None
        cached_probe_count = _safe_int(cached_profile.get("probe_count"), 0)
        il_cfg["batch_size"] = int(cached_batch)
        il_cfg["learning_rate"] = float(cached_lr)
        result.update(
            {
                "source": "auto-cache",
                "batch_size": int(cached_batch),
                "learning_rate": float(cached_lr),
                "cache_hit": True,
                "budget_bytes": current_budget_bytes or None,
                "estimated_peak_bytes": cached_peak,
                "probe_count": cached_probe_count,
                "lr_scale_factor": _safe_float(cached_profile.get("lr_factor"), 1.0),
                "lr_scale_mode": cached_profile.get("lr_mode"),
                "runtime_profile_used": cached_profile_key or requested_profile,
                "compile_backend": cached_profile.get("compile_backend"),
            }
        )
        profile_note = ""
        if cached_profile_key and cached_profile_key != requested_profile:
            profile_note = f", profile={cached_profile_key} (fallback from {requested_profile})"
        else:
            profile_note = f", profile={cached_profile_key or requested_profile}"
        print(
            "IL auto-tune: loaded cached values "
            f"(hash={model_hash[:12]}, batch_size={int(cached_batch)}, "
            f"lr={float(cached_lr):.6g}{profile_note})."
        )
        return result

    probe_rng_state = _snapshot_probe_rng_state(device) if v10_il_probe else None
    probe_profile = requested_profile
    probe_model = model
    diagnostic_probe_model = None
    evaluation_probe_model = None
    compile_backend = None
    if requested_profile == "compiled":
        with il_cuda_allocator_limit(
            device, dedicated_vram_bytes, current_budget_bytes
        ):
            (
                probe_model,
                diagnostic_probe_model,
                evaluation_probe_model,
                compile_backend,
                compile_error,
            ) = _compile_model_for_auto_tune(model, config, device)
        if probe_model is None:
            if fallback_to_eager_profile:
                probe_profile = "eager"
                probe_model = model
                diagnostic_probe_model = None
                evaluation_probe_model = None
                print(
                    "IL auto-tune: torch.compile probe unavailable for profile=compiled; "
                    f"falling back to eager ({compile_error})."
                )
            else:
                if probe_rng_state is not None:
                    _restore_probe_rng_state(probe_rng_state, device)
                il_cfg["batch_size"] = configured_batch
                il_cfg["learning_rate"] = configured_lr
                result["mode"] = "config"
                result["source"] = "config (auto unavailable: compile probe failed)"
                result["runtime_profile_used"] = "eager"
                result["compile_probe_error"] = compile_error
                print(
                    "IL auto-tune: compile-specific probe failed; "
                    "keeping current hyperparameters."
                )
                return result
        else:
            result["compile_backend"] = compile_backend

    print(f"  Dedicated VRAM total: {_fmt_gib(dedicated_vram_bytes)}")
    print(f"  Dedicated VRAM free:  {_fmt_gib(free_vram_bytes)}")
    print(
        f"  Budget: {_fmt_gib(current_budget_bytes)} "
        "(safe allocator process cap; based on live free VRAM)"
    )
    print(
        f"IL auto-tune [{probe_profile}]: estimating batch size from dedicated GPU VRAM..."
    )

    baseline_state = _snapshot_model_state_cpu(model)
    tuned_batch = 0
    tune_info = {}
    tuned_lr = configured_lr
    lr_factor = 1.0
    lr_mode = "config"
    lr_meta = None
    try:
        with il_cuda_allocator_limit(
            device, dedicated_vram_bytes, current_budget_bytes
        ):
            tuned_batch, tune_info = _find_max_batch_size(
                model=probe_model,
                config=config,
                device=device,
                budget_info=budget_info,
                diagnostic_model=diagnostic_probe_model,
            )

            if fixed_learning_rate is not None and _safe_float(fixed_learning_rate, 0.0) > 0:
                auto_cfg = _get_auto_tune_cfg(config)
                tuned_lr_raw = _safe_float(fixed_learning_rate, configured_lr)
                tuned_lr, _, _ = _clamp_learning_rate(tuned_lr_raw, auto_cfg)
                lr_factor = float(tuned_lr / max(1e-12, float(configured_lr)))
                lr_mode = "fixed"
                lr_meta = {
                    "method": "fixed",
                    "value": float(tuned_lr),
                    "requested_value": float(tuned_lr_raw),
                }
            else:
                tuned_lr, lr_factor, lr_mode, lr_meta = _select_learning_rate(
                    model=probe_model,
                    config=config,
                    configured_lr=configured_lr,
                    tuned_batch=tuned_batch,
                    device=device,
                    use_amp=bool(config.get("hardware", {}).get("use_amp", True)),
                    use_bfloat16=bool(config.get("hardware", {}).get("use_bfloat16", False)),
                )
    finally:
        model.load_state_dict(baseline_state, strict=True)
        _clear_probe_state(model, device)
        if probe_rng_state is not None:
            _restore_probe_rng_state(probe_rng_state, device)
        del baseline_state

    if isinstance(lr_meta, dict) and lr_meta.get("all_candidates_oom"):
        raise RuntimeError(
            "IL auto-tune batch probes fit, but every learning-rate trial ran out "
            "of CUDA memory under the safe allocator cap. No unverified batch/LR "
            "profile was cached or passed to training; close GPU workloads and retry."
        )

    il_cfg["batch_size"] = int(tuned_batch)
    il_cfg["learning_rate"] = float(tuned_lr)

    estimated_peak = tune_info.get("estimated_peak_bytes")
    budget_bytes = tune_info.get("budget_bytes")

    print(
        "IL auto-tune: selected "
        f"batch_size={int(tuned_batch)}, learning_rate={float(tuned_lr):.6g} "
        f"({lr_mode}, factor x{lr_factor:.3f}, profile={probe_profile})."
    )
    if budget_bytes:
        print(f"  Target VRAM budget: {_fmt_gib(budget_bytes)}")
    if estimated_peak:
        print(f"  Estimated training peak: {_fmt_gib(estimated_peak)}")
    diagnostic_peak = tune_info.get("diagnostic_peak_bytes")
    if diagnostic_peak:
        print(
            "  First-batch retained-gradient probe peak: "
            f"{_fmt_gib(diagnostic_peak)} (throughput measured on ordinary compiled graph)"
        )
    throughput_candidates = tune_info.get("throughput_candidates")
    if throughput_candidates:
        selected_batch = int(tuned_batch)
        candidate_parts = []
        for item in throughput_candidates:
            batch = int(item.get("batch_size", 0) or 0)
            sps = float(item.get("samples_per_second", 0.0) or 0.0)
            mark = "*" if batch == selected_batch else ""
            candidate_parts.append(f"{batch}{mark}:{sps:.0f}/s")
        print(
            "  Batch throughput candidates "
            f"(selection={tune_info.get('batch_selection', 'n/a')}, "
            f"tol={float(tune_info.get('throughput_tolerance', 0.0)):.1%}, "
            f"reason={tune_info.get('throughput_selection_reason', 'n/a')}): "
            + ", ".join(candidate_parts)
        )
    best_entry = lr_meta.get("best_entry") if isinstance(lr_meta, dict) else None
    selected_entry = lr_meta.get("selected_entry") if isinstance(lr_meta, dict) else None
    if best_entry:
        message = (
            "  LR test: "
            f"candidates={len(lr_meta.get('candidates', []))}, "
            f"best_improvement={best_entry.get('improvement', 0.0):+.3f}"
        )
        if selected_entry and float(selected_entry.get("lr", 0.0)) != float(best_entry.get("lr", 0.0)):
            message += (
                f", selected_lr={float(selected_entry.get('lr')):.6g}"
                f" ({lr_meta.get('selection_reason', 'n/a')})"
            )
        print(message)

    if not isinstance(hash_entries, dict):
        hash_entries = {}
    device_entry = hash_entries.get(device_key)
    if not isinstance(device_entry, dict):
        device_entry = {}

    device_entry.update(
        {
            "model_hash": model_hash,
            "optimizer_policy": optimizer_name,
            "normuon_axis": normuon_axis,
            "device_key": device_key,
            "device_name": torch.cuda.get_device_name(device),
            "dedicated_vram_bytes": int(dedicated_vram_bytes),
            "free_vram_bytes_at_tune": int(free_vram_bytes),
            "budget_bytes": int(budget_bytes) if budget_bytes is not None else None,
            "dedicated_vram_utilization": float(tune_info.get("dedicated_utilization", 0.0)),
            "budget_mode": tune_info.get("budget_mode", "dedicated_vram_fraction"),
            "dedicated_limit_bytes": int(tune_info.get("dedicated_limit_bytes", 0) or 0),
            "probe_peak_metric": tune_info.get("probe_peak_metric"),
            "probe_to_train_multiplier": float(tune_info.get("probe_to_train_multiplier", 1.0)),
            "batch_selection": tune_info.get("batch_selection"),
            "throughput_tolerance": float(tune_info.get("throughput_tolerance", 0.0) or 0.0),
            "throughput_selection_reason": tune_info.get("throughput_selection_reason"),
            "algo_version": AUTO_TUNE_ALGO_VERSION,
            "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        }
    )

    profile_payload = {
        "runtime_profile": probe_profile,
        "optimizer_policy": optimizer_name,
        "normuon_axis": normuon_axis,
        "batch_size": int(tuned_batch),
        "learning_rate": float(tuned_lr),
        "algo_version": AUTO_TUNE_ALGO_VERSION,
        "estimated_peak_bytes": int(estimated_peak) if estimated_peak is not None else None,
        "probe_count": int(tune_info.get("probe_count", 0)),
        "lr_mode": lr_mode,
        "lr_factor": float(lr_factor),
        "lr_scale_mode": lr_mode,
        "lr_scale_factor": float(lr_factor),
        "lr_meta": lr_meta,
        "budget_bytes": int(budget_bytes) if budget_bytes is not None else None,
        "dedicated_limit_bytes": int(tune_info.get("dedicated_limit_bytes", 0) or 0),
        "batch_selection": tune_info.get("batch_selection"),
        "throughput_tolerance": float(tune_info.get("throughput_tolerance", 0.0) or 0.0),
        "throughput_candidates": tune_info.get("throughput_candidates"),
        "throughput_selected": tune_info.get("throughput_selected"),
        "throughput_selection_reason": tune_info.get("throughput_selection_reason"),
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    if probe_profile == "compiled" and compile_backend:
        profile_payload["compile_backend"] = compile_backend
        profile_payload["aot_donated_buffer"] = bool(
            torch._functorch.config.donated_buffer
        )
    profile_payload["task_gradient_probe_profile"] = task_gradient_probe_profile
    profile_payload["memory_safety_profile"] = IL_MEMORY_SAFETY_CACHE_PROFILE
    if v10_il_probe:
        profile_payload["lr_probe_profile"] = _v10_lr_probe_profile(config)
    if probe_profile == "compiled":
        profile_payload["static_compile_profile"] = IL_STATIC_COMPILE_CACHE_PROFILE

    device_entry = _write_cache_profile(
        entry=device_entry,
        runtime_profile=probe_profile,
        profile_payload=profile_payload,
    )
    hash_entries[device_key] = device_entry
    entries[model_hash] = hash_entries
    cache["entries"] = entries

    try:
        _save_cache(cache_path, cache)
    except Exception as exc:
        print(f"Warning: failed to save IL auto-tune cache ({exc})")

    result.update(
        {
            "source": "auto-new",
            "optimizer_policy": optimizer_name,
            "normuon_axis": normuon_axis,
            "batch_size": int(tuned_batch),
            "learning_rate": float(tuned_lr),
            "cache_hit": False,
            "budget_bytes": budget_bytes,
            "estimated_peak_bytes": estimated_peak,
            "probe_count": int(tune_info.get("probe_count", 0)),
            "lr_scale_factor": float(lr_factor),
            "lr_scale_mode": lr_mode,
            "lr_meta": lr_meta,
            "cache_path": str(cache_path),
            "runtime_profile_used": probe_profile,
        }
    )
    if compile_backend:
        result["compile_backend"] = compile_backend
    return result


def resolve_rl_hyperparameters(config, model, device, base_dir, runtime_profile=None):
    """
    Resolve RL hyperparameters from shared auto-tune cache (produced by IL).

    RL does not run probing; it only reuses cached values when available.
    """
    rl_cfg = config.setdefault("reinforcement_learning", {})
    configured_batch = max(1, _safe_int(rl_cfg.get("batch_size"), 1024))
    configured_lr = _safe_float(rl_cfg.get("learning_rate"), 2e-4)
    if configured_lr <= 0:
        configured_lr = 2e-4

    if runtime_profile is None:
        runtime_profile = "eager"
    requested_profile = _normalize_runtime_profile(runtime_profile)

    optimizer_name = normalize_optimizer_name(rl_cfg.get("optimizer", "adamw"))
    model_hash = build_model_hash(config, optimizer_name=optimizer_name)

    result = {
        "algo_version": AUTO_TUNE_ALGO_VERSION,
        "source": "config",
        "optimizer_policy": optimizer_name,
        "batch_size": configured_batch,
        "learning_rate": configured_lr,
        "model_hash": model_hash,
        "cache_path": str(_resolve_cache_path(base_dir, config)),
        "cache_hit": False,
        "lr_scale_factor": 1.0,
        "lr_scale_mode": None,
        "runtime_profile_requested": requested_profile,
        "runtime_profile_used": requested_profile,
    }

    if not _auto_tune_enabled_for(config, target="rl"):
        rl_cfg["batch_size"] = configured_batch
        rl_cfg["learning_rate"] = configured_lr
        result["source"] = "config (auto disabled for RL)"
        print("RL auto-tune disabled by config (auto_tune.use_for_rl=false); using config values.")
        return result

    if device.type != "cuda" or not torch.cuda.is_available():
        rl_cfg["batch_size"] = configured_batch
        rl_cfg["learning_rate"] = configured_lr
        result["source"] = "config (auto unavailable: non-CUDA)"
        print("RL auto-tune unavailable on non-CUDA device; using config values.")
        return result

    cache_path = _resolve_cache_path(base_dir, config)
    cache = _load_cache(cache_path)
    entries = _ensure_cache_entries(cache)
    device_key = _build_device_key(config, device)
    cached_entry = _get_cached_entry_for_device(entries, model_hash, device_key)

    cached_profile, cached_profile_key = _read_cache_profile(
        cached_entry,
        runtime_profile=requested_profile,
        fallback_to_eager=True,
    )
    if _cached_profile_is_usable(cached_profile, context_label="RL auto-tune"):
        cached_batch = _safe_int(cached_profile.get("batch_size"), 0)
        cached_lr = _safe_float(cached_profile.get("learning_rate"), 0.0)
        rl_cfg["batch_size"] = int(cached_batch)
        rl_cfg["learning_rate"] = float(cached_lr)
        result.update(
            {
                "source": "auto-cache",
                "batch_size": int(cached_batch),
                "learning_rate": float(cached_lr),
                "cache_hit": True,
                "lr_scale_factor": _safe_float(
                    cached_profile.get("lr_factor"),
                    1.0,
                ),
                "lr_scale_mode": cached_profile.get("lr_mode"),
                "runtime_profile_used": cached_profile_key or requested_profile,
            }
        )
        profile_note = ""
        if cached_profile_key and cached_profile_key != requested_profile:
            profile_note = f", profile={cached_profile_key} (fallback from {requested_profile})"
        else:
            profile_note = f", profile={cached_profile_key or requested_profile}"
        print(
            "RL auto-tune: loaded cached values "
            f"(hash={model_hash[:12]}, batch_size={int(cached_batch)}, "
            f"lr={float(cached_lr):.6g}{profile_note})."
        )
        return result

    rl_cfg["batch_size"] = configured_batch
    rl_cfg["learning_rate"] = configured_lr
    result["source"] = "config (auto-cache miss)"
    print("RL auto-tune: cache miss or unusable entry; using config values.")
    return result
