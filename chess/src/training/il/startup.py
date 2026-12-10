"""IL startup flow (menu, checkpoint catalog, resume/transfer loading)."""

import sys
from pathlib import Path

import torch

from src.model import load_checkpoint_file, resolve_model_spec, transfer_matching_weights
from src.models.catalog import (
    load_checkpoint_metadata,
    print_model_table,
    sort_entries_by_folder_and_elo,
)
from src.training.optimizers import (
    normalize_normuon_axis,
    normalize_optimizer_name,
    validate_optimizer_checkpoint,
)
from src.training.il.scheduler import (
    normalize_il_scheduler_name,
    restore_legacy_wsd_plateau_reference,
)


def resolve_il_normuon_axis(config, optimizer_name=None):
    """Resolve IL's NorMuon axis while ignoring it for other optimizers."""
    il_cfg = config.get("imitation_learning", {}) or {}
    policy = normalize_optimizer_name(
        optimizer_name if optimizer_name is not None else il_cfg.get("optimizer", "adamw")
    )
    if policy != "normuon":
        return normalize_normuon_axis()
    return normalize_normuon_axis(il_cfg.get("normuon_axis", "row"))


def _validate_normuon_axis_resume(saved_policy, saved_axis, active_axis):
    if normalize_optimizer_name(saved_policy) != "normuon":
        return
    saved_axis = normalize_normuon_axis(saved_axis)
    active_axis = normalize_normuon_axis(active_axis)
    if saved_axis != active_axis:
        raise ValueError(
            "IL resume NorMuon axis mismatch: checkpoint uses "
            f"{saved_axis}, while the selected config uses {active_axis}. "
            "Select the checkpoint's axis or start a new run."
        )


def ask_resume_additional_epochs(completed_epochs, default_additional):
    """Ask user how many epochs to add on top of completed resume epochs."""
    default_additional = max(0, int(default_additional))
    if not sys.stdin.isatty():
        return default_additional

    while True:
        try:
            raw = input(
                f"Resume: completed {completed_epochs} epoch(s). "
                f"How many additional epochs to add? (default {default_additional}): "
            ).strip()
        except EOFError:
            raw = ""

        if raw == "":
            return default_additional

        try:
            value = int(raw)
            if value >= 0:
                return value
        except ValueError:
            pass
        print("Invalid value. Enter an integer >= 0.")


_WSD_RESUME_SETTING_KEYS = (
    "total_epochs",
    "warmup_pct",
    "decay_fraction",
    "plateau_patience",
    "min_stable_epochs",
    "min_delta",
)


def ask_il_wsd_resume_schedule_choice(
    saved_settings,
    current_settings,
    *,
    input_fn=None,
    interactive=None,
):
    """Choose whether a resume keeps saved WSD settings or adopts current settings."""
    saved_settings = dict(saved_settings or {})
    current_settings = dict(current_settings or {})
    differences = [
        key
        for key in _WSD_RESUME_SETTING_KEYS
        if saved_settings.get(key) is not None
        and current_settings.get(key) is not None
        and not _wsd_setting_values_equal(
            key, saved_settings.get(key), current_settings.get(key)
        )
    ]
    if not differences:
        return "saved"
    if interactive is None:
        interactive = bool(sys.stdin.isatty() and sys.stdout.isatty())
    if not interactive:
        return "saved"

    def _format_settings(settings):
        warmup = settings.get("warmup_pct")
        decay = settings.get("decay_fraction")
        try:
            phase_mix = (
                f"warmup/stable/decay="
                f"{float(warmup) * 100:g}%/"
                f"{max(0.0, 1.0 - float(warmup) - float(decay)) * 100:g}%/"
                f"{float(decay) * 100:g}%"
            )
        except (TypeError, ValueError, OverflowError):
            phase_mix = f"warmup={warmup}, decay={decay}"
        return (
            f"epochs={settings.get('total_epochs')}, "
            f"{phase_mix}, "
            f"plateau patience={settings.get('plateau_patience')}, "
            f"minimum stable={settings.get('min_stable_epochs')}, "
            f"min_delta={settings.get('min_delta')}"
        )

    print("\nSaved and current WSD resume settings differ:")
    print(f"  Checkpoint: {_format_settings(saved_settings)}")
    print(f"  Current:    {_format_settings(current_settings)}")
    print("1) Keep checkpoint settings (default)")
    print("2) Use current config for future epochs")
    input_fn = input_fn or input
    while True:
        try:
            choice = input_fn("Choose [1/2] (default 1): ").strip().lower()
        except EOFError:
            return "saved"
        if choice in {"", "1", "saved", "checkpoint"}:
            return "saved"
        if choice in {"2", "current", "config"}:
            return "current"
        print("Invalid choice. Enter 1, 2, or press Enter for default.")


def _wsd_setting_values_equal(key, saved, current):
    if key in {"total_epochs", "plateau_patience", "min_stable_epochs"}:
        try:
            return int(saved) == int(current)
        except (TypeError, ValueError, OverflowError):
            return saved == current
    try:
        return float(saved) == float(current)
    except (TypeError, ValueError, OverflowError):
        return saved == current


def ask_il_architecture(available_profiles, default_architecture=None, input_fn=None, interactive=None):
    """Choose a loadable IL architecture, defaulting safely outside a TTY."""
    profiles = dict(available_profiles or {})
    if not profiles:
        raise ValueError("No registered architecture has a loadable model profile.")
    if default_architecture not in profiles:
        default_architecture = next(iter(profiles))
    if interactive is None:
        interactive = bool(sys.stdin.isatty() and sys.stdout.isatty())
    if not interactive:
        return default_architecture

    input_fn = input_fn or input
    architecture_ids = list(profiles)
    default_number = architecture_ids.index(default_architecture) + 1
    print("\nAvailable model architectures for IL:")
    for number, architecture_id in enumerate(architecture_ids, start=1):
        marker = " (configured default)" if architecture_id == default_architecture else ""
        print(f"{number}) {profiles[architecture_id]}{marker}")

    while True:
        try:
            raw = input_fn(
                f"Choose model [1-{len(architecture_ids)}] "
                f"(Enter = {default_number}): "
            ).strip()
        except EOFError:
            return default_architecture
        if not raw:
            return default_architecture
        try:
            choice = int(raw)
            if 1 <= choice <= len(architecture_ids):
                return architecture_ids[choice - 1]
        except ValueError:
            pass
        print(f"Invalid choice. Enter a number from 1 to {len(architecture_ids)}.")


def ask_transfer_freeze_epochs(default_epochs=0):
    """Ask how many epochs to freeze all but changed params after transfer."""
    default_epochs = max(0, int(default_epochs))
    if not sys.stdin.isatty():
        return default_epochs

    while True:
        try:
            raw = input(
                "Transfer: freeze all except changed layers for how many epochs? "
                f"(default {default_epochs}, 0 = disabled): "
            ).strip()
        except EOFError:
            raw = ""

        if raw == "":
            return default_epochs

        try:
            value = int(raw)
            if value >= 0:
                return value
        except ValueError:
            pass
        print("Invalid value. Enter an integer >= 0.")


def ask_transfer_post_unfreeze_lr(default_lr=None):
    """Ask for optional manual LR applied only after full unfreeze in transfer mode."""
    if not sys.stdin.isatty():
        return default_lr

    default_text = "blank"
    if default_lr is not None:
        try:
            default_text = f"{float(default_lr):.6g}"
        except (TypeError, ValueError):
            default_text = "blank"

    while True:
        try:
            raw = input(
                "Transfer: manual learning rate after full unfreeze? "
                f"(default {default_text}, blank = keep current schedule): "
            ).strip()
        except EOFError:
            raw = ""

        if raw == "":
            return default_lr

        lowered = raw.lower()
        if lowered in {"none", "off", "auto", "schedule"}:
            return None

        try:
            value = float(raw)
            if value > 0:
                return value
        except ValueError:
            pass
        print("Invalid value. Enter a float > 0, or blank to keep current schedule.")


def suggest_transfer_post_unfreeze_lr(base_lr, compatibility_ratio=None):
    """Suggest a safer post-unfreeze LR based on transfer compatibility."""
    try:
        base_lr = float(base_lr)
    except (TypeError, ValueError):
        return None

    if base_lr <= 0:
        return None

    try:
        compat = float(compatibility_ratio) if compatibility_ratio is not None else None
    except (TypeError, ValueError):
        compat = None

    if compat is None:
        factor = 0.5
    elif compat < 0.70:
        factor = 0.35
    elif compat < 0.80:
        factor = 0.5
    elif compat < 0.90:
        factor = 0.7
    else:
        factor = 0.85

    suggested = base_lr * factor
    return float(f"{suggested:.6g}")


def ask_il_hyperparam_source(default_mode="config"):
    """Ask whether to use auto-tuned IL batch/LR or config values."""
    if default_mode not in {"auto", "config"}:
        default_mode = "config"
    if not sys.stdin.isatty():
        return default_mode

    _print_block_title("IL Speed")
    print("1) Auto batch + LR")
    print("2) Config batch + LR")

    default_choice = "1" if default_mode == "auto" else "2"
    mapping = {
        "1": "auto",
        "2": "config",
        "auto": "auto",
        "config": "config",
    }
    while True:
        try:
            choice = input(f"Choose [1/2] (default {default_choice}): ").strip().lower()
        except EOFError:
            choice = default_choice

        if not choice:
            choice = default_choice

        selected = mapping.get(choice)
        if selected is not None:
            return selected

        print("Invalid choice. Enter 1, 2, or press Enter for default.")


def _print_block_title(title):
    line = "=" * 56
    print(f"\n{line}")
    print(title)
    print(line)


def _path_relative_to_base(path, base_dir):
    try:
        return str(path.resolve().relative_to(base_dir.resolve()))
    except ValueError:
        return str(path)


def _collect_il_checkpoints(best_model_path, il_dir, fallback_best_paths=()):
    candidates = []
    il_checkpoints = sorted(
        (path for path in il_dir.rglob("*.pt") if path.is_file()),
        key=lambda p: (-p.stat().st_mtime, str(p).lower()),
    )
    has_version_best = any(
        checkpoint.name == "best.pt" or checkpoint.name.endswith("_best.pt")
        for checkpoint in il_checkpoints
    )
    if not has_version_best:
        for path in (best_model_path, *tuple(fallback_best_paths or ())):
            path = Path(path)
            if path.exists() and path not in candidates:
                candidates.append(path)

    for checkpoint in il_checkpoints:
        if checkpoint not in candidates:
            candidates.append(checkpoint)
    return candidates


def ask_il_start_mode(has_checkpoints):
    if not has_checkpoints:
        _print_block_title("IL Startup")
        print("No checkpoints found. Starting new training.")
        return "new"

    _print_block_title("IL Startup")
    print("1) New")
    print("2) Resume")
    print("3) Transfer weights")

    default_choice = "1"

    mapping = {
        "1": "new",
        "2": "resume",
        "3": "transfer",
        "new": "new",
        "resume": "resume",
        "transfer": "transfer",
    }
    while True:
        try:
            choice = input(f"Choose [1/2/3] (default {default_choice}): ").strip().lower()
        except EOFError:
            choice = default_choice
        if not choice:
            choice = default_choice

        selected = mapping.get(choice)
        if selected is not None:
            return selected
        print("Invalid choice. Enter 1, 2, 3, or press Enter for default.")


def has_il_checkpoints(best_model_path, il_dir, fallback_best_paths=()):
    return len(
        _collect_il_checkpoints(best_model_path, il_dir, fallback_best_paths)
    ) > 0


def _normalize_source_state(source_state, target_keys):
    wrapper_prefixes = ("module", "_orig_mod")

    def _normalize_key(key):
        if key in target_keys:
            return key

        parts = key.split(".")
        while len(parts) > 1 and parts[0] in wrapper_prefixes:
            parts = parts[1:]
            candidate = ".".join(parts)
            if candidate in target_keys:
                return candidate

        if key.startswith("module.") and key[7:] in target_keys:
            return key[7:]
        return key

    normalized = {}
    for key, tensor in source_state.items():
        norm_key = _normalize_key(key)
        if norm_key not in normalized:
            normalized[norm_key] = tensor
    return normalized


def _compute_compatibility(target_state, source_state):
    target_keys = set(target_state.keys())
    normalized_source = _normalize_source_state(source_state, target_keys)

    total_tensors = len(target_state)
    total_elements = sum(t.numel() for t in target_state.values())

    matched_tensors = 0
    matched_elements = 0
    missing_tensors = 0
    shape_mismatches = 0

    for key, target_tensor in target_state.items():
        source_tensor = normalized_source.get(key)
        if source_tensor is None:
            missing_tensors += 1
            continue
        if tuple(source_tensor.shape) != tuple(target_tensor.shape):
            shape_mismatches += 1
            continue
        matched_tensors += 1
        matched_elements += target_tensor.numel()

    unexpected_tensors = sum(1 for key in normalized_source.keys() if key not in target_keys)
    compatibility_ratio = (matched_elements / total_elements) if total_elements else 0.0
    strict_resume_ok = (
        matched_tensors == total_tensors
        and missing_tensors == 0
        and shape_mismatches == 0
        and unexpected_tensors == 0
    )

    return {
        "matched_tensors": matched_tensors,
        "total_tensors": total_tensors,
        "matched_elements": matched_elements,
        "total_elements": total_elements,
        "missing_tensors": missing_tensors,
        "shape_mismatches": shape_mismatches,
        "unexpected_tensors": unexpected_tensors,
        "compatibility_ratio": compatibility_ratio,
        "strict_resume_ok": strict_resume_ok,
    }


def _safe_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value):
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _resume_contract_mismatch(model, checkpoint, *, allow_policy_head_change=False):
    """Reject a full resume when a checkpoint belongs to a different model/data contract."""
    target_spec = getattr(model, "model_spec", None)
    if not isinstance(target_spec, dict):
        return None
    model_config = getattr(model, "model_config", {}) or {}
    source_spec = resolve_model_spec({"model": dict(model_config)}, checkpoint)
    target_input = target_spec.get("input_spec") or {}
    source_input = source_spec.get("input_spec") or {}
    target_policy = target_spec.get("policy_spec") or {}
    source_policy = source_spec.get("policy_spec") or {}
    checks = (
        ("architecture", target_spec.get("architecture_id"), source_spec.get("architecture_id")),
        ("input encoder", target_input.get("encoder_id"), source_input.get("encoder_id")),
        ("history depth", target_input.get("history_positions"), source_input.get("history_positions")),
        ("input planes", target_input.get("input_planes"), source_input.get("input_planes")),
        ("repetition plane mode", target_input.get("repetition_plane_mode"), source_input.get("repetition_plane_mode")),
        ("policy codec", target_policy.get("codec_id"), source_policy.get("codec_id")),
    )
    if (
        not allow_policy_head_change
        and target_spec.get("architecture_id") == source_spec.get("architecture_id") == "nested_cnn_v10"
    ):
        setting = "policy_head_normalization"
        target_norm = (target_spec.get("model_kwargs") or {}).get(setting, "fixed_variance")
        source_norm = (source_spec.get("model_kwargs") or {}).get(setting, "fixed_variance")
        checks += ((
            "policy head normalization",
            str(target_norm).strip().lower(),
            str(source_norm).strip().lower(),
        ),)
    mismatches = [
        f"{name}: current={current!r}, checkpoint={saved!r}"
        for name, current, saved in checks
        if current != saved
    ]
    return "; ".join(mismatches) if mismatches else None


def _build_checkpoint_catalog(candidates, model, device, base_dir):
    target_state = model.state_dict()
    target_architecture = str(
        getattr(model, "architecture_id", "")
        or (getattr(model, "model_spec", {}) or {}).get("architecture_id", "")
    )
    catalog = []

    for checkpoint_path in candidates:
        entry = load_checkpoint_metadata(checkpoint_path, base_dir)
        entry["estimated_elo"] = entry.get("elo")
        entry["optimizer_present"] = bool(entry.get("optimizer", False))
        entry["compatibility_ratio"] = None
        entry["strict_resume_ok"] = False

        if entry.get("error"):
            catalog.append(entry)
            continue

        try:
            checkpoint = load_checkpoint_file(str(checkpoint_path), device)
        except Exception as exc:
            entry["error"] = f"load failed: {exc}"
            catalog.append(entry)
            continue

        model_state = checkpoint.get("model_state_dict")
        if not isinstance(model_state, dict):
            entry["error"] = "missing model_state_dict"
            catalog.append(entry)
            continue
        entry["checkpoint_role"] = checkpoint.get("checkpoint_role")
        saved_il_dataset = (
            checkpoint.get("il_dataset")
            or checkpoint.get("v10_dataset")
            or {}
        )
        if not isinstance(saved_il_dataset, dict):
            saved_il_dataset = {}
        entry["il_dataset_id"] = (
            checkpoint.get("il_dataset_id")
            or checkpoint.get("v10_dataset_id")
            or saved_il_dataset.get("dataset_id")
        )
        sampler_state = checkpoint.get("adaptive_sampler_state")
        saved_epoch_size = _safe_int(checkpoint.get("adaptive_epoch_size"))
        if saved_epoch_size is None and isinstance(sampler_state, dict):
            saved_epoch_size = _safe_int(sampler_state.get("epoch_size"))
        entry["adaptive_epoch_size"] = saved_epoch_size
        optimizer_state = checkpoint.get("optimizer_state_dict")
        optimizer_policy = checkpoint.get("optimizer_policy")
        if optimizer_policy is None and isinstance(optimizer_state, dict):
            optimizer_policy = optimizer_state.get("optimizer_policy")
        entry["optimizer_policy"] = normalize_optimizer_name(
            optimizer_policy or "adamw"
        )
        normuon_axis = checkpoint.get("normuon_axis")
        if normuon_axis is None and isinstance(optimizer_state, dict):
            normuon_axis = optimizer_state.get("normuon_axis")
        entry["normuon_axis"] = normalize_normuon_axis(normuon_axis)
        scheduler_state = checkpoint.get("scheduler_state_dict")
        if not isinstance(scheduler_state, dict):
            scheduler_state = {}
        scheduler_name = checkpoint.get("il_scheduler_name")
        if scheduler_name is None:
            scheduler_name = scheduler_state.get("scheduler_name", "cosine")
        entry["il_scheduler_name"] = normalize_il_scheduler_name(scheduler_name)
        if entry["il_scheduler_name"] == "wsd":
            entry["scheduler_total_epochs"] = scheduler_state.get("total_epochs")
            entry["scheduler_wsd_settings"] = {
                key: scheduler_state.get(key)
                for key in _WSD_RESUME_SETTING_KEYS
            }
            entry["scheduler_remaining_cooldown"] = scheduler_state.get(
                "remaining_cooldown_epochs"
            )
            if entry["scheduler_remaining_cooldown"] is None:
                try:
                    active_decay_start = scheduler_state.get(
                        "actual_decay_start_epoch"
                    )
                    if active_decay_start is None:
                        active_decay_start = scheduler_state.get("decay_start_epoch")
                    active_decay_end = scheduler_state.get("active_decay_end_epoch")
                    if active_decay_end is None:
                        active_decay_end = (
                            int(active_decay_start)
                            + int(scheduler_state.get("decay_epochs"))
                        )
                    entry["scheduler_remaining_cooldown"] = max(
                        0,
                        int(active_decay_end) - int(scheduler_state.get("last_epoch", 0)),
                    )
                except (TypeError, ValueError, OverflowError):
                    pass
            if entry["scheduler_remaining_cooldown"] is not None:
                entry["scheduler_finished"] = (
                    int(entry["scheduler_remaining_cooldown"]) == 0
                )
            if not entry.get("scheduler_finished") and isinstance(optimizer_state, dict):
                param_groups = optimizer_state.get("param_groups", [])
                if (
                    isinstance(param_groups, list)
                    and param_groups
                    and all(
                        isinstance(group, dict)
                        and _safe_float(group.get("lr")) == 0.0
                        for group in param_groups
                    )
                ):
                    entry["scheduler_finished"] = True

        compat = _compute_compatibility(target_state, model_state)
        source_architecture = str(entry.get("architecture_id") or "se_cnn_v9")
        architecture_compatible = (
            not target_architecture or source_architecture == target_architecture
        )
        if not architecture_compatible:
            compat["strict_resume_ok"] = False
        if entry.get("checkpoint_role") == "inference":
            compat["strict_resume_ok"] = False
        entry.update(compat)
        entry["architecture_compatible"] = architecture_compatible
        catalog.append(entry)

    return sort_entries_by_folder_and_elo(catalog)


def _print_checkpoint_catalog(catalog, start_mode):
    if not catalog:
        print("\nNo checkpoints available.")
        return

    mode_label = "Resume" if start_mode == "resume" else "Transfer"
    print_model_table(
        catalog,
        title=f"Available Checkpoints ({mode_label})",
        show_folder=True,
        show_version=True,
        show_modified=True,
        show_swa=True,
        show_opt=True,
        show_compat=True,
        show_strict=True,
        group_by_folder=True,
    )


def _choose_checkpoint_path(catalog):
    if not catalog:
        return None

    valid_entries = [entry for entry in catalog if not entry.get("error")]
    if not valid_entries:
        return None

    if not sys.stdin.isatty():
        return valid_entries[0]["path"]

    while True:
        try:
            choice = input(f"Select checkpoint [1-{len(catalog)}] (default 1): ").strip()
        except EOFError:
            choice = "1"

        if not choice:
            choice = "1"

        try:
            idx = int(choice)
            if 1 <= idx <= len(catalog):
                selected = catalog[idx - 1]
                if selected.get("error"):
                    print("Selected checkpoint is invalid. Choose another one.")
                    continue
                return selected["path"]
        except ValueError:
            pass

        print(f"Invalid choice. Enter a number from 1 to {len(catalog)}.")


def _find_checkpoint_entry(catalog, checkpoint_path):
    for entry in catalog:
        if entry.get("path") == checkpoint_path:
            return entry
    return None


def _print_transfer_report(report):
    print("Transfer report:")
    print(f"  matched tensors:  {report['matched_tensors']}/{report['total_tensors']}")
    print(
        f"  matched elements: {report['matched_elements']:,}/{report['total_elements']:,} "
        f"({report['match_ratio']:.1%})"
    )
    print(f"  shape mismatches: {len(report['shape_mismatch'])}")
    print(f"  missing tensors:  {len(report['missing_keys'])}")
    print(f"  unexpected keys:  {len(report['unexpected_keys'])}")


def _build_transfer_report_preview(target_state, source_state):
    """Build transfer compatibility report without mutating model weights."""
    target_keys = set(target_state.keys())
    normalized_source = _normalize_source_state(source_state, target_keys)

    matched_keys = []
    missing_keys = []
    unexpected_keys = []
    shape_mismatch = []

    for key, tensor in normalized_source.items():
        if key not in target_state:
            unexpected_keys.append(key)
            continue
        if target_state[key].shape != tensor.shape:
            shape_mismatch.append((key, tuple(tensor.shape), tuple(target_state[key].shape)))
            continue
        matched_keys.append(key)

    matched_set = set(matched_keys)
    for key in target_state.keys():
        if key not in matched_set:
            missing_keys.append(key)

    matched_elements = sum(target_state[k].numel() for k in matched_keys)
    total_elements = sum(v.numel() for v in target_state.values())

    return {
        "matched_keys": matched_keys,
        "missing_keys": missing_keys,
        "unexpected_keys": unexpected_keys,
        "shape_mismatch": shape_mismatch,
        "matched_tensors": len(matched_keys),
        "total_tensors": len(target_state),
        "matched_elements": matched_elements,
        "total_elements": total_elements,
        "match_ratio": (matched_elements / total_elements) if total_elements else 0.0,
    }


def _infer_changed_parameter_names(model, transfer_report):
    """Infer parameter tensors that were not transferred (shape mismatch/missing)."""
    changed_keys = set(transfer_report.get("missing_keys", []))
    for entry in transfer_report.get("shape_mismatch", []):
        if entry:
            changed_keys.add(entry[0])

    if not changed_keys:
        return []

    changed_prefixes = set()
    for key in changed_keys:
        if "." in key:
            changed_prefixes.add(key.rsplit(".", 1)[0])
        else:
            changed_prefixes.add(key)

    changed_params = set()
    for param_name, _ in model.named_parameters():
        if param_name in changed_keys:
            changed_params.add(param_name)
            continue
        for prefix in changed_prefixes:
            if param_name.startswith(prefix + "."):
                changed_params.add(param_name)
                break

    return sorted(changed_params)


def plan_il_startup(
    model,
    device,
    base_dir,
    best_model_path,
    il_dir,
    start_mode=None,
    base_learning_rate=None,
    fallback_best_paths=(),
    normuon_axis=None,
    wsd_current_settings=None,
):
    """Interactive startup menu + checkpoint selection (no state loading yet)."""
    available_checkpoints = _collect_il_checkpoints(
        best_model_path, il_dir, fallback_best_paths
    )
    catalog_base_dir = best_model_path.parent
    selected_checkpoint = None
    checkpoint_catalog = []

    has_checkpoints = len(available_checkpoints) > 0
    if start_mode not in {"new", "resume", "transfer"}:
        start_mode = ask_il_start_mode(has_checkpoints=has_checkpoints)
    elif not has_checkpoints and start_mode in {"resume", "transfer"}:
        _print_block_title("IL Startup")
        print("No checkpoints found. Starting new training.")
        start_mode = "new"

    if start_mode in {"resume", "transfer"}:
        print("\nScanning checkpoints (metrics + compatibility)...")
        checkpoint_catalog = _build_checkpoint_catalog(available_checkpoints, model, device, catalog_base_dir)
        _print_checkpoint_catalog(checkpoint_catalog, start_mode)
        selected_checkpoint = _choose_checkpoint_path(checkpoint_catalog)

    if start_mode in {"resume", "transfer"} and selected_checkpoint is None:
        print("WARNING: No valid checkpoint available. Falling back to new training.")
        start_mode = "new"

    selected_entry = _find_checkpoint_entry(checkpoint_catalog, selected_checkpoint)
    wsd_resume_schedule_choice = "saved"
    if start_mode == "resume" and selected_entry is not None:
        saved_policy = normalize_optimizer_name(
            selected_entry.get("optimizer_policy", "adamw")
        )
        _validate_normuon_axis_resume(
            saved_policy,
            selected_entry.get("normuon_axis", "row"),
            normuon_axis,
        )
        if (
            normalize_il_scheduler_name(
                selected_entry.get("il_scheduler_name", "cosine")
            ) == "wsd"
            and normalize_il_scheduler_name(
                (wsd_current_settings or {}).get("scheduler_name", "cosine")
            ) == "wsd"
            and selected_entry.get("scheduler_finished") is not True
            and selected_entry.get("architecture_compatible") is not False
        ):
            wsd_resume_schedule_choice = ask_il_wsd_resume_schedule_choice(
                selected_entry.get("scheduler_wsd_settings"),
                wsd_current_settings,
            )
    selected_checkpoint_label = None
    transfer_freeze_epochs = 0
    transfer_trainable_param_names = []
    transfer_post_unfreeze_lr = None
    transfer_post_unfreeze_lr_suggested = None

    if selected_checkpoint is not None:
        selected_checkpoint_label = _path_relative_to_base(selected_checkpoint, catalog_base_dir)

    # Ask transfer warmup settings immediately after checkpoint selection
    # (before logger init and data loading).
    if start_mode == "transfer" and selected_checkpoint is not None:
        try:
            checkpoint = load_checkpoint_file(str(selected_checkpoint), device)
            model_state = checkpoint.get("model_state_dict")
            if isinstance(model_state, dict):
                target_keys = set(model.state_dict().keys())
                normalized_state = _normalize_source_state(model_state, target_keys)
                preview_report = _build_transfer_report_preview(model.state_dict(), normalized_state)
                transfer_trainable_param_names = _infer_changed_parameter_names(model, preview_report)
                if transfer_trainable_param_names:
                    compatibility_ratio = None
                    if selected_entry is not None:
                        compatibility_ratio = selected_entry.get("compatibility_ratio")
                    transfer_post_unfreeze_lr_suggested = suggest_transfer_post_unfreeze_lr(
                        base_learning_rate,
                        compatibility_ratio=compatibility_ratio,
                    )
                    print(
                        "Transfer warmup candidates "
                        f"(changed params): {len(transfer_trainable_param_names)}"
                    )
                    if transfer_post_unfreeze_lr_suggested is not None:
                        compat_info = "n/a"
                        if compatibility_ratio is not None:
                            compat_info = f"{float(compatibility_ratio) * 100:.2f}%"
                        print(
                            "Transfer LR suggestion after full unfreeze: "
                            f"{transfer_post_unfreeze_lr_suggested:.6g} "
                            f"(compatibility={compat_info}, current_lr={float(base_learning_rate):.6g})"
                        )
                    transfer_freeze_epochs = ask_transfer_freeze_epochs(default_epochs=0)
                    transfer_post_unfreeze_lr = ask_transfer_post_unfreeze_lr(
                        default_lr=transfer_post_unfreeze_lr_suggested
                    )
                else:
                    print("Transfer warmup skipped: no changed trainable params detected.")
            else:
                print("Transfer warmup skipped: checkpoint has no model_state_dict.")
        except Exception as exc:
            print(f"Transfer warmup setup warning: {exc}")

    return {
        "start_mode": start_mode,
        "selected_checkpoint": selected_checkpoint,
        "selected_checkpoint_label": selected_checkpoint_label,
        "selected_entry": selected_entry,
        "wsd_resume_schedule_choice": wsd_resume_schedule_choice,
        "transfer_freeze_epochs": transfer_freeze_epochs,
        "transfer_trainable_param_names": transfer_trainable_param_names,
        "transfer_post_unfreeze_lr": transfer_post_unfreeze_lr,
        "transfer_post_unfreeze_lr_suggested": transfer_post_unfreeze_lr_suggested,
    }


def apply_il_startup_plan(startup_plan, model, optimizer, scheduler, scaler, device):
    """Apply previously selected startup plan (loads checkpoint states if needed)."""
    start_mode = startup_plan.get("start_mode", "new")
    selected_checkpoint = startup_plan.get("selected_checkpoint", None)
    selected_checkpoint_label = startup_plan.get("selected_checkpoint_label", None)
    selected_entry = startup_plan.get("selected_entry", None)

    if start_mode in {"resume", "transfer"} and selected_checkpoint is None:
        print("WARNING: Startup plan has no checkpoint. Falling back to new training.")
        start_mode = "new"

    start_epoch = 0
    best_val_loss = float("inf")
    patience_counter = 0
    estimated_elo = None
    estimated_elo_epoch = None
    estimated_elo_nn = None
    estimated_elo_nn_se = None
    estimated_elo_nn_ci95 = None
    estimated_elo_mcts = None
    estimated_elo_mcts_se = None
    estimated_elo_mcts_ci95 = None
    estimated_elo_mcts_simulations = None
    history_csv = None
    selected_compatibility_ratio = None
    transfer_match_ratio = None
    transfer_freeze_epochs = int(startup_plan.get("transfer_freeze_epochs", 0) or 0)
    transfer_trainable_param_names = list(startup_plan.get("transfer_trainable_param_names") or [])
    transfer_post_unfreeze_lr = _safe_float(startup_plan.get("transfer_post_unfreeze_lr"))
    adaptive_sampler_state = None
    adaptive_dataset_id = None
    adaptive_pool_factor = None
    adaptive_epoch_size = None
    il_dataset_id = None
    il_legacy_data_transition = False
    v10_dataset_id = None
    v10_legacy_validation = False
    resume_rng_state = None

    if start_mode in {"resume", "transfer"}:
        if selected_checkpoint_label is None:
            selected_checkpoint_label = str(selected_checkpoint)
        print(f"\nLoading startup checkpoint: {selected_checkpoint_label}")
        if selected_entry is not None and not selected_entry.get("error"):
            top1 = selected_entry.get("top1")
            val_loss = selected_entry.get("val_loss")
            policy_loss = selected_entry.get("policy_loss")
            selected_elo = selected_entry.get("estimated_elo")
            selected_elo_nn = selected_entry.get("elo_nn")
            selected_elo_mcts = selected_entry.get("elo_mcts")
            selected_elo_mcts_sims = selected_entry.get("elo_mcts_simulations")
            selected_compatibility_ratio = selected_entry.get("compatibility_ratio")
            top1_info = f"{top1 * 100:.2f}%" if top1 is not None else "n/a"
            loss_info = f"{val_loss:.4f}" if val_loss is not None else "n/a"
            pol_loss_info = f"{policy_loss:.4f}" if policy_loss is not None else "n/a"
            elo_info = (
                f"{int(round(float(selected_elo)))}"
                if selected_elo is not None
                else "n/a"
            )
            elo_nn_info = (
                f"{int(round(float(selected_elo_nn)))}"
                if selected_elo_nn is not None
                else "n/a"
            )
            if selected_elo_mcts is not None:
                elo_mcts_info = f"{int(round(float(selected_elo_mcts)))}"
                if selected_elo_mcts_sims is not None:
                    elo_mcts_info += f"@{int(selected_elo_mcts_sims)}"
            else:
                elo_mcts_info = "n/a"
            compat_info = f"{(selected_compatibility_ratio or 0.0) * 100:.2f}%"
            strict_info = "yes" if selected_entry.get("strict_resume_ok", False) else "no"
            print(
                "  checkpoint stats: "
                f"top1={top1_info}, val_loss={loss_info}, policy_loss={pol_loss_info}, "
                f"EloNN={elo_nn_info}, EloMCTS={elo_mcts_info}, legacy_elo={elo_info}, "
                f"compatibility={compat_info}, strict_resume={strict_info}"
            )
        elif selected_entry is not None and selected_entry.get("error"):
            print(f"  checkpoint scan warning: {selected_entry['error']}")

        checkpoint = load_checkpoint_file(str(selected_checkpoint), device)
        if (
            start_mode == "resume"
            and checkpoint.get("checkpoint_role") == "inference"
        ):
            raise ValueError(
                "This is an inference-only best checkpoint and cannot resume training. "
                "Choose the run's latest.pt checkpoint for full resume, or select Transfer."
            )
        if "model_state_dict" not in checkpoint:
            raise KeyError(f"Checkpoint missing 'model_state_dict': {selected_checkpoint}")
        if start_mode == "resume":
            adaptive_sampler_state = checkpoint.get("adaptive_sampler_state")
            adaptive_dataset_id = checkpoint.get("adaptive_dataset_id")
            adaptive_pool_factor = _safe_float(checkpoint.get("adaptive_pool_factor"))
            adaptive_epoch_size = _safe_int(checkpoint.get("adaptive_epoch_size"))
            if adaptive_epoch_size is None and isinstance(adaptive_sampler_state, dict):
                adaptive_epoch_size = _safe_int(adaptive_sampler_state.get("epoch_size"))
            # The old V10 writer used v10_dataset_id. New shared-pipeline
            # checkpoints write il_dataset_id for every registered encoder.
            saved_dataset_settings = (
                checkpoint.get("il_dataset")
                or checkpoint.get("v10_dataset")
                or {}
            )
            v10_dataset_id = checkpoint.get("v10_dataset_id")
            il_dataset_id = (
                checkpoint.get("il_dataset_id")
                or v10_dataset_id
                or saved_dataset_settings.get("dataset_id")
            )
            if il_dataset_id is not None:
                il_dataset_id = str(il_dataset_id)
            if not adaptive_dataset_id:
                adaptive_dataset_id = il_dataset_id
            if not adaptive_dataset_id and isinstance(adaptive_sampler_state, dict):
                adaptive_dataset_id = adaptive_sampler_state.get("dataset_id")
            # All old checkpoints predate the unified curated pool. Restore
            # model/optimizer state, then start dataset and sampler continuity
            # explicitly from the new pool.
            il_legacy_data_transition = not bool(il_dataset_id)
            v10_legacy_validation = il_legacy_data_transition
            resume_rng_state = checkpoint.get("rng_state")
        if start_mode == "resume":
            target_wsd_plan = (
                scheduler.phase_plan
                if getattr(scheduler, "scheduler_name", "cosine") == "wsd"
                else None
            )
            scheduler_state = checkpoint.get("scheduler_state_dict")
            saved_scheduler_name = checkpoint.get("il_scheduler_name")
            if saved_scheduler_name is None and isinstance(scheduler_state, dict):
                saved_scheduler_name = scheduler_state.get("scheduler_name")
            saved_scheduler_name = normalize_il_scheduler_name(
                saved_scheduler_name or "cosine"
            )
            active_scheduler_name = normalize_il_scheduler_name(
                getattr(scheduler, "scheduler_name", "cosine")
            )
            if saved_scheduler_name != active_scheduler_name:
                raise ValueError(
                    "IL resume scheduler mismatch: checkpoint uses "
                    f"{saved_scheduler_name}, while the selected config uses "
                    f"{active_scheduler_name}. Select the checkpoint's "
                    "scheduler or start a new run."
                )
            if active_scheduler_name == "wsd" and not isinstance(
                scheduler_state, dict
            ):
                raise ValueError(
                    "IL WSD resume checkpoint is missing its scheduler state. "
                    "Select another checkpoint or start a new run."
                )

            optimizer_state = checkpoint.get("optimizer_state_dict")
            saved_policy = checkpoint.get("optimizer_policy")
            if saved_policy is None and isinstance(optimizer_state, dict):
                saved_policy = optimizer_state.get("optimizer_policy")
            saved_policy = normalize_optimizer_name(saved_policy or "adamw")
            active_policy = normalize_optimizer_name(
                getattr(optimizer, "optimizer_policy", "adamw")
            )
            if saved_policy != active_policy:
                raise ValueError(
                    "IL resume optimizer mismatch: checkpoint uses "
                    f"{saved_policy}, while the selected config uses {active_policy}. "
                    "Select the checkpoint's optimizer or start a new run."
                )
            saved_axis = checkpoint.get("normuon_axis")
            if saved_axis is None and isinstance(optimizer_state, dict):
                saved_axis = optimizer_state.get("normuon_axis")
            _validate_normuon_axis_resume(
                active_policy,
                saved_axis,
                getattr(optimizer, "normuon_axis", "row"),
            )
            if isinstance(optimizer_state, dict):
                validate_optimizer_checkpoint(optimizer, optimizer_state)
        history_csv = checkpoint.get("history_csv")
        if start_mode in {"resume", "transfer"}:
            contract_mismatch = _resume_contract_mismatch(
                model, checkpoint, allow_policy_head_change=start_mode == "transfer"
            )
            if contract_mismatch:
                if start_mode == "transfer":
                    raise ValueError(
                        "IL transfer is unsupported across different model/data "
                        f"contracts ({contract_mismatch}). Start a fresh run or "
                        "select a checkpoint with the same architecture, encoder, "
                        "history depth, input planes, and policy codec."
                    )
                raise ValueError(
                    "Full IL resume is incompatible with the selected model profile "
                    f"({contract_mismatch}). Choose New or Transfer explicitly."
                )
        target_keys = set(model.state_dict().keys())
        normalized_model_state = _normalize_source_state(checkpoint["model_state_dict"], target_keys)

        estimated_elo = _safe_float(
            checkpoint.get("estimated_elo", checkpoint.get("last_estimated_elo"))
        )
        estimated_elo_nn = _safe_float(
            checkpoint.get("estimated_elo_nn", checkpoint.get("last_estimated_elo_nn"))
        )
        estimated_elo_nn_se = _safe_float(checkpoint.get("estimated_elo_nn_se"))
        nn_ci_low = _safe_float(checkpoint.get("estimated_elo_nn_ci95_low"))
        nn_ci_high = _safe_float(checkpoint.get("estimated_elo_nn_ci95_high"))
        if nn_ci_low is not None and nn_ci_high is not None:
            estimated_elo_nn_ci95 = [nn_ci_low, nn_ci_high]
        estimated_elo_mcts = _safe_float(
            checkpoint.get("estimated_elo_mcts", checkpoint.get("last_estimated_elo_mcts"))
        )
        estimated_elo_mcts_se = _safe_float(checkpoint.get("estimated_elo_mcts_se"))
        mcts_ci_low = _safe_float(checkpoint.get("estimated_elo_mcts_ci95_low"))
        mcts_ci_high = _safe_float(checkpoint.get("estimated_elo_mcts_ci95_high"))
        if mcts_ci_low is not None and mcts_ci_high is not None:
            estimated_elo_mcts_ci95 = [mcts_ci_low, mcts_ci_high]
        estimated_elo_mcts_simulations = _safe_int(
            checkpoint.get("estimated_elo_mcts_simulations")
        )
        estimated_elo_epoch = _safe_int(checkpoint.get("estimated_elo_epoch"))
        if estimated_elo_epoch is None:
            epoch_from_ckpt = _safe_int(checkpoint.get("epoch"))
            if epoch_from_ckpt is not None:
                estimated_elo_epoch = epoch_from_ckpt + 1
        if estimated_elo is None and selected_entry is not None:
            estimated_elo = _safe_float(selected_entry.get("estimated_elo"))
        if selected_entry is not None:
            if estimated_elo_nn is None:
                estimated_elo_nn = _safe_float(selected_entry.get("elo_nn"))
            if estimated_elo_mcts is None:
                estimated_elo_mcts = _safe_float(selected_entry.get("elo_mcts"))
            if estimated_elo_mcts_simulations is None:
                estimated_elo_mcts_simulations = _safe_int(
                    selected_entry.get("elo_mcts_simulations")
                )

        if start_mode == "resume":
            try:
                model.load_state_dict(normalized_model_state)
                print("Resume: model state loaded")
                start_epoch = int(checkpoint.get("epoch", -1)) + 1
                optimizer_state_loaded = False

                if "optimizer_state_dict" in checkpoint:
                    try:
                        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                        optimizer_state_loaded = True
                        print("Resume: optimizer state loaded")
                    except Exception as exc:
                        print(f"WARNING: Failed to load optimizer state ({exc}). Using fresh optimizer.")
                else:
                    print("WARNING: Resume checkpoint has no optimizer state.")

                if scheduler is not None and "scheduler_state_dict" in checkpoint:
                    if optimizer_state_loaded or getattr(scheduler, "scheduler_name", "cosine") == "wsd":
                        try:
                            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
                            print("Resume: scheduler state loaded")
                        except Exception as exc:
                            if getattr(scheduler, "scheduler_name", "cosine") == "wsd":
                                raise ValueError(
                                    f"Failed to restore WSD scheduler state: {exc}"
                                ) from exc
                            print(f"WARNING: Failed to load scheduler state ({exc}).")
                    else:
                        print("Resume: scheduler state skipped because optimizer state was not loaded.")

                if scaler is not None and "scaler_state_dict" in checkpoint:
                    try:
                        scaler.load_state_dict(checkpoint["scaler_state_dict"])
                        print("Resume: GradScaler state loaded")
                    except Exception as exc:
                        print(f"WARNING: Failed to load GradScaler state ({exc}).")

                rng_state = checkpoint.get("rng_state")
                if isinstance(rng_state, dict):
                    try:
                        cpu_state = rng_state.get("torch_cpu")
                        if cpu_state is not None:
                            torch.set_rng_state(cpu_state.detach().cpu() if hasattr(cpu_state, "detach") else cpu_state)
                        cuda_states = rng_state.get("torch_cuda") or []
                        if torch.cuda.is_available() and cuda_states:
                            torch.cuda.set_rng_state_all([
                                state.detach().cpu() if hasattr(state, "detach") else state
                                for state in cuda_states
                            ])
                        print("Resume: RNG state loaded")
                    except Exception as exc:
                        print(f"WARNING: Failed to load RNG state ({exc}).")

                if getattr(scheduler, "scheduler_name", "cosine") == "wsd":
                    saved_best_monitor = checkpoint.get("best_val_loss")
                    if saved_best_monitor is None:
                        saved_best_monitor = checkpoint.get(
                            "early_stop_monitor_loss",
                            checkpoint.get("loss", float("inf")),
                        )
                    best_val_loss = float(saved_best_monitor)
                else:
                    best_val_loss = float(
                        checkpoint.get("best_val_loss", checkpoint.get("loss", float("inf")))
                    )
                patience_counter = int(checkpoint.get("patience_counter", 0))
                loaded_scheduler_state = checkpoint.get("scheduler_state_dict")
                if (
                    getattr(scheduler, "scheduler_name", "cosine") == "wsd"
                    and isinstance(loaded_scheduler_state, dict)
                    and int(loaded_scheduler_state.get("state_version", 1)) < 2
                    and scheduler.significant_improvement_reference is None
                ):
                    # In WSD v1 best_val_loss was also the min_delta baseline.
                    # Reuse it for legacy resumes; if unavailable, seed from
                    # this checkpoint's monitored validation and clear stale
                    # patience because its comparison baseline is unknown.
                    restore_legacy_wsd_plateau_reference(
                        scheduler,
                        loaded_scheduler_state,
                        best_monitor_loss=best_val_loss,
                        latest_monitor_loss=checkpoint.get("early_stop_monitor_loss"),
                    )
                if il_legacy_data_transition:
                    # Preserve loaded model, optimizer and LR trajectory, but
                    # establish a fresh comparison baseline for the curated
                    # validation split used by the shared data pipeline.
                    best_val_loss = float("inf")
                    patience_counter = 0
                    if getattr(scheduler, "scheduler_name", "cosine") == "wsd":
                        scheduler.set_significant_improvement_reference(
                            None,
                            reset_bad_epochs=True,
                        )
                    print(
                        "Resume: legacy checkpoint has no curated dataset identity. "
                        "The validation monitor baseline was reset."
                    )
                if (
                    getattr(scheduler, "scheduler_name", "cosine") == "wsd"
                    and startup_plan.get("wsd_resume_schedule_choice") == "current"
                ):
                    if scheduler.adopt_resume_plan(target_wsd_plan):
                        print(
                            "Resume: current WSD settings applied from the loaded "
                            f"learning rate; decay reaches zero at epoch {scheduler.decay_end_epoch}."
                        )
                    else:
                        print(
                            "Resume: current WSD settings were not applied because "
                            "the schedule is finished or the selected target has no future epochs."
                        )
                if estimated_elo is not None:
                    elo_epoch_info = (
                        f" (epoch {estimated_elo_epoch})"
                        if estimated_elo_epoch is not None
                        else ""
                    )
                    print(f"Resume: last known Elo={int(round(float(estimated_elo)))}{elo_epoch_info}")
                print(f"Resume: continuing from epoch {start_epoch + 1}")
            except RuntimeError as exc:
                print(f"WARNING: Full resume failed ({exc})")
                print("Falling back to transfer mode (matching tensors only).")
                transfer_report = transfer_matching_weights(model, normalized_model_state)
                transfer_match_ratio = transfer_report.get("match_ratio")
                _print_transfer_report(transfer_report)
                transfer_trainable_param_names = _infer_changed_parameter_names(model, transfer_report)
                if transfer_trainable_param_names:
                    print(
                        "Transfer warmup candidates "
                        f"(changed params): {len(transfer_trainable_param_names)}"
                    )
                    transfer_freeze_epochs = ask_transfer_freeze_epochs(default_epochs=0)
                    transfer_post_unfreeze_lr = ask_transfer_post_unfreeze_lr(default_lr=transfer_post_unfreeze_lr)
                else:
                    print("Transfer warmup skipped: no changed trainable params detected.")
                start_mode = "transfer"
                start_epoch = 0
                best_val_loss = float("inf")
                patience_counter = 0
        else:
            transfer_report = transfer_matching_weights(model, normalized_model_state)
            transfer_match_ratio = transfer_report.get("match_ratio")
            _print_transfer_report(transfer_report)
            if not transfer_trainable_param_names:
                transfer_trainable_param_names = _infer_changed_parameter_names(model, transfer_report)
                if not transfer_trainable_param_names:
                    print("Transfer warmup skipped: no changed trainable params detected.")

    return {
        "start_mode": start_mode,
        "selected_checkpoint": selected_checkpoint,
        "selected_checkpoint_label": selected_checkpoint_label,
        "start_epoch": start_epoch,
        "best_val_loss": best_val_loss,
        "patience_counter": patience_counter,
        "estimated_elo": estimated_elo,
        "estimated_elo_epoch": estimated_elo_epoch,
        "estimated_elo_nn": estimated_elo_nn,
        "estimated_elo_nn_se": estimated_elo_nn_se,
        "estimated_elo_nn_ci95": estimated_elo_nn_ci95,
        "estimated_elo_mcts": estimated_elo_mcts,
        "estimated_elo_mcts_se": estimated_elo_mcts_se,
        "estimated_elo_mcts_ci95": estimated_elo_mcts_ci95,
        "estimated_elo_mcts_simulations": estimated_elo_mcts_simulations,
        "history_csv": history_csv,
        "selected_compatibility_ratio": selected_compatibility_ratio,
        "transfer_match_ratio": transfer_match_ratio,
        "transfer_freeze_epochs": transfer_freeze_epochs,
        "transfer_trainable_param_names": transfer_trainable_param_names,
        "transfer_post_unfreeze_lr": transfer_post_unfreeze_lr,
        "adaptive_sampler_state": adaptive_sampler_state,
        "adaptive_dataset_id": adaptive_dataset_id,
        "adaptive_pool_factor": adaptive_pool_factor,
        "adaptive_epoch_size": adaptive_epoch_size,
        "il_dataset_id": il_dataset_id,
        "il_legacy_data_transition": il_legacy_data_transition,
        "v10_dataset_id": v10_dataset_id,
        "v10_legacy_validation": v10_legacy_validation,
        "resume_rng_state": resume_rng_state,
    }
