"""RL startup flow (menu, checkpoint catalog, resume/transfer loading)."""

from pathlib import Path
import sys

from src.model import (
    load_checkpoint_file,
    normalize_state_dict_keys,
    resolve_model_spec,
    transfer_matching_weights,
)
from src.training.optimizers import validate_optimizer_checkpoint
from src.models.catalog import (
    load_checkpoint_metadata,
    print_model_table,
    sort_entries_by_folder_and_elo,
)


def _print_block_title(title):
    line = "=" * 76
    print(f"\n{line}")
    print(f" {title}")
    print(line)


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


def _architecture_mismatch(model, checkpoint):
    """Prevent partial tensor transfer between unrelated registered models."""
    target_spec = getattr(model, "model_spec", None)
    if not isinstance(target_spec, dict):
        return None
    model_config = getattr(model, "model_config", {}) or {}
    source_spec = resolve_model_spec({"model": dict(model_config)}, checkpoint)
    target_architecture = target_spec.get("architecture_id")
    source_architecture = source_spec.get("architecture_id")
    if target_architecture != source_architecture:
        return f"current={target_architecture!r}, checkpoint={source_architecture!r}"
    return None


def select_best_il_checkpoint(best_checkpoint, swa_checkpoint=None):
    """Choose SWA only when it beats canonical best on the same IL monitor.

    ``best_model_il.pt`` is selected during IL by the configured validation
    monitor. An SWA file is optional and must carry a directly comparable
    monitor result; its mere existence is not evidence that it is stronger.
    """
    best_path = Path(best_checkpoint)
    swa_path = Path(swa_checkpoint) if swa_checkpoint is not None else (
        best_path.parent / "best_model_il_swa.pt"
    )
    candidates = []
    for kind, path in (("best", best_path), ("swa", swa_path)):
        if not path.exists():
            continue
        metadata = load_checkpoint_metadata(path)
        if metadata.get("error"):
            continue
        candidates.append((kind, path, metadata))

    if not candidates:
        return best_path, "no readable IL checkpoint metadata; using configured best path"

    canonical = next((item for item in candidates if item[0] == "best"), None)
    swa = next((item for item in candidates if item[0] == "swa"), None)
    if canonical is None:
        return swa[1], "canonical best missing; using available SWA checkpoint"
    if swa is None:
        return canonical[1], "SWA checkpoint unavailable; using canonical IL best"

    best_meta = canonical[2]
    swa_meta = swa[2]
    best_monitor = str(best_meta.get("early_stop_monitor") or "").strip()
    swa_monitor = str(swa_meta.get("early_stop_monitor") or "").strip()
    best_loss = _safe_float(best_meta.get("early_stop_monitor_loss"))
    swa_loss = _safe_float(swa_meta.get("early_stop_monitor_loss"))
    if (
        best_loss is not None
        and swa_loss is not None
        and best_monitor
        and best_monitor == swa_monitor
    ):
        if swa_loss < best_loss:
            return swa[1], (
                f"SWA wins IL monitor: {swa_loss:.5f} < {best_loss:.5f}"
            )
        return canonical[1], (
            f"canonical best wins IL monitor: {best_loss:.5f} <= {swa_loss:.5f}"
        )

    return canonical[1], (
        "SWA has no directly comparable IL monitor; using canonical best_model_il.pt"
    )


def _path_relative_to_base(path, base_dir):
    try:
        return str(path.resolve().relative_to(base_dir.resolve()))
    except ValueError:
        return str(path)


def _normalize_source_state(source_state, target_keys):
    normalized = {}
    for key, tensor in source_state.items():
        if key in target_keys:
            norm_key = key
        elif key.startswith("module.") and key[7:] in target_keys:
            norm_key = key[7:]
        else:
            norm_key = key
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


def _load_with_allowed_missing_prefixes(model, checkpoint, allowed_missing_prefixes):
    """Strictly load every shared tensor while retaining new optional heads."""
    model_state = checkpoint.get("model_state_dict")
    if not isinstance(model_state, dict):
        raise KeyError("missing model_state_dict")
    target_state = model.state_dict()
    normalized = normalize_state_dict_keys(
        model_state,
        target_keys=set(target_state),
    )
    unexpected = [key for key in normalized if key not in target_state]
    shape_mismatch = [
        key
        for key, tensor in normalized.items()
        if key in target_state and tuple(tensor.shape) != tuple(target_state[key].shape)
    ]
    missing = [key for key in target_state if key not in normalized]
    disallowed_missing = [
        key
        for key in missing
        if not any(str(key).startswith(prefix) for prefix in allowed_missing_prefixes)
    ]
    if unexpected or shape_mismatch or disallowed_missing:
        raise RuntimeError(
            "checkpoint is not a compatible optional-head upgrade: "
            f"missing={disallowed_missing}, shape_mismatch={shape_mismatch}, "
            f"unexpected={unexpected}"
        )
    model.load_state_dict(normalized, strict=False)
    return missing


def _is_diagnostic_candidate_checkpoint(path):
    path = Path(path)
    return path.name.endswith("_candidate.pt") or any(
        "_candidate_archive" in part for part in path.parts
    )


def _collect_rl_checkpoints(
    models_dir, best_model_rl_path, rl_dir, fallback_best_paths=()
):
    """Return only checkpoints that belong to the RL checkpoint namespace.

    IL checkpoints remain valid for NEW/SELECT initialization, but they cannot
    restore an RL optimizer/replay runtime and therefore must not be offered by
    the RESUME picker. Keep archived RL runs selectable from their subfolders.
    """
    candidates = []
    for path in (best_model_rl_path, *tuple(fallback_best_paths or ())):
        path = Path(path)
        if path.exists() and path not in candidates:
            candidates.append(path)

    rl_checkpoints = sorted(
        (
            path
            for path in Path(rl_dir).rglob("*.pt")
            if path.is_file()
            and ".replay." not in path.name
            and not path.name.endswith(".replay.pt")
            and not _is_diagnostic_candidate_checkpoint(path)
        ),
        key=lambda path: (-path.stat().st_mtime, str(path).lower()),
    )
    for checkpoint in rl_checkpoints:
        if checkpoint not in candidates:
            candidates.append(checkpoint)

    return sorted(
        candidates,
        key=lambda path: (-path.stat().st_mtime, str(path).lower()),
    )


def _collect_transfer_checkpoints(
    models_dir, best_model_rl_path, rl_dir, fallback_best_paths=()
):
    """Return every model checkpoint valid for NEW/SELECT or weight transfer."""
    candidates = _collect_rl_checkpoints(
        models_dir, best_model_rl_path, rl_dir, fallback_best_paths
    )
    all_checkpoints = sorted(
        (
            path
            for path in Path(models_dir).rglob("*.pt")
            if path.is_file()
            and ".replay." not in path.name
            and not path.name.endswith(".replay.pt")
            and not _is_diagnostic_candidate_checkpoint(path)
        ),
        key=lambda path: (-path.stat().st_mtime, str(path).lower()),
    )
    for checkpoint in all_checkpoints:
        if checkpoint not in candidates:
            candidates.append(checkpoint)
    return candidates


def _normalize_rl_run_version(value):
    value = str(value or "").strip().casefold()
    return value if value.startswith("rl") else f"rl{value}"


_RESUME_ARCHIVE_IDENTITY_REQUIRED_FIELDS = (
    "run_manifest_path",
    "run_manifest_sha256_at_start",
    "initial_checkpoint_path",
    "initial_checkpoint_sha256",
    "seed",
    "git_commit",
    "source_tree_sha256",
    "effective_config_sha256",
)


def _resume_archive_forkable_changes(saved_identity, current_identity):
    """List code/config identity changes safe for a lineage-recorded archive fork.

    Seed, Git commit, and required origin identities stay strict. Any other
    identity mismatch is left to the canonical restore validator to reject.
    """
    saved_identity = dict(saved_identity or {})
    current_identity = dict(current_identity or {})
    missing_saved = [
        key
        for key in _RESUME_ARCHIVE_IDENTITY_REQUIRED_FIELDS
        if saved_identity.get(key) is None
        or (isinstance(saved_identity.get(key), str) and not saved_identity.get(key))
    ]
    missing_current = [
        key
        for key in _RESUME_ARCHIVE_IDENTITY_REQUIRED_FIELDS
        if current_identity.get(key) is None
        or (isinstance(current_identity.get(key), str) and not current_identity.get(key))
    ]
    if missing_saved or missing_current:
        missing = sorted(set(missing_saved + missing_current))
        raise ValueError(
            "Incomplete RL candidate archive identity; missing "
            + ", ".join(missing)
        )
    checked_fields = (
        "seed",
        "git_commit",
        "source_tree_sha256",
        "effective_config_sha256",
    )
    mismatches = {
        key
        for key in checked_fields
        if saved_identity.get(key) != current_identity.get(key)
    }
    forkable = {"source_tree_sha256", "effective_config_sha256"}
    if mismatches and mismatches <= forkable:
        return tuple(sorted(mismatches))
    return ()


def _suggest_start_mode_default(
    best_model_rl_path,
    rl_dir,
    fallback_best_paths=(),
    *,
    preferred_rl_version=None,
    preferred_architecture_id=None,
):
    """Prefer the current run's newest RL checkpoint with an optimizer."""
    rl_candidates = _collect_rl_checkpoints(
        Path(best_model_rl_path).parent,
        best_model_rl_path,
        rl_dir,
        fallback_best_paths,
    )
    expected_version = (
        _normalize_rl_run_version(preferred_rl_version)
        if preferred_rl_version else None
    )
    for checkpoint_path in rl_candidates:
        entry = load_checkpoint_metadata(checkpoint_path)
        if entry.get("error"):
            continue

        if (
            expected_version is not None
            and _normalize_rl_run_version(entry.get("rl_run_version")) != expected_version
        ):
            continue
        checkpoint_architecture = entry.get("architecture_id") or "se_cnn_v9"
        if (
            preferred_architecture_id
            and str(checkpoint_architecture) != str(preferred_architecture_id)
        ):
            continue
        optimizer_present = bool(entry.get("optimizer", False))

        if not optimizer_present:
            continue
        return "2", f"defaulting to resume: current RL run checkpoint has optimizer state ({checkpoint_path.name})"

    return "1", "defaulting to new: no compatible checkpoint for this RL run has optimizer state"


def _choose_start_mode(has_checkpoints, default_choice="2", default_hint=None):
    if not has_checkpoints:
        _print_block_title("RL Startup")
        print("No checkpoints found. Starting new RL training.")
        return "new"

    _print_block_title("RL STARTUP | choose how to initialize the learner")
    print(" [1] NEW       fresh RL run; initialize from the best IL checkpoint")
    print(" [2] RESUME    continue model, optimizer, scaler and iteration counter")
    print("               restore replay/champion state from checkpoint sidecar when available")
    print(" [3] TRANSFER  copy compatible weights; reset optimizer and schedule")

    if default_hint:
        print(f"\n Recommended: [{default_choice}]  {default_hint}")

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
            choice = input(f"\n Start mode [1/2/3, Enter={default_choice}]: ").strip().lower()
        except EOFError:
            choice = default_choice
        if not choice:
            choice = default_choice

        selected = mapping.get(choice)
        if selected is not None:
            return selected
        print("Invalid choice. Enter 1, 2, 3, or press Enter for default.")


def _choose_new_init_mode(has_default_init, has_checkpoints):
    if not has_checkpoints:
        return "default" if has_default_init else "scratch"

    print("\n Initialization source")
    print(" [1] DEFAULT   best IL checkpoint selected by the project")
    if not has_default_init:
        print("               no default checkpoint found; falls back to scratch")
    print(" [2] SELECT    choose another checkpoint manually")
    print(" [3] SCRATCH   random model weights")

    default_choice = "1" if has_default_init else "3"
    mapping = {
        "1": "default",
        "2": "select",
        "3": "scratch",
        "default": "default",
        "select": "select",
        "scratch": "scratch",
    }
    while True:
        try:
            choice = input(f" Init source [1/2/3, Enter={default_choice}]: ").strip().lower()
        except EOFError:
            choice = default_choice
        if not choice:
            choice = default_choice
        selected = mapping.get(choice)
        if selected is not None:
            return selected
        print("Invalid choice. Enter 1, 2, 3, or press Enter for default.")


def _build_metadata_catalog(candidates, base_dir, *, defer_large_payloads=True):
    """Build a picker catalog without loading model tensors for every candidate."""
    catalog = []
    for checkpoint_path in candidates:
        entry = load_checkpoint_metadata(
            checkpoint_path,
            base_dir,
            defer_large_payloads=defer_large_payloads,
        )
        entry.setdefault("path", str(checkpoint_path))
        entry["estimated_elo"] = entry.get("elo")
        entry["optimizer_present"] = bool(entry.get("optimizer", False))
        catalog.append(entry)
    return sort_entries_by_folder_and_elo(catalog)


def _print_checkpoint_catalog(catalog, start_mode):
    if not catalog:
        print("\nNo checkpoints available.")
        return

    mode_label = start_mode.capitalize()
    display_catalog = []
    for entry in catalog:
        display_entry = dict(entry)
        relative_path = Path(str(entry.get("path_rel") or ""))
        if len(relative_path.parts) > 1:
            # Several archived RL runs can contain the same checkpoint
            # filename. Show the full parent path so the picker is unambiguous.
            display_entry["folder"] = str(relative_path.parent)
        display_catalog.append(display_entry)
    print_model_table(
        display_catalog,
        title=f"Available Checkpoints ({mode_label})",
        show_folder=True,
        show_version=True,
        show_modified=True,
        show_swa=True,
        show_opt=True,
        group_by_folder=True,
    )


def _choose_checkpoint_path(catalog, *, prefer_newest=False):
    if not catalog:
        return None

    valid_entries = [entry for entry in catalog if not entry.get("error")]
    if not valid_entries:
        return None

    if not sys.stdin.isatty():
        if prefer_newest:
            valid_entries.sort(
                key=lambda entry: (
                    -float(entry.get("mtime_ts") or 0.0),
                    str(entry.get("path_rel") or "").lower(),
                )
            )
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


def plan_rl_startup(
    model,
    device,
    models_dir,
    best_model_rl_path,
    rl_dir,
    default_new_checkpoint=None,
    initial_plan=None,
    prefer_fresh_il=False,
    fallback_best_paths=(),
    preferred_rl_version=None,
    preferred_architecture_id=None,
):
    """Select a checkpoint before model construction, then validate it once."""
    initial_plan = dict(initial_plan or {})
    available_checkpoints = initial_plan.get("available_checkpoints")
    if available_checkpoints is None:
        available_checkpoints = _collect_rl_checkpoints(
            models_dir, best_model_rl_path, rl_dir, fallback_best_paths
        )
    forced_checkpoint = initial_plan.get("forced_checkpoint")
    selected_checkpoint = initial_plan.get("selected_checkpoint")
    checkpoint_catalog = []
    start_mode = initial_plan.get("start_mode")
    new_init_mode = initial_plan.get("new_init_mode", "default")

    if start_mode is None:
        if prefer_fresh_il:
            default_choice = "1"
            default_hint = "RL quality experiment: NEW from canonical IL with empty replay"
        else:
            default_choice, default_hint = _suggest_start_mode_default(
                best_model_rl_path,
                rl_dir,
                fallback_best_paths,
                preferred_rl_version=preferred_rl_version,
                preferred_architecture_id=preferred_architecture_id,
            )
        start_mode = _choose_start_mode(
            has_checkpoints=(len(available_checkpoints) > 0),
            default_choice=default_choice,
            default_hint=default_hint,
        )
        if start_mode == "new":
            available_checkpoints = _collect_transfer_checkpoints(
                models_dir,
                best_model_rl_path,
                rl_dir,
                fallback_best_paths,
            )
            has_default_init = bool(default_new_checkpoint is not None and Path(default_new_checkpoint).exists())
            new_init_mode = _choose_new_init_mode(
                has_default_init=has_default_init,
                has_checkpoints=(len(available_checkpoints) > 0),
            )
        elif start_mode == "transfer":
            available_checkpoints = _collect_transfer_checkpoints(
                models_dir,
                best_model_rl_path,
                rl_dir,
                fallback_best_paths,
            )

    if model is None:
        if start_mode == "new":
            if new_init_mode == "default":
                if default_new_checkpoint is not None and Path(default_new_checkpoint).is_file():
                    selected_checkpoint = Path(default_new_checkpoint)
            elif new_init_mode == "select":
                checkpoint_catalog = _build_metadata_catalog(
                    available_checkpoints,
                    models_dir,
                    defer_large_payloads=True,
                )
                _print_checkpoint_catalog(checkpoint_catalog, start_mode)
                selected_checkpoint = _choose_checkpoint_path(checkpoint_catalog)
                if selected_checkpoint is None:
                    print("WARNING: No valid init checkpoint selected. Falling back to default init.")
                    new_init_mode = "default"
                    if default_new_checkpoint is not None and Path(default_new_checkpoint).is_file():
                        selected_checkpoint = Path(default_new_checkpoint)
            elif new_init_mode == "scratch":
                selected_checkpoint = None
        elif start_mode in {"resume", "transfer"}:
            checkpoint_catalog = _build_metadata_catalog(
                available_checkpoints,
                models_dir,
                defer_large_payloads=(start_mode != "resume"),
            )
            if start_mode == "resume":
                checkpoint_catalog = [
                    entry for entry in checkpoint_catalog
                    if not entry.get("error") and bool(entry.get("optimizer"))
                ]
            if forced_checkpoint is not None:
                forced_path = Path(forced_checkpoint).resolve()
                forced_entries = [
                    entry for entry in checkpoint_catalog
                    if not entry.get("error")
                    and Path(str(entry.get("path", ""))).resolve() == forced_path
                ]
                if len(forced_entries) != 1:
                    requirement = (
                        "a readable RL checkpoint with optimizer state"
                        if start_mode == "resume"
                        else "a readable checkpoint"
                    )
                    raise RuntimeError(
                        f"The explicitly requested {start_mode} checkpoint is not "
                        f"a unique {requirement}: {forced_path}"
                    )
                selected_checkpoint = forced_entries[0]["path"]
            else:
                _print_checkpoint_catalog(checkpoint_catalog, start_mode)
                selected_checkpoint = _choose_checkpoint_path(
                    checkpoint_catalog,
                    prefer_newest=(start_mode == "resume"),
                )
        if start_mode in {"resume", "transfer"} and selected_checkpoint is None:
            raise RuntimeError(
                f"No valid checkpoint was selected for RL startup mode {start_mode!r}. "
                "Choose NEW explicitly if a fresh run is intended."
            )

        selected_entry = _find_checkpoint_entry(checkpoint_catalog, selected_checkpoint)
        selected_checkpoint_label = None
        if selected_checkpoint is not None:
            selected_checkpoint_label = _path_relative_to_base(selected_checkpoint, models_dir)
        return {
            "start_mode": start_mode,
            "selected_checkpoint": selected_checkpoint,
            "selected_checkpoint_label": selected_checkpoint_label,
            "selected_entry": selected_entry,
            "new_init_mode": new_init_mode,
            "available_checkpoints": available_checkpoints,
            "forced_checkpoint": forced_checkpoint,
            "selection_complete": True,
        }

    if initial_plan.get("selection_complete"):
        if selected_checkpoint is not None:
            selected_checkpoint = Path(selected_checkpoint)
            selected_entry = dict(initial_plan.get("selected_entry") or {})
            checkpoint = initial_plan.get("selected_checkpoint_data")
            if not isinstance(checkpoint, dict):
                checkpoint = load_checkpoint_file(str(selected_checkpoint), "cpu")
            model_state = checkpoint.get("model_state_dict")
            if not isinstance(model_state, dict):
                raise RuntimeError(
                    f"Selected RL startup checkpoint has no model_state_dict: {selected_checkpoint}"
                )
            selected_entry.update(
                _compute_compatibility(model.state_dict(), model_state)
            )
            selected_entry["optimizer"] = isinstance(
                checkpoint.get("optimizer_state_dict"), dict
            )
            selected_entry["optimizer_present"] = selected_entry["optimizer"]
            selected_entry["_checkpoint"] = checkpoint
            if start_mode == "resume" and (
                not selected_entry["optimizer"]
                or not selected_entry["strict_resume_ok"]
            ):
                raise RuntimeError(
                    "The selected RL resume checkpoint is not strictly compatible "
                    "with the selected architecture and optimizer: "
                    f"{selected_checkpoint}"
                )
            checkpoint_catalog = [selected_entry]
        elif start_mode in {"resume", "transfer"}:
            raise RuntimeError(
                f"RL startup mode {start_mode!r} requires an explicit compatible checkpoint."
            )
        selected_checkpoint_label = initial_plan.get("selected_checkpoint_label")
        if selected_checkpoint is not None and not selected_checkpoint_label:
            selected_checkpoint_label = _path_relative_to_base(selected_checkpoint, models_dir)
        return {
            "start_mode": start_mode,
            "selected_checkpoint": selected_checkpoint,
            "selected_checkpoint_label": selected_checkpoint_label,
            "selected_entry": checkpoint_catalog[0] if checkpoint_catalog else None,
            "new_init_mode": new_init_mode,
            "selection_complete": True,
        }

    raise RuntimeError(
        "RL startup model validation requires a completed checkpoint selection."
    )


def apply_rl_startup_plan(
    startup_plan,
    model,
    optimizer,
    scaler,
    device,
    default_new_checkpoint=None,
    require_compatible_new_init=False,
):
    """Apply selected RL startup plan (load resume/transfer/new-init checkpoint)."""
    start_mode = startup_plan.get("start_mode", "new")
    selected_checkpoint = startup_plan.get("selected_checkpoint")
    selected_checkpoint_label = startup_plan.get("selected_checkpoint_label")
    selected_entry = startup_plan.get("selected_entry") or {}
    new_init_mode = startup_plan.get("new_init_mode", "default")

    selected_compatibility_ratio = selected_entry.get("compatibility_ratio")
    transfer_match_ratio = None
    compatible_init_upgrade = False
    start_iteration = 0
    best_win_rate = 0.0

    if start_mode in {"resume", "transfer"} and selected_checkpoint is None:
        raise RuntimeError(
            f"RL startup mode {start_mode!r} requires an explicit compatible checkpoint."
        )

    if start_mode in {"resume", "transfer"} and selected_checkpoint is not None:
        print(f"\nLoading startup checkpoint: {selected_checkpoint_label}")
        checkpoint = selected_entry.pop("_checkpoint", None)
        if not isinstance(checkpoint, dict):
            checkpoint = load_checkpoint_file(str(selected_checkpoint), device)

        architecture_mismatch = _architecture_mismatch(model, checkpoint)
        if architecture_mismatch:
            raise ValueError(
                "RL resume/transfer cannot cross model architectures "
                f"({architecture_mismatch}). Select a checkpoint with the same "
                "architecture or start a fresh run from that architecture's IL model."
            )

        if start_mode == "resume":
            optimizer_state = checkpoint.get("optimizer_state_dict")
            if optimizer is not None and isinstance(optimizer_state, dict):
                validate_optimizer_checkpoint(optimizer, optimizer_state)
            try:
                model_state = checkpoint.get("model_state_dict")
                if not isinstance(model_state, dict):
                    raise KeyError("missing model_state_dict")
                model_state = normalize_state_dict_keys(
                    model_state,
                    target_keys=set(model.state_dict()),
                )
                model.load_state_dict(model_state)

                checkpoint_epoch = _safe_int(checkpoint.get("epoch"))
                if checkpoint_epoch is not None:
                    start_iteration = max(0, checkpoint_epoch + 1)

                checkpoint_score_rate = _safe_float(checkpoint.get("score_rate", checkpoint.get("win_rate")))
                if checkpoint_score_rate is not None:
                    best_win_rate = checkpoint_score_rate

                if optimizer is not None:
                    if not isinstance(optimizer_state, dict):
                        raise KeyError("missing optimizer_state_dict for full resume")
                    optimizer.load_state_dict(optimizer_state)

                if scaler is not None and scaler.is_enabled():
                    scaler_state = checkpoint.get("scaler_state_dict")
                    if not isinstance(scaler_state, dict):
                        raise KeyError("missing scaler_state_dict for AMP resume")
                    scaler.load_state_dict(scaler_state)

                print(
                    f"Model/optimizer resume loaded: next_iteration={start_iteration + 1}, "
                    f"best_win_rate={best_win_rate:.2%}"
                )
            except Exception as exc:
                raise RuntimeError(
                    "RL model/optimizer resume failed. Resume is not interchangeable with "
                    "transfer because transfer resets optimizer, schedule and replay "
                    "state; select TRANSFER explicitly if that is intended."
                ) from exc
        else:
            report = transfer_matching_weights(model, checkpoint)
            transfer_match_ratio = report.get("match_ratio")
            _print_transfer_report(report)
            start_iteration = 0
            best_win_rate = 0.0

    if start_mode == "new":
        init_path = None
        if new_init_mode == "select" and selected_checkpoint is not None:
            init_path = Path(selected_checkpoint)
        elif new_init_mode == "default":
            if selected_checkpoint is not None:
                init_path = Path(selected_checkpoint)
            elif default_new_checkpoint is not None:
                init_path = Path(default_new_checkpoint)
        if init_path is not None and init_path.exists():
            print(f"\nInitializing RL from: {init_path}")
            checkpoint = selected_entry.pop("_checkpoint", None)
            if not isinstance(checkpoint, dict):
                checkpoint = load_checkpoint_file(str(init_path), device)
            architecture_mismatch = _architecture_mismatch(model, checkpoint)
            if architecture_mismatch:
                raise ValueError(
                    "RL initialization cannot cross model architectures "
                    f"({architecture_mismatch}). Select an IL checkpoint matching "
                    "the active architecture."
                )
            model_state = checkpoint.get("model_state_dict")
            try:
                if not isinstance(model_state, dict):
                    raise KeyError("missing model_state_dict")
                model_state = normalize_state_dict_keys(
                    model_state,
                    target_keys=set(model.state_dict()),
                )
                model.load_state_dict(model_state)
                print("Loaded initialization checkpoint (strict).")
            except Exception as exc:
                try:
                    missing = _load_with_allowed_missing_prefixes(
                        model,
                        checkpoint,
                        ("search_q_fc.",),
                    )
                except Exception as upgrade_exc:
                    if require_compatible_new_init:
                        raise RuntimeError(
                            "Controlled IL initialization failed. The checkpoint may "
                            "omit only the optional search_q_fc head."
                        ) from upgrade_exc
                    print(f"Strict init load failed ({exc}). Trying transfer.")
                    report = transfer_matching_weights(model, checkpoint)
                    transfer_match_ratio = report.get("match_ratio")
                    _print_transfer_report(report)
                else:
                    compatible_init_upgrade = True
                    print(
                        "Loaded initialization checkpoint with compatible optional-head "
                        f"upgrade: initialized {', '.join(missing)} from the model seed."
                    )
        else:
            if require_compatible_new_init:
                raise FileNotFoundError(
                    f"Controlled IL initialization checkpoint is missing: {init_path}"
                )
            print("No IL init checkpoint found. Starting RL from random weights.")

    return {
        "start_mode": start_mode,
        "selected_checkpoint": selected_checkpoint,
        "selected_checkpoint_label": selected_checkpoint_label,
        "start_iteration": start_iteration,
        "best_win_rate": best_win_rate,
        "selected_compatibility_ratio": selected_compatibility_ratio,
        "transfer_match_ratio": transfer_match_ratio,
        "compatible_init_upgrade": compatible_init_upgrade,
        "new_init_mode": new_init_mode,
    }
