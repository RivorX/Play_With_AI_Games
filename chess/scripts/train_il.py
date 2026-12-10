"""
Imitation Learning Training Script - v4.5
🆕 v4.5: CRITICAL FIXES - Per-Game Split + Promotions + Better Sampling
🆕 v4.5: CHESS METADATA - Castling, En Passant, Halfmove, Fullmove (16 planes)
🆕 v4.3: WDL VALUE HEAD + TEMPORAL DISCOUNTING
🆕 v4.2: POV + Dynamic Sliding Window
- 🎯 POV: All boards from current player's perspective (flip for black)
- 🔄 Sliding Window: Dynamic history assembly at load time using mmap
- 🎮 GameID tracking: Efficient history reconstruction across positions
- 📊 Chess Metadata: 4 extra planes (castling, en passant, halfmove, fullmove)
- ⚡ WDL: Win/Draw/Loss classification (stronger signal than MSE)
- ⚡ TEMPORAL DISCOUNTING: DISABLED (WDL-only mode, clean ±1.0 targets)
- 🔒 Per-Game Split: Train/Val separated by games (no history leakage)
- 🎲 Per-Game Stride Offset: Per-game offset for unbiased sampling
- 👑 Promotions: Promotion-aware action space (see ACTION_SIZE)
"""

import argparse
from contextlib import ExitStack
import torch
import torch.optim as optim
import torch._dynamo
import sys
import time
import math
import shutil
import threading
import logging
import csv
import json
import os
import subprocess
from pathlib import Path
import numpy as np
import gc

# Add src to path
script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir.parent))

from src.model import (
    MODEL_REGISTRY,
    create_model,
    load_model,
    save_checkpoint,
)
from src.models.data import create_dataloaders, process_pgn_files, get_input_encoder
from src.models.data.se_cnn_v9.helpers import ACTION_SIZE
from src.config import default_config_path, load_project_config
from src.models.catalog import load_checkpoint_metadata
from src.models.checkpoints import restore_rng_state

# Import training modules
from src.common.logger import TrainingLogger
from src.common.torch_cache import configure_torch_compile_cache
from src.training.il.trainer import (
    IL_STABILITY_MAX_LOSS,
    ILTrainingStabilityError,
    evaluate_il,
    _supports_training_aux,
    train_epoch_il,
)
from src.training.il.startup import (
    ask_il_architecture,
    plan_il_startup,
    apply_il_startup_plan,
    ask_resume_additional_epochs,
    ask_il_hyperparam_source,
    ask_il_start_mode,
    has_il_checkpoints,
    resolve_il_normuon_axis,
)
from src.training.il.auto_tune import (
    compile_il_joint_objectives,
    get_il_cuda_memory_budget,
    il_cuda_allocator_limit,
    resolve_il_hyperparameters,
    validate_joint_il_compile_path,
)
from src.training.il.elo_async import ILEloCoordinator
from src.training.il.checkpointing import (
    build_runtime_state,
    should_update_best_monitor_checkpoint,
)
from src.training.il.optimizer import build_il_optimizer_param_groups
from src.training.il.scheduler import (
    WarmupStableDecayScheduler,
    build_wsd_phase_plan,
    normalize_il_scheduler_name,
)
from src.training.optimizers import (
    build_chess_optimizer,
    is_muon_optimizer,
    normalize_optimizer_name,
    validate_optimizer_checkpoint,
)
from src.common.runtime import (
    build_model_file_tag,
    build_model_architecture_metadata,
    architecture_scoped_directory,
    legacy_architecture_scoped_file,
    model_alias_file,
    cleanup_interrupted_log_csv,
    versioned_checkpoint_paths,
)
from src.evaluation.elo_runner import (
    apply_checkpoint_elo_seed,
    build_final_mcts_elo_configs,
    build_il_final_elo_configs,
    build_il_periodic_elo_config,
    elo_inconclusive_lines,
    elo_rating_method_line,
    persist_estimated_elo,
    run_elo_check,
)
from src.models.view import (
    print_active_model_summary,
    print_status_table,
    print_multi_column_table,
)


_LAST_RUN_LOG_CSV = None
_LAST_RUN_LOG_PNG = None


def _prepare_windows_msvc_environment():
    """Load the Visual Studio x64 compiler environment into this process."""
    if os.name != "nt":
        return

    # PyTorch's compiler probe decodes MSVC output using the active Windows
    # code page. Request English diagnostics to keep the output ASCII-safe.
    os.environ["VSLANG"] = "1033"

    if (
        shutil.which("cl.exe")
        and os.environ.get("VCToolsInstallDir")
        and os.environ.get("INCLUDE")
        and os.environ.get("LIB")
    ):
        return

    installer_candidates = []
    for variable in ("ProgramFiles(x86)", "ProgramFiles"):
        program_files = os.environ.get(variable)
        if program_files:
            installer_candidates.append(
                Path(program_files) / "Microsoft Visual Studio" / "Installer" / "vswhere.exe"
            )
    vswhere = next((path for path in installer_candidates if path.is_file()), None)
    if vswhere is None:
        if (
            shutil.which("cl.exe")
            and os.environ.get("INCLUDE")
            and os.environ.get("LIB")
        ):
            return
        raise RuntimeError(
            "--require-compile needs Microsoft C++ Build Tools. Install Visual Studio "
            "Build Tools with the Desktop development with C++ workload and the "
            "English (United States) language pack, then rerun IL."
        )

    discovery = subprocess.run(
        [
            str(vswhere),
            "-latest",
            "-products",
            "*",
            "-requires",
            "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
            "-property",
            "installationPath",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    installation_path = next(
        (line.strip() for line in discovery.stdout.splitlines() if line.strip()),
        None,
    )
    if discovery.returncode != 0 or installation_path is None:
        raise RuntimeError(
            "--require-compile could not locate Visual Studio C++ Build Tools. "
            "Install the Desktop development with C++ workload and the English "
            "(United States) language pack, then rerun IL."
        )

    devcmd = Path(installation_path) / "Common7" / "Tools" / "VsDevCmd.bat"
    if not devcmd.is_file():
        raise RuntimeError(
            f"Visual Studio developer setup script is missing: {devcmd}. "
            "Repair the Visual Studio C++ Build Tools installation."
        )

    command_shell = os.environ.get("COMSPEC", "cmd.exe")
    command = (
        f'"{command_shell}" /u /d /s /c '
        f'"call "{devcmd}" -no_logo -arch=x64 -host_arch=x64 >nul && set"'
    )
    environment_result = subprocess.run(
        command,
        capture_output=True,
        encoding="utf-16-le",
        errors="replace",
        check=False,
    )
    if environment_result.returncode != 0:
        raise RuntimeError(
            "Visual Studio could not initialize its x64 C++ compiler environment. "
            "Open an x64 Native Tools Command Prompt and rerun IL to inspect the setup."
        )

    for line in environment_result.stdout.splitlines():
        key, separator, value = line.partition("=")
        if separator and key:
            os.environ[key] = value
    os.environ["VSLANG"] = "1033"

    if not shutil.which("cl.exe") or not os.environ.get("INCLUDE") or not os.environ.get("LIB"):
        raise RuntimeError(
            "Visual Studio setup completed without exposing the x64 C++ compiler. "
            "Repair the Visual Studio C++ Build Tools installation."
        )


def _build_il_optimizer_param_groups(
    named_params,
    base_lr,
    value_head_lr_factor,
    *,
    no_decay_bias_norm=False,
):
    return build_il_optimizer_param_groups(
        named_params,
        base_lr,
        value_head_lr_factor,
        no_decay_bias_norm=no_decay_bias_norm,
    )

def _il_optimizer_no_decay_bias_norm(model, startup_plan, config):
    """Use and persist the selected v10 checkpoint's optimizer policy."""
    architecture_id = str(
        getattr(model, 'architecture_id', '')
        or (getattr(model, 'model_spec', {}) or {}).get('architecture_id', '')
    )
    if architecture_id != 'nested_cnn_v10':
        return False

    setting = 'optimizer_no_decay_bias_norm'
    enabled = bool(
        getattr(model, 'model_config', {}).get(setting, False)
    )
    if startup_plan.get('start_mode') == 'resume':
        selected_entry = startup_plan.get('selected_entry') or {}
        enabled = bool(selected_entry.get(setting, False))

    # The checkpoint catalog supplies this value from the source model_spec.
    # Carry it onto the live config and model before save_checkpoint reads the
    # model_spec, so resuming a legacy v10 checkpoint cannot silently relabel
    # legacy optimizer moments with the new grouping policy.
    getattr(model, 'model_config', {})[setting] = enabled
    config.setdefault('model', {})[setting] = enabled
    model_spec = getattr(model, 'model_spec', None)
    if isinstance(model_spec, dict):
        model_spec.setdefault('model_kwargs', {})[setting] = enabled
    return enabled


def _is_fatal_cuda_error(exc):
    text = f"{type(exc).__name__}: {exc}".lower()
    return (
        "cuda error: unknown error" in text
        or "cuda error: device-side assert" in text
        or "cuda error: an illegal memory access" in text
        or "cuda error: unspecified launch failure" in text
        or "cudnn_status_not_initialized" in text
    )


def _pct(part, total):
    total = float(total or 0.0)
    if total <= 0.0:
        return 0.0
    return 100.0 * float(part or 0.0) / total


def _format_duration(seconds):
    seconds = float(seconds or 0.0)
    if seconds >= 60.0:
        minutes = int(seconds // 60)
        return f"{minutes}m {seconds - minutes * 60:04.1f}s"
    return f"{seconds:.2f}s"


def _format_target_positions(value):
    if isinstance(value, str) and value.strip().lower() in {"max", "all"}:
        return "max"
    try:
        value = int(value)
    except (TypeError, ValueError):
        return "max"
    if value <= 0:
        return "max"
    if value % 1_000_000 == 0:
        return f"{value // 1_000_000}M"
    return f"{value / 1_000_000:.2f}M"


def _format_plot_million_positions(value):
    try:
        value = int(value)
    except (TypeError, ValueError):
        return "n/a"
    if value <= 0:
        return "0M"
    millions = value / 1_000_000.0
    if millions >= 10.0:
        return f"{millions:.0f}M"
    if millions >= 1.0:
        return f"{millions:.1f}M"
    return f"{value / 1000.0:.0f}k"


def _format_il_plan_count(value):
    """Format exact position counts without rounding away fractional millions."""
    try:
        count = max(0, int(value))
    except (TypeError, ValueError, OverflowError):
        return "n/a"
    whole_millions, remainder = divmod(count, 1_000_000)
    if remainder:
        fractional = f"{remainder:06d}".rstrip("0")
        return f"{whole_millions}.{fractional}M"
    if whole_millions:
        return f"{whole_millions}M"
    return f"{count:,}"


def _format_il_data_volume_plan(config, total_epochs, *, resume_entry=None):
    """Build a truthful pre-load plan from the shared curation budget resolver."""
    from src.models.data.il_dataset.curation import (
        open_curated_dataset,
        resolve_curated_pool_plan,
    )

    total_epochs = max(1, int(total_epochs))
    resume_entry = resume_entry if isinstance(resume_entry, dict) else {}
    data_cfg = config.get("data", {}) or {}
    il_dataset_cfg = data_cfg.get("il_dataset", {}) or {}
    checkpoint_dataset_id = resume_entry.get("il_dataset_id")
    configured_dataset_id = il_dataset_cfg.get("dataset_id")
    pinned_dataset_id = checkpoint_dataset_id or configured_dataset_id
    completed_epochs = 0
    try:
        completed_epochs = max(0, int(resume_entry.get("epoch", -1)) + 1)
    except (TypeError, ValueError, OverflowError):
        pass
    remaining_epochs = max(0, total_epochs - completed_epochs) if resume_entry else total_epochs
    saved_epoch_size = resume_entry.get("adaptive_epoch_size")
    epoch_positions = _safe_int(
        saved_epoch_size or il_dataset_cfg.get("epoch_positions"),
        default=17_000_000,
    )

    # Legacy resumes can pin their epoch budget even when they predate dataset
    # IDs. Match that setting in the preview and in the loader configuration.
    plan_config = config
    if resume_entry and saved_epoch_size is not None:
        plan_config = dict(config)
        plan_config["data"] = dict(data_cfg)
        plan_config["data"]["il_dataset"] = dict(il_dataset_cfg)
        plan_config["data"]["il_dataset"]["epoch_positions"] = epoch_positions

    if pinned_dataset_id:
        rows = [
            (
                "Data continuity",
                "checkpoint dataset pinned" if checkpoint_dataset_id else "configured immutable dataset pinned",
            ),
            ("Pinned dataset ID", str(pinned_dataset_id)),
            ("Run horizon", f"{total_epochs:,} total epochs"),
            (
                "Train samples / epoch",
                f"{_format_il_plan_count(epoch_positions)} target; loader may align to full batches",
            ),
        ]
        if not checkpoint_dataset_id:
            rows.append((
                "Validation target/cap",
                f"{_format_il_plan_count(_safe_int(il_dataset_cfg.get('validation_positions'), 200_000))}; "
                "actual count comes from the pinned manifest",
            ))
        actual_train = actual_validation = None
        try:
            # This reads the existing manifest and validates paths only; it
            # does not map or scan the candidate arrays.
            pinned = open_curated_dataset(str(pinned_dataset_id), config)
            pinned_stats = pinned.get("stats", {}) or {}
            actual_train = (pinned_stats.get("train_pool", {}) or {}).get("pool_rows")
            actual_validation = (pinned_stats.get("validation_pool", {}) or {}).get("pool_rows")
        except (OSError, ValueError, KeyError, TypeError):
            pass
        if actual_train is not None and actual_validation is not None:
            actual_train = int(actual_train)
            actual_validation = int(actual_validation)
            rows.append((
                "Pinned actual unique pool",
                f"train={_format_il_plan_count(actual_train)} + "
                f"validation={_format_il_plan_count(actual_validation)} = "
                f"{_format_il_plan_count(actual_train + actual_validation)}",
            ))
        else:
            rows.append((
                "Pinned pool counts",
                "manifest counts unavailable before load; actual counts follow after loader setup",
            ))
        if saved_epoch_size is not None:
            rows.append((
                "Checkpoint train samples / epoch",
                f"{_format_il_plan_count(saved_epoch_size)} actual sampler rows",
            ))
        rows.append((
            "Expected train draws",
            f"{_format_il_plan_count(epoch_positions * remaining_epochs)} "
            f"over {remaining_epochs} remaining epoch(s)",
        ))
        if resume_entry:
            rows.append((
                "Resume extension",
                "reuses the pinned pool; extra epochs increase exposure, not pool size",
            ))
        return rows

    plan = resolve_curated_pool_plan(plan_config, total_epochs)
    epoch_positions = int(plan["epoch_positions"])
    validation_target = int(plan["validation_positions"])
    train_pool_target = int(plan["candidate_pool_target"])
    total_unique_target = train_pool_target + validation_target
    pool_factor = float(plan["pool_factor"])
    mean_exposure = plan.get("target_mean_exposure")
    exposure_label = (
        f"target mean exposure {float(mean_exposure):g}×"
        if mean_exposure is not None
        else "configured fixed pool budget"
    )
    continuity = (
        "legacy checkpoint has no dataset ID; new pool and sampler history start fresh"
        if resume_entry
        else "new curated pool planned from the current configuration"
    )
    rows = [
        ("Data continuity", continuity),
        ("Run horizon", f"{total_epochs:,} total epochs"),
        (
            "Nominal train samples / epoch",
            f"{_format_il_plan_count(epoch_positions)}; loader may align to full batches",
        ),
        (
            "Fixed validation target/cap",
            f"{_format_il_plan_count(validation_target)}; one held-out pool, actual may be lower",
        ),
        (
            "Train candidate-pool target",
            f"up to {_format_il_plan_count(train_pool_target)} "
            f"({pool_factor:g}× epoch target; {exposure_label})",
        ),
        (
            "Total unique target",
            f"up to {_format_il_plan_count(total_unique_target)} "
            "(train candidates + validation cap; actual may be lower)",
        ),
    ]
    draws_label = "Upcoming draws on new pool" if resume_entry else "Nominal train sample draws"
    rows.append((
        draws_label,
        f"{_format_il_plan_count(epoch_positions * remaining_epochs)} "
        f"over {remaining_epochs} epoch(s); repeated exposures included",
    ))
    return rows


def _checkpoint_resume_tag(checkpoint_path, model=None, checkpoint_root=None):
    if checkpoint_path is None:
        return None
    try:
        checkpoint_path = Path(checkpoint_path)
        stem = checkpoint_path.stem
    except TypeError:
        return None
    normalized_stem = stem.casefold()
    if normalized_stem in {
        "best_model_il",
        "best_model",
        "model",
        "best_model_v10_il",
        "best_model_v10_il_swa",
    } or normalized_stem.startswith(("best_model_il_", "best_model_il_swa_")):
        return None

    model_spec = getattr(model, "model_spec", None)
    model_kwargs = model_spec.get("model_kwargs", {}) if isinstance(model_spec, dict) else {}
    canonical_tag = str(model_kwargs.get("version", "")).strip()
    if canonical_tag.casefold() in {"latest", "best"}:
        canonical_tag = ""
    architecture_id = str(
        model_spec.get("architecture_id", "") if isinstance(model_spec, dict) else ""
    ).strip()
    if not canonical_tag and architecture_id.startswith("nested_cnn_"):
        canonical_tag = architecture_id.removeprefix("nested_cnn_")
    if not canonical_tag and checkpoint_root is not None:
        root_name = Path(checkpoint_root).name
        if root_name.startswith("nested_cnn_"):
            canonical_tag = root_name.removeprefix("nested_cnn_")

    # Checkpoints can be selected from a version folder, directly from the
    # architecture folder, or from the old accidental latest/latest layout.
    # Only the first case carries a run tag in its parent directory.
    if normalized_stem in {"latest", "best"}:
        if checkpoint_root is not None:
            root = Path(checkpoint_root).resolve()
            parent = checkpoint_path.parent.resolve()
            if parent == root or (
                parent.name.casefold() in {"latest", "best"}
                and parent.parent == root
            ):
                return canonical_tag or None
        parent_tag = checkpoint_path.parent.name
        if parent_tag.casefold() in {"latest", "best"}:
            outer_tag = checkpoint_path.parent.parent.name
            if not canonical_tag and outer_tag.startswith("nested_cnn_"):
                canonical_tag = outer_tag.removeprefix("nested_cnn_")
            if (
                outer_tag.casefold() not in {"latest", "best"}
                and outer_tag.casefold() != architecture_id.casefold()
                and not outer_tag.startswith("nested_cnn_")
            ):
                return outer_tag or (canonical_tag or None)
            return canonical_tag or None
        if not canonical_tag and parent_tag.startswith("nested_cnn_"):
            canonical_tag = parent_tag.removeprefix("nested_cnn_")
        if parent_tag == architecture_id or parent_tag.startswith("nested_cnn_"):
            return canonical_tag or None
        return parent_tag or (canonical_tag or None)

    for suffix in ("_latest_swa", "_best_swa", "_latest", "_best", "_swa"):
        if normalized_stem.endswith(suffix):
            stem = stem[: -len(suffix)]
            normalized_stem = stem.casefold()
            break
    if normalized_stem in {"latest", "best"}:
        return canonical_tag or None
    if stem.casefold() in {"best_model_v10_il", "best_model_v10_il_swa"}:
        return None
    return stem or None


def _normalize_reserved_il_version(config):
    """Replace reserved checkpoint aliases used as versions with the profile version."""
    model_config = config.setdefault("model", {})
    current_tag = build_model_file_tag(config)
    if current_tag.casefold() not in {"latest", "best"}:
        return model_config.get("version", "v?.?"), current_tag

    architecture_id = str(model_config.get("architecture_id", "se_cnn_v9"))
    model_class = MODEL_REGISTRY.get(architecture_id)
    profile_version = getattr(model_class, "REQUIRED_VERSION", None)
    if not profile_version:
        profile_config = load_project_config(architecture_id=architecture_id)
        profile_version = (profile_config.get("model", {}) or {}).get("version")
    profile_version = str(profile_version or "").strip()
    canonical_tag = build_model_file_tag({"model": {"version": profile_version}})
    if not profile_version or canonical_tag.casefold() in {"latest", "best"}:
        raise ValueError(
            f"Cannot use reserved model.version={current_tag!r}: architecture "
            f"{architecture_id!r} has no canonical profile version."
        )
    model_config["version"] = profile_version
    return profile_version, canonical_tag


def _build_il_run_summary(config, *, model_version=None, start_mode=None, source_label=None,
                          pgn_count=None, train_count=None, val_count=None,
                          train_epoch_count=None, total_epoch_count=None,
                          total_pool_count=None, batch_size=None,
                          soft_train=None, soft_val=None, source_count=None,
                          raw_count=None, positions_per_game_count=None,
                          dedup_count=None):
    data_cfg = config.get('data', {}) or {}
    model_cfg = config.get('model', {}) or {}
    il_cfg = config.get('imitation_learning', {}) or {}
    il_dataset_cfg = (
        data_cfg.get('il_dataset') or data_cfg.get('v10_dataset') or {}
    )
    sampling_cfg = {
        **(data_cfg.get('sampling', {}) or {}),
        **(il_dataset_cfg.get('sampling', {}) or {}),
    }

    def _clean(value):
        if value is None:
            return None
        try:
            if isinstance(value, (np.floating, float)):
                value = float(value)
                return None if value != value else value
            if isinstance(value, (np.integer, int)):
                return int(value)
        except TypeError:
            pass
        return value

    summary = {
        'version': model_version or model_cfg.get('version'),
        'start_mode': start_mode,
        'source': source_label,
        'target_positions': il_dataset_cfg.get(
            'epoch_positions', data_cfg.get('target_positions', 'max')
        ),
        'pgn_files': pgn_count,
        'source_count': source_count,
        'raw_positions': raw_count,
        'positions_per_game_positions': positions_per_game_count,
        'sample_dedup_positions': dedup_count,
        'train_positions': train_count,
        'val_positions': val_count,
        'train_epoch_positions': train_epoch_count,
        'total_epoch_positions': total_epoch_count,
        'total_pool_positions': total_pool_count,
        'batch_size': batch_size or il_cfg.get('batch_size'),
        'history_positions': model_cfg.get('history_positions'),
        'il_dataset': {
            'enabled': True,
            'dataset_id': il_dataset_cfg.get('dataset_id'),
            'epoch_positions': il_dataset_cfg.get('epoch_positions'),
            'pool_mode': sampling_cfg.get('pool_mode'),
            'target_mean_exposure': sampling_cfg.get('target_mean_exposure'),
            'pool_factor': il_dataset_cfg.get(
                'pool_factor', sampling_cfg.get('pool_factor')
            ),
            'planned_total_epochs': il_cfg.get('epochs'),
            'validation_fraction': il_dataset_cfg.get('validation_fraction'),
        },
        'positions_per_game': {'enabled': False, 'mode': 'deferred_to_curated_dataset'},
        'sample_dedup': {'enabled': True, 'mode': 'position_and_full_model_input'},
        'soft_targets': {
            'enabled': True,
            'mode': 'cross_game_policy_and_wdl',
            'max_policy_moves': il_dataset_cfg.get('policy_top_k'),
        },
        'train_sampling': {'enabled': True, 'mode': 'adaptive_epoch'},
        'soft_stats': {
            'train': soft_train,
            'val': soft_val,
        },
    }
    return {
        key: _clean(value)
        for key, value in summary.items()
        if value is not None
    }


def _safe_float(value, default=0.0):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(value):
        return float(default)
    return value


def _safe_int(value, default=None):
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return default


def _read_csv_metadata_and_epochs(csv_path):
    try:
        with open(csv_path, 'r', newline='', encoding='utf-8', errors='replace') as f:
            rows = list(csv.reader(f))
    except OSError:
        return {}, []
    metadata = {}
    while rows and rows[0] and str(rows[0][0]).strip().startswith('#'):
        row = rows.pop(0)
        if len(row) >= 2:
            try:
                metadata[str(row[0]).strip()] = json.loads(row[1])
            except (TypeError, ValueError, json.JSONDecodeError):
                pass
    if not rows:
        return metadata, []
    header = rows[0]
    if 'epoch' not in header:
        return metadata, []
    epoch_idx = header.index('epoch')
    epochs = []
    for row in rows[1:]:
        if len(row) <= epoch_idx:
            continue
        epoch = _safe_int(row[epoch_idx])
        if epoch is not None:
            epochs.append(epoch)
    return metadata, epochs


def _find_resume_history_csv(
    logs_dir,
    model_version,
    completed_epoch,
    current_csv_path=None,
    checkpoint_history_csv=None,
):
    if completed_epoch < 1:
        return None
    csv_dir = Path(logs_dir) / "csv"
    if not csv_dir.exists():
        return None
    current_csv_path = Path(current_csv_path).resolve() if current_csv_path else None
    candidates = []
    paths = []
    if checkpoint_history_csv:
        # Checkpoints store only the CSV basename so logs remain relocatable.
        stamped_path = csv_dir / Path(str(checkpoint_history_csv)).name
        if stamped_path.is_file():
            paths.append((stamped_path, 2))
    paths.extend(
        (path, 1) for path in csv_dir.glob(f"IL_{model_version}_*.csv")
    )
    paths.extend(
        (path, 0) for path in csv_dir.glob(f"il_training_{model_version}_*.csv")
    )
    seen_paths = set()
    for path, source_priority in paths:
        try:
            resolved_path = path.resolve()
            if resolved_path in seen_paths:
                continue
            seen_paths.add(resolved_path)
            if current_csv_path and path.resolve() == current_csv_path:
                continue
        except OSError:
            pass
        metadata, epochs = _read_csv_metadata_and_epochs(path)
        if not epochs or max(epochs) < completed_epoch:
            continue
        summary = metadata.get('# run_summary_json') or {}
        summary_version = str(summary.get('version') or '')
        # A checkpoint-stamped CSV is the exact resume lineage even when an
        # earlier run wrote its filename tag (such as "latest") into the run
        # summary. Keep that history when restoring the canonical model tag.
        if source_priority != 2 and summary_version and summary_version != str(model_version):
            continue
        exact_epoch = completed_epoch in set(epochs)
        # Prefer exact checkpoint lineage, then the closest matching run. This
        # avoids selecting a later unrelated run of the same model version.
        try:
            modified = path.stat().st_mtime
        except OSError:
            modified = 0
        candidates.append((source_priority, exact_epoch, -max(epochs), modified, path))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]), reverse=True)
    return candidates[0][4]


def _format_resume_data_line(label, summary):
    if not summary:
        return f"{label}: data n/a"
    soft_stats = summary.get('soft_stats', {}) or {}
    train_soft = soft_stats.get('train') or {}
    avg_occ = train_soft.get('policy_occ_avg')
    target = summary.get('target_positions', 'n/a')
    pgn_files = summary.get('pgn_files', 'n/a')
    train_positions = summary.get('train_positions', 'n/a')
    val_positions = summary.get('val_positions', 'n/a')
    soft_cfg = summary.get('soft_targets', {}) or {}
    soft_mode = soft_cfg.get('mode', 'off' if not soft_cfg.get('enabled') else 'on')
    try:
        avg_occ_text = f"{float(avg_occ):.2f}"
    except (TypeError, ValueError):
        avg_occ_text = "n/a"
    return (
        f"{label}: PGN={pgn_files}, target={_format_target_positions(target)}, "
        f"train/val={train_positions}/{val_positions}, soft={soft_mode}, avg_occ={avg_occ_text}"
    )


def _il_monitor_loss(val_losses, il_cfg):
    """Return checkpoint/early-stop monitor loss and a short label."""
    mode = str(il_cfg.get('early_stop_monitor', 'total') or 'total').strip().lower()
    if mode not in {'value_aware', 'value-aware', 'value'}:
        return _safe_float(val_losses.get('total'), default=float('inf')), "val_loss"

    value_weight = max(0.0, _safe_float(il_cfg.get('early_stop_value_loss_weight', 1.25), default=1.25))
    mlh_weight = max(0.0, _safe_float(il_cfg.get('early_stop_moves_left_loss_weight', 0.03), default=0.03))
    policy = _safe_float(val_losses.get('policy'), default=0.0)
    value = _safe_float(val_losses.get('value'), default=0.0)
    moves_left = _safe_float(val_losses.get('moves_left'), default=0.0)
    monitor = policy + value_weight * value + mlh_weight * moves_left
    label = f"value_aware(policy + {value_weight:g}*value + {mlh_weight:g}*mlh)"
    return monitor, label


def _resolve_lr_plateau_patience(raw_value, max_patience):
    max_patience = max(1, int(max_patience))
    if raw_value is None or str(raw_value).strip().lower() in {"", "auto"}:
        upper = max(1, max_patience - 1)
        return max(1, min(upper, int(math.ceil(max_patience * 0.6))))
    return max(1, int(raw_value))


def _resolve_wsd_plateau_patience(raw_value, max_patience):
    if str(raw_value).strip().lower() in {"0", "off", "disabled"}:
        return 0
    return _resolve_lr_plateau_patience(raw_value, max_patience)


def _format_il_epoch_profile(
    epoch_num,
    phase_key,
    train_profile,
    train_time,
    eval_time,
    other_time,
    epoch_total_time,
    train_samples,
    val_samples,
):
    epoch_total_time = max(0.0, float(epoch_total_time or 0.0))
    train_time = max(0.0, float(train_time or 0.0))
    eval_time = max(0.0, float(eval_time or 0.0))
    other_time = max(0.0, float(other_time or 0.0))
    train_profile = train_profile or {}
    train_total = max(0.0, float(train_profile.get('total', train_time) or train_time))
    batches = int(train_profile.get('batches', 0) or 0)

    lines = [
        f"[IL PROFILE] Epoch {epoch_num} [{phase_key}]",
        (
            f"  total={_format_duration(epoch_total_time)} | "
            f"train={_format_duration(train_total)} ({_pct(train_total, epoch_total_time):.1f}%) | "
            f"eval={_format_duration(eval_time)} ({_pct(eval_time, epoch_total_time):.1f}%) | "
            f"other={_format_duration(other_time)} ({_pct(other_time, epoch_total_time):.1f}%)"
        ),
    ]

    if train_samples and train_total > 0.0:
        lines.append(f"  train throughput: {train_samples / train_total:,.0f} pos/s")
    if val_samples and eval_time > 0.0:
        lines.append(f"  eval throughput:  {val_samples / eval_time:,.0f} pos/s")

    header = f"  {'stage':<18} {'time':>10} {'epoch%':>8} {'train%':>8} {'ms/batch':>10}"
    lines.append(header)
    lines.append(f"  {'-' * 18} {'-' * 10} {'-' * 8} {'-' * 8} {'-' * 10}")

    def add_row(label, seconds, train_part=True):
        seconds = max(0.0, float(seconds or 0.0))
        train_pct = f"{_pct(seconds, train_total):7.1f}%" if train_part and train_total > 0.0 else "       -"
        ms_batch = f"{(seconds * 1000.0 / batches):9.1f}" if train_part and batches > 0 else "        -"
        lines.append(
            f"  {label:<18} {_format_duration(seconds):>10} "
            f"{_pct(seconds, epoch_total_time):7.1f}% {train_pct} {ms_batch}"
        )

    if train_profile:
        add_row("data loading", train_profile.get('data', 0.0))
        add_row("forward", train_profile.get('forward', 0.0))
        add_row("backward", train_profile.get('backward', 0.0))
        add_row("optimizer", train_profile.get('optim', 0.0))
        add_row("train metrics", train_profile.get('metrics', 0.0))
    else:
        add_row("train total", train_time)

    add_row("validation", eval_time, train_part=False)
    add_row("other/log/save", other_time, train_part=False)
    return lines


def _emit_il_profile(lines, debug_log_file=None, print_to_console=False):
    if print_to_console:
        for line in lines:
            print(line)
    if debug_log_file is not None:
        with open(debug_log_file, 'a', encoding='utf-8') as f:
            f.write("\n".join(lines) + "\n")


def _run_il_final_elo(
    model,
    config,
    device,
    elo_config,
    logger,
    epoch_num,
    model_label,
    marker_label,
    interrupted=False,
    checkpoint_path=None,
):
    """Run a blocking final IL Elo check; Ctrl+C cancels only this check."""
    if not isinstance(elo_config, dict):
        return {"skipped": True}

    timing_label = "after Ctrl+C" if interrupted else "at training end"
    print(f"\nFinal IL Elo check {timing_label} ({model_label}). Press Ctrl+C to cancel this check.")
    elo_config = dict(elo_config or {})
    apply_checkpoint_elo_seed(
        elo_config,
        checkpoint_path,
        use_mcts=bool(elo_config.get("use_mcts", False)),
        simulations=int(elo_config.get("mcts_simulations", 0) or 0),
    )
    stop_event = threading.Event()
    was_training = bool(getattr(model, "training", False))
    try:
        model.eval()
        elo_result = run_elo_check(
            model,
            config,
            device,
            elo_config,
            stop_event=stop_event,
        )
    except KeyboardInterrupt:
        stop_event.set()
        print("\nCtrl+C detected. Final IL Elo check cancelled.")
        return {"cancelled": True}
    finally:
        if was_training:
            model.train()

    if elo_result.get("cancelled"):
        print("Final IL Elo check cancelled.")
        return elo_result

    estimated_elo = elo_result.get("estimated_elo")
    if estimated_elo is not None:
        use_mcts = bool(elo_config.get("use_mcts", False))
        simulations = int(elo_config.get("mcts_simulations", 0) or 0)
        mode_key = "mcts" if use_mcts else "nn"
        logger.record_il_mode_elo(
            epoch_num,
            estimated_elo,
            mode=mode_key,
            simulations=simulations,
            label=marker_label,
            update_csv=True,
            std_error=elo_result.get("elo_std_error"),
            ci95=elo_result.get("elo_ci95"),
        )
        mode_label = f"MCTS {simulations} sims" if use_mcts else "raw NN"
        print(f"Final IL Estimated Elo ({model_label}, {mode_label}): {int(round(float(estimated_elo)))}")
        method_line = elo_rating_method_line(elo_result)
        if method_line:
            print(method_line)
        if elo_result.get("local_rating_level") is not None:
            print(
                f"  local calibration: SF {elo_result['local_rating_level']} "
                f"({int(elo_result.get('local_rating_games', 0) or 0)} games nearest 50%)"
            )
        rating_bracket = elo_result.get("rating_bracket")
        if elo_result.get("rating_bracketed") and isinstance(rating_bracket, list):
            print(f"  rating bracket: SF {rating_bracket[0]}-{rating_bracket[1]} (crosses 50% score)")
        elif elo_result.get("rating_censored"):
            bound = elo_result.get("elo_lower_bound", elo_result.get("elo_upper_bound"))
            relation = ">" if elo_result.get("elo_lower_bound") is not None else "<"
            print(f"  warning: rating is range-censored ({relation}{bound}); no 50% Stockfish bracket")
        if elo_result.get("elo_std_error") is not None:
            ci = elo_result.get("elo_ci95")
            ci_str = f", approx. 95% CI {ci[0]}-{ci[1]}" if isinstance(ci, list) and len(ci) == 2 else ""
            ladder = "adaptive" if elo_result.get("adaptive") else "fixed"
            print(f"  uncertainty: ±{elo_result['elo_std_error']} Elo SE{ci_str} ({ladder} ladder)")
        for lvl, res in sorted(elo_result.get("results", {}).items()):
            score_str = f"W{res['wins']}/D{res['draws']}/L{res['losses']}"
            games = int(res.get("games", res["wins"] + res["draws"] + res["losses"]) or 0)
            print(f"  vs SF {lvl}: {score_str} (score: {res['score']:.0%}, n={games})")
        print(f"  time {elo_result['total_time']:.1f}s ({elo_result['total_games']} games)")
        if checkpoint_path is not None:
            persist_estimated_elo(
                checkpoint_path,
                estimated_elo,
                levels=list(elo_result.get("levels_requested", []) or []),
                games_per_level=int(elo_config.get("games_per_level", 0) or 0),
                use_mcts=use_mcts,
                simulations=simulations,
                sf_time=float(elo_config.get("stockfish_time_limit", 0.0) or 0.0),
                source="il_final_elo",
                elo_result=elo_result,
                print_prefix="Final IL Elo metadata: ",
                announce_success=False,
            )
    elif elo_result.get("error"):
        print(f"Final IL Elo check failed: {elo_result.get('error')}")
        for line in elo_inconclusive_lines(elo_result):
            print(line)
    elif not elo_result.get("skipped"):
        print("Final IL Elo check: no official point rating")
        for line in elo_inconclusive_lines(elo_result):
            print(line)

    return elo_result


def _cleanup_cuda_after_eval(device):
    if device.type == 'cuda' and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def _load_il_model_for_final_elo(checkpoint_path, config, device, fallback_model=None):
    """Load a checkpoint for final Elo, falling back to the live model if needed."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        if fallback_model is not None:
            print(f"Final IL Elo: checkpoint missing ({checkpoint_path.name}); using current in-memory model.")
            return fallback_model, "current model"
        print(f"Final IL Elo skipped: checkpoint missing ({checkpoint_path})")
        return None, None
    try:
        model = load_model(str(checkpoint_path), config, device, strict=True)
        model.eval()
        return model, checkpoint_path.name
    except Exception as exc:
        if fallback_model is not None:
            print(
                f"Final IL Elo: failed to load {checkpoint_path.name} ({exc}); "
                "using current in-memory model."
            )
            return fallback_model, "current model"
        print(f"Final IL Elo skipped: failed to load {checkpoint_path.name} ({exc})")
        return None, None


def _main_impl(argv=None, runtime_context=None):
    parser = argparse.ArgumentParser(description="Train a chess model with imitation learning.")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="YAML override merged over the standard project configuration.",
    )
    parser.add_argument(
        "--architecture",
        choices=tuple(sorted(MODEL_REGISTRY)),
        default=None,
        help="Select a versioned model profile for a new IL run.",
    )
    parser.add_argument(
        "--require-compile",
        action="store_true",
        help="Require a working torch.compile backend for the entire IL run.",
    )
    args = parser.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass

    # Load config
    config_path = Path(args.config).resolve() if args.config is not None else default_config_path()

    if args.architecture is None:
        # Resolve the configured profile first so the menu can mark it as the
        # default. This only reads YAML; model and dataset setup happen later.
        configured_config = load_project_config(config_path=config_path)
        configured_architecture = str(
            configured_config.get("model", {}).get("architecture_id", "se_cnn_v9")
        )
        available_profiles = {}
        for architecture_id in sorted(MODEL_REGISTRY):
            profile_path = config_path.parent / "models" / f"{architecture_id}.yaml"
            # Standard profiles live beside default.yaml. An explicit --config
            # can live elsewhere, so also check the repository profile directory.
            if not profile_path.is_file():
                profile_path = (
                    Path(__file__).resolve().parents[1]
                    / "config"
                    / "models"
                    / f"{architecture_id}.yaml"
                )
            if not profile_path.is_file():
                continue
            profile_config = load_project_config(
                architecture_id=architecture_id,
                config_path=config_path,
            )
            if profile_config.get("model", {}).get("architecture_id") != architecture_id:
                continue
            version = profile_config.get("model", {}).get("version")
            label = f"{version} ({architecture_id})" if version else architecture_id
            available_profiles[architecture_id] = label

        menu_default_architecture = configured_architecture
        configured_optimizer = normalize_optimizer_name(
            configured_config.get("imitation_learning", {}).get("optimizer", "adamw")
        )
        if is_muon_optimizer(configured_optimizer) and "nested_cnn_v10" in available_profiles:
            menu_default_architecture = "nested_cnn_v10"
        selected_architecture = ask_il_architecture(
            available_profiles,
            default_architecture=menu_default_architecture,
        )
        config = (
            configured_config
            if selected_architecture == configured_architecture
            else load_project_config(
                architecture_id=selected_architecture,
                config_path=config_path,
            )
        )
    else:
        selected_architecture = args.architecture
        config = load_project_config(
            architecture_id=selected_architecture,
            config_path=config_path,
        )

    print(f"Loading config from: {config_path}")
    if args.architecture and config.get('model', {}).get('architecture_id') != args.architecture:
        raise ValueError(
            f"Config selects architecture {config.get('model', {}).get('architecture_id')!r}, "
            f"but --architecture requested {args.architecture!r}. Remove the conflicting "
            "model.architecture_id override or select its matching profile."
        )

    from src.models.data.il_dataset.pipeline import normalize_il_dataset_config

    config = normalize_il_dataset_config(config)

    il_scheduler_cfg = config.setdefault("imitation_learning", {})
    il_optimizer_name = normalize_optimizer_name(il_scheduler_cfg.get("optimizer", "adamw"))
    il_scheduler_cfg["optimizer"] = il_optimizer_name
    il_normuon_axis = resolve_il_normuon_axis(config, il_optimizer_name)
    il_scheduler_name = normalize_il_scheduler_name(
        il_scheduler_cfg.get("scheduler", "cosine")
    )
    il_scheduler_cfg["scheduler"] = il_scheduler_name
    configured_max_patience = max(1, int(il_scheduler_cfg.get("max_patience", 15)))
    raw_lr_plateau_patience = il_scheduler_cfg.get("lr_plateau_patience", "auto")
    wsd_min_stable_epochs = il_scheduler_cfg.get("wsd_min_stable_epochs", 15)
    wsd_plateau_patience = _resolve_wsd_plateau_patience(
        raw_lr_plateau_patience,
        configured_max_patience,
    )
    wsd_current_settings = None
    if il_scheduler_name == "wsd":
        wsd_phase_plan = build_wsd_phase_plan(
            il_scheduler_cfg.get("epochs", 1),
            il_scheduler_cfg.get("warmup_pct", 0.05),
            il_scheduler_cfg.get("wsd_decay_fraction", 0.20),
            wsd_plateau_patience,
            wsd_min_stable_epochs,
            il_scheduler_cfg.get("min_delta", 0.0015),
        )
        wsd_min_stable_epochs = int(wsd_phase_plan["min_stable_epochs"])
        wsd_current_settings = dict(wsd_phase_plan)

    model_version, model_file_tag = _normalize_reserved_il_version(config)
    model_architecture = build_model_architecture_metadata(config)
    debug_cfg = config.get('debug', {}) or {}
    il_debug_cfg = debug_cfg.get('il', {}) or {}
    if not isinstance(il_debug_cfg, dict):
        il_debug_cfg = {}
    debug_enabled = bool(debug_cfg.get('enabled', False))
    if not debug_enabled:
        logging.getLogger("torch._inductor.utils").setLevel(logging.ERROR)
        cudagraphs_logger = logging.getLogger(
            "torch._inductor.cudagraph_utils.__cudagraphs"
        )
        cudagraphs_logger.addFilter(
            lambda record: not record.getMessage().startswith(
                "skipping cudagraphs due to"
            )
        )

    # Default to compact model logging in IL unless debug mode is enabled.
    config.setdefault('model', {})
    # Keep the architecture constructor quiet; startup summary uses the shared table.
    config['model']['print_summary'] = False
    
    # Set seed
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    
    # Enable optimizations
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        if debug_enabled:
            print("✓ TF32 + cuDNN benchmark enabled")
    
    # Setup device
    device = torch.device(config['hardware']['device'])
    print(f"Using device: {device}")
    if args.require_compile:
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("--require-compile requires an available CUDA device.")
        config.setdefault("hardware", {})["use_compile"] = True
        _prepare_windows_msvc_environment()

    
    # Check AMP
    use_amp = config['hardware'].get('use_amp', True)
    use_bfloat16 = config['hardware'].get('use_bfloat16', False)
    
    if use_amp and not torch.cuda.is_available():
        print("⚠️ AMP requested but CUDA not available, disabling AMP")
        use_amp = False
        use_bfloat16 = False
    
    if use_amp:
        amp_dtype = "bfloat16" if use_bfloat16 else "float16"
        if debug_enabled:
            print(f"✓ Mixed Precision Training (AMP) enabled with {amp_dtype}")
        
        if use_bfloat16 and not torch.cuda.is_bf16_supported():
            print("⚠️ bfloat16 requested but not supported, falling back to float16")
            use_bfloat16 = False
            config['hardware']['use_bfloat16'] = False
    
    # Create directories
    base_dir = script_dir.parent
    models_dir = base_dir / config['paths']['models_dir']
    logs_dir = base_dir / config['paths']['logs_dir']
    architecture_id = str(config['model'].get('architecture_id', 'se_cnn_v9'))
    il_dir = architecture_scoped_directory(
        base_dir / config['paths']['il_checkpoints_dir'], architecture_id
    )
    
    models_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    il_dir.mkdir(parents=True, exist_ok=True)
    configured_best_model_path = base_dir / config['paths']['best_model_il']
    best_model_path = model_alias_file(
        configured_best_model_path, architecture_id, "il"
    )
    legacy_best_model_path = legacy_architecture_scoped_file(
        configured_best_model_path, architecture_id
    )
    versioned_il_dir, version_best_model_path, latest_checkpoint_path = (
        versioned_checkpoint_paths(il_dir, model_file_tag)
    )
    
    # Get configuration
    history_positions = config['model'].get('history_positions', 0)
    data_config = config.setdefault('data', {})
    # Config normalization above moves legacy V10 overrides into this one
    # canonical section before resume pins the immutable dataset identity.
    il_dataset_cfg = dict(data_config.get('il_dataset') or {})
    
    # 🆕 v4.5 FIXED: Calculate expected input planes with chess metadata
    input_encoder = get_input_encoder(config['model'].get('input_encoder_id', 'planes_history_v1'))
    expected_input_planes = int(input_encoder.input_planes(history_positions))
    expected_configured_planes = config['model'].get('input_planes')
    if expected_configured_planes is not None and int(expected_configured_planes) != expected_input_planes:
        raise ValueError(
            f"model.input_planes={expected_configured_planes} conflicts with encoder "
            f"contract ({expected_input_planes})"
        )
    model_blocks = config['model'].get('outer_blocks', config['model'].get('num_residual_blocks', '?'))
    model_channels = config['model'].get('trunk_channels', config['model'].get('filters', '?'))
    
    print(
        f"IL setup: architecture={config['model'].get('architecture_id', 'se_cnn_v9')}, "
        f"version={model_version}, blocks={model_blocks}, "
        f"channels={model_channels}, history={history_positions}, "
        f"input_planes={expected_input_planes}"
    )
    print(
        f"Features: metadata=on, promotions={ACTION_SIZE}, split_by_game=on, "
        f"wdl_value=on"
    )

    # Setup debug logging
    debug_log_file = None
    
    # Create model early so startup menu appears before any data processing.
    print("\nPreparing model for startup menu...")

    model = create_model(config).to(device)
    model = model.to(memory_format=torch.channels_last)
    print("Model ready")

    hparam_mode = ask_il_hyperparam_source(default_mode="auto")
    selected_start_mode = ask_il_start_mode(
        has_checkpoints=has_il_checkpoints(
            best_model_path,
            il_dir,
            fallback_best_paths=(legacy_best_model_path,),
        )
    )
    startup_plan = plan_il_startup(
        model=model,
        device=device,
        base_dir=base_dir,
        best_model_path=best_model_path,
        il_dir=il_dir,
        start_mode=selected_start_mode,
        base_learning_rate=config['imitation_learning']['learning_rate'],
        fallback_best_paths=(legacy_best_model_path,),
        normuon_axis=il_normuon_axis,
        wsd_current_settings=wsd_current_settings,
    )
    selected_entry = startup_plan.get("selected_entry") or {}
    if startup_plan.get("start_mode") == "resume":
        saved_scheduler = normalize_il_scheduler_name(
            selected_entry.get("il_scheduler_name", "cosine")
        )
        if saved_scheduler != il_scheduler_name:
            raise ValueError(
                "IL resume scheduler mismatch: checkpoint uses "
                f"{saved_scheduler}, while the selected config uses "
                f"{il_scheduler_name}. Select the checkpoint's scheduler "
                "or start a new run."
            )
        saved_optimizer = normalize_optimizer_name(
            selected_entry.get("optimizer_policy", "adamw")
        )
        configured_optimizer = normalize_optimizer_name(
            (config.get("imitation_learning", {}) or {}).get("optimizer", "adamw")
        )
        if saved_optimizer != configured_optimizer:
            raise ValueError(
                "IL resume optimizer mismatch: checkpoint uses "
                f"{saved_optimizer}, while the selected config uses "
                f"{configured_optimizer}. Select the checkpoint's optimizer "
                "or start a new run."
            )
        if saved_scheduler == "wsd":
            wsd_resume_schedule_choice = startup_plan.get(
                "wsd_resume_schedule_choice", "saved"
            )
            if wsd_resume_schedule_choice == "current":
                print(
                    "WSD resume schedule: current config will apply to future "
                    "epochs, preserving the loaded optimizer, scaler and RNG."
                )
            elif startup_plan.get("selected_entry", {}).get(
                "scheduler_wsd_settings"
            ) is not None:
                print("WSD resume schedule: keeping checkpoint settings.")
    optimizer_no_decay_bias_norm = _il_optimizer_no_decay_bias_norm(
        model, startup_plan, config
    )
    if (
        startup_plan.get("start_mode") in {"resume", "transfer"}
        and _supports_training_aux(model)
    ):
        suspicious_metrics = {
            key: float(selected_entry[key])
            for key in ("loss", "val_loss", "policy_loss", "value_loss", "early_stop_monitor_loss")
            if selected_entry.get(key) is not None
            and (
                not np.isfinite(float(selected_entry[key]))
                or abs(float(selected_entry[key])) > IL_STABILITY_MAX_LOSS
            )
        }
        if suspicious_metrics:
            raise ValueError(
                f"Refusing to load unstable IL checkpoint {startup_plan.get('selected_checkpoint')}: "
                f"recorded losses {suspicious_metrics} exceed the safety limit of "
                f"{IL_STABILITY_MAX_LOSS:g}. Choose a known stable checkpoint or start a new run."
            )

    if startup_plan.get("start_mode") == "resume":
        resume_tag = _checkpoint_resume_tag(
            startup_plan.get("selected_checkpoint"),
            model=model,
            checkpoint_root=il_dir,
        )
        if resume_tag and resume_tag != model_file_tag:
            previous_tag = model_file_tag
            model_file_tag = resume_tag
            fixed_version = getattr(
                MODEL_REGISTRY.get(architecture_id), "REQUIRED_VERSION", None
            )
            if not fixed_version:
                model_version = resume_tag
                config.setdefault('model', {})['version'] = resume_tag
                if hasattr(model, 'model_version'):
                    model.model_version = resume_tag
                model_architecture = build_model_architecture_metadata(config)
            versioned_il_dir, version_best_model_path, latest_checkpoint_path = (
                versioned_checkpoint_paths(il_dir, model_file_tag)
            )
            print(
                "Resume naming: continuing checkpoint folder "
                f"{model_file_tag} (was {previous_tag} from config)."
            )

    # Create the version directory only after resume selection has resolved its
    # final tag, so startup aliases never leave a stray latest/best folder.
    versioned_il_dir.mkdir(parents=True, exist_ok=True)

    # For resume mode, allow extending training by additional epochs.
    il_epochs_cfg = int(config['imitation_learning']['epochs'])
    if startup_plan.get("start_mode") == "resume":
        selected_entry = startup_plan.get("selected_entry") or {}
        checkpoint_epoch = selected_entry.get("epoch")
        if checkpoint_epoch is not None:
            completed_epochs = int(checkpoint_epoch) + 1
            default_additional = max(0, il_epochs_cfg - completed_epochs)
            if il_scheduler_name == "wsd" and saved_scheduler == "wsd":
                if selected_entry.get("scheduler_finished") is True:
                    default_additional = 0
                elif startup_plan.get("wsd_resume_schedule_choice") == "current":
                    default_additional = max(0, il_epochs_cfg - completed_epochs)
                else:
                    remaining = selected_entry.get("scheduler_remaining_cooldown")
                    if remaining is not None:
                        default_additional = max(0, int(remaining))
                    else:
                        planned_total = selected_entry.get("scheduler_total_epochs")
                        if planned_total is not None:
                            default_additional = max(
                                0,
                                int(planned_total) - completed_epochs,
                            )
            additional_epochs = ask_resume_additional_epochs(completed_epochs, default_additional)
            config['imitation_learning']['epochs'] = completed_epochs + additional_epochs
            print(
                f"Resume target: completed={completed_epochs}, "
                f"additional={additional_epochs}, total_target={config['imitation_learning']['epochs']}"
            )
            if (
                il_scheduler_name == "wsd"
                and saved_scheduler == "wsd"
                and selected_entry.get("scheduler_finished") is True
            ):
                print(
                    "WSD cooldown is complete. Resume cannot add epochs at zero learning rate."
                )
                return

    resume_entry_for_data_plan = (
        (startup_plan.get("selected_entry") or {})
        if startup_plan.get("start_mode") == "resume"
        else None
    )
    print_status_table(
        "IL Data",
        _format_il_data_volume_plan(
            config,
            config['imitation_learning']['epochs'],
            resume_entry=resume_entry_for_data_plan,
        ),
    )

    compile_requested = bool(
        config.get("hardware", {}).get("use_compile", False)
        and device.type == "cuda"
        and torch.cuda.is_available()
    )

    target_runtime_profile = "compiled" if (
        args.require_compile or (str(hparam_mode).strip().lower() == "auto" and compile_requested)
    ) else "eager"
    hparam_resolution = resolve_il_hyperparameters(
        config=config,
        model=model,
        device=device,
        base_dir=base_dir,
        mode=hparam_mode,
        runtime_profile=target_runtime_profile,
        fallback_to_eager_profile=not args.require_compile,
    )

    il_cfg = config.setdefault('imitation_learning', {})

    runtime_profile_used = str(hparam_resolution.get("runtime_profile_used") or target_runtime_profile)
    if args.require_compile and runtime_profile_used != "compiled":
        compile_error = hparam_resolution.get("compile_probe_error")
        details = f" Details: {compile_error}" if compile_error else ""
        raise RuntimeError(
            "--require-compile could not validate a compiled IL profile. "
            "Training was stopped before the first epoch."
            f"{details}"
        )
    if target_runtime_profile == "compiled" and runtime_profile_used != "compiled":
        print("IL auto-tune: compile probe unavailable, using eager profile instead.")

    model_hash_short = str(hparam_resolution.get("model_hash") or "n/a")[:16]
    hparam_rows = [
        ("Source", hparam_resolution.get("source", "config")),
        ("Runtime profile", hparam_resolution.get("runtime_profile_used", "eager")),
        ("Optimizer", il_optimizer_name.upper()),
        ("Batch size", config['imitation_learning']['batch_size']),
        ("Learning rate", f"{float(config['imitation_learning']['learning_rate']):.6g}"),
        ("Model hash", model_hash_short),
    ]

    print_status_table(
        "IL Hyperparameters",
        hparam_rows,
    )

    if debug_enabled:
        debug_dir = logs_dir / "debug" / "training_profile"
        debug_dir.mkdir(parents=True, exist_ok=True)

        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        debug_log_file = debug_dir / "il_latest_training_profile.txt"
        for stale_profile in debug_dir.glob("il_*training_profile*.txt"):
            if stale_profile != debug_log_file:
                try:
                    stale_profile.unlink()
                except OSError:
                    pass
        profile_debug_enabled = bool(il_debug_cfg.get('profile_training', debug_cfg.get('profile_training', False)))
        profile_mode_label = "every epoch" if profile_debug_enabled else "disabled"
        print(
            f"Debug mode: profile={profile_debug_enabled}, "
            f"gpu_mem_log={il_debug_cfg.get('log_gpu_memory', debug_cfg.get('log_gpu_memory', False))}, "
            f"timing={profile_mode_label}, "
            f"log={debug_log_file}"
        )

        with open(debug_log_file, 'w', encoding='utf-8') as f:
            f.write("=" * 70 + "\n")
            f.write(f"🐛 TRAINING DEBUG LOG - {model_version} Chess Metadata + WDL\n")
            f.write("=" * 70 + "\n")
            f.write(f"Timestamp: {timestamp}\n")
            f.write(
                f"Model: {config['model'].get('trunk_channels', config['model'].get('filters', '?'))} channels, "
                f"{config['model'].get('outer_blocks', config['model'].get('num_residual_blocks', '?'))} blocks\n"
            )
            f.write(f"Model hash: {hparam_resolution.get('model_hash', 'n/a')}\n")
            f.write(f"Hyperparameter source: {hparam_resolution.get('source', 'config')}\n")
            f.write(
                f"Runtime profile: {hparam_resolution.get('runtime_profile_used', 'eager')} "
                f"(requested={hparam_resolution.get('runtime_profile_requested', 'eager')})\n"
            )
            f.write(f"Batch size: {config['imitation_learning']['batch_size']}\n")
            f.write(f"Learning rate: {config['imitation_learning']['learning_rate']}\n")
            f.write(f"History positions: {history_positions} (dynamic)\n")
            f.write(f"Curated IL dataset: {il_dataset_cfg}\n")
            f.write(f"Input contract: {config['model'].get('input_encoder_id', 'planes_history_v1')} ({expected_input_planes} planes)\n")
            f.write("WDL Value: True (forced)\n")
            f.write("POV enabled: True\n")
            if hparam_resolution.get("mode") == "auto":
                f.write(
                    f"Auto-tune cache: {hparam_resolution.get('cache_path', 'n/a')} "
                    f"(hit={hparam_resolution.get('cache_hit', False)})\n"
                )
                dedicated_vram = hparam_resolution.get("dedicated_vram_bytes")
                if dedicated_vram:
                    f.write(f"Dedicated VRAM: {dedicated_vram}\n")
                budget_bytes = hparam_resolution.get("budget_bytes")
                if budget_bytes:
                    f.write(f"Target VRAM budget: {budget_bytes}\n")
                estimated_peak = hparam_resolution.get("estimated_peak_bytes")
                if estimated_peak:
                    f.write(f"Estimated train peak: {estimated_peak}\n")
            f.write("=" * 70 + "\n\n")

    # Initialize logger after startup menu selection.
    logger = TrainingLogger(
        logs_dir,
        experiment_name=f"IL_{model_version}",
        mode="il",
        verbose=debug_enabled,
    )
    logging_cfg = config.get('logging', {}) or {}
    logger.set_plot_smoothing(
        enabled=logging_cfg.get('il_plot_smoothing_enabled', True),
        alpha=logging_cfg.get('il_plot_smoothing_alpha', 0.35),
        min_points=logging_cfg.get('il_plot_smoothing_min_points', 5),
    )
    global _LAST_RUN_LOG_CSV, _LAST_RUN_LOG_PNG
    _LAST_RUN_LOG_CSV = logger.csv_path
    _LAST_RUN_LOG_PNG = logger.plot_path
    
    # Per-head learning rates. Value head can use a multiplier to tune calibration
    # separately from the shared trunk/policy path.
    value_head_lr_factor = config['imitation_learning'].get('value_head_lr_factor', 1.0)
    base_lr = config['imitation_learning']['learning_rate']
    def _build_optimizer_for_model(target_model, *, announce_per_layer_lr=False):
        param_groups = _build_il_optimizer_param_groups(
            target_model.named_parameters(),
            base_lr,
            value_head_lr_factor,
            no_decay_bias_norm=optimizer_no_decay_bias_norm,
        )

        if value_head_lr_factor != 1.0 and announce_per_layer_lr:
            print(
                f"Per-layer LR: trunk/policy={base_lr:.4f}, "
                f"value={base_lr * value_head_lr_factor:.4f} ({value_head_lr_factor}x)"
            )

        optimizer_kwargs = {}
        if il_optimizer_name == "normuon":
            optimizer_kwargs["normuon_axis"] = il_normuon_axis
        return build_chess_optimizer(
            target_model,
            param_groups,
            optimizer_name=il_optimizer_name,
            lr=base_lr,
            weight_decay=config['imitation_learning']['weight_decay'],
            fused=True if torch.cuda.is_available() else False,
            **optimizer_kwargs,
        )

    def _apply_manual_base_lr(target_optimizer, new_base_lr):
        new_base_lr = float(new_base_lr)
        if il_scheduler_name == "wsd":
            scheduler.rebase(new_base_lr)
            return
        for group in target_optimizer.param_groups:
            multiplier = float(group.get('lr_multiplier', 1.0) or 1.0)
            group['lr'] = new_base_lr * multiplier
            if 'initial_lr' in group:
                group['initial_lr'] = new_base_lr * multiplier

    def _build_scheduler_for_optimizer(target_optimizer):
        if il_scheduler_name == "wsd":
            return WarmupStableDecayScheduler(
                target_optimizer,
                total_epochs=total_epochs,
                warmup_pct=warmup_pct,
                decay_fraction=config["imitation_learning"].get(
                    "wsd_decay_fraction",
                    0.20,
                ),
                plateau_patience=wsd_plateau_patience,
                min_stable_epochs=wsd_min_stable_epochs,
                min_delta=config["imitation_learning"].get("min_delta", 0.0015),
            )
        scheduler = optim.lr_scheduler.LambdaLR(
            target_optimizer,
            lr_lambda=_lr_lambda,
        )
        scheduler.scheduler_name = "cosine"
        return scheduler

    def _build_grad_scaler():
        # 🔧 v4.8: GradScaler only for float16, NOT for bfloat16 (same dynamic range as float32)
        return torch.amp.GradScaler('cuda', enabled=use_amp and not use_bfloat16)

    optimizer = _build_optimizer_for_model(model, announce_per_layer_lr=True)
    
    optimizer_label = {
        "muon": "Muon for v10 inner 3×3 convolutions + AdamW for remaining parameters",
        "normuon": (
            "NorMuon for v10 inner 3×3 convolutions + AdamW for remaining parameters "
            f"(axis={il_normuon_axis})"
        ),
    }.get(il_optimizer_name, "AdamW")
    fused_label = "fused " if torch.cuda.is_available() and il_optimizer_name == "adamw" else ""
    print(f"IL optimizer: {optimizer_label} ({fused_label}training path)")
    
    # Learning rate scheduler: preserve the prior cosine default or use WSD.
    total_epochs = config['imitation_learning']['epochs']
    warmup_pct = config['imitation_learning'].get('warmup_pct', 0.05)
    min_lr_ratio = config['imitation_learning'].get('min_lr_ratio', 0.05)
    lr_plateau_scale = 1.0

    warmup_epochs = max(1, int(round(total_epochs * warmup_pct)))

    def _lr_lambda(epoch):
        # Linear warmup: 0 → 1 over warmup_epochs
        if epoch < warmup_epochs:
            return lr_plateau_scale * ((epoch + 1) / warmup_epochs)
        # Cosine decay: 1 → min_lr_ratio
        progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
        cosine_factor = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))
        return lr_plateau_scale * cosine_factor

    scheduler = _build_scheduler_for_optimizer(optimizer)

    if il_scheduler_name == "cosine" and debug_enabled:
        print(
            f"✓ LR schedule: warmup={warmup_epochs} ep → "
            f"cosine decay (min_lr_ratio={min_lr_ratio})"
        )
    
    # AMP Gradient Scaler
    scaler = _build_grad_scaler()

    il_cfg = config.get('imitation_learning', {})
    save_optimizer_state = il_cfg.get('save_optimizer_state', True)

    startup_state = apply_il_startup_plan(
        startup_plan=startup_plan,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        scaler=scaler,
        device=device,
    )

    if il_scheduler_name == "wsd":
        decay_reason = (
            "validation plateau"
            if scheduler.decay_trigger == "validation_plateau"
            else "planned horizon"
        )
        print(
            "IL LR scheduler: WSD "
            f"warmup={scheduler.warmup_epochs}, stable={scheduler.stable_epochs}, "
            f"minimum stable={scheduler.min_stable_epochs}, "
            f"decay={scheduler.decay_epochs} epochs from epoch "
            f"{scheduler.active_decay_start_epoch + 1} ({decay_reason}), "
            f"validation patience={scheduler.plateau_patience}, "
            f"min_delta={scheduler.min_delta:g}, "
            f"cooldown remaining={scheduler.remaining_cooldown_epochs}, "
            "terminal LR=0 (1-sqrt cooldown)"
        )

    start_mode = startup_state['start_mode']
    selected_checkpoint = startup_state['selected_checkpoint']
    selected_checkpoint_label = startup_state['selected_checkpoint_label']
    start_epoch = startup_state['start_epoch']
    best_val_loss = startup_state['best_val_loss']
    patience_counter = startup_state['patience_counter']
    resumed_estimated_elo = startup_state.get('estimated_elo')
    resumed_estimated_elo_epoch = startup_state.get('estimated_elo_epoch')
    resumed_estimated_elo_nn = startup_state.get('estimated_elo_nn')
    resumed_estimated_elo_nn_se = startup_state.get('estimated_elo_nn_se')
    resumed_estimated_elo_nn_ci95 = startup_state.get('estimated_elo_nn_ci95')
    resumed_estimated_elo_mcts = startup_state.get('estimated_elo_mcts')
    resumed_estimated_elo_mcts_se = startup_state.get('estimated_elo_mcts_se')
    resumed_estimated_elo_mcts_ci95 = startup_state.get('estimated_elo_mcts_ci95')
    resumed_estimated_elo_mcts_simulations = startup_state.get('estimated_elo_mcts_simulations')
    selected_compatibility_ratio = startup_state.get('selected_compatibility_ratio')
    transfer_match_ratio = startup_state.get('transfer_match_ratio')
    transfer_freeze_epochs = int(startup_state.get('transfer_freeze_epochs', 0) or 0)
    transfer_trainable_param_names = startup_state.get('transfer_trainable_param_names') or []
    transfer_post_unfreeze_lr = startup_state.get('transfer_post_unfreeze_lr')
    transfer_post_unfreeze_lr_active = False
    resume_adaptive_sampler_state = startup_state.get('adaptive_sampler_state')
    resume_il_dataset_id = (
        startup_state.get('il_dataset_id')
        or startup_state.get('v10_dataset_id')
    )
    resume_adaptive_dataset_id = startup_state.get('adaptive_dataset_id') or resume_il_dataset_id
    resume_adaptive_pool_factor = startup_state.get('adaptive_pool_factor')
    resume_adaptive_epoch_size = startup_state.get('adaptive_epoch_size')
    resume_rng_state = startup_state.get('resume_rng_state')
    if start_mode == 'resume' and resume_il_dataset_id:
        requested_dataset_id = il_dataset_cfg.get('dataset_id')
        if requested_dataset_id and str(requested_dataset_id) != str(resume_il_dataset_id):
            raise ValueError(
                "Resume dataset mismatch: the checkpoint references "
                f"{resume_il_dataset_id!r}, but the config requests {requested_dataset_id!r}."
            )
        if isinstance(resume_adaptive_sampler_state, dict):
            saved_epoch_size = int(
                resume_adaptive_epoch_size
                or resume_adaptive_sampler_state.get('epoch_size', 0)
                or 0
            )
            if saved_epoch_size > 0:
                previous_epoch_size = int(
                    il_dataset_cfg.get('epoch_positions', saved_epoch_size)
                )
                il_dataset_cfg['epoch_positions'] = saved_epoch_size
                resume_batch_size = max(
                    1,
                    int(config['imitation_learning'].get('batch_size', 1) or 1),
                )
                il_dataset_cfg['allow_partial_epoch_batch'] = (
                    saved_epoch_size % resume_batch_size != 0
                )
                if previous_epoch_size != saved_epoch_size:
                    print(
                        "IL resume: keeping the checkpoint's per-epoch sample budget "
                        f"({saved_epoch_size:,}) instead of the current default "
                        f"({previous_epoch_size:,})."
                    )
        il_dataset_cfg['dataset_id'] = str(resume_il_dataset_id)
        config.setdefault('data', {})['il_dataset'] = il_dataset_cfg
        print(
            "IL resume: reopening the checkpoint's immutable dataset version "
            f"{resume_il_dataset_id}."
        )
    elif start_mode == 'resume' and startup_state.get('il_legacy_data_transition'):
        print(
            "Legacy IL resume: model and optimizer state will continue on the curated "
            "dataset, with sampler history starting fresh."
        )
    if start_mode == 'resume' and resume_adaptive_epoch_size is not None:
        saved_epoch_size = int(resume_adaptive_epoch_size)
        if saved_epoch_size > 0 and not resume_il_dataset_id:
            # Keep the run's epoch budget when a pre-curation checkpoint
            # transitions to the new pool, while starting fresh sampler state.
            il_dataset_cfg['epoch_positions'] = saved_epoch_size
            print(
                "IL resume: retaining the previous epoch budget while building a "
                "new curated dataset."
            )

    source_label = "new (scratch)"
    if start_mode in {"resume", "transfer"}:
        source_label = "selected checkpoint"
        if selected_checkpoint_label:
            source_label = Path(selected_checkpoint_label).name

    print_active_model_summary(
        model,
        config,
        title="Active Model (IL)",
        source_label=source_label,
        startup_mode=start_mode,
        checkpoint_label=selected_checkpoint_label,
        device=device,
        selected_entry=selected_entry,
        include_parameters=debug_enabled,
    )

    resume_history_summary = None
    resume_history_csv = None
    resume_history_imported = False
    if start_mode == "resume" and start_epoch > 0:
        resume_history_csv = _find_resume_history_csv(
            logs_dir,
            model_version,
            completed_epoch=start_epoch,
            current_csv_path=logger.csv_path,
            checkpoint_history_csv=startup_state.get("history_csv"),
        )
        if resume_history_csv is not None:
            imported_history = logger.import_il_history_from_csv(
                resume_history_csv,
                completed_epoch=start_epoch,
            )
            if imported_history:
                resume_history_imported = True
                resume_history_summary = logger.resume_source_summary
                print(
                    f"Resume CSV history: copied {resume_history_csv.name} "
                    f"through epoch {start_epoch}; new rows will append to {logger.csv_path.name}"
                )
            else:
                print(f"Resume CSV history: found {resume_history_csv.name}, but import failed.")
        else:
            print("Resume CSV history: no matching previous CSV found; plot starts from this resume run.")

    if start_mode in {"resume", "transfer"} and int(start_epoch or 0) > 0:
        logger.add_resume_marker(int(start_epoch))

    if resumed_estimated_elo is not None:
        seed_epoch = resumed_estimated_elo_epoch
        if seed_epoch is None:
            seed_epoch = max(1, start_epoch)
        try:
            logger.record_estimated_elo(int(seed_epoch), float(resumed_estimated_elo), update_csv=False)
            print(f"Resume Elo seed: {int(round(float(resumed_estimated_elo)))} (epoch {int(seed_epoch)})")
        except (TypeError, ValueError):
            pass

    if start_mode in {"resume", "transfer"}:
        resume_marker_epoch = max(1, int(start_epoch or 0))
        if resumed_estimated_elo_nn is None and resumed_estimated_elo is not None:
            resumed_estimated_elo_nn = resumed_estimated_elo
        if resumed_estimated_elo_nn is not None:
            logger.record_il_mode_elo(
                resume_marker_epoch,
                resumed_estimated_elo_nn,
                mode="nn",
                label="Resume NN",
                update_csv=True,
                std_error=resumed_estimated_elo_nn_se,
                ci95=resumed_estimated_elo_nn_ci95,
            )
        if resumed_estimated_elo_mcts is not None:
            logger.record_il_mode_elo(
                resume_marker_epoch,
                resumed_estimated_elo_mcts,
                mode="mcts",
                simulations=resumed_estimated_elo_mcts_simulations or 0,
                label="Resume MCTS",
                update_csv=True,
                std_error=resumed_estimated_elo_mcts_se,
                ci95=resumed_estimated_elo_mcts_ci95,
            )

    if start_mode == "new":
        plot_run_context = "startup: new training from scratch"
    elif start_mode == "resume":
        plot_run_context = f"startup: resumed full state, next epoch {start_epoch + 1}"
    else:
        transfer_ratio = transfer_match_ratio
        if transfer_ratio is None:
            transfer_ratio = selected_compatibility_ratio
        if transfer_ratio is None:
            plot_run_context = "startup: transferred matching weights, compatibility n/a"
        else:
            plot_run_context = (
                "startup: transferred matching weights, "
                f"compatibility {transfer_ratio * 100:.2f}%"
            )
        if transfer_freeze_epochs > 0 and transfer_trainable_param_names:
            plot_run_context += (
                f" | freeze changed-only for {transfer_freeze_epochs} ep"
            )
        if transfer_post_unfreeze_lr is not None:
            plot_run_context += f" | post-unfreeze lr={float(transfer_post_unfreeze_lr):.6g}"

    if selected_checkpoint_label and start_mode in {"resume", "transfer"}:
        plot_run_context = f"{plot_run_context} | source: {Path(selected_checkpoint_label).name}"

    # Prepend model architecture info: version | xM params | N blocks Xf
    _total_params = sum(p.numel() for p in model.parameters())
    _blocks  = config['model'].get('outer_blocks', config['model'].get('num_residual_blocks', '?'))
    _filters = config['model'].get('trunk_channels', config['model'].get('filters', '?'))
    _params_str = f"{_total_params / 1e6:.2f}M"
    model_context = f"Model: {model_version} | {_params_str} params | {_blocks} blocks {_filters}f"
    run_context = f"Run: {plot_run_context}"
    plot_run_context = f"{model_context} | {run_context}"
    logger.set_run_context(plot_run_context)
    logger.set_run_context_lines([model_context, run_context])

    if resume_history_imported:
        logger.plot()

    if start_mode == "resume" and start_epoch >= config['imitation_learning']['epochs']:
        print(f"ℹ️ Checkpoint already at epoch {start_epoch}, no epochs left to run.")
        return
    if start_mode == "resume" and il_scheduler_name == "wsd" and scheduler.is_finished:
        print(
            "ℹ️ WSD cooldown is complete. Resume cannot add epochs at zero learning rate."
        )
        return

    # Load data with multi-phase processing
    data_dir = script_dir.parent / config['paths']['data_dir']
    selected_il_dataset = bool(il_dataset_cfg.get('dataset_id'))
    pgn_files = [] if selected_il_dataset else sorted(data_dir.glob('*.pgn'))

    if not pgn_files and not selected_il_dataset:
        raise FileNotFoundError(f"No PGN files found in {data_dir}")

    logger.set_run_summary_metadata(_build_il_run_summary(
        config,
        model_version=model_version,
        start_mode=start_mode,
        source_label=source_label,
        pgn_count=len(pgn_files),
        batch_size=config['imitation_learning']['batch_size'],
    ))

    print_status_table(
        "Loading Data (IL)",
        [
            ("Data dir", str(data_dir)),
            ("PGN files", f"{len(pgn_files):,}" if pgn_files else "cached dataset version"),
            ("History positions", history_positions),
            ("Positions/game", "deferred"),
            ("Target samples", f"{il_dataset_cfg.get('epoch_positions', 17000000):,}"),
            ("Debug mode", "on" if debug_enabled else "off"),
        ],
    )
    if debug_enabled:
        for pgn in pgn_files:
            print(f"  - {pgn.name}")

    # Resolve relative data paths from the chess project root.
    config_with_absolute_paths = config.copy()
    config_with_absolute_paths['paths'] = config['paths'].copy()
    config_with_absolute_paths['paths']['data_dir'] = str(data_dir.absolute())

    metadata = process_pgn_files(pgn_files, config_with_absolute_paths)

    print("Preparing DataLoaders and train sampler...")
    train_loader, val_loader = create_dataloaders(metadata, config)
    train_sampler = getattr(train_loader, "sampler", None)
    adaptive_sampler = train_sampler if all(
        callable(getattr(train_sampler, name, None))
        for name in ("set_epoch", "update_feedback", "stats", "state_dict", "load_state_dict")
    ) else None
    is_adaptive_sampler = adaptive_sampler is not None
    il_dataset_id = None
    adaptive_dataset_id = None
    train_sampling_cfg = config.get("data", {}).get("train_sampling", {}) or {}
    adaptive_mode_requested = (
        bool(train_sampling_cfg.get("enabled", False))
        and str(train_sampling_cfg.get("mode", "") or "").strip().lower()
        in {"adaptive", "adaptive_epoch"}
    )
    if adaptive_mode_requested and not is_adaptive_sampler:
        raise RuntimeError(
            "data.train_sampling.mode requests adaptive sampling, but the active loader "
            "did not attach an adaptive sampler."
        )
    config.setdefault("data", {})["_adaptive_sampler_enabled"] = is_adaptive_sampler
    if not is_adaptive_sampler:
        raise RuntimeError("The curated IL data loader did not create an adaptive epoch sampler.")
    il_dataset_id = str(getattr(train_loader.dataset, "dataset_id", "") or "")
    if not il_dataset_id:
        raise RuntimeError("The curated IL loader did not expose its immutable dataset identity.")
    il_dataset_cfg["dataset_id"] = il_dataset_id
    config.setdefault('data', {})['il_dataset'] = il_dataset_cfg
    sampler_dataset_id = str(getattr(train_sampler, "dataset_id", "") or "")
    if sampler_dataset_id != il_dataset_id:
        raise RuntimeError(
            "The adaptive sampler is attached to a different curated dataset version: "
            f"sampler={sampler_dataset_id!r}, dataset={il_dataset_id!r}."
        )
    adaptive_dataset_id = il_dataset_id

    if start_mode == "resume":
        if isinstance(resume_adaptive_sampler_state, dict):
            expected_dataset_id = str(
                resume_adaptive_dataset_id
                or resume_adaptive_sampler_state.get("dataset_id", "")
            )
            sampler_state_dataset_id = str(
                resume_adaptive_sampler_state.get("dataset_id", "")
            )
            if (
                not expected_dataset_id
                or expected_dataset_id != adaptive_dataset_id
                or sampler_state_dataset_id != adaptive_dataset_id
            ):
                print(
                    "Resume: candidate-pool identity changed. The model and optimizer "
                    "will continue, and sampler exposure history starts fresh."
                )
            else:
                try:
                    adaptive_sampler.load_state_dict(resume_adaptive_sampler_state)
                except (KeyError, TypeError, ValueError) as exc:
                    print(
                        "Resume: sampler state was incompatible with the loaded pool and "
                        f"has been reset ({exc})."
                    )
                else:
                    print("Resume: adaptive sampler exposure and learning-progress state restored.")
        else:
            print(
                "Resume: no compatible sampler state was saved. Model, optimizer and "
                "schedule state are restored, with adaptive exposure history starting fresh."
                )

    adaptive_pool_factor = getattr(train_loader.dataset, "adaptive_pool_factor", None)
    try:
        adaptive_pool_factor = (
            float(adaptive_pool_factor) if adaptive_pool_factor is not None else None
        )
    except (TypeError, ValueError):
        adaptive_pool_factor = None

    if is_adaptive_sampler:
        sampler_stats = adaptive_sampler.stats()
        pool_size = max(1, int(sampler_stats.get("pool_size", len(train_loader.dataset))))
        epoch_size = max(0, int(sampler_stats.get("epoch_size", len(adaptive_sampler))))
        total_epochs = max(0, int(config["imitation_learning"].get("epochs", 0)))
        remaining_epochs = max(0, total_epochs - int(start_epoch or 0))
        prior_exposures = max(0, int(sampler_stats.get("exposures_total", 0)))
        projected_exposures = prior_exposures + epoch_size * remaining_epochs
        projected_mean_exposure = projected_exposures / float(pool_size)
        curation = (
            metadata.get("il_curated")
            or metadata.get("v10_curated")
            or {}
        )
        curation_settings = (curation.get("settings", {}) or {})
        curation_stats = (curation.get("stats", {}) or {})
        requested_pool_size = curation_stats.get(
            "train_pool_requested", curation_settings.get("candidate_pool_target")
        )
        budget_label = f"requested={int(requested_pool_size):,}, " if requested_pool_size is not None else ""
        factor_label = f", pool_factor={adaptive_pool_factor:g}" if adaptive_pool_factor is not None else ""
        print(
            "Adaptive pool plan: "
            f"{budget_label}actual_pool={pool_size:,}{factor_label}, epoch={epoch_size:,}, "
            f"target_epochs={total_epochs}, current_exposures={prior_exposures:,}, "
            f"projected_mean_exposure={projected_mean_exposure:.2f}x"
        )
        if start_mode == "resume" and resume_adaptive_dataset_id:
            print(
                "Resume: the checkpoint's candidate pool and epoch size are pinned; "
                "extending the run changes projected mean exposure."
            )

    def _adaptive_sampler_checkpoint_state():
        checkpoint_state = {
            "il_dataset_id": il_dataset_id,
            # Keep the historical checkpoint field as an equal-valued alias
            # for tools that inspect older V10 checkpoints directly.
            "v10_dataset_id": il_dataset_id,
            "adaptive_dataset_id": adaptive_dataset_id,
            "adaptive_sampler_state": adaptive_sampler.state_dict(),
            "adaptive_epoch_size": int(len(adaptive_sampler)),
        }
        if adaptive_pool_factor is not None:
            checkpoint_state["adaptive_pool_factor"] = adaptive_pool_factor
        return checkpoint_state
    print(
        "DataLoaders ready: "
        f"train_pool={len(train_loader.dataset):,}, "
        f"train_epoch={len(train_sampler) if train_sampler is not None else len(train_loader.dataset):,}, "
        f"val={len(val_loader.dataset):,}"
    )

    def _resolve_loader_batch_size(loader, fallback):
        batch_size = getattr(loader, "batch_size", None)
        if batch_size is None:
            batch_sampler = getattr(loader, "batch_sampler", None)
            batch_size = getattr(batch_sampler, "batch_size", None)
        if batch_size is None:
            batch_size = fallback
        try:
            return max(1, int(batch_size))
        except (TypeError, ValueError):
            return max(1, int(fallback))

    trained_batch_size = _resolve_loader_batch_size(
        train_loader,
        config['imitation_learning']['batch_size'],
    )

    train_stats = getattr(train_loader.dataset, 'filter_stats', {}) or {}
    val_stats = getattr(val_loader.dataset, 'filter_stats', {}) or {}

    def _as_int(value, default=0):
        try:
            return int(value)
        except (TypeError, ValueError):
            return int(default)

    def _stat(stats, key, default=0):
        return _as_int(stats.get(key, default), default=default)

    train_final = _stat(train_stats, 'final_count', len(train_loader.dataset))
    val_final = _stat(val_stats, 'final_count', len(val_loader.dataset))
    train_epoch_samples = _stat(
        train_stats,
        'epoch_sample_count',
        len(getattr(train_loader, 'sampler', []) or train_loader.dataset)
        if getattr(train_loader, 'sampler', None) is not None
        else len(train_loader.dataset),
    )

    def _stage_total(stats, stage_name, default=None):
        stages = stats.get('selection_stages', []) if isinstance(stats, dict) else []
        for entry in stages or []:
            if not isinstance(entry, dict):
                continue
            if str(entry.get('stage', '')) == str(stage_name):
                return _as_int(entry.get('total', default or 0), default=default or 0)
        return default

    total_final = train_final + val_final
    total_epoch_samples = train_epoch_samples + val_final
    print(
        "IL data actual: "
        f"per epoch={_format_il_plan_count(total_epoch_samples)} "
        f"(train={_format_il_plan_count(train_epoch_samples)}, "
        f"val={_format_il_plan_count(val_final)}); "
        f"pool total={_format_il_plan_count(total_final)} "
        f"(train_pool={_format_il_plan_count(train_final)}, "
        f"val={_format_il_plan_count(val_final)})."
    )
    raw_total = _stage_total(train_stats, 'raw_split', _stat(train_stats, 'binary_positions', total_final))
    ppg_total = _stage_total(train_stats, 'positions_per_game')
    dedup_total = _stage_total(train_stats, 'sample_dedup')
    curation_manifest = (
        metadata.get('il_curated')
        or metadata.get('v10_curated')
        or {}
    )
    curation_stats = (
        metadata.get('dataset_stats')
        or curation_manifest.get('stats', {})
        or {}
    )
    source_count = metadata.get('source_count')
    if source_count is None and curation_manifest:
        source_count = len(curation_manifest.get('sources') or [])
    if source_count is None:
        source_count = len(pgn_files)
    raw_total = int(curation_stats.get('raw_positions', raw_total) or raw_total)
    data_parts = [
        f"PGN={source_count}",
        f"raw={_format_plot_million_positions(raw_total)}",
    ]
    if ppg_total is not None:
        data_parts.append(f"ppg={_format_plot_million_positions(ppg_total)}")
    if dedup_total is not None:
        data_parts.append(f"dedup={_format_plot_million_positions(dedup_total)}")
    data_parts.extend([
        f"train_each_epoch={_format_il_plan_count(train_epoch_samples)}",
        f"epoch_total={_format_il_plan_count(total_epoch_samples)}",
        f"pool_total={_format_il_plan_count(total_final)}",
        f"train_pool/val={_format_il_plan_count(train_final)}/{_format_il_plan_count(val_final)}",
    ])
    sampler_summary = adaptive_sampler.stats()
    data_parts.extend([
        f"dataset={il_dataset_id}",
        f"adaptive_pool_coverage={sampler_summary.get('pool_coverage', 0.0):.3f}",
    ])
    data_context = (
        "Data: " + " | ".join(data_parts)
    )
    logger.set_run_context(f"{plot_run_context} | {data_context}")
    early_context_lines = [model_context, data_context]
    if resume_history_summary:
        early_context_lines.append(_format_resume_data_line("Before resume", resume_history_summary))
    early_context_lines.append(run_context)
    logger.set_run_context_lines(early_context_lines)

    def _curated_soft_summary(split_stats):
        if not isinstance(split_stats, dict):
            return None
        entropy = split_stats.get('policy_entropy_mean')
        try:
            effective_moves = float(np.exp(float(entropy))) if entropy is not None else None
        except (TypeError, ValueError, OverflowError):
            effective_moves = None
        return {
            'policy_soft_rate': split_stats.get('policy_multi_move_fraction'),
            'policy_target_entropy': entropy,
            'policy_target_effective_moves': effective_moves,
            'policy_mass_kept_avg': split_stats.get('policy_mass_kept_mean'),
            'policy_multi_move_rows': split_stats.get('policy_multi_move_rows'),
            'unique_policy_positions': split_stats.get('unique_policy_positions'),
        }

    summary_soft_train = _curated_soft_summary(curation_stats.get('train_pool'))
    summary_soft_val = _curated_soft_summary(curation_stats.get('validation_pool'))
    soft_context = (
        'Soft targets: policy and WDL observations aggregated in the immutable dataset; '
        'multi-move share, effective moves and retained policy mass are listed above.'
    )
    current_run_summary = _build_il_run_summary(
        config,
        model_version=model_version,
        start_mode=start_mode,
        source_label=source_label,
        pgn_count=source_count,
        source_count=source_count,
        raw_count=raw_total,
        positions_per_game_count=ppg_total,
        dedup_count=dedup_total,
        train_count=train_final,
        val_count=val_final,
        train_epoch_count=train_epoch_samples,
        total_epoch_count=total_epoch_samples,
        total_pool_count=total_final,
        batch_size=trained_batch_size,
        soft_train=summary_soft_train,
        soft_val=summary_soft_val,
    )
    resume_data_context = None
    if resume_history_summary:
        resume_data_context = (
            "Resume data: "
            f"{_format_resume_data_line('before', resume_history_summary)} -> "
            f"{_format_resume_data_line('after', current_run_summary)}"
        )
    context_lines = [model_context, data_context, soft_context]
    if resume_data_context:
        context_lines.append(resume_data_context)
    context_lines.append(run_context)
    logger.set_run_context(" | ".join(context_lines))
    logger.set_run_context_lines(context_lines)
    logger.set_run_summary_metadata(current_run_summary)
    if resume_history_imported:
        # Refresh the history PNG as soon as the current dataset manifest and
        # loader counts are known, before the next training epoch starts.
        logger.plot()

    il_eval_every = max(1, int(config['imitation_learning'].get('eval_every', 1) or 1))
    non_blocking_transfers = bool(
        config.get('hardware', {}).get('non_blocking_transfers', True)
        and device.type == 'cuda'
    )

    def _maybe_decay_lr_on_plateau(current_epoch_num, improved):
        nonlocal lr_plateau_scale, lr_plateau_bad_epochs, lr_plateau_cooldown_remaining
        nonlocal patience_counter
        if not lr_plateau_enabled:
            return False
        if transfer_post_unfreeze_lr_active:
            return False
        if improved:
            lr_plateau_bad_epochs = 0
            if lr_plateau_cooldown_remaining > 0:
                lr_plateau_cooldown_remaining -= 1
            return False
        if lr_plateau_cooldown_remaining > 0:
            lr_plateau_cooldown_remaining -= 1
            return False

        lr_plateau_bad_epochs += 1
        if lr_plateau_bad_epochs < lr_plateau_patience:
            return False

        old_scale = float(lr_plateau_scale)
        new_scale = max(float(lr_plateau_min_scale), old_scale * float(lr_plateau_factor))
        if new_scale >= old_scale - 1e-12:
            return False

        lr_ratio = new_scale / old_scale
        for group in optimizer.param_groups:
            group['lr'] = float(group.get('lr', 0.0)) * lr_ratio
        lr_plateau_scale = new_scale
        lr_plateau_bad_epochs = 0
        lr_plateau_cooldown_remaining = lr_plateau_cooldown_epochs
        if lr_plateau_reset_patience:
            patience_counter = 0
        print(
            "LR plateau decay: "
            f"scale {old_scale:.3f} -> {new_scale:.3f}, "
            f"lr={optimizer.param_groups[0]['lr']:.2e}, "
            f"patience={'reset' if lr_plateau_reset_patience else 'kept'}"
        )
        if debug_log_file is not None:
            with open(debug_log_file, 'a', encoding='utf-8') as f:
                f.write(
                    f"LR plateau decay at epoch {current_epoch_num}: "
                    f"scale {old_scale:.6g}->{new_scale:.6g}, "
                    f"lr={optimizer.param_groups[0]['lr']:.6g}\n"
                )
        return True

    max_patience = config['imitation_learning'].get('max_patience', 15)
    min_delta = config['imitation_learning']['min_delta']
    total_epochs = config['imitation_learning']['epochs']
    monitor_label = _il_monitor_loss({'total': 0.0}, config['imitation_learning'])[1]
    lr_plateau_enabled = (
        il_scheduler_name != "wsd"
        and bool(config['imitation_learning'].get('lr_plateau_decay', True))
    )
    lr_plateau_patience = _resolve_lr_plateau_patience(
        config['imitation_learning'].get('lr_plateau_patience', 'auto'),
        max_patience,
    )
    if il_scheduler_name == "wsd":
        lr_plateau_patience = wsd_plateau_patience
    lr_plateau_factor = float(config['imitation_learning'].get('lr_plateau_factor', 0.7))
    lr_plateau_factor = max(0.05, min(0.95, lr_plateau_factor))
    lr_plateau_min_scale = float(config['imitation_learning'].get('lr_plateau_min_scale', 0.35))
    lr_plateau_min_scale = max(0.01, min(1.0, lr_plateau_min_scale))
    lr_plateau_cooldown_epochs = max(0, int(config['imitation_learning'].get('lr_plateau_cooldown', 1)))
    lr_plateau_reset_patience = bool(config['imitation_learning'].get('lr_plateau_reset_patience', True))
    lr_plateau_bad_epochs = 0
    lr_plateau_cooldown_remaining = 0
    if start_mode in {"resume", "transfer"}:
        saved_monitor_label = (selected_entry or {}).get("early_stop_monitor")
        if il_scheduler_name == "wsd":
            # WSD best values and plateau references are monitor-specific.
            # Compare labels in both directions before carrying either value.
            monitor_mismatch = (
                start_mode == "transfer"
                or saved_monitor_label is None
                or saved_monitor_label != monitor_label
            )
            if monitor_mismatch:
                best_val_loss = float("inf")
                patience_counter = 0
                scheduler.set_significant_improvement_reference(
                    None,
                    reset_bad_epochs=True,
                )
                print(
                    "WSD monitor changed or is unavailable; resetting the best "
                    "monitor and plateau baseline for the selected validation metric."
                )
        elif monitor_label != "val_loss":
            # Older cosine checkpoints stored raw val_loss as best_val_loss.
            best_val_loss = float("inf")
            patience_counter = 0

    # Training loop
    print("\nStarting training...")
    start_msg = f"mode={start_mode}, epochs={total_epochs}, batch={config['imitation_learning']['batch_size']}"
    if selected_checkpoint is not None and start_mode in {"resume", "transfer"}:
        start_msg += f", checkpoint={selected_checkpoint_label}"
    print(start_msg)
    if debug_enabled:
        print(f"Non-blocking transfers: {'enabled' if non_blocking_transfers else 'disabled'}")
        print(
            f"optimizer_state={'on' if save_optimizer_state else 'off'}, "
            f"history={history_positions}, input_planes={expected_input_planes}"
        )
        print("Debug profiling is active")
    profile_enabled = bool(debug_enabled and il_debug_cfg.get('profile_training', debug_cfg.get('profile_training', False)))
    def _profile_phase_key(epoch_idx):
        if start_mode == "transfer" and transfer_freeze_epochs > 0:
            return "transfer_frozen" if epoch_idx < transfer_freeze_until_epoch else "transfer_unfrozen"
        return "default"

    if debug_enabled:
        print(f"early_stopping(monitor={monitor_label}, patience={max_patience}, min_delta={min_delta})")
    if start_mode == "transfer" and transfer_post_unfreeze_lr is not None:
        print(f"transfer post-unfreeze lr={float(transfer_post_unfreeze_lr):.6g} (manual override)")
    if debug_enabled:
        print(
            f"paths: best={best_model_path}, version_best={version_best_model_path}, "
            f"latest={latest_checkpoint_path}, checkpoints={il_dir}"
        )

    transfer_freeze_active = False
    transfer_freeze_until_epoch = start_epoch + transfer_freeze_epochs
    resume_rng_pending = (
        is_adaptive_sampler
        and start_mode == "resume"
        and isinstance(resume_rng_state, dict)
    )
    if start_mode == "transfer" and transfer_freeze_epochs > 0:
        if transfer_trainable_param_names:
            transfer_trainable_set = set(transfer_trainable_param_names)
            trainable_before = sum(p.numel() for p in model.parameters() if p.requires_grad)
            for param_name, param in model.named_parameters():
                param.requires_grad = param_name in transfer_trainable_set
            trainable_after = sum(p.numel() for p in model.parameters() if p.requires_grad)
            transfer_freeze_active = True
            print(
                "Transfer warmup: frozen trunk active for "
                f"first {transfer_freeze_epochs} epoch(s)."
            )
            print(
                f"  trainable params during warmup: {trainable_after:,}/{trainable_before:,} "
                f"across {len(transfer_trainable_set)} tensors"
            )
        else:
            print(
                "Transfer warmup requested but no changed trainable tensors were detected; "
                "running without freeze."
            )
    elo_config = config.get("elo_estimation", {})
    elo_config_il = build_il_periodic_elo_config(elo_config)
    if elo_config_il.get("use_mcts", False):
        print("Note: IL forces elo_estimation.use_mcts=False for speed.")
    elo_config_il["use_mcts"] = False
    final_elo_config_il, final_elo_config_il_mcts = build_il_final_elo_configs(elo_config)
    final_elo_config_il_mcts_profile = build_final_mcts_elo_configs(elo_config)
    final_il_elo_enabled = True

    elo_coordinator = ILEloCoordinator(
        model=model,
        config=config,
        device=device,
        elo_config_il=elo_config_il,
        logger=logger,
    )
    elo_coordinator.print_startup_summary(verbose=debug_enabled)
    if debug_enabled and final_il_elo_enabled:
        print(
            "Elo final (IL): exact best_model_il Raw NN + MCTS, "
            "levels=auto from Stockfish UCI_Elo, "
            f"cap={final_elo_config_il_mcts.get('adaptive_max_total_games')} games, "
            f"time={float(final_elo_config_il_mcts.get('stockfish_time_limit', 0.0)):.2f}s, "
            "mcts_profile="
            + "/".join(
                str(int(cfg.get("mcts_simulations", 0) or 0))
                for cfg in final_elo_config_il_mcts_profile
            )
        )

    # Compile the tensor-only model+loss objective. Keep ``model`` raw for
    # optimizer/checkpoint identity; the first diagnostic graph uses donation-off.
    _use_compile = config['hardware'].get('use_compile', False)
    eager_model = model
    _compile_strategy = (
        hparam_resolution.get("compile_backend")
        if runtime_profile_used == "compiled"
        else None
    )
    _compiled_train_objective = None
    _compiled_diagnostic_objective = None
    _compiled_evaluation_objective = None

    def _compile_warmup_batch_sizes():
        sizes = []
        for loader in (train_loader, val_loader):
            batch_size = getattr(loader, "batch_size", None)
            try:
                batch_size = int(batch_size)
            except (TypeError, ValueError):
                batch_size = 0
            if batch_size > 0 and batch_size not in sizes:
                sizes.append(batch_size)
            if batch_size > 0 and not loader.drop_last:
                sampler = getattr(loader, "sampler", None)
                try:
                    tail_size = len(sampler) % batch_size
                except (TypeError, ValueError):
                    tail_size = 0
                if tail_size and tail_size not in sizes:
                    sizes.append(tail_size)
        if not sizes:
            sizes.append(1)
        return sizes

    def _maybe_compile_model(current_model, reason_label="startup"):
        nonlocal _compile_strategy
        nonlocal _compiled_train_objective, _compiled_diagnostic_objective
        nonlocal _compiled_evaluation_objective
        _compiled_train_objective = None
        _compiled_diagnostic_objective = None
        _compiled_evaluation_objective = None
        if not _use_compile:
            return current_model
        if not torch.cuda.is_available():
            if args.require_compile:
                raise RuntimeError("--require-compile lost access to CUDA before model compilation.")
            print("⚠️ torch.compile pominięty: CUDA niedostępna")
            return current_model

        configure_torch_compile_cache(torch, device, "il_learner")

        # Important for transfer warmup → unfreeze.
        # Without resetting Dynamo, a new compile call may still reuse guards/
        # cached graphs specialized for the previously frozen parameter set.
        torch._dynamo.reset()

        compile_failures = []
        def _try_compile(backend_name):
            try:
                train_objective, diagnostic_objective, evaluation_objective = (
                    compile_il_joint_objectives(
                        current_model, config, backend_name=backend_name
                    )
                )
                probe_results = validate_joint_il_compile_path(
                    current_model,
                    train_objective,
                    diagnostic_objective,
                    evaluation_objective,
                    config,
                    device,
                    _compile_warmup_batch_sizes(),
                    use_amp=bool(use_amp and device.type == 'cuda'),
                    use_bfloat16=use_bfloat16,
                )
                return train_objective, diagnostic_objective, evaluation_objective, probe_results
            except Exception as _e:
                compile_failures.append(
                    f"backend={backend_name}: "
                    f"{type(_e).__name__}: {_e}"
                )
                if debug_enabled:
                    print(f"  ✗ backend={backend_name}: {type(_e).__name__}: {_e}")
                return None

        preferred_strategy = _compile_strategy
        if preferred_strategy is not None:
            preferred_label = f"backend={preferred_strategy}"
            if debug_enabled:
                print(f"torch.compile: używam zapamiętanej konfiguracji ({preferred_label}, {reason_label})...")
            compiled = _try_compile(preferred_strategy)
            if compiled is not None:
                (_compiled_train_objective, _compiled_diagnostic_objective,
                 _compiled_evaluation_objective, _) = compiled
                if debug_enabled or args.require_compile:
                    print(f"✓ joint IL model+loss compiled (backend={preferred_strategy}, cached choice)")
                    if _compiled_diagnostic_objective is None:
                        print("✓ train and validation paths validated")
                    else:
                        print("✓ train, validation and donation-off diagnostic paths validated")
                return current_model
            if debug_enabled:
                print("  ⚠️ Zapamiętana konfiguracja torch.compile nie powiodła się, fallback do pełnego testu.")

        warmup_sizes = ", ".join(str(size) for size in _compile_warmup_batch_sizes())
        if debug_enabled:
            print(f"torch.compile: testowanie dostępnych backendów ({reason_label}, warmup_batches=[{warmup_sizes}])...")
        for backend_name in ("default", "cudagraphs"):
            if backend_name == preferred_strategy:
                continue
            compiled = _try_compile(backend_name)
            if compiled is not None:
                (_compiled_train_objective, _compiled_diagnostic_objective,
                 _compiled_evaluation_objective, probe_results) = compiled
                _compile_strategy = backend_name
                if debug_enabled or args.require_compile:
                    print(f"✓ joint IL model+loss compiled (backend={backend_name}, Inductor={backend_name == 'default'})")
                    if _compiled_diagnostic_objective is None:
                        print("✓ train and validation paths validated")
                    else:
                        print("✓ train, validation and donation-off diagnostic paths validated")
                return current_model

        if args.require_compile:
            compile_details = " | ".join(compile_failures)
            raise RuntimeError(
                "--require-compile could not compile the joint IL model+loss "
                "train/validation paths and any enabled task-gradient diagnostic. "
                "Training was stopped "
                "before entering the next epoch. "
                f"Backend errors: {compile_details}"
            )
        print("⚠️ torch.compile niedostępny dla bieżącej konfiguracji — trening bez kompilacji")
        return current_model

    if (
        device.type == 'cuda'
        and torch.cuda.is_available()
        and str(hparam_resolution.get('source', '')).startswith('auto-')
    ):
        fresh_budget = get_il_cuda_memory_budget(device, config)
        fresh_limit_bytes = min(
            int(hparam_resolution.get('budget_bytes', 0) or 0),
            int(fresh_budget.get('budget_bytes', 0) or 0),
        )
        estimated_peak = int(hparam_resolution.get('estimated_peak_bytes', 0) or 0)
        if not fresh_budget.get('safe') or fresh_limit_bytes <= 0:
            raise RuntimeError(
                "Auto-selected IL batch was not started: current free CUDA memory "
                "no longer meets the safe headroom requirement. Close GPU workloads "
                "and rerun auto-tuning."
            )
        if estimated_peak <= 0 or estimated_peak > fresh_limit_bytes:
            raise RuntimeError(
                "Auto-selected IL batch was not started: its measured peak is "
                f"{estimated_peak} bytes but the fresh safe CUDA cap is {fresh_limit_bytes} bytes. "
                "Close GPU workloads and rerun auto-tuning."
            )
        if runtime_context is None:
            raise RuntimeError(
                "IL runtime CUDA safety context is unavailable for auto-selected parameters."
            )
        runtime_context.enter_context(
            il_cuda_allocator_limit(
                device,
                int(fresh_budget.get('dedicated_vram_bytes', 0) or 0),
                fresh_limit_bytes,
            )
        )
        print(
            "IL auto-selected CUDA allocator cap: "
            f"{fresh_limit_bytes / (1024.0 ** 3):.2f} GiB "
            f"(fresh free headroom "
            f"{int(fresh_budget.get('available_growth_bytes', 0) or 0) / (1024.0 ** 3):.2f} GiB)."
        )

    model = _maybe_compile_model(model)

    def _get_elo_state_for_checkpoint():
        elo_epoch, elo_value = logger.get_latest_estimated_elo_with_epoch()
        elo_metadata = {}
        if elo_value is not None:
            elo_metadata['estimated_elo'] = float(elo_value)
            elo_metadata['last_estimated_elo'] = float(elo_value)
            elo_metadata['estimated_elo_nn'] = float(elo_value)
            elo_metadata['last_estimated_elo_nn'] = float(elo_value)
        if elo_epoch is not None:
            elo_metadata['estimated_elo_epoch'] = int(elo_epoch)
            elo_metadata['estimated_elo_nn_epoch'] = int(elo_epoch)
        return elo_metadata, elo_epoch, elo_value

    training_interrupted = False
    last_epoch_idx = start_epoch - 1
    completed_epochs_this_run = 0
    last_val_losses = None
    last_val_metrics = None
    stability_guard_triggered = False
    stability_guard_message = None

    try:
        for epoch in range(start_epoch, total_epochs):
            last_epoch_idx = epoch
            val_losses = last_val_losses
            val_metrics = last_val_metrics
            should_stop = False
            if transfer_freeze_active and epoch >= transfer_freeze_until_epoch:
                for param in model.parameters():
                    param.requires_grad = True
                transfer_freeze_active = False
                total_trainable_now = sum(p.numel() for p in model.parameters() if p.requires_grad)
                print(
                    f"Transfer warmup finished at epoch {epoch + 1}. "
                    f"Full model unfrozen ({total_trainable_now:,} trainable params)."
                )
                if _use_compile and torch.cuda.is_available():
                    print(
                        "  torch.compile: świeża instancja pełnego modelu + rekompilacja po odmrożeniu — "
                        "to może potrwać chwilę przed startem epoki."
                    )
                    eager_state = {
                        key: tensor.detach().cpu().clone()
                        for key, tensor in eager_model.state_dict().items()
                    }
                    optimizer_state = optimizer.state_dict()
                    scheduler_state = scheduler.state_dict()
                    scaler_state = scaler.state_dict()

                    new_eager_model = create_model(config).to(device)
                    new_eager_model = new_eager_model.to(memory_format=torch.channels_last)
                    new_eager_model.load_state_dict(eager_state, strict=True)
                    for param in new_eager_model.parameters():
                        param.requires_grad = True

                    eager_model = new_eager_model
                    model = eager_model
                    optimizer = _build_optimizer_for_model(model)
                    validate_optimizer_checkpoint(optimizer, optimizer_state)
                    optimizer.load_state_dict(optimizer_state)
                    scheduler = _build_scheduler_for_optimizer(optimizer)
                    scheduler.load_state_dict(scheduler_state)
                    scaler = _build_grad_scaler()
                    if scaler_state:
                        scaler.load_state_dict(scaler_state)

                    elo_coordinator.model = model
                    gc.collect()
                    if device.type == 'cuda':
                        torch.cuda.empty_cache()
                    model = _maybe_compile_model(model, reason_label=f"epoch {epoch + 1} unfreeze")
                    elo_coordinator.model = model
                if transfer_post_unfreeze_lr is not None:
                    _apply_manual_base_lr(optimizer, transfer_post_unfreeze_lr)
                    transfer_post_unfreeze_lr_active = il_scheduler_name != "wsd"
                    print(
                        "  Transfer: applied manual LR after unfreeze: "
                        f"base={float(transfer_post_unfreeze_lr):.6g}"
                        + (
                            "; WSD phases continue from the rebased peak"
                            if il_scheduler_name == "wsd"
                            else "; scheduler remains paused"
                        )
                    )
            elo_coordinator.poll_results()
            print(f"\nEpoch {epoch + 1}/{total_epochs}")
            epoch_lr = optimizer.param_groups[0]['lr']

            phase_key = _profile_phase_key(epoch)
            if is_adaptive_sampler and hasattr(train_sampler, "set_epoch"):
                sampler_phase = "stable"
                if il_scheduler_name == "wsd":
                    if epoch < scheduler.warmup_epochs:
                        sampler_phase = "warmup"
                    elif epoch >= scheduler.active_decay_start_epoch:
                        sampler_phase = "decay"
                train_sampler.set_epoch(epoch, phase=sampler_phase)
            # Profiling synchronizes CUDA repeatedly inside the batch loop. It
            # must stay opt-in because the default path relies on overlapping
            # data transfer and model execution for throughput.
            profile_this_epoch = profile_enabled
            if profile_this_epoch and device.type == 'cuda':
                torch.cuda.synchronize()
            epoch_start_time = time.perf_counter()

            # Train epoch
            if profile_this_epoch and device.type == 'cuda':
                torch.cuda.synchronize()
            train_start_time = time.perf_counter()
            if resume_rng_pending:
                restored_rng = restore_rng_state(resume_rng_state)
                print(
                    "Resume: epoch-boundary RNG state restored "
                    f"({', '.join(restored_rng) or 'no saved RNG domains'})."
                )
                resume_rng_pending = False
            train_losses, train_metrics, train_profile = train_epoch_il(
                model,
                train_loader,
                optimizer,
                scheduler,
                config,
                device,
                scaler,
                epoch=epoch,
                debug_log_file=debug_log_file,
                profile=profile_this_epoch,
                step_scheduler=not transfer_post_unfreeze_lr_active,
                non_blocking_transfer=non_blocking_transfers,
                progress_callback=elo_coordinator.poll_results,
                compiled_train_objective=_compiled_train_objective,
                compiled_diagnostic_objective=_compiled_diagnostic_objective,
                compiled_objective_metadata={
                    "compiled": _compiled_train_objective is not None,
                    "backend": (
                        _compile_strategy
                        if _compiled_train_objective is not None else None
                    ),
                    "mode": (
                        "default"
                        if _compiled_train_objective is not None
                        and _compile_strategy != "cudagraphs"
                        else None
                    ),
                    "dynamic": None,
                },
            )
            if profile_this_epoch and device.type == 'cuda':
                torch.cuda.synchronize()
            train_time = time.perf_counter() - train_start_time
            if profile_this_epoch and train_profile is not None:
                train_time = train_profile['total']

            # Print train losses and metrics
            print(f"Train - Loss: {train_losses['total']:.4f}, "
                  f"Policy: {train_losses['policy']:.4f}, "
                  f"Value: {train_losses['value']:.4f}, "
                  f"LR: {epoch_lr:.2e}")
            if 'optimization_total' in train_losses and 'bn_branch_total' in train_losses:
                model_train_cfg = config.get('model', {}) or {}
                print(
                    "       Auxiliary objective: "
                    f"{train_losses['optimization_total']:.4f} "
                    f"(BN branch {train_losses['bn_branch_total']:.4f} @ "
                    f"{float(model_train_cfg.get('bn_head_loss_weight', 0.8)):.2f}; "
                    f"soft policy CE {train_losses.get('soft_policy_aux', 0.0):.4f} × "
                    f"{float(model_train_cfg.get('soft_policy_loss_weight', 0.25)):.2f})"
                )

            print(f"       📊 Top-1: {train_metrics['policy_top1_acc']:.2%}, "
                  f"Top-3: {train_metrics['policy_top3_acc']:.2%}, "
                  f"MAE: {train_metrics['value_mae']:.4f}")
            if is_adaptive_sampler and 'sampler_sampled_unseen_fraction' in train_metrics:
                print(
                    "       Sampler: "
                    f"fresh {train_metrics['sampler_sampled_unseen_fraction']:.1%} | "
                    f"revisits {train_metrics['sampler_sampled_revisit_fraction']:.1%} | "
                    f"replay-eligible {train_metrics['sampler_sampled_replay_eligible_fraction']:.1%} | "
                    f"mastered soft {train_metrics['sampler_sampled_mastered_soft_fraction']:.1%} | "
                    f"soft targets {train_metrics['sampler_sampled_soft_target_fraction']:.1%} | "
                    f"nominal replay-weight mix {train_metrics['sampler_replay_weight_mix']:.1%}"
                )


            # Evaluate
            is_wsd_final_epoch = (
                il_scheduler_name == "wsd"
                and scheduler.is_last_scheduled_epoch(epoch)
            )
            if (epoch + 1) % il_eval_every == 0 or is_wsd_final_epoch:
                if profile_this_epoch and device.type == 'cuda':
                    torch.cuda.synchronize()
                eval_start_time = time.perf_counter()
                val_losses, val_metrics = evaluate_il(
                    model,
                    val_loader,
                    config,
                    device,
                    non_blocking_transfer=non_blocking_transfers,
                    compiled_evaluation_objective=_compiled_evaluation_objective,
                )
                if profile_this_epoch and device.type == 'cuda':
                    torch.cuda.synchronize()
                eval_time = time.perf_counter() - eval_start_time
                _cleanup_cuda_after_eval(device)

                print(f"Val - Loss: {val_losses['total']:.4f}, "
                      f"Policy: {val_losses['policy']:.4f}, "
                      f"Value: {val_losses['value']:.4f}")

                print(f"     📊 Top-1: {val_metrics['policy_top1_acc']:.2%}, "
                      f"Top-3: {val_metrics['policy_top3_acc']:.2%}, "
                      f"MAE: {val_metrics['value_mae']:.4f}")
                last_val_losses = val_losses
                last_val_metrics = val_metrics


                # Log metrics + periodic Elo estimation.
                estimated_elo = elo_coordinator.evaluate_if_due(epoch + 1)
                logger.log(epoch + 1, train_losses, val_losses, train_metrics, val_metrics, epoch_lr,
                           estimated_elo=estimated_elo)
                completed_epochs_this_run += 1
                logger.plot()
                elo_coordinator.poll_results()

                # Save best model
                current_monitor_loss, current_monitor_label = _il_monitor_loss(
                    val_losses,
                    config['imitation_learning'],
                )
                improvement = best_val_loss - current_monitor_loss
                if il_scheduler_name == "wsd":
                    wsd_plateau_triggered = scheduler.observe_validation(
                        epoch,
                        current_monitor_loss,
                    )
                    improved_this_epoch = (
                        scheduler.last_validation_significant_improvement
                    )
                else:
                    improved_this_epoch = improvement > min_delta
                    wsd_plateau_triggered = False
                is_new_best = should_update_best_monitor_checkpoint(
                    il_scheduler_name,
                    current_monitor_loss,
                    best_val_loss,
                    min_delta,
                )
                if wsd_plateau_triggered:
                    print(
                        "WSD validation plateau: starting final decay "
                        f"at epoch {scheduler.actual_decay_start_epoch + 1}, "
                        "cooldown="
                        f"{scheduler.decay_end_epoch - scheduler.active_decay_start_epoch} "
                        "epochs."
                    )
                if is_new_best:
                    previous_best_val_loss = best_val_loss
                    best_val_loss = current_monitor_loss
                    if improved_this_epoch:
                        patience_counter = 0
                    else:
                        patience_counter += 1

                    print(
                        f"✓ New best model! {current_monitor_label}: {current_monitor_loss:.4f} "
                        f"(improved by {previous_best_val_loss - current_monitor_loss:.4f}, "
                        f"val_loss={val_losses['total']:.4f})"
                    )
                    if il_scheduler_name == "wsd" and not improved_this_epoch:
                        plateau_is_tracking = (
                            scheduler.plateau_patience > 0
                            and scheduler.significant_improvement_reference is not None
                            and epoch >= scheduler.warmup_epochs
                            and epoch < scheduler.decay_start_epoch
                            and scheduler.actual_decay_start_epoch is None
                            and scheduler.plateau_bad_epochs > 0
                        )
                        if plateau_is_tracking:
                            print(
                                "  WSD: strict best saved; this gain is below min_delta "
                                "against the significant-improvement reference, "
                                f"so plateau patience is {scheduler.plateau_bad_epochs}/"
                                f"{scheduler.plateau_patience}."
                            )
                        else:
                            print(
                                "  WSD: strict best saved; min_delta only controls "
                                "plateau timing."
                            )
                    print(f"  📊 Val Top-1: {val_metrics['policy_top1_acc']:.2%}")

                    model_to_save = model
                    elo_metadata, elo_epoch_for_state, elo_for_state = _get_elo_state_for_checkpoint()
                    best_metadata = {
                        'checkpoint_role': 'inference',
                        'checkpoint_schema': 1,
                        'val_policy_loss': val_losses['policy'],
                        'val_value_loss': val_losses['value'],
                        'val_loss': val_losses['total'],
                        'early_stop_monitor': current_monitor_label,
                        'early_stop_monitor_loss': current_monitor_loss,
                        'val_policy_top1': val_metrics['policy_top1_acc'],
                        'val_policy_top3': val_metrics['policy_top3_acc'],
                        'val_value_mae': val_metrics['value_mae'],
                        'history_positions': history_positions,
                        'input_planes': expected_input_planes,
                        'il_dataset': dict(il_dataset_cfg),
                        'il_dataset_id': il_dataset_cfg.get('dataset_id'),
                        'pov_enabled': True,  # 🆕 v4.2
                        'version': model_version,    # 🆕 Track version
                        'model_architecture': model_architecture,
                    }
                    if il_scheduler_name == "wsd":
                        # Preserve the selected validation monitor for inference
                        # catalogs and model comparisons.
                        best_metadata['best_val_loss'] = current_monitor_loss
                    best_metadata.update(elo_metadata)
                    saved_best_path = Path(save_checkpoint(
                        model_to_save,
                        optimizer,
                        epoch,
                        val_losses['total'],
                        str(best_model_path),
                        best_metadata,
                        save_optimizer=False,
                        save_dtype=torch.bfloat16 if use_bfloat16 else None,
                        include_rng_state=False,
                    ))

                    print(f"  💾 Saved inference checkpoint to: {saved_best_path}")
                    size_mb = saved_best_path.stat().st_size / (1024**2)
                    print(f"  📦 Inference payload size: {size_mb:.1f} MB")
                    if version_best_model_path != best_model_path:
                        shutil.copy2(saved_best_path, version_best_model_path)
                        version_best_size_mb = version_best_model_path.stat().st_size / (1024 ** 2)
                        print(
                            f"  💾 Version best updated: {version_best_model_path.name} "
                            f"({version_best_size_mb:.1f} MB)"
                        )
                else:
                    patience_counter += 1
                    if il_scheduler_name == "wsd":
                        if epoch < scheduler.warmup_epochs:
                            print("No improvement during WSD warmup.")
                        elif epoch < scheduler.decay_start_epoch and scheduler.actual_decay_start_epoch is None:
                            if scheduler.plateau_patience:
                                print(
                                    "No improvement. WSD stable validation: "
                                    f"{scheduler.plateau_bad_epochs}/"
                                    f"{scheduler.plateau_patience}"
                                )
                            else:
                                print(
                                    "No improvement during the WSD stable phase. "
                                    "Validation-triggered decay is disabled."
                                )
                        else:
                            print("No improvement during WSD decay.")
                    else:
                        print(f"No improvement. Patience: {patience_counter}/{max_patience}")

                if il_scheduler_name != "wsd":
                    _maybe_decay_lr_on_plateau(epoch + 1, improved_this_epoch)

                # Early stopping
                if il_scheduler_name != "wsd" and patience_counter >= max_patience:
                    print(f"\n🛑 Early stopping triggered!")
                    print(f"Best monitor loss: {best_val_loss:.4f} ({monitor_label})")
                    should_stop = True
            else:
                # Log only training metrics
                logger.log(
                    epoch + 1,
                    train_losses,
                    None,
                    train_metrics,
                    None,
                    epoch_lr,
                    estimated_elo=None,
                )
                completed_epochs_this_run += 1
                elo_coordinator.poll_results()
                eval_time = 0.0

            if il_scheduler_name == "wsd" and scheduler.is_finished:
                print(
                    "WSD cooldown complete after validation. "
                    "Stopping at the terminal zero-LR boundary."
                )
                should_stop = True

            if profile_this_epoch:
                if device.type == 'cuda':
                    torch.cuda.synchronize()
                epoch_total_time = time.perf_counter() - epoch_start_time
                other_time = max(0.0, epoch_total_time - train_time - eval_time)
                profile_lines = _format_il_epoch_profile(
                    epoch + 1,
                    phase_key,
                    train_profile,
                    train_time,
                    eval_time,
                    other_time,
                    epoch_total_time,
                    train_epoch_samples,
                    len(val_loader.dataset) if eval_time > 0.0 else 0,
                )
                _emit_il_profile(
                    profile_lines,
                    debug_log_file=debug_log_file,
                    print_to_console=bool(il_debug_cfg.get('print_profile_to_console', False)),
                )
                if debug_enabled and train_profile is not None:
                    grad_diag = train_profile.get('grad_diag') or {}
                    if grad_diag:
                        grad_msg = (
                            f"[DEBUG] Epoch {epoch + 1} batch#{grad_diag.get('batch_idx', 0) + 1}: "
                            f"grad_tensors={grad_diag.get('grad_tensors', 0)}/{grad_diag.get('trainable_tensors', 0)}, "
                            f"grad_params={grad_diag.get('grad_params', 0):,}/{grad_diag.get('trainable_params', 0):,}"
                        )
                        missing_grad_names = grad_diag.get('missing_grad_names') or []
                        if missing_grad_names:
                            grad_msg += f", missing_sample={missing_grad_names[:4]}"
                        print(grad_msg)

                    if il_debug_cfg.get('log_gpu_memory', debug_cfg.get('log_gpu_memory', False)):
                        mem_msg = (
                            f"[DEBUG] Epoch {epoch + 1} GPU: "
                            f"peak_alloc={train_profile.get('peak_allocated_mb', 0.0):.1f}MB, "
                            f"peak_reserved={train_profile.get('peak_reserved_mb', 0.0):.1f}MB, "
                            f"curr_alloc={train_profile.get('current_allocated_mb', 0.0):.1f}MB, "
                            f"curr_reserved={train_profile.get('current_reserved_mb', 0.0):.1f}MB"
                        )
                        print(mem_msg)

                    if debug_log_file is not None:
                        with open(debug_log_file, 'a', encoding='utf-8') as f:
                            grad_diag = train_profile.get('grad_diag') or {}
                            if grad_diag:
                                f.write(
                                    f"[DEBUG] Epoch {epoch + 1} batch#{grad_diag.get('batch_idx', 0) + 1}: "
                                    f"grad_tensors={grad_diag.get('grad_tensors', 0)}/{grad_diag.get('trainable_tensors', 0)}, "
                                    f"grad_params={grad_diag.get('grad_params', 0):,}/{grad_diag.get('trainable_params', 0):,}, "
                                    f"missing_sample={grad_diag.get('missing_grad_names', [])[:8]}\n"
                                )
                            if il_debug_cfg.get('log_gpu_memory', debug_cfg.get('log_gpu_memory', False)):
                                f.write(
                                    f"[DEBUG] Epoch {epoch + 1} GPU: "
                                    f"peak_alloc={train_profile.get('peak_allocated_mb', 0.0):.1f}MB, "
                                    f"peak_reserved={train_profile.get('peak_reserved_mb', 0.0):.1f}MB, "
                                    f"curr_alloc={train_profile.get('current_allocated_mb', 0.0):.1f}MB, "
                                    f"curr_reserved={train_profile.get('current_reserved_mb', 0.0):.1f}MB\n"
                                )

            # Save one rolling checkpoint per version for exact resume.
            model_to_save = model
            elo_metadata, elo_epoch_for_state, elo_for_state = _get_elo_state_for_checkpoint()
            latest_metadata = {
                'optimizer_policy': il_optimizer_name,
                'normuon_axis': il_normuon_axis,
                'il_scheduler_name': il_scheduler_name,
                'history_positions': history_positions,
                'input_planes': expected_input_planes,
                'training_batch_size': trained_batch_size,
                'il_dataset': dict(il_dataset_cfg),
                'pov_enabled': True,  # 🆕 v4.2
                'version': model_version,
                'startup_mode': start_mode,
                'model_architecture': model_architecture,
                'history_csv': logger.csv_path.name,
            }
            if il_scheduler_name == "wsd":
                # Keep the monitor identity even when this epoch skips validation,
                # so a resume can safely retain its strict best and plateau baseline.
                latest_metadata['early_stop_monitor'] = monitor_label
            if val_losses is not None:
                latest_monitor_loss, latest_monitor_label = _il_monitor_loss(
                    val_losses,
                    config['imitation_learning'],
                )
                latest_metadata.update({
                    'val_loss': val_losses['total'],
                    'val_policy_loss': val_losses['policy'],
                    'val_value_loss': val_losses['value'],
                    'early_stop_monitor': latest_monitor_label,
                    'early_stop_monitor_loss': latest_monitor_loss,
                })
            if val_metrics is not None:
                latest_metadata.update({
                    'val_policy_top1': val_metrics['policy_top1_acc'],
                    'val_policy_top3': val_metrics['policy_top3_acc'],
                    'val_value_mae': val_metrics['value_mae'],
                })
            latest_metadata.update(_adaptive_sampler_checkpoint_state())
            latest_metadata.update(elo_metadata)
            saved_latest_path = Path(save_checkpoint(
                model_to_save,
                optimizer,
                epoch,
                train_losses['total'],
                str(latest_checkpoint_path),
                latest_metadata,
                save_optimizer=save_optimizer_state,
                # Adaptive resumes keep model weights aligned with saved
                # optimizer moments; best/export checkpoints may stay compressed.
                save_dtype=(
                    None
                    if is_adaptive_sampler
                    else (torch.bfloat16 if use_bfloat16 else None)
                ),
                extra_state=build_runtime_state(
                    scheduler=scheduler,
                    scaler=scaler,
                    best_val_loss=best_val_loss,
                    patience_counter=patience_counter,
                    estimated_elo=elo_for_state,
                    estimated_elo_epoch=elo_epoch_for_state,
                ),
            ))

            latest_size_mb = saved_latest_path.stat().st_size / (1024 ** 2)
            print(f"💾 Latest checkpoint updated: {saved_latest_path.name} ({latest_size_mb:.1f} MB)")

            if should_stop:
                break

            # Cleanup
            if (epoch + 1) % 5 == 0:
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    except ILTrainingStabilityError as exc:
        training_interrupted = True
        stability_guard_triggered = True
        stability_guard_message = str(exc)
        print(f"\n{exc}")
        if latest_checkpoint_path.exists():
            print(
                "IL training stopped before checkpointing this epoch. "
                f"The existing latest checkpoint was not modified: {latest_checkpoint_path}."
            )
        else:
            print("IL training stopped before checkpointing this epoch; no latest checkpoint exists yet.")
    except KeyboardInterrupt:
        training_interrupted = True
        print("\nCtrl+C detected. Attempting graceful shutdown...")

    elo_coordinator.shutdown(interrupted=training_interrupted)

    if stability_guard_triggered:
        raise ILTrainingStabilityError(stability_guard_message)

    # Final plot
    logger.plot()

    min_interrupt_final_elo_epochs = 10 if start_mode == "new" else 1
    skip_interrupt_final_elo = bool(
        training_interrupted
        and completed_epochs_this_run < min_interrupt_final_elo_epochs
    )
    if skip_interrupt_final_elo:
        if start_mode == "new":
            print(
                "Ctrl+C before 10 completed epochs from scratch; "
                "skipping final IL MCTS Elo checks."
            )
        else:
            print("Ctrl+C happened before any epoch finished; skipping final IL Elo checks.")

    logged_epoch_values = []
    for logged_epoch in getattr(logger, "iterations", []) or []:
        try:
            logged_epoch_values.append(int(logged_epoch))
        except (TypeError, ValueError):
            pass
    final_completed_epoch = max(
        1,
        max(logged_epoch_values) if logged_epoch_values else max(0, int(start_epoch or 0)),
    )
    final_best_elo_result = {}
    if final_il_elo_enabled and not skip_interrupt_final_elo:
        best_elo_model, best_elo_label = _load_il_model_for_final_elo(
            best_model_path,
            config,
            device,
            fallback_model=model,
        )
        if best_elo_model is not None:
            best_checkpoint_loaded = best_elo_label != "current model"
            best_checkpoint_epoch = None
            if best_checkpoint_loaded:
                try:
                    checkpoint_metadata = load_checkpoint_metadata(best_model_path, base_dir=base_dir)
                    checkpoint_epoch = checkpoint_metadata.get("epoch")
                    if checkpoint_epoch is not None:
                        checkpoint_epoch = int(checkpoint_epoch)
                        if checkpoint_epoch >= 0:
                            best_checkpoint_epoch = checkpoint_epoch + 1
                except (AttributeError, OSError, TypeError, ValueError, RuntimeError) as exc:
                    print(f"Final IL checkpoint epoch unavailable: {exc}")
            evaluation_epoch = (
                best_checkpoint_epoch
                if best_checkpoint_epoch is not None
                else final_completed_epoch
            )
            final_model_label = f"best IL: {best_elo_label}" if best_checkpoint_loaded else "current model"
            final_marker_label = "Best IL final Elo" if best_checkpoint_loaded else "Current IL final Elo"
            if best_checkpoint_loaded and best_checkpoint_epoch is None:
                final_marker_label += " (checkpoint epoch unavailable)"
            final_note_label = "Best IL final Elo" if best_checkpoint_loaded else "Current IL final Elo"
            print("\n" + "=" * 88)
            print("Final best IL strength check")
            print(f"Checkpoint: {best_elo_label}")
            print(
                "Fresh evaluation: Raw NN, then final-only MCTS profile "
                + "/".join(
                    str(int(cfg.get("mcts_simulations", 0) or 0))
                    for cfg in final_elo_config_il_mcts_profile
                )
            )
            print("=" * 88)
            final_best_elo_results = []
            final_best_mode_plan = [(final_elo_config_il, "Raw NN")]
            final_best_mode_plan.extend(
                (
                    mode_cfg,
                    f"MCTS @{int(mode_cfg.get('mcts_simulations', 0) or 0)}",
                )
                for mode_cfg in final_elo_config_il_mcts_profile
            )
            for mode_cfg, mode_suffix in final_best_mode_plan:
                mode_marker = f"{final_marker_label} {mode_suffix}"
                final_best_elo_result = _run_il_final_elo(
                    model=best_elo_model,
                    config=config,
                    device=device,
                    elo_config=mode_cfg,
                    logger=logger,
                    epoch_num=evaluation_epoch,
                    model_label=f"{final_model_label} {mode_suffix}",
                    marker_label=mode_marker,
                    interrupted=training_interrupted,
                    checkpoint_path=best_model_path if best_checkpoint_loaded else None,
                )
                final_best_elo_results.append(final_best_elo_result)
                if final_best_elo_result.get("cancelled"):
                    break
                if final_best_elo_result.get("estimated_elo") is not None:
                    if mode_suffix == "Raw NN" and best_checkpoint_epoch is not None:
                        logger.record_best_final_elo(
                            best_checkpoint_epoch,
                            final_best_elo_result["estimated_elo"],
                        )
                    logger.append_final_note(
                        f"{final_note_label} {mode_suffix}: "
                        f"{int(round(float(final_best_elo_result['estimated_elo'])))}"
                    )
                    logger.plot()
            successful_final_modes = [
                (mode_suffix, result)
                for (_, mode_suffix), result in zip(final_best_mode_plan, final_best_elo_results)
                if result.get("estimated_elo") is not None
            ]
            if successful_final_modes:
                print("\n" + "-" * 88)
                print("Final best IL results")
                for mode_suffix, result in successful_final_modes:
                    elo_value = int(round(float(result["estimated_elo"])))
                    uncertainty = ""
                    if result.get("elo_std_error") is not None:
                        uncertainty = f" +/-{float(result['elo_std_error']):.1f} SE"
                    ci95 = result.get("elo_ci95")
                    if isinstance(ci95, (list, tuple)) and len(ci95) == 2:
                        uncertainty += f", approx. 95% CI {ci95[0]}-{ci95[1]}"
                    print(f"  {mode_suffix:<8} {elo_value:>5}{uncertainty}")
                nn_result = next(
                    (result for label, result in successful_final_modes if label == "Raw NN"),
                    None,
                )
                if nn_result is not None:
                    nn_elo = float(nn_result["estimated_elo"])
                    for mode_suffix, result in successful_final_modes:
                        if not mode_suffix.startswith("MCTS"):
                            continue
                        mcts_elo = float(result["estimated_elo"])
                        print(
                            f"  {mode_suffix} gain over Raw NN: "
                            f"{mcts_elo - nn_elo:+.0f} Elo"
                        )
                print("-" * 88)
            final_best_elo_result = next(
                (r for r in final_best_elo_results if r.get("estimated_elo") is not None),
                final_best_elo_results[-1] if final_best_elo_results else {},
            )

    if training_interrupted:
        if (
            not skip_interrupt_final_elo
            and final_best_elo_result.get("estimated_elo") is None
        ):
            final_elo_result = final_best_elo_result or {}
            ran_current_final_elo = False
            if final_elo_result.get("estimated_elo") is None and not final_elo_result.get("cancelled"):
                ran_current_final_elo = True
                current_results = []
                for mode_cfg, mode_suffix in (
                    (final_elo_config_il, "NN"),
                    (final_elo_config_il_mcts, "MCTS"),
                ):
                    final_elo_result = _run_il_final_elo(
                        model=model,
                        config=config,
                        device=device,
                        elo_config=mode_cfg,
                        logger=logger,
                        epoch_num=final_completed_epoch,
                        model_label=f"current model {mode_suffix}",
                        marker_label=f"Ctrl+C final Elo {mode_suffix}",
                        interrupted=True,
                    )
                    current_results.append(final_elo_result)
                    if final_elo_result.get("cancelled"):
                        break
                final_elo_result = next(
                    (r for r in current_results if r.get("estimated_elo") is not None),
                    current_results[-1] if current_results else {},
                )
            if ran_current_final_elo and final_elo_result.get("estimated_elo") is not None:
                logger.append_final_note(
                    f"Ctrl+C final Elo: {int(round(float(final_elo_result['estimated_elo'])))}"
                )
                logger.plot()
        cleanup_interrupted_log_csv(_LAST_RUN_LOG_CSV, _LAST_RUN_LOG_PNG, "IL")
        print("IL training stopped gracefully.")
        return

    print("\nTraining complete.")
    print(f"Best monitor loss: {best_val_loss:.4f} ({monitor_label})")
    print(f"Best model: {best_model_path}")
    print(f"Checkpoints: {il_dir}")
    print(f"Logs: {logs_dir}")
    if debug_log_file:
        print(f"Debug log: {debug_log_file}")


def main(argv=None):
    with ExitStack() as runtime_context:
        return _main_impl(argv, runtime_context)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        cleanup_interrupted_log_csv(_LAST_RUN_LOG_CSV, _LAST_RUN_LOG_PNG, "IL")
        print("\nCtrl+C detected. IL training stopped gracefully.")
    except Exception as exc:
        if _is_fatal_cuda_error(exc):
            print(
                "\nFatal CUDA error detected during IL training. "
                "This usually means the Windows/NVIDIA driver reset the CUDA context "
                "(for example after display sleep/wake or device change)."
            )
            print(
                "The current Python process cannot safely recover this CUDA context. "
                "Use the latest completed-epoch checkpoint to resume."
            )
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(90)
        raise
