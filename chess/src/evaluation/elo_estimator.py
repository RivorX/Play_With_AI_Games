"""
Elo Estimation via Stockfish matches

Plays fast games against Stockfish at various UCI_Elo levels
and computes the model's estimated Elo from match results.

Uses python-chess's chess.engine module for Stockfish communication.
Auto-downloads Stockfish if not found on the system.
"""

import contextlib
import hashlib
import io
import math
import os
import platform
import subprocess
import shutil
import stat
import threading
import time
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch
from tqdm import tqdm

try:
    import urllib.request
    _HAS_URLLIB = True
except ImportError:
    _HAS_URLLIB = False

# Imports are resolved at runtime (script_dir-based sys.path setup in train_il.py)
from src.models.data.registry import get_input_encoder
from src.models.data.se_cnn_v9.helpers import move_to_index
from src.inference.prediction import (
    model_supports_policy_only,
    predict_raw,
    predict_raw_policy,
)
from src.mcts.search import (
    MultiGameBatchMCTS,
    _EVAL_OPENING_LINES,
    _EVAL_OPENING_SUITE_ID,
    _board_position_key,
)
from src.mcts.single_game import SingleGameMCTS
from src.mcts.session import SearchSession
from src.game import backend as native_chess
from src.evaluation.central_inference import CentralInferenceSession, snapshot_model_state_cpu
from src.evaluation.elo_rating import (
    LADDER_RATING_PROTOCOL,
    elo_fit_diagnostics as _elo_fit_diagnostics,
    local_performance_rating as _local_performance_rating,
    performance_rating as _performance_rating,
)
from src.evaluation.elo_schedule import AdaptiveEloSchedule, build_stockfish_elo_levels


_MCTS_LIGHT_COUNT_FIELDS = (
    "nn_fresh_evaluations",
    "nn_cache_hits",
    "nn_deduplicated_evaluations",
    "nn_unknown_rows",
    "mcts_duplicate_leaf_selections",
    "inherited_leaf_evaluations",
    "exact_leaf_evaluations",
    "dynamic_budget_initial_budget",
    "dynamic_budget_transferred_in",
    "dynamic_budget_extra_simulations_used",
    "dynamic_budget_saved_simulations",
    "dynamic_budget_earned_credit",
    "dynamic_budget_spent_credit",
    "dynamic_budget_stable_checkpoints",
    "dynamic_budget_fresh_floor",
    "dynamic_budget_distinct_new_leaf_evaluations",
    "actual_fresh_simulations",
)
_MCTS_LIGHT_FLOAT_FIELDS = (
    "dynamic_budget_uncertainty_score",
    "dynamic_budget_uncertainty_rank",
    "dynamic_budget_q_gap",
    "dynamic_budget_score_gap",
)
_MCTS_LIGHT_BATCH_COUNT_FIELDS = (
    "dynamic_budget_pool_total",
    "dynamic_budget_pool_used",
    "dynamic_budget_pool_unused",
    "dynamic_budget_pool_overrun",
)


def _accumulate_mcts_light_metadata(state: dict, metadata: dict):
    """Aggregate cheap per-root work counters without enabling diagnostics."""
    aggregate = state.setdefault("mcts_light_metadata", {
        "searches": 0,
        "counts": {},
        "count_coverage": {},
        "floats": {},
        "float_coverage": {},
        "early_stopped": 0,
        "early_stop_coverage": 0,
        "stop_reasons": {},
        "provenance_complete": None,
        "provenance_coverage": 0,
        "batches": 0,
        "batch_counts": {},
        "batch_count_coverage": {},
    })
    aggregate["searches"] += 1
    for key in _MCTS_LIGHT_COUNT_FIELDS:
        value = metadata.get(key)
        if value is None or isinstance(value, bool):
            continue
        try:
            number = int(value)
        except (TypeError, ValueError, OverflowError):
            continue
        aggregate["counts"][key] = aggregate["counts"].get(key, 0) + number
        aggregate["count_coverage"][key] = aggregate["count_coverage"].get(key, 0) + 1
    row_sources = metadata.get("row_sources")
    if isinstance(row_sources, (list, tuple)):
        source_fields = {
            "fresh_nn": "nn_fresh_evaluations",
            "cache_hit": "nn_cache_hits",
            "deduplicated": "nn_deduplicated_evaluations",
            "unknown": "nn_unknown_rows",
        }
        for source, field in source_fields.items():
            if metadata.get(field) is None:
                if source == "unknown":
                    rows = sum(
                        str(value).strip().lower() not in {"fresh_nn", "cache_hit", "deduplicated"}
                        for value in row_sources
                    )
                else:
                    rows = sum(str(value).strip().lower() == source for value in row_sources)
                aggregate["counts"][field] = aggregate["counts"].get(field, 0) + rows
                aggregate["count_coverage"][field] = aggregate["count_coverage"].get(field, 0) + 1
    for key in _MCTS_LIGHT_FLOAT_FIELDS:
        value = metadata.get(key)
        if value is None:
            continue
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if math.isfinite(number):
            aggregate["floats"][key] = aggregate["floats"].get(key, 0.0) + number
            aggregate["float_coverage"][key] = aggregate["float_coverage"].get(key, 0) + 1
    early = metadata.get("dynamic_budget_early_stopped")
    if isinstance(early, bool):
        aggregate["early_stopped"] += int(early)
        aggregate["early_stop_coverage"] += 1
    reason = metadata.get("dynamic_budget_stop_reason")
    if reason is not None:
        reason = str(reason)
        aggregate["stop_reasons"][reason] = aggregate["stop_reasons"].get(reason, 0) + 1
    complete = metadata.get("nn_provenance_complete")
    if isinstance(complete, bool):
        aggregate["provenance_coverage"] += 1
        aggregate["provenance_complete"] = (
            complete if aggregate["provenance_complete"] is None
            else aggregate["provenance_complete"] and complete
        )


def _accumulate_mcts_batch_metadata(state: dict, metadata: dict):
    """Record batch-scoped ledger values once, not once per returned root."""
    aggregate = state.setdefault("mcts_light_metadata", {
        "searches": 0, "counts": {}, "count_coverage": {}, "floats": {},
        "float_coverage": {}, "early_stopped": 0, "early_stop_coverage": 0,
        "stop_reasons": {}, "provenance_complete": None, "provenance_coverage": 0,
        "batches": 0, "batch_counts": {}, "batch_count_coverage": {},
    })
    aggregate["batches"] += 1
    for key in _MCTS_LIGHT_BATCH_COUNT_FIELDS:
        value = metadata.get(key)
        if value is None or isinstance(value, bool):
            continue
        try:
            number = int(value)
        except (TypeError, ValueError, OverflowError):
            continue
        aggregate["batch_counts"][key] = aggregate["batch_counts"].get(key, 0) + number
        aggregate["batch_count_coverage"][key] = aggregate["batch_count_coverage"].get(key, 0) + 1


def _merge_mcts_light_metadata(total: dict, game_metadata: dict | None):
    if not isinstance(game_metadata, dict):
        return
    total["searches"] = total.get("searches", 0) + int(game_metadata.get("searches", 0) or 0)
    total.setdefault("counts", {})
    total.setdefault("count_coverage", {})
    total.setdefault("floats", {})
    total.setdefault("float_coverage", {})
    for key, value in (game_metadata.get("counts") or {}).items():
        total["counts"][key] = total["counts"].get(key, 0) + int(value)
    for key, value in (game_metadata.get("count_coverage") or {}).items():
        total["count_coverage"][key] = total["count_coverage"].get(key, 0) + int(value)
    for key, value in (game_metadata.get("floats") or {}).items():
        total["floats"][key] = total["floats"].get(key, 0.0) + float(value)
    for key, value in (game_metadata.get("float_coverage") or {}).items():
        total["float_coverage"][key] = total["float_coverage"].get(key, 0) + int(value)
    total["batches"] = total.get("batches", 0) + int(game_metadata.get("batches", 0) or 0)
    total.setdefault("batch_counts", {})
    total.setdefault("batch_count_coverage", {})
    for key, value in (game_metadata.get("batch_counts") or {}).items():
        total["batch_counts"][key] = total["batch_counts"].get(key, 0) + int(value)
    for key, value in (game_metadata.get("batch_count_coverage") or {}).items():
        total["batch_count_coverage"][key] = total["batch_count_coverage"].get(key, 0) + int(value)
    total["early_stopped"] = total.get("early_stopped", 0) + int(game_metadata.get("early_stopped", 0) or 0)
    total["early_stop_coverage"] = total.get("early_stop_coverage", 0) + int(game_metadata.get("early_stop_coverage", 0) or 0)
    total["provenance_coverage"] = total.get("provenance_coverage", 0) + int(game_metadata.get("provenance_coverage", 0) or 0)
    if game_metadata.get("provenance_complete") is False:
        total["provenance_complete"] = False
    elif game_metadata.get("provenance_complete") is True and total.get("provenance_complete") is None:
        total["provenance_complete"] = True
    for key, value in (game_metadata.get("stop_reasons") or {}).items():
        reasons = total.setdefault("stop_reasons", {})
        reasons[key] = reasons.get(key, 0) + int(value)


def _finalize_mcts_light_metadata(aggregate: dict, search_count: int) -> dict:
    """Return exact totals only when every root reported that field."""
    output = {"searches": int(search_count)}
    counts = aggregate.get("counts", {})
    coverage = aggregate.get("count_coverage", {})
    for key in _MCTS_LIGHT_COUNT_FIELDS:
        output[key] = counts.get(key) if coverage.get(key, 0) == search_count and search_count else None
    floats = aggregate.get("floats", {})
    float_coverage = aggregate.get("float_coverage", {})
    for key in _MCTS_LIGHT_FLOAT_FIELDS:
        output[key] = (
            floats[key] / search_count
            if float_coverage.get(key, 0) == search_count and search_count
            else None
        )
    output["dynamic_budget_early_stopped"] = (
        aggregate.get("early_stopped", 0)
        if aggregate.get("early_stop_coverage", 0) == search_count and search_count
        else None
    )
    output["dynamic_budget_stop_reasons"] = (
        dict(aggregate.get("stop_reasons", {}))
        if len(aggregate.get("stop_reasons", {})) > 0 else None
    )
    output["nn_provenance_complete"] = (
        aggregate.get("provenance_complete")
        if aggregate.get("provenance_coverage", 0) == search_count and search_count
        else None
    )
    batch_counts = aggregate.get("batch_counts", {})
    batch_coverage = aggregate.get("batch_count_coverage", {})
    covered_batches = [batch_coverage.get(key, 0) for key in _MCTS_LIGHT_BATCH_COUNT_FIELDS]
    ledger_batches = min(covered_batches) if covered_batches and min(covered_batches) > 0 else None
    output["dynamic_budget_pool_ledger_batches"] = ledger_batches
    output["mcts_search_batch_count"] = int(aggregate.get("batches", 0) or 0)
    output["dynamic_budget_pool_scope"] = "per_search_batch_sum"
    for key in _MCTS_LIGHT_BATCH_COUNT_FIELDS:
        output[key] = (
            batch_counts.get(key)
            if ledger_batches is not None and batch_coverage.get(key, 0) == ledger_batches else None
        )
    return output


def _native_board(board):
    """Explicit Stockfish/python-chess -> native model boundary."""
    if isinstance(board, native_chess.Board):
        return board
    return native_chess.board_from_fen(board.fen())


def _python_move(move):
    if move is None or isinstance(move, chess.Move):
        return move
    return chess.Move.from_uci(native_chess.move_uci(move))


def _build_elo_mcts_config(config: dict, elo_config: dict | None = None) -> dict:
    """Build deterministic MCTS settings for Stockfish Elo checks."""
    elo_mcts_config = dict(config or {})
    rl_config = dict(elo_mcts_config.get('reinforcement_learning', {}) or {})
    elo_config = dict(elo_config or {})
    budget_mode = str(elo_config.get('mcts_budget_mode', 'simulations')).strip().lower()
    if budget_mode not in {'simulations', 'time'}:
        budget_mode = 'simulations'
    rl_config.pop('mcts_budget_mode', None)
    rl_config.pop('mcts_move_time_seconds', None)
    if 'mcts_gumbel_root_schedule' in elo_config:
        rl_config['mcts_gumbel_root_schedule'] = elo_config[
            'mcts_gumbel_root_schedule'
        ]
    inference_config = dict(elo_mcts_config.get('inference', {}) or {})
    efficiency_feedback_enabled = elo_config.get(
        'search_efficiency_feedback_enabled',
        inference_config.get('search_efficiency_feedback_enabled', False),
    )
    if type(efficiency_feedback_enabled) is not bool:
        raise ValueError('inference.search_efficiency_feedback_enabled must be true or false')
    inference_config['search_efficiency_feedback_enabled'] = efficiency_feedback_enabled
    dynamic_strategy = str(
        elo_config.get(
            'mcts_dynamic_budget_strategy',
            rl_config.get('mcts_dynamic_budget_strategy', 'feedback'),
        ) or 'feedback'
    ).strip().lower()
    # Standalone manual evaluation may opt into the configured per-root
    # adaptive budget. Training/final Elo builders omit this key and therefore
    # retain strict fixed-simulation comparisons by default. An inference E
    # opt-in may activate feedback only when no explicit Elo override exists.
    if budget_mode == 'simulations':
        dynamic_budget_enabled = bool(
            elo_config.get('mcts_dynamic_budget_enabled', False)
            or (
                efficiency_feedback_enabled
                and 'mcts_dynamic_budget_enabled' not in elo_config
                and dynamic_strategy == 'feedback'
            )
        )
    else:
        # Time-mode MCTS keeps the legacy fixed timed path unless E was
        # explicitly opted in and no explicit dynamic-budget disable exists.
        dynamic_budget_enabled = bool(
            efficiency_feedback_enabled
            and dynamic_strategy == 'feedback'
            and elo_config.get('mcts_dynamic_budget_enabled', True)
        )
    rl_config['mcts_dynamic_budget_enabled'] = dynamic_budget_enabled
    rl_config['mcts_dynamic_budget_strategy'] = dynamic_strategy
    rl_config['eval_mcts_dynamic_budget_enabled'] = False
    elo_mcts_config['reinforcement_learning'] = rl_config
    inference_config['budget_mode'] = budget_mode
    if budget_mode == 'time':
        inference_config['move_time_seconds'] = float(
            elo_config.get(
                'mcts_move_time_seconds',
                inference_config.get('move_time_seconds', 0.2),
            )
        )
    else:
        inference_config.pop('move_time_seconds', None)
    elo_mcts_config['inference'] = inference_config
    return elo_mcts_config


def _resolve_player_input_contract(model, config: dict):
    """Resolve the input encoder from the loaded model, not a stale run config."""
    model_cfg = config.get("model", {}) or {}
    model_spec = getattr(model, "model_spec", None)
    input_spec = model_spec.get("input_spec", {}) if isinstance(model_spec, dict) else {}
    encoder_id = str(
        input_spec.get("encoder_id")
        or model_cfg.get("input_encoder_id", "planes_history_v1")
    )
    history_positions = int(
        input_spec.get("history_positions", model_cfg.get("history_positions", 0))
    )
    input_encoder = get_input_encoder(encoder_id)
    repetition_plane_mode = "unknown"
    if encoder_id == "planes_history_v2":
        repetition_plane_mode = input_encoder.resolve_repetition_plane_mode(
            model_spec=model_spec if isinstance(model_spec, dict) else None,
            model_config=model_cfg,
        )
    return input_encoder, history_positions, repetition_plane_mode


def _encode_player_history_pair(
    input_encoder,
    board,
    repetition_plane_mode: str,
    repetition_count: int,
):
    """Encode a stored history frame with the checkpoint's repetition contract."""
    if repetition_plane_mode == "exact":
        return input_encoder.encode_pair(
            board,
            repetition_count=int(repetition_count),
        )
    return input_encoder.encode_pair(board)


def _encode_player_current_position(
    input_encoder,
    board,
    *,
    flip_perspective: bool,
    repetition_plane_mode: str,
    repetition_count: int,
):
    """Encode the current frame without reinterpreting legacy/unknown specs."""
    if repetition_plane_mode == "exact":
        return input_encoder.encode(
            board,
            flip_perspective=flip_perspective,
            repetition_count=int(repetition_count),
        )
    return input_encoder.encode(board, flip_perspective=flip_perspective)


# ---------------------------------------------------------------------------
# Stockfish auto-download
# ---------------------------------------------------------------------------

# Default Stockfish version to download
_SF_VERSION = "stockfish-windows-x86-64-avx2"  # Most modern Windows CPUs
_SF_TAG = "sf_17.1"  # GitHub release tag
_SF_REPO = "official-stockfish/Stockfish"


def _available_cpu_count() -> int:
    """Best-effort count of CPUs actually available to this process."""
    try:
        process_cpu_count = getattr(os, "process_cpu_count", None)
        if callable(process_cpu_count):
            value = process_cpu_count()
            if value is not None:
                return max(1, int(value))
    except Exception:
        pass

    try:
        if hasattr(os, "sched_getaffinity"):
            return max(1, len(os.sched_getaffinity(0)))
    except Exception:
        pass

    if platform.system().lower() == "windows":
        try:
            import ctypes

            current_process = ctypes.windll.kernel32.GetCurrentProcess()
            process_mask = ctypes.c_size_t()
            system_mask = ctypes.c_size_t()
            ok = ctypes.windll.kernel32.GetProcessAffinityMask(
                current_process,
                ctypes.byref(process_mask),
                ctypes.byref(system_mask),
            )
            if ok:
                mask_value = int(process_mask.value)
                if mask_value > 0:
                    return max(1, mask_value.bit_count())
        except Exception:
            pass

    return max(1, int(os.cpu_count() or 1))


def _format_worker_game_counts(counts: list[int]) -> str:
    if not counts:
        return "none"

    total = int(sum(counts))
    active_counts = [int(count) for count in counts if int(count) > 0]
    active = len(active_counts)
    if active_counts:
        avg_games = total / max(1, active)
        min_games = min(active_counts)
        max_games = max(active_counts)
    else:
        avg_games = 0.0
        min_games = 0
        max_games = 0

    preview_limit = 32
    preview_parts = [f"w{idx:02d}={int(count)}" for idx, count in enumerate(counts[:preview_limit])]
    if len(counts) > preview_limit:
        preview_parts.append(f"...+{len(counts) - preview_limit} workers")

    return (
        f"total={total}, active={active}/{len(counts)}, "
        f"avg={avg_games:.1f}, min={min_games}, max={max_games}, "
        f"counts=[{', '.join(preview_parts)}]"
    )


def _get_stockfish_download_info() -> tuple[str, str]:
    """
    Return (download_url, expected_binary_name) for the current platform.
    Supports Windows, Linux, macOS (x86_64 + ARM).
    """
    system = platform.system().lower()
    machine = platform.machine().lower()

    tag = _SF_TAG
    base = f"https://github.com/{_SF_REPO}/releases/download/{tag}"

    if system == "windows":
        if "64" in machine or machine in ("amd64", "x86_64"):
            name = "stockfish-windows-x86-64-avx2"
        else:
            name = "stockfish-windows-x86-64"  # fallback
        return f"{base}/{name}.zip", f"{name}/stockfish/{name}.exe"

    elif system == "linux":
        if machine in ("x86_64", "amd64"):
            name = "stockfish-linux-x86-64-avx2"
        elif "aarch64" in machine or "arm" in machine:
            name = "stockfish-linux-aarch64"
        else:
            name = "stockfish-linux-x86-64"
        return f"{base}/{name}.tar", f"{name}/stockfish/{name}"

    elif system == "darwin":
        if "arm" in machine or machine == "aarch64":
            name = "stockfish-macos-m1-apple-silicon"
        else:
            name = "stockfish-macos-x86-64-avx2"
        return f"{base}/{name}.tar", f"{name}/stockfish/{name}"

    else:
        raise RuntimeError(f"Unsupported platform: {system} / {machine}")


def _download_stockfish(dest_dir: Path) -> Path:
    """
    Download Stockfish binary to dest_dir and return the path to the executable.
    Uses only stdlib (urllib) - no extra dependencies.
    """
    if not _HAS_URLLIB:
        raise RuntimeError("urllib not available - cannot auto-download Stockfish.")

    url, inner_path = _get_stockfish_download_info()
    archive_name = url.rsplit("/", 1)[-1]
    is_zip = archive_name.endswith(".zip")

    dest_dir.mkdir(parents=True, exist_ok=True)

    print(f"  \u2b07\ufe0f  Downloading Stockfish from {url} ...")
    # Download to memory
    req = urllib.request.Request(url, headers={"User-Agent": "ChessAI-EloEstimator/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = resp.read()
    print(f"  \u2705 Downloaded {len(data) / 1024 / 1024:.1f} MB")

    # Extract
    if is_zip:
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            zf.extractall(dest_dir)
    else:
        # .tar file
        import tarfile
        with tarfile.open(fileobj=io.BytesIO(data)) as tf:
            tf.extractall(dest_dir)

    binary_path = dest_dir / inner_path
    if not binary_path.exists():
        # Try to locate any stockfish binary in extracted files
        for p in dest_dir.rglob("stockfish*"):
            if p.is_file() and p.stat().st_size > 1_000_000:  # > 1MB = likely binary
                binary_path = p
                break

    if not binary_path.exists():
        raise FileNotFoundError(
            f"Could not locate Stockfish binary after extraction. "
            f"Expected: {dest_dir / inner_path}"
        )

    # Make executable on Unix
    if platform.system().lower() != "windows":
        binary_path.chmod(binary_path.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)

    print(f"  \u2705 Stockfish ready: {binary_path}")
    return binary_path


def find_stockfish_executable(configured_path: str = "stockfish") -> str | None:
    """Find the game engine without starting a process or downloading it."""
    # 1. Explicit absolute/relative path
    p = Path(configured_path)
    if p.is_file():
        return str(p)

    # 2. On system PATH?
    found = shutil.which(configured_path)
    if found:
        return found

    # 3. Project-local cache
    # chess/engines/ lives next to chess/scripts/, chess/src/, etc.
    script_dir = Path(__file__).resolve().parent
    chess_dir = Path(__file__).resolve().parents[2]
    engines_dir = chess_dir / "engines"

    # Look for existing cached binary
    if engines_dir.exists():
        for candidate in engines_dir.rglob("stockfish*"):
            if candidate.is_file() and candidate.stat().st_size > 1_000_000:
                return str(candidate)
    return None


@lru_cache(maxsize=8)
def _stockfish_executable_digest(path: str, size: int, modified_ns: int) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as engine_file:
        for chunk in iter(lambda: engine_file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stockfish_executable_sha256(path: str) -> str | None:
    try:
        executable = Path(path).resolve(strict=True)
        info = executable.stat()
        return _stockfish_executable_digest(str(executable), info.st_size, info.st_mtime_ns)
    except OSError:
        return None


def stockfish_nodes_per_move(config: dict) -> int:
    nodes = config.get("stockfish_nodes_per_move", 0)
    if nodes is None:
        return 0
    if isinstance(nodes, bool) or not isinstance(nodes, int) or nodes < 0:
        raise ValueError("stockfish_nodes_per_move must be a non-negative integer")
    return nodes


def stockfish_opening_lines(config: dict) -> tuple[tuple[str, ...], ...]:
    if not bool(config.get("paired_openings_enabled", True)):
        return ()
    try:
        max_plies = max(0, int(config.get("paired_openings_max_plies", 8) or 0))
    except (TypeError, ValueError):
        max_plies = 8
    if max_plies == 0:
        return ()
    return tuple(dict.fromkeys(tuple(line[:max_plies]) for line in _EVAL_OPENING_LINES))


def ensure_stockfish(configured_path: str = "stockfish") -> str:
    """Find Stockfish locally, downloading it only when no executable is found."""
    found = find_stockfish_executable(configured_path)
    if found is not None:
        return found
    engines_dir = Path(__file__).resolve().parents[2] / "engines"

    print("  Stockfish not found - downloading automatically...")
    try:
        binary = _download_stockfish(engines_dir)
        return str(binary)
    except Exception as e:
        print(f"  \u26a0\ufe0f  Failed to auto-download Stockfish: {e}")
        return configured_path  # Return original (will fail later with friendly message)


# ---------------------------------------------------------------------------
# AI move selection (raw network or MCTS)
# ---------------------------------------------------------------------------

class _ModelPlayer:
    """Thin wrapper that picks moves using raw network or MCTS."""

    def __init__(
        self,
        model,
        config,
        device,
        use_mcts: bool = False,
        simulations: int = 100,
        graph_runner=None,
    ):
        self.model = model
        self.config = config
        self.device = device
        self.use_mcts = use_mcts
        self.simulations = simulations
        self.graph_runner = graph_runner
        (
            self.input_encoder,
            self.history_positions,
            self.repetition_plane_mode,
        ) = _resolve_player_input_contract(model, config)
        self.use_amp = bool(
            config.get('hardware', {}).get('use_amp', True) and device.type == 'cuda'
        )
        self.amp_dtype = (
            torch.bfloat16
            if config.get('hardware', {}).get('use_bfloat16', False)
            else torch.float16
        )
        self._supports_policy_only = model_supports_policy_only(model)
        # Pre-encoded native history; python-chess remains only on the
        # Stockfish boundary and each past board is encoded exactly once.
        self.board_history: list[tuple[np.ndarray, np.ndarray]] = []
        self._current_native_board = None
        self._position_counts: dict[bytes, int] = {}
        # MCTS instance (lazy init)
        self.mcts = None
        if use_mcts:
            self.mcts = SingleGameMCTS(model, config, device)

    def reset(self):
        self.board_history = []
        self._current_native_board = None
        self._position_counts = {}
        if self.mcts is not None:
            self.mcts.reset_tree()

    def close(self):
        if self.mcts is not None:
            self.mcts.close()
        self.board_history = []
        self._current_native_board = None
        self._position_counts = {}

    def _ensure_current_position_count(self, native_board):
        key = _board_position_key(native_board)
        if not self._position_counts:
            self._position_counts[key] = 1
        return max(0, int(self._position_counts.get(key, 0)) - 1)

    def record_state(self, board: chess.Board):
        """Call BEFORE making a move to keep board history."""
        native_board = self._current_native_board
        if native_board is None:
            native_board = _native_board(board)
            self._current_native_board = native_board
        repetition_count = self._ensure_current_position_count(native_board)
        if self.mcts is not None:
            self.mcts.update_history(
                native_board,
                repetition_count=repetition_count,
            )
        if self.history_positions <= 0:
            return
        self.board_history.append(
            _encode_player_history_pair(
                self.input_encoder,
                native_board,
                self.repetition_plane_mode,
                repetition_count,
            )
        )
        max_keep = self.history_positions
        if len(self.board_history) > max_keep:
            self.board_history = self.board_history[-max_keep:]

    def _build_input_tensor(
        self,
        board: native_chess.Board,
        repetition_count: int,
    ) -> np.ndarray:
        """Build (C, 8, 8) input tensor including history planes."""
        flip_history = (board.turn == native_chess.BLACK)
        history = self.board_history[-self.history_positions:] if self.history_positions else []
        history_tensors = [
            black_pov if flip_history else white_pov
            for white_pov, black_pov in history
        ]
        current = _encode_player_current_position(
            self.input_encoder,
            board,
            flip_perspective=flip_history,
            repetition_plane_mode=self.repetition_plane_mode,
            repetition_count=repetition_count,
        )
        return self.input_encoder.stack_history(
            current,
            history_tensors,
            self.history_positions,
        )

    @torch.inference_mode()
    def best_move(self, board: chess.Board) -> chess.Move | None:
        """Return the best legal move (raw network or MCTS)."""
        if self.use_mcts and self.mcts is not None:
            return self._best_move_mcts(board)
        else:
            return self._best_move_raw(board)
    
    def _best_move_raw(self, board: chess.Board) -> chess.Move | None:
        """Raw network only (fast)."""
        native_board = self._current_native_board
        if native_board is None:
            native_board = _native_board(board)
            self._current_native_board = native_board
        repetition_count = self._ensure_current_position_count(native_board)
        inp = self._build_input_tensor(native_board, repetition_count)
        t = (
            torch.from_numpy(inp)
            .unsqueeze(0)
            .to(self.device, memory_format=torch.channels_last)
        )
        if self.graph_runner is not None:
            policy_logits, _ = predict_raw(
                self.model,
                t,
                use_amp=self.use_amp,
                amp_dtype=self.amp_dtype,
                graph_runner=self.graph_runner,
                model_kwargs={"apply_log_softmax": False},
            )
        else:
            policy_logits = predict_raw_policy(
                self.model,
                t,
                use_amp=self.use_amp,
                amp_dtype=self.amp_dtype,
                policy_only=self._supports_policy_only,
            )

        policy = policy_logits.squeeze(0).float().cpu().numpy()
        best_move = None
        best_score = -float('inf')
        for move in native_chess.legal_moves(native_board):
            idx = move_to_index(move, native_board)
            if idx is not None and 0 <= idx < len(policy) and policy[idx] > best_score:
                best_score = policy[idx]
                best_move = move
        return _python_move(best_move)
    
    def _best_move_mcts(self, board: chess.Board) -> chess.Move | None:
        """MCTS search (slower but stronger)."""
        native_board = self._current_native_board
        if native_board is None:
            native_board = _native_board(board)
            self._current_native_board = native_board
        self._ensure_current_position_count(native_board)
        search_result = self.mcts.search(
            native_board,
            self.simulations,
            position_counts=self._position_counts,
            repetition_known=True,
            include_diagnostics=False,
        )
        if not search_result:
            return self._best_move_raw(board)  # Fallback
        return _python_move(search_result.selected_move)

    def on_move_played(self, move: chess.Move):
        """Keep MCTS tree synchronized with the actual played move."""
        native_move = native_chess.move_from_uci(move.uci())
        if self._current_native_board is not None:
            native_chess.apply_move(self._current_native_board, native_move)
            key = _board_position_key(self._current_native_board)
            self._position_counts[key] = int(self._position_counts.get(key, 0)) + 1
            if self.mcts is not None:
                self.mcts.advance_root(
                    native_move,
                    board=self._current_native_board,
                    position_counts=self._position_counts,
                    repetition_known=True,
                )


class _BatchedModelPlayer:
    """Batch model-side move selection across many independent Elo games."""

    def __init__(self, model, config, device, use_mcts: bool = False, simulations: int = 100):
        self.model = model
        self.config = config
        self.device = device
        self.use_mcts = use_mcts
        self.simulations = simulations
        inference_config = config.get("inference", {}) or {}
        self.mcts_budget_mode = str(
            inference_config.get("budget_mode", "simulations")
        ).strip().lower()
        self.mcts_time_limit_seconds = (
            float(inference_config.get("move_time_seconds", 0.2))
            if self.mcts_budget_mode == "time"
            else None
        )
        (
            self.input_encoder,
            self.history_positions,
            self.repetition_plane_mode,
        ) = _resolve_player_input_contract(model, config)
        self.use_amp = bool(
            config.get('hardware', {}).get('use_amp', True) and device.type == 'cuda'
        )
        self.amp_dtype = (
            torch.bfloat16
            if config.get('hardware', {}).get('use_bfloat16', False)
            else torch.float16
        )
        self._supports_policy_only = model_supports_policy_only(model)
        self.multi_mcts = MultiGameBatchMCTS(model, config, device) if use_mcts else None

    def create_state(self) -> dict:
        return {
            "board_history": [],
            "native_board": None,
            "position_counts": {},
            "mcts_search_calls": 0,
            "mcts_fresh_simulations": 0,
            "search_session": (
                SearchSession(self.multi_mcts, tree_key=object())
                if self.multi_mcts is not None
                else None
            ),
        }

    def reset_state(self, state: dict):
        session = state.get("search_session")
        if session is not None:
            session.clear()
        state["board_history"] = []
        state["native_board"] = None
        state["position_counts"] = {}
        state["mcts_search_calls"] = 0
        state["mcts_fresh_simulations"] = 0

    @staticmethod
    def close_state(state: dict):
        session = state.get("search_session")
        if session is not None:
            try:
                session.close()
            finally:
                state["search_session"] = None

    @staticmethod
    def _ensure_current_position_count(state, native_board):
        counts = state.setdefault("position_counts", {})
        key = _board_position_key(native_board)
        if not counts:
            counts[key] = 1
        return max(0, int(counts.get(key, 0)) - 1)

    def record_state(self, state: dict, board: chess.Board):
        native_board = state.get("native_board")
        if native_board is None:
            native_board = _native_board(board)
            state["native_board"] = native_board
        repetition_count = self._ensure_current_position_count(state, native_board)
        if self.history_positions <= 0:
            return
        history = state.setdefault("board_history", [])
        history.append(
            _encode_player_history_pair(
                self.input_encoder,
                native_board,
                self.repetition_plane_mode,
                repetition_count,
            )
        )
        max_keep = self.history_positions
        if len(history) > max_keep:
            state["board_history"] = history[-max_keep:]

    def _build_input_tensor(self, board: chess.Board, state: dict) -> np.ndarray:
        use_black_pov = board.turn == native_chess.BLACK
        history = state.get("board_history", [])
        recent_history = history[-self.history_positions:] if self.history_positions else []
        history_tensors = [
            hist_entry[1] if use_black_pov else hist_entry[0]
            for hist_entry in recent_history
        ]
        repetition_count = self._ensure_current_position_count(state, board)
        current = _encode_player_current_position(
            self.input_encoder,
            board,
            flip_perspective=use_black_pov,
            repetition_plane_mode=self.repetition_plane_mode,
            repetition_count=repetition_count,
        )
        return self.input_encoder.stack_history(
            current,
            history_tensors,
            self.history_positions,
        )

    @torch.inference_mode()
    def best_moves(self, boards: list[chess.Board], states: list[dict]) -> list[chess.Move | None]:
        if not boards:
            return []
        native_boards = []
        for board, state in zip(boards, states):
            native_board = state.get("native_board")
            if native_board is None:
                native_board = _native_board(board)
                state["native_board"] = native_board
            self._ensure_current_position_count(state, native_board)
            native_boards.append(native_board)
        if self.use_mcts and self.multi_mcts is not None:
            moves = self._best_moves_mcts(native_boards, states)
        else:
            moves = self._best_moves_raw(native_boards, states)
        return [_python_move(move) for move in moves]

    def _best_moves_raw(self, boards: list[chess.Board], states: list[dict]) -> list[chess.Move | None]:
        inputs = np.stack(
            [self._build_input_tensor(board, state) for board, state in zip(boards, states)],
            axis=0,
        )
        tensors = torch.from_numpy(inputs).to(
            self.device,
            memory_format=torch.channels_last,
            non_blocking=True,
        )
        policy_logits = predict_raw_policy(
            self.model,
            tensors,
            use_amp=self.use_amp,
            amp_dtype=self.amp_dtype,
            policy_only=self._supports_policy_only,
        )

        policy_batch = policy_logits.float().cpu().numpy()
        moves: list[chess.Move | None] = []
        for row_idx, board in enumerate(boards):
            best_move = None
            best_score = -float('inf')
            policy = policy_batch[row_idx]
            for move in native_chess.legal_moves(board):
                idx = move_to_index(move, board)
                if idx is not None and 0 <= idx < len(policy) and policy[idx] > best_score:
                    best_score = policy[idx]
                    best_move = move
            moves.append(best_move)
        return moves

    def _best_moves_mcts(self, boards: list[chess.Board], states: list[dict]) -> list[chess.Move | None]:
        game_states = []
        for board, state in zip(boards, states):
            session = state.get("search_session")
            if session is None:
                raise RuntimeError("MCTS-enabled Elo game is missing its search session")
            repetition_known = True
            game_states.append(session.make_state(
                board,
                board_history=state.get("board_history", []),
                position_counts=state.get("position_counts"),
                repetition_known=repetition_known,
            ))

        search_results = self.multi_mcts.search_results_many(
            game_states,
            num_simulations=self.simulations,
            add_root_noise=False,
            include_diagnostics=False,
            budget_mode=self.mcts_budget_mode,
            time_limit_seconds=self.mcts_time_limit_seconds,
        )
        if states and search_results:
            batch_metadata = next(
                (
                    getattr(item, "metadata", {}) or {}
                    for item in search_results
                    if isinstance(getattr(item, "metadata", None), dict)
                ),
                {},
            )
            _accumulate_mcts_batch_metadata(states[0], batch_metadata)

        moves: list[chess.Move | None] = []
        raw_fallback_indices: list[int] = []
        for idx, search_result in enumerate(search_results):
            state = states[idx]
            gs = game_states[idx]
            state["search_session"].commit(gs)
            if search_result:
                moves.append(search_result.selected_move)
                state["mcts_search_calls"] = int(
                    state.get("mcts_search_calls", 0) or 0
                ) + 1
                metadata = getattr(search_result, "metadata", {}) or {}
                _accumulate_mcts_light_metadata(state, metadata)
                fresh_simulations = metadata.get(
                    "actual_fresh_simulations",
                    metadata.get("fresh_simulations_used", 0),
                )
                try:
                    fresh_simulations = max(0, int(fresh_simulations or 0))
                except (TypeError, ValueError, OverflowError):
                    fresh_simulations = 0
                state["mcts_fresh_simulations"] = int(
                    state.get("mcts_fresh_simulations", 0) or 0
                ) + fresh_simulations
            else:
                moves.append(None)
                raw_fallback_indices.append(idx)

        if raw_fallback_indices:
            fallback_moves = self._best_moves_raw(
                [boards[idx] for idx in raw_fallback_indices],
                [states[idx] for idx in raw_fallback_indices],
            )
            for idx, move in zip(raw_fallback_indices, fallback_moves):
                moves[idx] = move

        return moves

    def on_move_played(self, state: dict, move: chess.Move):
        native_move = native_chess.move_from_uci(move.uci())
        native_board = state.get("native_board")
        if native_board is not None:
            native_chess.apply_move(native_board, native_move)
            key = _board_position_key(native_board)
            counts = state.setdefault("position_counts", {})
            counts[key] = int(counts.get(key, 0)) + 1
        if self.multi_mcts is None:
            return
        session = state.get("search_session")
        if session is None or native_board is None:
            return
        session.advance(
            native_move,
            board=native_board,
            board_history=state.get("board_history", []),
            position_counts=state.get("position_counts"),
            repetition_known=True,
        )


# ---------------------------------------------------------------------------
# Main estimator
# ---------------------------------------------------------------------------

class EloEstimator:
    """
    Estimate model Elo by playing rapid games against Stockfish.

    Stockfish must be installed and its path provided (or on PATH).
    Uses UCI_LimitStrength + UCI_Elo for calibrated opponent levels.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        config: dict,
        device: torch.device,
        stockfish_path: str = "stockfish",
        stop_event=None,
        elo_config: dict | None = None,
    ):
        self.model = model
        self.elo_config = dict(elo_config or {})
        self.config = _build_elo_mcts_config(config, self.elo_config)
        self.elo_config.setdefault(
            'search_efficiency_feedback_enabled',
            bool(
                (self.config.get('inference', {}) or {}).get(
                    'search_efficiency_feedback_enabled', False
                )
            ),
        )
        self.elo_config.setdefault(
            'mcts_dynamic_budget_enabled',
            bool(
                (self.config.get('reinforcement_learning', {}) or {}).get(
                    'mcts_dynamic_budget_enabled', False
                )
            ),
        )
        self.elo_config.setdefault(
            "mcts_gumbel_root_schedule",
            str(
                (self.config.get("reinforcement_learning", {}) or {}).get(
                    "mcts_gumbel_root_schedule", "standard"
                )
            ),
        )
        self.device = device
        self.stockfish_path = stockfish_path
        self.stop_event = stop_event
        self._opening_lines = stockfish_opening_lines(self.elo_config)
        self._error_counters: dict[str, int] = {}
        self._error_samples: dict[str, str] = {}
        self._thread_local = threading.local()
        self._worker_engines: list[chess.engine.SimpleEngine] = []
        self._worker_engines_lock = threading.Lock()
        self._batched_engine_pool = deque()
        self._batched_engine_pool_lock = threading.Lock()
        self._capped_games_lock = threading.Lock()
        self._capped_games = 0
        self._central_inference_session = None
        self._local_cancel_event = threading.Event()
        self._printed_central_mcts_clients = False
        self._last_elo_batch_stats: dict | None = None
        self._raw_nn_cuda_graph_runner = None
        self._raw_nn_cuda_graph_status = {
            "requested": bool(self.elo_config.get("raw_nn_cuda_graph", False)),
            "active": False,
            "reason": "not_started",
            "stats": {},
        }

    def _is_cancelled(self) -> bool:
        return self._local_cancel_event.is_set() or (self.stop_event is not None and self.stop_event.is_set())

    def _request_cancel(self):
        self._local_cancel_event.set()
        if self.stop_event is not None:
            with contextlib.suppress(Exception):
                self.stop_event.set()

    def _log_limited(self, key: str, message: str):
        """Log noisy worker errors with suppression after N repeats."""
        limit = int(self.elo_config.get("max_error_logs_per_type", 8) or 8)
        limit = max(1, min(100, limit))

        count = int(self._error_counters.get(key, 0)) + 1
        self._error_counters[key] = count
        if count == 1:
            self._error_samples[key] = str(message)
        if count <= limit:
            print(message)
            return
        if count == (limit + 1):
            print(f"  Warning: {key}: too many repeats, suppressing further logs.")

    def _stockfish_popen_kwargs(self):
        """Build process kwargs for Stockfish engine launches."""
        kwargs = {}
        if platform.system().lower() != "windows":
            return kwargs

        flags = 0
        if bool(self.elo_config.get("stockfish_hide_window", True)):
            flags |= int(getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000))

        priority = str(self.elo_config.get("stockfish_priority", "below_normal")).strip().lower()
        if priority in {"idle", "low"}:
            flags |= int(getattr(subprocess, "IDLE_PRIORITY_CLASS", 0x00000040))
        elif priority in {"below", "below_normal", "background"}:
            flags |= int(getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000))
        elif priority in {"normal", "default", ""}:
            pass
        else:
            # Unknown value -> keep safe default (below-normal background engine).
            flags |= int(getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000))

        if flags:
            kwargs["creationflags"] = flags
        return kwargs

    def _configure_stockfish_engine(self, engine: chess.engine.SimpleEngine, level: int):
        """Apply UCI options for a Stockfish worker before a game/level batch."""
        options = {"UCI_LimitStrength": True, "UCI_Elo": int(level)}

        threads_raw = self.elo_config.get("stockfish_threads", 1)
        try:
            threads = max(1, int(threads_raw))
        except (TypeError, ValueError):
            threads = 1
        if "Threads" in engine.options:
            options["Threads"] = int(threads)

        hash_raw = self.elo_config.get("stockfish_hash_mb", 64)
        try:
            hash_mb = max(1, int(hash_raw))
        except (TypeError, ValueError):
            hash_mb = 64
        if "Hash" in engine.options:
            options["Hash"] = int(hash_mb)

        engine.configure(options)

    def _resolve_stockfish_threads(self) -> int:
        try:
            return max(1, int(self.elo_config.get("stockfish_threads", 1) or 1))
        except (TypeError, ValueError):
            return 1

    def _resolve_stockfish_hash_mb(self) -> int:
        try:
            return max(1, int(self.elo_config.get("stockfish_hash_mb", 64) or 64))
        except (TypeError, ValueError):
            return 64

    def _resolve_workers(self, requested_workers: int, total_games: int) -> int:
        """
        Resolve worker count with optional training-friendly CPU reservation.
        """
        cpu_total = _available_cpu_count()
        stockfish_threads = self._resolve_stockfish_threads()
        try:
            requested = int(requested_workers or 0)
        except (TypeError, ValueError):
            requested = 0
        if requested <= 0:
            try:
                reserve_auto = int(self.elo_config.get("auto_worker_reserve_cpus", 2) or 0)
            except (TypeError, ValueError):
                reserve_auto = 2
            reserve_auto = max(0, min(cpu_total - 1, reserve_auto))
            available_threads = max(1, cpu_total - reserve_auto)
            requested = max(1, available_threads // stockfish_threads)

        effective = max(1, requested)
        prioritize_training = bool(self.elo_config.get("prioritize_training", False))

        if prioritize_training:
            reserve_loader = 0
            if bool(self.elo_config.get("reserve_dataloader_workers", True)):
                reserve_loader = int(self.config.get("hardware", {}).get("num_workers", 0) or 0)
                reserve_loader = max(0, reserve_loader)

            free_threads = max(1, cpu_total - reserve_loader)
            free_util = float(self.elo_config.get("free_threads_utilization", 1.0) or 1.0)
            free_util = max(0.10, min(1.00, free_util))
            cap_threads = max(1, int(free_threads * free_util))
            cap = max(1, cap_threads // stockfish_threads)

            effective = min(effective, cap)

            if effective < requested:
                print(
                    "  Info: Elo workers capped for training priority: "
                    f"{requested} -> {effective} "
                    f"(cpu={cpu_total}, free={free_threads}, util={free_util:.2f}, "
                    f"reserved_loader={reserve_loader})."
                )

        effective = min(effective, max(1, int(total_games)))
        return max(1, effective)

    def _start_central_inference_for_elo(self, workers: int):
        if self._central_inference_session is not None:
            return self._central_inference_session
        session = CentralInferenceSession(
            config=self.config,
            device=self.device,
            workers=workers,
            model_state=snapshot_model_state_cpu(self.model),
            options=self.elo_config,
            option_prefix="eval_elo",
            model_label="learner",
            rank_base=730000,
        )
        session.start()
        self._central_inference_session = session
        print(f"  Info: Elo central inference: {session.describe()}")
        return session

    def _stop_central_inference_for_elo(self):
        session = self._central_inference_session
        self._central_inference_session = None
        if session is not None:
            session.close()

    def _prepare_raw_nn_cuda_graph(
        self,
        *,
        use_mcts: bool,
        central_inference_enabled: bool,
        batch_model_moves: bool,
        workers: int,
    ):
        """Capture the opt-in batch-one raw-NN graph before game workers start."""
        requested = bool(self.elo_config.get("raw_nn_cuda_graph", False))
        if self._raw_nn_cuda_graph_runner is not None:
            status = self._raw_nn_cuda_graph_status
            stats = self._raw_nn_cuda_graph_runner.stats
            status["stats"] = stats
            status["active"] = int(stats.get("replays", 0) or 0) > 0
            status["reason"] = "active" if status["active"] else str(
                stats.get("last_fallback_reason") or status.get("reason", "capture_not_active")
            )
            return
        if requested and self._raw_nn_cuda_graph_status.get("reason") != "not_started":
            return
        status = {
            "requested": requested,
            "active": False,
            "reason": "disabled",
            "stats": {},
        }
        self._raw_nn_cuda_graph_status = status
        self._raw_nn_cuda_graph_runner = None
        if not requested:
            return
        if use_mcts or central_inference_enabled or (batch_model_moves and workers > 1):
            status["reason"] = "not_independent_raw_nn"
            return
        architecture_id = str(
            getattr(
                self.model,
                "architecture_id",
                (self.config.get("model", {}) or {}).get("architecture_id", ""),
            )
        )
        if architecture_id not in {"se_cnn_v9", "nested_cnn_v10"}:
            status["reason"] = "unsupported_architecture"
            return
        if self.device.type != "cuda" or not torch.cuda.is_available():
            status["reason"] = "cuda_unavailable"
            return
        if bool(getattr(self.model, "training", False)):
            status["reason"] = "model_not_in_eval_mode"
            return
        try:
            if next(self.model.parameters()).device != self.device:
                status["reason"] = "model_device_mismatch"
                return
        except (AttributeError, StopIteration, TypeError):
            status["reason"] = "model_has_no_parameters"
            return

        try:
            from src.inference.cuda_graph_forward import CUDAGraphForwardRunner

            use_amp = bool(
                self.config.get("hardware", {}).get("use_amp", True)
                and self.device.type == "cuda"
            )
            amp_dtype = (
                torch.bfloat16
                if self.config.get("hardware", {}).get("use_bfloat16", False)
                else torch.float16
            )
            runner = CUDAGraphForwardRunner(
                self.model,
                self.device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                exact_batch_sizes=(1,),
                min_capture_observations=1,
                max_entries=1,
            )
            self._raw_nn_cuda_graph_runner = runner
            # Use the normal encoder and tensor layout so capture sees the
            # exact input contract the independent game players will replay.
            warm_player = _ModelPlayer(
                self.model,
                self.config,
                self.device,
                use_mcts=False,
                graph_runner=runner,
            )
            try:
                if not self._is_cancelled():
                    warm_player.best_move(chess.Board())
            finally:
                warm_player.close()
            stats = runner.stats
            status["stats"] = stats
            status["active"] = int(stats.get("replays", 0) or 0) > 0
            status["reason"] = "active" if status["active"] else str(
                stats.get("last_fallback_reason") or "capture_not_active"
            )
            if not status["active"]:
                runner.clear()
                self._raw_nn_cuda_graph_runner = None
        except Exception as exc:
            runner = self._raw_nn_cuda_graph_runner
            if runner is not None:
                with contextlib.suppress(Exception):
                    runner.clear()
            self._raw_nn_cuda_graph_runner = None
            status["reason"] = f"prewarm_failed:{type(exc).__name__}"

    def _close_raw_nn_cuda_graph(self):
        runner = self._raw_nn_cuda_graph_runner
        if runner is None:
            return
        try:
            stats = runner.stats
            self._raw_nn_cuda_graph_status["stats"] = stats
            self._raw_nn_cuda_graph_status["active"] = (
                int(stats.get("replays", 0) or 0) > 0
            )
            if self._raw_nn_cuda_graph_status["active"]:
                self._raw_nn_cuda_graph_status["reason"] = "active"
            runner.clear()
        finally:
            self._raw_nn_cuda_graph_runner = None

    def _build_central_remote_model_for_thread(self):
        session = self._central_inference_session
        if not session:
            return None
        return session.remote_model_for_current_thread()

    def _resolve_central_client_groups(self, workers: int, task_count: int) -> tuple[int, list[int]]:
        workers = max(1, int(workers))
        task_count = max(1, int(task_count))
        raw_groups = self.elo_config.get("eval_elo_central_client_groups", "auto")
        if isinstance(raw_groups, str) and raw_groups.strip().lower() == "auto":
            try:
                target_active = max(
                    1,
                    int(self.elo_config.get("eval_elo_central_target_active_games_per_client", 4) or 4),
                )
            except (TypeError, ValueError):
                target_active = 4
            try:
                min_groups = max(1, int(self.elo_config.get("eval_elo_central_min_client_groups", 2) or 2))
            except (TypeError, ValueError):
                min_groups = 2
            try:
                max_groups = max(min_groups, int(self.elo_config.get("eval_elo_central_max_client_groups", 4) or 4))
            except (TypeError, ValueError):
                max_groups = max(min_groups, 4)
            desired_groups = int(math.ceil(float(workers) / float(target_active)))
            group_count = max(min_groups, min(max_groups, desired_groups, workers, task_count))
        else:
            try:
                group_count = max(1, int(raw_groups))
            except (TypeError, ValueError):
                group_count = max(1, min(4, workers, task_count))
        group_count = max(1, min(workers, task_count, group_count))
        base = workers // group_count
        extra = workers % group_count
        group_workers = [base + (1 if idx < extra else 0) for idx in range(group_count)]
        return group_count, group_workers

    def _resolve_central_chunk_target(self) -> int:
        try:
            return max(1, int(self.elo_config.get("eval_elo_central_target_chunks_per_group", 2) or 2))
        except (TypeError, ValueError):
            return 2

    def _resolve_central_max_chunk_games(self) -> int:
        try:
            return max(0, int(self.elo_config.get("eval_elo_central_max_chunk_games", 12) or 12))
        except (TypeError, ValueError):
            return 12

    @staticmethod
    def _resolve_central_chunk_size(
        *,
        remaining: int,
        group_count: int,
        group_worker_count: int,
        games_per_worker_chunk: int,
        target_chunks_per_group: int,
        max_chunk_games: int,
    ) -> int:
        remaining = max(0, int(remaining))
        if remaining <= 0:
            return 0
        group_count = max(1, int(group_count))
        group_worker_count = max(1, int(group_worker_count))
        games_per_worker_chunk = max(1, int(games_per_worker_chunk))
        target_chunks_per_group = max(1, int(target_chunks_per_group))

        base_chunk = max(1, group_worker_count * games_per_worker_chunk)
        fair_chunk = max(
            1,
            int(math.ceil(remaining / float(max(1, group_count * target_chunks_per_group)))),
        )
        if remaining >= group_worker_count:
            fair_chunk = max(fair_chunk, group_worker_count)

        chunk_size = min(base_chunk, fair_chunk)
        if max_chunk_games > 0:
            chunk_size = min(chunk_size, int(max_chunk_games))
        return max(1, min(remaining, int(chunk_size)))

    @staticmethod
    def _merge_batched_stats(stats_items: list[dict]) -> dict:
        merged = {
            "model_move_calls": 0,
            "model_move_positions": 0,
            "model_move_time_s": 0.0,
            "stockfish_move_time_s": 0.0,
            "mcts_nn_inference_calls": 0,
            "mcts_nn_inference_batch_items": 0,
            "mcts_search_calls": 0,
            "mcts_fresh_simulations": 0,
            "mcts_avg_simulations_per_move": 0.0,
            "mcts_light_metadata": {},
            "central_inference_requests": 0,
            "central_inference_server_batch_items": 0,
            "central_inference_remote_wait_time": 0.0,
            "central_inference_request_put_time": 0.0,
            "central_inference_server_queue_wait_time": 0.0,
            "central_inference_server_total_time": 0.0,
            "central_inference_server_forward_time": 0.0,
            "central_inference_server_h2d_time": 0.0,
            "central_inference_server_d2h_time": 0.0,
            "worker_game_counts": [],
        }
        for stats in stats_items:
            merged["model_move_calls"] += int(stats.get("model_move_calls", 0) or 0)
            merged["model_move_positions"] += int(stats.get("model_move_positions", 0) or 0)
            merged["model_move_time_s"] += float(stats.get("model_move_time_s", 0.0) or 0.0)
            merged["stockfish_move_time_s"] += float(stats.get("stockfish_move_time_s", 0.0) or 0.0)
            merged["mcts_nn_inference_calls"] += int(stats.get("mcts_nn_inference_calls", 0) or 0)
            merged["mcts_nn_inference_batch_items"] += int(stats.get("mcts_nn_inference_batch_items", 0) or 0)
            merged["mcts_search_calls"] += int(stats.get("mcts_search_calls", 0) or 0)
            merged["mcts_fresh_simulations"] += int(stats.get("mcts_fresh_simulations", 0) or 0)
            _merge_mcts_light_metadata(
                merged["mcts_light_metadata"], stats.get("mcts_light_metadata")
            )
            merged["central_inference_requests"] += int(stats.get("central_inference_requests", 0) or 0)
            merged["central_inference_server_batch_items"] += int(stats.get("central_inference_server_batch_items", 0) or 0)
            merged["central_inference_remote_wait_time"] += float(stats.get("central_inference_remote_wait_time", 0.0) or 0.0)
            merged["central_inference_request_put_time"] += float(stats.get("central_inference_request_put_time", 0.0) or 0.0)
            merged["central_inference_server_queue_wait_time"] += float(stats.get("central_inference_server_queue_wait_time", 0.0) or 0.0)
            merged["central_inference_server_total_time"] += float(stats.get("central_inference_server_total_time", 0.0) or 0.0)
            merged["central_inference_server_forward_time"] += float(stats.get("central_inference_server_forward_time", 0.0) or 0.0)
            merged["central_inference_server_h2d_time"] += float(stats.get("central_inference_server_h2d_time", 0.0) or 0.0)
            merged["central_inference_server_d2h_time"] += float(stats.get("central_inference_server_d2h_time", 0.0) or 0.0)
            merged["worker_game_counts"].extend(list(stats.get("worker_game_counts", []) or []))
        if merged["mcts_search_calls"] > 0:
            merged["mcts_avg_simulations_per_move"] = (
                float(merged["mcts_fresh_simulations"])
                / float(merged["mcts_search_calls"])
            )
        return merged

    def _estimate_central_batched_groups(
        self,
        tasks: list[tuple[int, int, bool]],
        workers: int,
        simulations: int,
        stockfish_time_limit: float,
        max_moves: int,
        stockfish_path: str,
        progress_bar,
    ) -> tuple[list[float], list[float], list[int]]:
        group_count, group_workers = self._resolve_central_client_groups(workers, len(tasks))
        games_per_worker_chunk = max(
            1,
            int(self.elo_config.get("eval_elo_central_games_per_worker_chunk", 4) or 4),
        )
        target_chunks_per_group = self._resolve_central_chunk_target()
        max_chunk_games = self._resolve_central_max_chunk_games()
        pending_tasks = deque(tasks)
        pending_lock = threading.Lock()

        if not self._printed_central_mcts_clients:
            self._printed_central_mcts_clients = True
            target_active = self.elo_config.get("eval_elo_central_target_active_games_per_client", "manual")
            print(
                "  Info: Elo central MCTS clients: "
                f"groups={group_count}, stockfish_workers={workers}, "
                f"active_games/client={group_workers}, "
                f"target_active/client={target_active}, "
                f"games/worker_chunk={games_per_worker_chunk}, "
                f"target_chunks/group={target_chunks_per_group}, "
                f"max_chunk={'auto' if max_chunk_games <= 0 else max_chunk_games}"
            )

        all_opponent_elos: list[float] = []
        all_scores: list[float] = []
        all_game_indices: list[int] = []
        stats_items: list[dict] = []

        def _next_chunk(group_worker_count: int):
            chunk = []
            with pending_lock:
                remaining = len(pending_tasks)
                if remaining <= 0:
                    return chunk
                chunk_size = self._resolve_central_chunk_size(
                    remaining=remaining,
                    group_count=group_count,
                    group_worker_count=group_worker_count,
                    games_per_worker_chunk=games_per_worker_chunk,
                    target_chunks_per_group=target_chunks_per_group,
                    max_chunk_games=max_chunk_games,
                )
                while pending_tasks and len(chunk) < chunk_size:
                    chunk.append(pending_tasks.popleft())
            return chunk

        def _run_group(group_idx: int):
            remote_model = self._build_central_remote_model_for_thread()
            if remote_model is None:
                raise RuntimeError("Central inference session is not available for Elo MCTS group.")
            group_stats = {}

            def _next_group_tasks(group_worker_count: int):
                return _next_chunk(group_worker_count)

            elos, scores, game_indices = self._estimate_batched_games(
                tasks=[],
                workers=group_workers[group_idx],
                use_mcts=True,
                simulations=simulations,
                stockfish_time_limit=stockfish_time_limit,
                max_moves=max_moves,
                stockfish_path=stockfish_path,
                progress_bar=progress_bar,
                model_override=remote_model,
                device_override=torch.device("cpu"),
                stats_out=group_stats,
                next_tasks_fn=_next_group_tasks,
            )
            return elos, scores, game_indices, self._merge_batched_stats([group_stats])

        executor = ThreadPoolExecutor(max_workers=group_count)
        futures = []
        try:
            futures = [executor.submit(_run_group, idx) for idx in range(group_count)]
            for future in as_completed(futures):
                if self._is_cancelled():
                    break
                elos, scores, game_indices, group_stats = future.result()
                all_opponent_elos.extend(elos)
                all_scores.extend(scores)
                all_game_indices.extend(game_indices)
                stats_items.append(group_stats)
        except KeyboardInterrupt:
            self._request_cancel()
            for future in futures:
                future.cancel()
            self._close_worker_engines()
            raise
        finally:
            cancelled = self._is_cancelled()
            if cancelled:
                for future in futures:
                    future.cancel()
                self._close_worker_engines()
                self._stop_central_inference_for_elo()
                executor.shutdown(wait=False, cancel_futures=True)
            else:
                executor.shutdown(wait=True, cancel_futures=False)

        merged_stats = self._merge_batched_stats(stats_items)
        worker_counts = list(merged_stats.get("worker_game_counts", []) or [])
        self._last_elo_batch_stats = dict(merged_stats)
        if sum(worker_counts) > 0 and bool(self.elo_config.get("elo_verbose_worker_stats", False)):
            print(f"  Info: Elo games/worker: {_format_worker_game_counts(worker_counts)}")
        return all_opponent_elos, all_scores, all_game_indices

    def _register_worker_engine(self, engine: chess.engine.SimpleEngine):
        with self._worker_engines_lock:
            self._worker_engines.append(engine)

    def _acquire_batched_engines(self, count: int, stockfish_path: str):
        engines = []
        with self._batched_engine_pool_lock:
            while self._batched_engine_pool and len(engines) < count:
                engines.append(self._batched_engine_pool.popleft())
        while len(engines) < count:
            engines.append(self._open_stockfish_engine(stockfish_path))
        return engines

    def _release_batched_engines(self, engines):
        with self._batched_engine_pool_lock:
            self._batched_engine_pool.extend(engine for engine in engines if engine is not None)

    def _unregister_worker_engines(self, engines):
        engine_ids = {id(engine) for engine in engines if engine is not None}
        if not engine_ids:
            return
        with self._worker_engines_lock:
            self._worker_engines = [
                engine for engine in self._worker_engines
                if id(engine) not in engine_ids
            ]

    def _force_close_engine(self, engine: chess.engine.SimpleEngine | None):
        if engine is None:
            return

        protocol = None
        transport = None
        proc = None

        with contextlib.suppress(Exception):
            protocol = getattr(engine, "protocol", None)
        if protocol is not None:
            with contextlib.suppress(Exception):
                transport = getattr(protocol, "transport", None)
        if transport is None:
            with contextlib.suppress(Exception):
                transport = getattr(engine, "transport", None)
        if transport is not None:
            with contextlib.suppress(Exception):
                proc = getattr(transport, "_proc", None)
            if proc is None:
                with contextlib.suppress(Exception):
                    proc = getattr(transport, "proc", None)

        with contextlib.suppress(Exception):
            engine.quit()
        with contextlib.suppress(Exception):
            close_fn = getattr(engine, "close", None)
            if callable(close_fn):
                close_fn()
        if protocol is not None:
            with contextlib.suppress(Exception):
                protocol_close = getattr(protocol, "close", None)
                if callable(protocol_close):
                    protocol_close()
        if transport is not None:
            with contextlib.suppress(Exception):
                transport.close()
            with contextlib.suppress(Exception):
                transport.abort()
        if proc is not None:
            with contextlib.suppress(Exception):
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=0.2)
            with contextlib.suppress(Exception):
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=0.2)

    def _close_worker_engines(self):
        with self._batched_engine_pool_lock:
            self._batched_engine_pool.clear()
        with self._worker_engines_lock:
            engines = self._worker_engines
            self._worker_engines = []
        worker = getattr(self._thread_local, "worker_resources", None)
        if worker is not None:
            with contextlib.suppress(Exception):
                self._thread_local.worker_resources = None
            engine = worker.get("engine")
            if engine is not None:
                engines = list(engines) + [engine]
            player = worker.get("player")
            if player is not None:
                with contextlib.suppress(Exception):
                    player.close()
        seen = set()
        for engine in engines:
            engine_id = id(engine)
            if engine_id in seen:
                continue
            seen.add(engine_id)
            self._force_close_engine(engine)

    def _open_stockfish_engine(self, stockfish_path: str) -> chess.engine.SimpleEngine:
        engine = chess.engine.SimpleEngine.popen_uci(
            stockfish_path,
            **self._stockfish_popen_kwargs(),
        )
        self._register_worker_engine(engine)
        return engine

    def _get_thread_worker_resources(self, use_mcts: bool, simulations: int, stockfish_path: str):
        """Get or create persistent worker-local Stockfish engine and model player."""
        graph_runner = (
            self._raw_nn_cuda_graph_runner if not use_mcts else None
        )
        worker = getattr(self._thread_local, "worker_resources", None)
        if worker is not None:
            same_cfg = (
                bool(worker.get("use_mcts", False)) == bool(use_mcts)
                and int(worker.get("simulations", 0)) == int(simulations)
                and str(worker.get("stockfish_path", "")) == str(stockfish_path)
                and worker.get("graph_runner") is graph_runner
            )
            if same_cfg:
                return worker["engine"], worker["player"]
            player = worker.get("player")
            if player is not None:
                with contextlib.suppress(Exception):
                    player.close()
            self._force_close_engine(worker.get("engine"))

        engine = self._open_stockfish_engine(stockfish_path)
        self._configure_stockfish_engine(engine, level=1320)
        central_model = self._build_central_remote_model_for_thread() if use_mcts else None
        if central_model is not None:
            player = _ModelPlayer(central_model, self.config, torch.device("cpu"), use_mcts, simulations)
        else:
            player = _ModelPlayer(
                self.model,
                self.config,
                self.device,
                use_mcts,
                simulations,
                graph_runner=graph_runner,
            )

        worker = {
            "engine": engine,
            "player": player,
            "use_mcts": bool(use_mcts),
            "simulations": int(simulations),
            "stockfish_path": str(stockfish_path),
            "graph_runner": graph_runner,
        }
        self._thread_local.worker_resources = worker
        return engine, player

    def _score_game_result(self, board: chess.Board, model_is_white: bool) -> float:
        result = board.result(claim_draw=True)
        if result == "1-0":
            return 1.0 if model_is_white else 0.0
        if result == "0-1":
            return 0.0 if model_is_white else 1.0
        if result == "*":
            with self._capped_games_lock:
                self._capped_games += 1
        return 0.5

    def _opening_prefix(self, game_idx: int) -> tuple[str, ...]:
        if not self._opening_lines:
            return ()
        pair_idx = max(0, int(game_idx)) // 2
        return self._opening_lines[pair_idx % len(self._opening_lines)]

    def _initial_board(self, game_idx: int, record_state=None, on_move_played=None) -> chess.Board:
        board = chess.Board()
        for uci in self._opening_prefix(game_idx):
            if board.is_game_over(claim_draw=False):
                break
            try:
                move = chess.Move.from_uci(uci)
            except ValueError:
                break
            if move not in board.legal_moves:
                break
            if record_state is not None:
                record_state(board)
            board.push(move)
            if on_move_played is not None:
                on_move_played(move)
        return board

    @staticmethod
    def _extend_progress_total(progress_bar, count: int, *, cap: int | None = None, phase: str | None = None):
        if progress_bar is None or count <= 0:
            return
        progress_bar.total = int(progress_bar.total or 0) + int(count)
        postfix = {}
        if cap is not None and cap > 0:
            postfix["cap"] = int(cap)
        if phase:
            postfix["phase"] = str(phase)
        if postfix:
            progress_bar.set_postfix(postfix, refresh=False)
        progress_bar.refresh()

    def _run_task_batch(
        self,
        *,
        tasks: list[tuple[int, int, bool]],
        workers: int,
        use_mcts: bool,
        simulations: int,
        stockfish_time_limit: float,
        max_moves: int,
        resolved_path: str,
        batch_model_moves: bool,
        central_inference_enabled: bool,
        progress_bar,
        parallel_executor=None,
    ) -> tuple[list[float], list[float], list[int], bool]:
        """Run an already chosen list of Elo games through the shared executor."""
        all_opponent_elos: list[float] = []
        all_scores: list[float] = []
        all_game_indices: list[int] = []
        interrupted_by_user = False
        timed_mcts = bool(
            use_mcts
            and str(self.elo_config.get("mcts_budget_mode", "simulations")).strip().lower()
            == "time"
        )
        adaptive_mcts = bool(
            use_mcts
            and not timed_mcts
            and self.elo_config.get("mcts_dynamic_budget_enabled", False)
        )

        if not tasks:
            return all_opponent_elos, all_scores, all_game_indices, interrupted_by_user

        self._prepare_raw_nn_cuda_graph(
            use_mcts=use_mcts,
            central_inference_enabled=central_inference_enabled,
            batch_model_moves=batch_model_moves,
            workers=workers,
        )

        if central_inference_enabled:
            try:
                all_opponent_elos, all_scores, all_game_indices = self._estimate_central_batched_groups(
                    tasks=tasks,
                    workers=workers,
                    simulations=simulations,
                    stockfish_time_limit=stockfish_time_limit,
                    max_moves=max_moves,
                    stockfish_path=resolved_path,
                    progress_bar=progress_bar,
                )
            except KeyboardInterrupt:
                interrupted_by_user = True
                self._request_cancel()
                print("\nCtrl+C detected during Elo estimation. Cancelling remaining games...")
        elif batch_model_moves and (workers > 1 or timed_mcts or adaptive_mcts):
            try:
                all_opponent_elos, all_scores, all_game_indices = self._estimate_batched_games(
                    tasks=tasks,
                    workers=workers,
                    use_mcts=use_mcts,
                    simulations=simulations,
                    stockfish_time_limit=stockfish_time_limit,
                    max_moves=max_moves,
                    stockfish_path=resolved_path,
                    progress_bar=progress_bar,
                )
            except KeyboardInterrupt:
                interrupted_by_user = True
                self._request_cancel()
                print("\nCtrl+C detected during Elo estimation. Cancelling remaining games...")
        elif workers > 1:
            parallel_thread_slots: dict[int, int] = {}
            parallel_game_counts: list[int] = []

            def _record_parallel_thread_game(thread_id: int):
                slot = parallel_thread_slots.get(thread_id)
                if slot is None:
                    slot = len(parallel_game_counts)
                    parallel_thread_slots[thread_id] = slot
                    parallel_game_counts.append(0)
                parallel_game_counts[slot] += 1

            def _run_parallel_game(
                level: int,
                game_idx: int,
                model_is_white: bool,
                use_mcts: bool,
                simulations: int,
                stockfish_time_limit: float,
                max_moves: int,
                resolved_path: str,
            ):
                result = self._play_single_game_worker(
                    level,
                    game_idx,
                    model_is_white,
                    use_mcts,
                    simulations,
                    stockfish_time_limit,
                    max_moves,
                    resolved_path,
                )
                return result, threading.get_ident()

            owns_executor = parallel_executor is None
            executor = parallel_executor or ThreadPoolExecutor(max_workers=workers)
            futures = {}
            try:
                for level, game_idx, model_is_white in tasks:
                    if self._is_cancelled():
                        break
                    future = executor.submit(
                        _run_parallel_game,
                        level,
                        game_idx,
                        model_is_white,
                        use_mcts,
                        simulations,
                        stockfish_time_limit,
                        max_moves,
                        resolved_path,
                    )
                    futures[future] = (level, game_idx)

                try:
                    for future in as_completed(futures):
                        if self._is_cancelled():
                            break
                        level, _ = futures[future]
                        try:
                            result, thread_id = future.result()
                            _record_parallel_thread_game(int(thread_id))
                            if result is None:
                                if progress_bar is not None:
                                    progress_bar.update(1)
                                continue
                            all_opponent_elos.append(float(level))
                            all_scores.append(float(result))
                            all_game_indices.append(int(futures[future][1]))
                        except Exception as exc:
                            self._log_limited("parallel_game_fail", f"  Warning: game at level {level} failed: {exc}")
                        finally:
                            if progress_bar is not None:
                                progress_bar.update(1)
                except KeyboardInterrupt:
                    interrupted_by_user = True
                    self._request_cancel()
                    print("\nCtrl+C detected during Elo estimation. Cancelling remaining games...")
            finally:
                cancelled = self._is_cancelled() or interrupted_by_user
                if cancelled:
                    for future in futures:
                        future.cancel()
                    if owns_executor:
                        executor.shutdown(
                            wait=self._raw_nn_cuda_graph_runner is not None,
                            cancel_futures=True,
                        )
                elif owns_executor:
                    executor.shutdown(wait=True, cancel_futures=False)
                if owns_executor:
                    self._close_worker_engines()
                self._last_elo_batch_stats = {"worker_game_counts": list(parallel_game_counts)}
                if sum(parallel_game_counts) > 0 and bool(self.elo_config.get("elo_verbose_worker_stats", False)):
                    print(f"  Info: Elo games/worker: {_format_worker_game_counts(parallel_game_counts)}")
        else:
            player = _ModelPlayer(
                self.model,
                self.config,
                self.device,
                use_mcts,
                simulations,
                graph_runner=(
                    self._raw_nn_cuda_graph_runner if not use_mcts else None
                ),
            )
            engine = chess.engine.SimpleEngine.popen_uci(
                resolved_path,
                **self._stockfish_popen_kwargs(),
            )
            try:
                try:
                    last_level = None
                    for level, game_idx, model_is_white in tasks:
                        if self._is_cancelled():
                            break
                        if level != last_level:
                            self._configure_stockfish_engine(engine, level)
                            last_level = level
                        result = self._play_game(
                            engine,
                            player,
                            game_idx,
                            model_is_white,
                            stockfish_time_limit,
                            max_moves,
                        )
                        if result is not None:
                            all_opponent_elos.append(float(level))
                            all_scores.append(float(result))
                            all_game_indices.append(int(game_idx))
                        if progress_bar is not None:
                            progress_bar.update(1)
                except KeyboardInterrupt:
                    interrupted_by_user = True
                    self._request_cancel()
                    print("\nCtrl+C detected during Elo estimation. Cancelling remaining games...")
            finally:
                self._force_close_engine(engine)

        return all_opponent_elos, all_scores, all_game_indices, interrupted_by_user

    def _print_elo_completion_summary(self, result: dict):
        if not bool(self.elo_config.get("elo_print_completion_summary", True)):
            return
        total_games = int(result.get("total_games", 0) or 0)
        elapsed = float(result.get("total_time", 0.0) or 0.0)
        rate = (float(total_games) / elapsed) if elapsed > 0.0 else 0.0
        print(
            f"  Elo done: {total_games} games in {elapsed:.1f}s "
            f"({rate:.2f} games/s, adaptive)"
        )
        stats = self._last_elo_batch_stats or {}
        worker_counts = list(stats.get("worker_game_counts", []) or [])
        if worker_counts and bool(self.elo_config.get("elo_print_worker_summary", False)):
            print(f"  Elo workers: {_format_worker_game_counts(worker_counts)}")
        capped = int(result.get("capped_games_scored_neutral", 0) or 0)
        if capped:
            print(f"  Ply cap: {capped}/{total_games} unfinished games scored 0.5 by the evaluation rules.")
        incomplete = int(result.get("incomplete_pair_games", 0) or 0)
        if incomplete:
            print(f"  Pairing: {incomplete} valid games excluded from the fit because their paired game was missing.")
        if result.get("calibration_warning"):
            print(
                "  Note: Stockfish levels have a flatter/steeper score curve than textbook Elo "
                "at this time control; the reported rating uses the local score curve."
            )

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def estimate(
        self,
        levels: list[int] | None = None,
        games_per_level: int | None = None,
        stockfish_time_limit: float = 0.05,
        max_moves: int = 150,
        use_mcts: bool = False,
        simulations: int = 100,
        workers: int = 0,
    ) -> dict:
        """
        Play games against Stockfish at several Elo levels and return
        a performance-rating-based estimate of the model's Elo.
        """
        self._local_cancel_event.clear()
        self._capped_games = 0
        self._error_counters.clear()
        self._error_samples.clear()
        self._printed_central_mcts_clients = False
        self.model.eval()
        self._last_elo_batch_stats = None
        self._raw_nn_cuda_graph_runner = None
        self._raw_nn_cuda_graph_status = {
            "requested": bool(self.elo_config.get("raw_nn_cuda_graph", False)),
            "active": False,
            "reason": "not_started",
            "stats": {},
        }
        budget_mode = str(
            self.elo_config.get("mcts_budget_mode", "simulations")
        ).strip().lower()
        sf_nodes = stockfish_nodes_per_move(self.elo_config)
        if sf_nodes and len(self._opening_lines) < 2:
            raise ValueError("Fixed-node Stockfish evaluation requires distinct paired openings")
        if self._is_cancelled():
            return {
                "estimated_elo": None,
                "results": {},
                "total_games": 0,
                "total_time": 0.0,
                "cancelled": True,
            }

        # Try to open Stockfish (auto-download if needed) - just for validation.
        resolved_path = ensure_stockfish(self.stockfish_path)
        try:
            test_engine = chess.engine.SimpleEngine.popen_uci(
                resolved_path,
                **self._stockfish_popen_kwargs(),
            )
            try:
                option = test_engine.options.get("UCI_Elo")
                if option is None or "UCI_LimitStrength" not in test_engine.options:
                    raise ValueError("Engine must support UCI_Elo and UCI_LimitStrength")
                sf_min_elo = int(option.min if option.min is not None else 1320)
                sf_max_elo = int(option.max if option.max is not None else 3190)
                engine_name = str(test_engine.id.get("name") or "unknown")
            finally:
                self._force_close_engine(test_engine)
        except FileNotFoundError:
            print(f"  Warning: Stockfish not found at '{resolved_path}' - Elo estimation skipped.")
            return {
                "estimated_elo": None,
                "results": {},
                "total_games": 0,
                "total_time": 0.0,
                "error": "stockfish_not_found",
            }
        except Exception as exc:
            print(f"  Warning: Stockfish error: {exc} - Elo estimation skipped.")
            return {
                "estimated_elo": None,
                "results": {},
                "total_games": 0,
                "total_time": 0.0,
                "error": str(exc),
            }

        stockfish_settings = {
            "stockfish_engine_name": engine_name,
            "stockfish_executable_sha256": stockfish_executable_sha256(resolved_path),
            "stockfish_budget_mode": "nodes" if sf_nodes else "time",
            "stockfish_nodes_per_move": sf_nodes,
            "stockfish_time_limit": 0.0 if sf_nodes else float(stockfish_time_limit),
            "stockfish_game_state_reset": True,
        }
        configured_initial_elo = self.elo_config.get("adaptive_initial_elo")
        if levels is None:
            levels = build_stockfish_elo_levels(
                sf_min_elo,
                sf_max_elo,
                initial_elo=configured_initial_elo,
            )
            print(
                f"  Info: Stockfish UCI_Elo range: {sf_min_elo}-{sf_max_elo}; "
                f"auto ladder has {len(levels)} candidate levels."
            )
        else:
            # Explicit levels remain supported for isolated benchmarks/tests,
            # but normal IL/RL/manual evaluation always uses engine discovery.
            valid_levels = []
            for lvl in levels:
                clamped = max(sf_min_elo, min(sf_max_elo, int(lvl)))
                if clamped != lvl:
                    print(
                        f"  Warning: Clamped level {lvl} -> {clamped} "
                        f"(SF range: {sf_min_elo}-{sf_max_elo})"
                    )
                if clamped not in valid_levels:
                    valid_levels.append(clamped)
            levels = valid_levels

        if not levels:
            print("  Warning: No valid Elo levels after clamping.")
            return {
                "estimated_elo": None,
                "results": {},
                "total_games": 0,
                "total_time": 0.0,
                "error": "no_valid_levels",
            }

        t0 = time.perf_counter()
        self._last_elo_batch_stats = None
        results_per_level: dict[int, dict] = {}

        try:
            probe_games_cfg = int(self.elo_config.get("adaptive_probe_games_per_level", 8) or 8)
        except (TypeError, ValueError):
            probe_games_cfg = 8
        probe_games_cfg = max(2, probe_games_cfg)
        try:
            focus_games_cfg = int(self.elo_config.get("adaptive_focus_games_per_level", probe_games_cfg) or probe_games_cfg)
        except (TypeError, ValueError):
            focus_games_cfg = probe_games_cfg
        focus_games_cfg = max(probe_games_cfg, focus_games_cfg)
        try:
            extra_round_cfg = int(self.elo_config.get("adaptive_extra_games_per_level", 8) or 8)
        except (TypeError, ValueError):
            extra_round_cfg = 8
        extra_round_cfg = max(2, extra_round_cfg)

        requested_total_games = int(len(levels) * max(probe_games_cfg, focus_games_cfg))
        max_total_games = requested_total_games
        try:
            max_total_games = int(self.elo_config.get("adaptive_max_total_games", requested_total_games) or requested_total_games)
        except (TypeError, ValueError):
            max_total_games = requested_total_games
        max_total_games = max(1, max_total_games)
        try:
            hard_max_total_games = int(
                self.elo_config.get("adaptive_hard_max_total_games", max_total_games)
                or max_total_games
            )
        except (TypeError, ValueError):
            hard_max_total_games = max_total_games
        hard_max_total_games = max(max_total_games, hard_max_total_games)
        try:
            budget_extension_games = int(
                self.elo_config.get("adaptive_budget_extension_games", extra_round_cfg * 6)
                or extra_round_cfg * 6
            )
        except (TypeError, ValueError):
            budget_extension_games = extra_round_cfg * 6
        budget_extension_games = max(2, budget_extension_games)

        workers = self._resolve_workers(workers, total_games=max_total_games)
        stockfish_settings["stockfish_game_workers"] = workers
        schedule_config = dict(self.elo_config)
        schedule_config["opening_suite_positions"] = len(self._opening_lines)
        schedule_config["stockfish_elo_min"] = sf_min_elo
        schedule_config["stockfish_elo_max"] = sf_max_elo
        schedule = AdaptiveEloSchedule(
            levels,
            schedule_config,
            max_total_games=max_total_games,
            workers=workers,
            probe_games=probe_games_cfg,
            focus_games=focus_games_cfg,
            extra_round=extra_round_cfg,
        )
        all_opponent_elos = schedule.all_opponent_elos
        all_scores = schedule.all_scores
        batch_model_moves = bool(self.elo_config.get("batch_model_moves", True))
        if not use_mcts:
            # Raw NN inference is usually much cheaper than the Stockfish move.
            # Running full games per worker avoids the per-ply batch barrier.
            batch_model_moves = bool(self.elo_config.get("batch_raw_model_moves", batch_model_moves))
        elif budget_mode == "time":
            # Timed roots share one native batched search/deadline per model
            # turn. This also lets the result report per-root actual work.
            batch_model_moves = True
        elif use_mcts and self.elo_config.get("mcts_dynamic_budget_enabled", False):
            # Adaptive fixed-target searches need the batched player even for
            # one game worker so the search session and actual work counters
            # are retained for every move.
            batch_model_moves = True
        central_inference_enabled = bool(
            use_mcts
            and (
                not self.elo_config.get("mcts_dynamic_budget_enabled", False)
                or str(self.elo_config.get("mcts_dynamic_budget_strategy", "feedback")) == "feedback"
            )
            and workers > 1
            and self.device.type == "cuda"
            and self.elo_config.get("eval_elo_central_inference_enabled", False)
        )
        if central_inference_enabled:
            # Central inference batches across independent MCTS workers. Keeping
            # the single-process batched MCTS path would serialize search again.
            batch_model_moves = False
        print(f"  Info: Elo workers resolved to {workers} (available_cpu={_available_cpu_count()}).")
        stockfish_budget_text = f"nodes={sf_nodes}/move" if sf_nodes else f"time_limit={float(stockfish_time_limit):.3f}s"
        print(
            "  Info: Stockfish config: "
            f"threads={self._resolve_stockfish_threads()}, "
            f"hash={self._resolve_stockfish_hash_mb()} MB, "
            f"{stockfish_budget_text}, "
            f"games=adaptive {max_total_games} initial / {hard_max_total_games} hard cap"
        )
        print(
            "  Info: Adaptive Elo ladder enabled: "
            f"{len(levels)} candidates in SF {min(levels)}-{max(levels)}, "
            f"initial_budget={max_total_games}, hard_cap={hard_max_total_games}, "
            f"probe={probe_games_cfg}, "
            f"focus>={focus_games_cfg}/selected level, then precision rounds"
        )
        if use_mcts:
            if budget_mode == "time":
                print(
                    "  Info: MCTS budget: "
                    f"{float(self.elo_config.get('mcts_move_time_seconds', 0.2)):.3g}s per move"
                )
            else:
                if self.elo_config.get("mcts_dynamic_budget_enabled", False):
                    print(
                        "  Info: MCTS adaptive per-root budget: "
                        f"target average {int(simulations)} simulations per move"
                    )
                else:
                    print(f"  Info: MCTS budget: {int(simulations)} simulations per move")
        if bool(self.elo_config.get("elo_verbose_adaptive", False)):
            print(f"  Info: Elo candidate levels: {levels}")
        if bool(self.elo_config.get("paired_openings_enabled", True)):
            print(
                "  Info: Elo openings: paired colors, "
                f"{int(self.elo_config.get('paired_openings_max_plies', 8) or 0)} fixed plies."
            )
        if batch_model_moves and workers > 1:
            model_path = "batched_mcts" if use_mcts else "batched_raw"
            print(f"  Info: Elo model path: {model_path} (shared batch scheduling enabled).")
        elif workers > 1:
            if central_inference_enabled:
                model_path = "batched_mcts_central"
            else:
                model_path = "parallel_mcts" if use_mcts else "parallel_raw"
            print(f"  Info: Elo model path: {model_path} (independent game workers).")
        if self._is_cancelled():
            return {
                "estimated_elo": None,
                "results": {},
                "total_games": 0,
                "total_time": 0.0,
                "cancelled": True,
            }

        progress_mode = str(self.elo_config.get("progress_bar", "sync_only")).strip().lower()
        if progress_mode in {"off", "false", "0", "none", "disabled"}:
            show_progress = False
        elif progress_mode in {"on", "true", "1", "always"}:
            show_progress = True
        else:
            # Default: show only in blocking/sequential contexts.
            show_progress = self.stop_event is None

        progress_bar = None
        if show_progress:
            progress_bar = tqdm(
                total=0,
                desc="Elo adaptive",
                unit="game",
                dynamic_ncols=True,
                leave=True,
                smoothing=0.05,
                mininterval=0.5,
                delay=0.5,
                bar_format=(
                    "{desc}: {percentage:3.0f}%|{bar:34}| "
                    "{n_fmt}/{total_fmt} {unit} "
                    "[{elapsed}<{remaining}, {rate_fmt}{postfix}]"
                ),
            )

        interrupted_by_user = False
        phase_profile_stats: list[dict] = []
        shared_parallel_executor = None
        if workers > 1 and not central_inference_enabled and not batch_model_moves:
            shared_parallel_executor = ThreadPoolExecutor(max_workers=workers)

        def _run_selected_tasks(tasks: list[tuple[int, int, bool]], phase: str = "") -> bool:
            nonlocal interrupted_by_user
            if not tasks:
                return False
            self._extend_progress_total(
                progress_bar,
                len(tasks),
                cap=schedule.max_total_games,
                phase=phase,
            )
            batch_elos, batch_scores, batch_game_indices, batch_interrupted = self._run_task_batch(
                tasks=tasks,
                workers=min(workers, max(1, len(tasks))),
                use_mcts=use_mcts,
                simulations=simulations,
                stockfish_time_limit=stockfish_time_limit,
                max_moves=max_moves,
                resolved_path=resolved_path,
                batch_model_moves=batch_model_moves,
                central_inference_enabled=central_inference_enabled,
                progress_bar=progress_bar,
                parallel_executor=shared_parallel_executor,
            )
            if self._last_elo_batch_stats:
                phase_profile_stats.append(dict(self._last_elo_batch_stats))
            interrupted_by_user = interrupted_by_user or batch_interrupted
            schedule.record_batch(batch_elos, batch_scores, batch_game_indices)
            return batch_interrupted or self._is_cancelled()

        try:
            if schedule.initial_elo is not None:
                seed_source = str(
                    self.elo_config.get("adaptive_initial_elo_source", "previous checkpoint Elo")
                    or "previous checkpoint Elo"
                )
                print(
                    f"  Previous Elo: {schedule.initial_elo:.0f} ({seed_source}); "
                    "used only to choose opponents, not as a rating result."
                )
            if central_inference_enabled:
                self._start_central_inference_for_elo(workers)
            if bool(self.elo_config.get("elo_verbose_adaptive", False)):
                order = schedule.probe_order
                preview_count = schedule.probe_levels_per_wave * 2
                print(
                    "  Adaptive probe waves: "
                    f"levels/wave={schedule.probe_levels_per_wave}, "
                    f"min_batch_games={schedule.min_batch_games}, "
                    f"order={order[:preview_count]}{'...' if len(order) > preview_count else ''}"
                )

            for wave_levels in schedule.probe_waves():
                if self._is_cancelled() or schedule.total_scheduled >= schedule.max_total_games:
                    break
                tasks = schedule.probe_tasks(wave_levels)
                if _run_selected_tasks(tasks, phase="probe"):
                    break
                if bool(self.elo_config.get("elo_verbose_adaptive", False)):
                    for level in wave_levels:
                        summary = schedule.summarize(schedule.scores_by_level.get(int(level), []))
                        if summary["total"] > 0:
                            print(
                                f"  Adaptive probe vs SF {level}: "
                                f"W{summary['wins']}/D{summary['draws']}/L{summary['losses']} "
                                f"({summary['score']:.0%})"
                            )
                if schedule.should_stop_probing(wave_levels):
                    break
                next_levels = schedule.next_probe_levels()
                if next_levels:
                    direction = schedule.probe_direction()
                    direction_text = "upward" if direction > 0 else "downward" if direction < 0 else "around estimate"
                    reason = "50% rating bracket not found" if not schedule.has_rating_bracket() else "checking nearby opponents"
                    print(
                        f"  Adaptive Elo: {reason}; "
                        f"expanding {direction_text} to levels {next_levels}."
                    )

            focus_levels = schedule.select_rating_levels()
            if focus_levels and bool(self.elo_config.get("elo_verbose_adaptive", False)):
                print(f"  Adaptive focus levels: {focus_levels}")
            while (
                not self._is_cancelled()
                and schedule.total_scheduled < schedule.max_total_games
                and not schedule.focus_complete()
            ):
                tasks = schedule.focus_tasks()
                if not tasks or _run_selected_tasks(tasks, phase="focus"):
                    break
                if schedule.precise_enough():
                    break
                if len(tasks) < schedule.min_batch_games and schedule.focus_complete():
                    break

            refine_until_target = bool(self.elo_config.get("adaptive_refine_until_target_se", True))
            refinement_started = False
            while (
                refine_until_target
                and schedule.target_se > 0.0
                and not self._is_cancelled()
                and not schedule.precise_enough()
            ):
                if not schedule.precision_levels():
                    print(
                        "  Adaptive Elo: no further informative opponent/opening pairs available."
                    )
                    break
                if schedule.total_scheduled >= schedule.max_total_games:
                    if schedule.max_total_games >= hard_max_total_games:
                        break
                    if schedule.report_rating_summary().bracket is not None:
                        # The initial budget is the ordinary cost ceiling. Reserve
                        # the hard-cap extension for a missing 50% crossing.
                        break
                    old_limit = schedule.max_total_games
                    new_limit = min(
                        hard_max_total_games,
                        old_limit + budget_extension_games,
                    )
                    schedule.extend_game_budget(new_limit)
                    current_se = schedule.current_standard_error()
                    se_text = f"SE={float(current_se):.1f}" if current_se is not None else "SE not ready"
                    print(
                        "  Adaptive Elo: evidence is still insufficient "
                        f"({se_text}); extending game budget {old_limit} -> {new_limit}."
                    )
                refine_levels, tasks = schedule.precision_tasks()
                if not tasks:
                    break
                current_se = schedule.current_standard_error()
                if current_se is not None and not refinement_started:
                    se_text = f"SE={float(current_se):.1f}, target={schedule.target_se:.1f}"
                    print(f"  Adaptive Elo: adding evidence at levels {refine_levels} ({se_text}).")
                    refinement_started = True
                if _run_selected_tasks(tasks, phase="precision"):
                    break

            if (
                refine_until_target
                and schedule.target_se > 0.0
                and not schedule.precise_enough()
                and schedule.total_scheduled >= schedule.max_total_games
            ):
                current_se = schedule.current_standard_error()
                if current_se is not None and float(current_se) > schedule.target_se:
                    print(
                        "  Adaptive Elo: reached game cap "
                        f"({schedule.max_total_games}) with SE={float(current_se):.1f} "
                        f"> target {schedule.target_se:.1f}."
                    )
            if bool(self.elo_config.get("elo_verbose_adaptive", False)):
                for level in focus_levels:
                    summary = schedule.summarize(schedule.scores_by_level.get(level, []))
                    print(
                        f"  Adaptive focus vs SF {level}: "
                        f"W{summary['wins']}/D{summary['draws']}/L{summary['losses']} "
                        f"({summary['score']:.0%}, games={summary['total']})"
                    )
        finally:
            if shared_parallel_executor is not None:
                if self._is_cancelled() or interrupted_by_user:
                    shared_parallel_executor.shutdown(
                        wait=self._raw_nn_cuda_graph_runner is not None,
                        cancel_futures=True,
                    )
                else:
                    shared_parallel_executor.shutdown(wait=True, cancel_futures=False)
                self._close_worker_engines()
            self._stop_central_inference_for_elo()
            self._close_worker_engines()
            self._close_raw_nn_cuda_graph()
            if progress_bar is not None:
                progress_bar.total = progress_bar.n
                progress_bar.refresh()
                progress_bar.close()

        if phase_profile_stats:
            self._last_elo_batch_stats = self._merge_batched_stats(phase_profile_stats)

        if interrupted_by_user:
            return {
                "estimated_elo": None,
                "results": {},
                "total_games": len(all_scores),
                "total_time": time.perf_counter() - t0,
                "cancelled": True,
            }

        if self._is_cancelled():
            return {
                "estimated_elo": None,
                "results": {},
                "total_games": len(all_scores),
                "total_time": time.perf_counter() - t0,
                "cancelled": True,
            }

        if not all_scores:
            failure_counts = {
                key: int(count)
                for key, count in self._error_counters.items()
                if int(count) > 0
            }
            result = {
                "estimated_elo": None,
                "results": {},
                "total_games": 0,
                "rating_games": 0,
                "total_scheduled_games": int(schedule.total_scheduled),
                "failed_games": int(schedule.total_scheduled),
                "total_time": time.perf_counter() - t0,
                "error": "no_valid_games",
                "error_detail": (
                    "No Stockfish games produced a valid result; see game_failure_counts "
                    "and game_failure_examples."
                ),
                "game_failure_counts": failure_counts,
                "game_failure_examples": dict(self._error_samples),
                "rating_protocol": LADDER_RATING_PROTOCOL,
                **stockfish_settings,
                "rating_range_status": schedule.bracket_status(),
                "precision_stop_reason": "no_valid_games",
                "opening_suite_id": _EVAL_OPENING_SUITE_ID,
                "opening_suite_positions": len(self._opening_lines),
            }
            self._print_elo_completion_summary(result)
            return result

        for level in levels:
            level_scores = [score for elo, score in zip(all_opponent_elos, all_scores) if elo == level]
            wins = sum(1 for s in level_scores if s == 1.0)
            draws = sum(1 for s in level_scores if s == 0.5)
            losses = sum(1 for s in level_scores if s == 0.0)
            total = wins + draws + losses
            score_pct = (wins + 0.5 * draws) / total if total else 0.0
            if total <= 0:
                continue
            local_elo, local_elo_se = _local_performance_rating(float(level), level_scores)
            results_per_level[level] = {
                "wins": wins,
                "draws": draws,
                "losses": losses,
                "score": score_pct,
                "games": total,
                "local_performance_elo": round(local_elo) if local_elo is not None else None,
                "local_elo_std_error": round(float(local_elo_se), 1) if local_elo_se is not None else None,
            }

        elapsed = time.perf_counter() - t0
        rating_opponent_elos, rating_scores, rating_cluster_ids = schedule.rating_observations()
        curve_elo = _performance_rating(rating_opponent_elos, rating_scores)
        fit_diagnostics = _elo_fit_diagnostics(rating_opponent_elos, rating_scores, curve_elo)
        # Opponent selection keeps the unregularized schedule fit. The final
        # rating and its precision target share the same regularized estimate.
        rating = schedule.report_rating_summary()
        rating_levels = set(rating.levels)
        rating_games = sum(int(round(level)) in rating_levels for level in rating_opponent_elos)
        schedule_bracket_status = schedule.bracket_status()
        if not rating_scores:
            bracket_status = "insufficient_complete_pairs"
        elif rating.bracket is not None:
            bracket_status = "bracketed"
        elif schedule_bracket_status in {"above_stockfish_range", "below_stockfish_range"}:
            bracket_status = schedule_bracket_status
        else:
            bracket_status = "unbracketed"
        has_rating_support = rating.independent_clusters >= schedule.min_independent_clusters
        estimated_elo = rating.rating if bracket_status == "bracketed" and has_rating_support else None
        elo_ci95 = [round(bound) for bound in rating.ci95] if rating.ci95 else None
        if bracket_status in {"above_stockfish_range", "below_stockfish_range"}:
            precision_stop_reason = "stockfish_range_bound"
        elif bracket_status == "bracketed" and not has_rating_support:
            precision_stop_reason = "insufficient_independent_openings"
        elif schedule.precise_enough():
            precision_stop_reason = "target_reached"
        elif schedule.target_se <= 0.0 or not refine_until_target:
            precision_stop_reason = "refinement_disabled"
        elif schedule.total_scheduled >= hard_max_total_games:
            precision_stop_reason = "game_budget_exhausted"
        elif (
            schedule.total_scheduled >= schedule.max_total_games
            and bracket_status == "bracketed"
        ):
            precision_stop_reason = "initial_budget_exhausted"
        elif not schedule.precision_levels():
            precision_stop_reason = "opponent_or_opening_evidence_exhausted"
        else:
            precision_stop_reason = "insufficient_evidence"

        mcts_stats = self._last_elo_batch_stats or {}
        mcts_stats_available = "mcts_search_calls" in mcts_stats
        mcts_search_calls = (
            int(mcts_stats.get("mcts_search_calls", 0) or 0)
            if mcts_stats_available
            else None
        )
        mcts_fresh_simulations = (
            int(mcts_stats.get("mcts_fresh_simulations", 0) or 0)
            if mcts_stats_available
            else None
        )
        mcts_avg_simulations_per_move = (
            float(mcts_fresh_simulations) / float(mcts_search_calls)
            if mcts_stats_available and mcts_search_calls > 0
            else 0.0 if mcts_stats_available else None
        )
        dynamic_budget_enabled = bool(
            use_mcts
            and str(self.elo_config.get("mcts_budget_mode", "simulations")).strip().lower() == "simulations"
            and self.elo_config.get("mcts_dynamic_budget_enabled", False)
        )
        search_efficiency_feedback_enabled = bool(
            self.elo_config.get("mcts_dynamic_budget_enabled", False)
            and str(self.elo_config.get("mcts_dynamic_budget_strategy", "feedback"))
            == "feedback"
            and self.elo_config.get("search_efficiency_feedback_enabled", False)
        )

        result = {
            **stockfish_settings,
            "estimated_elo": round(estimated_elo) if estimated_elo is not None else None,
            "raw_nn_cuda_graph_enabled": bool(
                self._raw_nn_cuda_graph_status.get("requested", False)
            ),
            "raw_nn_cuda_graph_active": bool(
                self._raw_nn_cuda_graph_status.get("active", False)
            ),
            "raw_nn_cuda_graph_status": dict(self._raw_nn_cuda_graph_status),
            "elo_provisional": (
                round(rating.rating)
                if estimated_elo is None
                and bracket_status in {"bracketed", "unbracketed"}
                and rating.rating is not None
                else None
            ),
            "mcts_budget_mode": str(self.elo_config.get("mcts_budget_mode", "simulations")) if use_mcts else "raw_nn",
            "mcts_move_time_seconds": (
                float(self.elo_config.get("mcts_move_time_seconds", 0.2))
                if use_mcts and budget_mode == "time"
                else None
            ),
            "mcts_simulations": int(simulations) if use_mcts and str(self.elo_config.get("mcts_budget_mode", "simulations")).strip().lower() != "time" else 0,
            "mcts_time_search_workers": int(workers) if use_mcts and budget_mode == "time" else None,
            "mcts_time_search_batch_model_moves": (
                bool(batch_model_moves or central_inference_enabled)
                if use_mcts and budget_mode == "time"
                else None
            ),
            "mcts_time_search_central_inference": (
                bool(central_inference_enabled)
                if use_mcts and budget_mode == "time"
                else None
            ),
            "mcts_search_calls": mcts_search_calls if use_mcts else None,
            "mcts_fresh_simulations": mcts_fresh_simulations if use_mcts else None,
            "mcts_light_metadata": (
                mcts_stats.get("mcts_light_metadata") if use_mcts else None
            ),
            "mcts_avg_simulations_per_move": (
                mcts_avg_simulations_per_move if use_mcts else None
            ),
            "mcts_root_schedule": (
                "revisiting"
                if use_mcts and (
                    budget_mode == "time" or dynamic_budget_enabled
                )
                else str(self.elo_config.get("mcts_gumbel_root_schedule", "standard"))
                if use_mcts
                else None
            ),
            "results": results_per_level,
            "total_games": len(all_scores),
            "total_time": elapsed,
            "adaptive": True,
            "levels_requested": [int(x) for x in levels],
            "games_per_level_requested": int(games_per_level or 0),
            "actual_games_per_level": {
                int(level): int(games)
                for level, games in schedule.played_by_level.items()
                if int(games) > 0
            },
            "rating_levels": sorted(rating_levels),
            "rating_games": rating_games,
            "probe_only_games": max(0, len(rating_scores) - rating_games),
            "incomplete_pair_games": max(0, len(all_scores) - len(rating_scores)),
            "capped_games_scored_neutral": self._capped_games,
            "total_scheduled_games": int(schedule.total_scheduled),
            "failed_games": max(0, int(schedule.total_scheduled) - len(all_scores)),
            "initial_elo": round(schedule.initial_elo) if schedule.initial_elo is not None else None,
            "initial_game_budget": int(max_total_games),
            "hard_max_total_games": int(hard_max_total_games),
            "elo_overdispersion": round(float(fit_diagnostics.get("overdispersion", 1.0)), 3),
            "fit_warning": bool(fit_diagnostics.get("fit_warning", False)),
            "calibration_warning": bool(fit_diagnostics.get("calibration_warning", False)),
            "rating_protocol": LADDER_RATING_PROTOCOL,
            "rating_method": rating.method,
            "pair_aware_standard_error": bool(self.elo_config.get("paired_openings_enabled", True)),
            "mcts_simulation_budget_strict": bool(
                use_mcts
                and str(self.elo_config.get("mcts_budget_mode", "simulations")).strip().lower() != "time"
                and not dynamic_budget_enabled
            ),
            "mcts_dynamic_budget_enabled": dynamic_budget_enabled,
            "mcts_dynamic_budget_protocol": (
                (
                    "search-feedback-e1"
                    if search_efficiency_feedback_enabled
                    else "search-feedback-v2"
                )
                if dynamic_budget_enabled
                and str(self.elo_config.get("mcts_dynamic_budget_strategy", "feedback"))
                == "feedback"
                else (
                    "prior-v1"
                    if dynamic_budget_enabled else None
                )
            ),
            "mcts_search_efficiency_feedback_enabled": (
                search_efficiency_feedback_enabled if use_mcts else False
            ),
            "mcts_search_efficiency_feedback_protocol": (
                "weighted-sh-pass-v1"
                if search_efficiency_feedback_enabled else None
            ),
            "mcts_dynamic_budget_strategy": (
                str(self.elo_config.get("mcts_dynamic_budget_strategy", "feedback"))
                if dynamic_budget_enabled else None
            ),
            "mcts_dynamic_budget_inference": (
                ("central" if central_inference_enabled else "local")
                if dynamic_budget_enabled else None
            ),
            "mcts_dynamic_budget_target_simulations": (
                int(simulations) if dynamic_budget_enabled else None
            ),
            "mcts_dynamic_budget_min": (
                int(self.elo_config.get("mcts_dynamic_budget_min", 64))
                if dynamic_budget_enabled
                else None
            ),
            "mcts_dynamic_budget_max_multiplier": (
                float(self.elo_config.get("mcts_dynamic_budget_max_multiplier", 5.0 / 3.0))
                if dynamic_budget_enabled
                else None
            ),
            "local_rating_level": rating.levels[0] if len(rating.levels) == 1 else None,
            "local_rating_games": rating_games,
            "local_rating_clusters": rating.independent_clusters,
            "precision_stop_reason": precision_stop_reason,
            "standard_error_method": "opening_cluster_local_curve_v2",
            "elo_ci_kind": "approximate_cluster_t_not_time_uniform",
            "elo_curve_estimate": round(curve_elo) if curve_elo is not None else None,
            "rating_bracketed": bracket_status == "bracketed",
            "rating_bracket": list(rating.bracket) if rating.bracket is not None else None,
            "rating_range_status": bracket_status,
            "rating_censored": bracket_status in {
                "above_stockfish_range",
                "below_stockfish_range",
            },
            "opening_suite_id": _EVAL_OPENING_SUITE_ID,
            "opening_suite_positions": len(self._opening_lines),
            "opening_pair_scores": schedule.complete_pair_scores(),
        }
        if bracket_status == "above_stockfish_range":
            result["elo_lower_bound"] = sf_max_elo
        elif bracket_status == "below_stockfish_range":
            result["elo_upper_bound"] = sf_min_elo
        model_se = fit_diagnostics.get("model_standard_error")
        if model_se is not None:
            result["elo_model_std_error"] = round(float(model_se), 1)
        if estimated_elo is not None and rating.standard_error is not None:
            result["elo_std_error"] = round(rating.standard_error, 1)
            if elo_ci95 is not None:
                result["elo_ci95"] = elo_ci95
        elif result["elo_provisional"] is not None and elo_ci95 is not None:
            result["elo_provisional_ci95"] = elo_ci95
        self._print_elo_completion_summary(result)
        return result
    # -----------------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------------

    def _play_single_game_worker(
        self,
        level: int,
        game_idx: int,
        model_is_white: bool,
        use_mcts: bool,
        simulations: int,
        sf_time_limit: float,
        max_moves: int,
        stockfish_path: str,
    ) -> float | None:
        """
        Worker function for parallel game execution.
        Creates own Stockfish engine and plays one game.
        
        Returns: score (1.0=win, 0.5=draw, 0.0=loss) from model's perspective.
        """
        if self._is_cancelled():
            return None

        # Each worker needs its own engine and player
        try:
            engine, player = self._get_thread_worker_resources(
                use_mcts,
                simulations,
                stockfish_path,
            )
            self._configure_stockfish_engine(engine, level)
        except Exception as exc:
            if self._is_cancelled():
                return None
            self._log_limited("stockfish_open_fail", f"  Warning: worker failed to open Stockfish: {exc}")
            return None

        try:
            result = self._play_game(
                engine,
                player,
                game_idx,
                model_is_white,
                sf_time_limit,
                max_moves,
            )
        except Exception as exc:
            if self._is_cancelled():
                result = None
            else:
                self._log_limited("stockfish_game_fail", f"  Warning: game failed: {exc}")
                result = None

        return result

    def _estimate_batched_games(
        self,
        tasks: list[tuple[int, int, bool]],
        workers: int,
        use_mcts: bool,
        simulations: int,
        stockfish_time_limit: float,
        max_moves: int,
        stockfish_path: str,
        progress_bar,
        model_override=None,
        device_override=None,
        stats_out: dict | None = None,
        next_tasks_fn=None,
    ) -> tuple[list[float], list[float], list[int]]:
        all_opponent_elos: list[float] = []
        all_scores: list[float] = []
        all_game_indices: list[int] = []
        max_half_moves = max(1, int(max_moves)) * 2

        batched_player = _BatchedModelPlayer(
            model_override if model_override is not None else self.model,
            self.config,
            device_override if device_override is not None else self.device,
            use_mcts=use_mcts,
            simulations=simulations,
        )

        worker_slots = max(1, workers)
        worker_game_counts = [0 for _ in range(worker_slots)]
        idle_engines: list[tuple[int, chess.engine.SimpleEngine]] = []
        opened_engines = self._acquire_batched_engines(worker_slots, stockfish_path)
        for worker_slot, engine in enumerate(opened_engines):
            idle_engines.append((worker_slot, engine))

        pending_tasks = deque(tasks)
        dynamic_tasks_exhausted = False
        active_games: list[dict] = []
        model_move_calls = 0
        model_move_positions = 0
        model_move_time_s = 0.0
        stockfish_move_time_s = 0.0
        mcts_search_calls = 0
        mcts_fresh_simulations = 0
        mcts_light_metadata = {}

        def refill_pending_tasks(group_worker_count: int | None = None) -> bool:
            nonlocal dynamic_tasks_exhausted
            if dynamic_tasks_exhausted or next_tasks_fn is None or self._is_cancelled():
                return False
            requested_workers = worker_slots if group_worker_count is None else max(1, int(group_worker_count))
            new_tasks = list(next_tasks_fn(requested_workers) or [])
            if new_tasks:
                pending_tasks.extend(new_tasks)
                return True
            dynamic_tasks_exhausted = True
            return False

        def finalize_game(game: dict, score: float | None = None):
            nonlocal mcts_search_calls, mcts_fresh_simulations
            valid_result = not bool(game.get("invalid", False))
            if score is None and valid_result:
                score = self._score_game_result(game["board"], bool(game["model_is_white"]))
            if valid_result and score is not None:
                all_opponent_elos.append(float(game["level"]))
                all_scores.append(float(score))
                all_game_indices.append(int(game["game_idx"]))
                if use_mcts:
                    game_state = game["state"]
                    mcts_search_calls += int(
                        game_state.get("mcts_search_calls", 0) or 0
                    )
                    mcts_fresh_simulations += int(
                        game_state.get("mcts_fresh_simulations", 0) or 0
                    )
                    _merge_mcts_light_metadata(
                        mcts_light_metadata, game_state.get("mcts_light_metadata")
                    )
            batched_player.close_state(game["state"])
            worker_slot = int(game.get("worker_slot", -1))
            if 0 <= worker_slot < len(worker_game_counts):
                worker_game_counts[worker_slot] += 1
            idle_engines.append((worker_slot, game["engine"]))
            if progress_bar is not None:
                progress_bar.update(1)

        def launch_next_game(worker_slot: int, engine: chess.engine.SimpleEngine):
            while not self._is_cancelled():
                if not pending_tasks and not refill_pending_tasks(worker_slots):
                    break
                if not pending_tasks:
                    break
                level, game_idx, model_is_white = pending_tasks.popleft()
                try:
                    self._configure_stockfish_engine(engine, level)
                except Exception as exc:
                    self._log_limited(
                        "stockfish_config_fail",
                        f"  Warning: failed to configure Stockfish at level {level}: {exc}",
                    )
                    if 0 <= worker_slot < len(worker_game_counts):
                        worker_game_counts[worker_slot] += 1
                    if progress_bar is not None:
                        progress_bar.update(1)
                    self._force_close_engine(engine)
                    self._unregister_worker_engines([engine])
                    with contextlib.suppress(ValueError):
                        opened_engines.remove(engine)
                    engine = self._open_stockfish_engine(stockfish_path)
                    opened_engines.append(engine)
                    continue

                state = batched_player.create_state()
                batched_player.reset_state(state)
                board = self._initial_board(
                    game_idx,
                    record_state=lambda current: batched_player.record_state(state, current),
                    on_move_played=lambda move: batched_player.on_move_played(state, move),
                )
                active_games.append(
                    {
                        "level": level,
                        "game_idx": int(game_idx),
                        "model_is_white": bool(model_is_white),
                        # python-chess sends `ucinewgame` when this token changes.
                        # Keep it stable for this game and unique across reused engines.
                        "engine_game": object(),
                        "board": board,
                        "state": state,
                        "engine": engine,
                        "worker_slot": int(worker_slot),
                        "ply_count": 0,
                    }
                )
                return
            idle_engines.append((worker_slot, engine))

        if not pending_tasks:
            refill_pending_tasks(worker_slots)
        while idle_engines and pending_tasks and not self._is_cancelled():
            worker_slot, engine = idle_engines.pop()
            launch_next_game(worker_slot, engine)

        executor = ThreadPoolExecutor(max_workers=max(1, workers))
        try:
            while active_games and not self._is_cancelled():
                still_active: list[dict] = []
                for game in active_games:
                    if game["ply_count"] >= max_half_moves or game["board"].is_game_over(claim_draw=True):
                        finalize_game(game)
                    else:
                        still_active.append(game)
                active_games = still_active

                while idle_engines and not self._is_cancelled():
                    if not pending_tasks and not refill_pending_tasks(worker_slots):
                        break
                    worker_slot, engine = idle_engines.pop()
                    launch_next_game(worker_slot, engine)
                if not active_games or self._is_cancelled():
                    continue

                model_turn_games: list[dict] = []
                stockfish_turn_games: list[dict] = []
                for game in active_games:
                    model_turn = (game["board"].turn == chess.WHITE) == game["model_is_white"]
                    if model_turn:
                        model_turn_games.append(game)
                    else:
                        stockfish_turn_games.append(game)

                stockfish_futures = {}
                stockfish_t0 = time.perf_counter()
                if stockfish_turn_games:
                    stockfish_futures = {
                        executor.submit(
                            game["engine"].play,
                            game["board"].copy(stack=True),
                            self._stockfish_limit(stockfish_time_limit),
                            game=game["engine_game"],
                        ): game
                        for game in stockfish_turn_games
                    }

                if model_turn_games:
                    model_t0 = time.perf_counter()
                    moves = batched_player.best_moves(
                        [game["board"] for game in model_turn_games],
                        [game["state"] for game in model_turn_games],
                    )
                    model_move_time_s += time.perf_counter() - model_t0
                    model_move_calls += 1
                    model_move_positions += len(model_turn_games)
                    for game, move in zip(model_turn_games, moves):
                        if move is None or move not in game["board"].legal_moves:
                            self._log_limited(
                                "elo_model_batch_move_fail",
                                f"  Warning: model returned no legal move at level {game['level']}; dropping game.",
                            )
                            game["invalid"] = True
                            game["ply_count"] = max_half_moves
                            continue
                        batched_player.record_state(game["state"], game["board"])
                        game["board"].push(move)
                        batched_player.on_move_played(game["state"], move)
                        game["ply_count"] += 1

                if stockfish_futures:
                    for future in as_completed(stockfish_futures):
                        game = stockfish_futures[future]
                        try:
                            result = future.result()
                            move = result.move
                        except Exception as exc:
                            self._log_limited(
                                "stockfish_batch_play_fail",
                                f"  Warning: Stockfish move failed at level {game['level']}: {exc}",
                            )
                            game["invalid"] = True
                            move = None
                        if move is None or move not in game["board"].legal_moves:
                            if move is not None:
                                self._log_limited(
                                    "stockfish_batch_illegal_move",
                                    f"  Warning: Stockfish returned an illegal move at level {game['level']}; dropping game.",
                                )
                            elif not game.get("invalid", False):
                                self._log_limited(
                                    "stockfish_batch_no_move",
                                    f"  Warning: Stockfish returned no move at level {game['level']}; dropping game.",
                                )
                            game["invalid"] = True
                            game["ply_count"] = max_half_moves
                            continue
                        batched_player.record_state(game["state"], game["board"])
                        game["board"].push(move)
                        batched_player.on_move_played(game["state"], move)
                        game["ply_count"] += 1
                    stockfish_move_time_s += time.perf_counter() - stockfish_t0

                finished_games: list[dict] = []
                still_active = []
                for game in active_games:
                    if game["ply_count"] >= max_half_moves or game["board"].is_game_over(claim_draw=True):
                        finished_games.append(game)
                    else:
                        still_active.append(game)
                active_games = still_active
                for game in finished_games:
                    finalize_game(game)

                while idle_engines and not self._is_cancelled():
                    if not pending_tasks and not refill_pending_tasks(worker_slots):
                        break
                    worker_slot, engine = idle_engines.pop()
                    launch_next_game(worker_slot, engine)
        finally:
            for game in active_games:
                batched_player.close_state(game["state"])
            if self._is_cancelled():
                executor.shutdown(wait=False, cancel_futures=True)
            else:
                executor.shutdown(wait=True, cancel_futures=False)
            if self._is_cancelled():
                for engine in opened_engines:
                    self._force_close_engine(engine)
                self._unregister_worker_engines(opened_engines)
            else:
                self._release_batched_engines(opened_engines)
            idle_engines.clear()
            active_games.clear()

        if stats_out is not None:
            stats_out["model_move_calls"] = int(model_move_calls)
            stats_out["model_move_positions"] = int(model_move_positions)
            stats_out["model_move_time_s"] = float(model_move_time_s)
            stats_out["stockfish_move_time_s"] = float(stockfish_move_time_s)
            stats_out["worker_game_counts"] = list(worker_game_counts)
            if use_mcts:
                stats_out["mcts_search_calls"] = int(mcts_search_calls)
                stats_out["mcts_fresh_simulations"] = int(mcts_fresh_simulations)
                stats_out["mcts_light_metadata"] = _finalize_mcts_light_metadata(
                    mcts_light_metadata, mcts_search_calls
                )
                stats_out["mcts_avg_simulations_per_move"] = (
                    float(mcts_fresh_simulations) / float(mcts_search_calls)
                    if mcts_search_calls > 0
                    else 0.0
                )
            if use_mcts and batched_player.multi_mcts is not None:
                mcts_profile = batched_player.multi_mcts.get_profile_stats()
                stats_out["mcts_nn_inference_calls"] = int(
                    mcts_profile.get("nn_inference_calls", 0) or 0
                )
                stats_out["mcts_nn_inference_batch_items"] = int(
                    mcts_profile.get("nn_inference_batch_items", 0) or 0
                )
                stats_out["central_inference_requests"] = int(
                    mcts_profile.get("central_inference_requests", 0) or 0
                )
                stats_out["central_inference_server_batch_items"] = int(
                    mcts_profile.get("central_inference_server_batch_items", 0) or 0
                )
                for profile_key in (
                    "central_inference_remote_wait_time",
                    "central_inference_request_put_time",
                    "central_inference_server_queue_wait_time",
                    "central_inference_server_total_time",
                    "central_inference_server_forward_time",
                    "central_inference_server_h2d_time",
                    "central_inference_server_d2h_time",
                ):
                    stats_out[profile_key] = float(mcts_profile.get(profile_key, 0.0) or 0.0)
        else:
            self._last_elo_batch_stats = {
                "model_move_calls": int(model_move_calls),
                "model_move_positions": int(model_move_positions),
                "model_move_time_s": float(model_move_time_s),
                "stockfish_move_time_s": float(stockfish_move_time_s),
                "worker_game_counts": list(worker_game_counts),
            }
            if use_mcts:
                self._last_elo_batch_stats.update(
                    {
                        "mcts_search_calls": int(mcts_search_calls),
                        "mcts_fresh_simulations": int(mcts_fresh_simulations),
                        "mcts_light_metadata": _finalize_mcts_light_metadata(
                            mcts_light_metadata, mcts_search_calls
                        ),
                        "mcts_avg_simulations_per_move": (
                            float(mcts_fresh_simulations) / float(mcts_search_calls)
                            if mcts_search_calls > 0
                            else 0.0
                        ),
                    }
                )
            if use_mcts and batched_player.multi_mcts is not None:
                mcts_profile = batched_player.multi_mcts.get_profile_stats()
                self._last_elo_batch_stats.update(
                    {
                        "mcts_nn_inference_calls": int(mcts_profile.get("nn_inference_calls", 0) or 0),
                        "mcts_nn_inference_batch_items": int(
                            mcts_profile.get("nn_inference_batch_items", 0) or 0
                        ),
                        "central_inference_requests": int(
                            mcts_profile.get("central_inference_requests", 0) or 0
                        ),
                        "central_inference_server_batch_items": int(
                            mcts_profile.get("central_inference_server_batch_items", 0) or 0
                        ),
                        "central_inference_remote_wait_time": float(
                            mcts_profile.get("central_inference_remote_wait_time", 0.0) or 0.0
                        ),
                        "central_inference_request_put_time": float(
                            mcts_profile.get("central_inference_request_put_time", 0.0) or 0.0
                        ),
                        "central_inference_server_queue_wait_time": float(
                            mcts_profile.get("central_inference_server_queue_wait_time", 0.0) or 0.0
                        ),
                        "central_inference_server_total_time": float(
                            mcts_profile.get("central_inference_server_total_time", 0.0) or 0.0
                        ),
                        "central_inference_server_forward_time": float(
                            mcts_profile.get("central_inference_server_forward_time", 0.0) or 0.0
                        ),
                        "central_inference_server_h2d_time": float(
                            mcts_profile.get("central_inference_server_h2d_time", 0.0) or 0.0
                        ),
                        "central_inference_server_d2h_time": float(
                            mcts_profile.get("central_inference_server_d2h_time", 0.0) or 0.0
                        ),
                    }
                )

        if (
            sum(worker_game_counts) > 0
            and stats_out is None
            and bool(self.elo_config.get("elo_verbose_worker_stats", False))
        ):
            print(f"  Info: Elo games/worker: {_format_worker_game_counts(worker_game_counts)}")

        return all_opponent_elos, all_scores, all_game_indices

    def _play_game(
        self,
        engine: chess.engine.SimpleEngine,
        player: _ModelPlayer,
        game_idx: int,
        model_is_white: bool,
        sf_time_limit: float,
        max_moves: int,
    ) -> float | None:
        """
        Play a single game. Returns score from the model perspective:
        1.0 = win, 0.5 = draw, 0.0 = loss. Returns None when cancelled.
        """
        if self._is_cancelled():
            return None

        player.reset()
        engine_game = object()
        board = self._initial_board(
            game_idx,
            record_state=player.record_state,
            on_move_played=player.on_move_played,
        )

        for _ in range(max_moves * 2):  # max half-moves
            if self._is_cancelled():
                return None
            if board.is_game_over(claim_draw=True):
                break

            model_turn = (board.turn == chess.WHITE) == model_is_white

            if model_turn:
                # Model plays
                move = player.best_move(board)
                if move is None or move not in board.legal_moves:
                    self._log_limited(
                        "elo_model_move_fail",
                        "  Warning: model returned no legal move; dropping game.",
                    )
                    return None
            else:
                # Stockfish plays
                result = engine.play(
                    board,
                    self._stockfish_limit(sf_time_limit),
                    game=engine_game,
                )
                move = result.move
                if move is None or move not in board.legal_moves:
                    self._log_limited(
                        "elo_stockfish_move_fail",
                        "  Warning: Stockfish returned no legal move; dropping game.",
                    )
                    return None

            # Store the position only after move selection, so the history
            # contains prior positions rather than duplicating the current one.
            player.record_state(board)
            board.push(move)
            player.on_move_played(move)

        # Determine result
        return self._score_game_result(board, model_is_white)

    def _stockfish_limit(self, time_limit: float) -> chess.engine.Limit:
        """Use a fixed node budget when configured, otherwise the time limit."""
        nodes = stockfish_nodes_per_move(self.elo_config)
        if nodes:
            return chess.engine.Limit(nodes=nodes)
        return chess.engine.Limit(time=time_limit)


# ---------------------------------------------------------------------------
# Convenience wrapper for the training loop
# ---------------------------------------------------------------------------

def estimate_model_elo(
    model: torch.nn.Module,
    config: dict,
    device: torch.device,
    elo_config: dict | None = None,
    stop_event=None,
) -> dict:
    """
    High-level function called from the training loop.

    Args:
        model: chess policy/value model in eval mode.
        config: Full training config dict.
        device: torch device.
        elo_config: elo_estimation section of config (or auto-read from config).

    Returns:
        dict  (see EloEstimator.estimate)
    """
    if elo_config is None:
        elo_config = config.get("elo_estimation", {})

    stockfish_path = elo_config.get("stockfish_path", "stockfish")
    levels = None
    games_per_level = elo_config.get("games_per_level")
    sf_time = elo_config.get("stockfish_time_limit", 0.05)
    max_moves = elo_config.get("max_moves", 150)
    use_mcts = elo_config.get("use_mcts", False)
    simulations = elo_config.get("mcts_simulations", 100)
    workers = elo_config.get("workers", 0)

    estimator = EloEstimator(
        model,
        config,
        device,
        stockfish_path,
        stop_event=stop_event,
        elo_config=elo_config,
    )
    return estimator.estimate(
        levels=levels,
        games_per_level=games_per_level,
        stockfish_time_limit=sf_time,
        max_moves=max_moves,
        use_mcts=use_mcts,
        simulations=simulations,
        workers=workers,
    )

