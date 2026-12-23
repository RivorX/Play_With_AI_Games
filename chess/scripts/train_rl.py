"""
Reinforcement Learning Training Script with Comprehensive Metrics

NEW Features:
- Policy Accuracy tracking during training
- Value MAE monitoring
- Enhanced self-play statistics
"""

import os
import sys
import argparse
import signal
import shutil
import contextlib
import csv
import hashlib
import json
import random
import subprocess
from collections import defaultdict

try:
    sys.stdout.reconfigure(errors="replace")
    sys.stderr.reconfigure(errors="replace")
except Exception:
    pass

# Windows multiprocessing ("spawn") starts worker processes by re-running this script as __mp_main__.
# Ignore Ctrl+C inside spawned children to avoid noisy KeyboardInterrupt tracebacks during heavy imports.
def _is_spawned_worker_process():
    # multiprocessing.spawn executes the main script with runpy under
    # "__mp_main__" before installing the child-side parent_process object.
    # Checking parent_process() here misses the spawn preparation phase.
    return __name__ == "__mp_main__"


if _is_spawned_worker_process():
    # Every Windows ``spawn`` child imports NumPy/PyTorch before its worker
    # entry point can call ``torch.set_num_threads(1)``.  Without setting the
    # native runtime limits here, each CPU-only MCTS/eval process creates its
    # own OpenMP/MKL/BLAS pools and reserves hundreds of MiB of avoidable
    # private address space.  The actual parallelism lives across processes
    # and games, so one native thread per child preserves search throughput.
    for _thread_env_name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[_thread_env_name] = "1"
    # Native runtimes (MKL/Fortran/OpenMP) used by numpy/torch may print noisy
    # "forrtl: error (200)" on Ctrl+C in spawned workers. Keep children out of
    # console Ctrl+C handling; parent process performs graceful shutdown.
    os.environ.setdefault("FOR_DISABLE_CONSOLE_CTRL_HANDLER", "TRUE")
    os.environ.setdefault("KMP_HANDLE_SIGNALS", "0")
    try:
        import ctypes
        ctypes.windll.kernel32.SetConsoleCtrlHandler(None, True)
    except Exception:
        pass
    try:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    except Exception:
        pass

from pathlib import Path
import gc
import copy
import time
import pickle
import tempfile
import math
import queue
import threading
from datetime import datetime

script_dir = Path(__file__).parent
sys.path.insert(0, str(script_dir.parent))

if not _is_spawned_worker_process():
    # Spawned worker targets live in src.* modules and import their own
    # dependencies. Skip the training coordinator, replay, evaluation, and
    # plotting import graph in every spawned worker process.
    import torch
    import torch.multiprocessing as mp
    import numpy as np
    from tqdm import tqdm

    from src.config import DEFAULT_ARCHITECTURE_ID, default_config_path, load_project_config
    from src.mcts.policy_budget import completed_search_count
    from src.mcts.q_delta import (
        Q_DELTA_HIST_BINS as _Q_DELTA_HIST_BINS,
        USEFUL_SEARCH_Q_DELTA_MIN,
        q_delta_histogram as _q_delta_histogram,
        q_delta_percentile_from_histogram as _q_delta_percentile_from_histogram,
    )

    from src.model import (
        MODEL_REGISTRY,
        config_for_model_spec,
        create_model,
        load_checkpoint_file,
        normalize_state_dict_keys,
        resolve_model_spec,
        save_checkpoint,
    )
    from src.models.checkpoints import restore_rng_state
    from src.training.optimizers import (
        build_chess_optimizer,
        is_muon_optimizer,
        normalize_normuon_axis,
        normalize_optimizer_name,
    )
    from src.game import backend as chess
    from src.mcts.native import get_native_mcts

    from src.mcts.search import (
        MultiGameBatchMCTS,
        _board_position_key as _reanalysis_position_key,
        _resolve_dynamic_simulation_budget,
        _resolve_replay_max_policy_targets,
        _search_correction_metadata,
    )
    from src.selfplay.workers import run_selfplay_worker

    # Import training modules
    from src.common.logger import TrainingLogger
    from src.common.msvc import prepare_windows_msvc_environment
    from src.common.torch_cache import configure_torch_compile_cache
    from src.evaluation.elo_trend import TrainingEloHistory
    from src.evaluation.elo_runner import (
        build_final_elo_config,
        build_final_mcts_elo_configs,
        checkpoint_elo_seed,
        elo_inconclusive_lines,
        elo_rating_method_line,
        elo_protocol_matches_settings,
        elo_protocol_settings,
        run_elo_check,
        safe_float as _safe_float,
    )
    from src.models.catalog import load_checkpoint_metadata, persist_checkpoint_elo_metadata
    from src.models.data.nested_cnn_v10.encoder import (
        resolve_repetition_plane_mode as _resolve_repetition_plane_mode,
    )
    from src.training.rl.replay import (
        REPLAY_SOURCE_CHAMPION,
        ReplayBuffer,
    )
    from src.training.rl.search_control import RegretOpeningArchive
    from src.training.rl.version_replay import VersionReplayStats, weight_policy_versions
    from src.training.rl.backbone_lr import (
        backbone_factor, backbone_learning_rate, update_backbone_factor,
    )
    from src.training.rl.wdl_calibration import calibrate_il_wdl
    from src.training.rl.telemetry import UpdateCounts, arena_signals, audit_signals, replay_signals
    from src.training.rl.correction_audit import (
        CORRECTION_AUDIT_MAX_ROWS,
        correction_audit_metrics,
        trained_correction_metrics,
        correction_transfer_by_budget,
        evaluate_correction_cohort,
        holdout_brier_change,
        holdout_metrics,
        holdout_policy_transfer,
    )
    from src.training.rl.trainer import (
        IterationWeightAverage,
        begin_value_head_warmup,
        build_iteration_reference,
        close_eval_central_runtime,
        evaluate_models,
        evaluate_models_no_mcts,
        is_transient_cuda_error,
        prepare_eval_central_runtime,
        _resolve_eval_opening_lines,
        _policy_correction_fraction_metrics as _policy_correction_fractions,
        sparse_policy_kl_from_ce,
        train_on_batch_rl,
    )
    from src.training.rl.startup import (
        apply_rl_startup_plan,
        _resume_archive_forkable_changes as _resume_archive_forkable_changes,
        plan_rl_startup,
        select_best_il_checkpoint,
    )
    from src.training.rl.console import compact_path, dominant_stage, format_duration, print_panel
    from src.training.rl.profiler import print_selfplay_profiler
    from src.training.rl.persistent_pool import (
        _resolve_central_inference_server_count,
        borrow_selfplay_central_runtime,
        get_or_create_selfplay_pool,
        _shutdown_selfplay_pool,
        _terminate_workers,
        _is_interrupt_exit_code,
    )
    from src.training.il.auto_tune import resolve_rl_hyperparameters
    from src.common.metrics import MetricsCalculator
    from src.common.runtime import (
        build_rl_experiment_name,
        build_model_architecture_metadata,
        architecture_scoped_directory,
        legacy_architecture_scoped_file,
        model_alias_file,
        versioned_checkpoint_paths,
        cleanup_interrupted_log_csv,
    )
    from src.common.syzygy import ensure_syzygy_tables, describe_syzygy_status
    from src.evaluation.rl_promotion import (
        anchor_candidate_needs_more_games as _anchor_candidate_needs_more_games,
        attach_paired_score_stats as _attach_paired_score_stats,
        combine_eval_stats as _combine_eval_stats,
        empty_eval_stats as _empty_eval_stats,
        eval_mcts_move_metrics as _eval_mcts_move_metrics,
        _paired_evidence_error,
        paired_score_standard_error as _paired_score_standard_error,
        promotion_anchor_safety_decision as _promotion_anchor_safety_decision,
        promotion_confirmation_decision as _promotion_confirmation_decision,
        promotion_eval_has_full_evidence as _promotion_eval_has_full_evidence,
        promotion_raw_nn_decision as _promotion_nn_safety_decision,
        safe_score_rate as _safe_score_rate,
        score_rate_lower_bound as _score_rate_lower_bound,
        score_rate_upper_bound as _score_rate_upper_bound,
        evaluate_mcts_selector_funnel as _run_cumulative_promotion_funnel,
    )
    from src.evaluation.rl_candidate_archive import (
        MctsCandidateArchive,
        immutable_run_identity as _immutable_candidate_archive_identity,
        model_state_sha256 as _model_state_sha256,
        json_sha256 as _json_sha256,
        restore_candidate_archive_identity as _restore_candidate_archive_identity,
        fork_candidate_archive_identity as _fork_candidate_archive_identity,
        sha256_file as _sha256_file,
    )

    try:
        from src.evaluation.promotion_holdout import (
            promotion_holdout_suite_capacity,
            promotion_holdout_ledger_status,
            promotion_holdout_root_status,
            reserve_promotion_holdout_suites,
            reserve_promotion_holdout_roots,
            finish_promotion_holdout_reservation,
            validate_promotion_holdout_bank,
        )
        _PROMOTION_HOLDOUT_IMPORT_ERROR = None
    except Exception as _promotion_holdout_import_exc:
        # Keep diagnostics importable if the bank package is missing; promotion
        # fails closed before it can record or use holdout evidence.
        promotion_holdout_suite_capacity = None
        promotion_holdout_ledger_status = None
        promotion_holdout_root_status = None
        reserve_promotion_holdout_suites = None
        reserve_promotion_holdout_roots = None
        finish_promotion_holdout_reservation = None
        validate_promotion_holdout_bank = None
        _PROMOTION_HOLDOUT_IMPORT_ERROR = (
            f"{type(_promotion_holdout_import_exc).__name__}: "
            f"{_promotion_holdout_import_exc}"
        )



_LAST_RUN_LOG_CSV = None
_LAST_RUN_LOG_PNG = None
# Keep one replay pass per iteration, but avoid collapsing it into a handful of
# huge-batch updates.  The rl34 replay pass took only ~38 s inside an ~8.5 min
# iteration, while 34 giant-batch steps needed roughly twenty iterations to
# turn strong targets into a promotable model.  Forty-eight updates preserve
# sample coverage and add little compute, but make each iteration a materially
# larger optimization step.
_TARGET_OPTIMIZER_STEPS_PER_REPLAY_PASS = 48
# Keep the measured short warm-up even for a longer run. The cosine itself must
# span the requested run so useful updates do not collapse to the floor at i61.
_RL_LR_WARMUP_REFERENCE_ITERATIONS = 60
# Anchor decides whether a promoted checkpoint may replace a long-lived safety
# baseline.  A close result is therefore allowed to continue to 192 games; the
# sequential gate still stops obvious wins/losses after the initial batch.
_ANCHOR_CANDIDATE_MAX_GAMES = 192
_CHAMPION_REPLAY_MIN_FRACTION = 0.05
_CHAMPION_REPLAY_DECAY_ITERATIONS = 8
_PROMOTION_CONFIRMATION_GAMES = 192
_PROMOTION_CONFIRMATION_OPENINGS = 96
_PROMOTION_CONFIRMATION_INDEPENDENT_384_GAMES = 384
_PROMOTION_CONFIRMATION_INDEPENDENT_384_OPENINGS = 192
_PROMOTION_CONFIRMATION_SCORE_MIN = 0.53
_PROMOTION_CONFIRMATION_LB_MIN = 0.50
_PROMOTION_CONFIRMATION_Z_MIN = 1.645
_PROMOTION_CONFIRMATION_CONFIG_DEFAULTS = {
    'promotion_confirmation_games': _PROMOTION_CONFIRMATION_GAMES,
    'promotion_confirmation_openings': _PROMOTION_CONFIRMATION_OPENINGS,
    'promotion_confirmation_score_rate_min': _PROMOTION_CONFIRMATION_SCORE_MIN,
    'promotion_confirmation_score_lower_bound_min': _PROMOTION_CONFIRMATION_LB_MIN,
    'promotion_confirmation_suite_offset': 0,
    'promotion_confirmation_mode': 'legacy_192',
    'promotion_confirmation_reserved_suite_indices': [],
}
_MCTS_BUDGET_QUALITY_RAW_FIELDS = (
    'samples',
    'useful_change_count',
    'policy_kl_sum',
    'target_entropy_sum',
    'fresh_sim_sum',
    'fresh_sim_samples',
    'fresh_budget_sum',
)
_MCTS_BUDGET_QUALITY_COUNT_FIELDS = {
    'samples', 'useful_change_count', 'fresh_sim_samples',
}
_ACTOR_GUARD_FAILURES = 2
_ACTOR_GUARD_CONTRACT_VERSION = 4
_RL_HOLDOUT_FRACTION = 0.05
_RL_HOLDOUT_MAX_POSITIONS = 8192
# Older checkpoints saved replay periodically. New ones always publish a
# matching snapshot before replacing latest.pt.
_LEGACY_REPLAY_MAX_LAG = 5


def _apply_promotion_confirmation_config_defaults(rl_cfg):
    """Keep pre-confirmation resume configs usable with the current gate."""
    if not isinstance(rl_cfg, dict):
        raise TypeError('reinforcement_learning config must be a dictionary')
    for key, value in _PROMOTION_CONFIRMATION_CONFIG_DEFAULTS.items():
        rl_cfg.setdefault(key, value)
    return rl_cfg


def _merge_mcts_budget_quality_levels(target, source):
    """Add raw per-budget sums/counts from one self-play result into another."""
    source_levels = dict((source or {}).get('mcts_budget_quality_levels_raw') or {})
    if not source_levels:
        return
    target_levels = target.setdefault('mcts_budget_quality_levels_raw', {})
    for level, raw in source_levels.items():
        if not isinstance(raw, dict):
            continue
        bucket = target_levels.setdefault(
            str(level),
            {
                field: (0 if field in _MCTS_BUDGET_QUALITY_COUNT_FIELDS else 0.0)
                for field in _MCTS_BUDGET_QUALITY_RAW_FIELDS
            },
        )
        for field in _MCTS_BUDGET_QUALITY_RAW_FIELDS:
            value = raw.get(field, 0)
            try:
                bucket[field] += (
                    int(value or 0)
                    if field in _MCTS_BUDGET_QUALITY_COUNT_FIELDS
                    else float(value or 0.0)
                )
            except (TypeError, ValueError, OverflowError):
                continue


def _summarize_mcts_budget_quality_levels(raw_levels):
    """Build per-budget metrics from merged raw totals using their own denominators."""
    ordered_levels = sorted(
        (str(key) for key in dict(raw_levels or {}) if str(key) != 'other'),
        key=lambda key: (0, int(key)) if key.isdigit() else (1, key),
    )
    if 'other' in dict(raw_levels or {}):
        ordered_levels.append('other')
    summary = {}
    for level in ordered_levels:
        raw = dict((raw_levels or {}).get(level) or {})
        samples = max(0, int(raw.get('samples', 0) or 0))
        useful = max(0, int(raw.get('useful_change_count', 0) or 0))
        fresh_samples = max(0, int(raw.get('fresh_sim_samples', 0) or 0))
        fresh_budget_sum = max(0.0, float(raw.get('fresh_budget_sum', 0.0) or 0.0))
        fresh_sim_sum = max(0.0, float(raw.get('fresh_sim_sum', 0.0) or 0.0))
        summary[level] = {
            'samples': samples,
            'useful_change_count': useful,
            'useful_change_rate': useful / samples if samples > 0 else None,
            'policy_kl_mean': (
                float(raw.get('policy_kl_sum', 0.0) or 0.0) / samples
                if samples > 0 else None
            ),
            'target_entropy_mean': (
                float(raw.get('target_entropy_sum', 0.0) or 0.0) / samples
                if samples > 0 else None
            ),
            'fresh_simulations_mean': (
                fresh_sim_sum / fresh_samples if fresh_samples > 0 else None
            ),
            'fresh_simulations_known_fraction': (
                fresh_samples / samples if samples > 0 else 0.0
            ),
            'fresh_sim_share': (
                fresh_sim_sum / fresh_budget_sum if fresh_budget_sum > 0.0 else None
            ),
        }
    return summary


def _reanalysis_search_accounting(metadata):
    """Keep reanalysis provenance aligned with the replacement policy target."""
    metadata = dict(metadata or {})
    return {
        'simulation_budget': metadata.get('simulation_budget'),
        'simulations_used': metadata.get('simulations_used'),
        'fresh_simulations_used': metadata.get('fresh_simulations_used'),
        'inherited_visit_credit': metadata.get('inherited_visit_credit'),
    }


def _summarize_reanalysis_effective_simulations(values, updated_count, complete=True):
    """Summarize actual budgets only when every updated row is accounted for."""
    result = {
        'reanalyse_simulations_mean': None,
        'reanalyse_simulations_min': None,
        'reanalyse_simulations_max': None,
    }
    updated_count = max(0, int(updated_count))
    if updated_count <= 0 or not complete or len(values) != updated_count:
        return result
    counts = [int(value) for value in values]
    if any(value < 0 for value in counts):
        return result
    result['reanalyse_simulations_mean'] = float(np.mean(counts))
    result['reanalyse_simulations_min'] = int(min(counts))
    result['reanalyse_simulations_max'] = int(max(counts))
    return result


def _reanalysis_simulation_budget(position, minimum_simulations=192):
    """Preserve each replay row's earlier search effort during refresh.

    The configured value is a floor. Recorded assigned/effective/fresh budgets
    can raise it for a row; legacy search-visit counts are only a fallback when
    assigned or fresh budget provenance is missing.
    """
    budget = max(1, int(minimum_simulations))
    position = dict(position or {})
    prior_budgets = []
    for key in (
        'search_budget_assigned',
        'search_simulations_effective',
        'search_simulations_fresh',
    ):
        value = position.get(key)
        if isinstance(value, bool) or value is None:
            continue
        try:
            count = int(value)
        except (TypeError, ValueError, OverflowError):
            continue
        if count >= 0 and float(value) == count:
            prior_budgets.append(count)

    assigned = position.get('search_budget_assigned')
    fresh = position.get('search_simulations_fresh')
    has_assigned = assigned is not None and _is_nonnegative_int(assigned)
    has_fresh = fresh is not None and _is_nonnegative_int(fresh)
    if not (has_assigned and has_fresh):
        visits = position.get('search_visits')
        if visits is not None and not isinstance(visits, bool):
            try:
                visit_count = int(visits)
            except (TypeError, ValueError, OverflowError):
                visit_count = -1
            if visit_count >= 0 and float(visits) == visit_count:
                prior_budgets.append(visit_count)

    return max([budget, *prior_budgets])


def _is_nonnegative_int(value):
    if isinstance(value, bool):
        return False
    try:
        integer = int(value)
        return integer >= 0 and float(value) == integer
    except (TypeError, ValueError, OverflowError):
        return False


def _accumulate_mcts_quality_stats(target, source):
    """Merge one self-play result into the run-level quality accumulator."""
    source = dict(source or {})
    if source.get('mcts_q_delta_values') is not None:
        values = target.setdefault('mcts_q_delta_values', [])
        values.extend(list(source.get('mcts_q_delta_values') or []))
    if source.get('mcts_changed_q_delta_values') is not None:
        values = target.setdefault('mcts_changed_q_delta_values', [])
        values.extend(list(source.get('mcts_changed_q_delta_values') or []))
    _merge_q_delta_histogram(
        target,
        'mcts_q_delta_hist',
        source.get('mcts_q_delta_hist'),
        source.get('mcts_q_delta_values'),
    )
    _merge_q_delta_histogram(
        target,
        'mcts_changed_q_delta_hist',
        source.get('mcts_changed_q_delta_hist'),
        source.get('mcts_changed_q_delta_values'),
    )
    for key in [
        'policy_target_sample_count',
        'policy_target_challenge_delta_intervention_count',
        'mcts_prior_agreement_samples',
        'mcts_prior_agreement_sum',
        'mcts_prior_changed_count',
        'mcts_prior_top_visit_prob_sum',
        'mcts_top_prior_prob_sum',
        'mcts_policy_kl_sum',
        'mcts_top_visit_prob_sum',
        'mcts_visit_gap_sum',
        'mcts_visit_entropy_sum',
        'mcts_good_target_count',
        'mcts_explored_prior_mass_sum',
        'mcts_visited_move_count_sum',
        'mcts_legal_move_count_sum',
        'mcts_visit_coverage_ratio_sum',
        'gumbel_action_budget_sum',
        'gumbel_considered_actions_sum',
        'gumbel_initial_round_visits_sum',
        'gumbel_width_adapted_count',
        'mcts_q_delta_samples',
        'mcts_q_delta_sum',
        'mcts_changed_to_lower_q_count',
        'mcts_changed_to_higher_q_count',
        'mcts_changed_q_delta_samples',
        'mcts_changed_q_delta_sum',
    ]:
        target[key] = float(target.get(key, 0.0)) + float(source.get(key, 0.0) or 0.0)


    for phase in ('opening', 'middlegame', 'endgame'):
        for suffix in ('samples', 'changed_count'):
            key = f'mcts_phase_{phase}_{suffix}'
            target[key] = float(target.get(key, 0.0)) + float(source.get(key, 0.0) or 0.0)
    for budget in (64, 128, 192, 256, 320):
        prefix = f'mcts_budget_{budget}'
        for suffix in (
            'samples',
            'useful_change_count',
            'policy_kl_sum',
            'target_entropy_sum',
            'fresh_sim_sum',
            'budget_sum',
        ):
            key = f'{prefix}_{suffix}'
            target[key] = float(target.get(key, 0.0)) + float(source.get(key, 0.0) or 0.0)
    _merge_mcts_budget_quality_levels(target, source)


def _teacher_cap_kld_sufficient_stats(source):
    """Read raw chunk sums or final means without averaging means unweighted."""
    source = dict(source or {})
    result = {}
    for label, raw_name, mean_name in (
        ('selected', 'teacher_cap_kld_selected', 'teacher_cap_selected_policy_kld'),
        ('dropped', 'teacher_cap_kld_dropped', 'teacher_cap_dropped_policy_kld'),
    ):
        raw_count_key = f'{raw_name}_count'
        raw_sum_key = f'{raw_name}_sum'
        if raw_count_key in source:
            count = max(0, int(source.get(raw_count_key, 0) or 0))
            try:
                total = float(source.get(raw_sum_key, 0.0) or 0.0)
            except (TypeError, ValueError, OverflowError):
                total = 0.0
        else:
            count = max(0, int(source.get(f'{mean_name}_count', 0) or 0))
            mean = source.get(f'{mean_name}_mean')
            try:
                total = float(mean) * count if mean is not None else 0.0
            except (TypeError, ValueError, OverflowError):
                total = 0.0
        if not math.isfinite(total):
            total = 0.0
            count = 0
        if count <= 0:
            total = 0.0
        result[f'{label}_sum'] = total
        result[f'{label}_count'] = count
    return result


def _validate_promotion_confirmation_setup(rl_cfg, full_config=None):
    """Validate the promotion holdout contract before self-play."""
    _apply_promotion_confirmation_config_defaults(rl_cfg)
    promotion_protocol = str(rl_cfg.get('promotion_protocol', 'legacy_funnel'))
    if promotion_protocol not in {'paired_sprt', 'legacy_funnel'}:
        raise ValueError(f'Unsupported promotion_protocol: {promotion_protocol!r}')
    if promotion_protocol == 'paired_sprt':
        arena_max_games = int(rl_cfg.get('arena_max_games', 256))
        arena_batch_games = int(rl_cfg.get('arena_batch_games', 32))
        if not (8 <= arena_batch_games <= arena_max_games <= 256 and arena_max_games % 2 == arena_batch_games % 2 == 0):
            raise ValueError('Paired SPRT requires even arena sizes between 8 and 256 games')
        if int(rl_cfg.get('arena_simulations', 192)) < 1:
            raise ValueError('arena_simulations must be positive')
        null_score = float(rl_cfg.get('arena_null_score', 0.50))
        alternative = float(rl_cfg.get('arena_alternative_score', 0.55))
        if not 0.5 <= null_score < alternative < 1.0:
            raise ValueError('Arena hypotheses require 0.5 <= null score < alternative score < 1')
        for key in ('arena_alpha', 'arena_beta'):
            if not 0.0 < float(rl_cfg.get(key, 0.05 if key == 'arena_alpha' else 0.10)) < 1.0:
                raise ValueError(f'{key} must be between zero and one')
    if _PROMOTION_HOLDOUT_IMPORT_ERROR:
        raise RuntimeError(
            'RL startup aborted before self-play: promotion holdout bank '
            f'is unavailable ({_PROMOTION_HOLDOUT_IMPORT_ERROR}).'
        )
    required_holdout_apis = [
        promotion_holdout_suite_capacity,
        promotion_holdout_ledger_status,
        finish_promotion_holdout_reservation,
        validate_promotion_holdout_bank,
    ]
    if promotion_protocol == 'paired_sprt':
        required_holdout_apis.extend((promotion_holdout_root_status, reserve_promotion_holdout_roots))
    else:
        required_holdout_apis.append(reserve_promotion_holdout_suites)
    if any(item is None for item in required_holdout_apis):
        raise RuntimeError(
            'RL startup aborted before self-play: promotion holdout '
            'selector or validator is unavailable.'
        )
    try:
        if validate_promotion_holdout_bank() is not True:
            raise ValueError('holdout bank validator did not return true')
        suite_capacity = int(promotion_holdout_suite_capacity())
        suite_offset = int(rl_cfg.get('promotion_confirmation_suite_offset', 0) or 0)
        mode = str(rl_cfg.get('promotion_confirmation_mode', 'legacy_192'))
        if mode not in ('legacy_192', 'independent_384'):
            raise ValueError(f'unsupported promotion confirmation mode {mode!r}')
        if suite_offset < 0 or suite_offset >= suite_capacity:
            raise ValueError(
                f'promotion confirmation suite offset {suite_offset} is outside '
                f'the bank capacity {suite_capacity}'
            )
        reserved_indices = tuple(
            int(index)
            for index in (rl_cfg.get('promotion_confirmation_reserved_suite_indices') or ())
        )
        if len(set(reserved_indices)) != len(reserved_indices):
            raise ValueError('reserved promotion confirmation suites contain duplicates')
        if any(index < 0 or index >= suite_capacity for index in reserved_indices):
            raise ValueError('reserved promotion confirmation suite is outside bank capacity')
        if promotion_protocol == 'paired_sprt':
            if promotion_holdout_root_status is None:
                raise RuntimeError('paired promotion root-capacity selector is unavailable')
            ledger_status = promotion_holdout_root_status(
                reserved_indices=reserved_indices,
                preferred_start_index=suite_offset,
            )
            required_capacity = arena_max_games // 2
            available_capacity = int(ledger_status.get('remaining_roots', 0))
            capacity_label = 'unique roots'
        else:
            ledger_status = promotion_holdout_ledger_status(
                reserved_indices=reserved_indices,
                preferred_start_index=suite_offset,
            )
            required_capacity = 2 if mode == 'independent_384' else 1
            available_capacity = int(ledger_status.get('remaining', 0))
            capacity_label = 'suites'
        if available_capacity < required_capacity and promotion_protocol != 'paired_sprt':
            raise ValueError(
                'promotion confirmation holdout exhausted before self-play: '
                f'mode={mode}, need={required_capacity} {capacity_label}, '
                f'remaining={available_capacity}, '
                f'capacity={ledger_status.get("root_capacity" if promotion_protocol == "paired_sprt" else "capacity", suite_capacity)}, '
                f'historically_consumed={ledger_status.get("historical_suite_count", "unknown")}, '
                f'ledger={ledger_status.get("ledger_path", "unknown")}'
            )
        if full_config is not None:
            fixed_raw = bool(rl_cfg.get('eval_no_mcts_use_fixed_openings', True))
            raw_initial = int(rl_cfg.get('eval_no_mcts_games', 96) or 96)
            raw_opening_count = len(_resolve_eval_opening_lines(full_config))
            if raw_initial <= 0 or raw_initial % 2:
                raise ValueError(
                    'eval_no_mcts_games must be a positive even number'
                )
            if fixed_raw and raw_initial > 2 * raw_opening_count:
                raise ValueError(
                    'raw-NN diagnostic budget exceeds the unique fixed-opening '
                    f'capacity ({raw_opening_count} pairs / {2 * raw_opening_count} games)'
                )
        if promotion_protocol == 'paired_sprt':
            return
        expected_games, expected_openings = (
            (_PROMOTION_CONFIRMATION_INDEPENDENT_384_GAMES,
             _PROMOTION_CONFIRMATION_INDEPENDENT_384_OPENINGS)
            if mode == 'independent_384'
            else (_PROMOTION_CONFIRMATION_GAMES, _PROMOTION_CONFIRMATION_OPENINGS)
        )
        if int(rl_cfg['promotion_confirmation_games'] or 0) != expected_games:
            raise ValueError(f'{mode} confirmation requires exactly {expected_games} games')
        if int(rl_cfg['promotion_confirmation_openings'] or 0) != expected_openings:
            raise ValueError(
                f'{mode} confirmation requires exactly {expected_openings} paired openings'
            )
        if mode == 'independent_384' and float(rl_cfg.get('promotion_stat_gate_z', 0.0) or 0.0) < _PROMOTION_CONFIRMATION_Z_MIN:
            raise ValueError('independent_384 requires promotion_stat_gate_z >= 1.645')
    except Exception as exc:
        raise RuntimeError(
            'RL startup aborted before self-play: promotion confirmation '
            f'configuration or bank validation failed ({type(exc).__name__}: {exc}).'
        ) from exc


def _source_tree_identity(base_dir):
    """Hash the exact RL-relevant source tree, including untracked files."""
    base_dir = Path(base_dir).resolve()
    # ``main`` passes the chess project directory, while tests and external
    # callers may pass the repository root. Resolve both without silently
    # hashing an empty ``chess/chess`` tree.
    chess_root = base_dir if (base_dir / 'src').is_dir() else base_dir / 'chess'
    roots = (
        chess_root / 'src',
        chess_root / 'scripts',
        chess_root / 'config',
    )
    suffixes = {'.py', '.yaml', '.yml', '.cpp', '.cc', '.cxx', '.h', '.hpp', '.cu', '.cuh'}
    files = []
    for root in roots:
        if root.is_dir():
            files.extend(
                path for path in root.rglob('*')
                if path.is_file() and path.suffix.lower() in suffixes
            )
    if chess_root.is_dir():
        files.extend(path for path in chess_root.glob('test*.py') if path.is_file())

    digest = hashlib.sha256()
    unique_files = sorted(set(files), key=lambda path: path.as_posix().lower())
    for path in unique_files:
        relative = path.relative_to(chess_root).as_posix()
        digest.update(relative.encode('utf-8'))
        digest.update(b'\0')
        with path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        digest.update(b'\0')
    return digest.hexdigest(), len(unique_files)


def _csv_last_iteration(path):
    """Return the latest numeric iteration without loading a whole log frame."""
    try:
        with open(path, "r", newline="", encoding="utf-8", errors="replace") as handle:
            rows = csv.reader(handle)
            header = None
            iteration_index = None
            latest = None
            for raw_row in rows:
                row = [str(cell).replace("\x00", "") for cell in raw_row]
                if not row or str(row[0]).strip().startswith("#"):
                    continue
                if header is None:
                    header = row
                    if "iteration" not in header:
                        return None
                    iteration_index = header.index("iteration")
                    continue
                if iteration_index >= len(row):
                    continue
                try:
                    iteration = int(float(row[iteration_index]))
                except (TypeError, ValueError):
                    continue
                latest = iteration if latest is None else max(latest, iteration)
            return latest
    except (OSError, csv.Error):
        return None


def _resolve_resume_history_csv(
    checkpoint_payload,
    *,
    checkpoint_path,
    base_dir,
    logs_dir,
    experiment_name,
    completed_iteration,
    exclude_path=None,
):
    """Resolve the canonical main CSV belonging to a resumed RL checkpoint."""
    payload = checkpoint_payload if isinstance(checkpoint_payload, dict) else {}
    artifacts = payload.get("rl_run_artifacts")
    if not isinstance(artifacts, dict):
        artifacts = payload.get("run_artifacts")
    artifact_candidates = []
    if isinstance(artifacts, dict):
        artifact_candidates.extend(
            artifacts.get(key)
            for key in ("main_csv", "csv", "log_csv")
        )
    artifact_candidates.extend(
        payload.get(key)
        for key in ("rl_run_log_csv", "run_log_csv", "source_log_csv")
    )
    declared_artifacts = [
        raw_path
        for raw_path in artifact_candidates
        if raw_path is not None and str(raw_path).strip()
    ]
    excluded = Path(exclude_path).resolve() if exclude_path is not None else None
    for raw_path in declared_artifacts:
        candidate = Path(str(raw_path))
        if not candidate.is_absolute():
            candidate = Path(base_dir) / candidate
        if candidate.exists() and (excluded is None or candidate.resolve() != excluded):
            return candidate

    # A checkpoint that names its run artifacts has already established
    # provenance. If those paths were archived or removed, prefix-matching
    # another run can splice unrelated history into the resumed plots.
    if declared_artifacts:
        return None

    csv_dir = Path(logs_dir) / "csv"
    if not csv_dir.exists():
        return None
    candidates = []
    checkpoint_mtime = None
    try:
        checkpoint_mtime = Path(checkpoint_path).stat().st_mtime
    except OSError:
        pass
    model_prefix = "_".join(str(experiment_name).split("_")[:2])
    patterns = [f"{experiment_name}_*.csv"]
    if model_prefix and model_prefix != experiment_name:
        patterns.append(f"{model_prefix}_*.csv")
    discovered = {}
    for pattern in patterns:
        for candidate in csv_dir.glob(pattern):
            discovered[candidate.resolve()] = candidate
    for candidate in discovered.values():
        if candidate.name.endswith(("_performance.csv", "_data_quality.csv", "_progress.csv")):
            continue
        if excluded is not None and candidate.resolve() == excluded:
            continue
        last_iteration = _csv_last_iteration(candidate)
        if last_iteration is None or last_iteration < int(completed_iteration):
            continue
        exact = int(last_iteration) == int(completed_iteration)
        try:
            mtime = candidate.stat().st_mtime
        except OSError:
            mtime = 0.0
        not_newer_than_checkpoint = (
            checkpoint_mtime is None or mtime <= checkpoint_mtime + 5.0
        )
        candidates.append((exact, not_newer_than_checkpoint, mtime, candidate))
    if not candidates:
        return None
    candidates.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return candidates[0][3]


def _rl_run_artifact_metadata(logger, base_dir):
    def _portable(path):
        path = Path(path)
        try:
            return str(path.resolve().relative_to(Path(base_dir).resolve()))
        except (OSError, ValueError):
            return str(path)

    result = {
        "main_csv": _portable(logger.csv_path),
        "performance_csv": _portable(logger.performance_log_path),
        "data_quality_csv": _portable(logger.data_quality_log_path),
    }
    manifest_path = getattr(logger, 'run_manifest_path', None)
    if manifest_path is not None:
        result['run_manifest'] = _portable(manifest_path)
    return result


def _saved_rl_run_version(checkpoint, base_dir):
    """Read the RL run label from checkpoint metadata or its saved manifest."""
    if not isinstance(checkpoint, dict):
        return None
    saved_version = checkpoint.get("rl_run_version")
    if saved_version:
        return str(saved_version)

    artifacts = checkpoint.get("rl_run_artifacts") or {}
    manifest_ref = artifacts.get("run_manifest") if isinstance(artifacts, dict) else None
    if not manifest_ref:
        return None
    manifest_path = Path(str(manifest_ref))
    if not manifest_path.is_absolute():
        manifest_path = Path(base_dir) / manifest_path
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None
    saved_config = manifest.get("effective_config") or {}
    saved_version = (saved_config.get("reinforcement_learning") or {}).get("version")
    return str(saved_version) if saved_version else None


def _write_rl_run_manifest(logger, config, checkpoint_path, base_dir):
    """Persist the exact code/config/checkpoint/seed identity of a quality run."""
    base_dir = Path(base_dir).resolve()

    def _git(*args):
        try:
            completed = subprocess.run(
                ['git', *args],
                cwd=base_dir,
                capture_output=True,
                text=True,
                check=True,
                creationflags=(0x08000000 if os.name == 'nt' else 0),
            )
            return completed.stdout.strip()
        except Exception:
            return ''

    checkpoint_path = Path(checkpoint_path).resolve() if checkpoint_path else None
    checkpoint_sha256 = None
    if checkpoint_path is not None and checkpoint_path.is_file():
        digest = hashlib.sha256()
        with checkpoint_path.open('rb') as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(chunk)
        checkpoint_sha256 = digest.hexdigest()

    manifest_path = Path(logger.csv_path).with_name(
        f"{Path(logger.csv_path).stem}_manifest.json"
    )
    source_tree_sha256, source_tree_file_count = _source_tree_identity(base_dir)
    payload = {
        'created_at': datetime.now().astimezone().isoformat(timespec='seconds'),
        'git_commit': _git('rev-parse', 'HEAD') or None,
        'git_dirty': bool(_git('status', '--porcelain')),
        'source_tree_sha256': source_tree_sha256,
        'source_tree_file_count': source_tree_file_count,
        'checkpoint_path': str(checkpoint_path) if checkpoint_path else None,
        'checkpoint_sha256': checkpoint_sha256,
        'seed': int(config.get('seed', 490050)),
        'worker_seed_stride': 100_003,
        'iteration_seed_stride': 1_000_003,
        'effective_config': config,
    }
    manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str),
        encoding='utf-8',
    )
    logger.run_manifest_path = manifest_path
    return manifest_path


def _update_rl_run_manifest_runtime(logger, **runtime_values):
    """Record resolved mutable capacities without rewriting the input config."""
    manifest_path = getattr(logger, 'run_manifest_path', None)
    if manifest_path is None:
        return False
    manifest_path = Path(manifest_path)
    try:
        payload = json.loads(manifest_path.read_text(encoding='utf-8'))
        runtime = dict(payload.get('effective_runtime', {}) or {})
        runtime.update(runtime_values)
        payload['effective_runtime'] = runtime
        temporary_path = manifest_path.with_suffix(f"{manifest_path.suffix}.tmp")
        temporary_path.write_text(
            json.dumps(payload, indent=2, sort_keys=True, default=str),
            encoding='utf-8',
        )
        os.replace(temporary_path, manifest_path)
        return True
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return False


def _build_eval_config_with_exact_simulations(config, simulations):
    eval_config = dict(config)
    rl_config = dict(config.get('reinforcement_learning', {}) or {})
    rl_config['mcts_simulations'] = max(1, int(simulations))
    rl_config['eval_mcts_simulations_multiplier'] = 1.0
    rl_config['mcts_dynamic_budget_enabled'] = False
    rl_config['eval_mcts_dynamic_budget_enabled'] = False
    eval_config['reinforcement_learning'] = rl_config
    return eval_config


def _update_actor_guard_state(consecutive_failures, guard_safe_now):
    """Switch both colors to the champion only after repeated MCTS regressions."""
    if bool(guard_safe_now):
        return True, 0
    failures = min(
        _ACTOR_GUARD_FAILURES,
        max(0, int(consecutive_failures)) + 1,
    )
    return failures < _ACTOR_GUARD_FAILURES, failures


def _paired_actor_guard(failures, stage, score, games, paired_se, z):
    """SPRT rejects superiority, so require separate evidence of regression."""
    if stage not in {'arena:reject', 'arena:inconclusive', 'arena:accept'}:
        return None
    if score is None or paired_se is None or not games:
        return None
    if not (0 <= score <= 1 and math.isfinite(paired_se) and paired_se >= 0 and games >= 2):
        return None
    upper = _score_rate_upper_bound(score, games, z, standard_error=paired_se)
    return _update_actor_guard_state(failures, upper >= 0.50)


def _resume_paired_guard(history_path, completed_iteration, best_iteration, z):
    """Replay paired decisions and consume each intervention on the next generation."""
    failures = 0
    last_iteration = int(best_iteration)
    try:
        with Path(history_path).open(encoding='utf-8-sig', newline='') as source:
            for row in csv.DictReader(line for line in source if not line.startswith('#')):
                if not str(row.get('iteration', '')).isdigit():
                    continue
                number = int(row['iteration'])
                if number <= last_iteration or number > completed_iteration:
                    continue
                last_iteration = number
                if failures >= _ACTOR_GUARD_FAILURES:
                    failures = 0
                if not str(row.get('eval_stage', '')).startswith('arena:'):
                    continue
                if row['eval_stage'] == 'arena:accept':
                    failures = 0
                    continue
                if not row.get('eval_score_se') or not row.get('score_rate'):
                    continue
                state = _paired_actor_guard(
                    failures, row['eval_stage'], float(row['score_rate']),
                    int(row['eval_games']), float(row['eval_score_se']), z,
                )
                if state is not None:
                    _, failures = state
    except (OSError, csv.Error, KeyError, TypeError, ValueError):
        return True, 0
    return failures < _ACTOR_GUARD_FAILURES, failures


def _actor_guard_failure_is_actionable(eval_stage):
    """Whether a negative preliminary evaluation needs confirmation."""
    return str(eval_stage or '') not in {
        'funnel:preliminary_reject',
        'funnel:preliminary_only',
    }


def _restore_actor_guard_state(runtime_payload, *, is_resume, paired_promotion=True):
    """Restore only states written under the current actor-safety contract."""
    if not bool(is_resume):
        return True, 0, False, False
    payload = dict(runtime_payload or {})
    version = int(payload.get('learner_guard_contract_version', 0) or 0)
    # Only paired SPRT changed in v4. Keep v3 funnel confirmation state.
    if version < (_ACTOR_GUARD_CONTRACT_VERSION if paired_promotion else 3):
        return True, 0, False, True
    safe = bool(payload.get('learner_selfplay_safe', True))
    failures = max(
        0,
        min(
            _ACTOR_GUARD_FAILURES,
            int(payload.get('learner_guard_consecutive_failures', 0) or 0),
        ),
    )
    confirmation_due = bool(payload.get('learner_guard_confirmation_due', False))
    return safe, failures, confirmation_due, False


def _holdout_game_mask(game_ids, seed, assignments):
    """Make the split independent of worker completion order and chunk size."""
    unique, inverse = np.unique(game_ids, return_inverse=True)
    held = np.empty(unique.size, dtype=np.bool_)
    for index, raw_id in enumerate(unique):
        game_id = int(raw_id)
        if game_id < 0:
            raise ValueError("RL holdout requires a non-negative game_id for every replay row.")
        if game_id not in assignments:
            # A local generator per *game*, not per position. Dispatcher job
            # IDs are stable across retries. The seed includes the iteration.
            rng = np.random.default_rng([int(seed), game_id])
            assignments[game_id] = bool(rng.random() < _RL_HOLDOUT_FRACTION)
        held[index] = assignments[game_id]
    return held[inverse.reshape(-1)]


def _split_replay_holdout_positions(positions, *, seed):
    """Reserve complete games so adjacent positions cannot leak into training."""
    positions = list(positions or [])
    if not positions:
        return positions, []
    game_ids = np.fromiter(
        (_ReplayHoldoutRouter._position_game_id(position) for position in positions),
        dtype=np.int64, count=len(positions),
    )
    selected = _holdout_game_mask(game_ids, seed, {})
    training = [position for idx, position in enumerate(positions) if not selected[idx]]
    holdout = [position for idx, position in enumerate(positions) if selected[idx]]
    return training, holdout


class _ReplayHoldoutRouter:
    """Route streamed replay rows to disjoint train/holdout buffers in batches."""

    def __init__(self, training_buffer, holdout_buffer, *, seed):
        self.training_buffer = training_buffer
        self.holdout_buffer = holdout_buffer
        self.seed = int(seed)
        self.training_count = 0
        self.holdout_count = 0
        self._game_assignment = {}
        self.training_game_ids = set()
        self.holdout_game_ids = set()
        self.history_integrity_dropped_positions = 0
        self.training_history_integrity_dropped_positions = 0
        self.holdout_history_integrity_dropped_positions = 0
        self._history_integrity_dropped_game_ids = set()

    def _holdout_mask(self, count, game_ids=None):
        count = max(0, int(count))
        if count <= 0:
            return np.zeros(count, dtype=np.bool_)
        if game_ids is None:
            raise ValueError("RL holdout routing requires game_ids for packed replay.")
        if torch.is_tensor(game_ids):
            game_ids = game_ids.reshape(-1).cpu().numpy()
        else:
            game_ids = np.asarray(game_ids).reshape(-1)
        if game_ids.size != count or game_ids.dtype.kind not in 'iu':
            raise ValueError("RL holdout requires one integer game_id per replay row.")
        return _holdout_game_mask(game_ids, self.seed, self._game_assignment)

    @staticmethod
    def _position_game_id(position):
        return int(position[20]) if len(position) > 20 and position[20] is not None else -1

    def _record_rejected_position(self, game_id):
        self.history_integrity_dropped_positions += 1
        if int(game_id) >= 0:
            self._history_integrity_dropped_game_ids.add(int(game_id))

    def _insert_position(self, buffer, position, *, holdout):
        game_id = self._position_game_id(position)
        accepted = buffer.add(position)
        if not accepted:
            self._record_rejected_position(game_id)
            if holdout:
                self.holdout_history_integrity_dropped_positions += 1
            else:
                self.training_history_integrity_dropped_positions += 1
            return False
        if holdout:
            self.holdout_count += 1
            if game_id >= 0:
                self.holdout_game_ids.add(game_id)
        else:
            self.training_count += 1
            if game_id >= 0:
                self.training_game_ids.add(game_id)
        return True

    def add(self, position):
        game_id = self._position_game_id(position)
        if game_id not in self._game_assignment:
            _holdout_game_mask([game_id], self.seed, self._game_assignment)
        if self._game_assignment[game_id]:
            self._insert_position(self.holdout_buffer, position, holdout=True)
        else:
            self._insert_position(self.training_buffer, position, holdout=False)

    @staticmethod
    def _take_rows(value, indices):
        if value is None:
            return None
        if isinstance(indices, slice):
            return value[indices]
        if torch.is_tensor(value):
            return value[torch.as_tensor(indices, dtype=torch.long)]
        return [value[int(index)] for index in indices]

    def _add_packed_selection(self, buffer, indices, args, kwargs):
        if indices.size <= 0:
            return
        # A chunk often contains only training games, or a contiguous run of
        # holdout rows. Keep tensor views in these cases instead of making a
        # second dense copy of the input batch.
        if int(indices[-1]) - int(indices[0]) + 1 == int(indices.size):
            indices = slice(int(indices[0]), int(indices[-1]) + 1)
        selected_args = tuple(self._take_rows(value, indices) for value in args)
        selected_kwargs = {
            key: (
                value if key == 'packed_board_shape'
                else self._take_rows(value, indices)
            )
            for key, value in kwargs.items()
        }
        selected_kwargs['_history_integrity_checked'] = True
        accepted = buffer.add_packed_batch(*selected_args, **selected_kwargs)
        if int(accepted or 0) != int(indices.stop - indices.start if isinstance(indices, slice) else indices.size):
            raise RuntimeError("Replay history validation changed after holdout routing.")

    def add_packed_batch(self, *args, **kwargs):
        if not args or args[0] is None:
            return
        count = int(args[0].shape[0])
        game_ids = kwargs.get('game_ids')
        if game_ids is None:
            raise ValueError("RL holdout routing requires game_ids for packed replay.")
        all_holdout_mask = self._holdout_mask(count, game_ids)
        keep_mask = self.training_buffer.history_integrity_keep_mask(
            args[0],
            packed_board_shape=kwargs.get('packed_board_shape'),
            game_ply_indices=kwargs.get('game_ply_indices'),
        )
        keep_mask = torch.as_tensor(keep_mask, dtype=torch.bool, device='cpu').reshape(-1)
        keep_indices = torch.nonzero(keep_mask, as_tuple=False).reshape(-1)
        rejected_indices = torch.nonzero(~keep_mask, as_tuple=False).reshape(-1)
        rejected_count = int(rejected_indices.numel())
        self.history_integrity_dropped_positions += rejected_count
        rejected_holdout = int(
            np.count_nonzero(all_holdout_mask[rejected_indices.numpy()])
        )
        rejected_training = rejected_count - rejected_holdout
        self.training_history_integrity_dropped_positions += rejected_training
        self.holdout_history_integrity_dropped_positions += rejected_holdout
        self.training_buffer.history_integrity_dropped_positions += rejected_training
        self.holdout_buffer.history_integrity_dropped_positions += rejected_holdout
        if game_ids is not None and rejected_indices.numel():
            if torch.is_tensor(game_ids):
                game_ids = game_ids.reshape(-1).cpu().numpy()
            self._history_integrity_dropped_game_ids.update(
                int(game_ids[int(index)])
                for index in rejected_indices.tolist()
                if int(game_ids[int(index)]) >= 0
            )
        if keep_indices.numel() <= 0:
            return
        if int(keep_indices.numel()) != count:
            args = tuple(
                self._take_rows(value, keep_indices)
                for value in args
            )
            kwargs = {
                key: (
                    value if key == 'packed_board_shape'
                    else self._take_rows(value, keep_indices)
                )
                for key, value in kwargs.items()
            }
            count = int(keep_indices.numel())
            game_ids = kwargs.get('game_ids')
        if game_ids is None:
            raise ValueError("RL holdout routing requires game_ids for packed replay.")
        holdout_mask = all_holdout_mask[keep_indices.numpy()]
        holdout_indices = np.flatnonzero(holdout_mask).astype(np.int64, copy=False)
        training_indices = np.flatnonzero(~holdout_mask).astype(np.int64, copy=False)
        self._add_packed_selection(self.training_buffer, training_indices, args, kwargs)
        self._add_packed_selection(self.holdout_buffer, holdout_indices, args, kwargs)
        self.training_count += int(training_indices.size)
        self.holdout_count += int(holdout_indices.size)
        game_ids_array = (
            game_ids.reshape(-1).cpu().numpy()
            if torch.is_tensor(game_ids)
            else np.asarray(game_ids).reshape(-1)
        )
        self.training_game_ids.update(int(game_ids_array[index]) for index in training_indices)
        self.holdout_game_ids.update(int(game_ids_array[index]) for index in holdout_indices)


def _resolve_champion_replay_sample_fraction(base_fraction, replay_age):
    """Decay champion rehearsal to a small anti-forgetting floor."""
    base = max(0.0, min(0.40, float(base_fraction or 0.0)))
    if base <= 0.0:
        return 0.0
    floor = min(base, _CHAMPION_REPLAY_MIN_FRACTION)
    age = max(0, int(replay_age or 0))
    progress = min(1.0, float(age) / float(_CHAMPION_REPLAY_DECAY_ITERATIONS))
    return float(base + (floor - base) * progress)


def _summarize_opening_sequence_counts(sequence_counts):
    """Summarize actual played opening lines without confusing them with search corrections."""
    counts = [
        int(count)
        for count in dict(sequence_counts or {}).values()
        if int(count) > 0
    ]
    total = int(sum(counts))
    if total <= 0:
        return {
            'games': 0,
            'unique': 0,
            'effective': 0.0,
            'top1_rate': 0.0,
        }
    probabilities = [float(count) / float(total) for count in counts]
    entropy = -sum(probability * math.log(probability) for probability in probabilities)
    return {
        'games': total,
        'unique': len(counts),
        'effective': float(math.exp(entropy)),
        'top1_rate': float(max(counts)) / float(total),
    }


def _historical_eval_due(iteration, eval_every, cadence):
    """Run on the first scheduled arena crossing each historical boundary."""
    return bool(
        cadence and iteration >= eval_every and iteration % eval_every == 0
        and iteration // cadence > (iteration - eval_every) // cadence
    )


def _historical_reference(champions, learner, iteration):
    """Prefer a past champion. Before promotions, compare consecutive learners."""
    for entry in champions:
        if 0 < int(entry.get('iteration', 0)) < iteration:
            return 'champion', entry
    if learner and 0 < int(learner.get('iteration', 0)) < iteration:
        return 'learner', learner
    return None, None


def _champion_replay_age(iteration_number, refresh_iteration):
    """Age only populated rehearsal rows; an empty reservoir has zero share."""
    if refresh_iteration is None:
        return _CHAMPION_REPLAY_DECAY_ITERATIONS
    return max(0, int(iteration_number) - int(refresh_iteration))


def _champion_replay_bootstrap_due(
    *,
    iteration_number,
    first_iteration_number,
    champion_fraction,
    champion_size,
    initial_learner_matches_best,
):
    """Pin the initial champion targets once, without a duplicate best-only run."""
    return bool(
        float(champion_fraction or 0.0) > 0.0
        and int(champion_size or 0) <= 0
        and int(iteration_number) == int(first_iteration_number)
        and bool(initial_learner_matches_best)
    )


def _champion_replay_capture_due(
    *, iteration_number, scheduled_iteration, selfplay_actor_matches_best
):
    """Capture only targets generated by the exact accepted champion snapshot."""
    return bool(
        scheduled_iteration is not None
        and int(iteration_number) == int(scheduled_iteration)
        and bool(selfplay_actor_matches_best)
    )


def _raw_nn_evaluation_is_scheduled(*, iteration_number, cadence, enabled):
    """Whether this iteration gets the routine raw-NN diagnostic match."""
    return bool(
        enabled
        and int(iteration_number) % max(1, int(cadence)) == 0
    )


def _resolve_value_head_warmup(startup_state, rl_cfg, resume_payload):
    """Do not introduce a new training stage into an older resumed run."""
    mode = startup_state.get('start_mode')
    if mode == 'resume':
        count = resume_payload.get('value_head_warmup_iterations', 0)
    elif mode == 'new' and startup_state.get('initialized_from_il'):
        count = rl_cfg.get('value_head_warmup_iterations', 0)
    else:
        return 0
    if type(count) is not int or count < 0:
        raise ValueError("value_head_warmup_iterations must be a non-negative integer")
    return count


def _build_rl_optimizer_param_groups(model, rl_config, base_lr):
    """Build resume-compatible AdamW groups with one global learning rate.

    Preserve the historic group layout for checkpoint loading. The optional
    backbone controller applies a temporary factor only during learner steps.
    """
    base_lr = float(base_lr)
    backbone_weight_decay = float(rl_config.get('weight_decay', 0.01))
    no_decay_weight_decay = float(rl_config.get('no_decay_weight_decay', 0.0))

    buckets = {
        'backbone_decay': {'params': [], 'weight_decay': backbone_weight_decay},
        'backbone_no_decay': {'params': [], 'weight_decay': no_decay_weight_decay},
        'backbone_fvi_beta': {'params': [], 'weight_decay': 0.0},
        'policy_decay': {'params': [], 'weight_decay': backbone_weight_decay},
        'policy_no_decay': {'params': [], 'weight_decay': no_decay_weight_decay},
        'policy_fvi_beta': {'params': [], 'weight_decay': 0.0},
        'value_decay': {'params': [], 'weight_decay': backbone_weight_decay},
        'value_no_decay': {'params': [], 'weight_decay': no_decay_weight_decay},
        'value_fvi_beta': {'params': [], 'weight_decay': 0.0},
    }

    def _family_for_name(name):
        lowered = name.lower()
        while True:
            if lowered.startswith('_orig_mod.'):
                lowered = lowered[len('_orig_mod.'):]
            elif lowered.startswith('module.'):
                lowered = lowered[len('module.'):]
            else:
                break
        if (
            lowered.startswith((
                'value_', 'bn_value_', 'moves_left_', 'bn_moves_left_',
                'bn_search_q_',
            ))
            or any(token in lowered for token in (
                '.value_', '.bn_value_', '.moves_left_', '.bn_moves_left_',
                '.bn_search_q_',
            ))
        ):
            return 'value'
        if lowered.startswith((
            'policy_', 'bn_policy_', 'soft_policy_', 'bn_soft_policy_',
        )) or any(token in lowered for token in (
            '.policy_', '.bn_policy_', '.soft_policy_', '.bn_soft_policy_',
        )):
            return 'policy'
        return 'backbone'

    def _uses_no_decay(name, param):
        lowered = name.lower()
        while True:
            if lowered.startswith('_orig_mod.'):
                lowered = lowered[len('_orig_mod.'):]
            elif lowered.startswith('module.'):
                lowered = lowered[len('module.'):]
            else:
                break
        # Normalization scales and FVI channel offsets are vectors (or scalar parameters).
        # Do not exempt every tensor whose branch name starts with ``bn_``:
        # e.g. bn_policy_conv.weight is a convolution kernel and must decay.
        return (
            lowered.endswith('.beta')
            or param.ndim < 2
            or lowered.endswith(('.bias', '_bias', 'bias'))
        )

    param_groups = []
    group_summaries = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        family = _family_for_name(name)
        decay_kind = (
            'fvi_beta'
            if name.lower().endswith('.beta')
            else ('no_decay' if _uses_no_decay(name, param) else 'decay')
        )
        bucket_name = f'{family}_{decay_kind}'
        buckets[bucket_name]['params'].append(param)

    for bucket_name, bucket in buckets.items():
        params = bucket['params']
        if not params:
            continue
        group = {
            'params': params,
            'lr': base_lr,
            'lr_factor': 1.0,
            'weight_decay': float(bucket['weight_decay']),
            'name': bucket_name,
        }
        param_groups.append(group)
        group_summaries.append(
            f"{bucket_name}: n={sum(p.numel() for p in params):,}, "
            f"lr_factor={group['lr_factor']:.2f}, wd={group['weight_decay']:.4g}"
        )

    return param_groups, group_summaries


def _build_rl_optimizer(model, rl_config, *, fused):
    """Keep the RL optimizer independent of the IL checkpoint's optimizer."""
    lr = float(rl_config['learning_rate'])
    groups, _ = _build_rl_optimizer_param_groups(model, rl_config, lr)
    name = normalize_optimizer_name(rl_config.get('optimizer'))
    return build_chess_optimizer(
        model, groups, optimizer_name=name, lr=lr,
        weight_decay=rl_config.get('weight_decay', 0.01), fused=fused,
        normuon_axis=rl_config.get('normuon_axis') if name == 'normuon' else None,
    )


def _enforce_uniform_rl_optimizer_contract(optimizer, rl_config, current_lr=None):
    """Migrate loaded optimizers from legacy family-specific LR/decay values."""
    base_lr = float(
        rl_config.get('learning_rate', 0.0)
        if current_lr is None
        else current_lr
    )
    decay = float(rl_config.get('weight_decay', 0.0))
    no_decay = float(rl_config.get('no_decay_weight_decay', 0.0))
    for group in optimizer.param_groups:
        group['lr_factor'] = 1.0
        group['lr'] = base_lr
        group_name = str(group.get('name', ''))
        if group_name.endswith('fvi_beta'):
            group['weight_decay'] = 0.0
        else:
            group['weight_decay'] = (
                no_decay if group_name.endswith('no_decay') else decay
            )


def _merge_q_delta_histogram(target, key, source_hist=None, source_values=None):
    hist = target.setdefault(key, [0] * _Q_DELTA_HIST_BINS)
    if not isinstance(hist, list) or len(hist) != _Q_DELTA_HIST_BINS:
        hist = [0] * _Q_DELTA_HIST_BINS
        target[key] = hist
    if source_hist is None:
        source_hist = _q_delta_histogram(source_values or [])
    source_hist = list(source_hist or [])
    if len(source_hist) != _Q_DELTA_HIST_BINS:
        return
    for idx, count in enumerate(source_hist):
        hist[idx] += int(count or 0)


def _print_rl_startup_plan(
    *,
    config,
    model,
    logger,
    source_label,
    start_mode,
    start_iteration,
    total_iterations,
    worker_plan,
    replay_max_policy_targets,
    funnel_stages,
    warmup_iters,
    min_lr_ratio,
    use_amp,
    use_bfloat16,
):
    """Print the resolved experiment contract once, after all startup decisions."""
    rl_cfg = config.get('reinforcement_learning', {}) or {}
    central_servers = 0
    if worker_plan.get('central_inference'):
        central_servers = _resolve_central_inference_server_count(
            config,
            worker_plan.get('worker_specs', []),
            worker_plan.get('device_type', 'cpu'),
        )
    gpu_name = "CPU"
    if torch.cuda.is_available() and str(config.get('hardware', {}).get('device', '')).startswith('cuda'):
        gpu_name = torch.cuda.get_device_name(0)
    precision = "bf16" if use_bfloat16 else ("AMP fp16" if use_amp else "fp32")
    train_schedule = "fixed"
    if bool(rl_cfg.get('use_lr_schedule', False)):
        train_schedule = f"warmup {warmup_iters} -> one cosine x{min_lr_ratio:.2f}"
    champion_replay_share = float(rl_cfg.get('replay_champion_fraction', 0.15) or 0.0)
    hard_start_share = max(
        0.0,
        min(1.0, float(rl_cfg.get('self_play_hard_start_fraction', 0.0) or 0.0)),
    )
    if rl_cfg.get('promotion_protocol') == 'paired_sprt':
        promotion_contract = (
            f"paired arena up to {int(rl_cfg.get('arena_max_games', 256))} games "
            f"at MCTS{int(rl_cfg.get('arena_simulations', 192))} | "
            f"H0 <= {float(rl_cfg.get('arena_null_score', .50)):.1%}, "
            f"H1 >= {float(rl_cfg.get('arena_alternative_score', .55)):.1%}"
        )
    else:
        promotion_contract = (
            f"funnel {funnel_stages} + confirmation | "
            f"MCTS score >= {float(rl_cfg.get('score_rate_threshold', .53)):.0%}, "
            f"LB >= {float(rl_cfg.get('promotion_score_lower_bound_min', .50)):.0%}"
        )
        if rl_cfg.get('promotion_require_anchor_non_regression', False):
            promotion_contract += f" | anchor LB >= {float(rl_cfg.get('promotion_anchor_score_lower_bound_min', .47)):.0%}"
    experimental = rl_cfg.get('replay_sampling_strategy') == 'experimental'
    rehearsal = '5%' if experimental else (
        f"{champion_replay_share:.0%} -> {min(champion_replay_share, _CHAMPION_REPLAY_MIN_FRACTION):.0%}"
    )
    ratio = rl_cfg.get('train_replay_ratio', 9.6 if experimental else None)
    draw_schedule = f"{ratio}x fresh" if ratio else f"{rl_cfg.get('train_epochs_per_iteration', 1)} passes"
    source_text = source_label
    if start_mode == 'resume':
        source_text = f"{source_label}; continue at iteration {start_iteration + 1}"
    if bool(rl_cfg.get('mcts_dynamic_budget_enabled', False)):
        dynamic_min, dynamic_target, dynamic_max, _dynamic_chunk = (
            _resolve_dynamic_simulation_budget(
                rl_cfg.get('mcts_simulations', 192),
                minimum=rl_cfg.get('mcts_dynamic_budget_min', 64),
                maximum_multiplier=rl_cfg.get(
                    'mcts_dynamic_budget_max_multiplier',
                    5.0 / 3.0,
                ),
            )
        )
        search_budget_text = (
            f"dynamic {dynamic_min}-{dynamic_max} sims (avg {dynamic_target})"
        )
    else:
        search_budget_text = f"{int(rl_cfg.get('mcts_simulations', 0))} sims"
    target_q_k = rl_cfg.get('mcts_gumbel_target_q_confidence_visits')
    search_detail = (
        f"Gumbel · adaptive top <= {int(rl_cfg.get('mcts_gumbel_max_considered_actions', 16))} "
        f"· c=({float(rl_cfg.get('mcts_gumbel_c_visit', 100.0)):.0f},"
        f"{float(rl_cfg.get('mcts_gumbel_c_scale', 0.10)):.2f}) "
        f"· Q-visit={float(rl_cfg.get('mcts_gumbel_q_scale_visit_knee', 256.0)):.0f}"
        f"^{float(rl_cfg.get('mcts_gumbel_q_scale_visit_exponent', 1.0)):.2f} "
        f"· Q-floor={'calibrated, min ' if rl_cfg.get('mcts_gumbel_calibrate_q_range') else ''}"
        f"{float(rl_cfg.get('mcts_gumbel_q_range_floor', 0.25)):.2f} "
        f"· Q-confidence-k={float(rl_cfg.get('mcts_gumbel_q_confidence_visits', 0.0)):g} "
        f"· target-Q-k={target_q_k if target_q_k is not None else 'inherit'} "
        f"· target-Q-evidence={bool(rl_cfg.get('mcts_gumbel_target_q_evidence', False))} "
        f"· target-T={float(rl_cfg.get('mcts_gumbel_target_temperature', 0.95)):.2f}"
    )

    rows = [
        (
            "model",
            f"{config.get('model', {}).get('version', '?')} | {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params "
            f"| {start_mode} from {source_text}",
        ),
        (
            "runtime",
            f"{gpu_name} | {precision} | {len(worker_plan.get('worker_specs', []))} workers "
            f"| central inference x{central_servers if central_servers else 0}",
        ),
        (
            "self-play",
            f"{int(rl_cfg.get('games_per_iteration', 0))} games/iter | "
            "one frozen actor, MCTS guard | "
            f"regret-guided starts {hard_start_share:.0%} | "
            f"champion replay {rehearsal} | {draw_schedule} | "
            f"version weight {float(rl_cfg.get('replay_version_weight', 0.0)):.2f} | "
            f"fresh holdout {_RL_HOLDOUT_FRACTION:.0%} | "
            f"reanalyse every {int(rl_cfg.get('replay_reanalyse_interval', 1))} iter | "
            f"replay {int(rl_cfg.get('replay_buffer_size', 0)):,} "
            f"| target <= {int(replay_max_policy_targets)} moves",
        ),
        (
            "search",
            f"{search_budget_text} | batch {int(rl_cfg.get('mcts_batch_size', 0))} "
            f"| {search_detail}",
        ),
        (
            "learning",
            f"batch {int(rl_cfg.get('batch_size', 0)):,} | lr {float(rl_cfg.get('learning_rate', 0.0)):.2e} "
            f"| {train_schedule} | direct policy CE + final WDL CE "
            f"| {str(rl_cfg.get('optimizer', 'adamw')).upper()}"
            + (" dynamic backbone LR" if rl_cfg.get("dynamic_backbone_lr") else " uniform LR")
            + (f" | adaptive policy {rl_cfg['adaptive_policy_protection']:.2f}"
               if rl_cfg.get('adaptive_policy_protection') else "")
            + (" | late weight averaging" if rl_cfg.get("tail_weight_averaging") else ""),
        ),
        (
            "evaluation",
            f"every {int(rl_cfg.get('eval_every', 1))} iter | {promotion_contract} | NN diagnostic",
        ),
        (
            "run",
            f"iterations {start_iteration + 1}-{total_iterations} | artifacts {compact_path(logger.csv_path.parent, 3)}/"
            f"{logger.csv_path.stem} (main + quality + performance)",
        ),
    ]
    print_panel("RL RUN PLAN", rows)


def _compute_rl_learning_rate(
    iter_idx,
    *,
    use_schedule,
    lr_base,
    warmup_iters,
    min_lr_ratio,
    total_iterations,
    value_warmup_min_lr_ratio=0.0,
):
    """Resolve one continuous LR schedule independent of noisy arena results."""
    iter_idx = max(0, int(iter_idx))
    lr_base = max(0.0, float(lr_base))
    if not bool(use_schedule):
        return lr_base

    warmup_iters = max(0, int(warmup_iters))
    total_iterations = max(1, int(total_iterations))
    min_lr_ratio = max(0.0, min(1.0, float(min_lr_ratio)))
    if warmup_iters > 0 and iter_idx < warmup_iters:
        ratio = max((iter_idx + 1) / warmup_iters, value_warmup_min_lr_ratio)
        return lr_base * min(1.0, ratio)

    progress = (iter_idx - warmup_iters) / max(
        1,
        total_iterations - 1 - warmup_iters,
    )
    progress = max(0.0, min(1.0, float(progress)))
    multiplier = min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )
    return lr_base * multiplier


def _resolve_rl_warmup_iterations(total_iterations, warmup_pct):
    """Keep startup conservative without shortening the later learning window."""
    total_iterations = max(1, int(total_iterations))
    warmup_pct = max(0.0, min(1.0, float(warmup_pct)))
    if warmup_pct <= 0.0:
        return 0
    reference_iterations = min(
        total_iterations,
        int(_RL_LR_WARMUP_REFERENCE_ITERATIONS),
    )
    warmup_iters = int(math.ceil(reference_iterations * warmup_pct))
    if total_iterations > 1:
        warmup_iters = max(2, warmup_iters)
    return min(warmup_iters, total_iterations)


def _cuda_memory_stats(device):
    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        return None
    return {
        "current_allocated_mb": float(torch.cuda.memory_allocated(device) / (1024 ** 2)),
        "current_reserved_mb": float(torch.cuda.memory_reserved(device) / (1024 ** 2)),
        "peak_allocated_mb": float(torch.cuda.max_memory_allocated(device) / (1024 ** 2)),
        "peak_reserved_mb": float(torch.cuda.max_memory_reserved(device) / (1024 ** 2)),
    }


def _print_rl_iteration_profile(
    iteration_num,
    total_iterations,
    stage_times=None,
    total_time_s=None,
    gpu_stats=None,
    include_stage_times=True,
):
    print("Iteration profile:")
    if include_stage_times and stage_times is not None and total_time_s is not None:
        ordered_keys = [
            "setup",
            "selfplay",
            "replay",
            "train",
            "regular_eval",
            "promotion_eval",
            "elo_eval",
            "log",
            "checkpoint",
            "gc",
        ]
        for key in ordered_keys:
            value = float(stage_times.get(key, 0.0) or 0.0)
            if value <= 0.0 and key not in stage_times:
                continue
            pct = (100.0 * value / total_time_s) if total_time_s > 0.0 else 0.0
            print(f"   {key:<12} {value:7.2f}s  ({pct:5.1f}%)")
        print(f"   {'total':<12} {float(total_time_s):7.2f}s")
    if gpu_stats:
        print(
            "   GPU memory   "
            f"alloc={float(gpu_stats.get('current_allocated_mb', 0.0)):.0f} MB, "
            f"reserved={float(gpu_stats.get('current_reserved_mb', 0.0)):.0f} MB, "
            f"peak_alloc={float(gpu_stats.get('peak_allocated_mb', 0.0)):.0f} MB, "
            f"peak_reserved={float(gpu_stats.get('peak_reserved_mb', 0.0)):.0f} MB"
        )
    print(f"   Iteration     {int(iteration_num)}/{int(total_iterations)}")


@contextlib.contextmanager
def _temporary_sigint_cancel_handler(cancel_event, message=None, hard_exit=False, exit_code=130):
    """Temporarily turn Ctrl+C into a direct cancel signal for blocking shutdown work."""
    sigint = getattr(signal, "SIGINT", None)
    state = {"triggered": False}
    if sigint is None or threading.current_thread() is not threading.main_thread():
        yield state
        return

    previous_handler = signal.getsignal(sigint)

    def _handle_sigint(signum, frame):
        first_trigger = not state["triggered"]
        state["triggered"] = True
        if cancel_event is not None:
            with contextlib.suppress(Exception):
                cancel_event.set()
        if first_trigger and message:
            print(message, flush=True)
        if hard_exit:
            with contextlib.suppress(Exception):
                sys.stdout.flush()
            with contextlib.suppress(Exception):
                sys.stderr.flush()
            os._exit(int(exit_code))
        raise KeyboardInterrupt

    signal.signal(sigint, _handle_sigint)
    try:
        yield state
    finally:
        with contextlib.suppress(Exception):
            signal.signal(sigint, previous_handler)


def _snapshot_model_state_cpu(model, share_memory=False, dtype=None, config=None):
    normalized_state = normalize_state_dict_keys(model.state_dict())
    snapshot = {}
    for key, tensor in normalized_state.items():
        cpu_tensor = tensor.detach().to(device="cpu", copy=True)
        if dtype is not None and torch.is_floating_point(cpu_tensor):
            cpu_tensor = cpu_tensor.to(dtype=dtype)
        if share_memory:
            cpu_tensor = cpu_tensor.contiguous()
            cpu_tensor.share_memory_()
        snapshot[key] = cpu_tensor

    unwrapped = getattr(model, "_orig_mod", getattr(model, "module", model))
    model_spec = getattr(unwrapped, "model_spec", None)
    if not isinstance(model_spec, dict):
        # Models constructed before model_spec was introduced are V9-only.
        # Never infer a new architecture from tensor names or the active profile.
        if str((config or {}).get("model", {}).get("architecture_id", "se_cnn_v9")) != "se_cnn_v9":
            raise RuntimeError(
                "Cannot snapshot a model without model_spec under a non-V9 profile; "
                "V10 snapshots must preserve their explicit architecture and input contract."
            )
        from src.models.contracts import model_spec_from_config

        model_spec = model_spec_from_config(config or {"model": {"architecture_id": "se_cnn_v9"}})
    return {
        "model_state_dict": snapshot,
        "model_spec": copy.deepcopy(model_spec),
    }


def _load_model_snapshot(model, state):
    if not isinstance(state, dict):
        return False
    if isinstance(state.get("model_state_dict"), dict):
        snapshot_spec = state.get("model_spec")
        model_spec = getattr(model, "model_spec", None)
        if isinstance(snapshot_spec, dict) and isinstance(model_spec, dict) and snapshot_spec != model_spec:
            raise ValueError(
                "Runtime model snapshot architecture/input contract does not match "
                "the destination model."
            )
        state = state["model_state_dict"]
    elif isinstance(state.get("state_dict"), dict):
        # Compatibility with older runtime snapshot wrappers.
        state = state["state_dict"]
    normalized = normalize_state_dict_keys(state, target_keys=set(model.state_dict().keys()))
    model.load_state_dict(normalized, strict=True)
    return True


def _atomic_torch_save(payload, path):
    """Atomically replace a large tensor sidecar on Windows and POSIX."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}-{time.time_ns()}")
    try:
        torch.save(payload, temporary)
        last_error = None
        for attempt in range(6):
            try:
                os.replace(temporary, path)
                return
            except OSError as exc:
                last_error = exc
                if attempt < 5:
                    time.sleep(0.05 * (attempt + 1))
        raise last_error
    finally:
        with contextlib.suppress(OSError):
            temporary.unlink()


def _new_rl_replay_sidecar_path(latest_checkpoint_path, completed_iteration):
    """Choose a never-overwritten sibling for one synchronized replay snapshot."""
    latest_checkpoint_path = Path(latest_checkpoint_path)
    legacy_path = latest_checkpoint_path.with_suffix(".replay.pt")
    generation = f"{int(completed_iteration)}-{time.time_ns()}"
    return legacy_path.with_name(
        f"{legacy_path.stem}.iter-{generation}{legacy_path.suffix}"
    )


def _remove_obsolete_rl_replay_sidecar(
    latest_checkpoint_path,
    filename,
    *,
    current_filename,
    previous_filename,
):
    """Remove only an obsolete generated sidecar after its checkpoint publishes."""
    if not filename or filename in {current_filename, previous_filename}:
        return False
    latest_checkpoint_path = Path(latest_checkpoint_path)
    legacy_path = latest_checkpoint_path.with_suffix(".replay.pt")
    name = Path(str(filename)).name
    generated_prefix = f"{legacy_path.stem}.iter-"
    if name != str(filename) or not name.startswith(generated_prefix) or not name.endswith(".pt"):
        return False
    obsolete_path = legacy_path.with_name(name)
    try:
        obsolete_path.unlink(missing_ok=True)
        return True
    except OSError as exc:
        print(
            f"Replay sidecar cleanup deferred for {obsolete_path.name}: {exc}",
            flush=True,
        )
        return False


def _save_rl_replay_sidecar(
    path,
    *,
    completed_iteration,
    replay_buffer,
    champion_replay_buffer,
    search_control_archive=None,
    run_identity=None,
):
    path = Path(path)
    if path.exists():
        raise FileExistsError(
            f"Refusing to overwrite an existing RL replay sidecar: {path}"
        )
    _atomic_torch_save(
        {
            "format_version": 1,
            "completed_iteration": int(completed_iteration),
            "replay_run_id": _json_sha256(run_identity) if run_identity else None,
            "replay": replay_buffer.checkpoint_state(),
            "champion_replay": champion_replay_buffer.checkpoint_state(),
            "search_control_archive": (
                search_control_archive.state_dict() if search_control_archive is not None else None
            ),
        },
        path,
    )


def _restore_rl_replay_sidecar(
    checkpoint_payload,
    checkpoint_path,
    *,
    expected_completed_iteration,
    replay_buffer,
    champion_replay_buffer,
    search_control_archive=None,
    max_iteration_lag=_LEGACY_REPLAY_MAX_LAG,
):
    """Restore replay only when its sidecar belongs to this exact checkpoint."""
    filename = checkpoint_payload.get("replay_state_file")
    if not filename:
        return False, "checkpoint predates replay sidecars"
    filename = str(filename)
    if Path(filename).name != filename:
        return False, "replay sidecar path is not a sibling filename"
    sidecar_path = Path(checkpoint_path).parent / filename
    if not sidecar_path.exists():
        return False, f"missing {sidecar_path.name}"
    payload = torch.load(sidecar_path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict) or int(payload.get("format_version", 0) or 0) != 1:
        return False, "unsupported replay sidecar format"
    # Version numbers are local to the originating run. Compare against the
    # saved parent, even when resume creates a new experiment identity.
    run_id = payload.get("replay_run_id")
    if run_id is not None:
        parent = checkpoint_payload.get("mcts_candidate_archive_run_identity")
        if not parent or _json_sha256(parent) != run_id:
            return False, "replay sidecar belongs to a different training run"
    completed_iteration = int(payload.get("completed_iteration", -1) or -1)
    recorded_iteration = int(
        checkpoint_payload.get("replay_state_iteration", completed_iteration) or -1
    )
    if recorded_iteration != completed_iteration:
        return False, (
            f"sidecar iteration {completed_iteration} does not match checkpoint "
            f"metadata {recorded_iteration}"
        )
    lag = int(expected_completed_iteration) - completed_iteration
    if lag < 0 or lag > max(0, int(max_iteration_lag)):
        return False, (
            f"sidecar iteration {completed_iteration} is outside the allowed "
            f"resume lag for checkpoint iteration {int(expected_completed_iteration)}"
        )
    replay_buffer.load_checkpoint_state(payload.get("replay"))
    champion_replay_buffer.load_checkpoint_state(payload.get("champion_replay"))
    if search_control_archive is not None and payload.get("search_control_archive"):
        archive_state = payload["search_control_archive"]
        search_control_archive.load_state_dict(
            archive_state, restore_history=replay_buffer.restore_archive_history,
        )
    detail = str(sidecar_path)
    if lag > 0:
        detail = f"{detail} (bounded lag: {lag} iteration(s))"
    return True, detail


def _pad_replay_matrix(tensor, width, fill_value):
    if int(tensor.shape[1]) >= int(width):
        return tensor
    padded = torch.full(
        (int(tensor.shape[0]), int(width)),
        fill_value,
        dtype=tensor.dtype,
        device=tensor.device,
    )
    padded[:, :int(tensor.shape[1])].copy_(tensor)
    return padded


def _merge_replay_batches(recent_batch, champion_batch):
    """Merge regular and pinned-champion samples with sparse-target padding."""
    if champion_batch is None:
        return recent_batch
    recent = list(recent_batch)
    champion = list(champion_batch)
    for index, fill_value in ((1, -1), (2, 0.0), (3, False)):
        width = max(int(recent[index].shape[1]), int(champion[index].shape[1]))
        recent[index] = _pad_replay_matrix(recent[index], width, fill_value)
        champion[index] = _pad_replay_matrix(champion[index], width, fill_value)
    for index, fill_value in ((8, -1), (9, False)):
        width = max(int(recent[index].shape[1]), int(champion[index].shape[1]))
        recent[index] = _pad_replay_matrix(recent[index], width, fill_value)
        champion[index] = _pad_replay_matrix(champion[index], width, fill_value)
    return tuple(torch.cat((left, right), dim=0) for left, right in zip(recent, champion))


def _round_replay_capacity(value, quantum):
    quantum = max(1, int(quantum))
    value = max(1, int(math.ceil(float(value))))
    return int(math.ceil(value / quantum) * quantum)


def _refresh_champion_replay_snapshot(
    replay_buffer,
    champion_replay_buffer,
    iteration_number,
    replace_fraction=0.25,
):
    """Pin accepted on-policy search targets without a best-vs-best iteration."""
    capacity = max(0, int(getattr(champion_replay_buffer, 'max_size', 0) or 0))
    if capacity <= 0:
        return 0
    replacement = capacity if len(champion_replay_buffer) == 0 else max(
        1, round(capacity * replace_fraction), capacity - len(champion_replay_buffer),
    )
    indices = replay_buffer.select_iteration_indices(
        int(iteration_number),
        max_count=replacement,
        prefer_useful_search_corrections=True,
    )
    if indices is None or len(indices) <= 0:
        return 0
    return int(replay_buffer.copy_indices_to(
        champion_replay_buffer,
        indices,
        source_code=REPLAY_SOURCE_CHAMPION,
    ))


def _resolve_train_batch_size(replay_size, rl_cfg):
    configured_batch_size = max(1, int(rl_cfg.get('batch_size', 1024)))
    if not bool(rl_cfg.get('train_dynamic_batch_size_enabled', False)):
        return configured_batch_size

    min_batch_size = max(1, int(rl_cfg.get('train_batch_size_min', configured_batch_size)))
    max_batch_size = max(min_batch_size, int(rl_cfg.get('train_batch_size_max', configured_batch_size)))
    round_to = max(1, int(rl_cfg.get('train_batch_size_round_to', 1)))
    target_steps = _TARGET_OPTIMIZER_STEPS_PER_REPLAY_PASS

    replay_size = max(1, int(replay_size))
    target_batch_size = int(math.ceil(float(replay_size) / float(target_steps)))
    target_batch_size = int(math.ceil(float(target_batch_size) / float(round_to)) * round_to)
    return max(min_batch_size, min(max_batch_size, target_batch_size))


def _training_pass_splits(pass_size, batch_size, champion_size, champion_fraction):
    """Keep the draw and rehearsal budgets while avoiding a tiny final update."""
    splits = []
    for start in range(0, pass_size, batch_size):
        count = min(batch_size, pass_size - start)
        rehearsal = min(count - 1, round(count * champion_fraction), champion_size)
        splits.append((count - rehearsal, rehearsal))

    # Each mean loss gets a full AdamW step. Share a small remainder with
    # the preceding batch, keeping earlier batches at the compiled size.
    tail = pass_size % batch_size
    if len(splits) >= 2 and 0 < 2 * tail < batch_size:
        total = batch_size + tail
        rehearsal = splits[-2][1] + splits[-1][1]
        last = total // 2
        last_rehearsal = rehearsal // 2
        first_rehearsal = rehearsal - last_rehearsal
        splits[-2] = (total - last - first_rehearsal, first_rehearsal)
        splits[-1] = (last - last_rehearsal, last_rehearsal)
    return splits


def _plan_budgeted_training_batches(
    replay, champion, *, draws, batch_size, champion_fraction, seed,
    experimental=False, recent_window=8, category_fractions=(40 / 95, 30 / 95, 25 / 95),
    fresh_count=None, max_steps=0,
):
    """Plan exact draws. Preserve game-balanced epoch ordering for the baseline."""
    plan = []
    categories = defaultdict(int)
    if not len(replay) or draws <= 0:
        return plan, {}
    # A full seven-generation pass without replacement cannot deliver 40%
    # fresh rows. Draw smaller disjoint rounds, then reshuffle between rounds.
    round_size = len(replay)
    if experimental:
        # No replacement within a round. A fixed 2x round caps the
        # current cohort at ~50% even when a higher quota was requested.
        fresh = max(1, int(fresh_count or 1))
        limit = 2 * fresh
        if replay._allocate_quotas(limit, category_fractions)[0] > fresh:
            limit = math.floor(fresh * sum(category_fractions) / category_fractions[0])
        round_size = min(round_size, max(batch_size, limit))
        if round_size < len(replay):
            round_size -= round_size % batch_size
    pass_number = 0
    pending = np.empty(0, dtype=np.int64)
    while draws > 0 and (not max_steps or len(plan) < max_steps):
        pass_size = min(draws, round_size)
        if max_steps:
            pass_size = min(pass_size, (max_steps - len(plan)) * batch_size)
        splits = _training_pass_splits(
            pass_size, batch_size, len(champion), champion_fraction,
        )
        main_count = sum(count for count, _ in splits)
        pass_seed = seed + 97_409 * (pass_number + 1)
        if experimental:
            indices = replay.select_experimental_indices(
                main_count, seed=pass_seed, recent_window_iterations=recent_window,
                category_fractions=category_fractions,
            )
            for name, count in replay.last_sample_selection_stats['category_selected_counts'].items():
                categories[name] += count
        else:
            # Champion slots consume the draw budget, not rows of the main
            # permutation. Finish that permutation before repeating any row.
            if pending.size >= main_count:
                indices, pending = pending[:main_count], pending[main_count:]
            else:
                need = main_count - pending.size
                order = replay.select_game_balanced_indices(
                    len(replay) if pending.size else pass_size,
                    seed=pass_seed,
                )
                if pending.size:
                    # A batch straddling a shuffle must still be disjoint.
                    offset = 0
                    for count, _ in splits:
                        if offset < pending.size < offset + count:
                            prefix = offset + count - pending.size
                            tail = pending[offset:]
                            duplicates = np.flatnonzero(np.isin(order[:prefix], tail))
                            if duplicates.size:
                                swaps = prefix + np.flatnonzero(
                                    ~np.isin(order[prefix:], tail)
                                )[:duplicates.size]
                                order[duplicates], order[swaps] = order[swaps], order[duplicates]
                            break
                        offset += count
                indices = np.concatenate((pending, order[:need])) if pending.size else order[:need]
                pending = order[need:]
            categories['game_balanced'] += main_count
        if len(indices) != main_count:
            raise RuntimeError(f'Replay returned {len(indices)} positions for {main_count} planned draws')
        first = 0
        for count, rehearsal in splits:
            plan.append((indices[first:first + count], rehearsal))
            first += count
        draws -= pass_size
        pass_number += 1
    categories['champion'] = sum(rehearsal for _, rehearsal in plan)
    return plan, dict(categories)


def _plan_champion_indices(champion, plan, *, seed):
    """Shuffle the reservoir once per pass instead of regrouping it on every step."""
    first = 0
    while first < len(plan):
        count = 0
        stop = first
        while stop < len(plan) and count + plan[stop][1] <= len(champion):
            count += plan[stop][1]
            stop += 1
        if stop == first:
            raise ValueError('Rehearsal batch exceeds the available champion reservoir')
        order = (
            champion.select_game_balanced_indices(count, seed=seed + first)
            if count else np.empty(0, dtype=np.int64)
        )
        offset = 0
        for _, size in plan[first:stop]:
            yield order[offset:offset + size]
            offset += size
        first = stop


def _build_elo_checkpoint_metadata(estimated_elo, elo_config, source="rl_elo", elo_result=None):
    try:
        elo_value = float(estimated_elo)
    except (TypeError, ValueError):
        return {}

    use_mcts = bool((elo_config or {}).get("use_mcts", False))
    simulations = int((elo_config or {}).get("mcts_simulations", 0) or 0) if use_mcts else 0
    mode_prefix = "estimated_elo_mcts" if use_mcts else "estimated_elo_nn"
    timestamp = datetime.now().isoformat(timespec="seconds")
    settings = {
        **elo_protocol_settings(
            elo_config,
            use_mcts=use_mcts,
            simulations=simulations,
        ),
        "levels": [int(x) for x in list((elo_config or {}).get("levels", []) or [])],
        "games_per_level": int((elo_config or {}).get("games_per_level", 0) or 0),
    }
    if isinstance(elo_result, dict):
        settings["adaptive"] = bool(elo_result.get("adaptive", False))
        discovered_levels = elo_result.get("levels_requested")
        if isinstance(discovered_levels, (list, tuple)):
            settings["levels"] = [int(level) for level in discovered_levels]
        actual_games = elo_result.get("actual_games_per_level")
        if isinstance(actual_games, dict):
            settings["actual_games_per_level"] = {
                int(k): int(v) for k, v in actual_games.items()
            }
        if elo_result.get("elo_std_error") is not None:
            settings["elo_std_error"] = float(elo_result.get("elo_std_error"))
        if elo_result.get("elo_ci95") is not None:
            settings["elo_ci95"] = list(elo_result.get("elo_ci95") or [])
        for key in (
            "rating_bracketed", "rating_bracket", "rating_range_status",
            "rating_censored", "elo_lower_bound", "elo_upper_bound",
            "rating_levels", "rating_games", "probe_only_games",
            "local_rating_level", "local_rating_games", "local_rating_clusters",
            "standard_error_method",
        ):
            if elo_result.get(key) is not None:
                settings[key] = elo_result.get(key)
    elo_std_error = _safe_float(settings.get("elo_std_error"))
    elo_ci95 = settings.get("elo_ci95")
    ci_low = _safe_float(elo_ci95[0]) if isinstance(elo_ci95, (list, tuple)) and len(elo_ci95) == 2 else None
    ci_high = _safe_float(elo_ci95[1]) if isinstance(elo_ci95, (list, tuple)) and len(elo_ci95) == 2 else None
    metadata = {
        mode_prefix: elo_value,
        f"last_{mode_prefix}": elo_value,
        f"{mode_prefix}_timestamp": timestamp,
        f"{mode_prefix}_settings": settings,
        f"{mode_prefix}_source": str(source),
    }
    if not use_mcts:
        metadata.update({
            "estimated_elo": elo_value,
            "last_estimated_elo": elo_value,
            "estimated_elo_source": str(source),
            "estimated_elo_timestamp": timestamp,
            "estimated_elo_settings": settings,
        })
    if elo_std_error is not None:
        metadata[f"{mode_prefix}_se"] = float(elo_std_error)
        if not use_mcts:
            metadata["estimated_elo_se"] = float(elo_std_error)
    if ci_low is not None:
        metadata[f"{mode_prefix}_ci95_low"] = float(ci_low)
        if not use_mcts:
            metadata["estimated_elo_ci95_low"] = float(ci_low)
    if ci_high is not None:
        metadata[f"{mode_prefix}_ci95_high"] = float(ci_high)
        if not use_mcts:
            metadata["estimated_elo_ci95_high"] = float(ci_high)
    if use_mcts:
        metadata["estimated_elo_mcts_simulations"] = simulations
        sim_entry = {
            "elo": elo_value,
            "simulations": int(simulations),
            "timestamp": timestamp,
            "source": str(source),
            "settings": settings,
        }
        if elo_std_error is not None:
            sim_entry["se"] = float(elo_std_error)
        if ci_low is not None and ci_high is not None:
            sim_entry["ci95"] = [float(ci_low), float(ci_high)]
        metadata["estimated_elo_mcts_by_simulations"] = {
            str(int(simulations)): {
                **sim_entry,
            }
        }
    return metadata


def _merge_elo_checkpoint_metadata(target, incoming):
    """Merge mode metadata while retaining every distinct MCTS budget."""
    incoming = dict(incoming or {})
    incoming_by_sims = dict(incoming.pop("estimated_elo_mcts_by_simulations", {}) or {})
    target.update(incoming)
    if incoming_by_sims:
        merged = dict(target.get("estimated_elo_mcts_by_simulations", {}) or {})
        merged.update(incoming_by_sims)
        target["estimated_elo_mcts_by_simulations"] = {
            str(int(key)): value
            for key, value in sorted(merged.items(), key=lambda item: int(item[0]))
        }


def _best_mcts_elo_from_metadata(entry):
    """Return the preferred MCTS Elo metadata as (elo, simulations)."""
    if not isinstance(entry, dict):
        return None, None
    by_sims = entry.get("elo_mcts_by_simulations") or {}
    if isinstance(by_sims, dict) and by_sims:
        try:
            sims, info = max(by_sims.items(), key=lambda item: int(item[0]))
            if isinstance(info, dict) and info.get("elo") is not None:
                return float(info.get("elo")), int(sims)
        except Exception:
            pass
    if entry.get("elo_mcts") is not None:
        return entry.get("elo_mcts"), entry.get("elo_mcts_simulations")
    return None, None


def _seed_rl_plot_elo_from_checkpoint(
    logger,
    checkpoint_path,
    base_dir=None,
    elo_config=None,
):
    """Show checkpoint Elo at iteration zero as a visual reference.

    Protocol compatibility is deliberately not enforced here. Reusing a stored
    measurement for scheduling or final evaluation remains guarded separately
    by ``elo_protocol_matches_settings``.
    """
    if logger is None or checkpoint_path is None:
        return
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.exists():
        return
    entry = load_checkpoint_metadata(checkpoint_path, base_dir=base_dir)
    if entry.get("error"):
        return
    elo_nn = entry.get("elo_nn")
    mcts_profile = {}
    for raw_simulations, info in dict(entry.get("elo_mcts_by_simulations") or {}).items():
        if not isinstance(info, dict) or info.get("elo") is None:
            continue
        mcts_profile[int(raw_simulations)] = dict(info)
    if mcts_profile:
        mcts_sims, mcts_info = max(mcts_profile.items())
        elo_mcts = mcts_info.get("elo")
    else:
        elo_mcts, mcts_sims = _best_mcts_elo_from_metadata(entry)
    if elo_nn is None and elo_mcts is None:
        return
    logger.record_rl_model_info_elo(
        0,
        elo_nn=elo_nn,
        elo_mcts=elo_mcts,
        mcts_simulations=mcts_sims,
        mcts_by_simulations=mcts_profile,
    )
    parts = []
    if elo_nn is not None:
        parts.append(f"raw NN {int(round(float(elo_nn)))}")
    if mcts_profile:
        parts.extend(
            f"MCTS {int(round(float(info['elo'])))}@{int(simulations)}"
            for simulations, info in sorted(mcts_profile.items(), key=lambda item: int(item[0]))
            if isinstance(info, dict) and info.get("elo") is not None
        )
    elif elo_mcts is not None:
        sims_text = f"@{int(mcts_sims)}" if mcts_sims is not None else ""
        parts.append(f"MCTS {int(round(float(elo_mcts)))}{sims_text}")
    return f"{checkpoint_path.name}: {', '.join(parts)}"


class RLEloCoordinator:
    def __init__(self, model, config, device, logger, checkpoint_targets=None):
        self.model = model
        self.config = config
        self.device = device
        self.logger = logger
        self.elo_config = dict(config.get("elo_estimation", {}) or {})
        rl_cfg = config.get("reinforcement_learning", {}) or {}
        self.rl_elo_config = dict(rl_cfg.get("stockfish_elo", {}) or {})
        self.checkpoint_targets = [Path(p) for p in list(checkpoint_targets or []) if p is not None]
        self._elo_priors = {}
        self.elo_history = TrainingEloHistory()
        self._elo_prior_settings = {}
        self._load_checkpoint_elo_priors()
        self.enabled = bool(self.rl_elo_config.get("enabled", True))
        # RL evaluation is synchronous by design (training is paused while Elo runs).
        # Prefer CUDA for RL Elo/MCTS evaluation when available.
        rl_eval_device_raw = str(self.rl_elo_config.get("device", "cuda")).strip().lower()
        if rl_eval_device_raw in {"same", ""}:
            self.eval_device = device
        elif rl_eval_device_raw == "cpu":
            self.eval_device = torch.device("cpu")
        else:
            self.eval_device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

        if self.eval_device.type == "cuda" and not torch.cuda.is_available():
            self.eval_device = torch.device("cpu")
        self.last_elo_iteration = None
        self.last_elo_metadata = {}
        self.interrupted_during_elo = False
        self.il_anchor_surpassed = False
        self.best_il_anchor_score_rate = None
        self.best_il_anchor_true_win_rate = None
        self.best_il_anchor_iteration = None
        self.promoted_evaluations = 0
        self.last_promoted_iteration = None
        self.last_promoted_raw_elo = None
        self.last_promoted_mcts_elo = None
        self.last_promoted_mcts_simulations = None
        self.last_mcts_eval_iteration = None
        self.pending_mcts_best_iteration = None
        self.elo_events_path = Path(self.logger.csv_path).with_name(
            f"{Path(self.logger.csv_path).stem}_elo_events.jsonl"
        )

    def state_dict(self):
        return {
            "last_elo_iteration": self.last_elo_iteration,
            "last_elo_metadata": dict(self.last_elo_metadata),
            "il_anchor_surpassed": bool(self.il_anchor_surpassed),
            "best_il_anchor_score_rate": self.best_il_anchor_score_rate,
            "best_il_anchor_true_win_rate": self.best_il_anchor_true_win_rate,
            "best_il_anchor_iteration": self.best_il_anchor_iteration,
            "promoted_evaluations": int(self.promoted_evaluations),
            "last_promoted_iteration": self.last_promoted_iteration,
            "last_promoted_raw_elo": self.last_promoted_raw_elo,
            "last_promoted_mcts_elo": self.last_promoted_mcts_elo,
            "last_promoted_mcts_simulations": self.last_promoted_mcts_simulations,
            "last_mcts_eval_iteration": self.last_mcts_eval_iteration,
            "pending_mcts_best_iteration": self.pending_mcts_best_iteration,
        }

    def load_state_dict(self, state):
        if not isinstance(state, dict):
            return False
        optional_ints = (
            "last_elo_iteration",
            "best_il_anchor_iteration",
            "last_promoted_iteration",
            "last_promoted_mcts_simulations",
            "last_mcts_eval_iteration",
            "pending_mcts_best_iteration",
        )
        optional_floats = (
            "best_il_anchor_score_rate",
            "best_il_anchor_true_win_rate",
            "last_promoted_raw_elo",
            "last_promoted_mcts_elo",
        )
        for key in optional_ints:
            value = state.get(key)
            setattr(self, key, None if value is None else int(value))
        for key in optional_floats:
            value = state.get(key)
            setattr(self, key, None if value is None else float(value))
        self.last_elo_metadata = dict(state.get("last_elo_metadata") or {})
        self.il_anchor_surpassed = bool(state.get("il_anchor_surpassed", False))
        self.promoted_evaluations = max(
            0, int(state.get("promoted_evaluations", 0) or 0)
        )
        return True

    def _append_elo_event(
        self,
        *,
        iteration_num,
        model_iteration_num=None,
        reason_label,
        source,
        use_mcts,
        simulations,
        elo_config,
        elo_result,
    ):
        """Persist the ladder result with execution and model iterations separated."""
        prior_key = self._elo_prior_key(bool(use_mcts), int(simulations or 0))
        prior_settings = self._elo_prior_settings.get(prior_key)
        model_iteration_num = (
            int(iteration_num)
            if model_iteration_num is None
            else int(model_iteration_num)
        )
        event = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "iteration": int(iteration_num),
            "model_iteration": model_iteration_num,
            "evaluated_at_iteration": int(iteration_num),
            "reason": str(reason_label),
            "source": str(source),
            "mode": "mcts" if use_mcts else "nn",
            "simulations": int(simulations or 0) if use_mcts else 0,
            "protocol": elo_protocol_settings(
                elo_config,
                use_mcts=bool(use_mcts),
                simulations=int(simulations or 0),
            ),
            "seed_elo": elo_config.get("adaptive_initial_elo"),
            "seed_source": elo_config.get("adaptive_initial_elo_source"),
            "seed_protocol_matches": bool(
                elo_protocol_matches_settings(
                    prior_settings,
                    elo_config,
                    use_mcts=bool(use_mcts),
                    simulations=int(simulations or 0),
                )
            ),
            "result": dict(elo_result or {}),
        }
        try:
            self.elo_events_path.parent.mkdir(parents=True, exist_ok=True)
            with self.elo_events_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, sort_keys=True, default=str))
                stream.write("\r\n")
        except Exception as exc:
            print(f"  Elo event log failed (result retained): {exc}")

    @staticmethod
    def _elo_prior_key(use_mcts, simulations=0):
        return ("mcts", max(0, int(simulations or 0))) if use_mcts else ("nn", 0)

    def _load_checkpoint_elo_priors(self):
        modes = [(False, 0)]
        modes.extend(
            (True, int(cfg.get("mcts_simulations", 0) or 0))
            for cfg in build_final_mcts_elo_configs(self.elo_config)
        )
        for use_mcts, simulations in modes:
            key = self._elo_prior_key(use_mcts, simulations)
            for checkpoint_path in self.checkpoint_targets:
                elo, source = checkpoint_elo_seed(
                    checkpoint_path,
                    use_mcts=bool(use_mcts),
                    simulations=int(simulations),
                )
                if elo is not None:
                    self._elo_priors[key] = (float(elo), str(source or "previous checkpoint Elo"))
                    entry = load_checkpoint_metadata(checkpoint_path)
                    if use_mcts:
                        profile = dict(entry.get("elo_mcts_by_simulations") or {}).get(
                            int(simulations)
                        )
                        settings = (
                            profile.get("settings")
                            if isinstance(profile, dict)
                            else None
                        )
                    else:
                        settings = entry.get("elo_nn_settings")
                    if isinstance(settings, dict):
                        self._elo_prior_settings[key] = dict(settings)
                    break

    def _startup_measurement_matches_protocol(self, *, use_mcts, simulations, elo_config):
        """Reuse unchanged weights only when their benchmark protocol matches."""
        key = self._elo_prior_key(use_mcts, simulations)
        return elo_protocol_matches_settings(
            self._elo_prior_settings.get(key),
            elo_config,
            use_mcts=bool(use_mcts),
            simulations=int(simulations or 0),
        )

    def _resolve_elo_prior(self, use_mcts, simulations=0):
        key = self._elo_prior_key(use_mcts, simulations)
        exact = self._elo_priors.get(key)
        if exact is not None or not use_mcts:
            return exact
        target = max(0, int(simulations or 0))
        candidates = [
            (candidate_key[1], value)
            for candidate_key, value in self._elo_priors.items()
            if candidate_key[0] == "mcts"
        ]
        if not candidates:
            return None
        source_sims, (elo, source) = min(
            candidates,
            key=lambda item: abs(math.log2((item[0] + 1.0) / (target + 1.0))),
        )
        return float(elo), f"{source}; nearest available MCTS budget @{source_sims}"

    def _resolve_eval_mcts_simulations(self):
        if "mcts_eval_simulations" in self.elo_config:
            try:
                return max(1, int(self.elo_config.get("mcts_eval_simulations") or 1))
            except Exception:
                pass
        rl_cfg = self.config.get("reinforcement_learning", {}) or {}
        try:
            base_sims = max(1, int(rl_cfg.get("mcts_simulations", 50) or 50))
        except Exception:
            base_sims = 50
        try:
            multiplier = max(0.01, float(rl_cfg.get("eval_mcts_simulations_multiplier", 1.0) or 1.0))
        except Exception:
            multiplier = 1.0
        return max(1, int(round(float(base_sims) * multiplier)))

    def print_startup_summary(self):
        if not self.enabled:
            return
        nn_cfg = build_final_elo_config(self.elo_config, use_mcts=False)
        promoted_mcts_gap = self._promoted_mcts_min_iteration_gap()
        promoted_mcts_text = "off"
        if promoted_mcts_gap > 0:
            promoted_mcts_cfg = self._apply_promoted_elo_budget(
                build_final_elo_config(self.elo_config, use_mcts=True),
                use_mcts=True,
            )
            promoted_mcts_text = (
                f"after promotion, min_gap={promoted_mcts_gap} iteration(s), "
                f"cap={int(promoted_mcts_cfg.get('adaptive_max_total_games', 0) or 0)}"
            )
        final_use_mcts = bool(
            self.rl_elo_config.get(
                "final_use_mcts",
                self.rl_elo_config.get("promoted_use_mcts", False),
            )
        )
        final_mcts_text = "off"
        if final_use_mcts:
            final_mcts_text = "/".join(
                str(int(cfg.get("mcts_simulations", 0) or 0))
                for cfg in build_final_mcts_elo_configs(self.elo_config)
            )
        print(
            "Elo eval (RL/IL shared): promoted best vs Stockfish, "
            f"NN cap={int(nn_cfg.get('adaptive_max_total_games', 0) or 0)}, "
            f"target_SE={float(nn_cfg.get('adaptive_target_standard_error', 0.0) or 0.0):.0f}, "
            f"sync_device={self.eval_device.type}, "
            f"promoted_MCTS={promoted_mcts_text}, "
            f"final_mcts_profile={final_mcts_text}"
        )

    def _promoted_mcts_min_iteration_gap(self):
        if not bool(self.rl_elo_config.get("promoted_use_mcts", False)):
            return 0
        return max(
            1,
            int(self.rl_elo_config.get("promoted_mcts_min_iteration_gap", 10) or 10),
        )

    def _should_run_promoted_mcts(self, iteration_num):
        min_gap = self._promoted_mcts_min_iteration_gap()
        if min_gap <= 0:
            return False
        if self.last_mcts_eval_iteration is None:
            return True
        return int(iteration_num) - int(self.last_mcts_eval_iteration) >= min_gap

    def pending_promoted_mcts_due(self, iteration_num):
        return bool(
            self.enabled
            and self.pending_mcts_best_iteration is not None
            and self._should_run_promoted_mcts(iteration_num)
        )

    def _apply_promoted_elo_budget(self, elo_config, *, use_mcts):
        """Apply tracking-only Elo limits without weakening final Elo."""
        prefix = "promoted_mcts" if use_mcts else "promoted_nn"
        key_map = {
            "probe_games_per_level": "adaptive_probe_games_per_level",
            "focus_games_per_level": "adaptive_focus_games_per_level",
            "extra_games_per_level": "adaptive_extra_games_per_level",
            "target_focus_levels": "adaptive_target_focus_levels",
            "max_total_games": "adaptive_max_total_games",
            "target_standard_error": "adaptive_target_standard_error",
            "min_games_for_se_stop": "adaptive_min_games_for_se_stop",
        }
        for suffix, runtime_key in key_map.items():
            configured_key = f"{prefix}_{suffix}"
            if configured_key in self.rl_elo_config:
                elo_config[runtime_key] = self.rl_elo_config[configured_key]
        return elo_config

    def observe_il_anchor_eval(self, iteration_num, score_rate=None, true_win_rate=None, score_lower_bound=None):
        if score_rate is None:
            return
        try:
            score = float(score_rate)
        except (TypeError, ValueError):
            return
        try:
            true_win = float(true_win_rate) if true_win_rate is not None else 0.0
        except (TypeError, ValueError):
            true_win = 0.0
        if self.best_il_anchor_score_rate is None or score > float(self.best_il_anchor_score_rate):
            self.best_il_anchor_score_rate = score
            self.best_il_anchor_true_win_rate = true_win
            self.best_il_anchor_iteration = int(iteration_num)
        if score_lower_bound is not None and float(score_lower_bound) > 0.50:
            if not self.il_anchor_surpassed:
                print(
                    "RL exceeded the IL anchor with paired confidence "
                    f"at iteration {int(iteration_num)} "
                    f"(score={score:.2%}, true_win={true_win:.2%})."
                )
            self.il_anchor_surpassed = True

    def evaluate_promoted_best(self, iteration_num):
        if not self.enabled:
            return None
        self.promoted_evaluations += 1
        self.last_promoted_iteration = int(iteration_num)
        # Metadata is checkpoint-specific. Do not carry an older best's MCTS
        # rating into a newer promotion whose rate limit skipped that mode.
        self.last_elo_metadata = {}
        self.last_promoted_raw_elo = None
        self.last_promoted_mcts_elo = None
        self.last_promoted_mcts_simulations = None
        run_mcts = self._should_run_promoted_mcts(iteration_num)
        self.pending_mcts_best_iteration = None if run_mcts else int(iteration_num)
        mode_label = "raw NN and scheduled MCTS" if run_mcts else "raw NN"
        print(f"Promoted best model: running shared IL-grade Stockfish Elo for {mode_label}.")
        results = []
        raw_result = self._run_estimate(
            iteration_num,
            reason_label=f"promoted best raw NN {iteration_num}",
            use_mcts=False,
            persist_checkpoints=False,
            source="rl_promoted_elo",
        )
        results.append(raw_result)
        if raw_result is not None:
            self.last_promoted_raw_elo = float(raw_result)
        if self.interrupted_during_elo:
            return next((r for r in reversed(results) if r is not None), None)

        if run_mcts:
            mcts_simulations = self._resolve_eval_mcts_simulations()
            mcts_result = self._run_estimate(
                iteration_num,
                reason_label=f"promoted best MCTS {iteration_num}",
                use_mcts=True,
                persist_checkpoints=False,
                source="rl_promoted_elo",
            )
            results.append(mcts_result)
            if mcts_result is not None:
                self.last_promoted_mcts_elo = float(mcts_result)
                self.last_promoted_mcts_simulations = int(mcts_simulations)
                self.last_mcts_eval_iteration = int(iteration_num)
                self.pending_mcts_best_iteration = None
        return next((r for r in reversed(results) if r is not None), None)

    def evaluate_pending_promoted_mcts(self, iteration_num, model_override):
        """Measure the latest promoted best once its MCTS rate limit expires."""
        if (
            not self.pending_promoted_mcts_due(iteration_num)
        ):
            return None
        promoted_iteration = int(self.pending_mcts_best_iteration)
        old_model = self.model
        self.model = model_override
        try:
            result = self._run_estimate(
                iteration_num,
                # Rate limiting delays the benchmark, but the measured weights
                # still belong to the promotion row on the strength timeline.
                model_iteration_num=promoted_iteration,
                reason_label=(
                    f"deferred promoted best MCTS {promoted_iteration} "
                    f"tracked at {int(iteration_num)}"
                ),
                use_mcts=True,
                persist_checkpoints=True,
                source="rl_deferred_promoted_elo",
            )
        finally:
            self.model = old_model
        if result is not None:
            simulations = self._resolve_eval_mcts_simulations()
            self.last_promoted_mcts_elo = float(result)
            self.last_promoted_mcts_simulations = int(simulations)
            self.last_mcts_eval_iteration = int(iteration_num)
            self.pending_mcts_best_iteration = None
        return result

    def evaluate_final_best(self, iteration_num, model_override=None):
        if not self.enabled or not bool(self.rl_elo_config.get("final_enabled", True)):
            return None
        final_use_mcts = bool(
            self.rl_elo_config.get(
                "final_use_mcts",
                self.rl_elo_config.get("promoted_use_mcts", False),
            )
        )
        # Do not benchmark an unchanged IL/startup best merely because RL
        # reached shutdown. MCTS Elo belongs only to a model promoted by this
        # run; its final profile may then extend the promotion-time measurement.
        final_use_mcts = bool(final_use_mcts and self.promoted_evaluations > 0)
        final_mcts_configs = (
            build_final_mcts_elo_configs(self.elo_config)
            if final_use_mcts
            else []
        )
        profile_text = "/".join(
            str(int(cfg.get("mcts_simulations", 0) or 0))
            for cfg in final_mcts_configs
        )
        mode_label = f"raw NN and MCTS profile {profile_text}" if final_use_mcts else "raw NN"
        print(f"Final best model: running normal Stockfish Elo for {mode_label}.")
        old_model = self.model
        if model_override is not None:
            self.model = model_override
        try:
            results = []
            raw_elo_config = build_final_elo_config(self.elo_config, use_mcts=False)
            same_promoted_weights = bool(
                self.last_promoted_iteration is not None
                and int(self.last_promoted_iteration) == int(iteration_num)
            )
            raw_result = self.last_promoted_raw_elo if same_promoted_weights else None
            unchanged_startup_best = bool(self.promoted_evaluations == 0)
            startup_prior = self._resolve_elo_prior(False, 0) if unchanged_startup_best else None
            can_reuse_startup = bool(
                startup_prior is not None
                and self._startup_measurement_matches_protocol(
                    use_mcts=False,
                    simulations=0,
                    elo_config=raw_elo_config,
                )
            )
            if raw_result is None and can_reuse_startup:
                raw_result = float(startup_prior[0])
                print(
                    "Final raw NN Elo reused from startup best "
                    "(weights and Stockfish protocol unchanged)."
                )
            if raw_result is None:
                if unchanged_startup_best and startup_prior is not None:
                    print(
                        "Final raw NN Elo is being measured again because the "
                        "Stockfish protocol changed since the stored result."
                    )
                raw_result = self._run_estimate(
                    iteration_num,
                    reason_label=f"final best raw NN {iteration_num}",
                    use_mcts=False,
                    persist_checkpoints=True,
                    source="rl_final_elo",
                )
            elif same_promoted_weights:
                print(
                    "Final raw NN Elo reused from promotion "
                    f"{int(self.last_promoted_iteration)} (same best weights)."
                )
            results.append(raw_result)
            if self.interrupted_during_elo:
                return next((r for r in reversed(results) if r is not None), None)
            if final_use_mcts:
                for final_mcts_config in final_mcts_configs:
                    final_mcts_simulations = int(
                        final_mcts_config.get("mcts_simulations", 0) or 0
                    )
                    if final_mcts_simulations <= 0:
                        continue
                    can_reuse_mcts = bool(
                        same_promoted_weights
                        and self.last_promoted_mcts_elo is not None
                        and int(self.last_promoted_mcts_simulations or 0)
                        == int(final_mcts_simulations)
                    )
                    if can_reuse_mcts:
                        mcts_result = self.last_promoted_mcts_elo
                        print(
                            "Final MCTS Elo reused from promotion "
                            f"{int(self.last_promoted_iteration)} "
                            f"(same weights, {final_mcts_simulations} simulations)."
                        )
                    else:
                        mcts_result = self._run_estimate(
                            iteration_num,
                            reason_label=(
                                f"final best MCTS {iteration_num} "
                                f"@{final_mcts_simulations}"
                            ),
                            use_mcts=True,
                            persist_checkpoints=True,
                            source="rl_final_elo",
                            mcts_simulations=final_mcts_simulations,
                        )
                    results.append(mcts_result)
                    if self.interrupted_during_elo:
                        break
            return next((r for r in reversed(results) if r is not None), None)
        finally:
            self.model = old_model

    def _run_estimate(
        self,
        iteration_num,
        reason_label,
        *,
        model_iteration_num=None,
        use_mcts,
        persist_checkpoints,
        source,
        mcts_simulations=None,
    ):
        iteration_num = int(iteration_num)
        model_iteration_num = (
            iteration_num
            if model_iteration_num is None
            else int(model_iteration_num)
        )
        elo_config = build_final_elo_config(self.elo_config, use_mcts=bool(use_mcts))
        if use_mcts:
            elo_config["mcts_simulations"] = int(
                mcts_simulations
                if mcts_simulations is not None
                else self._resolve_eval_mcts_simulations()
            )
        if str(source) in {"rl_promoted_elo", "rl_deferred_promoted_elo"}:
            self._apply_promoted_elo_budget(elo_config, use_mcts=bool(use_mcts))
        active_simulations = int(elo_config.get("mcts_simulations", 0) or 0) if use_mcts else 0
        previous = self._resolve_elo_prior(bool(use_mcts), active_simulations)
        if previous is not None:
            previous_elo, previous_source = previous
            elo_config["adaptive_initial_elo"] = float(previous_elo)
            elo_config["adaptive_initial_elo_source"] = str(previous_source)
        elo_config.setdefault("max_error_logs_per_type", 8)

        print(f"\r\nEstimating Elo vs Stockfish ({reason_label})...")
        max_attempts = 1
        elo_result = None
        interrupt_message = "\r\nCtrl+C detected during Stockfish evaluation. Cancelling evaluation..."

        for attempt_idx in range(max_attempts):
            elo_cancel_event = threading.Event()
            sigint_state = {"triggered": False}
            try:
                with _temporary_sigint_cancel_handler(
                    elo_cancel_event,
                    message=interrupt_message,
                ) as sigint_state:
                    elo_result = run_elo_check(
                        self.model,
                        self.config,
                        self.eval_device,
                        elo_config,
                        stop_event=elo_cancel_event,
                    )
            except KeyboardInterrupt:
                with contextlib.suppress(Exception):
                    elo_cancel_event.set()
                self.interrupted_during_elo = True
                if not sigint_state.get("triggered", False):
                    print(interrupt_message)
                return None
            except Exception as exc:
                print(f"Elo estimation failed: {exc}")
                return None

            elo_result = elo_result or {}
            if sigint_state.get("triggered", False) and elo_result.get("cancelled"):
                self.interrupted_during_elo = True
            break

        elo_result = elo_result or {}
        self.elo_history.record(model_iteration_num, elo_result)
        self._append_elo_event(
            iteration_num=iteration_num,
            model_iteration_num=model_iteration_num,
            reason_label=reason_label,
            source=source,
            use_mcts=bool(use_mcts),
            simulations=active_simulations,
            elo_config=elo_config,
            elo_result=elo_result,
        )
        if elo_result.get("cancelled"):
            print("Elo estimation cancelled.")
            return None
        if elo_result.get("error"):
            print(f"Elo estimation failed: {elo_result['error']}")
            for line in elo_inconclusive_lines(elo_result):
                print(line)
            return None

        estimated_elo = elo_result.get("estimated_elo")
        if estimated_elo is not None:
            prior_key = self._elo_prior_key(bool(use_mcts), active_simulations)
            self._elo_priors[prior_key] = (
                float(estimated_elo),
                f"latest measured {'MCTS @' + str(active_simulations) if use_mcts else 'raw NN'} Elo",
            )
            self.last_elo_iteration = int(iteration_num)
            source = str(source)
            try:
                _merge_elo_checkpoint_metadata(
                    self.last_elo_metadata,
                    _build_elo_checkpoint_metadata(
                        estimated_elo,
                        elo_config,
                        source=source,
                        elo_result=elo_result,
                    ),
                )
            except Exception as exc:
                print(f"  Elo metadata build failed (result retained): {exc}")
            try:
                self.logger.record_estimated_elo_mode(
                    model_iteration_num,
                    estimated_elo,
                    mode="mcts" if bool(elo_config.get("use_mcts", False)) else "nn",
                    simulations=int(elo_config.get("mcts_simulations", 0) or 0),
                    update_csv=True,
                    std_error=elo_result.get("elo_std_error"),
                    ci95=elo_result.get("elo_ci95"),
                )
            except Exception as exc:
                print(f"  Elo logger update failed (result retained): {exc}")
            print(f"Estimated Elo: {estimated_elo}")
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
                print(
                    f"  warning: rating is range-censored ({relation}{bound}); "
                    "the Stockfish UCI_Elo range did not bracket 50%."
                )
            if elo_result.get("elo_std_error") is not None:
                ci = elo_result.get("elo_ci95")
                ci_str = f", approx. 95% CI {ci[0]}-{ci[1]}" if isinstance(ci, list) and len(ci) == 2 else ""
                ladder = "adaptive" if elo_result.get("adaptive") else "fixed"
                print(f"  uncertainty: +/-{elo_result['elo_std_error']} Elo SE{ci_str} ({ladder} ladder)")
            for lvl, res in sorted(elo_result.get("results", {}).items()):
                score_str = f"W{res['wins']}/D{res['draws']}/L{res['losses']}"
                games = int(res.get("games", res["wins"] + res["draws"] + res["losses"]) or 0)
                print(f"  vs SF {lvl}: {score_str} (score: {res['score']:.0%}, n={games})")
            print(f"  time {elo_result.get('total_time', 0.0):.1f}s ({elo_result.get('total_games', 0)} games)")
            if persist_checkpoints:
                for checkpoint_path in self.checkpoint_targets:
                    ok, error = persist_checkpoint_elo_metadata(
                        checkpoint_path,
                        estimated_elo,
                        levels=list(elo_config.get("levels", []) or []),
                        games_per_level=int(elo_config.get("games_per_level", 0) or 0),
                        use_mcts=bool(elo_config.get("use_mcts", False)),
                        simulations=int(elo_config.get("mcts_simulations", 0) or 0),
                        sf_time=float(elo_config.get("stockfish_time_limit", 0.0) or 0.0),
                        source=source,
                        elo_result=elo_result,
                    )
                    if ok:
                        print(f"  Saved Elo metadata into: {checkpoint_path.name}")
                    elif error:
                        print(f"  Elo metadata save failed for {checkpoint_path.name}: {error}")
        elif not elo_result.get("skipped"):
            print("Elo estimation: no official point rating")
            for line in elo_inconclusive_lines(elo_result):
                print(line)

        return estimated_elo

    def metadata_for_iteration(self, iteration_num):
        if self.last_elo_iteration == int(iteration_num):
            return dict(self.last_elo_metadata or {})
        return {}


class RLTrainingInterrupted(Exception):
    """Raised when user interrupts RL run (Ctrl+C)."""


def _handle_graceful_interrupt(logger=None, stage=None):
    """Best-effort graceful shutdown on Ctrl+C."""
    stage_suffix = f" during {stage}" if stage else ""
    print(f"\r\nRL training interrupted by user (Ctrl+C){stage_suffix}.")
    if logger is not None:
        try:
            logger.plot()
        except Exception:
            pass
    cleanup_interrupted_log_csv(_LAST_RUN_LOG_CSV, _LAST_RUN_LOG_PNG, "RL")
    print("RL training stopped gracefully.")




def _raw_eval_metric_values(stats):
    """Return the scalar/raw-NN match fields consumed by the RL loop."""
    stats = stats or {}
    return (
        float(stats.get('score_rate', 0.0)),
        float(stats.get('win_rate', 0.0)),
        float(stats.get('draw_rate', 0.0)),
        float(stats.get('loss_rate', 0.0)),
        int(stats.get('wins', 0)),
        int(stats.get('draws', 0)),
        int(stats.get('losses', 0)),
        int(stats.get('unresolved', 0)),
        int(stats.get('num_games', 0) or 0),
    )


_EVAL_TIMING_STAGE_LABELS = (
    ('regular_eval', 'raw NN'),
    ('promotion_eval', 'MCTS selection'),
    ('promotion_confirmation', 'independent holdout'),
    ('elo_eval', 'Stockfish Elo'),
)


def _format_holdout_transfer(groups):
    """Make gains and regressions visible even when net top-1 barely changes."""
    parts = []
    for key, label in (
        ('all', 'all'), ('corrections', 'corrections'), ('prior_agreement', 'prior agreement'),
    ):
        group = groups.get(key)
        if group:
            parts.append(
                f"{label} ({group['rows']:,}) +{group['gained']}/-{group['lost']}"
                + (" [top1 regression]" if group.get("regression_warning") else "")
            )
    return 'held-out top1 gained/lost | ' + ' | '.join(parts) if parts else 'n/a'


def _format_iteration_stage_summary(stage_times):
    """Compact eval timing presentation without changing recorded stage data."""
    stage_times = dict(stage_times or {})
    eval_seconds = {
        key: max(0.0, float(stage_times.get(key, 0.0) or 0.0))
        for key, _label in _EVAL_TIMING_STAGE_LABELS
    }
    eval_total = sum(eval_seconds.values())
    eval_labels = dict(_EVAL_TIMING_STAGE_LABELS)
    parts = []
    evaluation_added = False

    for name, seconds in stage_times.items():
        if name in eval_labels:
            if not evaluation_added and eval_total >= 0.5:
                detail = ', '.join(
                    f"{eval_labels[key]} {format_duration(value)}"
                    for key, value in eval_seconds.items()
                    if value >= 0.5
                )
                parts.append(
                    f"evaluation {format_duration(eval_total)} ({detail})"
                )
                evaluation_added = True
            continue
        if float(seconds or 0.0) >= 0.5:
            parts.append(f"{name} {format_duration(seconds)}")

    return ' | '.join(parts)












def _evaluate_models_with_paired_scores(*args, **kwargs):
    """Run eval while retaining per-opening-pair scores for confidence gates."""
    game_scores = {}
    external_callback = kwargs.pop('progress_callback', None)

    def _on_progress(
        completed,
        game_idx=None,
        wins=0,
        draws=0,
        losses=0,
        unresolved=0,
        plies=0,
        result='*',
        model1_as_white=True,
    ):
        if game_idx is not None:
            game_scores[int(game_idx)] = float(wins) + 0.5 * float(draws + unresolved)
        if external_callback is not None:
            external_callback(
                completed,
                game_idx,
                wins,
                draws,
                losses,
                unresolved,
                plies,
                result,
                model1_as_white,
            )

    config = args[2] if len(args) > 2 else kwargs.get('config', {})
    fixed_openings = kwargs.get('use_fixed_openings')
    if fixed_openings is None:
        fixed_openings = bool(
            (config or {}).get('reinforcement_learning', {}).get(
                'eval_fixed_openings_enabled',
                True,
            )
        )
    opening_count = len(_resolve_eval_opening_lines(config)) if fixed_openings else None
    kwargs['progress_callback'] = _on_progress
    return _attach_paired_score_stats(
        evaluate_models(*args, **kwargs),
        game_scores,
        opening_count=opening_count,
    )


def _evaluate_models_no_mcts_with_paired_scores(*args, **kwargs):
    """Retain raw-NN paired-opening scores for the same confidence contract."""
    game_scores = {}
    external_callback = kwargs.pop('progress_callback', None)

    def _on_progress(
        completed,
        game_idx=None,
        wins=0,
        draws=0,
        losses=0,
        unresolved=0,
        plies=0,
        result='*',
        model1_as_white=True,
    ):
        if game_idx is not None:
            game_scores[int(game_idx)] = float(wins) + 0.5 * float(draws + unresolved)
        if external_callback is not None:
            external_callback(
                completed, game_idx, wins, draws, losses, unresolved,
                plies, result, model1_as_white,
            )

    config = args[2] if len(args) > 2 else kwargs.get('config', {})
    fixed_openings = kwargs.get('use_fixed_openings')
    if fixed_openings is None:
        fixed_openings = bool(
            (config or {}).get('reinforcement_learning', {}).get(
                'eval_fixed_openings_enabled', True,
            )
        )
    opening_count = len(_resolve_eval_opening_lines(config)) if fixed_openings else None
    kwargs['progress_callback'] = _on_progress
    return _attach_paired_score_stats(
        evaluate_models_no_mcts(*args, **kwargs),
        game_scores,
        opening_count=opening_count,
    )


def _make_cumulative_eval_progress_callback(progress_bar, expected_game_indices):
    """Count each scheduled game once across multiple evaluation calls."""
    expected_game_indices = set(int(index) for index in expected_game_indices)
    seen_game_indices = set()

    def _on_progress(completed, game_idx=None, *_details):
        if game_idx is not None:
            try:
                game_idx = int(game_idx)
            except (TypeError, ValueError):
                game_idx = None
        if game_idx is not None:
            if game_idx not in expected_game_indices or game_idx in seen_game_indices:
                return
            seen_game_indices.add(game_idx)
            increment = 1
        else:
            # The evaluation callbacks currently report one completed game at
            # a time. Keep the fallback bounded if a caller omits game indices.
            try:
                increment = max(0, int(completed or 0))
            except (TypeError, ValueError):
                increment = 0
            total = int(progress_bar.total or 0)
            increment = min(increment, max(0, total - int(progress_bar.n)))
        if increment:
            progress_bar.update(increment)

    return _on_progress








def _restore_promotion_confirmation_attempt_count(runtime_payload):
    """Resume bank rotation, accounting for checkpoints from the static suite."""
    runtime_payload = dict(runtime_payload or {})
    prior_state = runtime_payload.get('promotion_confirmation_state')
    prior_state = prior_state if isinstance(prior_state, dict) else {}
    saved_count = runtime_payload.get('promotion_confirmation_attempt_count')
    if saved_count is None:
        saved_count = prior_state.get('attempt_count')
        if saved_count is None:
            # A legacy confirmation state represents at least one suite-0 use.
            saved_count = 1 if prior_state else 0
    if isinstance(saved_count, bool):
        raise ValueError('promotion confirmation attempt count must be an integer')
    attempt_count = int(saved_count or 0)
    if attempt_count < 0:
        raise ValueError('promotion confirmation attempt count is negative')
    return attempt_count


def _validate_promotion_confirmation_resume_record(
    attempt_count, prior_state, *, mode, suite_offset, is_resume
):
    """Validate checkpoint telemetry without treating it as global allocation."""
    attempt_count = int(attempt_count)
    prior_state = dict(prior_state or {})
    saved_count = prior_state.get('attempt_count')
    if saved_count is not None and int(saved_count) != attempt_count:
        raise RuntimeError(
            'confirmation counter disagrees with the last persisted confirmation record'
        )
    saved_mode = prior_state.get('mode')
    if (
        is_resume and attempt_count > 0 and saved_mode
        and str(saved_mode) != str(mode)
    ):
        raise RuntimeError(
            f'saved confirmation mode {saved_mode!r} does not match configured mode {mode!r}'
        )
    saved_indices = [int(value) for value in (prior_state.get('suite_indices') or [])]
    saved_ids = [str(value) for value in (prior_state.get('suite_ids') or [])]
    if saved_indices and saved_ids and len(saved_indices) != len(saved_ids):
        raise RuntimeError(
            'saved confirmation suite indices and IDs have different lengths'
        )
    if mode == 'independent_384' and prior_state and saved_ids and len(saved_ids) not in (0, 2):
        raise RuntimeError('saved independent_384 confirmation record must contain two suites')
    if prior_state.get('reservation_token') is not None and not str(
        prior_state.get('reservation_token')
    ).strip():
        raise RuntimeError('saved confirmation reservation token is empty')
    return True


def _run_promotion_confirmation(
    *,
    model,
    best_model,
    config,
    device,
    rl_cfg,
    central_runtime,
    suite_id,
    opening_lines,
    suite_ids=None,
    suite_opening_lines=None,
    expected_candidate_model_state_sha256=None,
    expected_opponent_model_state_sha256=None,
    simulation_budget,
    configured_simulation_budget,
    suite_error=None,
    start_substage,
    finish_substage,
    discard_failed_runtime,
):
    """Run the configured independent confirmation protocol."""
    mode = str(rl_cfg.get('promotion_confirmation_mode', 'legacy_192'))
    independent_384 = mode == 'independent_384'
    expected_games = (
        _PROMOTION_CONFIRMATION_INDEPENDENT_384_GAMES
        if independent_384 else _PROMOTION_CONFIRMATION_GAMES
    )
    expected_openings = (
        _PROMOTION_CONFIRMATION_INDEPENDENT_384_OPENINGS
        if independent_384 else _PROMOTION_CONFIRMATION_OPENINGS
    )
    if suite_error:
        return {
            'passed': False,
            'status': 'blocked: independent holdout suite unavailable',
            'error': str(suite_error),
            'score_rate': None,
            'score_lower_bound': None,
            'score_se': None,
            'games': 0,
            'unique_openings': 0,
            'suite_id': str(suite_id or ''),
            'simulations': None,
        }
    if (
        int(simulation_budget or 0) <= 0
        or int(simulation_budget) != int(configured_simulation_budget)
    ):
        return {
            'passed': False,
            'status': 'blocked: primary MCTS simulation budget unavailable',
            'error': (
                f'primary={int(simulation_budget or 0)}, '
                f'configured={int(configured_simulation_budget)}'
            ),
            'score_rate': None,
            'score_lower_bound': None,
            'score_se': None,
            'games': 0,
            'unique_openings': 0,
            'suite_id': str(suite_id or ''),
            'simulations': None,
        }

    confirmation_eval_t0 = start_substage()
    confirmation_score_min = max(
        _PROMOTION_CONFIRMATION_SCORE_MIN,
        float(
            rl_cfg.get(
                'promotion_confirmation_score_rate_min',
                _PROMOTION_CONFIRMATION_SCORE_MIN,
            ) or _PROMOTION_CONFIRMATION_SCORE_MIN
        ),
        float(rl_cfg.get('score_rate_threshold', 0.0) or 0.0),
    )
    confirmation_lb_min = max(
        _PROMOTION_CONFIRMATION_LB_MIN,
        float(
            rl_cfg.get(
                'promotion_confirmation_score_lower_bound_min',
                _PROMOTION_CONFIRMATION_LB_MIN,
            ) or _PROMOTION_CONFIRMATION_LB_MIN
        ),
        float(
            rl_cfg.get(
                'promotion_score_lower_bound_min',
                _PROMOTION_CONFIRMATION_LB_MIN,
            ) or _PROMOTION_CONFIRMATION_LB_MIN
        ),
    )
    confirmation_z = max(
        _PROMOTION_CONFIRMATION_Z_MIN,
        float(rl_cfg.get('promotion_stat_gate_z', 0.0) or 0.0),
    )
    confirmation_config = _build_eval_config_with_exact_simulations(
        config,
        simulation_budget,
    )
    confirmation_rl_cfg = dict(
        confirmation_config.get('reinforcement_learning', {}) or {}
    )
    confirmation_rl_cfg.update({
        'eval_opening_lines': [list(line) for line in opening_lines],
        'eval_fixed_openings_enabled': True,
        'eval_fixed_openings_pair_games': True,
        'eval_fixed_openings_max_plies': 8,
        'mcts_simulations': simulation_budget,
        'eval_mcts_simulations_multiplier': 1.0,
        'mcts_dynamic_budget_enabled': False,
        'eval_mcts_dynamic_budget_enabled': False,
    })
    confirmation_config['reinforcement_learning'] = confirmation_rl_cfg
    confirmation_stats = {}
    confirmation_result = None
    confirmation_progress = tqdm(
        total=expected_games,
        desc='Independent promotion confirmation',
        unit='game',
    )
    confirmation_progress_callback = _make_cumulative_eval_progress_callback(
        confirmation_progress,
        range(expected_games),
    )
    try:
        if independent_384:
            if (
                not isinstance(suite_ids, (list, tuple))
                or len(suite_ids) != 2
                or not isinstance(suite_opening_lines, (list, tuple))
                or len(suite_opening_lines) != 2
            ):
                confirmation_stats = {
                    'infrastructure_error': 'independent_384 requires exactly two suite identities and opening sets',
                    'num_games': 0,
                    'game_scores': {},
                }
            else:
                candidate_sha_before = _model_state_sha256(model)
                opponent_sha_before = _model_state_sha256(best_model)
                if (
                    expected_candidate_model_state_sha256
                    and candidate_sha_before != str(expected_candidate_model_state_sha256)
                ) or (
                    expected_opponent_model_state_sha256
                    and opponent_sha_before != str(expected_opponent_model_state_sha256)
                ):
                    confirmation_stats = {
                        'infrastructure_error': 'candidate or opponent model state SHA does not match selector archive identity',
                        'num_games': 0,
                        'game_scores': {},
                        'suite_ids': [str(value) for value in suite_ids],
                        'candidate_model_state_sha256_before': candidate_sha_before,
                        'candidate_model_state_sha256_after': candidate_sha_before,
                        'opponent_model_state_sha256_before': opponent_sha_before,
                        'opponent_model_state_sha256_after': opponent_sha_before,
                    }
                    stage_stats = []
                else:
                    stage_stats = []
                for stage_index, stage_openings in enumerate(
                    suite_opening_lines if not confirmation_stats else ()
                ):
                    stage_config = copy.deepcopy(confirmation_config)
                    stage_rl_cfg = dict(
                        stage_config.get('reinforcement_learning', {}) or {}
                    )
                    stage_rl_cfg['eval_opening_lines'] = [
                        list(line) for line in stage_openings
                    ]
                    stage_config['reinforcement_learning'] = stage_rl_cfg
                    stage_offset = stage_index * _PROMOTION_CONFIRMATION_GAMES
                    stage_result = _evaluate_models_with_paired_scores(
                        model,
                        best_model,
                        stage_config,
                        device,
                        _PROMOTION_CONFIRMATION_GAMES,
                        game_index_offset=stage_offset,
                        use_fixed_openings=True,
                        central_runtime=central_runtime,
                        progress_desc='Independent promotion confirmation (fixed suite)',
                        progress_callback=confirmation_progress_callback,
                        show_progress=False,
                    ) or {}
                    stage_stats.append(dict(stage_result))
                    if stage_result.get('infrastructure_error') or stage_result.get('cancelled'):
                        break
                if len(stage_stats) == 2:
                    confirmation_stats = _combine_eval_stats(*stage_stats)
                elif stage_stats and not confirmation_stats:
                    confirmation_stats = dict(stage_stats[0])
                elif not confirmation_stats:
                    confirmation_stats = {
                        'infrastructure_error': 'independent_384 evaluation produced no stage results',
                        'num_games': 0,
                        'game_scores': {},
                    }
                scores = dict(confirmation_stats.get('game_scores') or {})
                confirmation_stats = _attach_paired_score_stats(
                    confirmation_stats,
                    scores,
                    opening_count=_PROMOTION_CONFIRMATION_INDEPENDENT_384_OPENINGS,
                )
                candidate_sha_after = _model_state_sha256(model)
                opponent_sha_after = _model_state_sha256(best_model)
                confirmation_stats.update({
                    'suite_ids': [str(value) for value in suite_ids],
                    'candidate_model_state_sha256_before': candidate_sha_before,
                    'candidate_model_state_sha256_after': candidate_sha_after,
                    'opponent_model_state_sha256_before': opponent_sha_before,
                    'opponent_model_state_sha256_after': opponent_sha_after,
                    'fixed_suite_stage_games': [
                        int(item.get('num_games', 0) or 0) for item in stage_stats
                    ],
                })
                for expected_offset, item in enumerate(stage_stats):
                    expected_offset *= _PROMOTION_CONFIRMATION_GAMES
                    expected_indices = set(range(
                        expected_offset,
                        expected_offset + _PROMOTION_CONFIRMATION_GAMES,
                    ))
                    observed_indices = {
                        int(index) for index in dict(item.get('game_scores') or {})
                    }
                    if (
                        int(item.get('num_games', 0) or 0) != _PROMOTION_CONFIRMATION_GAMES
                        or observed_indices != expected_indices
                    ):
                        confirmation_stats['incomplete_fixed_suite_stage'] = True
                        break
                if candidate_sha_before != candidate_sha_after or opponent_sha_before != opponent_sha_after:
                    confirmation_stats['infrastructure_error'] = (
                        'model state SHA changed during independent confirmation'
                    )
                if (
                    expected_candidate_model_state_sha256
                    and candidate_sha_before != str(expected_candidate_model_state_sha256)
                ) or (
                    expected_opponent_model_state_sha256
                    and opponent_sha_before != str(expected_opponent_model_state_sha256)
                ):
                    confirmation_stats['infrastructure_error'] = (
                        'candidate or opponent model state SHA does not match selector archive identity'
                    )
        else:
            first_stage_games = _PROMOTION_CONFIRMATION_GAMES // 2
            first_stats = _evaluate_models_with_paired_scores(
                model,
                best_model,
                confirmation_config,
                device,
                first_stage_games,
                game_index_offset=0,
                use_fixed_openings=True,
                central_runtime=central_runtime,
                progress_desc='Independent promotion confirmation',
                progress_callback=confirmation_progress_callback,
                show_progress=False,
            )
            first_game_scores = {
                int(key): float(value)
                for key, value in dict(
                    (first_stats or {}).get('game_scores', {}) or {}
                ).items()
            }
            first_outcome_count = sum(
                int((first_stats or {}).get(key, 0) or 0)
                for key in ('wins', 'draws', 'losses', 'unresolved')
            )
            first_stage_complete = bool(
                not (first_stats or {}).get('infrastructure_error')
                and not (first_stats or {}).get('cancelled', False)
                and int((first_stats or {}).get('completed', 0) or 0)
                == first_stage_games
                and int((first_stats or {}).get('num_games', 0) or 0)
                == first_stage_games
                and len(first_game_scores) == first_stage_games
                and set(first_game_scores) == set(range(first_stage_games))
                and first_outcome_count == first_stage_games
            )
            early_reject = False
            if first_stage_complete:
                first_score_rate = sum(first_game_scores.values()) / float(
                    first_stage_games
                )
                first_score_se, first_pair_count, first_opening_count = (
                    _paired_score_standard_error(
                        first_game_scores,
                        opening_count=_PROMOTION_CONFIRMATION_OPENINGS,
                    )
                )
                if (
                    first_pair_count == first_stage_games // 2
                    and first_opening_count == first_stage_games // 2
                    and first_score_se is not None
                    and math.isfinite(float(first_score_se))
                    and float(first_score_se) >= 0.0
                ):
                    early_reject_upper_bound = _score_rate_upper_bound(
                        first_score_rate,
                        first_stage_games,
                        z=1.96,
                        standard_error=first_score_se,
                    )
                    early_reject = bool(
                        early_reject_upper_bound < confirmation_score_min
                    )
                    if early_reject:
                        confirmation_result = {
                            'passed': False,
                            'status': (
                                'early rejected after 96 games: '
                                f'conservative upper bound {early_reject_upper_bound:.1%} '
                                f'< score minimum {confirmation_score_min:.1%}'
                            ),
                            'score_rate': float(first_score_rate),
                            'score_lower_bound': None,
                            'score_se': float(first_score_se),
                            'games': first_stage_games,
                            'unique_openings': first_opening_count,
                            'suite_id': str(suite_id),
                            'simulations': int(simulation_budget),
                            'early_reject_upper_bound': float(
                                early_reject_upper_bound
                            ),
                        }
                        confirmation_stats = dict(first_stats)
                        confirmation_stats.update({
                            'game_scores': first_game_scores,
                            'paired_score_pairs': first_pair_count,
                            'paired_score_unique_openings': first_opening_count,
                            'paired_opening_count': _PROMOTION_CONFIRMATION_OPENINGS,
                            'paired_score_se': float(first_score_se),
                            'score_rate': float(first_score_rate),
                            'early_reject': True,
                            'early_reject_upper_bound': float(
                                early_reject_upper_bound
                            ),
                        })

            if not early_reject:
                if first_stage_complete:
                    second_stats = _evaluate_models_with_paired_scores(
                        model,
                        best_model,
                        confirmation_config,
                        device,
                        _PROMOTION_CONFIRMATION_GAMES - first_stage_games,
                        game_index_offset=first_stage_games,
                        use_fixed_openings=True,
                        central_runtime=central_runtime,
                        progress_desc='Independent promotion confirmation',
                        progress_callback=confirmation_progress_callback,
                        show_progress=False,
                    )
                    if (second_stats or {}).get('infrastructure_error'):
                        confirmation_stats = dict(second_stats)
                    else:
                        confirmation_stats = _combine_eval_stats(first_stats, second_stats)
                        if (second_stats or {}).get('cancelled', False):
                            confirmation_stats['cancelled'] = True
                else:
                    # An incomplete first stage cannot reject or promote a model.
                    confirmation_stats = dict(first_stats or {})
    except Exception as exc:
        confirmation_stats = {
            'infrastructure_error': f'{type(exc).__name__}: {exc}',
            'num_games': 0,
            'game_scores': {},
        }
    finally:
        confirmation_progress.close()
        finish_substage('promotion_confirmation', confirmation_eval_t0)

    confirmation_error = (confirmation_stats or {}).get('infrastructure_error')
    if confirmation_error and (
        is_transient_cuda_error(str(confirmation_error))
        or 'central inference' in str(confirmation_error).lower()
        or 'worker' in str(confirmation_error).lower()
    ):
        discard_failed_runtime(confirmation_error)
    if confirmation_result is None:
        confirmation_result = _promotion_confirmation_decision(
            confirmation_stats,
            suite_id=suite_id,
            expected_suite_id=suite_id,
            expected_games=expected_games,
            expected_openings=expected_openings,
            score_min=confirmation_score_min,
            lower_bound_min=confirmation_lb_min,
            z=confirmation_z,
            expected_suite_ids=suite_ids if independent_384 else None,
        )
        confirmation_result['suite_indices'] = list(
            rl_cfg.get('_promotion_confirmation_suite_indices', []) or []
        )
        for identity_key in (
            'candidate_model_state_sha256_before',
            'candidate_model_state_sha256_after',
            'opponent_model_state_sha256_before',
            'opponent_model_state_sha256_after',
        ):
            if identity_key in confirmation_stats:
                confirmation_result[identity_key] = confirmation_stats[identity_key]
        if confirmation_stats.get('incomplete_fixed_suite_stage'):
            confirmation_result.update({
                'passed': False,
                'status': 'blocked: incomplete fixed confirmation suite stage',
            })
        confirmation_result['simulations'] = int(simulation_budget)
    return confirmation_result












def _evaluate_anchor_candidate_sequential(
    *,
    model,
    anchor_model,
    eval_config,
    device,
    initial_games,
    max_games,
    min_score_rate,
    min_score_lower_bound,
    stat_gate_z,
    game_index_offset=0,
    use_fixed_openings=True,
    central_runtime=None,
    progress_desc='Eval vs anchor',
):
    """Evaluate one frozen candidate until the anchor verdict is decisive.

    Batches use disjoint fixed-opening indices. Unlike the old cross-iteration
    streak, every observation therefore belongs to the same model weights.
    """
    batch_games = max(4, int(initial_games or 4))
    if batch_games % 2:
        batch_games += 1
    max_games = max(batch_games, int(max_games or batch_games))
    # Each look needs at least two opening pairs to estimate paired variance.
    max_games -= max_games % 2
    if max_games % batch_games == 2:
        max_games -= 2
    combined = None
    completed_games = 0
    batch_index = 0

    while completed_games < max_games:
        games_this_batch = min(batch_games, max_games - completed_games)
        stats = _evaluate_models_with_paired_scores(
            model,
            anchor_model,
            eval_config,
            device,
            games_this_batch,
            game_index_offset=game_index_offset + completed_games,
            use_fixed_openings=use_fixed_openings,
            progress_desc=(
                progress_desc
                if batch_index == 0
                else f"Anchor tiebreak {completed_games + 1}-{completed_games + games_this_batch}"
            ),
            central_runtime=central_runtime,
        )
        if (
            (stats or {}).get('infrastructure_error')
            or (stats or {}).get('cancelled')
            or _paired_evidence_error(
                stats, games_this_batch, start_index=game_index_offset + completed_games,
            ) is not None
        ):
            return {**(stats or {}), 'incomplete_paired_evidence': True}
        combined = _combine_eval_stats(combined, stats)
        completed_games = int((combined or {}).get('num_games', 0) or 0)
        score_rate = float((combined or {}).get('score_rate', 0.0) or 0.0)
        if not _anchor_candidate_needs_more_games(
            score_rate,
            completed_games,
            min_score_rate=min_score_rate,
            min_score_lower_bound=min_score_lower_bound,
            z=stat_gate_z,
            max_games=max_games,
            score_standard_error=(combined or {}).get('paired_score_se'),
        ):
            break
        batch_index += 1

    return combined or _empty_eval_stats()


def _evaluate_models_funnel(
    *,
    model,
    best_model,
    config,
    device,
    preliminary_games,
    preliminary_simulations,
    medium_games,
    medium_simulations,
    advanced_games,
    advanced_simulations,
    preliminary_score_rate,
    preliminary_true_win_rate=0.0,
    medium_score_rate=0.53,
    medium_true_win_rate=0.0,
    force_medium=False,
    game_index_offset=0,
    use_fixed_openings=True,
    central_runtime=None,
):
    """Thin runtime adapter for the shared cumulative MCTS selector."""
    def _evaluate_stage(
        stage_model,
        reference_model,
        stage_config,
        stage_device,
        games,
        offset,
        fixed_openings,
        runtime,
        *,
        progress,
        progress_desc,
    ):
        callback = (
            _make_cumulative_eval_progress_callback(
                progress, range(int(offset), int(offset) + int(games))
            )
            if progress is not None else None
        )
        return _evaluate_models_with_paired_scores(
            stage_model,
            reference_model,
            stage_config,
            stage_device,
            games,
            game_index_offset=offset,
            use_fixed_openings=fixed_openings,
            central_runtime=runtime,
            progress_desc=progress_desc,
            progress_callback=callback,
            show_progress=False,
        )

    def _make_progress(total_games):
        return tqdm(
            total=int(total_games),
            desc="Eval vs best (MCTS selection)",
            unit="game",
        )

    return _run_cumulative_promotion_funnel(
        model=model,
        best_model=best_model,
        config=config,
        device=device,
        preliminary_games=preliminary_games,
        preliminary_simulations=preliminary_simulations,
        medium_games=medium_games,
        medium_simulations=medium_simulations,
        advanced_games=advanced_games,
        advanced_simulations=advanced_simulations,
        preliminary_score_rate=preliminary_score_rate,
        preliminary_true_win_rate=preliminary_true_win_rate,
        medium_score_rate=medium_score_rate,
        medium_true_win_rate=medium_true_win_rate,
        force_medium=force_medium,
        game_index_offset=game_index_offset,
        use_fixed_openings=use_fixed_openings,
        central_runtime=central_runtime,
        evaluate_stage=_evaluate_stage,
        build_config=_build_eval_config_with_exact_simulations,
        opening_count=(
            len(_resolve_eval_opening_lines(config))
            if use_fixed_openings else None
        ),
        combine_stats=_combine_eval_stats,
        score_upper_bound=_score_rate_upper_bound,
        progress_factory=_make_progress,
    )


def _run_paired_promotion_arena(
    model, champion, config, device, *, reservation, simulations, batch_games,
    max_games, seed, central_runtime,
):
    """Evaluate one uniformly sampled, randomized list of protected roots."""
    from src.evaluation.rl_promotion import evaluate_paired_arena

    reserved_roots = list(reservation.get('roots') or ())
    max_openings = int(max_games) // 2
    if max_openings < 2:
        raise ValueError('Promotion arena requires at least two unique opening roots')
    root_signatures = [str(item.get('root_signature', '')) for item in reserved_roots]
    if (
        len(reserved_roots) != max_openings
        or int(reservation.get('root_count', -1)) != max_openings
        or any(not signature for signature in root_signatures)
        or len(set(root_signatures)) != len(root_signatures)
    ):
        raise ValueError('Promotion arena requires exactly its reserved distinct opening roots')
    population_size = int(reservation.get('population_size', 0))
    if population_size < max_openings:
        raise ValueError('Promotion arena reservation has an invalid eligible-root population')
    order = np.random.default_rng(seed).permutation(max_openings)
    roots = [reserved_roots[int(index)]['opening'] for index in order]
    arena_config = _build_eval_config_with_exact_simulations(config, simulations)
    arena_settings = arena_config['reinforcement_learning']
    arena_settings.update(
        eval_opening_lines=[list(line) for line in roots],
        eval_fixed_openings_enabled=True,
        eval_fixed_openings_pair_games=True,
        eval_fixed_openings_max_plies=8,
    )

    with tqdm(total=max_games, desc='Paired promotion arena', unit='game') as progress:
        def evaluate_batch(offset, count):
            unresolved_indices = []

            def on_progress(completed, game_idx, wins, draws, losses, unresolved, *_):
                if unresolved:
                    unresolved_indices.append(game_idx)
                progress.update(completed)

            stats = _evaluate_models_with_paired_scores(
                model, champion, arena_config, device, count,
                game_index_offset=offset, use_fixed_openings=True,
                central_runtime=central_runtime, progress_desc='Paired promotion arena',
                progress_callback=on_progress, show_progress=False,
            )
            stats['unresolved_indices'] = unresolved_indices
            return stats

        eval_stats, decision = evaluate_paired_arena(
            evaluate_batch=evaluate_batch,
            population_size=population_size,
            batch_games=batch_games, max_games=max_games, min_games=min(batch_games, max_games),
            batches_per_dispatch=2 if central_runtime is not None else 1,
            opening_count=len(roots),
            null_score=float(arena_settings.get('arena_null_score', 0.50)),
            alternative_score=float(arena_settings.get('arena_alternative_score', 0.55)),
            alpha=float(arena_settings.get('arena_alpha', 0.05)),
            beta=float(arena_settings.get('arena_beta', 0.10)),
        )
        if decision['status'] in {'accept', 'reject', 'inconclusive'}:
            progress.total = progress.n
            progress.set_postfix_str(f"{decision['status']}, {decision['games']} scored")
    decision.update(
        simulations=int(simulations), reservation_token=reservation['token'],
        bank_identity=reservation['bank_identity'],
        reserved_root_count=max_openings,
        suite_ids=list(reservation.get('suite_ids') or []),
        opening_order_sha256=_json_sha256(arena_settings['eval_opening_lines']),
    )
    return eval_stats, decision


def _models_have_identical_state(model_a, model_b):
    if model_a is None or model_b is None:
        return False
    state_a = model_a.state_dict()
    state_b = model_b.state_dict()
    if state_a.keys() != state_b.keys():
        return False
    for key in state_a.keys():
        tensor_a = state_a[key]
        tensor_b = state_b[key]
        if tensor_a.shape != tensor_b.shape or tensor_a.dtype != tensor_b.dtype:
            return False
        if not torch.equal(tensor_a, tensor_b):
            return False
    return True


def _measure_replay_policy_gaps(replay, indices, model, config, device, deadline=None):
    """Measure forward KL from frozen legal search targets to current Policy."""
    from src.training.rl.trainer import _legal_only_sparse_policy_loss

    gaps = []
    dtype = torch.bfloat16 if config['hardware'].get('use_bfloat16', False) else torch.float16
    amp = device.type == 'cuda' and config['hardware'].get('use_amp', True)
    for start in range(0, len(indices), 128):
        if deadline is not None and time.perf_counter() >= deadline:
            gaps.extend([float('nan')] * (len(indices) - start))
            break
        batch = replay.sample_from_indices(indices[start:start + 128])
        boards, policy_indices, targets, mask = batch[:4]
        legal, legal_mask = batch[8:10]
        targets, mask = targets.to(device).float(), mask.to(device)
        with torch.amp.autocast(device.type, enabled=amp, dtype=dtype):
            logits = model(
                boards.to(device, dtype=torch.float32, memory_format=torch.channels_last),
                apply_log_softmax=False, policy_only=True,
            )
        if isinstance(logits, (tuple, list)):
            logits = logits[0]
        loss = _legal_only_sparse_policy_loss(
            logits.float(), policy_indices.to(device), targets, mask,
            legal.to(device), legal_mask.to(device),
        )
        gap = sparse_policy_kl_from_ce(loss, targets, mask)
        gaps.extend(gap.cpu().tolist())
    return np.asarray(gaps, dtype=np.float32)


def _run_selective_reanalyse(
    replay_buffer, model, config, device, iteration, *, selfplay_seconds=None, refreshed_indices=None,
    target_version=-1,
):
    """Refresh a small stale replay cohort with deterministic current-model MCTS."""
    rl_cfg = config.get('reinforcement_learning', {})
    if not bool(rl_cfg.get('replay_reanalyse_enabled', True)):
        return {'selected': 0, 'updated': 0, 'reason': 'disabled', 'seconds': 0.0}
    interval = max(1, int(rl_cfg.get('replay_reanalyse_interval', 1)))
    if int(iteration) % interval != 0:
        return {'selected': 0, 'updated': 0, 'reason': 'cadence', 'seconds': 0.0}
    if replay_buffer is None or len(replay_buffer) <= 0:
        return {'selected': 0, 'updated': 0, 'reason': 'empty', 'seconds': 0.0}

    started = time.perf_counter()
    limit_fraction = float(rl_cfg.get('replay_reanalyse_max_selfplay_time_fraction', 0.0))
    time_cap = (
        max(0.0, selfplay_seconds) * limit_fraction
        if selfplay_seconds is not None and limit_fraction > 0 else None
    )
    if time_cap == 0:
        return {'selected': 0, 'updated': 0, 'reason': 'time_budget', 'seconds': 0.0}
    deadline = started + time_cap if time_cap is not None else None
    measured = rl_cfg.get('replay_reanalyse_strategy', 'legacy') == 'measured'
    strata = (0.30, 0.40, 0.20, 0.10) if measured else None
    stale_age = int(rl_cfg.get(
        'replay_reanalyse_stale_age', max(2, min(6, int(rl_cfg.get('replay_buffer_multiplier', 7)))),
    ))

    fraction = max(0.0, min(1.0, float(rl_cfg.get('replay_reanalyse_fraction', 0.005))))
    max_positions = max(1, int(rl_cfg.get('replay_reanalyse_max_positions', 512)))
    count = min(max_positions, int(round(len(replay_buffer) * fraction)))
    if count <= 0:
        return {'selected': 0, 'updated': 0, 'reason': 'below_fraction', 'seconds': 0.0}
    def measure_gaps(rows):
        modes = [(module, module.training) for module in model.modules()]
        model.eval()
        try:
            with torch.inference_mode():
                return _measure_replay_policy_gaps(replay_buffer, rows, model, config, device, deadline)
        finally:
            model.train(modes[0][1])
            for module, training in modes[1:]:
                module.training = training

    indices = replay_buffer.select_reanalysis_indices(
        count, measure_gaps=measure_gaps if measured else None,
        min_age=int(rl_cfg.get('replay_reanalyse_min_age', 2)),
        min_staleness=int(rl_cfg.get('replay_reanalyse_min_staleness', 2)),
        max_refreshes=int(rl_cfg.get('replay_reanalyse_max_refreshes', 2)),
        seed=int(config.get('seed', 490050)) + int(iteration) * 1_000_033,
        category_fractions=strata, stale_age=stale_age,
    )
    selection_stats = dict(
        getattr(replay_buffer, 'last_reanalysis_selection_stats', {}) or {}
    )
    budget_spent = deadline is not None and time.perf_counter() >= deadline
    if indices.size <= 0 or budget_spent:
        return {
            'selected': int(indices.size),
            'updated': 0,
            'reason': 'time_budget' if budget_spent else 'no_eligible_target',
            'budget_seconds': time_cap,
            'seconds': float(time.perf_counter() - started),
            **selection_stats,
        }

    minimum_simulations = max(
        1,
        int(rl_cfg.get('replay_reanalyse_simulations', 192)),
    )
    max_simulations = int(rl_cfg.get('replay_reanalyse_max_simulations', 384))
    if max_simulations < minimum_simulations:
        raise ValueError('reanalyse_max_simulations must cover reanalyse_simulations')
    batch_size = max(1, int(rl_cfg.get('replay_reanalyse_batch_positions', 96)))
    mcts_rl_cfg = dict(rl_cfg)
    mcts_rl_cfg.update({
        'mcts_simulations': minimum_simulations,
        'mcts_dynamic_budget_enabled': False,
        'mcts_gumbel_scale': 0.0,
        'mcts_gumbel_eval_scale': 0.0,
    })
    mcts_config = dict(config)
    mcts_config['reinforcement_learning'] = mcts_rl_cfg
    modes = [(module, module.training) for module in model.modules()]
    mcts = MultiGameBatchMCTS(model, mcts_config, device)
    model.eval()
    updated = skipped = corrections = 0
    changed_targets = q_comparisons = skipped_weaker = 0
    correction_checks = []
    q_change_sum = 0.0
    attempted = 0
    reanalysis_effective_simulations = []
    policy_target_sample_count = 0
    policy_target_challenge_delta_intervention_count = 0
    seconds_per_position = 0.0
    stopped_for_budget = False
    try:
        positions = replay_buffer.hard_positions_for_indices(indices)
        start = 0
        while start < len(positions):
            chunk_started = time.perf_counter()
            count = min(batch_size, len(positions) - start)
            if deadline is not None:
                # Probe throughput with a small first chunk. On the final
                # chunk leave room for fixed search overhead on fewer roots.
                remaining = deadline - chunk_started
                if seconds_per_position > 0:
                    affordable = int(remaining / seconds_per_position)
                    if affordable < count:
                        affordable = int(0.8 * affordable)
                        count = affordable if affordable >= min(16, count) else 0
                else:
                    count = min(count, 16)
                if remaining <= 0 or count <= 0:
                    stopped_for_budget = True
                    break
            stop = start + count
            chunk_indices = indices[start:stop]
            chunk_positions = positions[start:stop]
            start = stop
            states = []
            boards = []
            valid_indices = []
            for replay_idx, payload in zip(chunk_indices.tolist(), chunk_positions):
                try:
                    board = chess.new_board(payload['fen'])
                    previous_effort = _reanalysis_simulation_budget(payload, 1)
                    row_simulations = max(minimum_simulations, previous_effort + int(measured))
                    if measured and row_simulations > max_simulations:
                        skipped += 1
                        continue
                    history_fens = list(payload.get('history_fens', ()) or ())
                    if mcts._path_dependent_repetition:
                        history_repetition_counts = list(
                            payload.get('history_repetition_counts', ()) or ()
                        )
                        repetition_count = payload.get('repetition_count')
                        if (
                            len(history_repetition_counts) != len(history_fens)
                            or repetition_count is None
                            or int(repetition_count) not in (0, 1, 2)
                        ):
                            skipped += 1
                            continue
                        if any(
                            (count is None and replay_buffer.repetition_plane_mode == 'exact')
                            or (count is not None and int(count) not in (0, 1, 2))
                            for count in history_repetition_counts
                        ):
                            skipped += 1
                            continue
                        root_position_counts = _exact_reanalysis_position_counts(
                            history_fens,
                            board,
                            int(repetition_count),
                            history_repetition_counts=history_repetition_counts,
                        )
                        if root_position_counts is None:
                            skipped += 1
                            continue
                        encoded_history = [
                            mcts._encode_history_entry(
                                chess.new_board(fen),
                                repetition_count=count,
                            )
                            for fen, count in zip(
                                history_fens,
                                history_repetition_counts,
                            )
                        ]
                    else:
                        encoded_history = [
                            mcts._encode_history_entry(chess.new_board(fen))
                            for fen in history_fens
                        ]
                        root_position_counts = None
                except (ValueError, TypeError, KeyError):
                    skipped += 1
                    continue
                boards.append(board)
                valid_indices.append(int(replay_idx))
                states.append({
                    'board': board,
                    'root': None,
                    'board_history': encoded_history,
                    'position_counts': root_position_counts,
                    'position_history_complete': bool(mcts._path_dependent_repetition),
                    'simulation_budget_override': row_simulations,
                    'disable_tree_reuse_visit_credit': True,
                    '_native_tree_key': ('reanalyse', int(iteration), int(replay_idx)),
                })
            if not states:
                continue
            if deadline is not None and time.perf_counter() >= deadline:
                break
            attempted += len(states)
            visits_list, metadata_list = mcts.search_many(
                states,
                num_simulations=minimum_simulations,
                add_root_noise=False,
                return_search_metadata=True,
                include_move_scores=False,
                simulation_deadline=deadline,
            )
            # Each key is searched exactly once. Keep only the materialized
            # results, not a forest spanning every chunk of this iteration.
            for state in states:
                mcts.release_native_tree(state['_native_tree_key'])
            states.clear()
            policy_targets = []
            metadata_rows = []
            accepted_metrics = {}
            completed_indices = []
            for row, board, visits, metadata in zip(valid_indices, boards, visits_list, metadata_list):
                metadata = dict(metadata or {})
                effective_simulations = completed_search_count(
                    metadata.get('simulations_used'), metadata.get('fresh_simulations_used'),
                    metadata.get('inherited_visit_credit'),
                )
                metadata['simulations_used'] = effective_simulations
                if (
                    effective_simulations is None
                    or (
                        not metadata.get('policy_target_proven', False)
                        and effective_simulations < int(metadata.get('simulation_budget', minimum_simulations))
                    )
                ):
                    skipped += 1
                    continue
                completed_indices.append(row)
                probability_target = metadata.get('policy_target_probs_override')
                target = probability_target if isinstance(probability_target, dict) and probability_target else visits
                indices_target, probabilities, _ = mcts.replay_policy_target(target, board)
                policy_targets.append((indices_target, probabilities))
                changed_top, q_delta = _search_correction_metadata(metadata)
                accepted_metrics[row] = (
                    int(effective_simulations),
                    int(bool(metadata.get('policy_target_intervention_applied', False))),
                    int(changed_top and math.isfinite(q_delta) and q_delta > USEFUL_SEARCH_Q_DELTA_MIN),
                )
                metadata_rows.append({
                    'policy_target_proven': bool(metadata.get('policy_target_proven', False)),
                    'root_q': metadata.get('policy_value', float('nan')),
                    'best_q': metadata.get('best_q', float('nan')),
                    'orig_q': metadata.get('orig_q', float('nan')),
                    'policy_kld': metadata.get('policy_kld', float('nan')),
                    'search_changed_top': changed_top,
                    'search_q_delta': q_delta,
                    'search_visits': metadata.get('search_visits'),
                    # Reanalysis replaces the search target, so carry the exact
                    # accounting for this search instead of retaining old values.
                    **_reanalysis_search_accounting(metadata),
                })
            batch_updated = replay_buffer.apply_reanalysis(
                completed_indices,
                policy_targets,
                metadata_rows,
                target_iteration=int(iteration),
                target_version=target_version,
                policy_budget_weighting_enabled=bool(
                    rl_cfg.get('self_play_teacher_policy_budget_weighting_enabled', False)
                ),
                nominal_simulations=max(
                    1,
                    int(rl_cfg.get('mcts_simulations', 192) or 192),
                ),
                min_budget_ratio=float(
                    rl_cfg.get('self_play_teacher_policy_min_budget_ratio', 0.60)
                ),
                min_q_budget_ratio=rl_cfg.get('self_play_teacher_q_min_budget_ratio'),
                require_higher_effort=measured,
            )
            updated += batch_updated
            skipped += len(completed_indices) - batch_updated
            applied = replay_buffer.last_reanalysis_apply_stats
            if refreshed_indices is not None:
                refreshed_indices.update(applied['accepted_indices'])
            correction_checks.extend(applied['correction_checks'])
            skipped_weaker += applied['skipped_weaker_target']
            changed_targets += applied['changed_targets']
            q_change_sum += applied['root_q_abs_change_sum']
            q_comparisons += applied['root_q_comparisons']
            for row in applied['accepted_indices']:
                effort, intervention, correction = accepted_metrics[row]
                reanalysis_effective_simulations.append(effort)
                policy_target_sample_count += 1
                policy_target_challenge_delta_intervention_count += intervention
                corrections += correction
            seconds_per_position = (time.perf_counter() - chunk_started) / len(valid_indices)
    finally:
        model.train(modes[0][1])
        for module, training in modes[1:]:
            module.training = training
    correction_stability = {}
    for same_move, label in ((True, 'confirmed'), (False, 'changed')):
        changes = [drift for same, drift in correction_checks if same == same_move]
        measured_changes = [drift for drift in changes if drift is not None]
        correction_stability[label] = {
            'rows': len(changes),
            'q_comparisons': len(measured_changes),
            'mean_abs_q_change': float(np.mean(measured_changes)) if measured_changes else None,
        }
    return {
        'selected': int(indices.size), 'updated': int(updated), 'skipped': int(skipped),
        'correction_stability_before_filter': correction_stability,
        'corrections': int(corrections), 'simulations': minimum_simulations,
        'policy_target_sample_count': int(policy_target_sample_count),
        'policy_target_challenge_delta_intervention_count': int(
            policy_target_challenge_delta_intervention_count
        ),
        'seconds': float(time.perf_counter() - started),
        'reason': 'time_budget' if stopped_for_budget or (deadline is not None and time.perf_counter() >= deadline) else 'ok',
        'attempted': attempted, 'budget_seconds': time_cap,
        'target_top1_change_fraction': changed_targets / updated if updated else None,
        'root_q_abs_change_mean': q_change_sum / q_comparisons if q_comparisons else None,
        'root_q_comparisons': q_comparisons, 'skipped_weaker_target': skipped_weaker,
        **_summarize_reanalysis_effective_simulations(
            reanalysis_effective_simulations,
            updated,
            complete=True,
        ),
        **selection_stats,
    }


def _exact_reanalysis_position_counts(
    history_fens, board, stored_root_repetition_count, *, history_repetition_counts=None,
):
    """Build exact MCTS repetition context only when the recent suffix is complete.

    FENs carry a halfmove clock, not the full move stack. For a root with clock
    ``h``, its last ``h`` predecessor FENs must be present, contiguous, and start
    at the last irreversible move. Otherwise an unseen earlier position could
    still affect a simulated draw, so this row is not reanalysed.
    """
    halfmove_clock = int(getattr(board, 'halfmove_clock', -1))
    history_fens = list(history_fens or ())
    if halfmove_clock < 0 or halfmove_clock > len(history_fens):
        return None
    suffix_fens = history_fens[-halfmove_clock:] if halfmove_clock else []
    try:
        suffix_boards = [chess.new_board(fen) for fen in suffix_fens]
    except Exception:
        return None
    if halfmove_clock > 0 and int(suffix_boards[0].halfmove_clock) != 0:
        return None

    context_boards = suffix_boards + [board]
    for previous, current in zip(context_boards, context_boards[1:]):
        if not chess.is_legal_successor(previous, current):
            return None

    position_counts = {}
    if history_repetition_counts is not None and len(history_repetition_counts) != len(history_fens):
        return None
    for offset, context_board in enumerate(context_boards):
        key = _reanalysis_position_key(context_board)
        if history_repetition_counts is not None and offset < halfmove_clock:
            stored = history_repetition_counts[offset - halfmove_clock]
            if stored != min(2, position_counts.get(key, 0)):
                return None
        position_counts[key] = int(position_counts.get(key, 0)) + 1
    expected_prior_occurrences = int(position_counts[_reanalysis_position_key(board)]) - 1
    if min(2, expected_prior_occurrences) != int(stored_root_repetition_count):
        return None
    return position_counts


# ==============================================================================
# SELF-PLAY WITH PROPER MCTS
# ==============================================================================


def _resolve_selfplay_worker_plan(config, num_games):
    """Resolve the worker topology once for startup and self-play."""
    rl_cfg = config.get('reinforcement_learning', {})
    cpu_count = max(1, int(mp.cpu_count() or 1))
    raw_workers = rl_cfg.get('self_play_workers', 4)
    auto_workers = (
        isinstance(raw_workers, str)
        and raw_workers.strip().lower() in {'auto', 'automatic'}
    )
    if auto_workers:
        multiplier = max(0.10, float(rl_cfg.get('self_play_worker_auto_multiplier', 1.0)))
        num_workers = max(1, int(math.ceil(cpu_count * multiplier)))
    else:
        try:
            num_workers = int(raw_workers)
        except (TypeError, ValueError):
            num_workers = 4
        if num_workers <= 0:
            auto_workers = True
            multiplier = max(0.10, float(rl_cfg.get('self_play_worker_auto_multiplier', 1.0)))
            num_workers = max(1, int(math.ceil(cpu_count * multiplier)))

    requested_device = str(rl_cfg.get('self_play_device', 'auto') or 'auto').strip().lower()
    if requested_device == 'cpu':
        device_type = 'cpu'
    else:
        device_type = 'cuda' if torch.cuda.is_available() else 'cpu'

    try:
        self_play_threads = max(1, int(rl_cfg.get('self_play_torch_threads', 1)))
    except (TypeError, ValueError):
        self_play_threads = 1
    worker_cap = max(1, cpu_count // self_play_threads)
    central_requested = bool(
        device_type == 'cuda'
        and rl_cfg.get('self_play_central_inference_enabled', False)
        and (config.get('central_inference', {}) or {}).get('enabled', True)
    )
    if central_requested:
        cap_multiplier = max(1.0, float(rl_cfg.get('self_play_worker_cap_multiplier', 1.0)))
        worker_cap = max(worker_cap, int(math.ceil(cpu_count * cap_multiplier)))
    elif device_type == 'cuda' and auto_workers:
        worker_cap = min(worker_cap, max(1, int(torch.cuda.device_count() or 1)))

    num_workers = max(1, min(int(num_workers), worker_cap, max(1, int(num_games))))
    base_games, remainder = divmod(int(num_games), num_workers)
    games_per_worker = [base_games + (rank < remainder) for rank in range(num_workers)]
    worker_specs = [
        (rank, int(games))
        for rank, games in enumerate(games_per_worker)
        if games > 0
    ]
    return {
        'device_type': device_type,
        'worker_specs': worker_specs,
        'games_per_worker': games_per_worker,
        'base_games': base_games,
        'remainder': remainder,
        'central_inference': central_requested,
    }


def _accept_stream_chunk(job_ids, game_lengths, jobs, completed, packed=None):
    """Validate identities before any rows or counters are committed."""
    if len(job_ids) != len(game_lengths):
        raise RuntimeError(
            "self-play stream payload has no exact game identity: "
            f"{len(job_ids)} ids for {len(game_lengths)} games"
        )
    if not job_ids and packed is None:
        return True  # Final worker telemetry, with no games attached.
    ids = set(job_ids)
    if len(ids) != len(job_ids):
        raise RuntimeError("self-play stream payload repeats a game ID")
    unknown = [job_id for job_id in ids if job_id not in jobs]
    if unknown:
        raise RuntimeError(f"Unknown self-play game IDs: {sorted(unknown)[:8]}")
    duplicates = completed.intersection(ids)
    if duplicates and len(duplicates) != len(ids):
        raise RuntimeError(
            "self-play recovery produced a partially duplicated chunk: "
            f"{sorted(duplicates)[:8]}"
        )
    if duplicates:
        return False
    # A completed game may legitimately contribute no rows. Every row that
    # does arrive must belong to a game in this chunk, including on retries.
    if packed is not None:
        count = int(packed.get('num_positions', 0))
        if count <= 0 or any(
            packed.get(key) is None or len(packed[key]) != count
            for key in ('boards', 'policy_indices', 'policy_values', 'policy_lengths', 'values')
        ):
            raise RuntimeError("Incomplete self-play replay batch")
        row_ids = np.asarray(packed.get('game_ids'))
        if (
            row_ids.shape != (count,)
            or row_ids.dtype.kind not in 'iu'
            or not ids.issuperset(row_ids.tolist())
        ):
            raise RuntimeError("Self-play replay rows do not match their game IDs")
    return True


def _recovery_game_jobs(jobs, assigned_ids, task_id):
    """Give each restarted worker a closed list independent of the old FIFO."""
    task_id = str(task_id)
    batch = [{**jobs[job_id], 'task_id': task_id} for job_id in assigned_ids]
    # A worker can crash after consuming its end marker but before sending
    # its last chunk. Never wait for another marker or draw unassigned jobs.
    batch.append({'cmd': 'end_game_stream', 'task_id': task_id})
    return batch


def play_games_parallel_mcts(
    model,
    config,
    device,
    num_games,
    replay_buffer=None,
    hard_start_positions=None,
    *, actor_is_best=False,
):
    """
    Parallel self-play using MCTS

    This is the PROPER AlphaZero approach:
    - Each worker plays games using MCTS
    - Training targets = MCTS visit distributions
    - High quality training data
    """
    start_time = time.time()

    model_state = model.state_dict()

    rl_cfg = config.get('reinforcement_learning', {})
    hard_start_positions = list(hard_start_positions or [None] * int(num_games))
    if len(hard_start_positions) < int(num_games):
        hard_start_positions.extend([None] * (int(num_games) - len(hard_start_positions)))
    use_persistent_pool = bool(rl_cfg.get('persistent_self_play_workers', True))
    stream_to_replay = replay_buffer is not None and bool(
        rl_cfg.get('self_play_stream_to_replay', True)
    )
    queue_transport_enabled = bool(rl_cfg.get('self_play_queue_transport', True))
    use_queue_transport = bool(use_persistent_pool and stream_to_replay and queue_transport_enabled)
    dynamic_dispatch_enabled = bool(
        use_persistent_pool
        and use_queue_transport
        and rl_cfg.get('self_play_dynamic_dispatch', True)
    )
    # Queue transport has one canonical scheduler: workers refill completed
    # game slots from a shared FIFO. The old fixed-size outer chunk scheduler
    # created repeated drain waves and is intentionally gone.
    global_game_stream_enabled = bool(dynamic_dispatch_enabled)
    receiving_buffers = (
        (replay_buffer.training_buffer, replay_buffer.holdout_buffer)
        if isinstance(replay_buffer, _ReplayHoldoutRouter)
        else (replay_buffer,)
    )
    compact_board_transport = use_queue_transport and all(
        isinstance(buffer, ReplayBuffer) and buffer.compact_boards
        for buffer in receiving_buffers
    )

    worker_plan = _resolve_selfplay_worker_plan(config, num_games)
    device_type = worker_plan['device_type']
    worker_specs = worker_plan['worker_specs']

    max_batch_games_raw = rl_cfg.get('max_batch_games_per_worker', 1)
    try:
        max_batch_games = max(1, int(max_batch_games_raw))
    except Exception:
        max_batch_games = 1

    # Shared temp dir used by worker result files.
    temp_dir = Path(tempfile.gettempdir()) / "chess_selfplay_mcts"
    temp_dir.mkdir(exist_ok=True)

    processes = []
    result_files = []
    progress_files = []
    model_state_path = None
    queue_total_positions = 0
    queue_game_lengths = []
    queue_total_dropped_positions = 0
    queue_total_history_invalid_dropped_positions = 0
    queue_total_truncated_games = 0
    queue_total_truncated_policy_positions = 0
    queue_total_claimable_draw_ended_games = 0
    queue_total_adjudicated_games = 0
    queue_total_syzygy_ended_games = 0
    queue_total_syzygy_probe_positions = 0
    queue_total_syzygy_probe_hits = 0
    queue_total_completed_length_sum = 0
    queue_total_truncated_length_sum = 0
    queue_total_completed_white_wins = 0
    queue_total_completed_black_wins = 0
    queue_total_completed_draws = 0
    queue_total_decisive_games = 0
    queue_total_decisive_length_sum = 0
    queue_total_curriculum_dropped_positions = 0
    queue_total_cap_dropped_positions = 0
    queue_teacher_cap_selected_kld_sum = 0.0
    queue_teacher_cap_selected_kld_count = 0
    queue_teacher_cap_dropped_kld_sum = 0.0
    queue_teacher_cap_dropped_kld_count = 0
    queue_total_value_sum = 0.0
    queue_total_value_sq_sum = 0.0
    queue_total_value_count = 0
    queue_total_resigned_games = 0
    queue_search_simulations_used_sum = 0
    queue_search_fresh_simulations_used_sum = 0
    queue_search_inherited_visit_credit_sum = 0
    queue_search_simulations_budget_sum = 0
    queue_search_samples = 0
    queue_search_difficulty_samples = 0
    queue_search_difficulty_sum = 0.0
    queue_search_difficulty_sq_sum = 0.0
    queue_search_difficulty_budget_cross_sum = 0.0
    queue_search_budget_sq_sum = 0.0
    queue_tree_reuse_attempts = 0
    queue_tree_reuse_hits = 0
    queue_tree_inherited_visits_sum = 0
    queue_tree_reuse_credit_samples = 0
    queue_tree_reuse_quality_sum = 0.0
    queue_tree_reuse_candidate_coverage_sum = 0.0
    queue_tree_reuse_visited_prior_mass_sum = 0.0
    queue_tree_reuse_fresh_floor_sum = 0
    queue_tree_reuse_scout_stability_sum = 0.0
    queue_tree_reuse_scout_extra_credit_sum = 0
    queue_tree_reuse_scout_reduced_count = 0
    queue_shared_tree_searches = 0
    queue_hard_start_games = 0
    queue_opening_prefix_sampled_games = 0
    queue_opening_prefix_games = 0
    queue_opening_prefix_plies_sum = 0
    queue_opening_sequence_counts = defaultdict(int)
    queue_search_simulations_used_samples = []
    queue_search_simulations_budget_samples = []
    queue_wait_total_s = 0.0
    queue_wait_events = 0
    queue_profile_stats = {}
    queue_mcts_quality_stats = defaultdict(float)
    selfplay_pool = None
    interrupted = False
    startup_done_time = None

    def _accumulate_profile_stats(target, source):
        for key, value in dict(source or {}).items():
            if isinstance(value, (int, np.integer)):
                target[str(key)] = int(target.get(str(key), 0)) + int(value)
            else:
                target[str(key)] = float(target.get(str(key), 0.0)) + float(value)

    def _recompute_profile_ratios(profile):
        """Rebuild non-additive worker metrics after cross-process summation."""
        nn_calls = int(profile.get('mcts_nn_inference_calls', 0) or 0)
        nn_items = int(profile.get('mcts_nn_inference_batch_items', 0) or 0)
        legal_items = int(profile.get('mcts_nn_legal_move_items', 0) or 0)
        nn_time = float(profile.get('mcts_nn_inference_time', 0.0) or 0.0)
        search_time = float(profile.get('mcts_search_many_time', 0.0) or 0.0)
        central_requests = int(profile.get('mcts_central_inference_requests', 0) or 0)
        central_items = int(profile.get('mcts_central_inference_server_batch_items', 0) or 0)
        profile['average_batch_size'] = float(nn_items / nn_calls) if nn_calls > 0 else 0.0
        profile['average_legal_moves_per_position'] = (
            float(legal_items / nn_items) if nn_items > 0 else 0.0
        )
        profile['average_legal_moves_per_batch'] = (
            float(legal_items / nn_calls) if nn_calls > 0 else 0.0
        )
        profile['inference_time_per_batch_ms'] = (
            1000.0 * nn_time / float(nn_calls) if nn_calls > 0 else 0.0
        )
        profile['inference_time_per_position_ms'] = (
            1000.0 * nn_time / float(nn_items) if nn_items > 0 else 0.0
        )
        profile['worker_nn_wait_share_pct'] = (
            max(0.0, min(100.0, 100.0 * nn_time / max(1e-8, search_time)))
        )
        profile['central_average_batch_size'] = (
            float(central_items / central_requests) if central_requests > 0 else 0.0
        )
        central_time_keys = {
            'central_remote_wait_ms_per_request': 'mcts_central_inference_remote_wait_time',
            'central_request_submit_ms_per_request': 'mcts_central_inference_request_put_time',
            'central_server_queue_wait_ms_per_request': 'mcts_central_inference_server_queue_wait_time',
            'central_descriptor_queue_wait_ms_per_request': 'mcts_central_inference_server_descriptor_queue_wait_time',
            'central_batch_coalesce_wait_ms_per_request': 'mcts_central_inference_server_batch_coalesce_wait_time',
            'central_server_pipeline_wait_ms_per_request': 'mcts_central_inference_server_pipeline_wait_time',
            'central_server_output_finalize_wait_ms_per_request': 'mcts_central_inference_server_output_finalize_wait_time',
            'central_server_forward_ms_per_request': 'mcts_central_inference_server_forward_time',
            'central_server_h2d_ms_per_request': 'mcts_central_inference_server_h2d_time',
            'central_server_d2h_ms_per_request': 'mcts_central_inference_server_d2h_time',
            'central_server_concat_ms_per_request': 'mcts_central_inference_server_concat_time',
            'central_server_total_ms_per_request': 'mcts_central_inference_server_total_time',
        }
        for ratio_key, total_key in central_time_keys.items():
            total = float(profile.get(total_key, 0.0) or 0.0)
            profile[ratio_key] = (
                1000.0 * total / float(central_requests) if central_requests > 0 else 0.0
            )
        shared_requests = int(profile.get('mcts_central_inference_shared_requests', 0) or 0)
        cache_queries = int(profile.get('mcts_central_inference_cache_queries', 0) or 0)
        cache_bypassed = int(
            profile.get('mcts_central_inference_cache_bypassed_positions', 0) or 0
        )
        cache_hits = int(profile.get('mcts_central_inference_cache_hits', 0) or 0)
        dedup_hits = int(profile.get('mcts_central_inference_dedup_hits', 0) or 0)
        cache_scope = cache_queries + cache_bypassed
        profile['central_shared_memory_request_fraction'] = (
            float(shared_requests) / float(central_requests) if central_requests > 0 else 0.0
        )
        profile['central_shared_memory_mib_avoided'] = (
            float(profile.get('mcts_central_inference_shared_bytes_avoided', 0) or 0)
            / float(1024 ** 2)
        )
        profile['central_cache_hit_rate'] = (
            float(cache_hits) / float(cache_queries) if cache_queries > 0 else 0.0
        )
        profile['central_dedup_hit_rate'] = (
            float(dedup_hits) / float(cache_queries) if cache_queries > 0 else 0.0
        )
        profile['central_nn_saved_rate'] = (
            float(cache_hits + dedup_hits) / float(cache_queries)
            if cache_queries > 0 else 0.0
        )
        profile['central_cache_active_fraction'] = (
            float(cache_queries) / float(cache_scope) if cache_scope > 0 else 0.0
        )
        profile['central_nn_saved_overall_rate'] = (
            float(cache_hits + dedup_hits) / float(cache_scope)
            if cache_scope > 0 else 0.0
        )
        profile['central_shared_slot_wait_ms_per_request'] = (
            1000.0 * float(profile.get('mcts_central_inference_shared_slot_wait_time', 0.0) or 0.0)
            / float(max(1, shared_requests))
        )
        profile['central_server_cache_lookup_ms_per_request'] = (
            1000.0 * float(profile.get('mcts_central_inference_server_cache_lookup_time', 0.0) or 0.0)
            / float(max(1, central_requests))
        )
        profile['central_server_staging_copy_ms_per_request'] = (
            1000.0 * float(profile.get('mcts_central_inference_server_staging_copy_time', 0.0) or 0.0)
            / float(max(1, central_requests))
        )
        profile['central_gpu_batch_fill'] = (
            float(profile.get('mcts_central_inference_gpu_batch_fill_sum', 0.0) or 0.0)
            / float(max(1, central_requests))
        )
        profile['central_batch_target_avg'] = (
            float(profile.get('mcts_central_inference_server_batch_target_sum', 0.0) or 0.0)
            / float(max(1, central_requests))
        )
        profile['central_output_pipeline_rate'] = (
            float(profile.get('mcts_central_inference_server_output_pipeline_requests', 0) or 0)
            / float(max(1, central_requests))
        )
        profile['central_auto_batch_calibrated_rate'] = (
            float(profile.get('mcts_central_inference_server_auto_calibrated_requests', 0) or 0)
            / float(max(1, central_requests))
        )
    try:
        if use_persistent_pool:
            selfplay_pool = get_or_create_selfplay_pool(config, worker_specs, device_type, temp_dir)

            task_id = f"{os.getpid()}_{time.time_ns()}"
            model_state_path = temp_dir / f"selfplay_model_{task_id}.pt"
            model_state_cpu = _snapshot_model_state_cpu(
                model, share_memory=True, config=config
            )

            if not use_queue_transport:
                torch.save(model_state_cpu, model_state_path)

            def _selfplay_runtime_overrides(recovery_attempt=0):
                task_seed = (
                    int(config.get('seed', 490050))
                    + int(rl_cfg.get('current_iteration', 1) or 1) * 1_000_003
                )
                if recovery_attempt:
                    # The restarted rank may already have contributed games.
                    # Reusing its initial RNG stream would replay the same
                    # opening/noise sequence under different game IDs.
                    task_seed = int(np.random.SeedSequence(
                        [task_seed, recovery_attempt]
                    ).generate_state(1)[0])
                return {
                    'mcts_temperature': rl_cfg.get('mcts_temperature'),
                    'mcts_temperature_threshold': rl_cfg.get('mcts_temperature_threshold'),
                    'self_play_compact_board_transport': compact_board_transport,
                    'self_play_task_seed': task_seed,
                }

            stream_job_by_id = {}
            completed_stream_job_ids = set()
            if global_game_stream_enabled:
                result_files = []
                progress_files = []
                active_workers = {}
                completed_games_by_rank = {int(rank): 0 for rank, _ in worker_specs}
                current_progress_files = {}
                stream_jobs = [
                    {
                        'job_id': int(game_idx),
                        'hard_start': hard_start_positions[game_idx],
                    }
                    for game_idx in range(int(num_games))
                ]
                stream_job_by_id = {
                    int(job['job_id']): dict(job) for job in stream_jobs
                }
                worker_ranks = [int(rank) for rank, _ in worker_specs]
                initial_total = min(
                    len(stream_jobs),
                    int(max_batch_games) * max(1, len(worker_ranks)),
                )
                initial_base, initial_extra = divmod(
                    initial_total,
                    max(1, len(worker_ranks)),
                )
                initial_jobs_by_rank = {}
                initial_cursor = 0
                for rank_idx, rank in enumerate(worker_ranks):
                    initial_count = initial_base + int(rank_idx < initial_extra)
                    initial_jobs_by_rank[rank] = [
                        {**job, 'task_id': str(task_id)}
                        for job in stream_jobs[
                            initial_cursor:initial_cursor + initial_count
                        ]
                    ]
                    initial_cursor += initial_count
                selfplay_pool.prepare_game_stream(task_id, stream_jobs[initial_cursor:])
                for rank, _games_for_worker in worker_specs:
                    result_file, progress_file = selfplay_pool.dispatch_task(
                        rank=int(rank),
                        task_id=task_id,
                        model_state_path=model_state_path,
                        model_state=model_state_cpu,
                        temperature=rl_cfg.get('mcts_temperature'),
                        runtime_overrides=_selfplay_runtime_overrides(),
                        num_games=0,
                        stream_results_to_queue=True,
                        hard_start_positions=[],
                        stream_game_queue=True,
                        initial_game_jobs=initial_jobs_by_rank.get(int(rank), []),
                    )
                    rank = int(rank)
                    active_workers[rank] = {
                        'chunk_games': 0,
                        'progress_file': progress_file,
                        'streaming': True,
                    }
                    current_progress_files[rank] = progress_file
                    result_files.append(result_file)
                    progress_files.append(progress_file)
            else:
                worker_hard_starts = {}
                hard_start_offset = 0
                for worker_rank, worker_games in worker_specs:
                    worker_hard_starts[int(worker_rank)] = hard_start_positions[
                        hard_start_offset:hard_start_offset + int(worker_games)
                    ]
                    hard_start_offset += int(worker_games)
                result_files, progress_files = selfplay_pool.submit(
                    task_id=task_id,
                    model_state_path=model_state_path,
                    model_state=model_state_cpu,
                    temperature=rl_cfg.get('mcts_temperature'),
                    runtime_overrides=_selfplay_runtime_overrides(),
                    worker_model_state_paths={},
                    stream_results_to_queue=use_queue_transport,
                    worker_hard_start_positions=worker_hard_starts,
                )
                active_workers = {int(rank): {} for rank, _ in worker_specs}
                completed_games_by_rank = {int(rank): 0 for rank, _ in worker_specs}
                current_progress_files = {
                    int(rank): pf
                    for (rank, _), pf in zip(worker_specs, progress_files)
                }
                for (rank, games_for_worker), progress_file in zip(worker_specs, progress_files):
                    active_workers[int(rank)] = {
                        "chunk_games": int(games_for_worker),
                        "progress_file": progress_file,
                        "hard_start_positions": list(worker_hard_starts.get(int(rank), []) or []),
                    }
            processes = [selfplay_pool.processes[rank] for rank, _ in worker_specs]
        else:
            mp_ctx = mp.get_context('spawn')
            one_shot_hard_start_offset = 0
            for rank, games_for_worker in worker_specs:
                if device_type == 'cuda':
                    device_id = rank % torch.cuda.device_count()
                else:
                    device_id = 'cpu'

                result_file = temp_dir / f"worker_{rank}_mcts_results.pkl"
                result_files.append(result_file)
                worker_config = dict(config)
                worker_rl_cfg = dict(rl_cfg)
                worker_rl_cfg['hard_start_positions'] = hard_start_positions[
                    one_shot_hard_start_offset:one_shot_hard_start_offset + int(games_for_worker)
                ]
                one_shot_hard_start_offset += int(games_for_worker)
                worker_config['reinforcement_learning'] = worker_rl_cfg

                p = mp_ctx.Process(
                    target=run_selfplay_worker,
                    args=(
                        rank,
                        model_state,
                        worker_config,
                        device_id,
                        games_for_worker,
                        str(result_file),
                    )
                )
                p.daemon = True
                p.start()
                processes.append(p)

            progress_files = [
                temp_dir / f"worker_{rank}_mcts_results.progress"
                for rank, _ in worker_specs
            ]
            completed_games_by_rank = {int(rank): 0 for rank, _ in worker_specs}
            current_progress_files = {
                int(rank): pf
                for (rank, _), pf in zip(worker_specs, progress_files)
            }

        # Wait for workers with a live games-completed progress bar.
        startup_done_time = time.time()
        games_bar = tqdm(
            total=num_games,
            desc="Self-play gry",
            unit="gra",
            dynamic_ncols=True,
            leave=True,
        )
        try:
            worker_finished_at = {}
            tail_90_reached_at = None
            pending = (
                set(active_workers.keys())
                if use_persistent_pool and global_game_stream_enabled
                else {rank for rank, _ in worker_specs}
            )
            rank_to_index = {rank: idx for idx, (rank, _) in enumerate(worker_specs)}
            games_reported = {rank: 0 for rank, _ in worker_specs}
            games_bar_last = 0
            crashed_stream_workers = {}
            stream_recovery_attempts = 0
            recovery_quiet_since = None

            while pending or (global_game_stream_enabled and crashed_stream_workers):
                # Update games progress from .progress files
                total_done = 0
                for rank, _ in worker_specs:
                    pf = current_progress_files.get(rank)
                    try:
                        raw = pf.read_text().strip() if pf is not None else ""
                        active_progress = int(raw) if raw else 0
                    except Exception:
                        active_progress = 0
                    games_reported[rank] = int(completed_games_by_rank.get(rank, 0)) + active_progress
                    total_done += games_reported[rank]
                inc = total_done - games_bar_last
                if inc > 0:
                    games_bar.update(inc)
                    games_bar_last = total_done
                if tail_90_reached_at is None and total_done >= math.ceil(0.90 * num_games):
                    tail_90_reached_at = time.perf_counter()

                if use_persistent_pool:
                    queue_wait_t0 = time.perf_counter()
                    try:
                        message = selfplay_pool.result_queue.get(timeout=0.2)
                        recovery_quiet_since = None
                        queue_wait_total_s += float(time.perf_counter() - queue_wait_t0)
                        queue_wait_events += 1
                        if message.get('task_id') == task_id:
                            if message.get('type') == 'payload':
                                packed = message.get('positions')
                                chunk_lengths = list(message.get('game_lengths', []) or [])
                                chunk_job_ids = [
                                    int(value)
                                    for value in list(message.get('game_job_ids', []) or [])
                                ]
                                if global_game_stream_enabled and not _accept_stream_chunk(
                                    chunk_job_ids, chunk_lengths, stream_job_by_id,
                                    completed_stream_job_ids, packed,
                                ):
                                    continue
                                chunk_stats = message.get('stats', {}) or {}
                                if packed is not None:
                                    boards = packed.get('boards')
                                    policy_indices = packed.get('policy_indices')
                                    policy_values = packed.get('policy_values')
                                    policy_lengths = packed.get('policy_lengths')
                                    importance_scores = packed.get('importance_scores')
                                    policy_weights = packed.get('policy_weights')
                                    value_weights = packed.get('value_weights')
                                    moves_left = packed.get('moves_left')
                                    legal_indices = packed.get('legal_indices')
                                    legal_lengths = packed.get('legal_lengths')
                                    source_codes = packed.get('source_codes')
                                    if actor_is_best and boards is not None:
                                        source_codes = torch.full(
                                            (len(boards),), REPLAY_SOURCE_CHAMPION, dtype=torch.int8,
                                        )
                                    fens = packed.get('fens')
                                    root_q_targets = packed.get('root_q_targets')
                                    history_fens = packed.get('history_fens')
                                    search_changed_top = packed.get('search_changed_top')
                                    search_q_deltas = packed.get('search_q_deltas')
                                    best_q_targets = packed.get('best_q_targets')
                                    played_q_targets = packed.get('played_q_targets')
                                    orig_q_targets = packed.get('orig_q_targets')
                                    policy_kld_targets = packed.get('policy_kld_targets')
                                    search_visits = packed.get('search_visits')
                                    game_ids = packed.get('game_ids')
                                    game_ply_indices = packed.get('game_ply_indices')
                                    regret_targets = packed.get('regret_targets')
                                    archive_ids = packed.get('archive_ids')
                                    search_budget_assigned = packed.get('search_budget_assigned')
                                    search_simulations_effective = packed.get('search_simulations_effective')
                                    search_simulations_fresh = packed.get('search_simulations_fresh')
                                    search_visits_inherited_credit = packed.get('search_visits_inherited_credit')
                                    reply_action_indices = packed.get('reply_action_indices')
                                    reply_targets = packed.get('reply_targets')
                                    values = packed.get('values')
                                    chunk_positions = int(packed.get('num_positions', 0) or 0)
                                    if (
                                        replay_buffer is not None
                                        and boards is not None
                                        and policy_indices is not None
                                        and policy_values is not None
                                        and policy_lengths is not None
                                        and values is not None
                                    ):
                                        replay_buffer.add_packed_batch(
                                            boards,
                                            policy_indices,
                                            policy_values,
                                            policy_lengths,
                                            values,
                                            importance_scores=importance_scores,
                                            policy_weights=policy_weights,
                                            value_weights=value_weights,
                                            moves_left=moves_left,
                                            legal_indices=legal_indices,
                                            legal_lengths=legal_lengths,
                                            source_codes=source_codes,
                                            fens=fens,
                                            root_q_targets=root_q_targets,
                                            history_fens=history_fens,
                                            search_changed_top=search_changed_top,
                                            search_q_deltas=search_q_deltas,
                                            best_q_targets=best_q_targets,
                                            played_q_targets=played_q_targets,
                                            orig_q_targets=orig_q_targets,
                                            policy_kld_targets=policy_kld_targets,
                                            search_visits=search_visits,
                                            game_ids=game_ids,
                                            game_ply_indices=game_ply_indices,
                                            regret_targets=regret_targets,
                                            archive_ids=archive_ids,
                                            search_budget_assigned=search_budget_assigned,
                                            search_simulations_effective=search_simulations_effective,
                                            search_simulations_fresh=search_simulations_fresh,
                                            search_visits_inherited_credit=search_visits_inherited_credit,
                                            reply_action_indices=reply_action_indices,
                                            reply_targets=reply_targets,
                                            policy_target_proven=packed.get('policy_target_proven'),
                                            actor_top_indices=packed.get('actor_top_indices'),
                                            actor_top_probs=packed.get('actor_top_probs'),
                                        )
                                    queue_total_positions += chunk_positions
                                    if values is not None:
                                        flat_values = values.reshape(-1).float()
                                        finite_values = flat_values[torch.isfinite(flat_values)]
                                        queue_total_value_sum += float(finite_values.sum().item())
                                        queue_total_value_sq_sum += float((finite_values * finite_values).sum().item())
                                        queue_total_value_count += int(finite_values.numel())
                                queue_game_lengths.extend(chunk_lengths)
                                completed_stream_job_ids.update(chunk_job_ids)
                                queue_total_dropped_positions += int(chunk_stats.get('dropped_positions', 0))
                                queue_total_history_invalid_dropped_positions += int(
                                    chunk_stats.get('history_invalid_dropped_positions', 0)
                                )
                                queue_total_truncated_games += int(chunk_stats.get('truncated_games', 0))
                                queue_total_truncated_policy_positions += int(
                                    chunk_stats.get('truncated_policy_positions', 0)
                                )
                                queue_total_claimable_draw_ended_games += int(chunk_stats.get('claimable_draw_ended_games', 0))
                                queue_total_adjudicated_games += int(chunk_stats.get('adjudicated_games', 0))
                                queue_total_syzygy_ended_games += int(chunk_stats.get('syzygy_ended_games', 0))
                                queue_total_syzygy_probe_positions += int(chunk_stats.get('syzygy_probe_positions', 0))
                                queue_total_syzygy_probe_hits += int(chunk_stats.get('syzygy_probe_hits', 0))
                                queue_total_completed_length_sum += int(chunk_stats.get('completed_length_sum', 0))
                                queue_total_truncated_length_sum += int(chunk_stats.get('truncated_length_sum', 0))
                                queue_total_completed_white_wins += int(chunk_stats.get('completed_white_wins', 0))
                                queue_total_completed_black_wins += int(chunk_stats.get('completed_black_wins', 0))
                                queue_total_completed_draws += int(chunk_stats.get('completed_draws', 0))
                                queue_total_decisive_games += int(chunk_stats.get('decisive_games', 0))
                                queue_total_decisive_length_sum += int(chunk_stats.get('decisive_length_sum', 0))
                                queue_total_curriculum_dropped_positions += int(chunk_stats.get('curriculum_dropped_positions', 0))
                                queue_total_cap_dropped_positions += int(chunk_stats.get('cap_dropped_positions', 0))
                                teacher_cap_stats = _teacher_cap_kld_sufficient_stats(chunk_stats)
                                queue_teacher_cap_selected_kld_sum += teacher_cap_stats['selected_sum']
                                queue_teacher_cap_selected_kld_count += teacher_cap_stats['selected_count']
                                queue_teacher_cap_dropped_kld_sum += teacher_cap_stats['dropped_sum']
                                queue_teacher_cap_dropped_kld_count += teacher_cap_stats['dropped_count']
                                queue_total_resigned_games += int(chunk_stats.get('resigned_games', 0))
                                queue_search_simulations_used_sum += int(chunk_stats.get('search_simulations_used_sum', 0))
                                queue_search_fresh_simulations_used_sum += int(
                                    chunk_stats.get('search_fresh_simulations_used_sum', 0)
                                )
                                queue_search_inherited_visit_credit_sum += int(
                                    chunk_stats.get('search_inherited_visit_credit_sum', 0)
                                )
                                queue_search_simulations_budget_sum += int(chunk_stats.get('search_simulations_budget_sum', 0))
                                queue_search_samples += int(chunk_stats.get('search_samples', 0))
                                queue_search_difficulty_samples += int(chunk_stats.get('search_difficulty_samples', 0))
                                queue_search_difficulty_sum += float(chunk_stats.get('search_difficulty_sum', 0.0) or 0.0)
                                queue_search_difficulty_sq_sum += float(chunk_stats.get('search_difficulty_sq_sum', 0.0) or 0.0)
                                queue_search_difficulty_budget_cross_sum += float(
                                    chunk_stats.get('search_difficulty_budget_cross_sum', 0.0) or 0.0
                                )
                                queue_search_budget_sq_sum += float(chunk_stats.get('search_budget_sq_sum', 0.0) or 0.0)
                                queue_tree_reuse_attempts += int(chunk_stats.get('tree_reuse_attempts', 0))
                                queue_tree_reuse_hits += int(chunk_stats.get('tree_reuse_hits', 0))
                                queue_tree_inherited_visits_sum += int(
                                    chunk_stats.get('tree_inherited_visits_sum', 0) or 0
                                )
                                queue_tree_reuse_credit_samples += int(
                                    chunk_stats.get('tree_reuse_credit_samples', 0) or 0
                                )
                                queue_tree_reuse_quality_sum += float(
                                    chunk_stats.get('tree_reuse_quality_sum', 0.0) or 0.0
                                )
                                queue_tree_reuse_candidate_coverage_sum += float(
                                    chunk_stats.get('tree_reuse_candidate_coverage_sum', 0.0) or 0.0
                                )
                                queue_tree_reuse_visited_prior_mass_sum += float(
                                    chunk_stats.get('tree_reuse_visited_prior_mass_sum', 0.0) or 0.0
                                )
                                queue_tree_reuse_fresh_floor_sum += int(
                                    chunk_stats.get('tree_reuse_fresh_floor_sum', 0) or 0
                                )
                                queue_tree_reuse_scout_stability_sum += float(
                                    chunk_stats.get('tree_reuse_scout_stability_sum', 0.0) or 0.0
                                )
                                queue_tree_reuse_scout_extra_credit_sum += int(
                                    chunk_stats.get('tree_reuse_scout_extra_credit_sum', 0) or 0
                                )
                                queue_tree_reuse_scout_reduced_count += int(
                                    chunk_stats.get('tree_reuse_scout_reduced_count', 0) or 0
                                )
                                queue_shared_tree_searches += int(chunk_stats.get('shared_tree_searches', 0))
                                queue_hard_start_games += int(chunk_stats.get('hard_start_games', 0))
                                queue_opening_prefix_sampled_games += int(
                                    chunk_stats.get('opening_prefix_sampled_games', 0)
                                )
                                queue_opening_prefix_games += int(
                                    chunk_stats.get('opening_prefix_games', 0)
                                )
                                queue_opening_prefix_plies_sum += int(
                                    chunk_stats.get('opening_prefix_plies_sum', 0)
                                )
                                for sequence, count in dict(
                                    chunk_stats.get('opening_sequence_counts', {}) or {}
                                ).items():
                                    queue_opening_sequence_counts[str(sequence)] += int(count)
                                queue_search_simulations_used_samples.extend(list(chunk_stats.get('search_simulations_used_samples', []) or []))
                                queue_search_simulations_budget_samples.extend(list(chunk_stats.get('search_simulations_budget_samples', []) or []))
                                _accumulate_mcts_quality_stats(queue_mcts_quality_stats, chunk_stats)
                                _accumulate_profile_stats(queue_profile_stats, chunk_stats.get('profile', {}) or {})
                                continue
                            rank = message.get('rank')
                            completed_games_by_rank[int(rank)] = int(
                                completed_games_by_rank.get(int(rank), 0)
                            ) + int(message.get('games', 0) or 0)
                            try:
                                progress_file = current_progress_files.get(int(rank))
                                if progress_file is not None:
                                    progress_file.unlink(missing_ok=True)
                            except Exception:
                                pass
                            active_workers.pop(int(rank), None)
                            worker_finished_at[int(rank)] = time.perf_counter()
                            if not message.get('ok', False):
                                interrupted = bool(message.get('interrupt', False))
                                if interrupted:
                                    print("\r\nCtrl+C detected in self-play worker. Stopping workers...")
                                    raise RLTrainingInterrupted("self-play")
                                if global_game_stream_enabled:
                                    crashed_stream_workers[int(rank)] = str(
                                        message.get('error', 'unknown worker error')
                                    )
                                    pending.discard(int(rank))
                                    continue
                                raise RuntimeError(
                                    f"Persistent self-play worker {rank} failed: {message.get('error', 'unknown error')}"
                                )
                            pending.discard(rank)
                    except queue.Empty:
                        queue_wait_total_s += float(time.perf_counter() - queue_wait_t0)
                        queue_wait_events += 1
                        if not pending and crashed_stream_workers:
                            if recovery_quiet_since is None:
                                recovery_quiet_since = time.perf_counter()
                            elif time.perf_counter() - recovery_quiet_since >= 0.40:
                                missing_ids = sorted(
                                    set(stream_job_by_id).difference(completed_stream_job_ids)
                                )
                                # A worker may have sent all game chunks but
                                # lost its final search/profile summary. Count
                                # that restart even when no games need replay.
                                stream_recovery_attempts += 1
                                if not missing_ids:
                                    for recovery_rank in sorted(crashed_stream_workers):
                                        selfplay_pool.restart_worker(recovery_rank)
                                    crashed_stream_workers.clear()
                                    continue
                                if stream_recovery_attempts > 2:
                                    raise RuntimeError(
                                        "Persistent self-play recovery failed twice; "
                                        f"{len(missing_ids)} games remain unfinished."
                                    )
                                recovery_ranks = sorted(crashed_stream_workers)
                                recovery_base, recovery_extra = divmod(
                                    len(missing_ids), max(1, len(recovery_ranks))
                                )
                                cursor = 0
                                print(
                                    "\r\nSelf-play recovery: restarting "
                                    f"{len(recovery_ranks)} worker(s) and replaying exactly "
                                    f"{len(missing_ids)} unfinished game(s) "
                                    f"(attempt {stream_recovery_attempts}/2).",
                                    flush=True,
                                )
                                for recovery_idx, recovery_rank in enumerate(recovery_ranks):
                                    count = recovery_base + int(recovery_idx < recovery_extra)
                                    assigned_ids = missing_ids[cursor:cursor + count]
                                    cursor += count
                                    selfplay_pool.restart_worker(recovery_rank)
                                    if count <= 0:
                                        continue
                                    recovery_jobs = _recovery_game_jobs(
                                        stream_job_by_id, assigned_ids, task_id
                                    )
                                    result_file, progress_file = selfplay_pool.dispatch_task(
                                        rank=int(recovery_rank),
                                        task_id=task_id,
                                        model_state_path=model_state_path,
                                        model_state=model_state_cpu,
                                        temperature=rl_cfg.get('mcts_temperature'),
                                        runtime_overrides=_selfplay_runtime_overrides(
                                            recovery_attempt=stream_recovery_attempts
                                        ),
                                        num_games=0,
                                        stream_results_to_queue=True,
                                        hard_start_positions=[],
                                        stream_game_queue=True,
                                        initial_game_jobs=recovery_jobs,
                                    )
                                    active_workers[int(recovery_rank)] = {
                                        'chunk_games': 0,
                                        'progress_file': progress_file,
                                        'streaming': True,
                                    }
                                    current_progress_files[int(recovery_rank)] = progress_file
                                    result_files.append(result_file)
                                    progress_files.append(progress_file)
                                    pending.add(int(recovery_rank))
                                crashed_stream_workers.clear()
                                recovery_quiet_since = None

                    for rank in list(pending):
                        proc = selfplay_pool.processes.get(rank)
                        if proc is None or proc.is_alive():
                            continue
                        interrupted = _is_interrupt_exit_code(proc.exitcode)
                        if interrupted:
                            print("\r\nCtrl+C detected in self-play worker. Stopping workers...")
                            raise RLTrainingInterrupted("self-play")
                        if not global_game_stream_enabled:
                            raise RuntimeError(
                                f"Persistent self-play worker {int(rank)} exited "
                                f"unexpectedly with code {proc.exitcode}."
                            )
                        crashed_stream_workers[int(rank)] = (
                            f"native exit code {proc.exitcode}"
                        )
                        pending.discard(int(rank))
                        active_workers.pop(int(rank), None)
                else:
                    for rank in list(pending):
                        idx = rank_to_index[rank]
                        p = processes[idx]
                        p.join(timeout=0.2)
                        if p.is_alive():
                            continue
                        pending.remove(rank)
                        if _is_interrupt_exit_code(p.exitcode):
                            interrupted = True
                            print("\r\nCtrl+C detected in self-play worker. Stopping workers...")
                            raise RLTrainingInterrupted("self-play")
                # Persistent workers already block on result_queue.get().
                # A second delay here holds up workers waiting to send data.
                if pending and not use_persistent_pool:
                    time.sleep(0.05)

            if (
                global_game_stream_enabled
                and len(completed_stream_job_ids) != len(stream_job_by_id)
            ):
                missing = sorted(set(stream_job_by_id).difference(completed_stream_job_ids))
                raise RuntimeError(
                    f"Self-play stream ended with {len(missing)} missing games: {missing[:8]}"
                )
            games_bar.n = num_games
            games_bar.refresh()
        finally:
            games_bar.close()
            for pf in progress_files:
                try:
                    pf.unlink(missing_ok=True)
                except Exception:
                    pass
    except KeyboardInterrupt:
        interrupted = True
        print("\r\nCtrl+C detected during self-play. Stopping workers...")
        if use_persistent_pool:
            _shutdown_selfplay_pool()
        raise RLTrainingInterrupted("self-play")
    except Exception:
        interrupted = True
        if use_persistent_pool:
            _shutdown_selfplay_pool()
        raise
    finally:
        if interrupted and not use_persistent_pool:
            _terminate_workers(processes)
        if model_state_path is not None and not use_queue_transport:
            try:
                model_state_path.unlink(missing_ok=True)
            except Exception:
                pass

    selfplay_finished_at = time.perf_counter()
    selfplay_time = time.time() - start_time
    selfplay_startup_time = max(0.0, float((startup_done_time or start_time) - start_time))

    # Collect results
    collection_start = time.time()

    all_positions = [] if not stream_to_replay else None
    total_positions = queue_total_positions if use_queue_transport else 0
    game_lengths = list(queue_game_lengths) if use_queue_transport else []
    total_dropped_positions = queue_total_dropped_positions if use_queue_transport else 0
    total_history_invalid_dropped_positions = (
        queue_total_history_invalid_dropped_positions if use_queue_transport else 0
    )
    total_truncated_games = queue_total_truncated_games if use_queue_transport else 0
    total_truncated_policy_positions = (
        queue_total_truncated_policy_positions if use_queue_transport else 0
    )
    total_claimable_draw_ended_games = queue_total_claimable_draw_ended_games if use_queue_transport else 0
    total_adjudicated_games = queue_total_adjudicated_games if use_queue_transport else 0
    total_syzygy_ended_games = queue_total_syzygy_ended_games if use_queue_transport else 0
    total_syzygy_probe_positions = queue_total_syzygy_probe_positions if use_queue_transport else 0
    total_syzygy_probe_hits = queue_total_syzygy_probe_hits if use_queue_transport else 0
    total_completed_length_sum = queue_total_completed_length_sum if use_queue_transport else 0
    total_truncated_length_sum = queue_total_truncated_length_sum if use_queue_transport else 0
    total_completed_white_wins = queue_total_completed_white_wins if use_queue_transport else 0
    total_completed_black_wins = queue_total_completed_black_wins if use_queue_transport else 0
    total_completed_draws = queue_total_completed_draws if use_queue_transport else 0
    total_decisive_games = queue_total_decisive_games if use_queue_transport else 0
    total_decisive_length_sum = queue_total_decisive_length_sum if use_queue_transport else 0
    total_curriculum_dropped_positions = queue_total_curriculum_dropped_positions if use_queue_transport else 0
    total_cap_dropped_positions = queue_total_cap_dropped_positions if use_queue_transport else 0
    total_teacher_cap_selected_kld_sum = (
        queue_teacher_cap_selected_kld_sum if use_queue_transport else 0.0
    )
    total_teacher_cap_selected_kld_count = (
        queue_teacher_cap_selected_kld_count if use_queue_transport else 0
    )
    total_teacher_cap_dropped_kld_sum = (
        queue_teacher_cap_dropped_kld_sum if use_queue_transport else 0.0
    )
    total_teacher_cap_dropped_kld_count = (
        queue_teacher_cap_dropped_kld_count if use_queue_transport else 0
    )
    total_value_sum = queue_total_value_sum if use_queue_transport else 0.0
    total_value_sq_sum = queue_total_value_sq_sum if use_queue_transport else 0.0
    total_value_count = queue_total_value_count if use_queue_transport else 0
    total_resigned_games = queue_total_resigned_games if use_queue_transport else 0
    total_search_simulations_used_sum = queue_search_simulations_used_sum if use_queue_transport else 0
    total_search_fresh_simulations_used_sum = (
        queue_search_fresh_simulations_used_sum if use_queue_transport else 0
    )
    total_search_inherited_visit_credit_sum = (
        queue_search_inherited_visit_credit_sum if use_queue_transport else 0
    )
    total_search_simulations_budget_sum = queue_search_simulations_budget_sum if use_queue_transport else 0
    total_search_samples = queue_search_samples if use_queue_transport else 0
    total_search_difficulty_samples = queue_search_difficulty_samples if use_queue_transport else 0
    total_search_difficulty_sum = queue_search_difficulty_sum if use_queue_transport else 0.0
    total_search_difficulty_sq_sum = queue_search_difficulty_sq_sum if use_queue_transport else 0.0
    total_search_difficulty_budget_cross_sum = queue_search_difficulty_budget_cross_sum if use_queue_transport else 0.0
    total_search_budget_sq_sum = queue_search_budget_sq_sum if use_queue_transport else 0.0
    total_tree_reuse_attempts = queue_tree_reuse_attempts if use_queue_transport else 0
    total_tree_reuse_hits = queue_tree_reuse_hits if use_queue_transport else 0
    total_tree_inherited_visits_sum = queue_tree_inherited_visits_sum if use_queue_transport else 0
    total_tree_reuse_credit_samples = (
        queue_tree_reuse_credit_samples if use_queue_transport else 0
    )
    total_tree_reuse_quality_sum = queue_tree_reuse_quality_sum if use_queue_transport else 0.0
    total_tree_reuse_candidate_coverage_sum = (
        queue_tree_reuse_candidate_coverage_sum if use_queue_transport else 0.0
    )
    total_tree_reuse_visited_prior_mass_sum = (
        queue_tree_reuse_visited_prior_mass_sum if use_queue_transport else 0.0
    )
    total_tree_reuse_fresh_floor_sum = (
        queue_tree_reuse_fresh_floor_sum if use_queue_transport else 0
    )
    total_tree_reuse_scout_stability_sum = (
        queue_tree_reuse_scout_stability_sum if use_queue_transport else 0.0
    )
    total_tree_reuse_scout_extra_credit_sum = (
        queue_tree_reuse_scout_extra_credit_sum if use_queue_transport else 0
    )
    total_tree_reuse_scout_reduced_count = (
        queue_tree_reuse_scout_reduced_count if use_queue_transport else 0
    )
    total_shared_tree_searches = queue_shared_tree_searches if use_queue_transport else 0
    total_hard_start_games = queue_hard_start_games if use_queue_transport else 0
    total_opening_prefix_sampled_games = (
        queue_opening_prefix_sampled_games if use_queue_transport else 0
    )
    total_opening_prefix_games = queue_opening_prefix_games if use_queue_transport else 0
    total_opening_prefix_plies_sum = (
        queue_opening_prefix_plies_sum if use_queue_transport else 0
    )
    total_opening_sequence_counts = (
        dict(queue_opening_sequence_counts) if use_queue_transport else {}
    )
    total_search_simulations_used_samples = list(queue_search_simulations_used_samples) if use_queue_transport else []
    total_search_simulations_budget_samples = list(queue_search_simulations_budget_samples) if use_queue_transport else []
    total_profile_stats = dict(queue_profile_stats) if use_queue_transport else {}
    total_mcts_quality_stats = dict(queue_mcts_quality_stats) if use_queue_transport else defaultdict(float)
    if use_queue_transport:
        avg_queue_wait_ms = 1000.0 * float(queue_wait_total_s) / float(max(1, queue_wait_events))
        total_profile_stats['queue_wait_time_ms'] = float(avg_queue_wait_ms)
        total_profile_stats['queue_wait_total_s'] = float(queue_wait_total_s)
        total_profile_stats['queue_wait_events'] = int(queue_wait_events)
    else:
        total_profile_stats['queue_wait_time_ms'] = 0.0
        total_profile_stats['queue_wait_total_s'] = 0.0
        total_profile_stats['queue_wait_events'] = 0
    if not use_queue_transport:
        for idx, result_file in enumerate(result_files):
            if result_file.exists():
                try:
                    with open(result_file, 'rb') as f:
                        while True:
                            try:
                                payload = pickle.load(f)
                            except EOFError:
                                break
                            if isinstance(payload, tuple) and len(payload) == 3:
                                positions, lengths, stats = payload
                            else:
                                raise ValueError(f"Unexpected self-play result payload format: {type(payload).__name__}")

                            if actor_is_best:
                                positions = [
                                    (*pos[:7], REPLAY_SOURCE_CHAMPION, *pos[8:])
                                    for pos in positions
                                ]
                            total_positions += len(positions)
                            for pos in positions:
                                try:
                                    v = float(pos[3].reshape(-1)[0].item())
                                except Exception:
                                    continue
                                if math.isfinite(v):
                                    total_value_sum += v
                                    total_value_sq_sum += v * v
                                    total_value_count += 1
                            if stream_to_replay:
                                for position in positions:
                                    replay_buffer.add(position)
                            else:
                                all_positions.extend(positions)
                            game_lengths.extend(lengths)
                            total_dropped_positions += int((stats or {}).get('dropped_positions', 0))
                            total_history_invalid_dropped_positions += int(
                                (stats or {}).get('history_invalid_dropped_positions', 0)
                            )
                            total_truncated_games += int((stats or {}).get('truncated_games', 0))
                            total_truncated_policy_positions += int(
                                (stats or {}).get('truncated_policy_positions', 0)
                            )
                            total_claimable_draw_ended_games += int((stats or {}).get('claimable_draw_ended_games', 0))
                            total_adjudicated_games += int((stats or {}).get('adjudicated_games', 0))
                            total_syzygy_ended_games += int((stats or {}).get('syzygy_ended_games', 0))
                            total_syzygy_probe_positions += int((stats or {}).get('syzygy_probe_positions', 0))
                            total_syzygy_probe_hits += int((stats or {}).get('syzygy_probe_hits', 0))
                            total_completed_length_sum += int((stats or {}).get('completed_length_sum', 0))
                            total_truncated_length_sum += int((stats or {}).get('truncated_length_sum', 0))
                            total_completed_white_wins += int((stats or {}).get('completed_white_wins', 0))
                            total_completed_black_wins += int((stats or {}).get('completed_black_wins', 0))
                            total_completed_draws += int((stats or {}).get('completed_draws', 0))
                            total_decisive_games += int((stats or {}).get('decisive_games', 0))
                            total_decisive_length_sum += int((stats or {}).get('decisive_length_sum', 0))
                            total_curriculum_dropped_positions += int((stats or {}).get('curriculum_dropped_positions', 0))
                            total_cap_dropped_positions += int((stats or {}).get('cap_dropped_positions', 0))
                            teacher_cap_stats = _teacher_cap_kld_sufficient_stats(stats)
                            total_teacher_cap_selected_kld_sum += teacher_cap_stats['selected_sum']
                            total_teacher_cap_selected_kld_count += teacher_cap_stats['selected_count']
                            total_teacher_cap_dropped_kld_sum += teacher_cap_stats['dropped_sum']
                            total_teacher_cap_dropped_kld_count += teacher_cap_stats['dropped_count']
                            total_resigned_games += int((stats or {}).get('resigned_games', 0))
                            total_search_simulations_used_sum += int((stats or {}).get('search_simulations_used_sum', 0))
                            total_search_fresh_simulations_used_sum += int(
                                (stats or {}).get('search_fresh_simulations_used_sum', 0)
                            )
                            total_search_inherited_visit_credit_sum += int(
                                (stats or {}).get('search_inherited_visit_credit_sum', 0)
                            )
                            total_search_simulations_budget_sum += int((stats or {}).get('search_simulations_budget_sum', 0))
                            total_search_samples += int((stats or {}).get('search_samples', 0))
                            total_search_difficulty_samples += int((stats or {}).get('search_difficulty_samples', 0))
                            total_search_difficulty_sum += float((stats or {}).get('search_difficulty_sum', 0.0) or 0.0)
                            total_search_difficulty_sq_sum += float((stats or {}).get('search_difficulty_sq_sum', 0.0) or 0.0)
                            total_search_difficulty_budget_cross_sum += float(
                                (stats or {}).get('search_difficulty_budget_cross_sum', 0.0) or 0.0
                            )
                            total_search_budget_sq_sum += float((stats or {}).get('search_budget_sq_sum', 0.0) or 0.0)
                            total_tree_reuse_attempts += int((stats or {}).get('tree_reuse_attempts', 0))
                            total_tree_reuse_hits += int((stats or {}).get('tree_reuse_hits', 0))
                            total_tree_inherited_visits_sum += int(
                                (stats or {}).get('tree_inherited_visits_sum', 0) or 0
                            )
                            total_tree_reuse_credit_samples += int(
                                (stats or {}).get('tree_reuse_credit_samples', 0) or 0
                            )
                            total_tree_reuse_quality_sum += float(
                                (stats or {}).get('tree_reuse_quality_sum', 0.0) or 0.0
                            )
                            total_tree_reuse_candidate_coverage_sum += float(
                                (stats or {}).get('tree_reuse_candidate_coverage_sum', 0.0) or 0.0
                            )
                            total_tree_reuse_visited_prior_mass_sum += float(
                                (stats or {}).get('tree_reuse_visited_prior_mass_sum', 0.0) or 0.0
                            )
                            total_tree_reuse_fresh_floor_sum += int(
                                (stats or {}).get('tree_reuse_fresh_floor_sum', 0) or 0
                            )
                            total_tree_reuse_scout_stability_sum += float(
                                (stats or {}).get('tree_reuse_scout_stability_sum', 0.0) or 0.0
                            )
                            total_tree_reuse_scout_extra_credit_sum += int(
                                (stats or {}).get('tree_reuse_scout_extra_credit_sum', 0) or 0
                            )
                            total_tree_reuse_scout_reduced_count += int(
                                (stats or {}).get('tree_reuse_scout_reduced_count', 0) or 0
                            )
                            total_shared_tree_searches += int((stats or {}).get('shared_tree_searches', 0))
                            total_hard_start_games += int((stats or {}).get('hard_start_games', 0))
                            total_opening_prefix_sampled_games += int(
                                (stats or {}).get('opening_prefix_sampled_games', 0)
                            )
                            total_opening_prefix_games += int(
                                (stats or {}).get('opening_prefix_games', 0)
                            )
                            total_opening_prefix_plies_sum += int(
                                (stats or {}).get('opening_prefix_plies_sum', 0)
                            )
                            for sequence, count in dict(
                                (stats or {}).get('opening_sequence_counts', {}) or {}
                            ).items():
                                sequence = str(sequence)
                                total_opening_sequence_counts[sequence] = (
                                    int(total_opening_sequence_counts.get(sequence, 0))
                                    + int(count)
                                )
                            total_search_simulations_used_samples.extend(list((stats or {}).get('search_simulations_used_samples', []) or []))
                            total_search_simulations_budget_samples.extend(list((stats or {}).get('search_simulations_budget_samples', []) or []))
                            _accumulate_mcts_quality_stats(total_mcts_quality_stats, stats or {})
                            _accumulate_profile_stats(total_profile_stats, (stats or {}).get('profile', {}) or {})
                    result_file.unlink()
                except Exception as e:
                    print(f"Warning: Failed to load results from worker {idx}: {e}")
            else:
                print(f"Warning: Worker {idx} result file not found")

    collection_time = time.time() - collection_start
    _recompute_profile_ratios(total_profile_stats)
    total_time = time.time() - start_time

    avg_length = np.mean(game_lengths) if game_lengths else 0
    filtered_positions = int(total_curriculum_dropped_positions + total_cap_dropped_positions)
    total_generated_positions = total_positions + total_dropped_positions + filtered_positions
    replay_positions_per_sec = total_positions / total_time if total_time > 0 else 0.0
    played_positions_per_sec = total_generated_positions / total_time if total_time > 0 else 0.0
    # Backward-compatible return value: callers historically called this
    # positions_per_sec, but it has always meant positions retained for replay.
    positions_per_sec = replay_positions_per_sec
    kept_ratio = (
        100.0 * total_positions / total_generated_positions
        if total_generated_positions > 0
        else 0.0
    )
    completed_games = max(0, len(game_lengths) - total_truncated_games)
    decisive_games = int(total_decisive_games)
    completed_draw_rate = (
        float(total_completed_draws) / float(completed_games)
        if completed_games > 0
        else 0.0
    )
    decisive_rate = (
        float(decisive_games) / float(completed_games)
        if completed_games > 0
        else 0.0
    )
    total_auto_draw_ended_games = int(total_claimable_draw_ended_games)
    auto_draw_rate = (
        float(total_auto_draw_ended_games) / float(max(1, len(game_lengths)))
        if game_lengths
        else 0.0
    )
    truncated_rate = (
        float(total_truncated_games) / float(max(1, len(game_lengths)))
        if game_lengths
        else 0.0
    )
    decisive_avg_length = (
        float(total_decisive_length_sum) / float(decisive_games)
        if decisive_games > 0
        else 0.0
    )
    avg_game_value = (total_value_sum / total_value_count) if total_value_count > 0 else 0.0
    value_var = (total_value_sq_sum / total_value_count) - (avg_game_value ** 2) if total_value_count > 0 else 0.0
    value_std = math.sqrt(max(0.0, value_var))
    mcts_quality_samples = int(float(total_mcts_quality_stats.get('mcts_prior_agreement_samples', 0.0) or 0.0))
    policy_target_sample_count = int(
        float(total_mcts_quality_stats.get('policy_target_sample_count', 0.0) or 0.0)
    )
    policy_target_challenge_delta_intervention_count = int(
        float(
            total_mcts_quality_stats.get(
                'policy_target_challenge_delta_intervention_count', 0.0
            ) or 0.0
        )
    )
    mcts_q_delta_samples = int(float(total_mcts_quality_stats.get('mcts_q_delta_samples', 0.0) or 0.0))
    mcts_q_delta_values = list(total_mcts_quality_stats.get('mcts_q_delta_values', []) or [])
    mcts_q_delta_hist = list(total_mcts_quality_stats.get('mcts_q_delta_hist', []) or [])
    if sum(int(v or 0) for v in mcts_q_delta_hist) <= 0 and mcts_q_delta_values:
        mcts_q_delta_hist = _q_delta_histogram(mcts_q_delta_values)
    mcts_changed_q_delta_samples = int(float(total_mcts_quality_stats.get('mcts_changed_q_delta_samples', 0.0) or 0.0))
    mcts_changed_q_delta_values = list(total_mcts_quality_stats.get('mcts_changed_q_delta_values', []) or [])
    mcts_changed_q_delta_hist = list(total_mcts_quality_stats.get('mcts_changed_q_delta_hist', []) or [])
    if sum(int(v or 0) for v in mcts_changed_q_delta_hist) <= 0 and mcts_changed_q_delta_values:
        mcts_changed_q_delta_hist = _q_delta_histogram(mcts_changed_q_delta_values)
    mcts_phase_stats = {}
    for phase in ('opening', 'middlegame', 'endgame'):
        samples = float(total_mcts_quality_stats.get(f'mcts_phase_{phase}_samples', 0.0) or 0.0)
        changed = float(total_mcts_quality_stats.get(f'mcts_phase_{phase}_changed_count', 0.0) or 0.0)
        mcts_phase_stats[f'mcts_phase_{phase}_samples'] = int(samples)
        mcts_phase_stats[f'mcts_phase_{phase}_changed_count'] = int(changed)
        mcts_phase_stats[f'mcts_changed_{phase}_rate'] = changed / samples if samples > 0.0 else 0.0
    budget_quality_stats = {}
    for budget in (64, 128, 192, 256, 320):
        prefix = f'mcts_budget_{budget}'
        samples = float(total_mcts_quality_stats.get(f'{prefix}_samples', 0.0) or 0.0)
        budget_sum = float(total_mcts_quality_stats.get(f'{prefix}_budget_sum', 0.0) or 0.0)
        budget_quality_stats.update({
            f'{prefix}_root_count': int(samples),
            f'{prefix}_useful_change_rate': (
                float(total_mcts_quality_stats.get(f'{prefix}_useful_change_count', 0.0) or 0.0)
                / samples if samples > 0.0 else 0.0
            ),
            f'{prefix}_policy_kl_mean': (
                float(total_mcts_quality_stats.get(f'{prefix}_policy_kl_sum', 0.0) or 0.0)
                / samples if samples > 0.0 else 0.0
            ),
            f'{prefix}_target_entropy_mean': (
                float(total_mcts_quality_stats.get(f'{prefix}_target_entropy_sum', 0.0) or 0.0)
                / samples if samples > 0.0 else 0.0
            ),
            f'{prefix}_fresh_sim_share': (
                float(total_mcts_quality_stats.get(f'{prefix}_fresh_sim_sum', 0.0) or 0.0)
                / budget_sum if budget_sum > 0.0 else 0.0
            ),
        })
    budget_quality_levels = _summarize_mcts_budget_quality_levels(
        total_mcts_quality_stats.get('mcts_budget_quality_levels_raw', {})
    )
    budget_quality_samples = sum(
        int(bucket['samples']) for bucket in budget_quality_levels.values()
    )
    budget_quality_stats.update({
        'mcts_budget_quality_samples': int(budget_quality_samples),
        'mcts_budget_quality_coverage': (
            float(budget_quality_samples) / float(mcts_quality_samples)
            if mcts_quality_samples > 0 else 0.0
        ),
        'mcts_budget_quality_levels': budget_quality_levels,
    })
    if total_search_difficulty_samples > 0:
        difficulty_n = float(total_search_difficulty_samples)
        difficulty_mean = total_search_difficulty_sum / difficulty_n
        budget_mean_for_difficulty = total_search_simulations_budget_sum / difficulty_n
        difficulty_var = max(
            0.0,
            total_search_difficulty_sq_sum / difficulty_n - difficulty_mean ** 2,
        )
        budget_var = max(
            0.0,
            total_search_budget_sq_sum / difficulty_n - budget_mean_for_difficulty ** 2,
        )
        difficulty_budget_cov = (
            total_search_difficulty_budget_cross_sum / difficulty_n
            - difficulty_mean * budget_mean_for_difficulty
        )
        difficulty_budget_denom = math.sqrt(difficulty_var * budget_var)
        difficulty_budget_correlation = (
            difficulty_budget_cov / difficulty_budget_denom
            if difficulty_budget_denom > 1e-12 else 0.0
        )
    else:
        difficulty_mean = 0.0
        difficulty_budget_correlation = 0.0
    opening_diversity = _summarize_opening_sequence_counts(
        total_opening_sequence_counts
    )
    worker_game_counts = np.asarray(
        [int(completed_games_by_rank.get(int(rank), 0)) for rank, _ in worker_specs],
        dtype=np.float32,
    )
    worker_finish_values = list(worker_finished_at.values()) if 'worker_finished_at' in locals() else []
    selfplay_stats = {
        'startup_time': float(selfplay_startup_time),
        # Completed chunks keep their replay rows across a worker restart, but
        # pre-crash per-game aggregates are emitted only by the worker's final
        # payload. Mark such rows explicitly instead of presenting partial
        # Gumbel/opening telemetry as a complete iteration.
        'telemetry_complete': int(
            int(locals().get('stream_recovery_attempts', 0) or 0) == 0
        ),
        'recovery_attempts': int(
            locals().get('stream_recovery_attempts', 0) or 0
        ),
        'worker_count': int(len(worker_specs)),
        'games_per_worker_mean': (
            float(num_games) / float(len(worker_specs)) if worker_specs else 0.0
        ),
        'games_per_worker_min': float(worker_game_counts.min()) if worker_game_counts.size else 0.0,
        'games_per_worker_max': float(worker_game_counts.max()) if worker_game_counts.size else 0.0,
        'games_per_worker_std': float(worker_game_counts.std()) if worker_game_counts.size else 0.0,
        'worker_finish_spread_s': (
            float(max(worker_finish_values) - min(worker_finish_values))
            if len(worker_finish_values) > 1 else 0.0
        ),
        'tail_10pct_time_s': (
            max(0.0, float(selfplay_finished_at - tail_90_reached_at))
            if tail_90_reached_at is not None else 0.0
        ),
        'global_game_stream_enabled': int(bool(global_game_stream_enabled)),
        'completed_games': int(completed_games),
        'completed_white_wins': int(total_completed_white_wins),
        'completed_black_wins': int(total_completed_black_wins),
        'completed_draws': int(total_completed_draws),
        'completed_draw_rate': float(completed_draw_rate),
        'avg_game_value': float(avg_game_value),
        'value_std': float(value_std),
        **budget_quality_stats,
        'truncated_games': int(total_truncated_games),
        'truncated_policy_positions': int(total_truncated_policy_positions),
        'unknown_value_positions': int(max(0, total_positions - total_value_count)),
        'value_target_coverage': (
            float(total_value_count) / float(total_positions)
            if total_positions > 0 else 0.0
        ),
        'claimable_draw_ended_games': int(total_claimable_draw_ended_games),
        'adjudicated_games': int(total_adjudicated_games),
        'syzygy_ended_games': int(total_syzygy_ended_games),
        'syzygy_probe_positions': int(total_syzygy_probe_positions),
        'syzygy_probe_hits': int(total_syzygy_probe_hits),
        'decisive_games': int(decisive_games),
        'decisive_rate': float(decisive_rate),
        'auto_draw_rate': float(auto_draw_rate),
        'truncated_rate': float(truncated_rate),
        'decisive_avg_length': float(decisive_avg_length),
        'curriculum_dropped_positions': int(total_curriculum_dropped_positions),
        'cap_dropped_positions': int(total_cap_dropped_positions),
        'history_invalid_dropped_positions': int(
            total_history_invalid_dropped_positions
        ),
        'teacher_cap_selected_policy_kld_mean': (
            total_teacher_cap_selected_kld_sum / total_teacher_cap_selected_kld_count
            if total_teacher_cap_selected_kld_count > 0 else None
        ),
        'teacher_cap_dropped_policy_kld_mean': (
            total_teacher_cap_dropped_kld_sum / total_teacher_cap_dropped_kld_count
            if total_teacher_cap_dropped_kld_count > 0 else None
        ),
        'teacher_cap_selected_policy_kld_count': int(
            total_teacher_cap_selected_kld_count
        ),
        'teacher_cap_dropped_policy_kld_count': int(
            total_teacher_cap_dropped_kld_count
        ),
        'replay_candidate_positions': int(total_positions + filtered_positions),
        'played_positions': int(total_generated_positions),
        'resigned_games': int(total_resigned_games),
        'replay_positions_per_sec': float(replay_positions_per_sec),
        'played_positions_per_sec': float(played_positions_per_sec),
        # One completed simulation/visit is one root->leaf selection followed
        # by terminal/NN evaluation and backpropagation. Do not multiply it by
        # path length: that separate diagnostic is a traversal counter.
        'mcts_simulations_per_sec': (
            float(total_search_fresh_simulations_used_sum) / float(total_time)
            if total_time > 0.0
            else 0.0
        ),
        'mcts_effective_simulations_per_sec': (
            float(total_search_simulations_used_sum) / float(total_time)
            if total_time > 0.0
            else 0.0
        ),
        'mcts_nn_evaluations_per_sec': (
            float(total_profile_stats.get('mcts_nn_inference_batch_items', 0) or 0) / float(total_time)
            if total_time > 0.0
            else 0.0
        ),
        'mcts_selection_node_traversals_per_sec': (
            float(total_profile_stats.get('mcts_selection_node_traversals', 0) or 0) / float(total_time)
            if total_time > 0.0
            else 0.0
        ),
        'search_simulations_used_avg': float(total_search_simulations_used_sum) / float(total_search_samples) if total_search_samples > 0 else 0.0,
        'search_fresh_simulations_used_avg': float(total_search_fresh_simulations_used_sum) / float(total_search_samples) if total_search_samples > 0 else 0.0,
        'search_inherited_visit_credit_avg': float(total_search_inherited_visit_credit_sum) / float(total_search_samples) if total_search_samples > 0 else 0.0,
        'search_simulations_budget_avg': float(total_search_simulations_budget_sum) / float(total_search_samples) if total_search_samples > 0 else 0.0,
        'search_simulations_budget_p10': float(np.percentile(np.asarray(total_search_simulations_budget_samples, dtype=np.float32), 10)) if total_search_simulations_budget_samples else 0.0,
        'search_simulations_budget_p50': float(np.percentile(np.asarray(total_search_simulations_budget_samples, dtype=np.float32), 50)) if total_search_simulations_budget_samples else 0.0,
        'search_simulations_budget_p90': float(np.percentile(np.asarray(total_search_simulations_budget_samples, dtype=np.float32), 90)) if total_search_simulations_budget_samples else 0.0,
        'search_simulations_budget_min': float(np.min(np.asarray(total_search_simulations_budget_samples, dtype=np.float32))) if total_search_simulations_budget_samples else 0.0,
        'search_simulations_budget_max': float(np.max(np.asarray(total_search_simulations_budget_samples, dtype=np.float32))) if total_search_simulations_budget_samples else 0.0,
        'search_simulations_budget_target': float(
            rl_cfg.get('mcts_simulations', 0)
        ),
        'search_simulations_used_p10': float(np.percentile(np.asarray(total_search_simulations_used_samples, dtype=np.float32), 10)) if total_search_simulations_used_samples else 0.0,
        'search_samples': int(total_search_samples),
        'search_difficulty_samples': int(total_search_difficulty_samples),
        'search_difficulty_mean': float(difficulty_mean),
        'search_difficulty_budget_correlation': float(difficulty_budget_correlation),
        'tree_reuse_attempts': int(total_tree_reuse_attempts),
        'tree_reuse_hits': int(total_tree_reuse_hits),
        'tree_reuse_hit_rate': (
            float(total_tree_reuse_hits) / float(total_tree_reuse_attempts)
            if total_tree_reuse_attempts > 0 else 0.0
        ),
        'tree_inherited_visits_avg': (
            float(total_tree_inherited_visits_sum) / float(total_tree_reuse_hits)
            if total_tree_reuse_hits > 0 else 0.0
        ),
        'tree_reuse_credit_samples': int(total_tree_reuse_credit_samples),
        'tree_reuse_quality_avg': (
            float(total_tree_reuse_quality_sum) / float(total_tree_reuse_credit_samples)
            if total_tree_reuse_credit_samples > 0 else 0.0
        ),
        'tree_reuse_candidate_coverage_avg': (
            float(total_tree_reuse_candidate_coverage_sum) / float(total_tree_reuse_credit_samples)
            if total_tree_reuse_credit_samples > 0 else 0.0
        ),
        'tree_reuse_visited_prior_mass_avg': (
            float(total_tree_reuse_visited_prior_mass_sum) / float(total_tree_reuse_credit_samples)
            if total_tree_reuse_credit_samples > 0 else 0.0
        ),
        'tree_reuse_fresh_floor_avg': (
            float(total_tree_reuse_fresh_floor_sum) / float(total_tree_reuse_credit_samples)
            if total_tree_reuse_credit_samples > 0 else 0.0
        ),
        'tree_reuse_scout_stability_avg': (
            float(total_tree_reuse_scout_stability_sum) / float(total_tree_reuse_credit_samples)
            if total_tree_reuse_credit_samples > 0 else 0.0
        ),
        'tree_reuse_scout_extra_credit_avg': (
            float(total_tree_reuse_scout_extra_credit_sum) / float(total_tree_reuse_credit_samples)
            if total_tree_reuse_credit_samples > 0 else 0.0
        ),
        'tree_reuse_scout_reduction_rate': (
            float(total_tree_reuse_scout_reduced_count) / float(total_tree_reuse_credit_samples)
            if total_tree_reuse_credit_samples > 0 else 0.0
        ),
        'opponent_source_counts': {
            ('best' if actor_is_best else 'current'): int(completed_games + total_truncated_games),
        },
        'opponent_debug': {
            'mode': 'best_both_sides' if actor_is_best else 'learner_both_sides',
            'source_weights': {('best' if actor_is_best else 'current'): 1.0},
        },
        'shared_tree_search_fraction': (
            float(total_shared_tree_searches) / float(total_search_samples)
            if total_search_samples > 0 else 0.0
        ),
        'hard_start_games': int(total_hard_start_games),
        'normal_start_games': int(max(0, completed_games - total_hard_start_games)),
        'normal_start_no_prefix_games': int(max(
            0,
            completed_games - total_hard_start_games - total_opening_prefix_games,
        )),
        'opening_prefix_sampled_games': int(total_opening_prefix_sampled_games),
        'opening_prefix_games': int(total_opening_prefix_games),
        'opening_prefix_applied_games': int(total_opening_prefix_games),
        'opening_prefix_fraction': (
            float(total_opening_prefix_games)
            / float(max(0, completed_games - total_hard_start_games))
            if completed_games > total_hard_start_games else 0.0
        ),
        'opening_prefix_coverage_normal_start': (
            float(total_opening_prefix_games)
            / float(max(0, completed_games - total_hard_start_games))
            if completed_games > total_hard_start_games else 0.0
        ),
        'opening_prefix_coverage_completed': (
            float(total_opening_prefix_games) / float(completed_games)
            if completed_games > 0 else 0.0
        ),
        'opening_prefix_plies_avg': (
            float(total_opening_prefix_plies_sum) / float(total_opening_prefix_games)
            if total_opening_prefix_games > 0 else 0.0
        ),
        'opening_sequence_games': int(opening_diversity['games']),
        'opening_unique_8ply': int(opening_diversity['unique']),
        'opening_effective_8ply': float(opening_diversity['effective']),
        'opening_top1_8ply_rate': float(opening_diversity['top1_rate']),
        'mcts_prior_agreement_samples': int(mcts_quality_samples),
        'policy_target_sample_count': int(policy_target_sample_count),
        'policy_target_challenge_delta_intervention_count': int(
            policy_target_challenge_delta_intervention_count
        ),
        'policy_target_challenge_delta_intervention_rate': (
            float(policy_target_challenge_delta_intervention_count)
            / float(policy_target_sample_count)
            if policy_target_sample_count > 0
            else 0.0
        ),
        'mcts_prior_agreement_rate': (
            float(total_mcts_quality_stats.get('mcts_prior_agreement_sum', 0.0) or 0.0) / float(mcts_quality_samples)
            if mcts_quality_samples > 0
            else 0.0
        ),
        'mcts_prior_changed_rate': (
            float(total_mcts_quality_stats.get('mcts_prior_changed_count', 0.0) or 0.0) / float(mcts_quality_samples)
            if mcts_quality_samples > 0
            else 0.0
        ),
        **mcts_phase_stats,
        'mcts_prior_top_visit_prob_mean': (
            float(total_mcts_quality_stats.get('mcts_prior_top_visit_prob_sum', 0.0) or 0.0) / float(mcts_quality_samples)
            if mcts_quality_samples > 0
            else 0.0
        ),
        'mcts_top_prior_prob_mean': (
            float(total_mcts_quality_stats.get('mcts_top_prior_prob_sum', 0.0) or 0.0) / float(mcts_quality_samples)
            if mcts_quality_samples > 0
            else 0.0
        ),
        'mcts_policy_kl_mean': (
            float(total_mcts_quality_stats.get('mcts_policy_kl_sum', 0.0) or 0.0) / float(mcts_quality_samples)
            if mcts_quality_samples > 0
            else 0.0
        ),
        'mcts_top_visit_prob_mean': (
            float(total_mcts_quality_stats.get('mcts_top_visit_prob_sum', 0.0) or 0.0) / float(mcts_quality_samples)
            if mcts_quality_samples > 0
            else 0.0
        ),
        'mcts_visit_gap_mean': (
            float(total_mcts_quality_stats.get('mcts_visit_gap_sum', 0.0) or 0.0) / float(mcts_quality_samples)
            if mcts_quality_samples > 0
            else 0.0
        ),
        'mcts_visit_entropy_mean': (
            float(total_mcts_quality_stats.get('mcts_visit_entropy_sum', 0.0) or 0.0) / float(mcts_quality_samples)
            if mcts_quality_samples > 0
            else 0.0
        ),
        'mcts_good_target_rate': (
            float(total_mcts_quality_stats.get('mcts_good_target_count', 0.0) or 0.0) / float(mcts_quality_samples)
            if mcts_quality_samples > 0
            else 0.0
        ),
        'mcts_explored_prior_mass_mean': (
            float(total_mcts_quality_stats.get('mcts_explored_prior_mass_sum', 0.0) or 0.0) / float(mcts_quality_samples)
            if mcts_quality_samples > 0
            else 0.0
        ),
        'mcts_visited_move_count_mean': (
            float(total_mcts_quality_stats.get('mcts_visited_move_count_sum', 0.0) or 0.0) / float(mcts_quality_samples)
            if mcts_quality_samples > 0
            else 0.0
        ),
        'mcts_legal_move_count_mean': (
            float(total_mcts_quality_stats.get('mcts_legal_move_count_sum', 0.0) or 0.0) / float(mcts_quality_samples)
            if mcts_quality_samples > 0
            else 0.0
        ),
        'mcts_visit_coverage_ratio_mean': (
            float(total_mcts_quality_stats.get('mcts_visit_coverage_ratio_sum', 0.0) or 0.0) / float(mcts_quality_samples)
            if mcts_quality_samples > 0
            else 0.0
        ),
        'gumbel_action_budget_mean': (
            float(total_mcts_quality_stats.get('gumbel_action_budget_sum', 0.0) or 0.0)
            / float(total_search_samples)
            if total_search_samples > 0 else 0.0
        ),
        'gumbel_considered_actions_mean': (
            float(total_mcts_quality_stats.get('gumbel_considered_actions_sum', 0.0) or 0.0)
            / float(total_search_samples)
            if total_search_samples > 0 else 0.0
        ),
        'gumbel_initial_round_visits_mean': (
            float(total_mcts_quality_stats.get('gumbel_initial_round_visits_sum', 0.0) or 0.0)
            / float(total_search_samples)
            if total_search_samples > 0 else 0.0
        ),
        'gumbel_width_adapted_rate': (
            float(total_mcts_quality_stats.get('gumbel_width_adapted_count', 0.0) or 0.0)
            / float(total_search_samples)
            if total_search_samples > 0 else 0.0
        ),
        'mcts_q_delta_samples': int(mcts_q_delta_samples),
        'mcts_q_delta_mean': (
            float(total_mcts_quality_stats.get('mcts_q_delta_sum', 0.0) or 0.0) / float(mcts_q_delta_samples)
            if mcts_q_delta_samples > 0
            else 0.0
        ),
        'mcts_q_delta_p10': (
            _q_delta_percentile_from_histogram(mcts_q_delta_hist, 10)
            if sum(int(v or 0) for v in mcts_q_delta_hist) > 0
            else 0.0
        ),
        'mcts_q_delta_p50': (
            _q_delta_percentile_from_histogram(mcts_q_delta_hist, 50)
            if sum(int(v or 0) for v in mcts_q_delta_hist) > 0
            else 0.0
        ),
        'mcts_q_delta_p90': (
            _q_delta_percentile_from_histogram(mcts_q_delta_hist, 90)
            if sum(int(v or 0) for v in mcts_q_delta_hist) > 0
            else 0.0
        ),
        'mcts_changed_to_lower_q_rate': (
            float(total_mcts_quality_stats.get('mcts_changed_to_lower_q_count', 0.0) or 0.0) / float(mcts_q_delta_samples)
            if mcts_q_delta_samples > 0
            else 0.0
        ),
        'mcts_changed_to_higher_q_count': int(total_mcts_quality_stats.get('mcts_changed_to_higher_q_count', 0.0) or 0.0),
        'mcts_changed_q_delta_samples': int(mcts_changed_q_delta_samples),
        'mcts_changed_q_delta_mean': (
            float(total_mcts_quality_stats.get('mcts_changed_q_delta_sum', 0.0) or 0.0) / float(mcts_changed_q_delta_samples)
            if mcts_changed_q_delta_samples > 0
            else 0.0
        ),
        'mcts_changed_q_delta_p10': (
            _q_delta_percentile_from_histogram(mcts_changed_q_delta_hist, 10)
            if sum(int(v or 0) for v in mcts_changed_q_delta_hist) > 0
            else 0.0
        ),
        'mcts_changed_q_delta_p50': (
            _q_delta_percentile_from_histogram(mcts_changed_q_delta_hist, 50)
            if sum(int(v or 0) for v in mcts_changed_q_delta_hist) > 0
            else 0.0
        ),
        'mcts_changed_q_delta_p90': (
            _q_delta_percentile_from_histogram(mcts_changed_q_delta_hist, 90)
            if sum(int(v or 0) for v in mcts_changed_q_delta_hist) > 0
            else 0.0
        ),
        'mcts_changed_to_higher_q_rate': (
            float(total_mcts_quality_stats.get('mcts_changed_to_higher_q_count', 0.0) or 0.0) / float(mcts_changed_q_delta_samples)
            if mcts_changed_q_delta_samples > 0
            else 0.0
        ),
        'mcts_changed_to_lower_q_when_changed_rate': (
            float(total_mcts_quality_stats.get('mcts_changed_to_lower_q_count', 0.0) or 0.0) / float(mcts_changed_q_delta_samples)
            if mcts_changed_q_delta_samples > 0
            else 0.0
        ),
        'profile': dict(total_profile_stats),
    }

    return (
        all_positions or [],
        total_positions,
        avg_length,
        positions_per_sec,
        selfplay_time,
        collection_time,
        selfplay_stats,
    )


# ==============================================================================
# MAIN TRAINING LOOP
# ==============================================================================

def _validate_pause_after_iteration(pause_after_iteration, total_iterations):
    """Validate an optional absolute completed-iteration pause target."""
    if pause_after_iteration is None:
        return None
    pause_after_iteration = int(pause_after_iteration)
    total_iterations = int(total_iterations)
    if not 1 <= pause_after_iteration <= total_iterations:
        raise ValueError(
            "--pause-after-iteration must be between 1 and the configured "
            f"total iterations ({total_iterations}); got {pause_after_iteration}."
        )
    return pause_after_iteration


def _should_pause_after_iteration(completed_iteration, total_iterations, pause_after_iteration):
    """Pause only at a requested boundary that has another iteration after it."""
    return bool(
        pause_after_iteration is not None
        and int(completed_iteration) == int(pause_after_iteration)
        and int(completed_iteration) < int(total_iterations)
    )


def _parse_cli_args(argv=None):
    parser = argparse.ArgumentParser(description="Train the chess RL learner.")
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
        help=(
            "Constrain RL to a model profile; without it, the selected startup "
            "checkpoint determines the profile."
        ),
    )
    initialization = parser.add_mutually_exclusive_group()
    initialization.add_argument(
        "--menu",
        action="store_true",
        help="Choose the startup mode and checkpoint even on the first launch.",
    )
    initialization.add_argument(
        "--fresh-canonical-il",
        action="store_true",
        help=(
            "Start a new RL run non-interactively from this architecture's best IL "
            "checkpoint with a new optimizer, schedule and empty replay."
        ),
    )
    initialization.add_argument(
        "--resume-checkpoint",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "Resume the exact checkpoint inside its architecture's RL checkpoint "
            "directory, including optimizer and replay state when available."
        ),
    )
    parser.add_argument(
        "--require-resume-sidecars",
        action="store_true",
        help="Fail before self-play if replay sidecars cannot be restored; requires --resume-checkpoint.",
    )
    resume_identity_mode = parser.add_mutually_exclusive_group()
    resume_identity_mode.add_argument(
        "--allow-resume-source-amendment",
        action="store_true",
        help=(
            "Allow an explicitly documented source-tree SHA change on strict resume; "
            "seed, Git commit, and effective config identities must still match."
        ),
    )
    resume_identity_mode.add_argument(
        "--fork-resume-experiment",
        action="store_true",
        help=(
            "Resume model/training state while starting a new candidate archive "
            "identity with a durable parent-lineage record. Requires a reason."
        ),
    )
    parser.add_argument(
        "--resume-source-amendment-reason",
        default=None,
        help="Required audit note when --allow-resume-source-amendment is used.",
    )
    parser.add_argument(
        "--resume-experiment-reason",
        default=None,
        help="Required audit note when --fork-resume-experiment is used.",
    )
    parser.add_argument(
        "--pause-after-iteration",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Save a synchronized model/replay checkpoint and stop cleanly "
            "after completed iteration N."
        ),
    )
    return parser.parse_args(argv)


def _validate_resume_mode_args(args):
    if args.require_resume_sidecars and args.resume_checkpoint is None:
        raise ValueError("--require-resume-sidecars requires --resume-checkpoint")
    if args.allow_resume_source_amendment and args.resume_checkpoint is None:
        raise ValueError("--allow-resume-source-amendment requires --resume-checkpoint")
    if args.allow_resume_source_amendment and not str(args.resume_source_amendment_reason or "").strip():
        raise ValueError("--allow-resume-source-amendment requires --resume-source-amendment-reason")
    if args.resume_source_amendment_reason and not args.allow_resume_source_amendment:
        raise ValueError("--resume-source-amendment-reason requires --allow-resume-source-amendment")
    if args.fork_resume_experiment and args.resume_checkpoint is None:
        raise ValueError("--fork-resume-experiment requires --resume-checkpoint")
    if args.fork_resume_experiment and not str(args.resume_experiment_reason or "").strip():
        raise ValueError("--fork-resume-experiment requires --resume-experiment-reason")
    if args.resume_experiment_reason and not args.fork_resume_experiment:
        raise ValueError("--resume-experiment-reason requires --fork-resume-experiment")


def main(argv=None):
    args = _parse_cli_args(argv)
    _validate_resume_mode_args(args)
    config_path = (
        Path(args.config).resolve()
        if args.config is not None
        else default_config_path()
    )

    print(f"Chess RL trainer | config: {compact_path(config_path, 3)}")
    config = load_project_config(
        # RL's active profile comes from an explicit CLI constraint or the
        # selected startup checkpoint, never from project.active_architecture.
        architecture_id=args.architecture or "se_cnn_v9",
        config_path=config_path,
    )
    if args.architecture and config.get('model', {}).get('architecture_id') != args.architecture:
        raise ValueError(
            f"Config selects architecture {config.get('model', {}).get('architecture_id')!r}, "
            f"but --architecture requested {args.architecture!r}. Remove the conflicting "
            "model.architecture_id override or select its matching profile."
        )
    if not args.architecture:
        # A custom YAML may carry a model.architecture_id for IL. RL ignores it
        # until its startup source is selected and resolved from checkpoint data.
        config.setdefault('model', {})['architecture_id'] = 'se_cnn_v9'
    debug_cfg = config.get('debug', {}) or {}
    rl_debug_cfg = debug_cfg.get('rl', {}) or {}
    if not isinstance(rl_debug_cfg, dict):
        rl_debug_cfg = {}
    debug_enabled = bool(debug_cfg.get('enabled', False))
    profile_training_enabled = bool(
        debug_enabled and rl_debug_cfg.get('profile_training', debug_cfg.get('profile_training', False))
    )
    log_gpu_memory_enabled = bool(
        debug_enabled and rl_debug_cfg.get('log_gpu_memory', debug_cfg.get('log_gpu_memory', False))
    )

    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])
    random.seed(config['seed'])
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config['seed'])

    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    device = torch.device(config['hardware']['device'])
    if profile_training_enabled or log_gpu_memory_enabled:
        print(
            "RL debug timing: "
            f"profile_training={profile_training_enabled}, "
            f"log_gpu_memory={log_gpu_memory_enabled}"
        )

    base_dir = script_dir.parent
    models_dir = base_dir / config['paths']['models_dir']
    logs_dir = base_dir / config['paths']['logs_dir']
    rl_root = base_dir / config['paths']['rl_checkpoints_dir']
    configured_best_model_rl_path = base_dir / config['paths']['best_model_rl']
    configured_best_model_il_path = base_dir / config['paths']['best_model_il']
    rl_version = config.get('reinforcement_learning', {}).get('version', 'rl')
    fresh_il_start_recommended = bool(
        config['reinforcement_learning'].get('fresh_il_start', True)
    )

    def _il_candidates_for(architecture):
        alias = model_alias_file(
            configured_best_model_il_path, architecture, "il"
        )
        legacy = legacy_architecture_scoped_file(
            configured_best_model_il_path, architecture
        )
        if architecture == "nested_cnn_v10":
            return (
                alias,
                legacy,
                models_dir / "IL" / "nested_cnn_v10" / "v10" / "best.pt",
            )
        if architecture == "se_cnn_v9":
            return (
                alias,
                models_dir / "best_model_v9_il.pt",
                models_dir / "IL" / "v9.9b_best.pt",
            )
        return (alias,)

    if args.architecture:
        default_architecture_id = args.architecture
    else:
        default_architecture_id = next(
            (
                architecture
                for architecture in dict.fromkeys((DEFAULT_ARCHITECTURE_ID, *MODEL_REGISTRY))
                if any(path.is_file() for path in _il_candidates_for(architecture))
            ),
            DEFAULT_ARCHITECTURE_ID,
        )

    def _initial_il_checkpoint(architecture):
        candidates = _il_candidates_for(architecture)
        best = next((path for path in candidates if path.is_file()), candidates[0])
        if fresh_il_start_recommended:
            return best, f"fresh start from {architecture} best IL checkpoint"
        swa = configured_best_model_il_path.with_name("best_model_il_swa.pt")
        alias = model_alias_file(swa, architecture, "il_swa")
        legacy = legacy_architecture_scoped_file(swa, architecture)
        return select_best_il_checkpoint(best, alias if alias.is_file() else legacy)

    rl_init_checkpoint_path, reason = _initial_il_checkpoint(default_architecture_id)
    if rl_init_checkpoint_path.is_file():
        print(f"Default RL initialization: {rl_init_checkpoint_path.name} ({reason}).")

    resume_checkpoint_path = None
    if args.resume_checkpoint is not None:
        resume_checkpoint_path = Path(args.resume_checkpoint).resolve()
        if not resume_checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Explicit RL resume checkpoint does not exist: {resume_checkpoint_path}"
            )
        resolved_rl_root = rl_root.resolve()
        try:
            resume_checkpoint_path.relative_to(resolved_rl_root)
        except ValueError as exc:
            raise ValueError(
                "--resume-checkpoint must point inside the configured RL checkpoint "
                f"directory ({resolved_rl_root}); got {resume_checkpoint_path}"
            ) from exc

    fallback_rl_paths = tuple(
        path for path in models_dir.glob("best_model*rl*.pt")
        if path.is_file() and path != configured_best_model_rl_path
    )
    # Shared log and model directories also contain older runs. Only the
    # selected architecture's current run should trigger the startup menu.
    default_launch = (
        fresh_il_start_recommended
        and not args.menu
        and not args.fresh_canonical_il
        and resume_checkpoint_path is None
        and args.config is None
    )
    existing_run = False
    if default_launch:
        if not rl_init_checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Default RL training requires an IL checkpoint for {default_architecture_id}. "
                "Use --menu to select a different initialization."
            )
        run_dir, _, _ = versioned_checkpoint_paths(
            architecture_scoped_directory(rl_root, default_architecture_id),
            rl_version,
            family="RL",
        )
        run_alias = model_alias_file(
            configured_best_model_rl_path, default_architecture_id, "rl", rl_version=rl_version
        )
        existing_run = run_alias.exists() or (run_dir.exists() and any(run_dir.iterdir()))
    first_launch = default_launch and not existing_run
    if args.fresh_canonical_il or first_launch:
        forced_startup_plan = {
            "start_mode": "new",
            "new_init_mode": "default",
            "available_checkpoints": [],
        }
    elif resume_checkpoint_path is not None:
        forced_startup_plan = {
            "start_mode": "resume",
            "available_checkpoints": [resume_checkpoint_path],
            "forced_checkpoint": resume_checkpoint_path,
        }
        print(f"Explicit RL resume checkpoint: {resume_checkpoint_path}")
    else:
        forced_startup_plan = None
    startup_choice = plan_rl_startup(
        model=None,
        device=device,
        models_dir=models_dir,
        best_model_rl_path=configured_best_model_rl_path,
        rl_dir=rl_root,
        default_new_checkpoint=rl_init_checkpoint_path,
        existing_run=existing_run,
        initial_plan=forced_startup_plan,
        fallback_best_paths=fallback_rl_paths,
    )

    selected_checkpoint_path = startup_choice.get("selected_checkpoint")
    selected_checkpoint_data = None
    selected_model_spec = None
    if selected_checkpoint_path is not None:
        selected_checkpoint_path = Path(selected_checkpoint_path).resolve()
        selected_checkpoint_data = load_checkpoint_file(
            str(selected_checkpoint_path), "cpu"
        )
        selected_model_spec = resolve_model_spec(config, selected_checkpoint_data)
        selected_architecture_id = str(selected_model_spec["architecture_id"])
    else:
        selected_architecture_id = default_architecture_id

    if first_launch and selected_architecture_id != default_architecture_id:
        raise ValueError(
            f"Expected {default_architecture_id} IL weights in {selected_checkpoint_path}, "
            f"got {selected_architecture_id}."
        )
    if args.architecture and selected_architecture_id != args.architecture:
        raise ValueError(
            f"Selected checkpoint architecture {selected_architecture_id!r} does not "
            f"match explicit --architecture {args.architecture!r}. Choose a matching "
            "checkpoint or remove --architecture."
        )
    if args.fresh_canonical_il and selected_checkpoint_path is None:
        raise FileNotFoundError(
            "--fresh-canonical-il requires the selected architecture's canonical IL "
            f"checkpoint, but none was found for {selected_architecture_id}."
        )

    # RL settings are shared. Input encoding, heads and parameter shapes must
    # still be resolved from the selected checkpoint before model creation.
    config = load_project_config(
        architecture_id=selected_architecture_id,
        config_path=config_path,
    )
    config.setdefault('model', {})['architecture_id'] = selected_architecture_id
    if selected_model_spec is not None:
        config = config_for_model_spec(config, selected_model_spec)
    rl_cfg = config.get('reinforcement_learning', {}) or {}
    rl_optimizer_name = normalize_optimizer_name(
        rl_cfg.get('optimizer', 'adamw')
    )
    rl_cfg['optimizer'] = rl_optimizer_name
    if rl_optimizer_name == 'normuon':
        rl_cfg['normuon_axis'] = normalize_normuon_axis(rl_cfg.get('normuon_axis'))
    pause_after_iteration = _validate_pause_after_iteration(
        args.pause_after_iteration,
        rl_cfg.get('iterations', 0),
    )

    _validate_promotion_confirmation_setup(rl_cfg, config)

    try:
        syzygy_bootstrap = ensure_syzygy_tables(config, chess_dir=script_dir.parent, logger=print)
        syzygy_status = describe_syzygy_status(config, chess_dir=script_dir.parent)
        syzygy_paths = syzygy_status.get('paths', [])
        syzygy_file_count = int(syzygy_status.get('wdl_files', 0))
        syzygy_dtz_file_count = int(syzygy_status.get('dtz_files', 0))
        if syzygy_bootstrap.get('enabled', False):
            if int(syzygy_bootstrap.get('downloaded_files', 0)) > 0:
                size_mb = float(syzygy_bootstrap.get('downloaded_bytes', 0)) / 1024 / 1024
                print(
                    f"Syzygy auto-download complete: {int(syzygy_bootstrap.get('downloaded_files', 0))} files, "
                    f"{size_mb:.1f} MB -> {syzygy_bootstrap.get('destination')}"
                )
            elif syzygy_file_count > 0:
                print(
                    f"Syzygy ready: {syzygy_file_count} WDL, {syzygy_dtz_file_count} DTZ "
                    f"file(s) in {', '.join(str(p) for p in syzygy_paths)}"
                )
                if syzygy_dtz_file_count <= 0:
                    print(
                        "Syzygy DTZ unavailable: decisive positions with a non-zero "
                        "50-move clock safely fall back to NN/MCTS."
                    )
            else:
                print("Syzygy enabled, but no local WDL files found yet.")
    except Exception as exc:
        print(f"Syzygy auto-download skipped: {exc}")

    if rl_cfg.get('replay_reanalyse_strategy', 'legacy') not in {'legacy', 'measured'}:
        raise ValueError('reanalyse_strategy must be legacy or measured')
    time_share = float(rl_cfg.get('replay_reanalyse_max_selfplay_time_fraction', 0.0))
    if not 0.0 <= time_share <= 1.0:
        raise ValueError('reanalyse_max_selfplay_time_fraction must be between 0 and 1')
    replay_multiplier = rl_cfg.get('replay_buffer_multiplier', 0)
    replay_sampling_strategy = str(rl_cfg.get('replay_sampling_strategy', 'game_balanced'))
    if replay_sampling_strategy not in {'game_balanced', 'experimental'}:
        raise ValueError(f'Unsupported replay sampling strategy: {replay_sampling_strategy!r}')
    experimental_replay = replay_sampling_strategy == 'experimental'
    configured_draw_ratio = rl_cfg.get('train_replay_ratio')
    if experimental_replay:
        if float(rl_cfg.get('policy_surprise_weight', 0.0)) > 0.0:
            raise ValueError('Experimental correction replay requires policy_surprise_weight=0')
        if configured_draw_ratio is None:
            configured_draw_ratio = 9.6
    train_draw_ratio = None if configured_draw_ratio is None else float(configured_draw_ratio)
    if train_draw_ratio is not None and (not math.isfinite(train_draw_ratio) or train_draw_ratio <= 0):
        raise ValueError('train_replay_ratio must be finite and positive')
    try:
        replay_multiplier = float(replay_multiplier)
    except Exception:
        replay_multiplier = 0
    if replay_multiplier and replay_multiplier > 0:
        games_per_iter = rl_cfg.get('games_per_iteration', 0)
        try:
            games_per_iter = int(games_per_iter)
        except Exception:
            games_per_iter = 0
        batch_size = rl_cfg.get('batch_size', 1024)
        try:
            batch_size = int(batch_size)
        except Exception:
            batch_size = 1024
        replay_capacity_round_to = max(1, int(rl_cfg.get('replay_buffer_capacity_round_to', 256)))
        replay_cap_min_positions = max(1, int(rl_cfg.get('replay_cap_min_positions', 16)))
        replay_buffer_min_size = int(
            rl_cfg.get(
                'replay_buffer_min_size',
                max(batch_size * 4, games_per_iter * replay_cap_min_positions),
            )
        )
        replay_buffer_min_size = max(1, replay_buffer_min_size)

        bootstrap_positions = rl_cfg.get('replay_buffer_bootstrap_positions_per_iteration', 'auto')
        if isinstance(bootstrap_positions, str) and bootstrap_positions.strip().lower() == 'auto':
            bootstrap_positions = max(batch_size, games_per_iter * replay_cap_min_positions)
        else:
            try:
                bootstrap_positions = int(bootstrap_positions)
            except Exception:
                bootstrap_positions = max(batch_size, games_per_iter * replay_cap_min_positions)
        bootstrap_positions = max(1, int(bootstrap_positions))
        computed_size = _round_replay_capacity(
            max(replay_buffer_min_size, bootstrap_positions * replay_multiplier),
            replay_capacity_round_to,
        )
        rl_cfg['replay_buffer_bootstrap_positions_per_iteration_resolved'] = int(bootstrap_positions)
        rl_cfg['replay_buffer_size'] = computed_size
    else:
        raise ValueError("replay_buffer_multiplier must be > 0 (replay_buffer_size is no longer used).")

    # Self-play save frequency (multiplier of games_per_iteration)
    save_mult = rl_cfg.get('self_play_save_every_games', 0)
    try:
        save_mult = float(save_mult)
    except Exception:
        save_mult = 0
    if save_mult and save_mult > 0:
        games_per_iter = rl_cfg.get('games_per_iteration', 0)
        try:
            games_per_iter = int(games_per_iter)
        except Exception:
            games_per_iter = 0
        save_every = max(1, int(round(games_per_iter * save_mult)))
        rl_cfg['self_play_save_every_games_resolved'] = save_every
    else:
        rl_cfg['self_play_save_every_games_resolved'] = 0

    architecture_id = selected_architecture_id
    model_version = config.get('model', {}).get('version', 'v?.?')
    model_architecture = build_model_architecture_metadata(config)

    rl_dir = architecture_scoped_directory(rl_root, architecture_id)
    best_model_rl_path = model_alias_file(
        configured_best_model_rl_path,
        architecture_id,
        "rl",
        rl_version=rl_version,
    )
    legacy_best_model_rl_path = legacy_architecture_scoped_file(
        configured_best_model_rl_path, architecture_id
    )
    if resume_checkpoint_path is not None:
        try:
            resume_checkpoint_path.relative_to(rl_dir.resolve())
        except ValueError as exc:
            raise ValueError(
                "--resume-checkpoint must point inside the selected architecture's "
                f"RL checkpoint directory ({rl_dir.resolve()}); got {resume_checkpoint_path}"
            ) from exc

    if args.fresh_canonical_il:
        collisions = [
            path for path in (logs_dir, rl_dir, best_model_rl_path)
            if path.exists()
        ]
        if collisions:
            rendered = ", ".join(str(path) for path in collisions)
            raise FileExistsError(
                "Controlled fresh RL run refuses to reuse an existing output "
                f"target: {rendered}. Choose a new experiment identity/path."
            )

    if (
        startup_choice.get("start_mode") == "new"
        and startup_choice.get("new_init_mode", "default") == "default"
        and selected_checkpoint_path is None
    ):
        raise FileNotFoundError(
            f"A fresh {architecture_id} RL run requires its own IL checkpoint. "
            "Train IL first or choose SCRATCH explicitly."
        )

    models_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)
    rl_dir.mkdir(parents=True, exist_ok=True)

    use_bfloat16 = config['hardware'].get('use_bfloat16', False)
    use_amp = config['hardware'].get('use_amp', True)
    if use_bfloat16 and torch.cuda.is_available():
        if not torch.cuda.is_bf16_supported():
            print("Warning: bfloat16 not supported")
            use_bfloat16 = False

    if architecture_id != default_architecture_id:
        rl_init_checkpoint_path, _ = _initial_il_checkpoint(architecture_id)
    print(f"RL model: {architecture_id} ({model_version})")
    versioned_rl_tag = str(rl_version or "rl")
    if not versioned_rl_tag.lower().startswith("rl"):
        versioned_rl_tag = f"RL{versioned_rl_tag}"
    versioned_rl_dir, version_best_model_path, latest_checkpoint_path = (
        versioned_checkpoint_paths(rl_dir, versioned_rl_tag, family="RL")
    )
    versioned_rl_dir.mkdir(parents=True, exist_ok=True)
    total_iterations = int(config['reinforcement_learning']['iterations'])
    startup_choice["selected_checkpoint"] = selected_checkpoint_path
    startup_choice["selected_checkpoint_data"] = selected_checkpoint_data
    startup_choice["selected_entry"] = startup_choice.get("selected_entry") or {}
    startup_source = (
        str(selected_checkpoint_path)
        if selected_checkpoint_path is not None
        else f"scratch profile ({architecture_id})"
    )
    print(f"RL model profile: {architecture_id} (startup source: {startup_source}).")

    # Build/load once in the parent before Windows spawn starts the persistent
    # workers. Children then only map the source-hashed cached DLL.
    native_mcts = get_native_mcts()
    print(
        f"Native MCTS: {native_mcts.backend_name}, "
        "persistent full-tree traversal + backup (cached)."
    )

    # Windows spawn imports Python and torch in every worker. Launch the stable
    # persistent topology after the quick startup choice so process imports can
    # overlap model construction and checkpoint preparation.
    rl_cfg = config['reinforcement_learning']
    early_plan = _resolve_selfplay_worker_plan(config, int(rl_cfg['games_per_iteration']))
    if bool(rl_cfg.get('persistent_self_play_workers', True)):
        if early_plan['central_inference']:
            early_temp_dir = Path(tempfile.gettempdir()) / "chess_selfplay_mcts"
            early_temp_dir.mkdir(exist_ok=True)
            get_or_create_selfplay_pool(
                config,
                early_plan['worker_specs'],
                early_plan['device_type'],
                early_temp_dir,
            )
            print(f"Initializing model and {len(early_plan['worker_specs'])} self-play workers...")

    config['model'] = {**config.get('model', {}), 'print_summary': False}
    model = create_model(config, model_spec=selected_model_spec).to(device)
    model = model.to(memory_format=torch.channels_last)
    if (
        is_muon_optimizer(rl_optimizer_name)
        and getattr(model, 'architecture_id', None) != 'nested_cnn_v10'
    ):
        raise ValueError(
            "RL Muon is currently supported only for the nested_cnn_v10 architecture."
        )

    resolve_rl_hyperparameters(
        config=config,
        model=model,
        device=device,
        base_dir=base_dir,
    )

    startup_plan = plan_rl_startup(
        model=model,
        device=device,
        models_dir=models_dir,
        best_model_rl_path=best_model_rl_path,
        rl_dir=rl_dir,
        default_new_checkpoint=rl_init_checkpoint_path,
        initial_plan=startup_choice,
        fallback_best_paths=(legacy_best_model_rl_path,),
    )
    startup_choice.pop("selected_checkpoint_data", None)
    selected_checkpoint_data = None

    if startup_plan.get("start_mode") == "resume":
        selected_resume_entry = startup_plan.get("selected_entry") or {}
        saved_rl_version = _saved_rl_run_version(
            selected_resume_entry.get("_checkpoint"), base_dir
        )
        if architecture_id == "nested_cnn_v10" and not saved_rl_version:
            raise ValueError(
                "Cannot identify the RL run version saved with this V10 resume "
                "checkpoint. Its best alias cannot be safely named; start a new "
                "run or restore the checkpoint's run manifest."
            )
        if saved_rl_version:
            config.setdefault("reinforcement_learning", {})["version"] = saved_rl_version
            versioned_rl_tag = str(saved_rl_version)
            if not versioned_rl_tag.lower().startswith("rl"):
                versioned_rl_tag = f"RL{versioned_rl_tag}"
            versioned_rl_dir, version_best_model_path, latest_checkpoint_path = (
                versioned_checkpoint_paths(rl_dir, versioned_rl_tag, family="RL")
            )
            versioned_rl_dir.mkdir(parents=True, exist_ok=True)
            best_model_rl_path = model_alias_file(
                configured_best_model_rl_path,
                architecture_id,
                "rl",
                rl_version=saved_rl_version,
            )
            print(
                f"RL resume alias uses saved run version {saved_rl_version}: "
                f"{best_model_rl_path.name}"
            )

    # Initialize logger after startup selection.
    logger = TrainingLogger(
        logs_dir,
        experiment_name=build_rl_experiment_name(config),
        mode="rl",
        config_snapshot={
            "project": config.get("project", {}),
            "model": config.get("model", {}),
            "reinforcement_learning": config.get("reinforcement_learning", {}),
            "central_inference": config.get("central_inference", {}),
        },
        verbose=False,
    )
    global _LAST_RUN_LOG_CSV, _LAST_RUN_LOG_PNG
    _LAST_RUN_LOG_CSV = logger.csv_path
    _LAST_RUN_LOG_PNG = logger.plot_path

    elo_coordinator = RLEloCoordinator(
        model=model,
        config=config,
        device=device,
        logger=logger,
        checkpoint_targets=[best_model_rl_path, version_best_model_path],
    )
    optimizer = _build_rl_optimizer(
        model, config['reinforcement_learning'], fused=bool(torch.cuda.is_available()),
    )
    axis = f" ({optimizer.normuon_axis})" if rl_optimizer_name == 'normuon' else ""
    print(f"RL optimizer: {rl_optimizer_name.upper()}{axis}")

    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)

    controlled_new_init = bool(
        startup_plan.get("start_mode") == "new"
        and startup_plan.get("new_init_mode", "default") == "default"
        and (
            args.fresh_canonical_il
            or fresh_il_start_recommended
        )
    )
    # Reuse the validated CPU checkpoint for runtime metadata after restoring
    # model and optimizer state, avoiding a second disk load.
    resume_runtime_payload = (
        (startup_plan.get("selected_entry") or {}).get("_checkpoint")
        if startup_plan.get("start_mode") == "resume"
        else None
    )
    startup_state = apply_rl_startup_plan(
        startup_plan=startup_plan,
        model=model,
        optimizer=optimizer,
        scaler=scaler,
        device=device,
        default_new_checkpoint=rl_init_checkpoint_path,
        require_compatible_new_init=controlled_new_init,
    )
    _enforce_uniform_rl_optimizer_contract(
        optimizer,
        config['reinforcement_learning'],
    )
    start_mode = startup_state.get("start_mode", "new")
    selected_checkpoint_label = startup_state.get("selected_checkpoint_label")
    start_iteration = int(startup_state.get("start_iteration", 0) or 0)
    if pause_after_iteration is not None and pause_after_iteration <= start_iteration:
        raise ValueError(
            "--pause-after-iteration must be after the checkpoint's completed "
            f"iteration ({start_iteration}); omit it to resume normally."
        )
    resumed_best_win_rate = float(startup_state.get("best_win_rate", 0.0) or 0.0)
    selected_compatibility_ratio = startup_state.get("selected_compatibility_ratio")
    transfer_match_ratio = startup_state.get("transfer_match_ratio")
    new_init_mode = startup_state.get("new_init_mode", startup_plan.get("new_init_mode", "default"))
    selected_checkpoint_path = startup_state.get("selected_checkpoint")
    if fresh_il_start_recommended and not controlled_new_init:
        print(
            "The recommended fresh canonical-IL start was explicitly "
            f"overridden by menu choice ({start_mode}/{new_init_mode})."
        )
    if start_mode == "resume" and selected_checkpoint_path is not None:
        if not isinstance(resume_runtime_payload, dict):
            resume_runtime_payload = load_checkpoint_file(
                selected_checkpoint_path,
                torch.device("cpu"),
            ) or {}
        for field in ("model_state_dict", "optimizer_state_dict", "scaler_state_dict"):
            resume_runtime_payload.pop(field, None)
        elo_coordinator.load_state_dict(
            resume_runtime_payload.get("elo_coordinator_state")
        )
        resume_history_csv = _resolve_resume_history_csv(
            resume_runtime_payload,
            checkpoint_path=selected_checkpoint_path,
            base_dir=base_dir,
            logs_dir=logs_dir,
            experiment_name=build_rl_experiment_name(config),
            completed_iteration=start_iteration,
            exclude_path=logger.csv_path,
        )
        history_imported = bool(
            resume_history_csv is not None
            and logger.import_rl_history_from_csv(
                resume_history_csv,
                start_iteration,
            )
        )
        if history_imported:
            print(
                "Resume plots: copied iterations "
                f"1-{start_iteration} from {resume_history_csv.name}; "
                f"red boundary before iteration {start_iteration + 1}."
            )
        else:
            logger.add_resume_marker(start_iteration)
            print(
                "Resume plots: prior CSV was not found; continuing with a "
                f"boundary before iteration {start_iteration + 1}."
            )
    else:
        resume_runtime_payload = {}
    if start_mode == "new":
        if new_init_mode == "scratch":
            source_label = "random weights"
        elif new_init_mode == "select" and selected_checkpoint_label:
            source_label = Path(selected_checkpoint_label).name
        elif rl_init_checkpoint_path.exists():
            source_label = f"{rl_init_checkpoint_path.name} (init)"
        else:
            source_label = "new (scratch)"
    else:
        source_label = "selected checkpoint"
        if selected_checkpoint_label:
            source_label = Path(selected_checkpoint_label).name

    elo_seed_checkpoint_path = None
    if start_mode == "new":
        if new_init_mode == "select" and selected_checkpoint_path is not None:
            elo_seed_checkpoint_path = selected_checkpoint_path
        elif new_init_mode == "default":
            elo_seed_checkpoint_path = rl_init_checkpoint_path
    elif start_mode in {"resume", "transfer"} and selected_checkpoint_path is not None:
        elo_seed_checkpoint_path = selected_checkpoint_path
    manifest_checkpoint_path = (
        selected_checkpoint_path
        if selected_checkpoint_path is not None
        else rl_init_checkpoint_path
        if start_mode == 'new' and new_init_mode == 'default'
        else None
    )
    manifest_path = _write_rl_run_manifest(
        logger,
        config,
        manifest_checkpoint_path,
        base_dir,
    )
    print(f"RL run manifest: {manifest_path}")
    saved_candidate_archive_identity = (
        resume_runtime_payload.get('mcts_candidate_archive_run_identity')
        if start_mode == 'resume' else None
    )
    resume_experiment_fork = None
    if args.fork_resume_experiment:
        if not isinstance(saved_candidate_archive_identity, dict):
            raise RuntimeError(
                "--fork-resume-experiment requires a checkpoint with a saved "
                "candidate archive identity so the parent run can be recorded."
            )
        (
            candidate_archive_identity,
            resume_experiment_fork,
        ) = _fork_candidate_archive_identity(
            manifest_path,
            parent_identity=saved_candidate_archive_identity,
            reason=args.resume_experiment_reason,
            completed_iteration=start_iteration,
        )
        print(
            "RL resume experiment fork: new candidate archive begins at "
            f"iteration {start_iteration + 1}; parent lineage: "
            f"{resume_experiment_fork['path']}"
        )
    elif (
        start_mode == 'resume'
        and isinstance(saved_candidate_archive_identity, dict)
        and not args.allow_resume_source_amendment
    ):
        current_candidate_identity = _immutable_candidate_archive_identity(manifest_path)
        forkable_changes = _resume_archive_forkable_changes(
            saved_candidate_archive_identity,
            current_candidate_identity,
        )
        if forkable_changes:
            changed_identity = ', '.join(forkable_changes)
            fork_reason = (
                "Continued the saved learner, optimizer, scheduler and replay from "
                f"iteration {start_iteration} with updated {changed_identity}; "
                "candidate archive restarted so evidence from distinct run identities "
                "is not combined."
            )
            (
                candidate_archive_identity,
                resume_experiment_fork,
            ) = _fork_candidate_archive_identity(
                manifest_path,
                parent_identity=saved_candidate_archive_identity,
                reason=fork_reason,
                completed_iteration=start_iteration,
            )
            print(
                "RL state preserved; new experiment identity created for updated "
                f"{changed_identity}. Candidate archive resumes at iteration "
                f"{start_iteration + 1}; parent lineage: "
                f"{resume_experiment_fork['path']}"
            )
        else:
            candidate_archive_identity = _restore_candidate_archive_identity(
                manifest_path,
                saved_identity=saved_candidate_archive_identity,
                allow_source_amendment=False,
            )
    else:
        candidate_archive_identity = _restore_candidate_archive_identity(
            manifest_path,
            saved_identity=saved_candidate_archive_identity,
            allow_source_amendment=bool(args.allow_resume_source_amendment),
            source_amendment_reason=args.resume_source_amendment_reason,
        )
    archive_key = _json_sha256(candidate_archive_identity)[:12]
    archive_manifest_path = Path(
        str(candidate_archive_identity['run_manifest_path'])
    )
    archive_run_stem = archive_manifest_path.stem
    if archive_run_stem.endswith('_manifest'):
        archive_run_stem = archive_run_stem[:-len('_manifest')]
    candidate_archive_dir = (
        archive_manifest_path.parent
        / f"{archive_run_stem}_candidate_archive_{archive_key}"
    )
    candidate_archive = MctsCandidateArchive(
        candidate_archive_dir,
        top_k=3,
        run_identity=candidate_archive_identity,
    )
    manifest_runtime_values = {
        'mcts_candidate_archive_directory': str(candidate_archive.directory),
        'mcts_candidate_archive_retention_limit': 3,
        'resume_source_amendment_path': (
            str(Path(manifest_path).with_name(
                f"{Path(manifest_path).stem}_source_amendments.jsonl"
            ))
            if args.allow_resume_source_amendment
            else None
        ),
    }
    if resume_experiment_fork is not None:
        manifest_runtime_values['resume_experiment_fork'] = resume_experiment_fork
    manifest_runtime_written = _update_rl_run_manifest_runtime(
        logger,
        **manifest_runtime_values,
    )
    if resume_experiment_fork is not None and not manifest_runtime_written:
        raise RuntimeError(
            "Resume experiment lineage sidecar was written, but its reference "
            "could not be recorded in the current run manifest."
        )
    if elo_seed_checkpoint_path is not None:
        _seed_rl_plot_elo_from_checkpoint(
            logger,
            elo_seed_checkpoint_path,
            base_dir=models_dir,
            elo_config=config.get("elo_estimation", {}),
        )

    if start_mode == "new":
        run_context = "startup: new RL training"
        if new_init_mode == "select" and selected_checkpoint_label:
            ratio = transfer_match_ratio
            if ratio is None:
                ratio = selected_compatibility_ratio
            if ratio is None:
                run_context = f"{run_context} | init={selected_checkpoint_label}"
            else:
                run_context = (
                    f"{run_context} | init={selected_checkpoint_label} | "
                    f"compatibility {ratio * 100:.2f}%"
                )
    elif start_mode == "resume":
        run_context = (
            f"startup: resumed model/optimizer state, next iteration {start_iteration + 1}, "
            f"best score_rate={resumed_best_win_rate:.2%}"
        )
    else:
        ratio = transfer_match_ratio
        if ratio is None:
            ratio = selected_compatibility_ratio
        if ratio is None:
            run_context = "startup: transferred matching weights, compatibility n/a"
        else:
            run_context = f"startup: transferred matching weights, compatibility {ratio * 100:.2f}%"
    if selected_checkpoint_label and start_mode in {"resume", "transfer"}:
        run_context = f"{run_context} | source={selected_checkpoint_label}"
    logger.set_run_context(run_context)
    best_win_rate_so_far = resumed_best_win_rate

    # Disable repeated model summary prints.
    config['model'] = {**config.get('model', {}), 'print_summary': False}
    best_model = create_model(config).to(device)
    best_model = best_model.to(memory_format=torch.channels_last)
    best_model.load_state_dict(model.state_dict())
    restored_best = False
    saved_champion_state = resume_runtime_payload.pop('best_model_state_dict', None)
    if saved_champion_state is not None:
        restored_best = _load_model_snapshot(best_model, saved_champion_state)
        if not restored_best:
            raise RuntimeError('Invalid champion state in the RL resume checkpoint')
    del saved_champion_state
    selected_is_version_latest = bool(
        selected_checkpoint_path is not None
        and Path(selected_checkpoint_path).resolve() == latest_checkpoint_path.resolve()
    )
    if start_mode == 'resume' and selected_is_version_latest and not restored_best:
        with contextlib.suppress(Exception):
            payload = load_checkpoint_file(str(version_best_model_path), torch.device('cpu'))
            restored_best = _load_model_snapshot(
                best_model,
                payload.get('model_state_dict') if isinstance(payload, dict) else None,
            )
            del payload
    if start_mode == 'resume' and not restored_best:
        print('Legacy RL checkpoint has no recoverable champion. The resumed learner seeds the initial comparison.')
    # The frozen champion also generates replay during confirmed MCTS regressions.
    # Redundant legacy model snapshots in old runtime checkpoints are ignored.
    best_model.eval()
    best_model.requires_grad_(False)
    initial_learner_matches_best = _models_have_identical_state(model, best_model)
    best_iteration = int(
        resume_runtime_payload.get(
            'best_iteration',
            start_iteration,
        ) or 0
    )
    champion_state = _snapshot_model_state_cpu(best_model, config=config)
    recent_evaluation_champions = list(
        resume_runtime_payload.get('recent_evaluation_champions')
        or resume_runtime_payload.get('recent_selfplay_champions')
        or []
    )[-2:]
    anchor_model = None
    anchor_model_available = False
    anchor_state = resume_runtime_payload.pop('il_anchor_state_dict', None)
    anchor_required_for_promotion = bool(rl_cfg.get('promotion_require_anchor_non_regression', False))
    if bool(rl_cfg.get('anchor_eval_enabled', False)) or anchor_required_for_promotion:
        try:
            anchor_model = create_model(config).to(device)
            anchor_model = anchor_model.to(memory_format=torch.channels_last)
            if not _load_model_snapshot(anchor_model, anchor_state):
                checkpoint = load_checkpoint_file(str(rl_init_checkpoint_path), 'cpu')
                model_state = checkpoint.get('model_state_dict') if isinstance(checkpoint, dict) else None
                if not isinstance(model_state, dict):
                    raise KeyError('missing IL anchor model_state_dict')
                normalized_state = normalize_state_dict_keys(
                    model_state, target_keys=set(anchor_model.state_dict().keys())
                )
                incompatible = anchor_model.load_state_dict(normalized_state, strict=False)
                invalid_missing = [
                    key for key in incompatible.missing_keys if not key.startswith('search_q_fc.')
                ]
                if invalid_missing or incompatible.unexpected_keys:
                    raise RuntimeError(
                        'IL anchor checkpoint is not architecture-compatible: '
                        f'missing={invalid_missing}, unexpected={list(incompatible.unexpected_keys)}'
                    )
                del checkpoint, model_state, normalized_state
            anchor_model.eval()
            anchor_model.requires_grad_(False)
            anchor_state = _snapshot_model_state_cpu(anchor_model, config=config)
            anchor_model_available = True
        except Exception as exc:
            anchor_model = None
            if anchor_required_for_promotion or anchor_state is not None:
                raise RuntimeError('Could not restore the frozen IL anchor') from exc
            print(f"Anchor eval disabled: failed to load IL best ({exc})")
    best_differs_from_anchor = bool(
        anchor_model_available
        and anchor_model is not None
        and not _models_have_identical_state(best_model, anchor_model)
    )
    training_model = model
    training_compile_enabled = bool(
        device.type == 'cuda'
        and config.get('hardware', {}).get('use_compile', False)
        and hasattr(torch, 'compile')
    )
    if training_compile_enabled:
        try:
            prepare_windows_msvc_environment()
            configure_torch_compile_cache(torch, device, "rl_learner")
            # Only the learner forward/backward is compiled. Self-play,
            # evaluation and checkpoints keep using the original module, which
            # shares these exact parameters and preserves clean state_dict keys.
            training_model = torch.compile(model, mode='default', dynamic=True)
            print(
                "RL learner: torch.compile enabled "
                "(first non-diagnostic training batch compiles lazily)."
            )
        except Exception as exc:
            training_model = model
            training_compile_enabled = False
            print(f"RL learner: torch.compile unavailable, using eager mode ({exc}).")
    rl_cfg = config['reinforcement_learning']
    prior_confirmation_state = resume_runtime_payload.get(
        'promotion_confirmation_state'
    )
    prior_confirmation_state = (
        dict(prior_confirmation_state)
        if isinstance(prior_confirmation_state, dict)
        else {}
    )
    try:
        promotion_confirmation_attempt_count = (
            _restore_promotion_confirmation_attempt_count(resume_runtime_payload)
        )
    except (TypeError, ValueError) as exc:
        raise RuntimeError(
            'RL startup aborted before self-play: saved promotion confirmation '
            'attempt count is invalid.'
        ) from exc
    confirmation_suite_offset = int(
        rl_cfg.get('promotion_confirmation_suite_offset', 0) or 0
    )
    confirmation_mode = str(rl_cfg.get('promotion_confirmation_mode', 'legacy_192'))
    paired_promotion = rl_cfg.get('promotion_protocol', 'legacy_funnel') == 'paired_sprt'
    arena_max_games = int(rl_cfg.get('arena_max_games', 256))
    arena_batch_games = int(rl_cfg.get('arena_batch_games', 32))
    arena_simulations = int(rl_cfg.get('arena_simulations', 192))
    confirmation_suites_per_attempt = (
        2 if confirmation_mode == 'independent_384' else 1
    )
    if not paired_promotion:
        _validate_promotion_confirmation_resume_record(
            promotion_confirmation_attempt_count,
            prior_confirmation_state,
            mode=confirmation_mode,
            suite_offset=confirmation_suite_offset,
            is_resume=(start_mode == 'resume'),
        )
    confirmation_reserved_indices = tuple(
        int(index)
        for index in (rl_cfg.get('promotion_confirmation_reserved_suite_indices') or ())
    )
    if paired_promotion:
        confirmation_ledger_status = promotion_holdout_root_status(
            reserved_indices=confirmation_reserved_indices,
            preferred_start_index=confirmation_suite_offset,
            paired_config=config,
        )
        confirmation_remaining = int(confirmation_ledger_status['remaining_roots'])
        required_capacity = arena_max_games // 2
        holdout_capacity = int(confirmation_ledger_status['root_capacity'])
        holdout_unit = 'unique roots'
    else:
        confirmation_ledger_status = promotion_holdout_ledger_status(
            reserved_indices=confirmation_reserved_indices,
            preferred_start_index=confirmation_suite_offset,
        )
        confirmation_remaining = int(confirmation_ledger_status['remaining'])
        required_capacity = confirmation_suites_per_attempt
        holdout_capacity = int(confirmation_ledger_status['capacity'])
        holdout_unit = 'suites'
    if confirmation_remaining < required_capacity and not paired_promotion:
        raise RuntimeError(
            'RL startup aborted before self-play: promotion confirmation holdout '
            f'has {confirmation_remaining} unused {holdout_unit}, but '
            f'promotion needs {required_capacity}; '
            f'capacity={holdout_capacity}, '
            f'historically_consumed={confirmation_ledger_status.get("historical_suite_count", "unknown")}, '
            f'ledger={confirmation_ledger_status.get("ledger_path", "unknown")}.'
        )
    print(
        'Promotion confirmation holdout ledger: '
        f'{confirmation_remaining}/{holdout_capacity} {holdout_unit} remain '
        f'(selection starts at suite {confirmation_suite_offset}; '
        f'configured promotion cap is {required_capacity} per attempt; '
        f'legacy checkpoint counter={promotion_confirmation_attempt_count} is telemetry only).'
    )
    if paired_promotion and confirmation_remaining < required_capacity:
        if confirmation_remaining >= 2:
            print(
                'Paired promotion arena will use the remaining '
                f'{confirmation_remaining} unique roots for its final shorter attempt.'
            )
        else:
            print(
                'Paired promotion holdout has fewer than two independent roots; '
                'training continues and promotion attempts will be marked unavailable.'
            )
    if confirmation_ledger_status.get('unverified_lineage'):
        print(
            'Promotion confirmation holdout lineage warning: '
            f'{len(confirmation_ledger_status["unverified_lineage"])} suite IDs have '
            'references without structured game-consumption proof; those references '
            'were not counted as consumed. Review the listed artifact paths before relying '
            'on this remaining-capacity estimate.'
        )
    last_promotion_confirmation_state = prior_confirmation_state
    # Best files are updated only when evaluation confirms model improvement.
    replay_fp16 = config['reinforcement_learning'].get('replay_fp16', False)
    store_hard_positions = (
        float(rl_cfg.get('self_play_hard_start_fraction', 0.0) or 0.0) > 0.0
        or bool(rl_cfg.get('replay_reanalyse_enabled', True))
    )
    replay_max_policy_targets = _resolve_replay_max_policy_targets(config)
    compact_board_codec = str(
        getattr(model, 'input_encoder_id', None)
        or config.get('model', {}).get('input_encoder_id', 'planes_history_v1')
    )
    repetition_plane_mode = _resolve_repetition_plane_mode(
        model_spec=getattr(model, 'model_spec', None),
        model_config=config.get('model', {}),
    )
    replay_buffer = ReplayBuffer(
        config['reinforcement_learning']['replay_buffer_size'],
        max_policy_targets=replay_max_policy_targets,
        use_fp16=replay_fp16,
        compact_boards=True,
        compact_board_codec=compact_board_codec,
        store_hard_positions=store_hard_positions,
        repetition_plane_mode=repetition_plane_mode,
    )
    holdout_replay_buffer = ReplayBuffer(
        _RL_HOLDOUT_MAX_POSITIONS,
        max_policy_targets=replay_max_policy_targets,
        use_fp16=replay_fp16,
        compact_boards=True,
        compact_board_codec=compact_board_codec,
        store_hard_positions=False,
        repetition_plane_mode=repetition_plane_mode,
    )
    champion_replay_fraction = max(
        0.0,
        min(0.40, float(rl_cfg.get('replay_champion_fraction', 0.15) or 0.0)),
    )
    champion_replay_buffer = ReplayBuffer(
        max(1, int(round(replay_buffer.max_size * champion_replay_fraction))),
        max_policy_targets=replay_max_policy_targets,
        use_fp16=replay_fp16,
        compact_boards=True,
        compact_board_codec=compact_board_codec,
        store_hard_positions=False,
        repetition_plane_mode=repetition_plane_mode,
    )
    configured_search_control_capacity = max(
        1, int(rl_cfg.get('search_control_archive_capacity', 800))
    )
    planned_regret_starts = int(round(
        int(rl_cfg.get('games_per_iteration', 0) or 0)
        * max(0.0, min(1.0, float(
            rl_cfg.get('self_play_hard_start_fraction', 0.0) or 0.0
        )))
    ))
    derived_search_control_capacity = max(
        configured_search_control_capacity,
        4 * planned_regret_starts,
    )
    effective_search_control_capacity = max(
        derived_search_control_capacity,
        int(rl_cfg.get(
            'search_control_effective_archive_capacity',
            derived_search_control_capacity,
        )),
    )
    search_control_archive = RegretOpeningArchive(
        capacity=effective_search_control_capacity,
        rank_alpha=float(rl_cfg.get('search_control_rank_alpha', 0.50)),
        ema_alpha=float(rl_cfg.get('search_control_ema_alpha', 0.50)),
    )
    replay_sidecar_filename = (
        resume_runtime_payload.get("replay_state_file")
        if start_mode == "resume"
        else None
    )
    previous_replay_sidecar_filename = (
        resume_runtime_payload.get("replay_state_previous_file")
        if start_mode == "resume"
        else None
    )
    replay_resume_restored = False
    if start_mode == "resume" and selected_checkpoint_path is not None:
        replay_resume_restored, replay_resume_detail = _restore_rl_replay_sidecar(
            resume_runtime_payload,
            selected_checkpoint_path,
            expected_completed_iteration=start_iteration,
            replay_buffer=replay_buffer,
            champion_replay_buffer=champion_replay_buffer,
            search_control_archive=search_control_archive,
        )
        if replay_resume_restored:
            if replay_buffer.current_iteration < start_iteration:
                print(
                    f"WARNING: legacy replay ends at iteration {replay_buffer.current_iteration}, "
                    f"learner at {start_iteration}. Intervening self-play is absent from replay."
                )
            print(
                "Replay resume restored: "
                f"rolling={replay_buffer.size}/{replay_buffer.max_size}, "
                f"champion={champion_replay_buffer.size}/"
                f"{champion_replay_buffer.max_size}, "
                f"search-control={len(search_control_archive)}/"
                f"{search_control_archive.capacity} "
                f"({search_control_archive.last_restore_status})."
            )
        else:
            if args.require_resume_sidecars:
                raise RuntimeError(
                    "Strict RL resume aborted before self-play because replay sidecars "
                    f"could not be restored: {replay_resume_detail}"
                )
            print(
                "Replay resume unavailable; buffers will rebuild from new self-play "
                f"({replay_resume_detail})."
            )
        if selected_checkpoint_path.resolve().parent != latest_checkpoint_path.resolve().parent:
            # Replay has already been restored from the old namespace. The next
            # checkpoint must not point at its old sidecar basename, since
            # sidecars are siblings of latest.pt.
            replay_sidecar_filename = None
            previous_replay_sidecar_filename = None
    replay_capacity_round_to = max(1, int(rl_cfg.get('replay_buffer_capacity_round_to', 256)))
    replay_buffer_min_size = max(1, int(rl_cfg.get('replay_buffer_min_size', replay_buffer.max_size)))
    replay_buffer_ema_alpha = max(
        0.0,
        min(1.0, float(rl_cfg.get('replay_buffer_ema_alpha', 0.25))),
    )
    replay_positions_ema = resume_runtime_payload.get("replay_positions_ema")
    if replay_positions_ema is not None:
        replay_positions_ema = float(replay_positions_ema)

    # LR schedule (same shape as IL, but stepped per RL iteration)
    use_lr_schedule = config['reinforcement_learning'].get('use_lr_schedule', False)
    lr_base = float(config['reinforcement_learning']['learning_rate'])
    warmup_pct = float(config['reinforcement_learning'].get('warmup_pct', 0.05))
    min_lr_ratio = float(config['reinforcement_learning'].get('min_lr_ratio', 0.25))
    warmup_pct = max(0.0, min(1.0, warmup_pct))
    min_lr_ratio = max(0.0, min(1.0, min_lr_ratio))
    warmup_iters = _resolve_rl_warmup_iterations(total_iterations, warmup_pct)
    def _compute_lr(iter_idx, *, value_warmup):
        return _compute_rl_learning_rate(
            iter_idx,
            use_schedule=use_lr_schedule,
            lr_base=lr_base,
            warmup_iters=warmup_iters,
            min_lr_ratio=min_lr_ratio,
            total_iterations=total_iterations,
            value_warmup_min_lr_ratio=(
                float(rl_cfg.get('value_warmup_min_lr_ratio', 0.0)) if value_warmup else 0.0
            ),
        )

    def _compute_value_loss_weight(iter_idx):
        rl_cfg_local = config.get('reinforcement_learning', {})
        default_weight = float(rl_cfg_local.get('value_loss_weight', 1.0))
        schedule = rl_cfg_local.get('value_loss_weight_schedule', None)
        if not isinstance(schedule, dict):
            return default_weight

        try:
            start_w = float(schedule.get('start', default_weight))
            end_w = float(schedule.get('end', default_weight))
            power = max(0.1, float(schedule.get('power', 1.0)))
        except Exception:
            return default_weight

        if total_iterations <= 1:
            return end_w

        progress = max(0.0, min(1.0, iter_idx / max(1, total_iterations - 1)))
        shaped_progress = progress ** power
        return start_w + (end_w - start_w) * shaped_progress

    if start_iteration >= total_iterations:
        print(
            f"Resume start iteration ({start_iteration + 1}) exceeds configured total "
            f"({total_iterations}). Nothing to train."
        )
        logger.plot()
        logger.plot_rl_performance()
        logger.plot_rl_data_quality()
        return

    fixed_mcts_temperature_threshold = int(rl_cfg.get('mcts_temperature_threshold', 16))
    score_rate_threshold = float(rl_cfg.get('score_rate_threshold', 0.55))
    base_mcts_simulations = max(1, int(rl_cfg.get('mcts_simulations', 160) or 160))

    def _resolve_eval_stage_simulations(exact_key, multiplier_key, default_multiplier):
        exact_value = rl_cfg.get(exact_key, None)
        if exact_value not in (None, '', 'auto'):
            return max(1, int(exact_value))
        multiplier = max(0.05, float(rl_cfg.get(multiplier_key, default_multiplier) or default_multiplier))
        return max(1, int(round(base_mcts_simulations * multiplier)))

    funnel_preliminary_games = max(1, int(rl_cfg.get('eval_funnel_preliminary_games', 50)))
    funnel_preliminary_simulations = _resolve_eval_stage_simulations(
        'eval_funnel_preliminary_simulations',
        'eval_funnel_preliminary_simulations_multiplier',
        1.0,
    )
    funnel_medium_games = max(0, int(rl_cfg.get('eval_funnel_medium_games', 80)))
    funnel_medium_simulations = _resolve_eval_stage_simulations(
        'eval_funnel_medium_simulations',
        'eval_funnel_later_simulations_multiplier',
        1.0,
    )
    funnel_advanced_games = max(0, int(rl_cfg.get('eval_funnel_advanced_games', 120)))
    funnel_advanced_simulations = _resolve_eval_stage_simulations(
        'eval_funnel_advanced_simulations',
        'eval_funnel_later_simulations_multiplier',
        1.0,
    )
    funnel_preliminary_score_rate = float(rl_cfg.get('eval_funnel_preliminary_score_rate', 0.45))
    funnel_preliminary_true_win_rate = float(rl_cfg.get('eval_funnel_preliminary_true_win_rate', 0.0))
    funnel_medium_score_rate = float(rl_cfg.get('eval_funnel_medium_score_rate', 0.53))
    funnel_medium_true_win_rate = float(rl_cfg.get('eval_funnel_medium_true_win_rate', 0.0))
    anchor_eval_simulations = _resolve_eval_stage_simulations(
        'anchor_eval_mcts_simulations',
        'anchor_eval_mcts_simulations_multiplier',
        1.0,
    )
    eval_every = max(1, int(rl_cfg.get('eval_every', 1) or 1))
    anchor_eval_every = max(0, int(rl_cfg.get('anchor_eval_every', 0)))
    historical_eval_every = max(0, int(rl_cfg.get('historical_eval_every', 0)))
    anchor_eval_games = max(4, int(rl_cfg.get('anchor_eval_games', 40)))
    anchor_eval_games += anchor_eval_games % 2
    historical_eval_games = max(4, int(rl_cfg.get('historical_eval_games', 32)))
    historical_eval_games += historical_eval_games % 2
    historical_learner = resume_runtime_payload.pop('historical_learner', None) if start_mode == 'resume' else None
    no_mcts_eval_enabled = bool(rl_cfg.get('eval_no_mcts_enabled', True))
    no_mcts_eval_every = max(1, int(rl_cfg.get('eval_no_mcts_every', 4)))
    no_mcts_eval_games = max(1, int(rl_cfg.get('eval_no_mcts_games', 30)))
    diagnostic_ema_alpha = max(
        0.0,
        min(1.0, float(rl_cfg.get('rl_diagnostic_ema_alpha', 0.35) or 0.35)),
    )
    last_promotion_iteration = best_iteration if best_iteration > 0 else None
    champion_replay_refresh_iteration = resume_runtime_payload.get(
        'champion_replay_refresh_iteration'
    )
    if champion_replay_refresh_iteration is not None:
        champion_replay_refresh_iteration = int(champion_replay_refresh_iteration)
    champion_replay_capture_iteration = resume_runtime_payload.get(
        'champion_replay_capture_iteration'
    )
    if champion_replay_capture_iteration is not None:
        champion_replay_capture_iteration = int(champion_replay_capture_iteration)
    eval_score_rate_ema = resume_runtime_payload.get("eval_score_rate_ema")
    if eval_score_rate_ema is not None:
        eval_score_rate_ema = float(eval_score_rate_ema)
    eval_true_win_rate_ema = resume_runtime_payload.get("eval_true_win_rate_ema")
    if eval_true_win_rate_ema is not None:
        eval_true_win_rate_ema = float(eval_true_win_rate_ema)
    (
        learner_selfplay_safe,
        learner_guard_consecutive_failures,
        learner_guard_confirmation_due,
        learner_guard_state_migrated,
    ) = _restore_actor_guard_state(
        resume_runtime_payload,
        is_resume=start_mode == 'resume',
        paired_promotion=paired_promotion,
    )
    selfplay_guard_z = max(0.0, float(rl_cfg.get('actor_guard_confidence_z', 1.28)))
    if learner_guard_state_migrated:
        if (
            paired_promotion and history_imported
            and (resume_runtime_payload.get('rl_run_artifacts') or {}).get('main_csv')
        ):
            learner_selfplay_safe, learner_guard_consecutive_failures = _resume_paired_guard(
                resume_history_csv, start_iteration, best_iteration, selfplay_guard_z,
            )
        print(f"Resume actor guard: prior MCTS failures = {learner_guard_consecutive_failures}")
    training_interrupted = False
    interrupted_stage = None
    paused_iteration = None
    last_logged_iteration = start_iteration if start_iteration > 0 else None

    funnel_stages = (
        f"{funnel_preliminary_games}g@{funnel_preliminary_simulations}"
        f" -> {funnel_medium_games}g@{funnel_medium_simulations}"
        f" -> {funnel_advanced_games}g@{funnel_advanced_simulations}"
    )
    _print_rl_startup_plan(
        config=config,
        model=model,
        logger=logger,
        source_label=source_label,
        start_mode=start_mode,
        start_iteration=start_iteration,
        total_iterations=total_iterations,
        worker_plan=early_plan,
        replay_max_policy_targets=replay_max_policy_targets,
        funnel_stages=funnel_stages,
        warmup_iters=warmup_iters,
        min_lr_ratio=min_lr_ratio,
        use_amp=use_amp,
        use_bfloat16=use_bfloat16,
    )
    elo_coordinator.print_startup_summary()

    if start_mode == "resume":
        restored_rng_domains = restore_rng_state(
            resume_runtime_payload.get("rng_state")
        )
        if restored_rng_domains:
            print(f"Resume RNG restored: {', '.join(restored_rng_domains)}.")
        else:
            print("Resume RNG unavailable; stochastic streams continue from startup state.")
    # Runtime metadata has been restored; release the old checkpoint snapshots
    # before the first full self-play iteration.
    value_warmup_iterations = _resolve_value_head_warmup(
        startup_state, rl_cfg, resume_runtime_payload,
    )
    resume_runtime_payload.clear()

    persistent_eval_runtime = None
    previous_correction_audit_batch = None
    previous_correction_audit_after = None
    promotion_holdout_exhausted_iteration = None
    promotion_holdout_exhausted_reason = None
    try:
        for iteration in range(start_iteration, total_iterations):
            print(f"\r\n[Iteration {iteration + 1}/{total_iterations}] self-play -> replay -> train")
            replay_buffer.set_current_iteration(iteration + 1)
            champion_replay_buffer.set_current_iteration(iteration + 1)
            holdout_replay_buffer.clear()
            holdout_replay_buffer.set_current_iteration(iteration + 1)
            iteration_profile_printed = False
            iteration_stage_times = {}
            iteration_start_time = time.perf_counter()
            iteration_stage_start = iteration_start_time
            iteration_eval_substage_times = {}
            iteration_eval_setup_time = 0.0
            iteration_notes = []
            promotion_status = "not evaluated"
            nn_safe = None
            nn_score_upper = None
            nn_safety_status = "not_run"
            mcts_candidate_status = "not_qualified"
            mcts_candidate_archive_record = None
            promotion_confirmation_suite_index = None

            if device.type == 'cuda' and torch.cuda.is_available() and (profile_training_enabled or log_gpu_memory_enabled):
                torch.cuda.reset_peak_memory_stats(device)

            def _profile_sync():
                if profile_training_enabled and device.type == 'cuda' and torch.cuda.is_available():
                    torch.cuda.synchronize(device)

            def _finish_stage(stage_name):
                nonlocal iteration_stage_start
                _profile_sync()
                now = time.perf_counter()
                stage_key = str(stage_name)
                iteration_stage_times[stage_key] = float(iteration_stage_times.get(stage_key, 0.0)) + (now - iteration_stage_start)
                iteration_stage_start = now

            def _evaluate_correction_audit(batch, *, collect_wdl_calibration=False):
                if batch is None:
                    return None
                try:
                    return evaluate_correction_cohort(
                        model,
                        batch,
                        device,
                        use_amp=use_amp,
                        use_bfloat16=use_bfloat16,
                        use_batch_stats_for_bn=not rl_cfg.get('freeze_batchnorm_stats', False),
                        collect_wdl_calibration=collect_wdl_calibration,
                        value_phase_opening_max=int(
                            rl_cfg.get('value_phase_opening_max_fullmove', 12)
                        ),
                        value_phase_endgame_min=int(
                            rl_cfg.get('value_phase_endgame_min_fullmove', 40)
                        ),
                    )
                except Exception as exc:
                    iteration_notes.append(
                        f"correction audit skipped: {type(exc).__name__}: {str(exc)[:120]}"
                    )
                    return None

            def _start_eval_substage():
                _profile_sync()
                return time.perf_counter()

            def _finish_eval_substage(stage_name, started_at):
                _profile_sync()
                elapsed = max(0.0, time.perf_counter() - float(started_at))
                stage_key = str(stage_name)
                iteration_eval_substage_times[stage_key] = float(
                    iteration_eval_substage_times.get(stage_key, 0.0)
                ) + elapsed

            def _prepare_eval_runtime(model1, model2, eval_config, num_games, eval_started_at):
                """Keep eval compilation out of promotion time and reuse it later."""
                nonlocal persistent_eval_runtime, iteration_eval_setup_time
                setup_t0 = time.perf_counter()
                if persistent_eval_runtime is None:
                    persistent_eval_runtime = borrow_selfplay_central_runtime()
                persistent_eval_runtime = prepare_eval_central_runtime(
                    persistent_eval_runtime,
                    model1,
                    model2,
                    eval_config,
                    device,
                    num_games,
                )
                setup_elapsed = max(0.0, time.perf_counter() - setup_t0)
                iteration_stage_times['setup'] = float(
                    iteration_stage_times.get('setup', 0.0) or 0.0
                ) + setup_elapsed
                iteration_eval_setup_time += setup_elapsed
                # The eval timer started before runtime preparation. Move its
                # origin forward so model snapshot/load/warmup is setup only.
                return persistent_eval_runtime, float(eval_started_at) + setup_elapsed

            def _discard_failed_eval_runtime(error_text):
                """Drop a possibly poisoned CUDA context; next iteration starts fresh."""
                nonlocal persistent_eval_runtime
                failed_runtime = persistent_eval_runtime
                persistent_eval_runtime = None
                with contextlib.suppress(Exception):
                    close_eval_central_runtime(failed_runtime)
                # A borrowed eval runtime is owned by the persistent self-play
                # pool.  Destroy that owner as well, otherwise the next eval or
                # self-play stage would reconnect to the same failed process.
                _shutdown_selfplay_pool(timeout_s=1.0)
                if device.type == 'cuda' and torch.cuda.is_available():
                    with contextlib.suppress(Exception):
                        torch.cuda.empty_cache()
                error_text = str(error_text or "central inference failure")
                failure_kind = (
                    "transient CUDA/driver failure"
                    if is_transient_cuda_error(error_text)
                    else "central inference process failure"
                )
                print(
                    f"WARNING: MCTS evaluation skipped after {failure_kind}. "
                    "Training will continue and create a fresh inference server "
                    f"for the next iteration. Detail: {error_text}",
                    flush=True,
                )

            def _emit_iteration_profile():
                nonlocal iteration_profile_printed
                if iteration_profile_printed or not (profile_training_enabled or log_gpu_memory_enabled):
                    return
                _profile_sync()
                total_time_s = time.perf_counter() - iteration_start_time if profile_training_enabled else None
                gpu_stats = _cuda_memory_stats(device) if log_gpu_memory_enabled else None
                _print_rl_iteration_profile(
                    iteration + 1,
                    total_iterations,
                    iteration_stage_times if profile_training_enabled else None,
                    total_time_s,
                    gpu_stats=gpu_stats,
                    include_stage_times=profile_training_enabled,
                )
                iteration_profile_printed = True

            # Update learning rate (cosine decay + warmup)
            current_value_loss_weight = _compute_value_loss_weight(iteration)
            value_warmup = iteration < value_warmup_iterations and current_value_loss_weight > 0
            current_lr = _compute_lr(iteration, value_warmup=value_warmup)
            for group in optimizer.param_groups:
                group['lr'] = current_lr * float(group.get('lr_factor', 1.0))

            # Search stays fixed; evaluation only promotes a new best checkpoint.
            current_temp = float(config['reinforcement_learning']['mcts_temperature'])
            current_temp_threshold = fixed_mcts_temperature_threshold
            config['reinforcement_learning']['mcts_temperature'] = current_temp
            config['reinforcement_learning']['mcts_temperature_threshold'] = current_temp_threshold

            rl_cfg['current_iteration'] = int(iteration + 1)

            current_policy_loss_weight = (
                0.0 if value_warmup else float(rl_cfg.get('policy_loss_weight', 1.0))
            )
            current_correction_rank_weight = 0.0
            current_search_q_weight = 0.0

            _finish_stage('setup')

            # Self-play with MCTS
            best_model.eval()
            replay_rotation_before = replay_buffer.storage_rotation_stats()
            games_this_iteration = int(config['reinforcement_learning']['games_per_iteration'])
            hard_start_plan = [None] * games_this_iteration
            hard_start_fraction = max(
                0.0,
                min(1.0, float(rl_cfg.get('self_play_hard_start_fraction', 0.0))),
            )
            hard_start_count = min(
                games_this_iteration,
                int(round(games_this_iteration * hard_start_fraction)),
            )
            hard_positions = []
            search_control_sampled = []
            search_control_enabled = bool(rl_cfg.get('search_control_enabled', True))
            search_control_min_size = max(
                1, int(rl_cfg.get('search_control_min_archive_size', 16))
            )
            if (
                hard_start_count > 0
                and search_control_enabled
                and len(search_control_archive) >= search_control_min_size
            ):
                search_control_sampled = search_control_archive.sample(
                    hard_start_count,
                    iteration=iteration + 1,
                )
                hard_positions.extend(search_control_sampled)
            fallback_requested = hard_start_count - len(hard_positions)
            if fallback_requested > 0 and len(replay_buffer) > 0:
                hard_indices = replay_buffer.select_hard_position_indices(
                    fallback_requested,
                    min_age=int(rl_cfg.get('self_play_hard_start_min_age', 1)),
                )
                hard_positions.extend(replay_buffer.hard_positions_for_indices(hard_indices))
            if hard_positions:
                slots = np.random.choice(
                    games_this_iteration,
                    size=len(hard_positions),
                    replace=False,
                )
                for slot, hard_position in zip(slots.tolist(), hard_positions):
                    hard_start_plan[int(slot)] = hard_position
                iteration_notes.append(
                    f"hard starts: {len(hard_positions)}/{games_this_iteration} games "
                    f"({len(search_control_sampled)} regret-guided)"
                )
            performance_profile = {}
            # One actor for both colors. Keep optimizer and arena on the learner.
            actor_is_best = not learner_selfplay_safe
            actor_model = best_model if actor_is_best else model
            actor_name = 'frozen_best' if actor_is_best else 'learner'
            # Versions identify completed updates in this run. Frozen self-play
            # can produce many iterations of new games with the same weights.
            actor_version = int(best_iteration if actor_is_best else iteration)
            replay_buffer.set_actor_version(actor_version)
            holdout_replay_buffer.set_actor_version(actor_version)
            champion_bootstrap_due = _champion_replay_bootstrap_due(
                iteration_number=iteration + 1,
                first_iteration_number=start_iteration + 1,
                champion_fraction=champion_replay_fraction,
                champion_size=len(champion_replay_buffer),
                initial_learner_matches_best=initial_learner_matches_best,
            )
            champion_capture_scheduled_now = bool(
                champion_replay_capture_iteration is not None
                and int(champion_replay_capture_iteration) == int(iteration + 1)
            )
            selfplay_actor_matches_best = bool(
                champion_capture_scheduled_now
                and (actor_is_best or _models_have_identical_state(model, best_model))
            )
            champion_capture_due = _champion_replay_capture_due(
                iteration_number=iteration + 1,
                scheduled_iteration=champion_replay_capture_iteration,
                selfplay_actor_matches_best=selfplay_actor_matches_best,
            )
            if champion_capture_scheduled_now and not champion_capture_due:
                iteration_notes.append(
                    "champion replay capture cancelled: self-play actor no longer matches best"
                )
                champion_replay_capture_iteration = None
            iteration_notes.append(f"self-play source: {actor_name} snapshot (both sides)")
            holdout_seed = int(config.get('seed', 490050)) + (iteration + 1) * 1_000_003
            replay_router = _ReplayHoldoutRouter(
                replay_buffer,
                holdout_replay_buffer,
                seed=holdout_seed,
            )
            positions, positions_added, avg_game_length, positions_per_sec, selfplay_time, collection_time, selfplay_stats = \
                play_games_parallel_mcts(
                    actor_model,
                    config,
                    device,
                    games_this_iteration,
                    replay_buffer=replay_router,
                    hard_start_positions=hard_start_plan,
                    actor_is_best=actor_is_best,
                )
            selfplay_stats = dict(selfplay_stats or {})
            producer_history_invalid = int(
                selfplay_stats.get('history_invalid_dropped_positions', 0) or 0
            )
            if not bool(selfplay_stats.get('telemetry_complete', 1)):
                iteration_notes.append(
                    "self-play recovery completed; Gumbel/opening telemetry is partial "
                    f"({int(selfplay_stats.get('recovery_attempts', 0) or 0)} attempt(s))"
                )
            _finish_stage('selfplay')
            startup_time_in_selfplay = max(
                0.0,
                float((selfplay_stats or {}).get('startup_time', 0.0) or 0.0),
            )
            if startup_time_in_selfplay > 0.0:
                current_selfplay_stage = max(0.0, float(iteration_stage_times.get('selfplay', 0.0) or 0.0))
                transfer_time = min(current_selfplay_stage, startup_time_in_selfplay)
                if transfer_time > 0.0:
                    iteration_stage_times['selfplay'] = float(current_selfplay_stage - transfer_time)
                    iteration_stage_times['setup'] = float(iteration_stage_times.get('setup', 0.0) or 0.0) + float(transfer_time)

            # Holdout rows are never inserted into the learner replay. They
            # therefore measure transfer to fresh MCTS targets rather than
            # memorisation of an optimizer batch.
            for position in positions or ():
                replay_router.add(position)
            budget_stats = {}
            if bool(
                rl_cfg.get(
                    'self_play_teacher_policy_budget_weighting_enabled',
                    False,
                )
            ):
                policy_budget_nominal = max(
                    1,
                    int(rl_cfg.get('mcts_simulations', 192) or 192),
                )
                policy_budget_min_ratio = float(
                    rl_cfg.get('self_play_teacher_policy_min_budget_ratio', 0.60)
                )
                for name, buffer in (('main', replay_buffer), ('champion', champion_replay_buffer)):
                    budget_stats[name] = buffer.reweight_policy_targets_from_budget(
                        nominal_simulations=policy_budget_nominal,
                        min_budget_ratio=policy_budget_min_ratio,
                        min_q_budget_ratio=rl_cfg.get('self_play_teacher_q_min_budget_ratio'),
                    )
            training_position_count = int(replay_router.training_count)
            holdout_position_count = int(replay_router.holdout_count)
            positions_added = training_position_count
            selfplay_stats['history_invalid_dropped_positions'] = producer_history_invalid
            selfplay_stats['history_integrity_dropped_positions'] = int(
                replay_router.history_integrity_dropped_positions
            )
            selfplay_stats['history_integrity_dropped_games'] = len(
                replay_router._history_integrity_dropped_game_ids
            )
            search_control_updates = search_control_archive.update_replayed(
                replay_buffer.search_control_replay_updates(iteration + 1),
                iteration + 1,
            )
            search_control_candidates = replay_buffer.search_control_candidates(iteration + 1)
            search_control_merge = search_control_archive.add_candidates(
                search_control_candidates,
                iteration + 1,
            )
            replay_quality_stats = {
                'selfplay_actor': actor_name,
                'selfplay_best_reason': 'confirmed_mcts_regression' if actor_is_best else '',
                'selfplay_best_vs_best': int(actor_is_best),
                'holdout_positions': holdout_position_count,
                'holdout_games': int(len(replay_router.holdout_game_ids)),
                'holdout_fraction': (
                    float(holdout_position_count)
                    / float(max(1, training_position_count + holdout_position_count))
                ),
                'history_invalid_dropped_positions': int(
                    producer_history_invalid
                ),
                'history_integrity_dropped_positions': int(
                    replay_router.history_integrity_dropped_positions
                ),
                'history_integrity_dropped_training_positions': int(
                    replay_router.training_history_integrity_dropped_positions
                ),
                'history_integrity_dropped_holdout_positions': int(
                    replay_router.holdout_history_integrity_dropped_positions
                ),
                'history_integrity_dropped_games': int(
                    len(replay_router._history_integrity_dropped_game_ids)
                ),
                **search_control_archive.stats(search_control_sampled),
                'search_control_candidates': len(search_control_candidates),
                'search_control_added': int(search_control_merge['added']),
                'search_control_updated': int(search_control_merge['updated']),
                'search_control_replaced': int(search_control_merge.get('replaced', 0)),
                'search_control_replayed': int(search_control_updates),
                'search_control_requested_starts': int(hard_start_count),
                'search_control_selected_starts': int(len(search_control_sampled)),
                'search_control_fallback_requested': int(fallback_requested),
                'search_control_fallback_selected': int(
                    max(0, len(hard_positions) - len(search_control_sampled))
                ),
                'search_control_unfilled_starts': int(
                    max(0, hard_start_count - len(hard_positions))
                ),
                'search_control_start_fraction': (
                    float(len(search_control_sampled)) / float(max(1, games_this_iteration))
                ),
            }

            if positions_added > 0:
                observed_positions = float(positions_added)
                if replay_positions_ema is None:
                    replay_positions_ema = observed_positions
                else:
                    replay_positions_ema = (
                        (1.0 - replay_buffer_ema_alpha) * float(replay_positions_ema)
                        + replay_buffer_ema_alpha * observed_positions
                    )
                target_capacity = _round_replay_capacity(
                    max(
                        replay_buffer_min_size,
                        float(replay_positions_ema) * float(replay_multiplier),
                    ),
                    replay_capacity_round_to,
                )
                if replay_buffer.resize(target_capacity):
                    rl_cfg['replay_buffer_size'] = int(replay_buffer.max_size)
                    iteration_notes.append(
                        f"replay resized to {replay_buffer.max_size:,} "
                        f"(EMA {float(replay_positions_ema):.0f} positions/iter)"
                    )

            desired_champion_capacity = max(
                1,
                int(round(replay_buffer.max_size * champion_replay_fraction)),
            )
            champion_replay_buffer.resize(desired_champion_capacity)
            _update_rl_run_manifest_runtime(
                logger,
                completed_iteration=int(iteration + 1),
                replay_buffer_capacity=int(replay_buffer.max_size),
                replay_buffer_size=int(len(replay_buffer)),
                champion_replay_capacity=int(champion_replay_buffer.max_size),
                champion_replay_size=int(len(champion_replay_buffer)),
            )
            champion_rows_added = 0

            # Refresh after FIFO rotation, before drawing any training batches.
            # Otherwise the next self-play insert can evict the new targets
            # before the learner ever sees them. Use the same actor as self-play.
            _finish_stage('replay')
            search_seconds = iteration_stage_times['selfplay']
            refreshed_indices = set()
            reanalyse_stats = _run_selective_reanalyse(
                replay_buffer,
                actor_model,
                config,
                device,
                iteration + 1,
                selfplay_seconds=search_seconds,
                refreshed_indices=refreshed_indices,
                target_version=actor_version,
            )
            _finish_stage('reanalyse')
            reanalyse_stats['selfplay_time_fraction'] = (
                iteration_stage_times['reanalyse'] / search_seconds if search_seconds > 0 else None
            )

            replay_quality_stats.update(replay_buffer.quality_stats(
                recent_window_fraction=config['reinforcement_learning'].get('replay_recent_window_fraction', None)
            ))
            replay_quality_stats['history_invalid_dropped_positions_iteration'] = int(
                producer_history_invalid
            )
            replay_quality_stats['history_integrity_dropped_positions_iteration'] = int(
                replay_router.history_integrity_dropped_positions
            )
            replay_quality_stats['history_integrity_dropped_training_positions'] = int(
                replay_router.training_history_integrity_dropped_positions
            )
            replay_quality_stats['history_integrity_dropped_holdout_positions'] = int(
                replay_router.holdout_history_integrity_dropped_positions
            )
            replay_quality_stats['history_integrity_dropped_positions_total'] = int(
                replay_buffer.history_integrity_dropped_positions
                + holdout_replay_buffer.history_integrity_dropped_positions
                + champion_replay_buffer.history_integrity_dropped_positions
            )
            replay_quality_stats['champion_replay_size'] = int(len(champion_replay_buffer))
            replay_quality_stats['champion_replay_capacity'] = int(champion_replay_buffer.max_size)
            replay_quality_stats['champion_replay_added'] = int(champion_rows_added)
            replay_rotation_after = replay_buffer.storage_rotation_stats()
            replay_quality_stats['overwritten_positions_iteration'] = max(
                0,
                int(replay_rotation_after['overwritten_positions'])
                - int(replay_rotation_before['overwritten_positions']),
            )
            replay_quality_stats['resize_dropped_positions_iteration'] = max(
                0,
                int(replay_rotation_after['resize_dropped_positions'])
                - int(replay_rotation_before['resize_dropped_positions']),
            )
            selfplay_profile = dict((selfplay_stats or {}).get('profile', {}) or {})
            if profile_training_enabled and selfplay_profile:
                print_selfplay_profiler(selfplay_profile, selfplay_time)
            performance_profile = dict(selfplay_profile)
            for metric_name in (
                'replay_positions_per_sec',
                'played_positions_per_sec',
                'mcts_simulations_per_sec',
                'mcts_effective_simulations_per_sec',
                'mcts_nn_evaluations_per_sec',
                'mcts_selection_node_traversals_per_sec',
                'worker_count',
                'games_per_worker_mean',
                'games_per_worker_min',
                'games_per_worker_max',
                'games_per_worker_std',
                'worker_finish_spread_s',
                'tail_10pct_time_s',
                'global_game_stream_enabled',
            ):
                performance_profile[metric_name] = float(
                    (selfplay_stats or {}).get(metric_name, 0.0) or 0.0
                )
            _finish_stage('replay')

            avg_policy_entropy = 0.0
            avg_value_pred_std = 0.0
            avg_target_value_std = 0.0
            correction_audit_batch = None
            correction_audit_before = None
            correction_audit_after = None
            correction_audit_previous_now = None
            iteration_correction_audit_metrics = correction_audit_metrics(None, None)
            correction_audit_candidate_rows = 0
            correction_audit_eligible_rows = 0
            correction_audit_correction_fraction = float('nan')
            correction_audit_coverage = float('nan')
            general_holdout_batch = None
            general_holdout_before = None
            general_holdout_after = None
            iteration_holdout_metrics = holdout_metrics(None, None)
            brier_change = None
            optimizer_brier_change = None
            calibrated_holdout = None
            iteration_policy_transfer = {}
            version_stats = VersionReplayStats()
            champion_replay_age = _champion_replay_age(
                iteration + 1,
                champion_replay_refresh_iteration,
            )
            current_champion_replay_fraction = (
                _resolve_champion_replay_sample_fraction(
                    champion_replay_fraction,
                    champion_replay_age,
                )
                if len(champion_replay_buffer) > 0
                else 0.0
            )
            if experimental_replay and len(champion_replay_buffer):
                current_champion_replay_fraction = 0.05
            replay_quality_stats['champion_replay_target_fraction'] = float(
                current_champion_replay_fraction
            )
            sample_age_avg = None
            sample_age_p10 = None
            sample_age_p50 = None
            sample_age_p90 = None
            sample_age_new_fraction = None
            sample_age_le1_fraction = None
            recent_sample_age_avg = None
            recent_sample_age_p50 = None
            recent_sample_age_p90 = None
            recent_sample_age_new_fraction = None
            recent_sample_age_le1_fraction = None
            champion_sample_age_avg = None
            champion_sample_age_p50 = None
            champion_sample_age_p90 = None

            # Training with metrics
            replay_size = len(replay_buffer)
            base_batch_size = _resolve_train_batch_size(
                # Keep the effective batch schedule independent of retention
                # in ratio trials. Use the same 3.2-generation reference.
                min(replay_size, round(3.2 * replay_positions_ema))
                if train_draw_ratio is not None and replay_positions_ema else replay_size,
                rl_cfg,
            )
            total_train_steps = 0
            updates = UpdateCounts()
            averaged_snapshots = 0
            exposure = {}
            selected_samples = 0
            applied_draws = 0
            applied_fresh_draws = 0
            applied_recent = None
            if replay_size > 0 and base_batch_size > 0 and (train_draw_ratio is None or positions_added > 0):
                model.train()
                training_model.train()
                total_loss = 0
                total_policy = 0
                total_value = 0
                total_policy_entropy = 0
                total_value_pred_std = 0
                total_target_value_std = 0
                policy_correction_rows = 0
                policy_rows = 0
                positive_weight_policy_rows = 0
                policy_correction_loss_sum = 0.0
                policy_correction_rank_rows = 0
                policy_correction_rank_loss_sum = 0.0
                policy_correction_rank_objective_sum = 0.0
                policy_ce_objective_sum = 0.0
                policy_surprise_effective_weight_sum = 0.0
                policy_surprise_active_steps = 0
                policy_surprise_valid_rows_total = 0
                policy_surprise_eligible_rows_total = 0
                policy_surprise_kl_weighted_sum = 0.0
                policy_surprise_max_weight_multiplier = 1.0
                policy_correction_top1_correct = 0
                policy_effective_weight_sum = 0.0
                policy_correction_effective_weight_sum = 0.0
                value_primary_loss_total = 0.0
                value_scalar_aux_loss_total = 0.0
                value_search_consistency_loss_total = 0.0
                consistency_contribution_total = 0.0
                policy_kl_total = wdl_kl_total = 0.0
                drift_totals = dict.fromkeys((
                    'drift_rows', 'drift_sum', 'older_rows', 'older_drift_sum',
                    'retention_rows', 'discount_rows',
                    'retention_mass', 'discount_mass',
                ), 0.0)
                bn_head_loss_weight_total = 0.0
                bn_policy_loss_total = 0.0
                bn_value_loss_total = 0.0
                soft_policy_loss_total = 0.0
                soft_policy_main_loss_total = 0.0
                soft_policy_bn_loss_total = 0.0
                soft_policy_valid_rows_total = 0
                soft_policy_loss_weight_total = 0.0
                soft_policy_temperature_total = 0.0
                moves_left_loss_total = 0.0
                search_q_loss_total = 0.0
                search_q_rows_total = 0
                search_q_abs_error_sum_total = 0.0
                value_rows_total = 0
                value_pred_sum_total = 0.0
                value_target_sum_total = 0.0
                root_q_rows_total = 0
                root_q_pred_sum_total = 0.0
                root_q_target_sum_total = 0.0
                root_q_abs_error_sum_total = 0.0
                root_q_error_sum_total = 0.0
                root_q_pred_sq_sum_total = 0.0
                root_q_target_sq_sum_total = 0.0
                root_q_cross_sum_total = 0.0
                wdl_pred_sums_total = np.zeros(3, dtype=np.float64)
                wdl_target_sums_total = np.zeros(3, dtype=np.float64)
                wdl_brier_sum_total = 0.0
                wdl_ece_counts_total = np.zeros(10, dtype=np.int64)
                wdl_ece_confidence_sums_total = np.zeros(10, dtype=np.float64)
                wdl_ece_correct_sums_total = np.zeros(10, dtype=np.float64)
                value_phase_wdl_totals = {
                    phase: {'rows': 0, 'draw_pred_sum': 0.0, 'draw_target_sum': 0.0}
                    for phase in ('opening', 'middlegame', 'endgame')
                }
                grad_total_norm_sum = 0.0
                grad_norm_valid_steps = 0
                grad_total_norm_max = 0.0
                loss_metric_steps = 0
                grad_clip_scale_sum = 0.0
                grad_clipped_steps = 0
                gradient_probe_metrics = {}
                sample_age_batches = []
                recent_sample_age_batches = []
                champion_sample_age_batches = []
                # Initialize metrics calculator
                metrics_calc = MetricsCalculator()

                train_draws = (
                    max(1, round(positions_added * train_draw_ratio))
                    if train_draw_ratio is not None
                    else replay_size * max(1, int(rl_cfg['train_epochs_per_iteration']))
                )
                training_batch_specs, selection_counts = _plan_budgeted_training_batches(
                    replay_buffer, champion_replay_buffer,
                    draws=train_draws, batch_size=base_batch_size,
                    champion_fraction=current_champion_replay_fraction,
                    seed=holdout_seed, experimental=experimental_replay,
                    fresh_count=positions_added,
                    max_steps=max(0, int(rl_cfg.get('train_max_steps_per_iteration', 0) or 0)),
                    recent_window=int(rl_cfg.get('replay_recent_window_iterations', 8)),
                    category_fractions=tuple(rl_cfg.get('replay_category_fractions', (40 / 95, 30 / 95, 25 / 95))),
                )
                total_train_steps = len(training_batch_specs)
                weight_average = IterationWeightAverage(
                    total_train_steps,
                    enabled=(
                        rl_cfg.get('tail_weight_averaging', False) and not value_warmup
                        and current_policy_loss_weight > 0 and current_value_loss_weight > 0
                    ),
                )
                unstable_gradient_skips = 0
                consecutive_unstable_gradient_skips = 0
                inactive_objective_skips = 0
                selected_recent_samples = sum(len(indices) for indices, _ in training_batch_specs)
                selected_champion_samples = selection_counts['champion']
                selected_recent_unique = np.zeros(replay_size, dtype=np.bool_)
                for indices, _ in training_batch_specs:
                    selected_recent_unique[indices] = True
                selected_samples = selected_recent_samples + selected_champion_samples
                if selected_samples < train_draws:
                    iteration_notes.append(f'training capped: {train_draws} -> {selected_samples} draws')
                replay_quality_stats['train_draw_ratio'] = (
                    selected_samples / positions_added if positions_added else None
                )
                replay_quality_stats['train_draw_mix_json'] = json.dumps(selection_counts, sort_keys=True)
                replay_quality_stats['train_batch_size'] = int(base_batch_size)
                replay_quality_stats['train_steps'] = int(total_train_steps)
                replay_quality_stats['train_selected_samples'] = int(selected_samples)
                replay_quality_stats['train_replay_coverage'] = (
                    float(np.count_nonzero(selected_recent_unique)) / float(replay_size)
                    if replay_size > 0
                    else 0.0
                )
                replay_quality_stats['train_replay_passes'] = (
                    float(selected_recent_samples) / float(replay_size)
                    if replay_size > 0
                    else 0.0
                )
                replay_quality_stats['champion_replay_selected_samples'] = int(selected_champion_samples)
                replay_quality_stats['champion_replay_selected_fraction'] = (
                    float(selected_champion_samples) / float(max(1, selected_samples))
                )
                holdout_candidate_indices = np.arange(
                    len(holdout_replay_buffer),
                    dtype=np.int64,
                )
                replay_quality_stats.update(
                    replay_buffer.game_diversity_stats(selected_recent_unique)
                )
                # Compare fitting and transfer on distinct games from the same
                # generation. Resample immutable replay rows after training to
                # avoid retaining another dense board batch throughout the epoch.
                fresh_indices = (
                    replay_buffer.select_iteration_indices(iteration + 1)
                    if current_policy_loss_weight > 0 else np.empty(0, dtype=np.int64)
                )
                fresh_corrections = replay_buffer.select_policy_correction_audit_indices(
                    fresh_indices, 0,
                )
                planned_corrections = fresh_corrections[selected_recent_unique[fresh_corrections]]
                audit_limit = min(512, CORRECTION_AUDIT_MAX_ROWS)
                trained_indices = replay_buffer.sample_audit_indices(
                    planned_corrections, audit_limit, seed=0xFA17 + int(iteration),
                )
                trained_before = (
                    _evaluate_correction_audit(replay_buffer.sample_from_indices(trained_indices))
                    if trained_indices.size else None
                )
                applied_recent = np.zeros(replay_size, dtype=np.bool_)
                eligible_audit_indices = holdout_replay_buffer.select_policy_correction_audit_indices(
                    holdout_candidate_indices,
                    int(holdout_candidate_indices.size),
                    seed=0xC0DEC0DE + int(iteration),
                )
                correction_audit_candidate_rows = int(holdout_candidate_indices.size)
                correction_audit_eligible_rows = int(eligible_audit_indices.size)
                correction_audit_correction_fraction = (
                    float(eligible_audit_indices.size) / float(holdout_candidate_indices.size)
                    if holdout_candidate_indices.size > 0 else float('nan')
                )
                audit_indices = holdout_replay_buffer.sample_audit_indices(
                    eligible_audit_indices, CORRECTION_AUDIT_MAX_ROWS,
                    seed=0xC0DEC0DE + int(iteration),
                )
                correction_audit_coverage = (
                    float(audit_indices.size) / float(eligible_audit_indices.size)
                    if eligible_audit_indices.size > 0 else float('nan')
                )
                if int(audit_indices.size) > 0:
                    correction_audit_batch = holdout_replay_buffer.sample_from_indices(
                        audit_indices, retain=True,
                    )
                    correction_audit_before = _evaluate_correction_audit(correction_audit_batch)
                general_holdout_count = min(
                    CORRECTION_AUDIT_MAX_ROWS,
                    int(holdout_candidate_indices.size),
                )
                if general_holdout_count > 0:
                    general_holdout_indices = holdout_replay_buffer.sample_audit_indices(
                        holdout_candidate_indices, general_holdout_count,
                        seed=0xA11D17 + int(iteration),
                    )
                    general_holdout_batch = holdout_replay_buffer.sample_from_indices(
                        general_holdout_indices, retain=True,
                    )
                    general_holdout_before = _evaluate_correction_audit(
                        general_holdout_batch, collect_wdl_calibration=True,
                    )
                # The audit above measures the actual IL starting point. Fit
                # only on training games, before AdamW accumulates any moments.
                il_wdl_calibration = None
                step_config = config
                frozen_parameters = ()
                if value_warmup:
                    step_config, frozen_parameters = begin_value_head_warmup(model, config)
                    warmup_note = f"Value heads only {iteration + 1}/{value_warmup_iterations}"
                    bn_weight = step_config['reinforcement_learning']['bn_value_head_loss_weight']
                    if bn_weight:
                        warmup_note += f", One-BN weight {bn_weight:.2f}"
                    print(warmup_note)
                    iteration_notes.append(warmup_note)
                if (
                    iteration == 0 and start_mode == 'new'
                    and startup_state.get('initialized_from_il')
                    and current_value_loss_weight > 0 and total_train_steps
                ):
                    il_wdl_calibration = calibrate_il_wdl(
                        model, replay_buffer, step_config, device, seed=holdout_seed,
                        separate_scales=value_warmup,
                    )
                    if 'reason' in il_wdl_calibration:
                        iteration_notes.append(
                            f"IL WDL calibration skipped ({il_wdl_calibration['reason']})"
                        )
                    for branch in ('main', 'bn'):
                        fit = il_wdl_calibration.get(branch)
                        if fit is not None:
                            iteration_notes.append(
                                f"IL WDL {branch} calibration "
                                f"{'applied' if fit['accepted'] else 'rejected'}, "
                                f"W/L scale={fit['scale']:.2f}, draw scale={fit['draw_scale']:.2f}, "
                                f"draw bias={fit['draw_bias']:+.3f}, "
                                f"check Brier {fit['brier_before']:.4f} -> {fit['brier_after']:.4f}"
                            )
                    if (
                        general_holdout_batch is not None
                        and il_wdl_calibration.get('main', {}).get('accepted')
                    ):
                        # Measure optimization separately from the one-time
                        # affine change. This cohort never affects either fit.
                        calibrated_holdout = _evaluate_correction_audit(general_holdout_batch)
                iteration_reference = build_iteration_reference(model, step_config['reinforcement_learning'])
                # The guard deliberately selects an older, stronger actor.
                # Do not reward recency while that protection is active.
                version_strength = (
                    0.0 if actor_is_best or value_warmup
                    else float(rl_cfg.get('replay_version_weight', 0.0))
                )
                rehearsal_plan = _plan_champion_indices(
                    champion_replay_buffer, training_batch_specs, seed=holdout_seed + 1_299_709,
                )
                dynamic_lr = bool(rl_cfg.get('dynamic_backbone_lr', False))
                trunk_factor = backbone_factor(optimizer, enabled=dynamic_lr and not value_warmup)
                for batch_index, (recent_indices, champion_count) in enumerate(
                    tqdm(training_batch_specs, desc="Training")
                ):
                    recent_batch = replay_buffer.sample_from_indices(recent_indices)
                    weight_policy_versions(
                        recent_batch, learner_version=iteration, strength=version_strength,
                    )
                    recent_ages = getattr(replay_buffer, 'last_sample_ages', None)
                    if recent_ages is not None and getattr(recent_ages, "size", 0) > 0:
                        sample_age_batches.append(recent_ages)
                        recent_sample_age_batches.append(recent_ages)
                    champion_indices = next(rehearsal_plan)
                    champion_batch = None
                    if champion_count > 0:
                        champion_batch = champion_replay_buffer.sample_from_indices(champion_indices)
                        champion_ages = getattr(champion_replay_buffer, 'last_sample_ages', None)
                        if champion_ages is not None and getattr(champion_ages, "size", 0) > 0:
                            sample_age_batches.append(champion_ages)
                            champion_sample_age_batches.append(champion_ages)
                    batch = _merge_replay_batches(recent_batch, champion_batch)
                    # The first batch retains the graph for task-gradient
                    # diagnostics, which is incompatible with AOTAutograd buffer
                    # donation. Keep that one probe eager; compile all ordinary
                    # optimizer steps that dominate iteration runtime.
                    optimizer_step_model = (
                        model
                        if batch_index == 0
                        else training_model
                    )
                    with backbone_learning_rate(model, optimizer, trunk_factor):
                        (
                            loss, policy_loss, value_loss, policy_entropy,
                            value_pred_std, target_value_std, policy_diagnostics,
                        ) = train_on_batch_rl(
                            optimizer_step_model, optimizer, batch, step_config,
                            device, scaler, metrics_calc,
                            value_weight_override=current_value_loss_weight,
                            policy_weight_override=current_policy_loss_weight,
                            collect_gradient_diagnostics=(batch_index == 0),
                            iteration_reference=iteration_reference,
                            collect_replay_metrics=True,
                        )
                    del batch

                    no_active_objective = bool(policy_diagnostics.get('grad_no_active_objective', 0))
                    if no_active_objective:
                        inactive_objective_skips += 1
                        consecutive_unstable_gradient_skips = 0
                    elif policy_diagnostics.get('grad_step_skipped', 0):
                        unstable_gradient_skips += 1
                        consecutive_unstable_gradient_skips += 1
                        if (
                            unstable_gradient_skips > 4
                            or consecutive_unstable_gradient_skips > 1
                        ):
                            raise FloatingPointError(
                                "RL gradient stability guard stopped this iteration "
                                f"after {unstable_gradient_skips} skipped optimizer "
                                "steps; unstable gradient batches may be skipped at "
                                "most four times per iteration, with no consecutive skips."
                            )
                    else:
                        consecutive_unstable_gradient_skips = 0

                    if (
                        not policy_diagnostics.get('grad_step_skipped', 0)
                        and math.isfinite(float(policy_diagnostics.get('total_grad_norm', 0.0)))
                    ):
                        gaps = policy_diagnostics.pop('replay_policy_gaps', None)
                        weights = policy_diagnostics.pop('replay_policy_weights', None)
                        split = len(recent_indices)
                        if experimental_replay and weights is not None:
                            replay_buffer.record_policy_gaps(recent_indices, gaps[:split])
                        replay_buffer.record_training_exposures(recent_indices)
                        version_stats.record(
                            recent_batch, gaps=None if gaps is None else gaps[:split],
                            weights=None if weights is None else weights[:split],
                        )
                        applied_recent[recent_indices] = True
                        if champion_count > 0:
                            champion_replay_buffer.record_training_exposures(champion_indices)
                            version_stats.record(
                                champion_batch, champion=True,
                                gaps=None if gaps is None else gaps[split:],
                                weights=None if weights is None else weights[split:],
                            )
                        applied_draws += len(recent_indices) + champion_count
                        updates.record(policy_diagnostics)
                        weight_average.observe(model, updates.applied)
                        if recent_ages is not None:
                            applied_fresh_draws += int(np.count_nonzero(recent_ages == 0))

                    del recent_batch, champion_batch
                    batch_loss_metrics = (
                        float(loss),
                        float(policy_loss),
                        float(value_loss),
                        float(policy_entropy),
                        float(value_pred_std),
                        float(target_value_std),
                    )
                    if (
                        not policy_diagnostics.get('grad_step_skipped', 0)
                        and all(math.isfinite(value) for value in batch_loss_metrics)
                    ):
                        total_loss += batch_loss_metrics[0]
                        total_policy += batch_loss_metrics[1]
                        total_value += batch_loss_metrics[2]
                        total_policy_entropy += batch_loss_metrics[3]
                        total_value_pred_std += batch_loss_metrics[4]
                        total_target_value_std += batch_loss_metrics[5]
                        loss_metric_steps += 1
                        policy_correction_rank_objective_sum += policy_diagnostics['correction_rank_objective']
                        policy_ce_objective_sum += policy_diagnostics['policy_ce_objective']
                        value_primary_loss_total += policy_diagnostics['value_primary_loss']
                        value_scalar_aux_loss_total += policy_diagnostics['value_scalar_aux_loss']
                        value_search_consistency_loss_total += policy_diagnostics['value_search_consistency_loss']
                        consistency_contribution_total += policy_diagnostics['value_search_consistency_contribution']
                        policy_kl_total += policy_diagnostics['iteration_policy_kl_penalty']
                        wdl_kl_total += policy_diagnostics['iteration_wdl_kl_penalty']
                        for key in drift_totals:
                            drift_totals[key] += policy_diagnostics.get(key, 0.0)
                    policy_correction_rows += int(policy_diagnostics.get('correction_rows', 0) or 0)
                    policy_rows += int(policy_diagnostics.get('policy_rows', 0) or 0)
                    positive_weight_policy_rows += int(
                        policy_diagnostics.get('positive_weight_policy_rows', 0) or 0
                    )
                    policy_correction_loss_sum += float(
                        policy_diagnostics.get('correction_loss_sum', 0.0) or 0.0
                    )
                    policy_correction_rank_rows += int(
                        policy_diagnostics.get('correction_rank_rows', 0) or 0
                    )
                    policy_correction_rank_loss_sum += float(
                        policy_diagnostics.get('correction_rank_loss_sum', 0.0) or 0.0
                    )
                    current_correction_rank_weight = float(
                        policy_diagnostics.get(
                            'correction_rank_weight', current_correction_rank_weight
                        ) or 0.0
                    )
                    current_search_q_weight = float(
                        policy_diagnostics.get('search_q_weight', current_search_q_weight)
                        or 0.0
                    )
                    policy_correction_top1_correct += int(
                        policy_diagnostics.get('correction_top1_correct', 0) or 0
                    )
                    policy_effective_weight_sum += float(
                        policy_diagnostics.get('effective_weight_sum', 0.0) or 0.0
                    )
                    policy_correction_effective_weight_sum += float(
                        policy_diagnostics.get('correction_effective_weight_sum', 0.0) or 0.0
                    )
                    surprise_alpha = float(
                        policy_diagnostics.get('policy_surprise_effective_weight', 0.0) or 0.0
                    )
                    surprise_valid_rows = int(
                        policy_diagnostics.get('policy_surprise_valid_rows', 0) or 0
                    )
                    surprise_eligible_rows = int(
                        policy_diagnostics.get('policy_surprise_eligible_rows', 0) or 0
                    )
                    policy_surprise_effective_weight_sum += surprise_alpha
                    policy_surprise_active_steps += int(surprise_alpha > 0.0)
                    policy_surprise_valid_rows_total += surprise_valid_rows
                    policy_surprise_eligible_rows_total += surprise_eligible_rows
                    policy_surprise_kl_weighted_sum += (
                        float(policy_diagnostics.get('policy_surprise_mean_kl', 0.0) or 0.0)
                        * surprise_valid_rows
                    )
                    policy_surprise_max_weight_multiplier = max(
                        policy_surprise_max_weight_multiplier,
                        float(
                            policy_diagnostics.get(
                                'policy_surprise_max_weight_multiplier', 1.0
                            ) or 1.0
                        ),
                    )
                    bn_head_loss_weight_total += float(
                        policy_diagnostics.get('bn_head_loss_weight', 0.0) or 0.0
                    )
                    bn_policy_loss_total += float(
                        policy_diagnostics.get('bn_policy_loss', 0.0) or 0.0
                    )
                    bn_value_loss_total += float(
                        policy_diagnostics.get('bn_value_loss', 0.0) or 0.0
                    )
                    soft_policy_loss_total += float(
                        policy_diagnostics.get('soft_policy_loss', 0.0) or 0.0
                    )
                    soft_policy_main_loss_total += float(
                        policy_diagnostics.get('soft_policy_main_loss', 0.0) or 0.0
                    )
                    soft_policy_bn_loss_total += float(
                        policy_diagnostics.get('soft_policy_bn_loss', 0.0) or 0.0
                    )
                    soft_policy_valid_rows_total += int(
                        policy_diagnostics.get('soft_policy_valid_rows', 0) or 0
                    )
                    soft_policy_loss_weight_total += float(
                        policy_diagnostics.get('soft_policy_loss_weight', 0.0) or 0.0
                    )
                    soft_policy_temperature_total += float(
                        policy_diagnostics.get('soft_policy_temperature', 0.0) or 0.0
                    )
                    moves_left_loss_total += float(
                        policy_diagnostics.get('moves_left_loss', 0.0) or 0.0
                    )
                    search_q_loss_total += float(
                        policy_diagnostics.get('search_q_loss', 0.0) or 0.0
                    )
                    search_q_rows_total += int(
                        policy_diagnostics.get('search_q_rows', 0) or 0
                    )
                    search_q_abs_error_sum_total += float(
                        policy_diagnostics.get('search_q_abs_error_sum', 0.0) or 0.0
                    )
                    value_rows_total += int(policy_diagnostics.get('value_rows', 0) or 0)
                    value_pred_sum_total += float(
                        policy_diagnostics.get('value_pred_sum', 0.0) or 0.0
                    )
                    value_target_sum_total += float(
                        policy_diagnostics.get('value_target_sum', 0.0) or 0.0
                    )
                    root_q_rows_total += int(policy_diagnostics.get('root_q_rows', 0) or 0)
                    root_q_pred_sum_total += float(
                        policy_diagnostics.get('root_q_pred_sum', 0.0) or 0.0
                    )
                    root_q_target_sum_total += float(
                        policy_diagnostics.get('root_q_target_sum', 0.0) or 0.0
                    )
                    root_q_abs_error_sum_total += float(
                        policy_diagnostics.get('root_q_abs_error_sum', 0.0) or 0.0
                    )
                    root_q_error_sum_total += float(
                        policy_diagnostics.get('root_q_error_sum', 0.0) or 0.0
                    )
                    root_q_pred_sq_sum_total += float(
                        policy_diagnostics.get('root_q_pred_sq_sum', 0.0) or 0.0
                    )
                    root_q_target_sq_sum_total += float(
                        policy_diagnostics.get('root_q_target_sq_sum', 0.0) or 0.0
                    )
                    root_q_cross_sum_total += float(
                        policy_diagnostics.get('root_q_cross_sum', 0.0) or 0.0
                    )
                    wdl_pred_sums_total += np.asarray(
                        policy_diagnostics.get('wdl_pred_sums', [0.0, 0.0, 0.0]),
                        dtype=np.float64,
                    )
                    wdl_target_sums_total += np.asarray(
                        policy_diagnostics.get('wdl_target_sums', [0.0, 0.0, 0.0]),
                        dtype=np.float64,
                    )
                    wdl_brier_sum_total += float(
                        policy_diagnostics.get('wdl_brier_sum', 0.0) or 0.0
                    )
                    wdl_ece_counts_total += np.asarray(
                        policy_diagnostics.get('wdl_ece_counts', [0] * 10),
                        dtype=np.int64,
                    )
                    wdl_ece_confidence_sums_total += np.asarray(
                        policy_diagnostics.get('wdl_ece_confidence_sums', [0.0] * 10),
                        dtype=np.float64,
                    )
                    wdl_ece_correct_sums_total += np.asarray(
                        policy_diagnostics.get('wdl_ece_correct_sums', [0.0] * 10),
                        dtype=np.float64,
                    )
                    for phase_name, phase_stats in dict(
                        policy_diagnostics.get('value_phase_wdl', {}) or {}
                    ).items():
                        if phase_name not in value_phase_wdl_totals:
                            continue
                        value_phase_wdl_totals[phase_name]['rows'] += int(
                            phase_stats.get('rows', 0) or 0
                        )
                        value_phase_wdl_totals[phase_name]['draw_pred_sum'] += float(
                            phase_stats.get('draw_pred_sum', 0.0) or 0.0
                        )
                        value_phase_wdl_totals[phase_name]['draw_target_sum'] += float(
                            phase_stats.get('draw_target_sum', 0.0) or 0.0
                        )
                    step_grad_norm = float(
                        policy_diagnostics.get('total_grad_norm', 0.0) or 0.0
                    )
                    if not no_active_objective and math.isfinite(step_grad_norm):
                        grad_total_norm_sum += step_grad_norm
                        grad_norm_valid_steps += 1
                        grad_total_norm_max = max(grad_total_norm_max, step_grad_norm)
                    grad_clip_scale_sum += float(
                        policy_diagnostics.get('grad_clip_scale', 1.0) or 0.0
                    )
                    grad_clipped_steps += int(
                        policy_diagnostics.get('grad_was_clipped', 0) or 0
                    )
                    if batch_index == 0:
                        gradient_probe_metrics = dict(policy_diagnostics)
                del iteration_reference
                averaged_snapshots = weight_average.finish()
                for parameter in frozen_parameters:
                    parameter.requires_grad_(True)
                del frozen_parameters, step_config
                if correction_audit_batch is not None:
                    correction_audit_after = _evaluate_correction_audit(correction_audit_batch)
                if general_holdout_batch is not None:
                    general_holdout_after = _evaluate_correction_audit(
                        general_holdout_batch, collect_wdl_calibration=True,
                    )
                holdout_corrections = (
                    np.isin(general_holdout_indices, eligible_audit_indices)
                    if general_holdout_batch is not None else None
                )
                iteration_holdout_metrics = holdout_metrics(
                    general_holdout_before,
                    general_holdout_after,
                    noncorrection_mask=~holdout_corrections if holdout_corrections is not None else None,
                )
                holdout_game_ids = (
                    holdout_replay_buffer.game_ids_for_indices(general_holdout_indices)
                    if general_holdout_batch is not None else None
                )
                iteration_policy_transfer = holdout_policy_transfer(
                    general_holdout_before, general_holdout_after,
                    general_holdout_batch, holdout_corrections,
                    game_ids=holdout_game_ids,
                )
                next_trunk_factor = update_backbone_factor(
                    optimizer, iteration_policy_transfer if (
                        loss_metric_steps and not value_warmup and current_policy_loss_weight > 0
                    ) else {}, enabled=dynamic_lr,
                )
                if dynamic_lr and not value_warmup:
                    iteration_notes.append(
                        f"Backbone LR {current_lr * trunk_factor:.3g} "
                        f"(x{trunk_factor:.3f}, next x{next_trunk_factor:.3f})"
                    )
                if general_holdout_batch is not None:
                    brier_change = holdout_brier_change(
                        general_holdout_before, general_holdout_after, holdout_game_ids,
                    )
                    if calibrated_holdout is not None:
                        optimizer_brier_change = holdout_brier_change(
                            calibrated_holdout, general_holdout_after, holdout_game_ids,
                        )
                        il_wdl_calibration['holdout_optimizer_brier_change'] = optimizer_brier_change
                del general_holdout_batch
                if previous_correction_audit_batch is not None:
                    correction_audit_previous_now = _evaluate_correction_audit(
                        previous_correction_audit_batch
                    )
                iteration_correction_audit_metrics = correction_audit_metrics(
                    correction_audit_before,
                    correction_audit_after,
                    previous_after=previous_correction_audit_after,
                    previous_now=correction_audit_previous_now,
                )
                trained_after = (
                    _evaluate_correction_audit(replay_buffer.sample_from_indices(trained_indices))
                    if trained_before is not None else None
                )
                iteration_correction_audit_metrics.update(trained_correction_metrics(
                    trained_before, trained_after, applied_recent[trained_indices],
                ))
                iteration_correction_audit_metrics.update({
                    'correction_audit_candidate_rows': correction_audit_candidate_rows,
                    'correction_audit_eligible_rows': correction_audit_eligible_rows,
                    'correction_audit_correction_fraction': correction_audit_correction_fraction,
                    'correction_audit_coverage': correction_audit_coverage,
                })
                previous_correction_audit_batch = correction_audit_batch
                previous_correction_audit_after = correction_audit_after
                replay_quality_stats['train_applied_draw_ratio'] = (
                    applied_draws / positions_added if positions_added else None
                )
                exposure = {
                    **replay_buffer.training_exposure_stats(np.flatnonzero(selected_recent_unique)),
                    'budget_before_training': budget_stats,
                    'version_weight': version_strength,
                    'replay_run_id': archive_key,
                    'versions': version_stats.summary(),
                    'fresh_policy_corrections': {
                        'eligible_unique': int(fresh_corrections.size),
                        'planned_unique': int(planned_corrections.size),
                        'applied_unique': int(np.count_nonzero(applied_recent[fresh_corrections])),
                    },
                    'value_search_consistency': {
                        'weight': float(rl_cfg.get('value_search_consistency_loss_weight', 0.0)),
                        'mean_loss_contribution': (
                            consistency_contribution_total / loss_metric_steps if loss_metric_steps else None
                        ),
                        'applied_steps': loss_metric_steps,
                    },
                    'iteration_kl': {
                        'policy_weight': rl_cfg.get('iteration_policy_kl_weight', 0.0),
                        'wdl_weight': rl_cfg.get('iteration_wdl_kl_weight', 0.0),
                        'mean_policy_penalty': policy_kl_total / loss_metric_steps if loss_metric_steps else None,
                        'mean_wdl_penalty': wdl_kl_total / loss_metric_steps if loss_metric_steps else None,
                    },
                    'holdout_policy_transfer': iteration_policy_transfer,
                    'policy_drift': {
                        'backbone_lr_factor': trunk_factor,
                        'next_backbone_lr_factor': next_trunk_factor,
                        'adaptive_policy_protection': rl_cfg.get('adaptive_policy_protection', 0.0),
                        'actor_version': actor_version,
                        'learner_version': iteration,
                        'retention_weight': rl_cfg.get('policy_retention_weight', 0.0),
                        'stale_discount': rl_cfg.get('policy_stale_discount', 0.0),
                        **drift_totals,
                        'mean_absolute_change': (
                            drift_totals['drift_sum'] / drift_totals['drift_rows']
                            if drift_totals['drift_rows'] else None
                        ),
                        'older_mean_absolute_change': (
                            drift_totals['older_drift_sum'] / drift_totals['older_rows']
                            if drift_totals['older_rows'] else None
                        ),
                    },
                    'il_wdl_calibration': il_wdl_calibration,
                    'holdout_brier_change': brier_change,
                    'holdout_wdl_calibration': {
                        'before': general_holdout_before.wdl_calibration if general_holdout_before else None,
                        'after': general_holdout_after.wdl_calibration if general_holdout_after else None,
                    },
                    'correction_transfer_by_budget': {
                        'nominal_simulations': int(rl_cfg['mcts_simulations']),
                        'correction_confidence_weight': float(
                            rl_cfg.get('correction_confidence_weight', 0.0)
                        ),
                        'trained': correction_transfer_by_budget(
                            trained_before, trained_after,
                            replay_buffer.effective_search_counts(trained_indices),
                            int(rl_cfg['mcts_simulations']), applied=applied_recent[trained_indices],
                        ),
                        'holdout': correction_transfer_by_budget(
                            correction_audit_before, correction_audit_after,
                            holdout_replay_buffer.effective_search_counts(audit_indices),
                            int(rl_cfg['mcts_simulations']),
                        ),
                    },
                    'fresh_applied_draws': applied_fresh_draws,
                    'fresh_applied_fraction': (
                        applied_fresh_draws / applied_draws if applied_draws else None
                    ),
                    'fresh_draws_per_added_position': (
                        applied_fresh_draws / positions_added if positions_added else None
                    ),
                    'tensor_storage_bytes': replay_rotation_after['tensor_storage_bytes'],
                    'champion': champion_replay_buffer.training_exposure_stats(),
                    'champion_tensor_storage_bytes': champion_replay_buffer.storage_rotation_stats()['tensor_storage_bytes'],
                }
                replay_quality_stats['train_exposures_json'] = json.dumps(exposure, sort_keys=True)
                if total_train_steps and not loss_metric_steps:
                    if inactive_objective_skips == total_train_steps:
                        raise ValueError(
                            "RL iteration has no active loss with eligible training targets."
                        )
                    raise FloatingPointError(
                        "RL iteration has no successful optimizer step with finite loss metrics"
                    )
                loss_metric_denominator = max(loss_metric_steps, 1)
                avg_policy = total_policy / loss_metric_denominator
                avg_value = total_value / loss_metric_denominator
                avg_loss = total_loss / loss_metric_denominator
                avg_policy_entropy = total_policy_entropy / loss_metric_denominator
                avg_value_pred_std = total_value_pred_std / loss_metric_denominator
                avg_target_value_std = total_target_value_std / loss_metric_denominator
                if sample_age_batches:
                    sample_ages = np.concatenate(sample_age_batches).astype(np.float32, copy=False)
                    sample_age_avg = float(np.mean(sample_ages))
                    sample_age_p10 = float(np.percentile(sample_ages, 10))
                    sample_age_p50 = float(np.percentile(sample_ages, 50))
                    sample_age_p90 = float(np.percentile(sample_ages, 90))
                    sample_age_new_fraction = float(np.mean(sample_ages <= 0.0))
                    sample_age_le1_fraction = float(np.mean(sample_ages <= 1.0))
                    del sample_ages
                if recent_sample_age_batches:
                    recent_sample_ages = np.concatenate(recent_sample_age_batches).astype(
                        np.float32, copy=False
                    )
                    recent_sample_age_avg = float(np.mean(recent_sample_ages))
                    recent_sample_age_p50 = float(np.percentile(recent_sample_ages, 50))
                    recent_sample_age_p90 = float(np.percentile(recent_sample_ages, 90))
                    recent_sample_age_new_fraction = float(np.mean(recent_sample_ages <= 0.0))
                    recent_sample_age_le1_fraction = float(np.mean(recent_sample_ages <= 1.0))
                    del recent_sample_ages
                if champion_sample_age_batches:
                    champion_sample_ages = np.concatenate(champion_sample_age_batches).astype(
                        np.float32, copy=False
                    )
                    champion_sample_age_avg = float(np.mean(champion_sample_ages))
                    champion_sample_age_p50 = float(np.percentile(champion_sample_ages, 50))
                    champion_sample_age_p90 = float(np.percentile(champion_sample_ages, 90))
                    del champion_sample_ages
                del sample_age_batches, recent_sample_age_batches, champion_sample_age_batches

                # Compute metrics
                train_metrics = metrics_calc.compute()
                value_prediction_mean = (
                    value_pred_sum_total / float(value_rows_total)
                    if value_rows_total > 0 else 0.0
                )
                value_target_mean = (
                    value_target_sum_total / float(value_rows_total)
                    if value_rows_total > 0 else 0.0
                )
                if root_q_rows_total > 0:
                    root_q_n = float(root_q_rows_total)
                    root_q_pred_mean = root_q_pred_sum_total / root_q_n
                    root_q_target_mean = root_q_target_sum_total / root_q_n
                    root_q_cov = (
                        root_q_cross_sum_total / root_q_n
                        - root_q_pred_mean * root_q_target_mean
                    )
                    root_q_pred_var = max(
                        0.0,
                        root_q_pred_sq_sum_total / root_q_n - root_q_pred_mean ** 2,
                    )
                    root_q_target_var = max(
                        0.0,
                        root_q_target_sq_sum_total / root_q_n - root_q_target_mean ** 2,
                    )
                    root_q_corr_denom = math.sqrt(root_q_pred_var * root_q_target_var)
                    value_root_q_correlation = (
                        root_q_cov / root_q_corr_denom
                        if root_q_corr_denom > 1e-12 else 0.0
                    )
                else:
                    root_q_pred_mean = 0.0
                    root_q_target_mean = 0.0
                    value_root_q_correlation = 0.0
                wdl_rows_total = int(round(float(wdl_target_sums_total.sum())))
                wdl_ece = 0.0
                if wdl_rows_total > 0:
                    for bin_idx, bin_count in enumerate(wdl_ece_counts_total):
                        if int(bin_count) <= 0:
                            continue
                        bin_confidence = (
                            wdl_ece_confidence_sums_total[bin_idx] / float(bin_count)
                        )
                        bin_accuracy = (
                            wdl_ece_correct_sums_total[bin_idx] / float(bin_count)
                        )
                        wdl_ece += (
                            float(bin_count) / float(wdl_rows_total)
                        ) * abs(bin_accuracy - bin_confidence)
                phase_wdl_metrics = {}
                for phase_name, phase_stats in value_phase_wdl_totals.items():
                    phase_rows = int(phase_stats['rows'])
                    phase_wdl_metrics[f'value_draw_probability_{phase_name}'] = (
                        phase_stats['draw_pred_sum'] / float(phase_rows)
                        if phase_rows > 0 else 0.0
                    )
                    phase_wdl_metrics[f'value_draw_target_fraction_{phase_name}'] = (
                        phase_stats['draw_target_sum'] / float(phase_rows)
                        if phase_rows > 0 else 0.0
                    )
                train_metrics.update({
                    'policy_correction_rank_weight': float(current_correction_rank_weight),
                    'policy_surprise_weight': float(
                        config['reinforcement_learning'].get('policy_surprise_weight', 0.0)
                    ),
                    'policy_surprise_effective_weight': (
                        policy_surprise_effective_weight_sum / float(total_train_steps)
                    ),
                    'policy_surprise_active_step_fraction': (
                        float(policy_surprise_active_steps) / float(total_train_steps)
                    ),
                    'policy_surprise_coverage': (
                        policy_surprise_valid_rows_total
                        / float(policy_surprise_eligible_rows_total)
                        if policy_surprise_eligible_rows_total > 0 else 0.0
                    ),
                    'policy_surprise_mean_kl': (
                        policy_surprise_kl_weighted_sum
                        / float(policy_surprise_valid_rows_total)
                        if policy_surprise_valid_rows_total > 0 else 0.0
                    ),
                    'policy_surprise_max_weight_multiplier': (
                        policy_surprise_max_weight_multiplier
                    ),
                    'search_q_weight': float(current_search_q_weight),
                    'policy_correction_loss': (
                        policy_correction_loss_sum / float(policy_correction_rows)
                        if policy_correction_rows > 0
                        else 0.0
                    ),
                    'policy_correction_rank_loss': (
                        policy_correction_rank_loss_sum
                        / float(policy_correction_rank_rows)
                        if policy_correction_rank_rows > 0
                        else 0.0
                    ),
                    'policy_correction_rank_objective': (
                        policy_correction_rank_objective_sum / loss_metric_denominator
                    ),
                    'policy_correction_rank_contribution': (
                        float(current_correction_rank_weight)
                        * policy_correction_rank_objective_sum
                        / loss_metric_denominator
                    ),
                    'policy_correction_rank_to_ce_ratio': (
                        float(current_correction_rank_weight)
                        * policy_correction_rank_objective_sum
                        / max(policy_ce_objective_sum, 1.0e-12)
                    ),
                    'policy_correction_top1_acc': (
                        float(policy_correction_top1_correct) / float(policy_correction_rows)
                        if policy_correction_rows > 0
                        else 0.0
                    ),
                    'policy_correction_fraction': (
                        float(policy_correction_rows) / float(policy_rows)
                        if policy_rows > 0
                        else 0.0
                    ),
                    'policy_correction_weight_share': (
                        policy_correction_effective_weight_sum / policy_effective_weight_sum
                        if policy_effective_weight_sum > 0.0
                        else 0.0
                    ),
                    'value_primary_loss': value_primary_loss_total / loss_metric_denominator,
                    'value_scalar_aux_loss': (
                        value_scalar_aux_loss_total / loss_metric_denominator
                    ),
                    'value_search_consistency_loss': (
                        value_search_consistency_loss_total / loss_metric_denominator
                    ),
                    # Existing policy/value metrics remain the deployment-head
                    # losses returned by train_on_batch_rl. These additional
                    # scalars expose the training-only BN/soft-policy branches.
                    'bn_head_loss_weight': (
                        bn_head_loss_weight_total / float(total_train_steps)
                    ),
                    'bn_policy_head_loss_weight': policy_diagnostics.get('bn_policy_head_loss_weight', 0.0),
                    'main_policy_head_loss_weight': policy_diagnostics.get('main_policy_head_loss_weight', 1.0),
                    'bn_value_head_loss_weight': policy_diagnostics.get('bn_value_head_loss_weight', 0.0),
                    'main_value_head_loss_weight': policy_diagnostics.get('main_value_head_loss_weight', 1.0),
                    'bn_policy_loss': (
                        bn_policy_loss_total / float(total_train_steps)
                    ),
                    'bn_value_loss': (
                        bn_value_loss_total / float(total_train_steps)
                    ),
                    'soft_policy_loss': (
                        soft_policy_loss_total / float(total_train_steps)
                    ),
                    'soft_policy_main_loss': (
                        soft_policy_main_loss_total / float(total_train_steps)
                    ),
                    'soft_policy_bn_loss': (
                        soft_policy_bn_loss_total / float(total_train_steps)
                    ),
                    'soft_policy_valid_rows': int(soft_policy_valid_rows_total),
                    'soft_policy_valid_fraction': (
                        float(soft_policy_valid_rows_total) / float(max(1, policy_rows))
                    ),
                    'soft_policy_loss_weight': (
                        soft_policy_loss_weight_total / float(total_train_steps)
                    ),
                    'soft_policy_temperature': (
                        soft_policy_temperature_total / float(total_train_steps)
                    ),
                    'moves_left_loss': moves_left_loss_total / float(total_train_steps),
                    'search_q_loss': search_q_loss_total / float(total_train_steps),
                    'search_q_coverage': (
                        float(search_q_rows_total) / float(max(1, value_rows_total))
                    ),
                    'search_q_mae': (
                        search_q_abs_error_sum_total / float(search_q_rows_total)
                        if search_q_rows_total > 0 else 0.0
                    ),
                    'value_prediction_mean': value_prediction_mean,
                    'value_target_mean': value_target_mean,
                    'value_mean_bias': value_prediction_mean - value_target_mean,
                    'value_root_q_pred_mean': root_q_pred_mean,
                    'value_root_q_target_mean': root_q_target_mean,
                    'value_root_q_bias': (
                        root_q_error_sum_total / float(root_q_rows_total)
                        if root_q_rows_total > 0 else 0.0
                    ),
                    'value_root_q_mae': (
                        root_q_abs_error_sum_total / float(root_q_rows_total)
                        if root_q_rows_total > 0 else 0.0
                    ),
                    'value_root_q_correlation': value_root_q_correlation,
                    'value_wdl_brier': (
                        wdl_brier_sum_total / float(wdl_rows_total)
                        if wdl_rows_total > 0 else 0.0
                    ),
                    'value_wdl_ece': wdl_ece,
                    'value_pred_win_probability': (
                        wdl_pred_sums_total[0] / float(wdl_rows_total)
                        if wdl_rows_total > 0 else 0.0
                    ),
                    'value_pred_draw_probability': (
                        wdl_pred_sums_total[1] / float(wdl_rows_total)
                        if wdl_rows_total > 0 else 0.0
                    ),
                    'value_pred_loss_probability': (
                        wdl_pred_sums_total[2] / float(wdl_rows_total)
                        if wdl_rows_total > 0 else 0.0
                    ),
                    'value_target_win_fraction': (
                        wdl_target_sums_total[0] / float(wdl_rows_total)
                        if wdl_rows_total > 0 else 0.0
                    ),
                    'value_target_draw_fraction': (
                        wdl_target_sums_total[1] / float(wdl_rows_total)
                        if wdl_rows_total > 0 else 0.0
                    ),
                    'value_target_loss_fraction': (
                        wdl_target_sums_total[2] / float(wdl_rows_total)
                        if wdl_rows_total > 0 else 0.0
                    ),
                    'grad_total_norm': grad_total_norm_sum / float(max(grad_norm_valid_steps, 1)),
                    'grad_total_norm_max': (
                        grad_total_norm_max if grad_norm_valid_steps else None
                    ),
                    'grad_skipped_steps': unstable_gradient_skips,
                    'grad_no_active_objective_steps': inactive_objective_skips,
                    'grad_clip_fraction': float(grad_clipped_steps) / float(max(1, total_train_steps - inactive_objective_skips)),
                    'grad_clip_scale_mean': grad_clip_scale_sum / float(max(1, total_train_steps - inactive_objective_skips)),
                    'grad_backbone_norm': float(gradient_probe_metrics.get('grad_backbone_norm', 0.0) or 0.0),
                    'grad_policy_head_norm': float(gradient_probe_metrics.get('grad_policy_head_norm', 0.0) or 0.0),
                    'grad_value_head_norm': float(gradient_probe_metrics.get('grad_value_head_norm', 0.0) or 0.0),
                    'grad_backbone_rms': float(gradient_probe_metrics.get('grad_backbone_rms', 0.0) or 0.0),
                    'grad_policy_head_rms': float(gradient_probe_metrics.get('grad_policy_head_rms', 0.0) or 0.0),
                    'grad_value_head_rms': float(gradient_probe_metrics.get('grad_value_head_rms', 0.0) or 0.0),
                    'grad_policy_probe_norm': float(gradient_probe_metrics.get('policy_probe_norm', 0.0) or 0.0),
                    'grad_value_probe_norm': float(gradient_probe_metrics.get('value_probe_norm', 0.0) or 0.0),
                    'grad_policy_value_cosine': float(gradient_probe_metrics.get('policy_value_cosine', 0.0) or 0.0),
                    **{k: v for k, v in gradient_probe_metrics.items() if k.startswith('grad_component_')},
                    **iteration_correction_audit_metrics,
                    **iteration_holdout_metrics,
                    **phase_wdl_metrics,
                })

            else:
                avg_loss = avg_policy = avg_value = 0
                train_metrics = {}
                positive_weight_policy_rows = 0
                policy_correction_rows = 0
                policy_rows = 0
            train_metrics.update(updates.summary(
                warmup=value_warmup, planned=total_train_steps,
                draws=applied_draws, fresh=applied_fresh_draws,
            ))
            train_metrics.update(audit_signals(exposure))
            train_metrics.update(replay_signals(exposure))
            train_metrics.update(
                selfplay_actor=actor_name, actor_version=actor_version,
                learner_version_before=iteration, best_iteration_before=int(best_iteration),
                policy_loss_weight=current_policy_loss_weight,
                averaged_snapshots=averaged_snapshots,
                train_policy_entropy=avg_policy_entropy if updates.applied else None,
            )
            train_metrics.update(
                _policy_correction_fractions(
                    policy_rows=policy_rows,
                    positive_weight_policy_rows=positive_weight_policy_rows,
                    correction_rows=policy_correction_rows,
                )
            )
            if sample_age_avg is not None:
                replay_quality_stats['sample_age_avg'] = sample_age_avg
                replay_quality_stats['sample_age_p10'] = sample_age_p10
                replay_quality_stats['sample_age_p50'] = sample_age_p50
                replay_quality_stats['sample_age_p90'] = sample_age_p90
                replay_quality_stats['sample_age_new_fraction'] = sample_age_new_fraction
                replay_quality_stats['sample_age_le1_fraction'] = sample_age_le1_fraction
            if recent_sample_age_avg is not None:
                replay_quality_stats['recent_sample_age_avg'] = recent_sample_age_avg
                replay_quality_stats['recent_sample_age_p50'] = recent_sample_age_p50
                replay_quality_stats['recent_sample_age_p90'] = recent_sample_age_p90
                replay_quality_stats['recent_sample_age_new_fraction'] = recent_sample_age_new_fraction
                replay_quality_stats['recent_sample_age_le1_fraction'] = recent_sample_age_le1_fraction
            if champion_sample_age_avg is not None:
                replay_quality_stats['champion_sample_age_avg'] = champion_sample_age_avg
                replay_quality_stats['champion_sample_age_p50'] = champion_sample_age_p50
                replay_quality_stats['champion_sample_age_p90'] = champion_sample_age_p90
            _finish_stage('train')
            if iteration_stage_times['train'] > 0:
                train_metrics['train_samples_per_sec'] = applied_draws / iteration_stage_times['train']

            capture_initial_champion = bool(
                champion_bootstrap_due and len(champion_replay_buffer) <= 0
            )
            if capture_initial_champion or champion_capture_due:
                # The targets came from a snapshot identical to best. Delay the
                # copy until after training so the producing iteration does not
                # oversample duplicates from its own rolling replay rows.
                champion_rows_added = _refresh_champion_replay_snapshot(
                    replay_buffer,
                    champion_replay_buffer,
                    iteration + 1,
                )
                if champion_capture_due:
                    champion_replay_capture_iteration = None
                if champion_rows_added > 0:
                    champion_replay_refresh_iteration = int(iteration + 1)
                    replay_quality_stats['champion_replay_size'] = int(
                        len(champion_replay_buffer)
                    )
                    replay_quality_stats['champion_replay_added'] = int(
                        champion_rows_added
                    )
                    capture_label = (
                        "promoted best"
                        if champion_capture_due
                        else "initial best"
                    )
                    iteration_notes.append(
                        f"champion replay captured from exact {capture_label} self-play: "
                        f"{len(champion_replay_buffer):,} positions; active next iteration"
                    )
                elif champion_capture_due:
                    iteration_notes.append(
                        "champion replay capture failed: no positions from scheduled iteration"
                    )

            _finish_stage('replay')
            # Count unique accepted targets in successful optimizer steps only.
            trained_refreshes = (
                sum(1 for idx in refreshed_indices if applied_recent[idx])
                if applied_recent is not None else 0
            )
            reanalyse_stats['trained_unique'] = trained_refreshes
            reanalyse_stats['trained_fraction'] = (
                trained_refreshes / len(refreshed_indices) if refreshed_indices else None
            )
            replay_quality_stats['reanalyse_log_json'] = json.dumps(reanalyse_stats, sort_keys=True)
            replay_quality_stats['reanalyse_selected'] = int(
                reanalyse_stats.get('selected', 0) or 0
            )
            replay_quality_stats['reanalyse_updated'] = int(
                reanalyse_stats.get('updated', 0) or 0
            )
            for key in (
                'reanalyse_simulations_mean',
                'reanalyse_simulations_min',
                'reanalyse_simulations_max',
            ):
                replay_quality_stats[key] = reanalyse_stats.get(key)
            replay_quality_stats['reanalyse_skipped'] = int(
                reanalyse_stats.get('skipped', 0) or 0
            )
            replay_quality_stats['reanalyse_eligible_rows'] = int(
                reanalyse_stats.get('eligible_rows', 0) or 0
            )
            replay_quality_stats['reanalyse_selected_target_age_mean'] = float(
                reanalyse_stats.get('selected_target_age_mean', 0.0) or 0.0
            )
            replay_quality_stats['reanalyse_selected_actor_kl_mean'] = float(
                reanalyse_stats.get('selected_actor_kl_mean', 0.0) or 0.0
            )
            replay_quality_stats['reanalyse_selected_actor_kl_coverage'] = float(
                reanalyse_stats.get('selected_actor_kl_coverage', 0.0) or 0.0
            )
            reanalyse_updated_count = int(reanalyse_stats.get('updated', 0) or 0)
            replay_quality_stats['reanalyse_correction_fraction'] = (
                float(reanalyse_stats.get('corrections', 0) or 0)
                / float(reanalyse_updated_count)
                if reanalyse_updated_count > 0 else None
            )
            selfplay_stats = dict(selfplay_stats or {})
            selfplay_stats['policy_target_sample_count'] = int(
                selfplay_stats.get('policy_target_sample_count', 0) or 0
            ) + int(reanalyse_stats.get('policy_target_sample_count', 0) or 0)
            selfplay_stats['policy_target_challenge_delta_intervention_count'] = int(
                selfplay_stats.get('policy_target_challenge_delta_intervention_count', 0) or 0
            ) + int(
                reanalyse_stats.get(
                    'policy_target_challenge_delta_intervention_count', 0
                ) or 0
            )
            selfplay_stats['policy_target_challenge_delta_intervention_rate'] = (
                float(selfplay_stats['policy_target_challenge_delta_intervention_count'])
                / float(max(1, selfplay_stats['policy_target_sample_count']))
            )
            if int(reanalyse_stats.get('updated', 0) or 0) > 0:
                iteration_notes.append(
                    "reanalyse: "
                    f"{int(reanalyse_stats['updated'])}/{int(reanalyse_stats['selected'])} stale targets "
                    f"@{float(reanalyse_stats['reanalyse_simulations_mean']):.1f} mean sims in "
                    f"{float(reanalyse_stats.get('seconds', 0.0)):.1f}s, "
                    f"{trained_refreshes} used in optimizer steps"
                )
            elif reanalyse_stats.get('reason') not in {'cadence', 'disabled', 'below_fraction'}:
                iteration_notes.append(f"reanalyse skipped: {reanalyse_stats.get('reason')}")

            # Evaluation
            score_rate = None
            true_win_rate = None
            eval_stage = None
            eval_games_total = None
            eval_wins = eval_draws = eval_losses = eval_unresolved = None
            score_lower_bound = None
            anchor_score_rate = None
            anchor_score_lower_bound = None
            anchor_eval_games_total = None
            anchor_true_win_rate = None
            anchor_wins = anchor_draws = anchor_losses = None
            anchor_no_mcts_games_total = None
            anchor_no_mcts_score_rate = None
            anchor_no_mcts_score_lower_bound = None
            anchor_no_mcts_stats = None
            anchor_mcts_no_mcts_gap = None
            anchor_gate_failed = False
            estimated_elo = None
            no_mcts_score_rate = None
            no_mcts_stats = None
            no_mcts_games_total = None
            no_mcts_true_win_rate = None
            no_mcts_draw_rate = None
            no_mcts_loss_rate = None
            no_mcts_wins = no_mcts_draws = no_mcts_losses = no_mcts_unresolved = None
            eval_mcts_candidate_metrics = _eval_mcts_move_metrics(None, 'model1')
            eval_mcts_reference_metrics = _eval_mcts_move_metrics(None, 'model2')
            eval_infrastructure_failed = False
            eval_infrastructure_error = None
            promotion_confirmation_result = None
            paired_arena_result = None
            promoted_best_this_iter = False
            iteration_number = iteration + 1
            # Raw-NN matches are periodic diagnostics; they do not select or
            # promote models in the paired arena protocol.
            should_run_no_mcts_eval = _raw_nn_evaluation_is_scheduled(
                iteration_number=iteration_number,
                cadence=no_mcts_eval_every,
                enabled=no_mcts_eval_enabled,
            )
            if should_run_no_mcts_eval:
                regular_eval_t0 = _start_eval_substage()
                model.eval()
                if device.type == 'cuda' and torch.cuda.is_available():
                    with contextlib.suppress(Exception):
                        torch.cuda.empty_cache()
                no_mcts_stats = _evaluate_models_no_mcts_with_paired_scores(
                    model,
                    best_model,
                    config,
                    device,
                    no_mcts_eval_games,
                    use_fixed_openings=bool(rl_cfg.get('eval_no_mcts_use_fixed_openings', True)),
                )
                (
                    no_mcts_score_rate,
                    no_mcts_true_win_rate,
                    no_mcts_draw_rate,
                    no_mcts_loss_rate,
                    no_mcts_wins,
                    no_mcts_draws,
                    no_mcts_losses,
                    no_mcts_unresolved,
                    no_mcts_games_total,
                ) = _raw_eval_metric_values(no_mcts_stats)
                _finish_eval_substage('regular_eval', regular_eval_t0)
            # Evaluate the value-only candidate before the first joint update.
            should_run_mcts_eval = (
                iteration_number % eval_every == 0
                or iteration_number == value_warmup_iterations
            )
            until_mcts_eval = eval_every - (iteration_number % eval_every)
            if iteration_number < value_warmup_iterations:
                until_mcts_eval = min(until_mcts_eval, value_warmup_iterations - iteration_number)
            train_metrics.update(
                mcts_eval_scheduled=int(should_run_mcts_eval),
                nn_eval_scheduled=int(should_run_no_mcts_eval),
                mcts_eval_in_iterations=until_mcts_eval,
            )
            if should_run_mcts_eval:
                promotion_eval_t0 = _start_eval_substage()
                eval_subject_model = model
                eval_game_index_offset = 0
                eval_subject_model.eval()
                if device.type == 'cuda' and torch.cuda.is_available():
                    with contextlib.suppress(Exception):
                        torch.cuda.empty_cache()
                funnel_runtime_games = arena_batch_games if paired_promotion else min(
                    games
                    for games in (
                        funnel_preliminary_games,
                        funnel_medium_games,
                        funnel_advanced_games,
                    )
                    if games > 0
                )
                try:
                    eval_runtime, promotion_eval_t0 = _prepare_eval_runtime(
                        eval_subject_model,
                        best_model,
                        config,
                        funnel_runtime_games,
                        promotion_eval_t0,
                    )
                    if paired_promotion:
                        try:
                            arena_capacity = promotion_holdout_root_status(
                                reserved_indices=confirmation_reserved_indices,
                                preferred_start_index=confirmation_suite_offset,
                                paired_config=config,
                            )
                            available_arena_roots = int(
                                arena_capacity.get('remaining_roots', 0)
                            )
                            if available_arena_roots < 2:
                                raise RuntimeError(
                                    'promotion holdout roots exhausted: fewer than '
                                    'two eligible roots remain for paired evidence'
                                )
                            arena_root_count = min(
                                arena_max_games // 2,
                                available_arena_roots,
                            )
                            arena_game_limit = arena_root_count * 2
                            arena_batch_limit = min(arena_batch_games, arena_game_limit)
                            arena_reservation = reserve_promotion_holdout_roots(
                                run_identity=candidate_archive.run_identity,
                                attempt_index=iteration_number, mode='paired_sprt',
                                count=arena_root_count,
                                paired_config=config,
                                reserved_indices=confirmation_reserved_indices,
                                preferred_start_index=confirmation_suite_offset,
                            )
                        except RuntimeError as exc:
                            error_text = str(exc).lower()
                            if not (
                                'holdout exhausted' in error_text
                                or 'holdout roots exhausted' in error_text
                            ):
                                raise
                            eval_stats = _empty_eval_stats()
                            paired_arena_result = {'status': 'unavailable', 'reason': str(exc)}
                        else:
                            try:
                                eval_stats, paired_arena_result = _run_paired_promotion_arena(
                                    eval_subject_model, best_model, config, device,
                                    reservation=arena_reservation, simulations=arena_simulations,
                                    batch_games=arena_batch_limit, max_games=arena_game_limit,
                                    seed=int(config.get('seed', 490050)) + iteration_number,
                                    central_runtime=eval_runtime,
                                )
                            finally:
                                try:
                                    arena_status = (paired_arena_result or {}).get('status')
                                    finish_promotion_holdout_reservation(
                                        arena_reservation['token'],
                                        state=(
                                            'completed'
                                            if arena_status in {'accept', 'reject', 'inconclusive'}
                                            else 'failed_or_aborted'
                                        ),
                                        detail=paired_arena_result,
                                    )
                                except Exception as exc:
                                    iteration_notes.append(f'Paired arena ledger outcome could not be recorded ({exc})')
                        eval_stage = f"arena:{paired_arena_result['status']}"
                        train_metrics.update(arena_signals(paired_arena_result))
                        train_metrics['promotion_arena_json'] = json.dumps(paired_arena_result, sort_keys=True)
                    else:
                        eval_stats, eval_stage = _evaluate_models_funnel(
                            model=eval_subject_model,
                            best_model=best_model,
                            config=config,
                            device=device,
                            preliminary_games=funnel_preliminary_games,
                            preliminary_simulations=funnel_preliminary_simulations,
                            medium_games=funnel_medium_games,
                            medium_simulations=funnel_medium_simulations,
                            advanced_games=funnel_advanced_games,
                            advanced_simulations=funnel_advanced_simulations,
                            preliminary_score_rate=funnel_preliminary_score_rate,
                            preliminary_true_win_rate=funnel_preliminary_true_win_rate,
                            medium_score_rate=funnel_medium_score_rate,
                            medium_true_win_rate=funnel_medium_true_win_rate,
                            force_medium=learner_guard_confirmation_due,
                            game_index_offset=eval_game_index_offset,
                            use_fixed_openings=bool(
                                rl_cfg.get('eval_fixed_openings_enabled', True)
                            ),
                            central_runtime=eval_runtime,
                        )
                except Exception as exc:
                    error_text = str(exc)
                    if not (
                        is_transient_cuda_error(error_text)
                        or "central inference" in error_text.lower()
                    ):
                        raise
                    eval_stats = _empty_eval_stats()
                    eval_stats.update({
                        'infrastructure_error': error_text,
                        'transient_cuda_error': is_transient_cuda_error(error_text),
                        'completed_before_failure': 0,
                    })
                    eval_stage = "infrastructure_error"
                _finish_eval_substage('promotion_eval', promotion_eval_t0)
                eval_infrastructure_error = (eval_stats or {}).get('infrastructure_error')
                if eval_infrastructure_error:
                    eval_infrastructure_failed = True
                    _discard_failed_eval_runtime(eval_infrastructure_error)
                    completed_before_failure = int(
                        (eval_stats or {}).get('completed_before_failure', 0) or 0
                    )
                    iteration_notes.append(
                        "MCTS eval skipped after inference-server failure"
                        + (
                            f" ({completed_before_failure} games completed)"
                            if completed_before_failure > 0
                            else ""
                        )
                    )
                    promotion_status = "not evaluated: transient inference failure"
                paired_result_status = (paired_arena_result or {}).get('status')
                paired_decision_statuses = {'accept', 'reject', 'inconclusive'}
                paired_decision_available = bool(
                    paired_promotion and paired_result_status in paired_decision_statuses
                )
                score_rate = (
                    float((eval_stats or {}).get('score_rate', 0.0))
                    if not paired_promotion or paired_decision_available else None
                )
                true_win_rate = (
                    float((eval_stats or {}).get('win_rate', 0.0))
                    if not paired_promotion or paired_decision_available else None
                )
                eval_games_total = int((eval_stats or {}).get('num_games', 0) or 0)
                eval_wins = int((eval_stats or {}).get('wins', 0))
                eval_draws = int((eval_stats or {}).get('draws', 0))
                eval_losses = int((eval_stats or {}).get('losses', 0))
                eval_unresolved = int((eval_stats or {}).get('unresolved', 0))
                if paired_promotion and not paired_decision_available and eval_games_total == 0:
                    eval_wins = eval_draws = eval_losses = eval_unresolved = None
                eval_mcts_candidate_metrics = _eval_mcts_move_metrics(eval_stats, 'model1')
                eval_mcts_reference_metrics = _eval_mcts_move_metrics(eval_stats, 'model2')
                if eval_mcts_candidate_metrics['changed_rate'] is not None:
                    changed_text = f"{eval_mcts_candidate_metrics['changed_rate']:.1%}"
                    higher_rate = eval_mcts_candidate_metrics['higher_q_when_changed_rate']
                    higher_text = "n/a" if higher_rate is None else f"{higher_rate:.1%}"
                    iteration_notes.append(
                        f"eval MCTS changed candidate move {changed_text}; "
                        f"higher-Q among measured changes {higher_text}"
                    )
                if eval_mcts_candidate_metrics['avg_simulations'] is not None:
                    reduced_rate = eval_mcts_candidate_metrics['reduced_budget_rate']
                    reduced_text = "n/a" if reduced_rate is None else f"{reduced_rate:.0%}"
                    iteration_notes.append(
                        f"eval MCTS avg {eval_mcts_candidate_metrics['avg_simulations']:.1f}/"
                        f"{arena_simulations if paired_promotion else funnel_advanced_simulations} "
                        f"sims; reduced {reduced_text} of roots"
                    )
                current_mcts_no_mcts_gap = (
                    float(score_rate) - float(no_mcts_score_rate)
                    if score_rate is not None and no_mcts_score_rate is not None
                    else None
                )
                full_eval_evidence = _promotion_eval_has_full_evidence(
                    eval_stage, eval_stats or {},
                    funnel_preliminary_games + funnel_medium_games + funnel_advanced_games,
                )
                if paired_promotion:
                    full_eval_evidence = bool(
                        not eval_infrastructure_failed and paired_arena_result
                        and paired_result_status in paired_decision_statuses
                    )
                # Short funnel stages are rejection tests, not equally precise
                # observations. Letting preliminary/intermediate scores update
                # the promotion EMA made a later full decision depend on noise.
                if full_eval_evidence:
                    eval_score_rate_ema = (
                        float(score_rate)
                        if eval_score_rate_ema is None
                        else (
                            (1.0 - diagnostic_ema_alpha) * float(eval_score_rate_ema)
                            + diagnostic_ema_alpha * float(score_rate)
                        )
                    )
                    eval_true_win_rate_ema = (
                        float(true_win_rate)
                        if eval_true_win_rate_ema is None
                        else (
                            (1.0 - diagnostic_ema_alpha) * float(eval_true_win_rate_ema)
                            + diagnostic_ema_alpha * float(true_win_rate)
                        )
                    )
                is_new_best_candidate = bool(full_eval_evidence and (
                    paired_arena_result['status'] == 'accept' if paired_promotion
                    else score_rate >= score_rate_threshold
                ))
                promotion_status = (
                    "candidate passed MCTS score gate"
                    if is_new_best_candidate
                    else (
                        f"hold: incomplete eval ({eval_stage}, {eval_games_total} games)"
                        if not full_eval_evidence
                        else (
                            f"hold: MCTS score gate ({score_rate:.1%}/{score_rate_threshold:.1%})"
                            if not paired_promotion else f"paired arena {paired_result_status}"
                        )
                    )
                )
                if paired_promotion:
                    arena_status = paired_result_status or 'unavailable'
                    promotion_status = f'paired arena {arena_status} ({eval_games_total} games)'
                    if paired_decision_available:
                        arena = paired_arena_result
                        promotion_status += (
                            f" | promote E={arena['e_value_accept']:.4g}/{1 / arena['alpha']:g}"
                            f" | reject E={arena['e_value_reject']:.4g}/{1 / arena['beta']:g}"
                        )
                        if arena_status == 'inconclusive':
                            promotion_status += f" | {arena['reason']}"
                promotion_stat_gate_enabled = bool(rl_cfg.get('promotion_stat_gate_enabled', True))
                stat_gate_z = max(0.0, float(rl_cfg.get('promotion_stat_gate_z', 1.28) or 1.28))
                stat_gate_games = max(1.0, float(eval_games_total or 1))
                score_rate_clamped = (
                    max(0.0, min(1.0, float(score_rate)))
                    if score_rate is not None else None
                )
                score_lower_bound = None
                if not paired_promotion and score_rate_clamped is not None and eval_games_total > 0:
                    score_lower_bound = _score_rate_lower_bound(
                        score_rate_clamped,
                        stat_gate_games,
                        stat_gate_z,
                        standard_error=(eval_stats or {}).get('paired_score_se'),
                    )
                if is_new_best_candidate and promotion_stat_gate_enabled and not paired_promotion:
                    stat_gate_min_score_lb = float(
                        rl_cfg.get('promotion_score_lower_bound_min', 0.50) or 0.50
                    )
                    if score_lower_bound < stat_gate_min_score_lb:
                        is_new_best_candidate = False
                        promotion_status = (
                            f"blocked: confidence LB {score_lower_bound:.1%} < {stat_gate_min_score_lb:.1%}"
                        )
                # Preserve a fully qualified MCTS selector candidate immediately,
                # before raw-NN and later promotion gates can reject it. This is
                # diagnostic storage only; the archive is never a startup source.
                # The archive schema ranks selector candidates with a fixed-look
                # score bound. Paired e-process acceptances use a different
                # anytime-valid contract, so they bypass that legacy archive.
                mcts_selector_gate_passed = bool(
                    is_new_best_candidate and not paired_promotion
                )
                if mcts_selector_gate_passed:
                    candidate_model_sha = _model_state_sha256(model)
                    opponent_identity = {
                        'model_state_sha256': _model_state_sha256(best_model),
                        'best_iteration': int(best_iteration),
                        'checkpoint_path': str(best_model_rl_path.resolve()),
                        'checkpoint_sha256': (
                            _sha256_file(best_model_rl_path)
                            if best_model_rl_path.is_file()
                            else None
                        ),
                    }
                    candidate_eval_protocol = {
                        'configured_simulations': int(funnel_advanced_simulations),
                        'fresh_simulations_per_root': int(funnel_advanced_simulations),
                        'avg_simulations_per_root': eval_mcts_candidate_metrics.get(
                            'avg_simulations'
                        ),
                        'eval_dynamic_budget_enabled': False,
                        'eval_tree_reuse_visit_credit_active': False,
                        'selfplay_dynamic_budget_enabled': bool(
                            rl_cfg.get('mcts_dynamic_budget_enabled', False)
                        ),
                        'selfplay_tree_reuse_visit_credit_enabled': bool(
                            rl_cfg.get('mcts_tree_reuse_visit_credit_enabled', False)
                        ),
                        'effective_config_sha256': candidate_archive.run_identity.get(
                            'effective_config_sha256'
                        ),
                    }
                    checkpoint_metadata = {
                        'checkpoint_role': 'mcts_selector_candidate_archive',
                        'iteration': int(iteration + 1),
                        'model_state_sha256': candidate_model_sha,
                        'immutable_run_identity': dict(candidate_archive.run_identity),
                        'run_manifest_path': str(Path(manifest_path).resolve()),
                        'mcts_selector': {
                            'score_rate': float(score_rate),
                            'lower_bound': float(score_lower_bound),
                            'score_se': (eval_stats or {}).get('paired_score_se'),
                            'games': int(eval_games_total),
                            'unique_openings': int(
                                (eval_stats or {}).get(
                                    'paired_score_unique_openings', 0
                                ) or 0
                            ),
                            'protocol': candidate_eval_protocol,
                        },
                        'opponent_identity': opponent_identity,
                        'version': model_version,
                        'startup_mode': start_mode,
                        'model_architecture': model_architecture,
                        'rl_run_artifacts': _rl_run_artifact_metadata(logger, base_dir),
                    }

                    def _write_mcts_candidate_checkpoint(path):
                        save_checkpoint(
                            model,
                            None,
                            iteration,
                            avg_loss,
                            str(path),
                            checkpoint_metadata,
                            save_optimizer=False,
                            save_dtype=None,
                        )

                    mcts_candidate_archive_record = candidate_archive.consider(
                        iteration=iteration + 1,
                        mcts_score_rate=score_rate,
                        mcts_lower_bound=score_lower_bound,
                        mcts_score_se=(eval_stats or {}).get('paired_score_se'),
                        mcts_games=eval_games_total,
                        unique_openings=int(
                            (eval_stats or {}).get(
                                'paired_score_unique_openings', 0
                            ) or 0
                        ),
                        simulation_budget=funnel_advanced_simulations,
                        opponent_identity=opponent_identity,
                        checkpoint_metadata=checkpoint_metadata,
                        write_checkpoint=_write_mcts_candidate_checkpoint,
                    )
                    mcts_candidate_status = (
                        'archived'
                        if mcts_candidate_archive_record.get('retained')
                        else 'qualified_not_retained'
                    )
                    iteration_notes.append(
                        'MCTS selector candidate '
                        + ('archived' if mcts_candidate_status == 'archived' else 'qualified; archive full')
                    )
                if is_new_best_candidate:
                    if no_mcts_score_rate is not None:
                        (
                            nn_safe,
                            _,
                            _,
                            nn_score_upper,
                            nn_safety_status,
                        ) = _promotion_nn_safety_decision(
                            no_mcts_score_rate,
                            no_mcts_games_total,
                            stat_gate_z,
                            rl_cfg,
                            enabled_override=True,
                            standard_error=(no_mcts_stats or {}).get('paired_score_se'),
                        )
                    current_mcts_no_mcts_gap = (
                        float(score_rate) - float(no_mcts_score_rate)
                        if score_rate is not None and no_mcts_score_rate is not None else None
                    )
                if (
                    no_mcts_eval_enabled
                    and not should_run_no_mcts_eval
                    and no_mcts_stats is None
                ):
                    skip_reason = (
                        (
                            "paired arena unavailable or incomplete"
                            if paired_promotion else "MCTS evaluation incomplete"
                        )
                        if not full_eval_evidence
                        else (
                            "no raw-NN diagnostic scheduled"
                            if is_new_best_candidate
                            else (
                                "paired arena did not accept a candidate"
                                if paired_promotion
                                else "MCTS promotion gates did not nominate a candidate"
                            )
                        )
                    )
                    promotion_method = (
                        "paired arena decision"
                        if paired_promotion
                        else "MCTS selection and independent confirmation"
                    )
                    iteration_notes.append(
                        f"raw NN diagnostic skipped (periodic cadence every "
                        f"{no_mcts_eval_every} iterations; {skip_reason}; "
                        f"promotion uses {promotion_method})"
                    )
                anchor_gate_enabled = anchor_required_for_promotion and not paired_promotion
                min_anchor_score_for_progress = float(rl_cfg.get('promotion_anchor_min_score_rate', 0.50))
                min_anchor_true_win_for_progress = float(
                    rl_cfg.get('promotion_anchor_min_true_win_rate', 0.0)
                )
                min_anchor_score_lower_bound = float(
                    rl_cfg.get('promotion_anchor_score_lower_bound_min', 0.47)
                )
                candidate_passed_best_gate = bool(is_new_best_candidate)
                anchor_candidate_due = bool(candidate_passed_best_gate and anchor_gate_enabled)
                anchor_decision_due = bool(anchor_candidate_due)
                anchor_report_due = bool(
                    anchor_eval_every
                    and iteration_number // anchor_eval_every > max(0, iteration_number - eval_every) // anchor_eval_every
                )
                anchor_raw_required = bool(
                    anchor_decision_due and rl_cfg.get('promotion_anchor_no_mcts_gate_enabled', False)
                )
                anchor_runtime_used = False
                reuse_best_result_for_anchor = bool(
                    not eval_infrastructure_failed
                    and full_eval_evidence
                    and not paired_promotion
                    and anchor_model_available
                    and anchor_model is not None
                    and not best_differs_from_anchor
                    and anchor_eval_simulations == funnel_advanced_simulations
                )
                if (
                    anchor_model_available
                    and anchor_model is not None
                    and not eval_infrastructure_failed
                    and (
                        reuse_best_result_for_anchor
                        or anchor_candidate_due
                        or anchor_report_due
                    )
                ):
                    if reuse_best_result_for_anchor:
                        anchor_score_rate = score_rate
                        anchor_true_win_rate = true_win_rate
                        anchor_wins = eval_wins
                        anchor_draws = eval_draws
                        anchor_losses = eval_losses
                        anchor_eval_games_total = eval_games_total
                        if no_mcts_score_rate is not None:
                            anchor_no_mcts_stats = no_mcts_stats
                            anchor_no_mcts_games_total = sum(int(value or 0) for value in (
                                no_mcts_wins, no_mcts_draws, no_mcts_losses, no_mcts_unresolved
                            ))
                            anchor_no_mcts_score_rate = no_mcts_score_rate
                        iteration_notes.append("anchor result reused: current best is the IL anchor")
                    else:
                        anchor_runtime_used = True
                        anchor_eval_t0 = _start_eval_substage()
                        anchor_eval_config = _build_eval_config_with_exact_simulations(
                            config,
                            anchor_eval_simulations,
                        )
                        anchor_games = anchor_eval_games
                        anchor_use_fixed_openings = bool(
                            rl_cfg.get('anchor_eval_use_fixed_openings', True)
                        )
                        max_anchor_games = (
                            max(anchor_games, _ANCHOR_CANDIDATE_MAX_GAMES)
                            if anchor_decision_due else anchor_games
                        )
                        try:
                            anchor_runtime, anchor_eval_t0 = _prepare_eval_runtime(
                                eval_subject_model,
                                anchor_model,
                                anchor_eval_config,
                                max_anchor_games,
                                anchor_eval_t0,
                            )
                            anchor_stats = _evaluate_anchor_candidate_sequential(
                                model=eval_subject_model,
                                anchor_model=anchor_model,
                                eval_config=anchor_eval_config,
                                device=device,
                                initial_games=anchor_games,
                                max_games=max_anchor_games,
                                min_score_rate=min_anchor_score_for_progress,
                                min_score_lower_bound=min_anchor_score_lower_bound,
                                stat_gate_z=stat_gate_z,
                                game_index_offset=eval_game_index_offset,
                                use_fixed_openings=anchor_use_fixed_openings,
                                central_runtime=anchor_runtime,
                            )
                        except Exception as exc:
                            error_text = str(exc)
                            if not (
                                is_transient_cuda_error(error_text)
                                or "central inference" in error_text.lower()
                            ):
                                raise
                            anchor_stats = _empty_eval_stats()
                            anchor_stats.update({
                                'infrastructure_error': error_text,
                                'transient_cuda_error': is_transient_cuda_error(error_text),
                                'completed_before_failure': 0,
                            })
                        anchor_infrastructure_error = (anchor_stats or {}).get(
                            'infrastructure_error'
                        )
                        if anchor_infrastructure_error:
                            _discard_failed_eval_runtime(anchor_infrastructure_error)
                            iteration_notes.append('anchor MCTS skipped after inference-server failure')
                        elif not anchor_stats.get('incomplete_paired_evidence') and not anchor_stats.get('cancelled'):
                            anchor_score_rate = float(anchor_stats['score_rate'])
                            anchor_true_win_rate = float(anchor_stats['win_rate'])
                            anchor_wins = int(anchor_stats['wins'])
                            anchor_draws = int(anchor_stats['draws'])
                            anchor_losses = int(anchor_stats['losses'])
                            anchor_eval_games_total = int(anchor_stats['num_games'])
                        _finish_eval_substage('promotion_eval', anchor_eval_t0)
                    if anchor_raw_required and anchor_no_mcts_score_rate is None:
                        anchor_raw_t0 = _start_eval_substage()
                        anchor_no_mcts_stats = _evaluate_models_no_mcts_with_paired_scores(
                            eval_subject_model, anchor_model, config, device, no_mcts_eval_games,
                            use_fixed_openings=bool(rl_cfg.get('anchor_eval_use_fixed_openings', True)),
                        )
                        anchor_raw_metrics = _raw_eval_metric_values(anchor_no_mcts_stats)
                        if (
                            not anchor_no_mcts_stats.get('cancelled')
                            and not anchor_no_mcts_stats.get('infrastructure_error')
                            and _paired_evidence_error(anchor_no_mcts_stats, no_mcts_eval_games) is None
                        ):
                            anchor_no_mcts_score_rate = anchor_raw_metrics[0]
                            anchor_no_mcts_games_total = anchor_raw_metrics[-1]
                        _finish_eval_substage('regular_eval', anchor_raw_t0)
                    if anchor_score_rate is not None and anchor_no_mcts_score_rate is not None:
                        anchor_mcts_no_mcts_gap = (
                            float(anchor_score_rate) - float(anchor_no_mcts_score_rate)
                        )
                    if anchor_score_rate is not None:
                        anchor_evidence = eval_stats if reuse_best_result_for_anchor else anchor_stats
                        anchor_score_lower_bound = _score_rate_lower_bound(
                            anchor_score_rate, anchor_eval_games_total, stat_gate_z,
                            standard_error=(anchor_evidence or {}).get('paired_score_se'),
                        )
                    if anchor_no_mcts_score_rate is not None:
                        anchor_no_mcts_score_lower_bound = _score_rate_lower_bound(
                            anchor_no_mcts_score_rate,
                            anchor_no_mcts_games_total,
                            stat_gate_z,
                            standard_error=(anchor_no_mcts_stats or {}).get('paired_score_se'),
                        )
                    if anchor_decision_due and int(anchor_eval_games_total or 0) > anchor_eval_games:
                        iteration_notes.append(
                            f"anchor tiebreak: {anchor_eval_games_total} games -> "
                            f"{anchor_score_rate:.1%} (LB {anchor_score_lower_bound:.1%})"
                        )
                if anchor_score_rate is not None:
                    elo_coordinator.observe_il_anchor_eval(
                        iteration + 1,
                        score_rate=anchor_score_rate,
                        true_win_rate=anchor_true_win_rate,
                        score_lower_bound=anchor_score_lower_bound,
                    )
                if (
                    is_new_best_candidate
                    and anchor_gate_enabled
                    and anchor_model_available
                    and anchor_model is not None
                ):
                    if anchor_score_rate is None:
                        is_new_best_candidate = False
                        promotion_status = "blocked: anchor evaluation unavailable"
                    else:
                        anchor_safe, anchor_reason = _promotion_anchor_safety_decision(
                            anchor_score_rate,
                            anchor_score_lower_bound,
                            anchor_no_mcts_score_rate,
                            anchor_no_mcts_score_lower_bound,
                            rl_cfg,
                        )
                        anchor_gate_failed = bool(
                            not anchor_safe
                            or float(anchor_true_win_rate or 0.0)
                            < min_anchor_true_win_for_progress
                        )
                        if anchor_gate_failed:
                            is_new_best_candidate = False
                            promotion_status = f"blocked: {anchor_reason}"
                if is_new_best_candidate and anchor_runtime_used and not paired_promotion:
                    # Central evaluation reuses model slots. Restore the selector's
                    # champion before confirmation plays its independent suite.
                    restore_eval_started = _start_eval_substage()
                    try:
                        eval_runtime, _ = _prepare_eval_runtime(
                            eval_subject_model, best_model, config,
                            funnel_runtime_games, restore_eval_started,
                        )
                    except Exception as exc:
                        if not (is_transient_cuda_error(exc) or 'central inference' in str(exc).lower()):
                            raise
                        _discard_failed_eval_runtime(str(exc))
                        is_new_best_candidate = False
                        promotion_status = 'not evaluated: could not restore confirmation runtime'
                if is_new_best_candidate and not paired_promotion:
                    primary_mcts_simulations = int(
                        (eval_stats or {}).get('promotion_mcts_simulations', 0) or 0
                    )
                    confirmation_attempt_index = (
                        promotion_confirmation_attempt_count
                    )
                    promotion_confirmation_attempt_count += 1
                    confirmation_suite_id = ''
                    confirmation_suite_ids = None
                    confirmation_opening_lines = ()
                    confirmation_suite_opening_lines = None
                    confirmation_suite_error = None
                    confirmation_suite_index = None
                    confirmation_suite_indices = []
                    confirmation_reservation = None
                    try:
                        confirmation_reservation = reserve_promotion_holdout_suites(
                            run_identity=candidate_archive.run_identity,
                            attempt_index=confirmation_attempt_index,
                            mode=confirmation_mode,
                            count=confirmation_suites_per_attempt,
                            reserved_indices=confirmation_reserved_indices,
                            preferred_start_index=confirmation_suite_offset,
                        )
                        reserved_suites = confirmation_reservation['suites']
                        confirmation_suite_indices = [
                            int(item['suite_index']) for item in reserved_suites
                        ]
                        confirmation_suite_ids = [
                            str(item['suite_id']) for item in reserved_suites
                        ]
                        confirmation_suite_opening_lines = [
                            item['openings'] for item in reserved_suites
                        ]
                        confirmation_suite_index = confirmation_suite_indices[0]
                        confirmation_suite_id = ','.join(confirmation_suite_ids)
                        confirmation_opening_lines = tuple(
                            line
                            for suite_lines in confirmation_suite_opening_lines
                            for line in suite_lines
                        )
                    except Exception as exc:
                        # Concurrent runs can exhaust the bank after startup. Keep
                        # this iteration's normal checkpoint path, but fail closed:
                        # no evaluator is called and no candidate is promoted.
                        confirmation_suite_error = f'{type(exc).__name__}: {exc}'
                        if 'holdout exhausted' in str(exc).lower():
                            promotion_holdout_exhausted_iteration = iteration + 1
                            promotion_holdout_exhausted_reason = str(exc)
                    promotion_confirmation_result = _run_promotion_confirmation(
                        model=model,
                        best_model=best_model,
                        config=config,
                        device=device,
                        rl_cfg=rl_cfg,
                        central_runtime=eval_runtime,
                        suite_id=confirmation_suite_id,
                        opening_lines=confirmation_opening_lines,
                        suite_ids=confirmation_suite_ids,
                        suite_opening_lines=confirmation_suite_opening_lines,
                        expected_candidate_model_state_sha256=candidate_model_sha,
                        expected_opponent_model_state_sha256=opponent_identity.get(
                            'model_state_sha256'
                        ),
                        simulation_budget=primary_mcts_simulations,
                        configured_simulation_budget=funnel_advanced_simulations,
                        suite_error=confirmation_suite_error,
                        start_substage=_start_eval_substage,
                        finish_substage=_finish_eval_substage,
                        discard_failed_runtime=_discard_failed_eval_runtime,
                    )
                    if confirmation_reservation is not None:
                        try:
                            finish_promotion_holdout_reservation(
                                confirmation_reservation['token'],
                                state=(
                                    'completed' if promotion_confirmation_result.get('games', 0)
                                    else 'failed_or_aborted'
                                ),
                                detail={
                                    'status': promotion_confirmation_result.get('status'),
                                    'games': promotion_confirmation_result.get('games', 0),
                                    'passed': bool(promotion_confirmation_result.get('passed')),
                                },
                            )
                        except Exception as exc:
                            # Reservation and root burn committed before games began;
                            # outcome bookkeeping failure must not lose this iteration.
                            print(
                                'Promotion holdout result bookkeeping failed; '
                                f'the suite remains burned ({type(exc).__name__}: {exc}).',
                                flush=True,
                            )
                    promotion_confirmation_suite_index = confirmation_suite_index
                    promotion_confirmation_result.setdefault(
                        'suite_ids', list(confirmation_suite_ids or [])
                    )
                    promotion_confirmation_result['suite_indices'] = list(
                        confirmation_suite_indices
                    )
                    promotion_confirmation_result['suite_bank_index'] = (
                        confirmation_suite_index
                    )
                    if confirmation_reservation is not None:
                        promotion_confirmation_result['reservation_token'] = (
                            confirmation_reservation['token']
                        )
                        promotion_confirmation_result['bank_identity'] = (
                            confirmation_reservation['bank_identity']
                        )
                    last_promotion_confirmation_state = {
                        **promotion_confirmation_result,
                        'mode': confirmation_mode,
                        'suite_indices': list(confirmation_suite_indices),
                        'suite_ids': list(confirmation_suite_ids or []),
                        'attempt_count': int(promotion_confirmation_attempt_count),
                        'iteration': int(iteration + 1),
                        'selection_counter': int(confirmation_attempt_index),
                    }
                    iteration_notes.append(
                        'independent holdout confirmation: '
                        + str(promotion_confirmation_result.get('status', 'blocked'))
                    )
                    if not bool(promotion_confirmation_result.get('passed', False)):
                        is_new_best_candidate = False
                        promotion_status = str(
                            promotion_confirmation_result.get(
                                'status',
                                'blocked: independent holdout confirmation unavailable',
                            )
                        )
                if nn_safety_status == 'not_run' and no_mcts_score_rate is not None:
                    # Periodic raw-NN points are diagnostic even when they are
                    # not an active promotion gate on this iteration.
                    (
                        _,
                        _,
                        _,
                        nn_score_upper,
                        nn_safety_status,
                    ) = _promotion_nn_safety_decision(
                        no_mcts_score_rate,
                        no_mcts_games_total,
                        stat_gate_z,
                        rl_cfg,
                        enabled_override=True,
                        standard_error=(no_mcts_stats or {}).get('paired_score_se'),
                    )
                if mcts_candidate_archive_record is not None:
                    raw_lower_bound = (
                        _score_rate_lower_bound(
                            no_mcts_score_rate,
                            no_mcts_games_total,
                            stat_gate_z,
                            standard_error=(no_mcts_stats or {}).get('paired_score_se'),
                        )
                        if no_mcts_score_rate is not None else None
                    )
                    raw_upper_bound = (
                        _score_rate_upper_bound(
                            no_mcts_score_rate,
                            no_mcts_games_total,
                            stat_gate_z,
                            standard_error=(no_mcts_stats or {}).get('paired_score_se'),
                        )
                        if no_mcts_score_rate is not None else None
                    )
                    final_promotion_status = (
                        'PROMOTED: new best model'
                        if is_new_best_candidate else promotion_status
                    )
                    if not candidate_archive.record_outcomes(
                        iteration + 1,
                        {
                            'selector_status': mcts_candidate_status,
                            'mcts_score_rate': score_rate,
                            'mcts_score_lower_bound': score_lower_bound,
                            'mcts_score_se': (eval_stats or {}).get('paired_score_se'),
                            'mcts_games': eval_games_total,
                            'mcts_unique_openings': (eval_stats or {}).get(
                                'paired_score_unique_openings'
                            ),
                            'raw_nn_status': nn_safety_status,
                            'raw_nn_score_rate': no_mcts_score_rate,
                            'raw_nn_games': no_mcts_games_total,
                            'raw_nn_score_lower_bound': raw_lower_bound,
                            'raw_nn_score_upper_bound': raw_upper_bound,
                            'anchor_score_rate': anchor_score_rate,
                            'anchor_score_lower_bound': anchor_score_lower_bound,
                            'anchor_no_mcts_score_rate': anchor_no_mcts_score_rate,
                            'confirmation': dict(promotion_confirmation_result or {}),
                            'paired_arena': paired_arena_result,
                            'promoted': bool(is_new_best_candidate),
                            'promotion_status': final_promotion_status,
                        },
                    ):
                        raise RuntimeError(
                            'A selector-qualified MCTS candidate was not found in '
                            'its archive index when recording outcomes.'
                        )
                    if is_new_best_candidate:
                        mcts_candidate_status = 'promoted'
                estimated_elo = None
                if is_new_best_candidate:
                    elo_eval_t0 = _start_eval_substage()
                    estimated_elo = elo_coordinator.evaluate_promoted_best(iteration + 1)
                    _finish_eval_substage('elo_eval', elo_eval_t0)

                historical_eval_due = _historical_eval_due(
                    iteration_number, eval_every, historical_eval_every,
                )
                if historical_eval_due and not eval_infrastructure_failed:
                    reference_kind, reference = _historical_reference(
                        recent_evaluation_champions, historical_learner, iteration_number,
                    )
                    if reference is not None:
                        historical_started = _start_eval_substage()
                        # Initializing a diagnostic opponent must not change training RNG.
                        with torch.random.fork_rng(devices=[]):
                            historical_model = create_model(config).to(device, memory_format=torch.channels_last)
                        if not _load_model_snapshot(historical_model, reference['state']):
                            raise ValueError("Historical evaluation requires a valid model snapshot")
                        historical_model.eval().requires_grad_(False)
                        historical_config = _build_eval_config_with_exact_simulations(config, anchor_eval_simulations)
                        historical_games = historical_eval_games
                        try:
                            historical_runtime, historical_started = _prepare_eval_runtime(
                                eval_subject_model, historical_model, historical_config,
                                historical_games, historical_started,
                            )
                            historical_stats = _evaluate_models_with_paired_scores(
                                eval_subject_model, historical_model, historical_config, device,
                                historical_games, use_fixed_openings=True,
                                progress_desc=f"Eval vs {reference_kind} {reference['iteration']}",
                                central_runtime=historical_runtime,
                            )
                        except Exception as exc:
                            if not (is_transient_cuda_error(exc) or 'central inference' in str(exc).lower()):
                                raise
                            historical_stats = {'infrastructure_error': str(exc)}
                        if historical_stats.get('infrastructure_error'):
                            _discard_failed_eval_runtime(historical_stats['infrastructure_error'])
                        elif not historical_stats.get('cancelled') and _paired_evidence_error(historical_stats, historical_games) is None:
                            historical_score = historical_stats['score_rate']
                            train_metrics.update(
                                historical_eval_reference=reference_kind,
                                historical_eval_iteration=reference['iteration'],
                                historical_eval_games=historical_games,
                                historical_eval_score_rate=historical_score,
                                historical_eval_score_lower_bound=_score_rate_lower_bound(
                                    historical_score, historical_games, stat_gate_z,
                                    standard_error=historical_stats.get('paired_score_se'),
                                ),
                                historical_eval_simulations=anchor_eval_simulations,
                            )
                        _finish_eval_substage('promotion_eval', historical_started)
                        del historical_model
                    del reference

                # Keep at most one CPU snapshot, only across the interval
                # preceding a scheduled match without a historical champion.
                historical_learner = None
                if (
                    _historical_eval_due(iteration_number + eval_every, eval_every, historical_eval_every)
                    and not any(entry.get('iteration', 0) > 0 for entry in recent_evaluation_champions)
                ):
                    historical_learner = {
                        'iteration': iteration_number,
                        'state': _snapshot_model_state_cpu(model, config=config),
                    }

                if eval_infrastructure_failed:
                    # An incomplete infrastructure-failed match is not evidence
                    # for model quality. Keep it out of promotion state, EMAs and
                    # plots instead of recording a misleading 0% result.
                    is_new_best_candidate = False
                    score_rate = None
                    true_win_rate = None
                    eval_games_total = None
                    eval_wins = eval_draws = eval_losses = eval_unresolved = None
                    score_lower_bound = None
                    anchor_score_rate = None
                    anchor_score_lower_bound = None
                    anchor_eval_games_total = None
                    anchor_true_win_rate = None
                    anchor_wins = anchor_draws = anchor_losses = None
                    current_mcts_no_mcts_gap = None
                    eval_mcts_candidate_metrics = _eval_mcts_move_metrics(None, 'model1')
                    eval_mcts_reference_metrics = _eval_mcts_move_metrics(None, 'model2')
                    estimated_elo = None
                    promotion_status = "not evaluated: transient inference failure"

                # Log with all metrics
                logger.log(
                    iteration + 1,
                    train_metrics=train_metrics,
                    avg_loss=avg_loss,
                    policy_loss=avg_policy,
                    value_loss=avg_value,
                    learning_rate=current_lr,
                    value_loss_weight=current_value_loss_weight,
                    eval_score_rate_ema=eval_score_rate_ema,
                    eval_true_win_rate_ema=eval_true_win_rate_ema,
                    mcts_no_mcts_gap=current_mcts_no_mcts_gap,
                    eval_mcts_move_samples=eval_mcts_candidate_metrics['samples'],
                    eval_mcts_avg_simulations=eval_mcts_candidate_metrics['avg_simulations'],
                    eval_mcts_reduced_budget_rate=(
                        eval_mcts_candidate_metrics['reduced_budget_rate']
                    ),
                    eval_mcts_changed_rate=eval_mcts_candidate_metrics['changed_rate'],
                    eval_mcts_higher_q_when_changed_rate=(
                        eval_mcts_candidate_metrics['higher_q_when_changed_rate']
                    ),
                    eval_mcts_lower_q_when_changed_rate=(
                        eval_mcts_candidate_metrics['lower_q_when_changed_rate']
                    ),
                    eval_mcts_changed_q_delta_mean=(
                        eval_mcts_candidate_metrics['changed_q_delta_mean']
                    ),
                    eval_reference_mcts_changed_rate=(
                        eval_mcts_reference_metrics['changed_rate']
                    ),
                    eval_reference_mcts_avg_simulations=(
                        eval_mcts_reference_metrics['avg_simulations']
                    ),
                    eval_reference_mcts_reduced_budget_rate=(
                        eval_mcts_reference_metrics['reduced_budget_rate']
                    ),
                    eval_reference_mcts_higher_q_when_changed_rate=(
                        eval_mcts_reference_metrics['higher_q_when_changed_rate']
                    ),
                    score_rate=score_rate,
                    true_win_rate=true_win_rate,
                    eval_stage=eval_stage,
                    eval_games=eval_games_total,
                    eval_wins=eval_wins,
                    eval_draws=eval_draws,
                    eval_losses=eval_losses,
                    eval_unresolved=eval_unresolved,
                    eval_score_lower_bound=score_lower_bound,
                    eval_score_upper_bound=(
                        _score_rate_upper_bound(
                            score_rate,
                            eval_games_total,
                            stat_gate_z,
                            standard_error=(eval_stats or {}).get('paired_score_se'),
                        )
                        if score_rate is not None and not paired_promotion else ''
                    ),
                    eval_score_se=(eval_stats or {}).get('paired_score_se'),
                    eval_unique_openings=(eval_stats or {}).get('paired_score_unique_openings'),
                    eval_stat_gate_z='' if paired_promotion else stat_gate_z,
                    no_mcts_score_rate=no_mcts_score_rate,
                    no_mcts_win_rate=no_mcts_true_win_rate,
                    no_mcts_games=no_mcts_games_total,
                    no_mcts_score_se=(no_mcts_stats or {}).get('paired_score_se'),
                    no_mcts_unique_openings=(no_mcts_stats or {}).get('paired_score_unique_openings'),
                    no_mcts_score_lower_bound=(
                        _score_rate_lower_bound(no_mcts_score_rate, no_mcts_games_total,
                            stat_gate_z, standard_error=(no_mcts_stats or {}).get('paired_score_se'))
                        if no_mcts_score_rate is not None else ''
                    ),
                    no_mcts_score_upper_bound=(
                        _score_rate_upper_bound(no_mcts_score_rate, no_mcts_games_total,
                            stat_gate_z, standard_error=(no_mcts_stats or {}).get('paired_score_se'))
                        if no_mcts_score_rate is not None else ''
                    ),
                    promotion_status=(
                        "PROMOTED: new best model"
                        if is_new_best_candidate else promotion_status
                    ),
                    promotion_raw_nn_pass=(
                        "" if nn_safe is None else int(bool(nn_safe))
                    ),
                    promotion_raw_nn_status=nn_safety_status,
                    mcts_candidate_status=mcts_candidate_status,
                    promotion_confirmation_status=(
                        (
                            'paired arena: '
                            + str((paired_arena_result or {}).get('status', 'unavailable'))
                        )
                        if paired_promotion
                        else (promotion_confirmation_result or {}).get(
                            'status',
                            'not run: prior gates did not pass' if eval_stage else '',
                        )
                    ),
                    promotion_confirmation_score_rate=(
                        (promotion_confirmation_result or {}).get('score_rate', '')
                    ),
                    promotion_confirmation_score_lower_bound=(
                        (promotion_confirmation_result or {}).get('score_lower_bound', '')
                    ),
                    promotion_confirmation_score_upper_bound=(
                        (promotion_confirmation_result or {}).get('score_upper_bound', '')
                    ),
                    promotion_confirmation_score_se=(
                        (promotion_confirmation_result or {}).get('score_se', '')
                    ),
                    promotion_confirmation_games=(
                        (promotion_confirmation_result or {}).get('games', '')
                    ),
                    promotion_confirmation_unique_openings=(
                        (promotion_confirmation_result or {}).get('unique_openings', '')
                    ),
                    promotion_confirmation_mode=(
                        'paired_sprt' if paired_promotion else confirmation_mode
                    ),
                    promotion_confirmation_suite_id=(
                        (promotion_confirmation_result or {}).get('suite_id', '')
                    ),
                    promotion_confirmation_suite_ids=','.join(
                        str(value)
                        for value in (
                            (promotion_confirmation_result or {}).get('suite_ids')
                            or []
                        )
                    ),
                    promotion_confirmation_suite_index=(
                        '' if promotion_confirmation_suite_index is None
                        else int(promotion_confirmation_suite_index)
                    ),
                    promotion_confirmation_simulations=(
                        (promotion_confirmation_result or {}).get('simulations', '')
                    ),
                    anchor_score_rate=anchor_score_rate,
                    anchor_eval_simulations=anchor_eval_simulations if anchor_score_rate is not None else None,
                    anchor_true_win_rate=anchor_true_win_rate,
                    anchor_games=anchor_eval_games_total,
                    anchor_score_lower_bound=anchor_score_lower_bound,
                    anchor_no_mcts_games=anchor_no_mcts_games_total,
                    anchor_no_mcts_score_rate=anchor_no_mcts_score_rate,
                    anchor_no_mcts_score_lower_bound=anchor_no_mcts_score_lower_bound,
                    anchor_mcts_no_mcts_gap=anchor_mcts_no_mcts_gap,
                    temperature=current_temp,
                    rl_best_model=is_new_best_candidate,
                    best_iteration=(
                        int(iteration + 1)
                        if is_new_best_candidate else int(best_iteration)
                    ),
                )
                last_logged_iteration = iteration + 1
                if is_new_best_candidate:
                    promoted_best_this_iter = True
                    promotion_status = "PROMOTED: new best model"
                    last_promotion_iteration = int(iteration + 1)
                    recent_evaluation_champions.append({
                        'label': f'champion_{best_iteration}',
                        'iteration': best_iteration,
                        'state': champion_state,
                    })
                    del recent_evaluation_champions[:-2]
                    best_iteration = int(iteration + 1)
                    best_model.load_state_dict(model.state_dict())
                    best_model.eval()
                    champion_state = _snapshot_model_state_cpu(best_model, config=config)
                    # Before the next optimizer step, learner and the promoted
                    # best are identical. Capture that next self-play iteration
                    # instead of pinning targets generated by the pre-update model.
                    if champion_replay_fraction > 0.0:
                        champion_replay_capture_iteration = int(iteration + 2)
                        iteration_notes.append(
                            "champion replay capture scheduled from the promoted "
                            f"best-equivalent actor at iteration {iteration + 2}"
                        )
                    # The comparison baseline changed; old best-relative EMA is
                    # not commensurate with the new champion.
                    eval_score_rate_ema = 0.50
                    eval_true_win_rate_ema = 0.0
                    best_win_rate_so_far = max(best_win_rate_so_far, float(score_rate))
                    if anchor_model_available:
                        best_differs_from_anchor = True

                    model_to_save = model
                    best_metadata = {
                        'win_rate': true_win_rate,
                        'score_rate': score_rate,
                        'eval_true_win_rate': true_win_rate,
                        'anchor_score_rate': anchor_score_rate,
                        'anchor_true_win_rate': anchor_true_win_rate,
                        'anchor_no_mcts_score_rate': anchor_no_mcts_score_rate,
                        'anchor_no_mcts_score_lower_bound': anchor_no_mcts_score_lower_bound,
                        'promotion_arena': paired_arena_result,
                        'promotion_confirmation': dict(
                            last_promotion_confirmation_state
                        ),
                        'policy_loss': avg_policy,
                        'policy_top1_acc': train_metrics.get('policy_top1_acc', 0),
                        'value_mae': train_metrics.get('value_mae', 0),
                        'version': model_version,
                        'rl_run_version': config.get('reinforcement_learning', {}).get('version'),
                        'startup_mode': start_mode,
                        'model_architecture': model_architecture,
                        'rl_run_artifacts': _rl_run_artifact_metadata(logger, base_dir),
                    }
                    best_metadata.update(elo_coordinator.metadata_for_iteration(iteration + 1))
                    save_checkpoint(
                        model_to_save, None, iteration, avg_loss,
                        str(best_model_rl_path),
                        best_metadata,
                        save_optimizer=False,
                    )

                    size_mb = best_model_rl_path.stat().st_size / (1024**2)
                    iteration_notes.append(f"saved promoted best ({size_mb:.1f} MB)")
                    if version_best_model_path != best_model_rl_path:
                        shutil.copy2(best_model_rl_path, version_best_model_path)
                if (
                    not elo_coordinator.interrupted_during_elo
                    and elo_coordinator.pending_promoted_mcts_due(iteration + 1)
                ):
                    deferred_elo_t0 = _start_eval_substage()
                    elo_coordinator.evaluate_pending_promoted_mcts(
                        iteration + 1,
                        best_model,
                    )
                    _finish_eval_substage('elo_eval', deferred_elo_t0)
            else:
                logger.log(
                    iteration + 1,
                    train_metrics=train_metrics,
                    estimated_elo=None,
                    avg_loss=avg_loss,
                    policy_loss=avg_policy,
                    value_loss=avg_value,
                    learning_rate=current_lr,
                    value_loss_weight=current_value_loss_weight,
                    best_iteration=int(best_iteration),
                    eval_score_rate_ema=eval_score_rate_ema,
                    eval_true_win_rate_ema=eval_true_win_rate_ema,
                    temperature=current_temp,
                )
                last_logged_iteration = iteration + 1
            # One champion generation per confirmed pair of regressions. Consume
            # it only after completion, before counting any new arena evidence.
            if paired_promotion and actor_is_best:
                learner_selfplay_safe = True
                learner_guard_consecutive_failures = 0
                learner_guard_confirmation_due = False
                iteration_notes.append("MCTS guard: champion generation complete, learner resumes")
            if promoted_best_this_iter:
                learner_selfplay_safe = True
                learner_guard_consecutive_failures = 0
                learner_guard_confirmation_due = False
            elif paired_promotion:
                if not eval_infrastructure_failed and score_rate is not None:
                    guard_state = _paired_actor_guard(
                        learner_guard_consecutive_failures, eval_stage, score_rate,
                        eval_games_total, (eval_stats or {}).get('paired_score_se'),
                        selfplay_guard_z,
                    )
                    if guard_state is not None:
                        learner_selfplay_safe, learner_guard_consecutive_failures = guard_state
                        iteration_notes.append(
                            f"MCTS guard: {learner_guard_consecutive_failures}/{_ACTOR_GUARD_FAILURES}"
                            f" regressions, next actor: {'learner' if learner_selfplay_safe else 'best'}"
                        )
            elif not eval_infrastructure_failed and score_rate is not None:
                guard_failures = []
                raw_selfplay_safe = True
                if no_mcts_score_rate is not None:
                    raw_selfplay_floor = float(
                        rl_cfg.get('promotion_no_mcts_score_rate_min', 0.48) or 0.48
                    )
                    raw_selfplay_upper = _score_rate_upper_bound(
                        no_mcts_score_rate,
                        no_mcts_games_total,
                        selfplay_guard_z,
                        standard_error=(no_mcts_stats or {}).get('paired_score_se'),
                    )
                    raw_selfplay_safe = bool(raw_selfplay_upper >= raw_selfplay_floor)
                    if not raw_selfplay_safe:
                        iteration_notes.append(
                            "raw NN warning: "
                            f"UCB {raw_selfplay_upper:.1%} < {raw_selfplay_floor:.1%}; "
                            "diagnostic only; actor selection uses MCTS"
                        )

                mcts_selfplay_upper = _score_rate_upper_bound(
                    score_rate, eval_games_total, selfplay_guard_z,
                    standard_error=(eval_stats or {}).get('paired_score_se'),
                )
                guard_safe_now = mcts_selfplay_upper >= 0.50
                if not guard_safe_now:
                    guard_failures.append(f"MCTS UCB {mcts_selfplay_upper:.1%} < 50.0%")
                guard_failure_actionable = _actor_guard_failure_is_actionable(eval_stage)
                guard_observation_recorded = bool(
                    guard_safe_now or guard_failure_actionable
                )
                if eval_stage == 'funnel:preliminary_reject' and not guard_safe_now:
                    learner_guard_confirmation_due = True
                elif eval_stage != 'infrastructure_error':
                    learner_guard_confirmation_due = False
                if guard_observation_recorded:
                    learner_selfplay_safe, learner_guard_consecutive_failures = (
                        _update_actor_guard_state(
                            learner_guard_consecutive_failures,
                            guard_safe_now,
                        )
                    )
                if not guard_safe_now:
                    confirmed_failures = int(learner_guard_consecutive_failures)
                    if guard_observation_recorded:
                        iteration_notes.append(
                            "learner self-play guard: "
                            f"{', '.join(guard_failures)}; "
                            f"confirmation {confirmed_failures}/{_ACTOR_GUARD_FAILURES}; "
                            + (
                                "champion plays both colors until MCTS recovers"
                                if not learner_selfplay_safe
                                else "learner retained pending confirmation"
                            )
                        )
                    else:
                        iteration_notes.append(
                            "learner self-play guard: preliminary evidence ignored; "
                            f"confirmation unchanged at {confirmed_failures}/{_ACTOR_GUARD_FAILURES}; "
                            "actor state retained and 96-game confirmation scheduled"
                        )
            _finish_stage('eval_log')
            eval_region_total = float(iteration_stage_times.pop('eval_log', 0.0) or 0.0)
            measured_eval_total = 0.0
            for stage_name in (
                'regular_eval',
                'promotion_eval',
                'promotion_confirmation',
                'elo_eval',
            ):
                stage_seconds = float(iteration_eval_substage_times.get(stage_name, 0.0) or 0.0)
                iteration_stage_times[stage_name] = stage_seconds
                measured_eval_total += stage_seconds
            iteration_stage_times['log'] = max(
                0.0,
                eval_region_total - measured_eval_total - iteration_eval_setup_time,
            )

            latest_metadata = {
                'win_rate': true_win_rate,
                'score_rate': score_rate,
                'eval_true_win_rate': true_win_rate,
                'no_mcts_score_rate': no_mcts_score_rate,
                'no_mcts_win_rate': no_mcts_true_win_rate,
                'no_mcts_true_win_rate': no_mcts_true_win_rate,
                'no_mcts_draw_rate': no_mcts_draw_rate,
                'no_mcts_loss_rate': no_mcts_loss_rate,
                'policy_loss': avg_policy,
                'policy_top1_acc': train_metrics.get('policy_top1_acc', 0),
                'value_mae': train_metrics.get('value_mae', 0),
                'version': model_version,
                'rl_run_version': config.get('reinforcement_learning', {}).get('version'),
                'startup_mode': start_mode,
                'model_architecture': model_architecture,
                'rl_run_artifacts': _rl_run_artifact_metadata(logger, base_dir),
                'promotion_confirmation': dict(last_promotion_confirmation_state),
                'promotion_arena': paired_arena_result,
                'rl_surpassed_il_anchor': bool(elo_coordinator.il_anchor_surpassed),
                'rl_best_il_anchor_score_rate': elo_coordinator.best_il_anchor_score_rate,
                'rl_best_il_anchor_true_win_rate': elo_coordinator.best_il_anchor_true_win_rate,
                'rl_best_il_anchor_iteration': elo_coordinator.best_il_anchor_iteration,
                'learner_actor_safe': bool(learner_selfplay_safe),
            }
            latest_metadata.update(elo_coordinator.metadata_for_iteration(iteration + 1))
            # Keep both generations reachable until the checkpoint referencing
            # the new sidecar has been atomically published.
            new_replay_sidecar_path = _new_rl_replay_sidecar_path(
                latest_checkpoint_path, iteration + 1,
            )
            _save_rl_replay_sidecar(
                new_replay_sidecar_path,
                completed_iteration=iteration + 1,
                replay_buffer=replay_buffer,
                champion_replay_buffer=champion_replay_buffer,
                search_control_archive=search_control_archive,
                run_identity=candidate_archive.run_identity,
            )
            save_checkpoint(
                model,
                optimizer,
                iteration,
                avg_loss,
                str(latest_checkpoint_path),
                latest_metadata,
                save_optimizer=True,
                extra_state={
                    'scaler_state_dict': scaler.state_dict(),
                    'best_win_rate': best_win_rate_so_far,
                    'best_model_state_dict': champion_state,
                    'best_iteration': best_iteration,
                    'recent_evaluation_champions': recent_evaluation_champions,
                    'historical_learner': historical_learner,
                    'il_anchor_state_dict': anchor_state,
                    'replay_state_file': new_replay_sidecar_path.name,
                    'replay_state_iteration': iteration + 1,
                    'replay_state_previous_file': replay_sidecar_filename,
                    'replay_positions_ema': replay_positions_ema,
                    'value_head_warmup_iterations': value_warmup_iterations,
                    'eval_score_rate_ema': eval_score_rate_ema,
                    'eval_true_win_rate_ema': eval_true_win_rate_ema,
                    'elo_coordinator_state': elo_coordinator.state_dict(),
                    'promotion_confirmation_state': dict(
                        last_promotion_confirmation_state
                    ),
                    'promotion_confirmation_attempt_count': int(
                        promotion_confirmation_attempt_count
                    ),
                    'mcts_candidate_archive_run_identity': dict(
                        candidate_archive.run_identity
                    ),
                    'mcts_candidate_archive_directory': str(
                        candidate_archive.directory
                    ),
                    'learner_selfplay_safe': learner_selfplay_safe,
                    'learner_guard_contract_version': _ACTOR_GUARD_CONTRACT_VERSION,
                    'learner_guard_consecutive_failures': (
                        learner_guard_consecutive_failures
                    ),
                    'learner_guard_confirmation_due': (
                        learner_guard_confirmation_due
                    ),
                    'champion_replay_refresh_iteration': (
                        champion_replay_refresh_iteration
                    ),
                    'champion_replay_capture_iteration': (
                        champion_replay_capture_iteration
                    ),
                },
            )
            _remove_obsolete_rl_replay_sidecar(
                latest_checkpoint_path,
                previous_replay_sidecar_filename,
                current_filename=new_replay_sidecar_path.name,
                previous_filename=replay_sidecar_filename,
            )
            previous_replay_sidecar_filename = replay_sidecar_filename
            replay_sidecar_filename = new_replay_sidecar_path.name
            _finish_stage('checkpoint')
            gc.collect()
            _finish_stage('gc')
            iteration_total_time_s = time.perf_counter() - iteration_start_time
            logger.log_rl_performance(
                iteration + 1,
                replay_positions_per_sec=positions_per_sec,
                iteration_total_time=iteration_total_time_s,
                avg_game_length=avg_game_length,
                profile=performance_profile,
                stage_times=iteration_stage_times,
            )
            replay_quality_stats['iterations_since_promotion'] = (
                int(iteration + 1) - int(last_promotion_iteration)
                if last_promotion_iteration is not None
                else None
            )
            replay_quality_stats.update({
                key: train_metrics.get(key, value)
                for key, value in {
                    **iteration_correction_audit_metrics,
                    **iteration_holdout_metrics,
                }.items()
            })
            replay_quality_stats['learner_guard_failures'] = int(
                learner_guard_consecutive_failures
            )
            replay_quality_stats['learner_actor_safe'] = int(learner_selfplay_safe)
            logger.log_rl_data_quality(
                iteration + 1,
                positions_added=positions_added,
                replay_stats=replay_quality_stats,
                selfplay_stats=selfplay_stats,
                train_policy_entropy=avg_policy_entropy,
            )
            logger.plot()
            logger.plot_rl_performance()
            logger.plot_rl_data_quality()

            completed_games = int((selfplay_stats or {}).get('completed_games', 0) or 0)
            completed_draw_rate = float((selfplay_stats or {}).get('completed_draw_rate', 0.0) or 0.0)
            decisive_rate = float((selfplay_stats or {}).get('decisive_rate', 0.0) or 0.0)
            storage_drops = (
                int((selfplay_stats or {}).get('curriculum_dropped_positions', 0) or 0)
                + int((selfplay_stats or {}).get('cap_dropped_positions', 0) or 0)
            )
            retained_positions = int(positions_added) + int(
                replay_quality_stats.get('holdout_positions', 0) or 0
            )
            storage_keep_rate = float(retained_positions) / max(
                1.0,
                float(retained_positions + storage_drops),
            )

            sims_used = float((selfplay_stats or {}).get('search_simulations_used_avg', 0.0) or 0.0)
            sims_budget = float((selfplay_stats or {}).get('search_simulations_budget_avg', 0.0) or 0.0)
            completed_visits_per_sec = float(
                (selfplay_stats or {}).get('mcts_simulations_per_sec', 0.0) or 0.0
            )
            nn_evaluations_per_sec = float(
                (selfplay_stats or {}).get('mcts_nn_evaluations_per_sec', 0.0) or 0.0
            )
            budget_utilization = sims_used / sims_budget if sims_budget > 0.0 else 0.0
            budget_p10 = float((selfplay_stats or {}).get('search_simulations_budget_p10', 0.0) or 0.0)
            budget_p50 = float((selfplay_stats or {}).get('search_simulations_budget_p50', 0.0) or 0.0)
            budget_p90 = float((selfplay_stats or {}).get('search_simulations_budget_p90', 0.0) or 0.0)
            budget_max = float((selfplay_stats or {}).get('search_simulations_budget_max', 0.0) or 0.0)
            budget_spread = (
                f"p10/50/90/max {budget_p10:.0f}/{budget_p50:.0f}/{budget_p90:.0f}/{budget_max:.0f}"
            )
            difficulty_budget_corr = float(
                (selfplay_stats or {}).get('search_difficulty_budget_correlation', 0.0) or 0.0
            )
            tree_reuse_hit_rate = float(
                (selfplay_stats or {}).get('tree_reuse_hit_rate', 0.0) or 0.0
            )
            tree_inherited_visits = float(
                (selfplay_stats or {}).get('tree_inherited_visits_avg', 0.0) or 0.0
            )
            tree_reuse_quality = float(
                (selfplay_stats or {}).get('tree_reuse_quality_avg', 0.0) or 0.0
            )
            tree_candidate_coverage = float(
                (selfplay_stats or {}).get('tree_reuse_candidate_coverage_avg', 0.0) or 0.0
            )
            tree_fresh_floor = float(
                (selfplay_stats or {}).get('tree_reuse_fresh_floor_avg', 0.0) or 0.0
            )
            tree_scout_stability = float(
                (selfplay_stats or {}).get('tree_reuse_scout_stability_avg', 0.0) or 0.0
            )
            tree_scout_reduction = float(
                (selfplay_stats or {}).get('tree_reuse_scout_reduction_rate', 0.0) or 0.0
            )
            changed_rate = float((selfplay_stats or {}).get('mcts_prior_changed_rate', 0.0) or 0.0)
            useful_rate = changed_rate * float(
                (selfplay_stats or {}).get('mcts_changed_to_higher_q_rate', 0.0) or 0.0
            )
            harmful_rate = changed_rate * float(
                (selfplay_stats or {}).get('mcts_changed_to_lower_q_when_changed_rate', 0.0) or 0.0
            )
            mcts_samples = int((selfplay_stats or {}).get('mcts_prior_agreement_samples', 0) or 0)
            if mcts_samples > 0:
                search_summary = (
                    f"{completed_visits_per_sec:,.0f} completed visits/s, "
                    f"{sims_used:.0f}/{sims_budget:.0f} sims ({budget_utilization:.0%}) | "
                    f"root K {float((selfplay_stats or {}).get('gumbel_considered_actions_mean', 0.0) or 0.0):.1f}, "
                    f"initial {float((selfplay_stats or {}).get('gumbel_initial_round_visits_mean', 0.0) or 0.0):.1f} "
                    f"({float((selfplay_stats or {}).get('gumbel_width_adapted_rate', 0.0) or 0.0):.0%} narrowed) | "
                    f"top changed {changed_rate:.1%}, higher-Q among changes "
                    f"{float((selfplay_stats or {}).get('mcts_changed_to_higher_q_rate', 0.0) or 0.0):.1%}, "
                    f"harmful {harmful_rate:.1%} | "
                    f"policy KL {float((selfplay_stats or {}).get('mcts_policy_kl_mean', 0.0) or 0.0):.3f}"
                )
            else:
                search_summary = (
                    f"{completed_visits_per_sec:,.0f} completed visits/s, "
                    f"{nn_evaluations_per_sec:,.0f} NN evals/s | "
                    f"{sims_used:.0f}/{sims_budget:.0f} avg sims ({budget_utilization:.0%}), "
                    f"{budget_spread}; no quality sample"
                )

            replay_coverage = float(replay_quality_stats.get('train_replay_coverage', 0.0) or 0.0)
            replay_passes = float(replay_quality_stats.get('train_replay_passes', 0.0) or 0.0)
            champion_selected_fraction = float(
                replay_quality_stats.get('champion_replay_selected_fraction', 0.0) or 0.0
            )
            def _audit_metric(name, default=0.0):
                try:
                    value = float(train_metrics.get(name, default))
                except (TypeError, ValueError):
                    return float(default)
                return value if math.isfinite(value) else float(default)

            trained_rows = int(train_metrics.get('trained_correction_rows', 0) or 0)
            trained_summary = (
                f"trained corrections ({trained_rows}) top1 "
                f"{_audit_metric('trained_correction_top1_before'):.1%}->"
                f"{_audit_metric('trained_correction_top1_after'):.1%}, "
                f"KL gain {_audit_metric('trained_correction_kl_reduction'):+.3f} | "
                if trained_rows else "trained corrections n/a | "
            )
            train_summary = (
                f"{total_train_steps} x {base_batch_size:,} | replay rows/games "
                f"{replay_coverage:.0%}/{float(replay_quality_stats.get('train_game_coverage', 0.0) or 0.0):.0%}, "
                f"{replay_passes:.2f}x, "
                f"champion {champion_selected_fraction:.0%} | "
                f"loss {avg_loss:.3f} (P {avg_policy:.3f}, V {avg_value:.3f}) | "
                f"policy top1/top3 {float(train_metrics.get('policy_top1_acc', 0.0) or 0.0):.1%}/"
                f"{float(train_metrics.get('policy_top3_acc', 0.0) or 0.0):.1%} | "
                f"{trained_summary}held-out corrections top1 "
                f"{_audit_metric('correction_audit_top1_before'):.1%}->"
                f"{_audit_metric('correction_audit_top1_after'):.1%}, "
                f"KL {_audit_metric('correction_audit_target_kl_reduction'):+.3f}, "
                f"Q-gap {_audit_metric('correction_audit_q_delta_mean'):.3f}, "
                f"H {_audit_metric('correction_audit_target_entropy_mean'):.2f}, "
                f"share {_audit_metric('correction_audit_correction_fraction'):.1%} "
                f"(audit {_audit_metric('correction_audit_coverage'):.1%}) | "
                f"holdout {int(train_metrics.get('holdout_rows', 0) or 0):,}: "
                f"P-KL {_audit_metric('holdout_policy_kl_reduction'):+.3f}, "
                f"other KL {_audit_metric('holdout_noncorrection_kl_reduction'):+.3f}, "
                f"V-CE {_audit_metric('holdout_value_wdl_ce_reduction'):+.3f} | "
                f"LR {current_lr:.2e}"
            )
            value_std_ratio = (
                avg_value_pred_std / avg_target_value_std
                if avg_target_value_std > 1e-8
                else 0.0
            )
            age_summary = "-"
            if recent_sample_age_p50 is not None and recent_sample_age_p90 is not None:
                age_summary = f"recent {recent_sample_age_p50:.1f}/{recent_sample_age_p90:.1f}"
                if champion_sample_age_p90 is not None:
                    age_summary += f", champion p90 {champion_sample_age_p90:.1f} iter"
            value_summary = (
                f"MAE {float(train_metrics.get('value_mae', 0.0) or 0.0):.3f} | "
                f"WDL acc {float(train_metrics.get('value_wdl_acc', 0.0) or 0.0):.1%} | "
                f"draw P/target {float(train_metrics.get('value_pred_draw_probability', 0.0) or 0.0):.1%}/"
                f"{float(train_metrics.get('value_target_draw_fraction', 0.0) or 0.0):.1%} | "
                f"opening std ratio {float(train_metrics.get('value_std_ratio_opening', value_std_ratio) or value_std_ratio):.2f} | "
                f"replay age {age_summary}"
            )
            if brier_change is not None:
                value_summary += (
                    f" | holdout Brier gain {brier_change['reduction']:+.4f} "
                    f"(SE {brier_change['game_cluster_se']:.4f}, {brier_change['games']} games)"
                )
            if optimizer_brier_change is not None:
                value_summary += (
                    f" | optimizer alone {optimizer_brier_change['reduction']:+.4f} "
                    f"(SE {optimizer_brier_change['game_cluster_se']:.4f})"
                )
            if general_holdout_after is not None and general_holdout_after.wdl_calibration:
                wdl_all = general_holdout_after.wdl_calibration['all']
                if 'score_bias' in wdl_all:
                    value_summary += f" | holdout W-L bias {wdl_all['score_bias']:+.3f}"
            if eval_infrastructure_failed:
                eval_summary = (
                    "MCTS skipped after transient inference failure; "
                    "training continued with a fresh server scheduled next iteration"
                )
            elif paired_promotion and should_run_mcts_eval:
                arena_status = (paired_arena_result or {}).get('status', 'unavailable')
                eval_parts = [
                    f"paired arena {arena_status}: {score_rate:.1%} "
                    f"(W/D/L {eval_wins}/{eval_draws}/{eval_losses}, {eval_unresolved} unresolved, "
                    f"{int(eval_games_total or 0)} scored)"
                    if score_rate is not None else f"paired arena {arena_status}, no paired score recorded"
                ]
                played = (paired_arena_result or {}).get('dispatched_games')
                if played and played != eval_games_total:
                    eval_parts.append(f"{played} played including lookahead")
                if no_mcts_score_rate is not None:
                    eval_parts.append(f"periodic raw-NN {no_mcts_score_rate:.1%}")
                if anchor_score_rate is not None:
                    eval_parts.append(f"fixed IL {anchor_score_rate:.1%}")
                eval_summary = " | ".join(eval_parts)
            elif score_rate is not None:
                eval_parts = [
                    f"MCTS {score_rate:.1%} (LB {float(score_lower_bound or 0.0):.1%}, "
                    f"W/D/L {eval_wins}/{eval_draws}/{eval_losses}, "
                    f"{int(eval_games_total or 0)}/"
                    f"{funnel_preliminary_games + funnel_medium_games + funnel_advanced_games} games)"
                ]
                if no_mcts_score_rate is not None:
                    eval_parts.append(
                        f"raw match {no_mcts_score_rate:.1%}; independent search shift "
                        f"{float(score_rate - no_mcts_score_rate):+.1%}"
                    )
                if anchor_score_rate is not None:
                    eval_parts.append(
                        f"fixed IL {anchor_score_rate:.1%} (LB {float(anchor_score_lower_bound or 0.0):.1%})"
                    )
                eval_summary = " | ".join(eval_parts)
            elif no_mcts_score_rate is not None:
                eval_summary = (
                    f"NN-only {no_mcts_score_rate:.1%} (W/D/L {no_mcts_wins}/{no_mcts_draws}/{no_mcts_losses}) "
                    f"| MCTS eval in {until_mcts_eval} iter"
                )
            else:
                eval_summary = f"not scheduled; MCTS eval in {until_mcts_eval} iter"

            historical_score = train_metrics.get('historical_eval_score_rate')
            if historical_score is not None:
                eval_summary += (
                    f" | vs {train_metrics['historical_eval_reference']} {train_metrics['historical_eval_iteration']} "
                    f"{historical_score:.1%} ({train_metrics['historical_eval_games']} games)"
                )

            bottleneck, bottleneck_share = dominant_stage(iteration_stage_times)
            stage_summary = _format_iteration_stage_summary(iteration_stage_times)
            print_panel(
                f"ITERATION {iteration + 1}/{total_iterations} | {format_duration(iteration_total_time_s)}",
                [
                    (
                        "self-play",
                        f"{completed_games} games | +{positions_added:,} positions ({storage_keep_rate:.0%} kept) | "
                        f"replay {positions_per_sec:.1f} pos/s | "
                        f"played {float((selfplay_stats or {}).get('played_positions_per_sec', 0.0) or 0.0):.1f} pos/s | "
                        f"buffer {len(replay_buffer):,}/{replay_buffer.max_size:,} | "
                        f"decisive/draw {decisive_rate:.1%}/{completed_draw_rate:.1%}",
                    ),
                    ("search", search_summary),
                    ("learning", train_summary),
                    ("transfer", _format_holdout_transfer(iteration_policy_transfer)),
                    ("replay", version_stats.format_mix()),
                    ("value", value_summary),
                    ("evaluation", eval_summary),
                    ("decision", promotion_status),
                    (
                        "runtime",
                        f"bottleneck {bottleneck} ({bottleneck_share:.0%}) | {stage_summary}",
                    ),
                ],
                notes=iteration_notes[:4],
            )
            _emit_iteration_profile()
            if promotion_holdout_exhausted_iteration == iteration + 1:
                print(
                    '\r\n=== Training stopped after saving the trained iteration: '
                    'promotion confirmation holdout exhausted ===\n'
                    f'{promotion_holdout_exhausted_reason}\n'
                    'Latest checkpoint and replay sidecar are synchronized; '
                    'refresh the holdout bank with demonstrably disjoint roots before resuming.'
                )
                break
            if _should_pause_after_iteration(
                iteration + 1,
                total_iterations,
                pause_after_iteration,
            ):
                paused_iteration = iteration + 1
                print(
                    f"\r\n=== Training paused after iteration "
                    f"{paused_iteration}/{total_iterations} ==="
                )
                break
    except RLTrainingInterrupted as exc:
        training_interrupted = True
        interrupted_stage = str(exc) or "self-play"
    except KeyboardInterrupt:
        training_interrupted = True
        interrupted_stage = "runtime"
    finally:
        close_eval_central_runtime(persistent_eval_runtime)
        _shutdown_selfplay_pool()

    logger.plot()
    logger.plot_rl_performance()
    logger.plot_rl_data_quality()
    if training_interrupted:
        _handle_graceful_interrupt(logger=logger, stage=interrupted_stage)
        return
    if paused_iteration is not None:
        print(
            f"\r\nCheckpoint and replay state are synchronized at iteration "
            f"{paused_iteration}. Resume this run without --fresh-canonical-il "
            "to continue the configured schedule."
        )
        return
    if promotion_holdout_exhausted_iteration is not None:
        print(
            'Training stopped cleanly after persisting the final completed iteration. '
            'No candidate was promoted because confirmation capacity was exhausted.'
        )
        return

    # `0` is a real best iteration: it means the immutable IL initialization
    # was never replaced. Never relabel that checkpoint as the final loop index.
    final_best_iteration = int(best_iteration)
    if final_best_iteration >= 0 and last_logged_iteration is not None:
        final_elo_enabled = bool(
            elo_coordinator.enabled
            and elo_coordinator.rl_elo_config.get("final_enabled", True)
        )
        final_elo_t0 = time.perf_counter() if final_elo_enabled else None
        elo_coordinator.evaluate_final_best(final_best_iteration, model_override=best_model)
        if final_elo_t0 is not None:
            logger.add_final_elo_runtime(
                int(last_logged_iteration or final_best_iteration),
                time.perf_counter() - final_elo_t0,
            )
        logger.plot()
        logger.plot_rl_performance()
        logger.plot_rl_data_quality()

    print("\r\n=== Training complete ===")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        _handle_graceful_interrupt(logger=None, stage="runtime")
    finally:
        _shutdown_selfplay_pool()
