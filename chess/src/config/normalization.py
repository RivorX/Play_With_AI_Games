"""Normalize readable staged YAML into the compact runtime contract."""

from __future__ import annotations

from copy import deepcopy
import math
from numbers import Integral, Real


def _with_defaults(defaults, values):
    """Recursively inject internal defaults while preserving explicit overrides."""
    result = deepcopy(defaults)
    for key, value in (values or {}).items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _with_defaults(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _validate_drop_path_rate(value, path):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f'{path} must be a finite numeric value in [0, 1)')
    rate = float(value)
    if not math.isfinite(rate) or not 0.0 <= rate < 1.0:
        raise ValueError(f'{path} must be a finite numeric value in [0, 1)')
    return rate


# The YAML is grouped by the pipeline stage that owns each knob.  Runtime code
# still receives the compact legacy-shaped mapping, so cache and training code
# do not need to know presentation details.
_DATA_PHASE_KEYS = {
    'phase_1_binary': ('min_elo', 'max_games', 'max_moves_per_game', 'game_filters'),
    'phase_2_split': ('train_split',),
    'phase_3_positions': ('positions_per_game',),
    'phase_4_deduplication': ('sample_dedup',),
    'phase_5_training_pool': ('target_positions', 'target_selection'),
    'phase_6_soft_targets': ('soft_targets',),
    'phase_7_epoch_sampling': ('train_sampling',),
}

_PATH_DEFAULTS = {
    'data_dir': 'data',
    'models_dir': 'models',
    'logs_dir': 'logs',
    'best_model_il': 'models/best_model_il.pt',
    'best_model_rl': 'models/best_model_rl.pt',
    'il_checkpoints_dir': 'models/IL',
    'rl_checkpoints_dir': 'models/RL',
}

_DATA_DEFAULTS = {
    'game_filters': {
        'enabled': True,
    },
    'positions_per_game': {
        'enabled': True,
        'selection_mode': 'smart',
    },
    'sample_dedup': {
        'enabled': True,
        'mode': 'fen',
        'include_turn': True,
        'include_history': True,
        'max_count': 1,
    },
    'target_selection': {
        'mode': 'count_aware',
        'soft_candidate_selection': {
            'enabled': True,
        },
    },
    'soft_targets': {
        'enabled': True,
        'source': 'raw_split',
        'mode': 'fen_no_counters',
        'include_turn': True,
        'include_history': False,
        'policy_rating_weight': {
            'enabled': True,
            'min_elo': 2300,
            'apply_to_value': True,
        },
    },
    'train_sampling': {
        'enabled': True,
    },
    'preprocess_threads': 'all',
    'soft_target_workers': 'auto',
    'soft_target_chunk_size': 'auto',
}

_AUTO_TUNE_DEFAULTS = {
    'use_for_rl': False,
    'cache_path': 'logs/il_auto_tune_cache.yaml',
    'dedicated_vram_utilization': 0.90,
    'max_batch_size': 24576,
    'batch_round_to': 256,
    'batch_selection': 'throughput',
    'throughput_candidate_count': 7,
    'throughput_tolerance': 0.03,
    'lr_test_min': 0.0002,
    'lr_test_max': 0.005,
    'lr_test_points': 10,
    'lr_test_steps': 20,
    'lr_min': 0.0002,
    'lr_max': 0.005,
}

_IL_DEFAULTS = {
    'dataloader_num_workers': 2,
    'drop_path_rate': 0.05,
    'lr_plateau_patience': 'auto',
    'lr_plateau_factor': 0.7,
    'lr_plateau_min_scale': 0.35,
    'lr_plateau_cooldown': 1,
    'lr_plateau_reset_patience': True,
}

_HARDWARE_DEFAULTS = {
    'device': 'cuda',
    'use_amp': True,
    'use_bfloat16': True,
    'use_compile': True,
    'num_workers': 4,
    'train_prefetch_factor': 1,
    'cuda_train_prefetch_queue_size': 2,
    'cuda_eval_prefetch_queue_size': 1,
    'dataloader_worker_restart_limit': 2,
    'dataloader_worker_failure_tail_tolerance_batches': 2,
    'dataloader_board_dtype': 'float16',
    'dataloader_return_numpy': True,
    'dataloader_block_shuffle': True,
    'dataloader_block_shuffle_size': 65536,
    'dataloader_train_in_order': False,
    'dataloader_val_in_order': False,
}

_CENTRAL_INFERENCE_DEFAULTS = {
    'enabled': True,
    'servers': 'auto',
    'auto_min_servers': 1,
    'auto_workers_per_server': 9,
    'auto_max_servers': 3,
    'max_batch_size': 384,
    'auto_batch_size': True,
    'flush_ms': 0.5,
    'transport_dtype': 'float16',
    'shared_memory_enabled': True,
    'shared_memory_slots_per_worker': 2,
    'shared_memory_slot_batch_size': 192,
    'cache_enabled': False,
    'cache_max_entries': 50000,
    'pinned_staging_enabled': False,
    # Measured on the production compiled path: overlapping compact D2H output
    # with the next forward improved long-run saturated throughput by 8.6%
    # (short runs varied) and reduced p95 latency by 10%. This remains an
    # internal implementation choice rather than a user-facing YAML knob.
    'output_pipeline_enabled': True,
    'use_bfloat16': False,
    'timeout_s': 0,
    'stall_warning_s': 15,
    'load_timeout_s': 300,
    'use_compile': True,
    # Eager central models can run one batch-1 forward during model loading.
    # This primes eager kernels before the first request, at explicit startup
    # cost; compiled models already warm every configured compile bucket.
    'eager_warmup_on_load': False,
    # Central batch sizes vary, so autotuning's new-shape cost outweighs
    # steady-state gains by default. Users may explicitly enable it.
    'cudnn_benchmark': False,
    'sync_timing': False,
}

_PLAY_DEFAULTS = {
    # Minimum time a completed move remains visible in the local play screen.
    # This is consumed only by the GUI turn worker, never by match/eval workers.
    'min_visible_move_seconds': 1.0,
    'match_workers': 'auto',
    'match_batch_games': 'auto',
    # Auto uses the already-loaded in-process models for a one-worker match;
    # central GPU batching remains available when multiple MCTS workers help.
    'match_central_inference': 'auto',
    # Play sessions are short-lived, so cold torch.compile warmup is usually
    # slower than eager startup. Set true only when the process/cache is warm.
    'match_central_inference_compile': False,
    # None means GUI matches end only on a legal chess result. Set a positive
    # ply count explicitly for short diagnostic matches.
    'match_max_moves': None,
}

_LOGGING_DEFAULTS = {
    'log_level': 'INFO',
    'print_every': 10,
    'il_plot_smoothing_enabled': True,
    'il_plot_smoothing_alpha': 0.65,
    'il_plot_smoothing_min_points': 5,
}

_ELO_DEFAULTS = {
    'stockfish_path': 'stockfish',
    'stockfish_time_limit': 0.10,
    'max_moves': 150,
    'stockfish_threads': 1,
    'stockfish_hash_mb': 32,
    'prioritize_training': True,
    'reserve_dataloader_workers': True,
    'stockfish_priority': 'below_normal',
    'paired_openings_enabled': True,
    'paired_openings_max_plies': 8,
    'nn_eval_workers': 4,
    'nn_eval_free_threads_utilization': 0.35,
    'il_async_process_restart_limit': 2,
    'batch_model_moves': True,
    'batch_raw_model_moves': False,
    'eval_elo_central_inference_enabled': True,
    'eval_elo_central_inference_servers': 1,
    'eval_elo_central_inference_max_batch_size': 64,
    'eval_elo_central_inference_use_compile': True,
    'eval_elo_central_client_groups': 1,
    'eval_elo_central_games_per_worker_chunk': 6,
    'eval_elo_central_target_chunks_per_group': 2,
    'eval_elo_central_max_chunk_games': 36,
    # Adaptive estimator implementation defaults. Stockfish supplies the
    # supported Elo range at runtime; no hand-maintained level list is needed.
    'adaptive_probe_games_per_level': 12,
    'adaptive_min_batch_games': 36,
    'adaptive_focus_games_per_level': 48,
    'adaptive_extra_games_per_level': 12,
    'adaptive_target_focus_levels': 2,
    'adaptive_max_total_games': 240,
    'adaptive_hard_max_total_games': 384,
    'adaptive_budget_extension_games': 48,
    'adaptive_target_standard_error': 35.0,
    'adaptive_min_games_for_se_stop': 144,
    'adaptive_refine_until_target_se': True,
    'nn_eval_adaptive_probe_games_per_level': 12,
    'nn_eval_adaptive_min_batch_games': 36,
    'nn_eval_adaptive_focus_games_per_level': 64,
    'nn_eval_adaptive_extra_games_per_level': 16,
    'nn_eval_adaptive_max_total_games': 256,
    'nn_eval_adaptive_target_standard_error': 30.0,
    'nn_eval_adaptive_min_games_for_se_stop': 128,
    'mcts_eval_workers': 0,
    'mcts_timed_parallel_games': 4,
    'mcts_eval_simulations': 192,
    'final_mcts_profile_multipliers': [0.5, 1.0, 2.0],
    'il_eval_every': 2,
}

_DEBUG_DEFAULTS = {
    'enabled': False,
    'il': {
        'profile_training': False,
        'print_profile_to_console': False,
        'log_gpu_memory': False,
        'print_batch0_diagnostics': False,
        'print_wdl_loss_diagnostics': False,
    },
    'rl': {
        'profile_training': False,
        'profile_mcts_detail': False,
        'profile_mcts_sample_rate': 64,
        'log_gpu_memory': False,
        'central_inference': {
            'verbose': False,
            'stall_warning_s': 15,
        },
    },
}


_RL_SECTION_PREFIXES = {
    'run': '',
    'self_play': 'self_play_',
    'search': 'mcts_',
    'training': '',
    'optimization': '',
    'replay': 'replay_',
    'evaluation': '',
    'losses': '',
}

_RL_KEY_ALIASES = {
    'self_play.max_batch_games_per_worker': 'max_batch_games_per_worker',
    'search.search_efficiency_feedback_enabled': 'mcts_search_efficiency_feedback_enabled',
    'self_play.teacher_policy_budget_weighting_enabled': 'self_play_teacher_policy_budget_weighting_enabled',
    'self_play.teacher_policy_min_budget_ratio': 'self_play_teacher_policy_min_budget_ratio',
    'self_play.teacher_q_min_budget_ratio': 'self_play_teacher_q_min_budget_ratio',
    'self_play.cap_kl_weighted_fraction': 'self_play_cap_kl_weighted_fraction',
    'self_play.syzygy_paths': 'syzygy_paths',
    'self_play.syzygy_auto_download_enabled': 'syzygy_auto_download_enabled',
    'losses.policy': 'policy_loss_weight',
    'losses.value': 'value_loss_weight',
    'losses.value_scalar_aux': 'value_scalar_aux_loss_weight',
    'losses.value_search_consistency': 'value_search_consistency_loss_weight',
    'losses.moves_left': 'moves_left_loss_weight',
    'losses.search_q': 'search_q_loss_weight',
    'losses.policy_surprise_weight': 'policy_surprise_weight',
    'losses.policy_retention_weight': 'policy_retention_weight',
    'losses.policy_stale_discount': 'policy_stale_discount',
    'losses.correction_confidence_weight': 'correction_confidence_weight',
    'losses.iteration_policy_kl': 'iteration_policy_kl_weight',
    'losses.iteration_wdl_kl': 'iteration_wdl_kl_weight',
}


# Stable implementation defaults. Public loss settings are also declared in
# the grouped YAML and normalized here for flat/legacy configs.
_RL_DEFAULTS = {
    'drop_path_rate': 0.02,
    # Optional loss-side KL attention is disabled when cap retention already uses KL.
    'policy_surprise_weight': 0.0,
    # Self-play/search runtime.
    'self_play_worker_cap_multiplier': 1.7, 'self_play_torch_threads': 1,
    'self_play_history_fp16': True, 'self_play_central_inference_enabled': True,
    'self_play_share_trees': True,
    'self_play_compile_lock_timeout_s': 900, 'self_play_save_every_games': 1,
    'self_play_auto_claim_draw': True, 'self_play_claim_repetition_after_moves': 64,
    'self_play_claim_draw_after_moves': 120, 'syzygy_enabled': True,
    'syzygy_auto_download_enabled': False, 'self_play_progress_interval_games': 5,
    'self_play_opening_diversity_enabled': True,
    'self_play_opening_pool_path': None, 'self_play_opening_pool_sha256': None,
    'self_play_teacher_policy_budget_weighting_enabled': False,
    'self_play_teacher_policy_min_budget_ratio': 0.60,
    'self_play_cap_kl_weighted_fraction': 0.0,
    # A bounded archive-start share improves value-target independence without
    # replacing the normal initial-position distribution.
    'self_play_hard_start_fraction': 0.20, 'self_play_hard_start_min_age': 1,
    # Trajectory-RGSC keeps one bounded prioritized opening archive. The paper's
    # 50% restart rate is deliberately not copied before a chess ablation; the
    # existing 20% total hard-start budget remains the distribution guard.
    'search_control_enabled': True, 'search_control_archive_capacity': 800,
    'search_control_min_archive_size': 16, 'search_control_rank_alpha': 0.50,
    'search_control_ema_alpha': 0.50,
    # Refresh a bounded cohort of stale replay targets using standard search.
    'replay_reanalyse_enabled': True, 'replay_reanalyse_interval': 1,
    'replay_reanalyse_fraction': 0.005, 'replay_reanalyse_max_positions': 512,
    'replay_reanalyse_min_age': 2, 'replay_reanalyse_min_staleness': 2,
    'replay_reanalyse_max_refreshes': 2, 'replay_reanalyse_simulations': 192,
    'replay_reanalyse_batch_positions': 96,
    # Importing PyTorch commits about 1 GiB per Windows process even when the
    # central-inference worker holds no model. Nine workers still provide broad
    # 48-game request batches while avoiding the 18-process RAM cliff on 32 GiB.
    'self_play_device': 'cuda', 'self_play_worker_auto_multiplier': 0.75,
    'max_batch_games_per_worker': 64,
    'mcts_algorithm': 'gumbel',
    'mcts_dynamic_budget_strategy': 'feedback',
    'mcts_search_efficiency_feedback_enabled': True,
    'mcts_gumbel_root_schedule': 'standard',
    'mcts_gumbel_reuse_q_scale': 'fresh',
    'mcts_gumbel_c_scale': 0.15, 'mcts_gumbel_q_range_floor': 0.25,
    'mcts_gumbel_q_confidence_visits': 1.0,
    'mcts_gumbel_calibrate_q_range': True,
    'mcts_gumbel_target_q_confidence_visits': None,
    'mcts_gumbel_target_q_evidence': False,
    # Exponent 1 preserves the historical linear Q-growth exactly. Values
    # below 1 soften only the visit-driven growth after the knee.
    'mcts_gumbel_q_scale_visit_knee': 256.0,
    'mcts_gumbel_q_scale_visit_exponent': 1.0,
    'mcts_gumbel_target_temperature': 0.95,
    'mcts_root_mate_check': True,
    'mcts_solver_enabled': True,
    'mcts_gumbel_adaptive_width': False,
    'mcts_single_root_batch_cap': 0,
    'mcts_local_cuda_graph_forward': None,
    'mcts_reuse_tree': True, 'mcts_tree_reuse_visit_credit_enabled': True,
    'mcts_cache_history_tensors': True,
    'mcts_temperature': 0.0, 'mcts_temperature_threshold': 0,
    # Optimizer/replay mechanics.
    # When opted in, training forwards use stored BatchNorm running statistics
    # while keeping affine gradients and all other train-mode modules active.
    'freeze_batchnorm_stats': False,
    'train_dynamic_batch_size_enabled': True, 'train_batch_size_round_to': 256,
    'train_batch_size_min': 1024, 'train_batch_size_max': 6144,
    'train_epochs_per_iteration': 1, 'train_max_steps_per_iteration': 0,
    'no_decay_weight_decay': 0.0,
    'rl_diagnostic_ema_alpha': 0.35, 'use_lr_schedule': True,
    'use_augmentation': True,
    'augment_horizontal_flip': True, 'replay_buffer_bootstrap_positions_per_iteration': 'auto',
    'replay_buffer_ema_alpha': 0.15, 'replay_buffer_min_size': 4096,
    'replay_buffer_capacity_round_to': 256, 'replay_fp16': True,
    'replay_max_policy_targets': 218,
    'replay_dynamic_cap_enabled': True, 'replay_champion_fraction': 0.15,
    'replay_cap_fraction_decisive': 0.70, 'replay_cap_fraction_draw': 0.65,
    'replay_cap_min_positions': 24, 'replay_cap_max_positions': 120,
    # Evaluation/promotion mechanics.
    'eval_worker_restart_limit': 2, 'eval_cpu_threads_to_reserve': 0, 'eval_torch_threads': 1,
    'eval_workers': 'auto', 'eval_batch_games': 32,
    'eval_parallel_worker_start': True, 'eval_parallel_worker_start_threads': 4,
    'eval_mcts_simulations_multiplier': 1.0, 'eval_max_moves': 320,
    'eval_central_inference_enabled': True,
    'eval_central_inference_min_games': 2, 'eval_auto_claim_draw': True,
    'eval_claim_repetition_after_moves': 70, 'eval_claim_draw_after_moves': 180,
    # Raw NN remains a same-cadence diagnostic for MCTS-to-network absorption.
    'eval_no_mcts_enabled': True, 'eval_no_mcts_every': 2,
    'eval_no_mcts_use_fixed_openings': True, 'eval_funnel_preliminary_simulations': 'auto',
    'eval_funnel_preliminary_simulations_multiplier': 1.0,
    'eval_funnel_later_simulations_multiplier': 1.0,
    # Funnel stages use one search budget and disjoint paired openings, so every
    # completed game contributes to the cumulative decision.
    'eval_funnel_preliminary_true_win_rate': 0.0,
    'eval_funnel_medium_simulations': 'auto', 'eval_funnel_medium_true_win_rate': 0.0,
    'eval_funnel_advanced_simulations': 'auto', 'eval_fixed_openings_enabled': True,
    'eval_fixed_openings_pair_games': True, 'eval_fixed_openings_max_plies': 8,
    'score_rate_threshold': 0.53,
    'promotion_stat_gate_enabled': True, 'promotion_stat_gate_z': 1.645,
    'actor_guard_confidence_z': 1.28,
    'promotion_score_lower_bound_min': 0.50, 'promotion_require_anchor_non_regression': False,
    # Kept only when reading legacy configs; raw NN can never gate promotion.
    'promotion_no_mcts_score_rate_min': 0.48,
    'promotion_anchor_min_score_rate': 0.50, 'promotion_anchor_min_true_win_rate': 0.0,
    'promotion_anchor_no_mcts_gate_enabled': False,
    'promotion_anchor_no_mcts_score_rate_min': 0.50,
    'promotion_anchor_no_mcts_score_lower_bound_min': 0.47,
    'anchor_no_mcts_max_games': 512,
    # MCTS-only promotion compares directly with the current champion. The IL
    # anchor path remains available for legacy/ablation configs but is not loaded.
    'anchor_eval_enabled': False,
    'anchor_eval_mcts_simulations': 'auto', 'anchor_eval_mcts_simulations_multiplier': 1.0,
    'anchor_eval_use_fixed_openings': True,
    'value_metric_weight_min': 0.20,
    'value_metric_max_fullmove': 80, 'value_phase_opening_max_fullmove': 12,
    'value_phase_endgame_min_fullmove': 40, 'value_phase_max_fullmove': 120,
}


def normalize_data_config(config):
    """Flatten staged ``data:`` YAML into the mapping consumed by training code.

    Old flat configs continue to work.  New staged values take precedence when
    both forms are present, which makes an intentional migration unambiguous.
    The input mapping is updated in place and returned for convenient use just
    after YAML loading.
    """
    if not isinstance(config, dict):
        return config
    data = config.get('data')
    if not isinstance(data, dict):
        config['data'] = deepcopy(_DATA_DEFAULTS)
        config['paths'] = _with_defaults(_PATH_DEFAULTS, config.get('paths', {}))
        return config

    has_staged_data = any(name in data for name in _DATA_PHASE_KEYS)
    if not has_staged_data:
        config['data'] = _with_defaults(_DATA_DEFAULTS, data)
        config['paths'] = _with_defaults(_PATH_DEFAULTS, config.get('paths', {}))
        return config

    normalized = dict(data)
    for phase_name, keys in _DATA_PHASE_KEYS.items():
        phase_cfg = data.get(phase_name, {})
        normalized.pop(phase_name, None)
        if not isinstance(phase_cfg, dict):
            continue
        for key in keys:
            if key in phase_cfg:
                normalized[key] = phase_cfg[key]

    runtime_cfg = data.get('runtime', {})
    normalized.pop('runtime', None)
    if isinstance(runtime_cfg, dict):
        normalized.update(runtime_cfg)

    config['data'] = _with_defaults(_DATA_DEFAULTS, normalized)
    config['paths'] = _with_defaults(_PATH_DEFAULTS, config.get('paths', {}))
    return config


def _effective_search_control_archive_capacity(rl_cfg):
    """Keep enough archive diversity for each iteration's regret starts."""
    planned_regret_starts = int(round(
        int(rl_cfg.get('games_per_iteration', 0) or 0)
        * max(0.0, min(1.0, float(rl_cfg.get('self_play_hard_start_fraction', 0.0) or 0.0)))
    ))
    return max(
        max(1, int(rl_cfg.get('search_control_archive_capacity', 800) or 800)),
        4 * planned_regret_starts,
    )


def normalize_rl_config(config):
    """Flatten the grouped RL YAML and inject stable runtime defaults."""
    if not isinstance(config, dict):
        return config
    rl_cfg = config.get('reinforcement_learning')
    if not isinstance(rl_cfg, dict):
        return config

    has_grouped_rl = any(section in rl_cfg for section in _RL_SECTION_PREFIXES)
    if not has_grouped_rl:
        rl_cfg['drop_path_rate'] = _validate_drop_path_rate(
            rl_cfg.get('drop_path_rate', 0.02),
            'reinforcement_learning.drop_path_rate',
        )
        _reject_removed_policy_correction_mixture(rl_cfg)
        rl_cfg.setdefault('mcts_algorithm', 'gumbel')
        _validate_mcts_algorithm(rl_cfg['mcts_algorithm'])
        rl_cfg.setdefault('mcts_dynamic_budget_strategy', 'feedback')
        _validate_dynamic_budget_strategy(rl_cfg['mcts_dynamic_budget_strategy'])
        rl_cfg.setdefault('mcts_search_efficiency_feedback_enabled', True)
        _validate_search_efficiency_feedback_enabled(
            rl_cfg['mcts_search_efficiency_feedback_enabled']
        )
        _validate_dynamic_budget_config(rl_cfg)
        rl_cfg.setdefault('syzygy_auto_download_enabled', False)
        rl_cfg.pop('mcts_budget_mode', None)
        rl_cfg.pop('mcts_move_time_seconds', None)
        rl_cfg.setdefault('mcts_gumbel_root_schedule', 'standard')
        _validate_gumbel_root_schedule(rl_cfg['mcts_gumbel_root_schedule'])
        rl_cfg.setdefault('mcts_local_cuda_graph_forward', None)
        _validate_local_cuda_graph_forward(rl_cfg['mcts_local_cuda_graph_forward'])
        rl_cfg.setdefault('mcts_gumbel_reuse_q_scale', 'fresh')
        _validate_gumbel_reuse_q_scale(rl_cfg['mcts_gumbel_reuse_q_scale'])
        rl_cfg.setdefault('mcts_gumbel_q_scale_visit_knee', 256.0)
        rl_cfg.setdefault('mcts_gumbel_q_scale_visit_exponent', 1.0)
        _validate_q_confidence_visits(rl_cfg)
        _validate_gumbel_q_scale_visit_curve(
            rl_cfg['mcts_gumbel_q_scale_visit_knee'],
            rl_cfg['mcts_gumbel_q_scale_visit_exponent'],
        )
        _reject_removed_fixed_teacher_budget_keys(rl_cfg)
        _validate_teacher_policy_budget_config(rl_cfg)
        _validate_rl_training_options(rl_cfg)
        rl_cfg['search_control_effective_archive_capacity'] = (
            _effective_search_control_archive_capacity(rl_cfg)
        )
        _preflight_configured_opening_pool(config, rl_cfg)
        return config

    normalized = dict(_RL_DEFAULTS)
    # Mixed configs appear during staged migrations and manual experiments.
    # Preserve legacy flat values, then let the grouped representation win on
    # conflicts because it is the current public format.
    for key, value in rl_cfg.items():
        if key not in _RL_SECTION_PREFIXES and key != 'stockfish_elo':
            normalized[key] = value
    for section, prefix in _RL_SECTION_PREFIXES.items():
        values = rl_cfg.get(section, {})
        if not isinstance(values, dict):
            continue
        for key, value in values.items():
            runtime_key = _RL_KEY_ALIASES.get(f'{section}.{key}', f'{prefix}{key}')
            normalized[runtime_key] = value

    stockfish_cfg = rl_cfg.get('stockfish_elo')
    if isinstance(stockfish_cfg, dict):
        normalized['stockfish_elo'] = stockfish_cfg

    normalized['drop_path_rate'] = _validate_drop_path_rate(
        normalized.get('drop_path_rate', 0.02),
        'reinforcement_learning.drop_path_rate',
    )
    _reject_removed_fixed_teacher_budget_keys(normalized)
    _reject_removed_policy_correction_mixture(normalized)
    normalized['mcts_batch_size'] = int(normalized.get('mcts_simulations', 192))
    _validate_teacher_policy_budget_config(normalized)
    _validate_rl_training_options(normalized)
    _validate_mcts_algorithm(normalized['mcts_algorithm'])
    _validate_dynamic_budget_strategy(normalized['mcts_dynamic_budget_strategy'])
    _validate_search_efficiency_feedback_enabled(
        normalized['mcts_search_efficiency_feedback_enabled']
    )
    _validate_dynamic_budget_config(normalized)
    _validate_gumbel_root_schedule(normalized['mcts_gumbel_root_schedule'])
    _validate_local_cuda_graph_forward(normalized['mcts_local_cuda_graph_forward'])
    _validate_gumbel_reuse_q_scale(normalized['mcts_gumbel_reuse_q_scale'])
    _validate_q_confidence_visits(normalized)
    _validate_gumbel_q_scale_visit_curve(
        normalized['mcts_gumbel_q_scale_visit_knee'],
        normalized['mcts_gumbel_q_scale_visit_exponent'],
    )
    normalized.pop('mcts_budget_mode', None)
    normalized.pop('mcts_move_time_seconds', None)
    normalized['search_control_effective_archive_capacity'] = (
        _effective_search_control_archive_capacity(normalized)
    )
    config['reinforcement_learning'] = normalized
    _preflight_configured_opening_pool(config, normalized)
    return config


def _reject_removed_policy_correction_mixture(rl_cfg):
    """Reject the retired duplicate correction-CE objective explicitly."""
    legacy_key = 'policy_correction_mixture_weight'
    if legacy_key not in rl_cfg:
        return
    value = rl_cfg.pop(legacy_key)
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(
            'reinforcement_learning.losses.policy_correction_mixture_weight was '
            'removed; delete this setting (it is not an alias for policy_surprise_weight)'
        )
    if not math.isfinite(float(value)) or float(value) != 0.0:
        raise ValueError(
            'reinforcement_learning.losses.policy_correction_mixture_weight was '
            'removed; delete this setting and use the supported policy weighting mode'
        )


def _validate_policy_weight(value, key):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(
            f'reinforcement_learning.losses.{key} '
            'must be a finite number in [0.0, 1.0]'
        )
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(
            f'reinforcement_learning.losses.{key} '
            'must be a finite number in [0.0, 1.0]'
        )
    return value


def _validate_rl_training_options(rl_cfg):
    if rl_cfg.get('correction_rank_curve', 'tanh') not in ('tanh', 'atan'):
        raise ValueError("reinforcement_learning.losses.correction_rank_curve must be tanh or atan")
    if not isinstance(rl_cfg.get('tail_weight_averaging', False), bool):
        raise ValueError('reinforcement_learning.training.tail_weight_averaging must be boolean')
    if not isinstance(rl_cfg.get('dynamic_backbone_lr', False), bool):
        raise ValueError('reinforcement_learning.training.dynamic_backbone_lr must be boolean')
    if rl_cfg.get('dynamic_backbone_lr') and str(rl_cfg.get('optimizer', 'adamw')).lower() != 'adamw':
        raise ValueError('dynamic_backbone_lr requires the AdamW optimizer')
    rl_cfg['value_warmup_min_lr_ratio'] = _validate_unit_interval(
        rl_cfg.get('value_warmup_min_lr_ratio', 0.0),
        'reinforcement_learning.training.value_warmup_min_lr_ratio',
    )
    rl_cfg['replay_version_weight'] = _validate_unit_interval(
        rl_cfg.get('replay_version_weight', 0.5), 'reinforcement_learning.replay.version_weight',
    )
    for key in ('iteration_policy_kl', 'iteration_wdl_kl'):
        field = f'{key}_weight'
        value = rl_cfg.get(field, 0.0)
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value < 0:
            raise ValueError(f'reinforcement_learning.losses.{key} must be finite and non-negative')
        rl_cfg[field] = float(value)
    for key, default in (
        ('policy_surprise_weight', 0.0), ('correction_confidence_weight', 0.0),
        ('policy_retention_weight', 0.75), ('policy_stale_discount', 1.0),
        ('adaptive_policy_protection', 0.0),
        ('correction_rank_weight', 0.75),
    ):
        rl_cfg[key] = _validate_policy_weight(rl_cfg.get(key, default), key)
    if (
        float(rl_cfg.get('policy_surprise_weight', 0.0)) > 0.0
        and float(rl_cfg.get('self_play_cap_kl_weighted_fraction', 0.0)) > 0.0
    ):
        raise ValueError(
            'policy_surprise_weight and self_play.cap_kl_weighted_fraction are '
            'alternative KL-attention modes; set one of them to 0.0'
        )


def _validate_unit_interval(value, key):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f'{key} must be a finite number in [0.0, 1.0]')
    value = float(value)
    if not math.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f'{key} must be a finite number in [0.0, 1.0]')
    return value


def _validate_positive_int32(value, key):
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f'{key} must be an integer in [1, 2147483647]')
    value = int(value)
    if not 1 <= value <= 2_147_483_647:
        raise ValueError(f'{key} must be an integer in [1, 2147483647]')
    return value


def _reject_removed_fixed_teacher_budget_keys(rl_cfg):
    """Fail clearly when a config still requests the retired fixed split."""
    removed_keys = (
        'self_play_teacher_budget_split_enabled',
        'self_play_teacher_full_budget_fraction',
        'self_play_teacher_full_simulations',
        'self_play_teacher_fast_simulations',
    )
    present = [key for key in removed_keys if key in rl_cfg]
    if present:
        raise ValueError(
            'fixed teacher full/fast budget settings were removed; delete '
            + ', '.join(present)
            + ' and use the dynamic feedback budget with '
            'self_play.teacher_policy_budget_weighting_enabled'
        )


def _validate_teacher_policy_budget_config(rl_cfg):
    policy_weighting_enabled = rl_cfg.get(
        'self_play_teacher_policy_budget_weighting_enabled', False
    )
    if type(policy_weighting_enabled) is not bool:
        raise ValueError(
            'reinforcement_learning.self_play.teacher_policy_budget_weighting_enabled '
            'must be true or false'
        )
    min_policy_budget_ratio = _validate_unit_interval(
        rl_cfg.get('self_play_teacher_policy_min_budget_ratio', 0.60),
        'reinforcement_learning.self_play.teacher_policy_min_budget_ratio',
    )
    cap_fraction = _validate_unit_interval(
        rl_cfg.get('self_play_cap_kl_weighted_fraction', 0.0),
        'reinforcement_learning.self_play.cap_kl_weighted_fraction',
    )
    rl_cfg['self_play_teacher_policy_budget_weighting_enabled'] = (
        policy_weighting_enabled
    )
    rl_cfg['self_play_teacher_policy_min_budget_ratio'] = min_policy_budget_ratio
    rl_cfg['self_play_teacher_q_min_budget_ratio'] = _validate_unit_interval(
        rl_cfg.get('self_play_teacher_q_min_budget_ratio', min_policy_budget_ratio),
        'reinforcement_learning.self_play.teacher_q_min_budget_ratio',
    )
    rl_cfg['self_play_cap_kl_weighted_fraction'] = cap_fraction


def _validate_local_cuda_graph_forward(value):
    if value is not None and type(value) is not bool:
        raise ValueError(
            'reinforcement_learning.search.local_cuda_graph_forward must be '
            f'null, false, or true; got {value!r}'
        )


def _validate_search_efficiency_feedback_enabled(value):
    if type(value) is not bool:
        raise ValueError(
            'reinforcement_learning.search.search_efficiency_feedback_enabled '
            'must be true or false'
        )


def _validate_dynamic_budget_config(rl_cfg):
    """Validate the public per-root adaptive simulation-budget bounds."""
    for key in ('solver_enabled', 'gumbel_adaptive_width'):
        if type(rl_cfg.get('mcts_' + key, False)) is not bool:
            raise ValueError(f'reinforcement_learning.search.{key} must be true or false')
    if type(rl_cfg.get('mcts_root_mate_check', True)) is not bool:
        raise ValueError('reinforcement_learning.search.root_mate_check must be true or false')
    enabled_key = 'mcts_dynamic_budget_enabled'
    if enabled_key in rl_cfg and type(rl_cfg[enabled_key]) is not bool:
        raise ValueError(
            'reinforcement_learning.search.dynamic_budget_enabled must be true or false'
        )

    minimum_key = 'mcts_dynamic_budget_min'
    if minimum_key in rl_cfg:
        minimum = rl_cfg[minimum_key]
        if type(minimum) is not int or minimum < 16:
            raise ValueError(
                'reinforcement_learning.search.dynamic_budget_min must be an '
                'integer of at least 16'
            )

    multiplier_key = 'mcts_dynamic_budget_max_multiplier'
    if multiplier_key in rl_cfg:
        multiplier = rl_cfg[multiplier_key]
        try:
            multiplier_value = float(multiplier)
        except (TypeError, ValueError, OverflowError):
            multiplier_value = math.nan
        if (
            isinstance(multiplier, bool)
            or not isinstance(multiplier, Real)
            or not math.isfinite(multiplier_value)
            or multiplier_value < 1.0
        ):
            raise ValueError(
                'reinforcement_learning.search.dynamic_budget_max_multiplier '
                'must be a finite number greater than or equal to 1'
            )


def _validate_dynamic_budget_strategy(value):
    if not isinstance(value, str) or value not in {'prior', 'feedback'}:
        raise ValueError(
            'reinforcement_learning.search.dynamic_budget_strategy must be '
            f"'prior' or 'feedback'; got {value!r}"
        )


def _validate_gumbel_root_schedule(value):
    """Reject unknown Gumbel root scheduler names before runtime setup."""
    if not isinstance(value, str) or value not in {'standard', 'revisiting'}:
        raise ValueError(
            "reinforcement_learning.search.gumbel_root_schedule must be "
            f"'standard' or 'revisiting'; got {value!r}"
        )


def _validate_gumbel_reuse_q_scale(value):
    """Select the visit count used to scale retained root completed-Q values."""
    if not isinstance(value, str) or value not in {'fresh', 'total'}:
        raise ValueError(
            "reinforcement_learning.search.gumbel_reuse_q_scale must be "
            f"'fresh' or 'total'; got {value!r}"
        )


def _validate_q_confidence_visits(cfg):
    if not isinstance(cfg.setdefault('mcts_gumbel_calibrate_q_range', True), bool):
        raise ValueError('reinforcement_learning.search.gumbel_calibrate_q_range must be boolean')
    if not isinstance(cfg.setdefault('mcts_gumbel_target_q_evidence', False), bool):
        raise ValueError('reinforcement_learning.search.gumbel_target_q_evidence must be boolean')
    for key, default in (('gumbel_q_confidence_visits', 1.0), ('gumbel_target_q_confidence_visits', None)):
        value = cfg.setdefault('mcts_' + key, default)
        if value is None and default is None:
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f'reinforcement_learning.search.{key} must be finite and >= 0')


def _validate_gumbel_q_scale_visit_curve(knee, exponent):
    try:
        knee = float(knee)
        exponent = float(exponent)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            'reinforcement_learning.search.gumbel_q_scale_visit_knee and '
            'gumbel_q_scale_visit_exponent must be numeric'
        ) from exc
    if not math.isfinite(knee) or knee <= 0.0:
        raise ValueError(
            'reinforcement_learning.search.gumbel_q_scale_visit_knee must be finite and > 0'
        )
    if not math.isfinite(exponent) or exponent < 0.0 or exponent > 1.0:
        raise ValueError(
            'reinforcement_learning.search.gumbel_q_scale_visit_exponent must be in [0, 1]'
        )


def _validate_mcts_algorithm(value):
    """Reject unknown MCTS algorithms before search/runtime setup."""
    if not isinstance(value, str) or value != 'gumbel':
        raise ValueError(
            "reinforcement_learning.search.algorithm must be 'gumbel'; "
            f"got unsupported value {value!r}"
        )


def _normalize_inference_config(config):
    raw_inference_cfg = config.get('inference', {}) or {}
    if not isinstance(raw_inference_cfg, dict):
        raise ValueError('inference must be a mapping')
    inference_cfg = dict(raw_inference_cfg)
    inference_cfg.setdefault('search_efficiency_feedback_enabled', False)
    if type(inference_cfg['search_efficiency_feedback_enabled']) is not bool:
        raise ValueError('inference.search_efficiency_feedback_enabled must be true or false')
    mode = inference_cfg.get('budget_mode', 'simulations')
    if not isinstance(mode, str):
        raise ValueError("inference.budget_mode must be 'simulations' or 'time'")
    mode = mode.strip().lower()
    if mode == 'simulation':
        mode = 'simulations'
    if mode not in {'simulations', 'time'}:
        raise ValueError("inference.budget_mode must be 'simulations' or 'time'")
    inference_cfg['budget_mode'] = mode
    raw_seconds = inference_cfg.get('move_time_seconds', 0.2)
    if isinstance(raw_seconds, bool):
        raise ValueError(
            'inference.move_time_seconds must be a finite positive number'
        )
    try:
        seconds = float(raw_seconds)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            'inference.move_time_seconds must be a finite positive number'
        ) from exc
    if not math.isfinite(seconds) or seconds <= 0.0:
        raise ValueError(
            'inference.move_time_seconds must be a finite positive number'
        )
    inference_cfg['move_time_seconds'] = seconds
    config['inference'] = inference_cfg


def _preflight_configured_opening_pool(config, rl_cfg):
    """Fail before model/device setup if an opt-in opening pool is invalid."""
    path = rl_cfg.get('self_play_opening_pool_path')
    if path is None or not str(path).strip():
        return
    from src.selfplay.opening_pool import preflight_opening_pool

    history_positions = int(config.get('model', {}).get('history_positions', 0) or 0)
    digest = preflight_opening_pool(
        path,
        history_positions=history_positions,
        config=config,
    )
    configured_digest = rl_cfg.get('self_play_opening_pool_sha256')
    if configured_digest and str(configured_digest) != digest:
        raise ValueError(
            "Configured self-play opening pool SHA changed after preflight: "
            f"{configured_digest} != {digest}"
        )
    rl_cfg['self_play_opening_pool_sha256'] = digest


def normalize_config(config):
    """Normalize every grouped presentation section used by the runtime."""
    config = normalize_rl_config(normalize_data_config(config))
    project_cfg = config.get('project', {}) or {}
    # Training code consumes one root seed. Keep its user-facing owner in the
    # project section so every architecture and pipeline stage shares the same
    # reproducibility contract.
    config['seed'] = int(project_cfg.get('seed', config.get('seed', 490050)))
    config['auto_tune'] = _with_defaults(
        _AUTO_TUNE_DEFAULTS,
        config.get('auto_tune', {}),
    )
    config['imitation_learning'] = _with_defaults(
        _IL_DEFAULTS,
        config.get('imitation_learning', {}),
    )
    config['imitation_learning']['drop_path_rate'] = _validate_drop_path_rate(
        config['imitation_learning'].get('drop_path_rate', 0.05),
        'imitation_learning.drop_path_rate',
    )
    config['hardware'] = _with_defaults(
        _HARDWARE_DEFAULTS,
        config.get('hardware', {}),
    )
    config['central_inference'] = _with_defaults(
        _CENTRAL_INFERENCE_DEFAULTS,
        config.get('central_inference', {}),
    )
    config['play'] = _with_defaults(_PLAY_DEFAULTS, config.get('play', {}))
    try:
        visible_seconds = float(config['play']['min_visible_move_seconds'])
    except (TypeError, ValueError) as exc:
        raise ValueError(
            'play.min_visible_move_seconds must be a finite non-negative number'
        ) from exc
    if not math.isfinite(visible_seconds) or visible_seconds < 0:
        raise ValueError(
            'play.min_visible_move_seconds must be a finite non-negative number'
        )
    config['play']['min_visible_move_seconds'] = visible_seconds
    config['logging'] = _with_defaults(
        _LOGGING_DEFAULTS,
        config.get('logging', {}),
    )
    config['elo_estimation'] = _with_defaults(
        _ELO_DEFAULTS,
        config.get('elo_estimation', {}),
    )
    timed_parallel_games = config['elo_estimation'].get('mcts_timed_parallel_games', 4)
    if isinstance(timed_parallel_games, bool) or not isinstance(timed_parallel_games, int):
        raise ValueError('elo_estimation.mcts_timed_parallel_games must be a positive integer')
    if timed_parallel_games < 1:
        raise ValueError('elo_estimation.mcts_timed_parallel_games must be a positive integer')
    config['debug'] = _with_defaults(_DEBUG_DEFAULTS, config.get('debug', {}))
    _normalize_inference_config(config)
    return config
