"""Self-play game engine built on the canonical batched MCTS search."""

import math
import struct
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import torch

from src.game import backend as chess
from src.mcts.q_delta import (
    Q_DELTA_HIST_BINS as _Q_DELTA_HIST_BINS,
    RELIABLE_POLICY_TARGET_GAP_MIN,
    RELIABLE_POLICY_TARGET_TOP1_MIN,
    q_delta_histogram as _q_delta_histogram,
    q_delta_percentile_from_histogram as _q_delta_percentile_from_histogram,
)
from src.mcts.policy_budget import teacher_policy_weight_from_effective_simulations
from src.mcts.search import (
    MultiGameBatchMCTS,
    _EMPTY_HISTORY_TENSOR,
    _REPLAY_SOURCE_UNKNOWN,
    _SELFPLAY_SELFPLAY_OPENING_LINES,
    _board_position_key,
    _build_history_tensor_from_encoded,
    _build_sparse_policy_target_from_visits,
    _get_syzygy_oracle,
    _record_position_count,
    _replay_source_code,
    _resolve_replay_max_policy_targets,
    _resolve_selfplay_max_moves,
    _search_correction_metadata,
    _select_move_from_visits_safe,
)
from src.mcts.session import SearchSession
from src.models.data.se_cnn_v9.helpers import move_to_index
from src.training.rl.search_control import suffix_regret_targets
from src.selfplay.opening_pool import load_opening_pool


_OPENING_DIVERSITY_SEQUENCE_PLIES = 8
_GUMBEL_SEARCH_STAT_KEYS = (
    'gumbel_action_budget_sum',
    'gumbel_considered_actions_sum',
    'gumbel_initial_round_visits_sum',
    'gumbel_width_adapted_count',
)


def _hard_start_position_counts(hard_start, initial_board):
    """Return FIDE repetition counts when a hard start's legal prefix is known.

    ``position_history_uci`` is the complete move sequence from the standard
    initial position (or ``position_history_start_fen``) through ``initial_board``.
    FEN-only legacy starts retain their previous root-only count because their
    earlier repetition history cannot be inferred safely.
    """
    hard_start = dict(hard_start or {})
    if 'position_history_uci' not in hard_start:
        return {_board_position_key(initial_board): 1}

    start_fen = hard_start.get('position_history_start_fen')
    replay = chess.new_board(start_fen) if start_fen else chess.new_board()
    counts = {_board_position_key(replay): 1}
    for ply, raw_uci in enumerate(hard_start.get('position_history_uci') or ()):
        try:
            move = chess.move_from_uci(str(raw_uci))
        except Exception as exc:
            raise ValueError(
                f"Invalid hard-start history UCI at ply {ply}: {raw_uci!r}"
            ) from exc
        if move is None or move not in chess.legal_moves(replay):
            raise ValueError(
                f"Illegal hard-start history UCI at ply {ply}: {raw_uci!r}"
            )
        chess.apply_move(replay, move)
        key = _board_position_key(replay)
        counts[key] = int(counts.get(key, 0)) + 1

    if chess.board_fen(replay) != chess.board_fen(initial_board):
        raise ValueError(
            "Hard-start position_history_uci does not end at the supplied FEN: "
            f"{chess.board_fen(replay)!r} != {chess.board_fen(initial_board)!r}"
        )
    return counts


def _hard_start_history_repetition_counts(hard_start, initial_board, history_fens):
    """Recover frame repetition counts only when the supplied move prefix proves them."""
    hard_start = dict(hard_start or {})
    history_fens = list(history_fens or ())
    if not history_fens:
        return []
    if 'position_history_uci' not in hard_start:
        return [None] * len(history_fens)

    start_fen = hard_start.get('position_history_start_fen')
    replay = chess.new_board(start_fen) if start_fen else chess.new_board()
    counts = {}
    records = []

    def record_position(board):
        key = _board_position_key(board)
        prior = int(counts.get(key, 0))
        records.append((key, min(2, prior)))
        counts[key] = prior + 1

    record_position(replay)
    for raw_uci in hard_start.get('position_history_uci') or ():
        move = chess.move_from_uci(str(raw_uci))
        if move is None or move not in chess.legal_moves(replay):
            return [None] * len(history_fens)
        chess.apply_move(replay, move)
        record_position(replay)
    if chess.board_fen(replay) != chess.board_fen(initial_board):
        return [None] * len(history_fens)

    wanted = []
    for fen in history_fens:
        try:
            wanted.append(_board_position_key(chess.new_board(fen)))
        except Exception:
            return [None] * len(history_fens)
    prior_records = records[:-1]
    if len(wanted) > len(prior_records):
        return [None] * len(history_fens)
    suffix = prior_records[-len(wanted):] if wanted else []
    if [key for key, _count in suffix] != wanted:
        return [None] * len(history_fens)
    return [count for _key, count in suffix]


def _game_repetition_count_before_current(gs, board):
    if not bool(gs.get('position_history_complete', True)):
        return None
    key = _board_position_key(board)
    return max(0, int(gs.get('position_counts', {}).get(key, 0)) - 1)


def _optional_nonnegative_search_count(value):
    """Keep unavailable historical search accounting explicitly unknown."""
    if value is None:
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return parsed if parsed >= 0 else None


def _new_mcts_budget_quality_bucket():
    return {
        'samples': 0,
        'useful_change_count': 0,
        'policy_kl_sum': 0.0,
        'target_entropy_sum': 0.0,
        'fresh_sim_sum': 0.0,
        'fresh_sim_samples': 0,
        'fresh_budget_sum': 0.0,
    }


def _mcts_budget_quality_levels_summary(buckets):
    summary = {}
    for level, raw in buckets.items():
        samples = int(raw['samples'])
        fresh_samples = int(raw['fresh_sim_samples'])
        fresh_budget = float(raw['fresh_budget_sum'])
        summary[str(level)] = {
            'samples': samples,
            'useful_change_count': int(raw['useful_change_count']),
            'useful_change_rate': (
                float(raw['useful_change_count']) / float(samples)
                if samples > 0 else None
            ),
            'policy_kl_mean': (
                float(raw['policy_kl_sum']) / float(samples)
                if samples > 0 else None
            ),
            'target_entropy_mean': (
                float(raw['target_entropy_sum']) / float(samples)
                if samples > 0 else None
            ),
            'fresh_simulations_mean': (
                float(raw['fresh_sim_sum']) / float(fresh_samples)
                if fresh_samples > 0 else None
            ),
            'fresh_simulations_known_fraction': (
                float(fresh_samples) / float(samples)
                if samples > 0 else 0.0
            ),
            'fresh_sim_share': (
                float(raw['fresh_sim_sum']) / fresh_budget
                if fresh_budget > 0.0 else None
            ),
        }
    return summary


class _CompactSelfPlayHistoryEntry:
    """Compact internal candidate storage with the legacy indexed view.

    Games retain every candidate until the final trajectory length is known,
    then select coverage and optional KL weighted replay rows. Keep the
    sequence indices consumed by suffix_regret_targets and the postgame
    selector, while storing sparse tensors as exact bytes and scalar metadata
    as float64 bytes.
    """

    __slots__ = (
        'history_count',
        'ply_index',
        'policy_indices',
        'policy_values',
        'turn',
        'source_code',
        'legal_indices',
        'fen',
        'packed_metrics',
        'history_fens',
        'search_changed_top',
        'search_visits',
        'search_budget_assigned',
        'search_simulations_effective',
        'search_simulations_fresh',
        'search_visits_inherited_credit',
        'repetition_count',
        'history_repetition_counts',
        'played_action_index',
    )

    _LENGTH = 20
    _METRIC_OFFSETS = {
        9: 0,
        12: 1,
        13: 2,
        14: 3,
        15: 4,
        16: 5,
        5: 6,
    }

    def __init__(
        self,
        *,
        history_count,
        ply_index=None,
        policy_indices,
        policy_values,
        turn,
        source_code,
        legal_indices,
        fen,
        root_q,
        history_fens,
        search_changed_top,
        search_q_delta,
        best_q,
        played_q,
        orig_q,
        policy_kld,
        policy_weight=1.0,
        search_visits,
        search_budget_assigned=None,
        search_simulations_effective=None,
        search_simulations_fresh=None,
        search_visits_inherited_credit=None,
        repetition_count=None,
        history_repetition_counts=(),
        played_action_index=-1,
    ):
        self.history_count = int(history_count)
        self.ply_index = None if ply_index is None else int(ply_index)
        self.policy_indices = policy_indices.numpy().tobytes()
        self.policy_values = policy_values.numpy().tobytes()
        self.turn = turn
        self.source_code = int(source_code)
        self.legal_indices = legal_indices.numpy().tobytes()
        self.fen = fen
        self.packed_metrics = struct.pack(
            '<7d',
            float(root_q),
            float(search_q_delta),
            float(best_q),
            float(played_q),
            float(orig_q),
            float(policy_kld),
            float(policy_weight),
        )
        self.history_fens = history_fens
        self.search_changed_top = bool(search_changed_top)
        self.search_visits = int(search_visits)
        self.search_budget_assigned = _optional_nonnegative_search_count(
            search_budget_assigned
        )
        self.search_simulations_effective = _optional_nonnegative_search_count(
            search_simulations_effective
        )
        self.search_simulations_fresh = _optional_nonnegative_search_count(
            search_simulations_fresh
        )
        self.search_visits_inherited_credit = _optional_nonnegative_search_count(
            search_visits_inherited_credit
        )
        self.repetition_count = repetition_count
        self.history_repetition_counts = tuple(history_repetition_counts or ())
        self.played_action_index = int(played_action_index)

    def __len__(self):
        return self._LENGTH

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[idx] for idx in range(*index.indices(self._LENGTH)))
        index = int(index)
        if index < 0:
            index += self._LENGTH
        if index == 0:
            return self.history_count
        if index == 1:
            return self.policy_indices
        if index == 2:
            return self.policy_values
        if index == 3:
            return self.turn
        if index == 4:
            return 1.0
        if index == 6:
            return self.source_code
        if index == 7:
            return self.legal_indices
        if index == 8:
            return self.fen
        if index == 10:
            return self.history_fens
        if index == 11:
            return self.search_changed_top
        if index == 17:
            return self.search_visits
        if index == 18:
            return self.repetition_count
        if index == 19:
            return self.history_repetition_counts
        metric_index = self._METRIC_OFFSETS.get(index)
        if metric_index is not None:
            return struct.unpack_from('<d', self.packed_metrics, metric_index * 8)[0]
        raise IndexError(index)


def _merge_finalized_game_stats(target, source):
    """Merge completed game counters while preserving fractional KL sums."""
    if target is None:
        target = {
            key: ({} if isinstance(value, dict) else 0)
            for key, value in source.items()
        }
    for key, value in source.items():
        if key in {'opponent_source_counts', 'opening_sequence_counts'}:
            destination = target.setdefault(key, {})
            for label, count in value.items():
                destination[label] = int(destination.get(label, 0)) + int(count)
        elif key == 'opponent_source_results':
            destination = target.setdefault(key, {})
            for label, row in value.items():
                dst = destination.setdefault(
                    label, {'wins': 0, 'draws': 0, 'losses': 0, 'games': 0}
                )
                for field in ('wins', 'draws', 'losses', 'games'):
                    dst[field] += int(row.get(field, 0) or 0)
        elif key in {
            'teacher_cap_kld_selected_sum',
            'teacher_cap_kld_dropped_sum',
        }:
            target[key] = float(target.get(key, 0.0) or 0.0) + float(value or 0.0)
        else:
            target[key] = int(target.get(key, 0) or 0) + int(value or 0)
    return target


def _restore_compact_history_tensor(payload, dtype):
    """Recreate one ordinary CPU tensor from a compact candidate payload."""
    if not isinstance(payload, bytes):
        return payload
    if not payload:
        return torch.empty(0, dtype=dtype)
    return torch.frombuffer(bytearray(payload), dtype=dtype)


def _gumbel_search_stats_payload(stats):
    stats = dict(stats or {})
    return {
        key: int(stats.get(key, 0) or 0)
        for key in _GUMBEL_SEARCH_STAT_KEYS
    }


class SelfPlayEngine:
    """
    True batch self-play: multiple games in parallel, shared GPU eval batches.
    """

    def __init__(
        self,
        model,
        config,
        device,
        max_batch_games_per_worker,
        opponent_model=None,
        opponent_source_label="current",
        opponent_models_by_label=None,
        opponent_plan_labels=None,
        cohort_models=None,
        cohort_opponent_models_by_label=None,
        worker_rank=0,
    ):
        rl_cfg = config.get('reinforcement_learning', {})
        self.search_cohort_count = max(
            1, int(rl_cfg.get('self_play_search_cohort_count', 1) or 1)
        )
        self.search_cohort_mode = str(
            rl_cfg.get('self_play_search_cohort_mode', 'serialized') or 'serialized'
        ).strip().lower()
        if self.search_cohort_mode not in {'serialized', 'concurrent'}:
            raise ValueError(
                "reinforcement_learning.self_play_search_cohort_mode must be "
                "'serialized' or 'concurrent'"
            )
        self.per_game_rng_enabled = bool(
            rl_cfg.get(
                'self_play_per_game_rng_enabled',
                self.search_cohort_count > 1,
            )
        )
        if self.search_cohort_count > 1 and not self.per_game_rng_enabled:
            raise ValueError(
                "Grouped self-play search requires per-game RNG streams."
            )
        self.worker_rank = int(worker_rank)
        self.teacher_policy_budget_weighting_enabled = bool(
            rl_cfg.get('self_play_teacher_policy_budget_weighting_enabled', False)
        )
        self.teacher_policy_min_budget_ratio = min(
            1.0,
            max(0.0, float(rl_cfg.get('self_play_teacher_policy_min_budget_ratio', 0.60))),
        )
        self.cap_kl_weighted_fraction = min(
            1.0,
            max(0.0, float(rl_cfg.get('self_play_cap_kl_weighted_fraction', 0.0))),
        )
        self._root_rng_counter = 0
        self._search_cohort_pending = 0
        self._search_cohort_peak_pending = 0
        self._search_cohort_concurrent_rounds = 0
        self._search_executor = (
            ThreadPoolExecutor(
                max_workers=self.search_cohort_count,
                thread_name_prefix=f'selfplay-search-{self.worker_rank}',
            )
            if self.search_cohort_count > 1
            and self.search_cohort_mode == 'concurrent'
            else None
        )
        self.opening_pool_path = rl_cfg.get('self_play_opening_pool_path')
        if self.opening_pool_path:
            self.opening_lines = load_opening_pool(
                self.opening_pool_path,
                history_positions=int(config.get('model', {}).get('history_positions', 0) or 0),
                expected_sha256=rl_cfg.get('self_play_opening_pool_sha256'),
            )
        else:
            self.opening_lines = _SELFPLAY_SELFPLAY_OPENING_LINES

        self.model = model
        self.config = config
        self.device = device
        self.model.eval()
        self.opponent_model = opponent_model
        self.opponent_source_label = str(opponent_source_label or "current")
        self.mcts_phase_opening_max_fullmove = max(
            1,
            int(rl_cfg.get('value_phase_opening_max_fullmove', 12)),
        )
        self.mcts_phase_endgame_min_fullmove = max(
            self.mcts_phase_opening_max_fullmove + 1,
            int(rl_cfg.get('value_phase_endgame_min_fullmove', 40)),
        )

        if self.search_cohort_count > 1:
            if not isinstance(cohort_models, (list, tuple)) or len(cohort_models) != self.search_cohort_count:
                raise ValueError(
                    "Grouped self-play requires one isolated inference model per cohort."
                )
            learner_models = list(cohort_models)
            if any(candidate is None for candidate in learner_models):
                raise ValueError("Every grouped self-play cohort needs an inference model.")
            if len({id(candidate) for candidate in learner_models}) != len(learner_models):
                raise ValueError("Each grouped self-play cohort needs an isolated inference model.")
        else:
            learner_models = [model]
        self._learner_models_by_cohort = learner_models
        self._learner_mcts_by_cohort = [
            MultiGameBatchMCTS(
                cohort_model, config, device, search_context='self_play'
            )
            for cohort_model in learner_models
        ]
        self.mcts = self._learner_mcts_by_cohort[0]

        if self.search_cohort_count > 1 and cohort_opponent_models_by_label is not None:
            if (
                not isinstance(cohort_opponent_models_by_label, (list, tuple))
                or len(cohort_opponent_models_by_label) != self.search_cohort_count
            ):
                raise ValueError(
                    "Grouped self-play requires one opponent model map per cohort."
                )
            opponent_model_maps = [
                {
                    str(label): candidate
                    for label, candidate in dict(model_map or {}).items()
                    if candidate is not None
                }
                for model_map in cohort_opponent_models_by_label
            ]
            for label in set().union(*(set(row) for row in opponent_model_maps)):
                candidates = [row.get(label) for row in opponent_model_maps]
                present = [candidate for candidate in candidates if candidate is not None]
                if len({id(candidate) for candidate in present}) != len(present):
                    raise ValueError(
                        f"Opponent model {label!r} is shared across grouped search cohorts."
                    )
        else:
            first_map = {}
            if isinstance(opponent_models_by_label, dict):
                for label, opp_model in opponent_models_by_label.items():
                    if opp_model is not None:
                        first_map[str(label)] = opp_model
            elif opponent_model is not None:
                first_map[self.opponent_source_label] = opponent_model
            opponent_model_maps = [first_map]
            if self.search_cohort_count > 1:
                raise ValueError(
                    "Grouped self-play requires isolated opponent model maps per cohort."
                )

        self._opponent_mcts_by_cohort = [
            {
                str(label): MultiGameBatchMCTS(
                    opp_model, config, device, search_context='self_play'
                )
                for label, opp_model in model_map.items()
            }
            for model_map in opponent_model_maps
        ]
        self.opponent_models_by_label = opponent_model_maps[0]
        self.opponent_mcts_by_label = self._opponent_mcts_by_cohort[0]
        self.opponent_mcts = next(iter(self.opponent_mcts_by_label.values()), None)
        self.opponent_plan_labels = list(opponent_plan_labels or [])
        self.history_positions = int(self.mcts.history_positions)
        self.share_trees = bool(rl_cfg.get('self_play_share_trees', True))

        if device.type == 'cuda':
            self._learner_models_by_cohort = [
                candidate.to(memory_format=torch.channels_last)
                for candidate in self._learner_models_by_cohort
            ]
            self.model = self._learner_models_by_cohort[0]

        self.num_simulations = int(config['reinforcement_learning']['mcts_simulations'])
        self.temp_threshold = config['reinforcement_learning']['mcts_temperature_threshold']
        self.temperature = config['reinforcement_learning'].get('mcts_temperature', 1.0)
        self.max_moves = _resolve_selfplay_max_moves(config)
        self.auto_claim_draw = bool(rl_cfg.get('self_play_auto_claim_draw', False))
        self.claim_draw_after_moves = max(
            0,
            int(rl_cfg.get('self_play_claim_draw_after_moves', self.max_moves)),
        )
        self.claim_repetition_after_moves = max(
            0,
            int(rl_cfg.get('self_play_claim_repetition_after_moves', min(self.claim_draw_after_moves, 80))),
        )
        self.progress_report_interval_games = max(
            1,
            int(rl_cfg.get('self_play_progress_interval_games', 1)),
        )
        self.opening_diversity_enabled = bool(
            rl_cfg.get('self_play_opening_diversity_enabled', False)
        )
        self.opening_diversity_fraction = max(
            0.0,
            min(1.0, float(rl_cfg.get('self_play_opening_diversity_fraction', 0.5))),
        )
        self.opening_diversity_min_plies = max(
            0,
            int(rl_cfg.get('self_play_opening_diversity_min_plies', 2)),
        )
        self.opening_diversity_max_plies = max(
            self.opening_diversity_min_plies,
            int(rl_cfg.get('self_play_opening_diversity_max_plies', 6)),
        )
        self.adjudication_enabled = bool(rl_cfg.get('self_play_adjudication_enabled', False))
        self.adjudication_min_moves = max(
            0,
            int(rl_cfg.get('self_play_adjudication_min_moves', 80)),
        )
        self.adjudication_threshold = min(
            0.999,
            max(0.0, float(rl_cfg.get('self_play_adjudication_threshold', 0.92))),
        )
        self.adjudication_patience = max(
            1,
            int(rl_cfg.get('self_play_adjudication_patience', 6)),
        )
        self.syzygy = _get_syzygy_oracle(config)
        self.resignation_enabled = bool(rl_cfg.get('self_play_resignation_enabled', False))
        self.resignation_min_moves = max(
            0,
            int(rl_cfg.get('self_play_resignation_min_moves', 60)),
        )
        self.resignation_threshold = min(
            0.999,
            max(0.0, float(rl_cfg.get('self_play_resignation_threshold', 0.92))),
        )
        self.resignation_patience = max(
            1,
            int(rl_cfg.get('self_play_resignation_patience', 3)),
        )
        self.resignation_disable_fraction = max(
            0.0,
            min(1.0, float(rl_cfg.get('self_play_resignation_disable_fraction', 0.10))),
        )
        self.randomize_learner_color = bool(rl_cfg.get('self_play_randomize_learner_color', True))
        self.replay_dynamic_cap_enabled = bool(rl_cfg.get('replay_dynamic_cap_enabled', False))
        self.replay_cap_fraction_decisive = float(rl_cfg.get('replay_cap_fraction_decisive', 0.65))
        self.replay_cap_fraction_draw = float(rl_cfg.get('replay_cap_fraction_draw', 0.60))
        self.replay_cap_min_positions = int(rl_cfg.get('replay_cap_min_positions', 16))
        self.replay_cap_max_positions = int(rl_cfg.get('replay_cap_max_positions', 120))
        self.policy_target_max_moves = _resolve_replay_max_policy_targets(config)
        self.mcts_good_target_min_top_visit_prob = RELIABLE_POLICY_TARGET_TOP1_MIN
        self.mcts_good_target_min_visit_gap = RELIABLE_POLICY_TARGET_GAP_MIN
        self.store_frozen_best_positions = bool(
            rl_cfg.get('self_play_store_frozen_best_positions', True)
        )
        self.max_positions_per_game = max(
            0,
            int(rl_cfg.get('replay_max_positions_per_game', 32)),
        )
        self.hard_start_positions = list(rl_cfg.get('hard_start_positions', []) or [])

        self.max_batch_games_per_worker = max(1, int(max_batch_games_per_worker))
        self._progress_file = None  # Set externally to enable progress reporting
        self._games_completed = 0
        self._progress_base = 0
        self._plan_cursor = 0
        # Performance CSV/PNG should not depend on debug.rl.profile_training.
        # That flag controls console/debug verbosity, not collection of cheap counters.
        self.profile_enabled = True
        self._profile_stats = {}
        self.reset_profile_stats()

    def reset_profile_stats(self):
        self._profile_stats = {
            'move_selection_time': 0.0,
            'move_selection_calls': 0,
            'adjudication_time': 0.0,
            'adjudication_calls': 0,
            'syzygy_time': 0.0,
            'syzygy_calls': 0,
            'policy_target_build_time': 0.0,
            'policy_target_build_calls': 0,
            'policy_target_postgame_time': 0.0,
            'policy_target_postgame_calls': 0,
        }

    def _profile_add(self, key, value):
        if not self.profile_enabled:
            return
        self._profile_stats[key] = float(self._profile_stats.get(key, 0.0)) + float(value)

    def _profile_inc(self, key, value=1):
        if not self.profile_enabled:
            return
        self._profile_stats[key] = int(self._profile_stats.get(key, 0)) + int(value)

    def _merge_profile_stats(self, target, source):
        for key, value in dict(source or {}).items():
            if isinstance(value, (int, np.integer)):
                target[key] = int(target.get(key, 0)) + int(value)
            else:
                target[key] = float(target.get(key, 0.0)) + float(value)

    def _aggregate_engine_profile_stats(self):
        aggregated = dict(self._profile_stats)
        self._merge_profile_stats(
            aggregated,
            {f"learner_mcts_{k}": v for k, v in self.mcts.get_profile_stats().items()},
        )
        for label, opponent_mcts in self.opponent_mcts_by_label.items():
            self._merge_profile_stats(
                aggregated,
                {f"opponent_mcts_{label}_{k}": v for k, v in opponent_mcts.get_profile_stats().items()},
            )
        search_many_time = float(aggregated.get('learner_mcts_search_many_time', 0.0))
        batch_expand_time = float(aggregated.get('learner_mcts_batch_expand_eval_time', 0.0))
        batch_expand_calls = int(aggregated.get('learner_mcts_batch_expand_eval_calls', 0) or 0)
        board_tensor_time = float(aggregated.get('learner_mcts_board_to_tensor_time', 0.0))
        board_tensor_calls = int(aggregated.get('learner_mcts_board_to_tensor_calls', 0) or 0)
        nn_time = float(aggregated.get('learner_mcts_nn_inference_time', 0.0))
        nn_calls = int(aggregated.get('learner_mcts_nn_inference_calls', 0) or 0)
        nn_batch_items = int(aggregated.get('learner_mcts_nn_inference_batch_items', 0) or 0)
        selection_node_traversals = int(
            aggregated.get('learner_mcts_selection_node_traversals', 0) or 0
        )
        nn_h2d_time = float(aggregated.get('learner_mcts_nn_h2d_time', 0.0))
        nn_gpu_forward_time = float(aggregated.get('learner_mcts_nn_gpu_forward_time', 0.0))
        nn_gpu_postprocess_time = float(aggregated.get('learner_mcts_nn_gpu_postprocess_time', 0.0))
        nn_d2h_time = float(aggregated.get('learner_mcts_nn_d2h_time', 0.0))
        nn_legal_move_items = int(aggregated.get('learner_mcts_nn_legal_move_items', 0) or 0)
        central_requests = int(aggregated.get('learner_mcts_central_inference_requests', 0) or 0)
        central_batch_items = int(aggregated.get('learner_mcts_central_inference_server_batch_items', 0) or 0)
        central_request_put_time = float(aggregated.get('learner_mcts_central_inference_request_put_time', 0.0) or 0.0)
        central_remote_wait_time = float(aggregated.get('learner_mcts_central_inference_remote_wait_time', 0.0) or 0.0)
        central_server_queue_wait_time = float(aggregated.get('learner_mcts_central_inference_server_queue_wait_time', 0.0) or 0.0)
        central_server_descriptor_queue_wait_time = float(
            aggregated.get(
                'learner_mcts_central_inference_server_descriptor_queue_wait_time',
                0.0,
            ) or 0.0
        )
        central_server_batch_coalesce_wait_time = float(
            aggregated.get(
                'learner_mcts_central_inference_server_batch_coalesce_wait_time',
                0.0,
            ) or 0.0
        )
        central_server_total_time = float(aggregated.get('learner_mcts_central_inference_server_total_time', 0.0) or 0.0)
        central_server_concat_time = float(aggregated.get('learner_mcts_central_inference_server_concat_time', 0.0) or 0.0)
        central_server_h2d_time = float(aggregated.get('learner_mcts_central_inference_server_h2d_time', 0.0) or 0.0)
        central_server_forward_time = float(aggregated.get('learner_mcts_central_inference_server_forward_time', 0.0) or 0.0)
        central_server_d2h_time = float(aggregated.get('learner_mcts_central_inference_server_d2h_time', 0.0) or 0.0)
        for label in self.opponent_mcts_by_label.keys():
            prefix = f"opponent_mcts_{label}_"
            search_many_time += float(aggregated.get(prefix + 'search_many_time', 0.0))
            batch_expand_time += float(aggregated.get(prefix + 'batch_expand_eval_time', 0.0))
            batch_expand_calls += int(aggregated.get(prefix + 'batch_expand_eval_calls', 0) or 0)
            board_tensor_time += float(aggregated.get(prefix + 'board_to_tensor_time', 0.0))
            board_tensor_calls += int(aggregated.get(prefix + 'board_to_tensor_calls', 0) or 0)
            nn_time += float(aggregated.get(prefix + 'nn_inference_time', 0.0))
            nn_calls += int(aggregated.get(prefix + 'nn_inference_calls', 0) or 0)
            nn_batch_items += int(aggregated.get(prefix + 'nn_inference_batch_items', 0) or 0)
            selection_node_traversals += int(
                aggregated.get(prefix + 'selection_node_traversals', 0) or 0
            )
            nn_h2d_time += float(aggregated.get(prefix + 'nn_h2d_time', 0.0))
            nn_gpu_forward_time += float(aggregated.get(prefix + 'nn_gpu_forward_time', 0.0))
            nn_gpu_postprocess_time += float(aggregated.get(prefix + 'nn_gpu_postprocess_time', 0.0))
            nn_d2h_time += float(aggregated.get(prefix + 'nn_d2h_time', 0.0))
            nn_legal_move_items += int(aggregated.get(prefix + 'nn_legal_move_items', 0) or 0)
            central_requests += int(aggregated.get(prefix + 'central_inference_requests', 0) or 0)
            central_batch_items += int(aggregated.get(prefix + 'central_inference_server_batch_items', 0) or 0)
            central_request_put_time += float(aggregated.get(prefix + 'central_inference_request_put_time', 0.0) or 0.0)
            central_remote_wait_time += float(aggregated.get(prefix + 'central_inference_remote_wait_time', 0.0) or 0.0)
            central_server_queue_wait_time += float(aggregated.get(prefix + 'central_inference_server_queue_wait_time', 0.0) or 0.0)
            central_server_descriptor_queue_wait_time += float(
                aggregated.get(
                    prefix + 'central_inference_server_descriptor_queue_wait_time',
                    0.0,
                ) or 0.0
            )
            central_server_batch_coalesce_wait_time += float(
                aggregated.get(
                    prefix + 'central_inference_server_batch_coalesce_wait_time',
                    0.0,
                ) or 0.0
            )
            central_server_total_time += float(aggregated.get(prefix + 'central_inference_server_total_time', 0.0) or 0.0)
            central_server_concat_time += float(aggregated.get(prefix + 'central_inference_server_concat_time', 0.0) or 0.0)
            central_server_h2d_time += float(aggregated.get(prefix + 'central_inference_server_h2d_time', 0.0) or 0.0)
            central_server_forward_time += float(aggregated.get(prefix + 'central_inference_server_forward_time', 0.0) or 0.0)
            central_server_d2h_time += float(aggregated.get(prefix + 'central_inference_server_d2h_time', 0.0) or 0.0)
        aggregated['mcts_search_many_time'] = float(search_many_time)
        aggregated['mcts_batch_expand_eval_time'] = float(batch_expand_time)
        aggregated['mcts_batch_expand_eval_calls'] = int(batch_expand_calls)
        aggregated['mcts_board_to_tensor_time'] = float(board_tensor_time)
        aggregated['mcts_board_to_tensor_calls'] = int(board_tensor_calls)
        aggregated['mcts_nn_inference_time'] = float(nn_time)
        aggregated['mcts_nn_inference_calls'] = int(nn_calls)
        aggregated['mcts_nn_inference_batch_items'] = int(nn_batch_items)
        aggregated['mcts_selection_node_traversals'] = int(selection_node_traversals)
        aggregated['mcts_nn_h2d_time'] = float(nn_h2d_time)
        aggregated['mcts_nn_gpu_forward_time'] = float(nn_gpu_forward_time)
        aggregated['mcts_nn_gpu_postprocess_time'] = float(nn_gpu_postprocess_time)
        aggregated['mcts_nn_d2h_time'] = float(nn_d2h_time)
        aggregated['mcts_nn_legal_move_items'] = int(nn_legal_move_items)
        aggregated['mcts_central_inference_requests'] = int(central_requests)
        aggregated['mcts_central_inference_server_batch_items'] = int(central_batch_items)
        aggregated['mcts_central_inference_request_put_time'] = float(central_request_put_time)
        aggregated['mcts_central_inference_remote_wait_time'] = float(central_remote_wait_time)
        aggregated['mcts_central_inference_server_queue_wait_time'] = float(central_server_queue_wait_time)
        aggregated['mcts_central_inference_server_descriptor_queue_wait_time'] = float(
            central_server_descriptor_queue_wait_time
        )
        aggregated['mcts_central_inference_server_batch_coalesce_wait_time'] = float(
            central_server_batch_coalesce_wait_time
        )
        aggregated['mcts_central_inference_server_total_time'] = float(central_server_total_time)
        aggregated['mcts_central_inference_server_concat_time'] = float(central_server_concat_time)
        aggregated['mcts_central_inference_server_h2d_time'] = float(central_server_h2d_time)
        aggregated['mcts_central_inference_server_forward_time'] = float(central_server_forward_time)
        aggregated['mcts_central_inference_server_d2h_time'] = float(central_server_d2h_time)
        central_extra_metrics = (
            'central_inference_shared_requests',
            'central_inference_shared_bytes_avoided',
            'central_inference_compact_policy_requests',
            'central_inference_compact_output_bytes_avoided',
            'central_inference_shared_slot_wait_time',
            'central_inference_cache_queries',
            'central_inference_cache_bypassed_positions',
            'central_inference_cache_hits',
            'central_inference_dedup_hits',
            'central_inference_cache_suspensions',
            'central_inference_cache_reactivations',
            'central_inference_nn_evaluated_positions',
            'central_inference_server_cache_lookup_time',
            'central_inference_server_staging_copy_time',
            'central_inference_server_pipeline_wait_time',
            'central_inference_gpu_batch_fill_sum',
            'central_inference_server_batch_target_sum',
            'central_inference_server_output_finalize_wait_time',
            'central_inference_server_output_pipeline_requests',
            'central_inference_server_auto_calibrated_requests',
        )
        for metric in central_extra_metrics:
            total = aggregated.get(f'learner_mcts_{metric}', 0) or 0
            for label in self.opponent_mcts_by_label.keys():
                total += aggregated.get(f'opponent_mcts_{label}_{metric}', 0) or 0
            aggregated[f'mcts_{metric}'] = total
        extra_mcts_time_metrics = [
            'search_root_setup_time',
            'search_selection_time',
            'search_backprop_time',
            'native_tree_expand_sync_time',
            'native_tree_backup_time',
            'native_tree_import_time',
            'native_tree_sync_time',
            'search_metadata_time',
            'board_materialize_time',
            'terminal_checks_time',
            'batch_expand_dedup_terminal_time',
            'batch_expand_legal_moves_time',
            'batch_expand_move_index_time',
            'batch_expand_tensor_pack_time',
            'batch_expand_history_time',
            'batch_expand_input_pack_time',
            'batch_expand_legal_index_pack_time',
            'batch_expand_cpu_policy_time',
            'batch_expand_value_fanout_time',
        ]
        for metric in extra_mcts_time_metrics:
            total = float(aggregated.get(f'learner_mcts_{metric}', 0.0) or 0.0)
            for label in self.opponent_mcts_by_label.keys():
                total += float(aggregated.get(f'opponent_mcts_{label}_{metric}', 0.0) or 0.0)
            aggregated[f'mcts_{metric}'] = float(total)
        for metric in (
            'native_completed_q_calls',
            'native_tree_selection_batches',
            'native_tree_backup_batches',
            'native_tree_selected_leaves',
            'native_tree_import_nodes',
            'native_tree_import_edges',
        ):
            total = int(aggregated.get(f'learner_mcts_{metric}', 0) or 0)
            for label in self.opponent_mcts_by_label.keys():
                total += int(aggregated.get(f'opponent_mcts_{label}_{metric}', 0) or 0)
            aggregated[f'mcts_{metric}'] = int(total)
        aggregated['average_batch_size'] = float(nn_batch_items / nn_calls) if nn_calls > 0 else 0.0
        aggregated['central_average_batch_size'] = (
            float(central_batch_items / central_requests) if central_requests > 0 else 0.0
        )
        aggregated['central_remote_wait_ms_per_request'] = (
            1000.0 * float(central_remote_wait_time / central_requests) if central_requests > 0 else 0.0
        )
        aggregated['central_request_submit_ms_per_request'] = (
            1000.0 * float(central_request_put_time / central_requests) if central_requests > 0 else 0.0
        )
        aggregated['central_server_queue_wait_ms_per_request'] = (
            1000.0 * float(central_server_queue_wait_time / central_requests) if central_requests > 0 else 0.0
        )
        aggregated['central_descriptor_queue_wait_ms_per_request'] = (
            1000.0 * float(
                central_server_descriptor_queue_wait_time / central_requests
            ) if central_requests > 0 else 0.0
        )
        aggregated['central_batch_coalesce_wait_ms_per_request'] = (
            1000.0 * float(
                central_server_batch_coalesce_wait_time / central_requests
            ) if central_requests > 0 else 0.0
        )
        aggregated['central_server_forward_ms_per_request'] = (
            1000.0 * float(central_server_forward_time / central_requests) if central_requests > 0 else 0.0
        )
        aggregated['central_server_h2d_ms_per_request'] = (
            1000.0 * float(central_server_h2d_time / central_requests) if central_requests > 0 else 0.0
        )
        aggregated['central_server_d2h_ms_per_request'] = (
            1000.0 * float(central_server_d2h_time / central_requests) if central_requests > 0 else 0.0
        )
        aggregated['central_server_concat_ms_per_request'] = (
            1000.0 * float(central_server_concat_time / central_requests) if central_requests > 0 else 0.0
        )
        aggregated['central_server_total_ms_per_request'] = (
            1000.0 * float(central_server_total_time / central_requests) if central_requests > 0 else 0.0
        )
        aggregated['average_legal_moves_per_position'] = (
            float(nn_legal_move_items / nn_batch_items) if nn_batch_items > 0 else 0.0
        )
        aggregated['average_legal_moves_per_batch'] = (
            float(nn_legal_move_items / nn_calls) if nn_calls > 0 else 0.0
        )
        aggregated['inference_time_per_batch_ms'] = (
            1000.0 * float(nn_time) / float(nn_calls) if nn_calls > 0 else 0.0
        )
        aggregated['inference_time_per_position_ms'] = (
            1000.0 * float(nn_time) / float(nn_batch_items) if nn_batch_items > 0 else 0.0
        )
        worker_nn_wait_share_pct = 100.0 * float(nn_time) / max(1e-8, float(search_many_time))
        aggregated['worker_nn_wait_share_pct'] = float(
            max(0.0, min(100.0, worker_nn_wait_share_pct))
        )
        return aggregated

    def _prune_policy_target_visits(self, visit_counts):
        if not visit_counts:
            return visit_counts

        items = sorted(
            ((move, float(count)) for move, count in visit_counts.items() if float(count) > 0.0),
            key=lambda pair: (-pair[1], pair[0].uci()),
        )
        if not items:
            return visit_counts
        kept = items[:self.policy_target_max_moves]
        return {move: int(max(1.0, round(count))) for move, count in kept}

    def _prune_policy_target_weights(self, policy_weights):
        """Limit a Gumbel improved-policy target without quantizing probabilities."""
        if not policy_weights:
            return policy_weights
        items = sorted(
            ((move, float(weight)) for move, weight in policy_weights.items() if float(weight) > 0.0),
            key=lambda pair: (-pair[1], pair[0].uci()),
        )
        return dict(items[:self.policy_target_max_moves])

    def _mcts_phase_for_board(self, board):
        try:
            fullmove_number = int(getattr(board, 'fullmove_number', 1) or 1)
        except (TypeError, ValueError):
            fullmove_number = 1
        if fullmove_number <= int(self.mcts_phase_opening_max_fullmove):
            return 'opening'
        if fullmove_number >= int(self.mcts_phase_endgame_min_fullmove):
            return 'endgame'
        return 'middlegame'

    def _should_store_policy_position(self, learner_turn, game_opponent_mcts, opponent_label):
        if learner_turn or game_opponent_mcts is None:
            return True
        label = str(opponent_label or "")
        if label == "best":
            return bool(self.store_frozen_best_positions)
        return False

    @staticmethod
    def _select_evenly_spaced_candidates(candidates, effective_cap):
        if effective_cap <= 0:
            return list(candidates)
        ordered = sorted(candidates, key=lambda item: int(item['history_idx']))
        positions = np.linspace(0, len(ordered) - 1, num=effective_cap)
        selected_history = []
        seen_history = set()
        for pos in positions:
            idx = int(round(float(pos)))
            idx = max(0, min(idx, len(ordered) - 1))
            history_idx = int(ordered[idx]['history_idx'])
            if history_idx in seen_history:
                continue
            seen_history.add(history_idx)
            selected_history.append(history_idx)
        if len(selected_history) < effective_cap:
            for item in ordered:
                history_idx = int(item['history_idx'])
                if history_idx in seen_history:
                    continue
                seen_history.add(history_idx)
                selected_history.append(history_idx)
                if len(selected_history) >= effective_cap:
                    break
        selected_lookup = set(selected_history[:effective_cap])
        return [item for item in ordered if int(item['history_idx']) in selected_lookup]

    @staticmethod
    def _select_quality_aware_candidates(
        candidates,
        effective_cap,
        kl_weighted_fraction,
        *,
        rng=None,
    ):
        """Retain phase coverage, then spend the configured share on high-KL rows.

        Rows without finite KL, or with a zero policy weight, are not eligible
        for the weighted share. Any unfilled slots fall back to even coverage
        over the remaining trajectory. Sampling is without replacement.
        """
        if effective_cap <= 0 or len(candidates) <= effective_cap:
            return list(candidates)

        ordered = sorted(candidates, key=lambda item: int(item['history_idx']))
        unique = []
        seen = set()
        for item in ordered:
            history_idx = int(item['history_idx'])
            if history_idx in seen:
                continue
            seen.add(history_idx)
            unique.append(item)
        if len(unique) <= effective_cap:
            return unique

        weighted_fraction = min(1.0, max(0.0, float(kl_weighted_fraction)))
        weighted_slots = int(math.floor(effective_cap * weighted_fraction))
        coverage_slots = effective_cap - weighted_slots
        selected = SelfPlayEngine._select_evenly_spaced_candidates(
            unique,
            coverage_slots,
        )
        selected_ids = {int(item['history_idx']) for item in selected}
        remaining = [
            item for item in unique
            if int(item['history_idx']) not in selected_ids
        ]
        weighted_slots = min(weighted_slots, effective_cap - len(selected))

        if weighted_slots > 0:
            eligible = []
            for item in remaining:
                try:
                    policy_weight = float(item.get('policy_weight', 1.0))
                    policy_kld = float(item.get('policy_kld', float('nan')))
                except (TypeError, ValueError, OverflowError):
                    continue
                if (
                    math.isfinite(policy_weight)
                    and policy_weight > 0.0
                    and math.isfinite(policy_kld)
                    and policy_kld > 0.0
                ):
                    eligible.append((item, policy_kld))

            if eligible:
                raw_weights = np.asarray([value for _, value in eligible], dtype=np.float64)
                # A small number of extreme rows should not consume the full
                # quality quota; preserve rank while bounding their leverage.
                clip = float(np.percentile(raw_weights, 95.0))
                if math.isfinite(clip) and clip > 0.0:
                    weights = np.minimum(raw_weights, clip)
                    total_weight = float(weights.sum())
                    if math.isfinite(total_weight) and total_weight > 0.0:
                        weighted_rng = np.random if rng is None else rng
                        take = min(weighted_slots, len(eligible))
                        try:
                            indices = weighted_rng.choice(
                                len(eligible),
                                size=take,
                                replace=False,
                                p=weights / total_weight,
                            )
                            selected.extend(eligible[int(index)][0] for index in np.atleast_1d(indices))
                        except (ValueError, FloatingPointError):
                            # A malformed probability vector must not shrink
                            # replay coverage; the deterministic fallback below
                            # fills every remaining slot.
                            pass

        selected_ids = {int(item['history_idx']) for item in selected}
        remaining = [
            item for item in unique
            if int(item['history_idx']) not in selected_ids
        ]
        if len(selected) < effective_cap:
            selected.extend(
                SelfPlayEngine._select_evenly_spaced_candidates(
                    remaining,
                    effective_cap - len(selected),
                )
            )
        selected = sorted(selected, key=lambda item: int(item['history_idx']))
        return selected[:effective_cap]

    def _select_history_indices_to_keep(self, candidates, history_len, is_decisive=False):
        if not candidates:
            return [], 0, 0

        filtered = list(candidates)
        curriculum_dropped = 0

        # Determine effective cap limits
        if self.replay_dynamic_cap_enabled:
            fraction = self.replay_cap_fraction_decisive if is_decisive else self.replay_cap_fraction_draw
            effective_cap = int(math.ceil(len(filtered) * fraction))
            effective_cap = max(self.replay_cap_min_positions, effective_cap)
            effective_cap = min(self.replay_cap_max_positions, effective_cap)
        else:
            effective_cap = self.max_positions_per_game

        if effective_cap <= 0 or len(filtered) <= effective_cap:
            selected = filtered
            cap_dropped = 0
        else:
            if self.cap_kl_weighted_fraction > 0.0:
                selected = self._select_quality_aware_candidates(
                    filtered,
                    effective_cap,
                    self.cap_kl_weighted_fraction,
                )
            else:
                # Preserve the legacy even-coverage policy when KL selection is
                # explicitly disabled.
                selected = self._select_evenly_spaced_candidates(filtered, effective_cap)
            cap_dropped = len(filtered) - len(selected)

        selected.sort(key=lambda item: int(item['history_idx']))
        return selected, int(curriculum_dropped), int(cap_dropped)

    def _build_history_selection_candidates(self, gs):
        candidates = []
        for history_idx, history_entry in enumerate(gs['game_history']):
            importance_score = float(history_entry[4]) if len(history_entry) > 4 else 0.0
            try:
                policy_weight = float(history_entry[5]) if len(history_entry) > 5 else 1.0
            except (TypeError, ValueError, OverflowError):
                policy_weight = 1.0
            try:
                policy_kld = float(history_entry[16]) if len(history_entry) > 16 else float('nan')
            except (TypeError, ValueError, OverflowError):
                policy_kld = float('nan')
            candidates.append({
                'history_idx': history_idx,
                'importance_score': importance_score,
                'policy_weight': policy_weight,
                'policy_kld': policy_kld,
                'source_code': int(history_entry[6]) if len(history_entry) > 6 else _REPLAY_SOURCE_UNKNOWN,
            })
        return candidates

    def _build_training_position_from_history_entry(
        self,
        gs,
        history_idx,
        history_len,
        outcome,
        draw_value_target=0.0,
    ):
        history_entry = gs['game_history'][int(history_idx)]
        history_count, policy_indices, policy_values, turn = history_entry[:4]
        policy_indices = _restore_compact_history_tensor(policy_indices, torch.int16)
        policy_values = _restore_compact_history_tensor(policy_values, torch.float32)
        importance_score = float(history_entry[4]) if len(history_entry) > 4 else 0.0
        policy_weight = float(history_entry[5]) if len(history_entry) > 5 else 1.0
        source_code = int(history_entry[6]) if len(history_entry) > 6 else _REPLAY_SOURCE_UNKNOWN
        legal_indices = history_entry[7] if len(history_entry) > 7 and history_entry[7] is not None else policy_indices
        legal_indices = _restore_compact_history_tensor(legal_indices, torch.int16)
        fen = history_entry[8] if len(history_entry) > 8 else None
        root_q = float(history_entry[9]) if len(history_entry) > 9 else float('nan')
        history_fens = tuple(history_entry[10] or ()) if len(history_entry) > 10 else ()
        search_changed_top = bool(history_entry[11]) if len(history_entry) > 11 else False
        search_q_delta = float(history_entry[12]) if len(history_entry) > 12 else float('nan')
        best_q = float(history_entry[13]) if len(history_entry) > 13 else float('nan')
        played_q = float(history_entry[14]) if len(history_entry) > 14 else float('nan')
        orig_q = float(history_entry[15]) if len(history_entry) > 15 else float('nan')
        policy_kld = float(history_entry[16]) if len(history_entry) > 16 else float('nan')
        search_visits = int(history_entry[17]) if len(history_entry) > 17 else 0
        repetition_count = (
            history_entry[18]
            if len(history_entry) > 18
            else None
        )
        history_repetition_counts = (
            tuple(history_entry[19] or ())
            if len(history_entry) > 19
            else ()
        )
        search_budget_assigned = getattr(history_entry, 'search_budget_assigned', None)
        search_simulations_effective = getattr(
            history_entry, 'search_simulations_effective', None
        )
        search_simulations_fresh = getattr(
            history_entry, 'search_simulations_fresh', None
        )
        search_visits_inherited_credit = getattr(
            history_entry, 'search_visits_inherited_credit', None
        )
        game_ply_index = getattr(history_entry, 'ply_index', None)
        has_game_ply_index = game_ply_index is not None
        if game_ply_index is None:
            # Legacy tuple entries carry no physical ply. Preserve their old
            # stored-row distance rather than mixing that ordinal with the
            # game's actual move counter.
            game_ply_index = int(history_idx)
        else:
            game_ply_index = int(game_ply_index)

        reply_action_index = int(getattr(history_entry, 'played_action_index', -1))
        reply_target_index = int(
            gs.get('_played_action_indices', {}).get(game_ply_index + 1, -1)
        )

        if outcome == 0.0:
            value = draw_value_target
        else:
            signed_outcome = outcome if turn == chess.WHITE else -outcome
            value = float(signed_outcome)
        value_weight = 1.0
        # The live board-history cache is intentionally bounded.  Count real
        # plies from this root to the terminal position; history_idx counts
        # stored policy rows and can skip frozen-opponent turns.
        if has_game_ply_index:
            game_ply_count = int(gs.get('move_count', history_len))
            moves_left = max(0, game_ply_count - game_ply_index)
        else:
            moves_left = max(0, int(history_len) - int(history_idx))

        return {
            'history_idx': int(history_idx),
            'history_count': history_count,
            'policy_indices': policy_indices,
            'policy_values': policy_values,
            'turn': turn,
            'value': value,
            'importance_score': importance_score,
            'policy_weight': policy_weight,
            'value_weight': value_weight,
            'moves_left': moves_left,
            'game_ply_index': game_ply_index,
            'reply_action_index': reply_action_index,
            'reply_target_index': reply_target_index,
            'legal_indices': legal_indices,
            'source_code': source_code,
            'fen': fen,
            'root_q': root_q,
            'history_fens': history_fens,
            'search_changed_top': search_changed_top,
            'search_q_delta': search_q_delta,
            'best_q': best_q,
            'played_q': played_q,
            'orig_q': orig_q,
            'policy_kld': policy_kld,
            'search_visits': search_visits,
            'repetition_count': repetition_count,
            'history_repetition_counts': history_repetition_counts,
            'search_budget_assigned': search_budget_assigned,
            'search_simulations_effective': search_simulations_effective,
            'search_simulations_fresh': search_simulations_fresh,
            'search_visits_inherited_credit': search_visits_inherited_credit,
        }

    def _build_replay_history_tensor(self, item, history_positions, encoded_fen_cache):
        """Rebuild one selected input from compact FEN history after the game."""
        current_fen = item.get('fen')
        if not current_fen:
            raise RuntimeError("self-play replay row is missing its current FEN")
        history_fens = list(item.get('history_fens', ()) or [])
        if history_positions > 0:
            history_fens = history_fens[-int(history_positions):]
        else:
            history_fens = []

        if self.mcts._path_dependent_repetition:
            history_repetition_counts = list(
                item.get('history_repetition_counts', ()) or ()
            )
            if history_positions > 0:
                history_repetition_counts = history_repetition_counts[-int(history_positions):]
            else:
                history_repetition_counts = []
            if len(history_repetition_counts) != len(history_fens):
                history_repetition_counts = [None] * len(history_fens)

            encoded_history = []
            for fen, repetition_count in zip(
                history_fens,
                history_repetition_counts,
            ):
                cache_key = (fen, repetition_count)
                encoded = encoded_fen_cache.get(cache_key)
                if encoded is None:
                    encoded = self.mcts._encode_history_entry(
                        fen,
                        repetition_count=repetition_count,
                    )
                    encoded_fen_cache[cache_key] = encoded
                encoded_history.append(encoded)

            current_repetition_count = item.get('repetition_count')
            current_board = chess.new_board(current_fen)
            current_tensor = self.mcts._board_to_tensor_profiled(
                current_board,
                repetition_count=current_repetition_count,
            )
            return self.mcts._build_history_tensor(
                current_board,
                encoded_history,
                current_tensor=current_tensor,
                repetition_count=current_repetition_count,
            )

        encoded_history = []
        for fen in history_fens + [current_fen]:
            encoded = encoded_fen_cache.get(fen)
            if encoded is None:
                encoded = self.mcts._encode_history_entry(fen)
                encoded_fen_cache[fen] = encoded
            encoded_history.append(encoded)

        return _build_history_tensor_from_encoded(
            turn=item['turn'],
            encoded_history=encoded_history,
            history_count=len(history_fens),
            history_positions=history_positions,
            empty_history_tensor=_EMPTY_HISTORY_TENSOR,
        )

    def _append_selected_positions_from_game(
        self,
        positions,
        gs,
        outcome,
        *,
        history_positions,
    ):
        postgame_t0 = time.perf_counter() if self.profile_enabled else None
        history_len = len(gs['game_history'])
        selection_candidates = self._build_history_selection_candidates(gs)
        regret_targets = suffix_regret_targets(gs['game_history'], outcome)
        selected_candidates, curriculum_dropped, cap_dropped = self._select_history_indices_to_keep(
            selection_candidates,
            history_len,
            is_decisive=(outcome != 0.0),
        )
        selected_history_ids = {
            int(candidate['history_idx']) for candidate in selected_candidates
        }
        selected_kld_sum = 0.0
        selected_kld_count = 0
        dropped_kld_sum = 0.0
        dropped_kld_count = 0
        if self.cap_kl_weighted_fraction > 0.0:
            for candidate in selection_candidates:
                kld = float(candidate.get('policy_kld', float('nan')))
                if not math.isfinite(kld):
                    continue
                if int(candidate['history_idx']) in selected_history_ids:
                    selected_kld_sum += kld
                    selected_kld_count += 1
                else:
                    dropped_kld_sum += kld
                    dropped_kld_count += 1
        gs['_teacher_cap_kld_selected_sum'] = selected_kld_sum
        gs['_teacher_cap_kld_selected_count'] = selected_kld_count
        gs['_teacher_cap_kld_dropped_sum'] = dropped_kld_sum
        gs['_teacher_cap_kld_dropped_count'] = dropped_kld_count
        encoded_fen_cache = {}

        for candidate in selected_candidates:
            item = self._build_training_position_from_history_entry(
                gs,
                candidate['history_idx'],
                history_len,
                outcome,
                draw_value_target=0.0,
            )
            board_tensor_np = self._build_replay_history_tensor(
                item,
                history_positions,
                encoded_fen_cache,
            )
            if board_tensor_np.dtype != np.float32:
                board_tensor_np = board_tensor_np.astype(np.float32, copy=False)
            board_tensor = torch.from_numpy(board_tensor_np)
            positions.append((
                board_tensor,
                item['policy_indices'],
                item['policy_values'],
                torch.tensor([item['value']], dtype=torch.float32),
                float(item.get('importance_score', 0.0)),
                float(item.get('policy_weight', 1.0)),
                float(item.get('value_weight', 1.0)),
                int(item.get('source_code', _REPLAY_SOURCE_UNKNOWN)),
                float(item.get('moves_left', 0.0)),
                item.get('legal_indices', item['policy_indices']),
                item.get('fen'),
                item.get('root_q', float('nan')),
                item.get('history_fens', ()),
                bool(item.get('search_changed_top', False)),
                float(item.get('search_q_delta', float('nan'))),
                float(item.get('best_q', float('nan'))),
                float(item.get('played_q', float('nan'))),
                float(item.get('orig_q', float('nan'))),
                float(item.get('policy_kld', float('nan'))),
                int(item.get('search_visits', 0)),
                int(gs.get('_replay_game_id', -1)),
                int(item.get('game_ply_index', item.get('history_idx', -1))),
                float(regret_targets[int(item['history_idx'])]),
                int(gs.get('_archive_id', -1)),
                item.get('search_budget_assigned'),
                item.get('search_simulations_effective'),
                item.get('search_simulations_fresh'),
                item.get('search_visits_inherited_credit'),
                int(item.get('reply_action_index', -1)),
                int(item.get('reply_target_index', -1)),
            ))
        if self.profile_enabled:
            self._profile_add('policy_target_postgame_time', time.perf_counter() - postgame_t0)
            self._profile_inc('policy_target_postgame_calls', 1)
        return history_len, int(curriculum_dropped), int(cap_dropped)

    def _should_auto_claim_draw(self, board, move_count):
        if not self.auto_claim_draw:
            return False
        # MCTS treats a claimable fifty-move state as terminal because draw is
        # not represented as a separate action. Keep the played environment on
        # the same contract instead of continuing with fabricated draw-valued
        # descendants until an unrelated absolute-ply threshold.
        if int(board.halfmove_clock) >= 100:
            return True
        if (
            move_count >= self.claim_repetition_after_moves
            and chess.can_claim_threefold_repetition(board)
        ):
            return True
        return bool(
            move_count >= self.claim_draw_after_moves
            and chess.can_claim_draw(board)
        )

    def _sample_opening_prefix(self):
        if not self.opening_diversity_enabled:
            return ()
        if self.opening_diversity_fraction <= 0.0:
            return ()
        if np.random.random() > self.opening_diversity_fraction:
            return ()

        line = self.opening_lines[
            int(np.random.randint(0, len(self.opening_lines)))
        ]
        max_plies = min(len(line), self.opening_diversity_max_plies)
        min_plies = min(max_plies, self.opening_diversity_min_plies)
        if max_plies <= 0:
            return ()
        if min_plies >= max_plies:
            plies = max_plies
        else:
            plies = int(np.random.randint(min_plies, max_plies + 1))
        return line[:plies]

    def _maybe_adjudicate_game(self, gs, root, board):
        if not self.adjudication_enabled or root is None:
            return None
        if gs['move_count'] < self.adjudication_min_moves:
            return None
        visits = int(getattr(root, 'visit_count', 0) or 0)
        if visits <= 0:
            return None

        root_value = float(root.value_sum / max(1, visits))
        white_value = root_value if board.turn == chess.WHITE else -root_value
        threshold = self.adjudication_threshold

        if white_value >= threshold:
            gs['white_advantage_streak'] = int(gs.get('white_advantage_streak', 0)) + 1
            gs['black_advantage_streak'] = 0
            if gs['white_advantage_streak'] >= self.adjudication_patience:
                return '1-0'
        elif white_value <= -threshold:
            gs['black_advantage_streak'] = int(gs.get('black_advantage_streak', 0)) + 1
            gs['white_advantage_streak'] = 0
            if gs['black_advantage_streak'] >= self.adjudication_patience:
                return '0-1'
        else:
            gs['white_advantage_streak'] = 0
            gs['black_advantage_streak'] = 0

        return None

    def _clear_game_search_state(self, gs):
        for session_key in ('_search_session', '_opponent_search_session'):
            session = gs.get(session_key)
            if session is not None:
                session.clear()

    @staticmethod
    def _close_game_search_sessions(gs):
        for session_key in ('_search_session', '_opponent_search_session'):
            session = gs.get(session_key)
            if session is not None:
                session.close()
                gs[session_key] = None

    @staticmethod
    def _advance_game_search_sessions(gs, move):
        board = gs['board']
        known = bool(gs.get('position_history_complete', True))
        for session_key, history_key in (
            ('_search_session', 'board_history'),
            (
                '_opponent_search_session',
                'opponent_board_history',
            ),
        ):
            session = gs.get(session_key)
            if session is None:
                continue
            session.advance(
                move,
                board=board,
                board_history=gs[history_key],
                position_counts=gs.get('position_counts'),
                repetition_known=known,
            )

    def _maybe_finish_with_syzygy(self, gs, board):
        if self.syzygy is None or chess.is_game_over(board, claim_draw=False):
            return None
        if not self.syzygy.can_probe(board):
            return None
        gs['syzygy_probe_positions'] = int(gs.get('syzygy_probe_positions', 0)) + 1
        value = self.syzygy.probe_value(board)
        if value is None:
            return None
        gs['syzygy_probe_hits'] = int(gs.get('syzygy_probe_hits', 0)) + 1

        if value > 0:
            result = '1-0' if board.turn == chess.WHITE else '0-1'
        elif value < 0:
            result = '0-1' if board.turn == chess.WHITE else '1-0'
        else:
            result = '1/2-1/2'

        gs['done'] = True
        gs['syzygy_result'] = result
        self._clear_game_search_state(gs)
        self._mark_game_completed(gs)
        return result

    def _maybe_resign_game(self, gs, root, board):
        if not self.resignation_enabled or gs.get('resignation_disabled', False):
            return None
        if root is None or gs['move_count'] < self.resignation_min_moves:
            return None
        visits = int(getattr(root, 'visit_count', 0) or 0)
        if visits <= 0:
            return None

        root_value = float(root.value_sum / max(1, visits))
        if root_value <= -self.resignation_threshold:
            gs['resign_streak'] = int(gs.get('resign_streak', 0)) + 1
            if gs['resign_streak'] >= self.resignation_patience:
                return '0-1' if board.turn == chess.WHITE else '1-0'
        else:
            gs['resign_streak'] = 0
        return None

    def _apply_opening_prefix(self, gs):
        prefix = self._sample_opening_prefix()
        gs['_opening_prefix_sampled'] = bool(prefix)
        if not prefix:
            return

        board = gs['board']
        applied_plies = 0
        for uci in prefix:
            try:
                move = chess.move_from_uci(uci)
            except Exception:
                break
            if move is None or move not in chess.legal_moves(board):
                break

            repetition_count = _game_repetition_count_before_current(gs, board)
            gs['_played_action_indices'][int(gs['move_count'])] = int(
                self.mcts.encode_move_index(move, board)
            )
            gs['board_history'].append(
                self.mcts._encode_history_entry(
                    board,
                    repetition_count=repetition_count,
                )
            )
            opponent_mcts = gs.get('opponent_mcts')
            opponent_history = gs.get('opponent_board_history')
            if (
                opponent_mcts is not None
                and opponent_history is not gs['board_history']
            ):
                gs['opponent_board_history'].append(
                    opponent_mcts._encode_history_entry(
                        board,
                        repetition_count=repetition_count,
                    )
                )
            gs.setdefault('fen_history', []).append(chess.board_fen(board))
            gs.setdefault('repetition_history', []).append(repetition_count)
            self._trim_history_cache(gs['board_history'])
            self._trim_history_cache(
                gs.get('opponent_board_history', []),
                history_positions=(
                    opponent_mcts.history_positions if opponent_mcts is not None else 0
                ),
            )
            self._trim_history_cache(gs['fen_history'])
            self._trim_history_cache(gs['repetition_history'])
            chess.apply_move(board, move)
            if len(gs['_opening_sequence']) < _OPENING_DIVERSITY_SEQUENCE_PLIES:
                gs['_opening_sequence'].append(move.uci())
            applied_plies += 1
            gs['move_count'] += 1
            _record_position_count(gs['position_counts'], board)

            if chess.is_game_over(board, claim_draw=False) or gs['move_count'] >= self.max_moves:
                gs['done'] = True
                break
        gs['_opening_prefix_plies'] = applied_plies

    def _trim_history_cache(self, history, history_positions=None):
        """Keep only entries that can still affect the model input or replay row."""
        limit = max(
            0,
            int(
                self.history_positions
                if history_positions is None
                else history_positions
            ),
        )
        if limit == 0:
            history.clear()
        elif len(history) > limit:
            del history[:-limit]

    def play_games(
        self,
        num_games,
        game_job_queue=None,
        stream_task_id=None,
        initial_game_jobs=None,
        completed_chunk_callback=None,
        completed_chunk_games=8,
    ):
        all_positions = []
        game_lengths = []
        self._games_completed = 0
        self._plan_cursor = 0
        self.reset_profile_stats()
        self.mcts.reset_profile_stats()
        for opponent_mcts in self.opponent_mcts_by_label.values():
            opponent_mcts.reset_profile_stats()
        total_dropped_positions = 0
        total_truncated_games = 0
        total_claimable_draw_ended_games = 0
        total_completed_length_sum = 0
        total_truncated_length_sum = 0
        total_completed_white_wins = 0
        total_completed_black_wins = 0
        total_completed_draws = 0
        total_decisive_games = 0
        total_decisive_length_sum = 0
        total_curriculum_dropped_positions = 0
        total_cap_dropped_positions = 0
        total_teacher_cap_kld_selected_sum = 0.0
        total_teacher_cap_kld_selected_count = 0
        total_teacher_cap_kld_dropped_sum = 0.0
        total_teacher_cap_kld_dropped_count = 0
        total_resigned_games = 0
        total_syzygy_ended_games = 0
        total_syzygy_probe_positions = 0
        total_syzygy_probe_hits = 0
        total_search_simulations_used = 0
        total_search_fresh_simulations_used = 0
        total_search_inherited_visit_credit = 0
        total_search_simulations_budget = 0
        total_search_samples = 0
        total_search_difficulty_samples = 0
        total_search_difficulty_sum = 0.0
        total_search_difficulty_sq_sum = 0.0
        total_search_difficulty_budget_cross_sum = 0.0
        total_search_budget_sq_sum = 0.0
        total_tree_reuse_attempts = 0
        total_tree_reuse_hits = 0
        total_tree_inherited_visits = 0
        total_tree_reuse_credit_samples = 0
        total_tree_reuse_quality_sum = 0.0
        total_tree_reuse_candidate_coverage_sum = 0.0
        total_tree_reuse_visited_prior_mass_sum = 0.0
        total_tree_reuse_fresh_floor_sum = 0
        total_tree_reuse_scout_stability_sum = 0.0
        total_tree_reuse_scout_extra_credit_sum = 0
        total_tree_reuse_scout_reduced_count = 0
        total_shared_tree_searches = 0
        total_hard_start_games = 0
        total_opening_prefix_sampled_games = 0
        total_opening_prefix_games = 0
        total_opening_prefix_plies = 0
        opening_sequence_counts = {}
        search_simulations_used_samples = []
        search_simulations_budget_samples = []
        total_mcts_quality_stats = {
            'policy_target_sample_count': 0.0,
            'policy_target_challenge_delta_intervention_count': 0.0,
            'mcts_prior_agreement_samples': 0.0,
            'mcts_prior_agreement_sum': 0.0,
            'mcts_prior_changed_count': 0.0,
            'mcts_prior_top_visit_prob_sum': 0.0,
            'mcts_top_prior_prob_sum': 0.0,
            'mcts_policy_kl_sum': 0.0,
            'mcts_top_visit_prob_sum': 0.0,
            'mcts_visit_gap_sum': 0.0,
            'mcts_visit_entropy_sum': 0.0,
            'mcts_good_target_count': 0.0,
            'mcts_explored_prior_mass_sum': 0.0,
            'mcts_visited_move_count_sum': 0.0,
            'mcts_legal_move_count_sum': 0.0,
            'mcts_visit_coverage_ratio_sum': 0.0,
            'mcts_q_delta_samples': 0.0,
            'mcts_q_delta_sum': 0.0,
            'mcts_q_delta_values': [],
            'mcts_q_delta_hist': [0] * _Q_DELTA_HIST_BINS,
            'mcts_changed_to_lower_q_count': 0.0,
            'mcts_changed_to_higher_q_count': 0.0,
            'mcts_changed_q_delta_samples': 0.0,
            'mcts_changed_q_delta_sum': 0.0,
            'mcts_changed_q_delta_values': [],
            'mcts_changed_q_delta_hist': [0] * _Q_DELTA_HIST_BINS,
        }
        for key in _GUMBEL_SEARCH_STAT_KEYS:
            total_mcts_quality_stats[key] = 0.0
        for phase in ('opening', 'middlegame', 'endgame'):
            total_mcts_quality_stats[f'mcts_phase_{phase}_samples'] = 0.0
            total_mcts_quality_stats[f'mcts_phase_{phase}_changed_count'] = 0.0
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
                total_mcts_quality_stats[f'{prefix}_{suffix}'] = 0.0
        total_mcts_budget_quality_levels = {
            str(budget): _new_mcts_budget_quality_bucket()
            for budget in range(64, 321, 16)
        }
        total_mcts_budget_quality_levels['other'] = _new_mcts_budget_quality_bucket()
        opponent_source_counts = {}
        opponent_source_results = {}

        batch_plan_labels = list(self.opponent_plan_labels[self._plan_cursor:self._plan_cursor + num_games])
        self._plan_cursor += num_games
        positions, lengths, batch_stats = self._play_batch(
            num_games,
            batch_plan_labels=batch_plan_labels,
            game_job_queue=game_job_queue,
            stream_task_id=stream_task_id,
            initial_game_jobs=initial_game_jobs,
            completed_chunk_callback=completed_chunk_callback,
            completed_chunk_games=completed_chunk_games,
        )
        all_positions.extend(positions)
        game_lengths.extend(lengths)
        total_dropped_positions += int(batch_stats.get('dropped_positions', 0))
        total_truncated_games += int(batch_stats.get('truncated_games', 0))
        total_claimable_draw_ended_games += int(batch_stats.get('claimable_draw_ended_games', 0))
        total_completed_length_sum += int(batch_stats.get('completed_length_sum', 0))
        total_truncated_length_sum += int(batch_stats.get('truncated_length_sum', 0))
        total_completed_white_wins += int(batch_stats.get('completed_white_wins', 0))
        total_completed_black_wins += int(batch_stats.get('completed_black_wins', 0))
        total_completed_draws += int(batch_stats.get('completed_draws', 0))
        total_decisive_games += int(batch_stats.get('decisive_games', 0))
        total_decisive_length_sum += int(batch_stats.get('decisive_length_sum', 0))
        total_curriculum_dropped_positions += int(batch_stats.get('curriculum_dropped_positions', 0))
        total_cap_dropped_positions += int(batch_stats.get('cap_dropped_positions', 0))
        total_teacher_cap_kld_selected_sum += float(
            batch_stats.get('teacher_cap_kld_selected_sum', 0.0) or 0.0
        )
        total_teacher_cap_kld_selected_count += int(
            batch_stats.get('teacher_cap_kld_selected_count', 0) or 0
        )
        total_teacher_cap_kld_dropped_sum += float(
            batch_stats.get('teacher_cap_kld_dropped_sum', 0.0) or 0.0
        )
        total_teacher_cap_kld_dropped_count += int(
            batch_stats.get('teacher_cap_kld_dropped_count', 0) or 0
        )
        total_resigned_games += int(batch_stats.get('resigned_games', 0))
        total_syzygy_ended_games += int(batch_stats.get('syzygy_ended_games', 0))
        total_syzygy_probe_positions += int(batch_stats.get('syzygy_probe_positions', 0))
        total_syzygy_probe_hits += int(batch_stats.get('syzygy_probe_hits', 0))
        total_search_simulations_used += int(batch_stats.get('search_simulations_used_sum', 0))
        total_search_fresh_simulations_used += int(
            batch_stats.get('search_fresh_simulations_used_sum', 0)
        )
        total_search_inherited_visit_credit += int(
            batch_stats.get('search_inherited_visit_credit_sum', 0)
        )
        total_search_simulations_budget += int(batch_stats.get('search_simulations_budget_sum', 0))
        total_search_samples += int(batch_stats.get('search_samples', 0))
        total_search_difficulty_samples += int(batch_stats.get('search_difficulty_samples', 0))
        total_search_difficulty_sum += float(batch_stats.get('search_difficulty_sum', 0.0) or 0.0)
        total_search_difficulty_sq_sum += float(batch_stats.get('search_difficulty_sq_sum', 0.0) or 0.0)
        total_search_difficulty_budget_cross_sum += float(
            batch_stats.get('search_difficulty_budget_cross_sum', 0.0) or 0.0
        )
        total_search_budget_sq_sum += float(batch_stats.get('search_budget_sq_sum', 0.0) or 0.0)
        total_tree_reuse_attempts += int(batch_stats.get('tree_reuse_attempts', 0))
        total_tree_reuse_hits += int(batch_stats.get('tree_reuse_hits', 0))
        total_tree_inherited_visits += int(batch_stats.get('tree_inherited_visits_sum', 0))
        total_tree_reuse_credit_samples += int(
            batch_stats.get('tree_reuse_credit_samples', 0) or 0
        )
        total_tree_reuse_quality_sum += float(batch_stats.get('tree_reuse_quality_sum', 0.0) or 0.0)
        total_tree_reuse_candidate_coverage_sum += float(
            batch_stats.get('tree_reuse_candidate_coverage_sum', 0.0) or 0.0
        )
        total_tree_reuse_visited_prior_mass_sum += float(
            batch_stats.get('tree_reuse_visited_prior_mass_sum', 0.0) or 0.0
        )
        total_tree_reuse_fresh_floor_sum += int(
            batch_stats.get('tree_reuse_fresh_floor_sum', 0) or 0
        )
        total_tree_reuse_scout_stability_sum += float(
            batch_stats.get('tree_reuse_scout_stability_sum', 0.0) or 0.0
        )
        total_tree_reuse_scout_extra_credit_sum += int(
            batch_stats.get('tree_reuse_scout_extra_credit_sum', 0) or 0
        )
        total_tree_reuse_scout_reduced_count += int(
            batch_stats.get('tree_reuse_scout_reduced_count', 0) or 0
        )
        total_shared_tree_searches += int(batch_stats.get('shared_tree_searches', 0))
        total_hard_start_games += int(batch_stats.get('hard_start_games', 0))
        total_opening_prefix_sampled_games += int(
            batch_stats.get('opening_prefix_sampled_games', 0)
        )
        total_opening_prefix_games += int(batch_stats.get('opening_prefix_games', 0))
        total_opening_prefix_plies += int(batch_stats.get('opening_prefix_plies_sum', 0))
        for sequence, count in dict(batch_stats.get('opening_sequence_counts', {}) or {}).items():
            opening_sequence_counts[str(sequence)] = (
                int(opening_sequence_counts.get(str(sequence), 0)) + int(count)
            )
        search_simulations_used_samples.extend(list(batch_stats.get('search_simulations_used_samples', []) or []))
        search_simulations_budget_samples.extend(list(batch_stats.get('search_simulations_budget_samples', []) or []))
        for key in total_mcts_quality_stats:
            if key in {'mcts_q_delta_values', 'mcts_changed_q_delta_values'}:
                total_mcts_quality_stats[key].extend(list(batch_stats.get(key, []) or []))
            elif key in {'mcts_q_delta_hist', 'mcts_changed_q_delta_hist'}:
                source_hist = list(batch_stats.get(key, []) or [])
                if len(source_hist) == _Q_DELTA_HIST_BINS:
                    for idx, count in enumerate(source_hist):
                        total_mcts_quality_stats[key][idx] += int(count or 0)
            else:
                total_mcts_quality_stats[key] += float(batch_stats.get(key, 0.0) or 0.0)
        for level_key, level_stats in dict(
            batch_stats.get('mcts_budget_quality_levels_raw', {}) or {}
        ).items():
            target_bucket = total_mcts_budget_quality_levels.get(str(level_key))
            if target_bucket is None:
                target_bucket = total_mcts_budget_quality_levels['other']
            for key in target_bucket:
                target_bucket[key] += level_stats.get(key, 0)
        for label, count in dict(batch_stats.get('opponent_source_counts', {}) or {}).items():
            opponent_source_counts[str(label)] = int(opponent_source_counts.get(str(label), 0)) + int(count)
        for label, stats in dict(batch_stats.get('opponent_source_results', {}) or {}).items():
            result_stats = opponent_source_results.setdefault(
                str(label),
                {'wins': 0, 'draws': 0, 'losses': 0, 'games': 0},
            )
            result_stats['wins'] += int((stats or {}).get('wins', 0))
            result_stats['draws'] += int((stats or {}).get('draws', 0))
            result_stats['losses'] += int((stats or {}).get('losses', 0))
            result_stats['games'] += int((stats or {}).get('games', 0))

        total_games = int(batch_stats.get('total_games', len(game_lengths)) or 0)
        source_label = self.opponent_source_label
        if len(opponent_source_counts) > 1:
            source_label = 'mixed'
        elif len(opponent_source_counts) == 1:
            source_label = next(iter(opponent_source_counts.keys()))
        avg_search_simulations_used = (
            float(total_search_simulations_used) / float(total_search_samples)
            if total_search_samples > 0
            else 0.0
        )
        p10_search_simulations_used = (
            float(np.percentile(np.asarray(search_simulations_used_samples, dtype=np.float32), 10))
            if search_simulations_used_samples
            else 0.0
        )
        budget_arr = (
            np.asarray(search_simulations_budget_samples, dtype=np.float32)
            if search_simulations_budget_samples
            else None
        )
        p10_search_simulations_budget = float(np.percentile(budget_arr, 10)) if budget_arr is not None else 0.0
        p50_search_simulations_budget = float(np.percentile(budget_arr, 50)) if budget_arr is not None else 0.0
        p90_search_simulations_budget = float(np.percentile(budget_arr, 90)) if budget_arr is not None else 0.0
        min_search_simulations_budget = float(np.min(budget_arr)) if budget_arr is not None else 0.0
        max_search_simulations_budget = float(np.max(budget_arr)) if budget_arr is not None else 0.0
        mcts_quality_samples = int(total_mcts_quality_stats['mcts_prior_agreement_samples'])
        policy_target_sample_count = int(total_mcts_quality_stats['policy_target_sample_count'])
        policy_target_challenge_delta_intervention_count = int(
            total_mcts_quality_stats['policy_target_challenge_delta_intervention_count']
        )
        mcts_q_delta_samples = int(total_mcts_quality_stats['mcts_q_delta_samples'])
        mcts_q_delta_values = list(total_mcts_quality_stats.get('mcts_q_delta_values', []) or [])
        mcts_q_delta_hist = list(total_mcts_quality_stats.get('mcts_q_delta_hist', []) or [])
        mcts_changed_q_delta_samples = int(total_mcts_quality_stats['mcts_changed_q_delta_samples'])
        mcts_changed_q_delta_values = list(total_mcts_quality_stats.get('mcts_changed_q_delta_values', []) or [])
        mcts_changed_q_delta_hist = list(total_mcts_quality_stats.get('mcts_changed_q_delta_hist', []) or [])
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
            for suffix in (
                'samples',
                'useful_change_count',
                'policy_kl_sum',
                'target_entropy_sum',
                'fresh_sim_sum',
                'budget_sum',
            ):
                key = f'{prefix}_{suffix}'
                budget_quality_stats[key] = total_mcts_quality_stats[key]
        mcts_budget_quality_levels_summary = _mcts_budget_quality_levels_summary(
            total_mcts_budget_quality_levels
        )
        mcts_budget_quality_samples = sum(
            int(bucket['samples'])
            for bucket in total_mcts_budget_quality_levels.values()
        )
        self.last_selfplay_stats = {
            'truncated_games': total_truncated_games,
            'completed_games': max(0, total_games - total_truncated_games),
            'dropped_positions': int(total_dropped_positions),
            'claimable_draw_ended_games': int(total_claimable_draw_ended_games),
            'completed_length_sum': int(total_completed_length_sum),
            'truncated_length_sum': int(total_truncated_length_sum),
            'completed_white_wins': int(total_completed_white_wins),
            'completed_black_wins': int(total_completed_black_wins),
            'completed_draws': int(total_completed_draws),
            'decisive_games': int(total_decisive_games),
            'decisive_length_sum': int(total_decisive_length_sum),
            'curriculum_dropped_positions': int(total_curriculum_dropped_positions),
            'cap_dropped_positions': int(total_cap_dropped_positions),
            'teacher_cap_selected_policy_kld_mean': (
                total_teacher_cap_kld_selected_sum / total_teacher_cap_kld_selected_count
                if total_teacher_cap_kld_selected_count > 0 else None
            ),
            'teacher_cap_dropped_policy_kld_mean': (
                total_teacher_cap_kld_dropped_sum / total_teacher_cap_kld_dropped_count
                if total_teacher_cap_kld_dropped_count > 0 else None
            ),
            'teacher_cap_selected_policy_kld_count': int(
                total_teacher_cap_kld_selected_count
            ),
            'teacher_cap_dropped_policy_kld_count': int(
                total_teacher_cap_kld_dropped_count
            ),
            'resigned_games': int(total_resigned_games),
            'syzygy_ended_games': int(total_syzygy_ended_games),
            'syzygy_probe_positions': int(total_syzygy_probe_positions),
            'syzygy_probe_hits': int(total_syzygy_probe_hits),
            'opponent_source': source_label,
            'opponent_source_counts': opponent_source_counts,
            'opponent_source_results': opponent_source_results,
            'search_simulations_used_avg': float(avg_search_simulations_used),
            'search_simulations_budget_avg': (
                float(total_search_simulations_budget) / float(total_search_samples)
                if total_search_samples > 0
                else 0.0
            ),
            'search_simulations_budget_p10': float(p10_search_simulations_budget),
            'search_simulations_budget_p50': float(p50_search_simulations_budget),
            'search_simulations_budget_p90': float(p90_search_simulations_budget),
            'search_simulations_budget_min': float(min_search_simulations_budget),
            'search_simulations_budget_max': float(max_search_simulations_budget),
            'search_simulations_budget_target': float(
                self.num_simulations
            ),
            'search_simulations_used_p10': float(p10_search_simulations_used),
            'search_simulations_used_sum': int(total_search_simulations_used),
            'search_fresh_simulations_used_sum': int(total_search_fresh_simulations_used),
            'search_inherited_visit_credit_sum': int(total_search_inherited_visit_credit),
            'search_simulations_budget_sum': int(total_search_simulations_budget),
            'search_simulations_used_samples': list(search_simulations_used_samples),
            'search_simulations_budget_samples': list(search_simulations_budget_samples),
            'search_samples': int(total_search_samples),
            'search_difficulty_samples': int(total_search_difficulty_samples),
            'search_difficulty_sum': float(total_search_difficulty_sum),
            'search_difficulty_sq_sum': float(total_search_difficulty_sq_sum),
            'search_difficulty_budget_cross_sum': float(total_search_difficulty_budget_cross_sum),
            'search_budget_sq_sum': float(total_search_budget_sq_sum),
            'tree_reuse_attempts': int(total_tree_reuse_attempts),
            'tree_reuse_hits': int(total_tree_reuse_hits),
            'tree_inherited_visits_sum': int(total_tree_inherited_visits),
            'tree_reuse_credit_samples': int(total_tree_reuse_credit_samples),
            'tree_reuse_quality_sum': float(total_tree_reuse_quality_sum),
            'tree_reuse_candidate_coverage_sum': float(total_tree_reuse_candidate_coverage_sum),
            'tree_reuse_visited_prior_mass_sum': float(total_tree_reuse_visited_prior_mass_sum),
            'tree_reuse_fresh_floor_sum': int(total_tree_reuse_fresh_floor_sum),
            'tree_reuse_scout_stability_sum': float(total_tree_reuse_scout_stability_sum),
            'tree_reuse_scout_extra_credit_sum': int(total_tree_reuse_scout_extra_credit_sum),
            'tree_reuse_scout_reduced_count': int(total_tree_reuse_scout_reduced_count),
            'shared_tree_searches': int(total_shared_tree_searches),
            **_gumbel_search_stats_payload(total_mcts_quality_stats),
            **budget_quality_stats,
            'hard_start_games': int(total_hard_start_games),
            'opening_prefix_sampled_games': int(total_opening_prefix_sampled_games),
            'opening_prefix_games': int(total_opening_prefix_games),
            'opening_prefix_applied_games': int(total_opening_prefix_games),
            'opening_prefix_plies_sum': int(total_opening_prefix_plies),
            'opening_sequence_counts': dict(opening_sequence_counts),
            'mcts_prior_agreement_samples': int(mcts_quality_samples),
            'mcts_budget_quality_levels': mcts_budget_quality_levels_summary,
            'mcts_budget_quality_samples': int(mcts_budget_quality_samples),
            'mcts_budget_quality_coverage': (
                float(mcts_budget_quality_samples) / float(mcts_quality_samples)
                if mcts_quality_samples > 0 else 0.0
            ),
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
            'mcts_prior_agreement_sum': float(total_mcts_quality_stats['mcts_prior_agreement_sum']),
            'mcts_prior_agreement_rate': (
                float(total_mcts_quality_stats['mcts_prior_agreement_sum']) / float(mcts_quality_samples)
                if mcts_quality_samples > 0
                else 0.0
            ),
            'mcts_prior_changed_count': int(total_mcts_quality_stats['mcts_prior_changed_count']),
            'mcts_prior_changed_rate': (
                float(total_mcts_quality_stats['mcts_prior_changed_count']) / float(mcts_quality_samples)
                if mcts_quality_samples > 0
                else 0.0
            ),
            **mcts_phase_stats,
            'mcts_prior_top_visit_prob_sum': float(total_mcts_quality_stats['mcts_prior_top_visit_prob_sum']),
            'mcts_prior_top_visit_prob_mean': (
                float(total_mcts_quality_stats['mcts_prior_top_visit_prob_sum']) / float(mcts_quality_samples)
                if mcts_quality_samples > 0
                else 0.0
            ),
            'mcts_top_prior_prob_sum': float(total_mcts_quality_stats['mcts_top_prior_prob_sum']),
            'mcts_top_prior_prob_mean': (
                float(total_mcts_quality_stats['mcts_top_prior_prob_sum']) / float(mcts_quality_samples)
                if mcts_quality_samples > 0
                else 0.0
            ),
            'mcts_policy_kl_sum': float(total_mcts_quality_stats['mcts_policy_kl_sum']),
            'mcts_policy_kl_mean': (
                float(total_mcts_quality_stats['mcts_policy_kl_sum']) / float(mcts_quality_samples)
                if mcts_quality_samples > 0
                else 0.0
            ),
            'mcts_top_visit_prob_sum': float(total_mcts_quality_stats['mcts_top_visit_prob_sum']),
            'mcts_top_visit_prob_mean': (
                float(total_mcts_quality_stats['mcts_top_visit_prob_sum']) / float(mcts_quality_samples)
                if mcts_quality_samples > 0
                else 0.0
            ),
            'mcts_visit_gap_sum': float(total_mcts_quality_stats['mcts_visit_gap_sum']),
            'mcts_visit_gap_mean': (
                float(total_mcts_quality_stats['mcts_visit_gap_sum']) / float(mcts_quality_samples)
                if mcts_quality_samples > 0
                else 0.0
            ),
            'mcts_visit_entropy_sum': float(total_mcts_quality_stats['mcts_visit_entropy_sum']),
            'mcts_visit_entropy_mean': (
                float(total_mcts_quality_stats['mcts_visit_entropy_sum']) / float(mcts_quality_samples)
                if mcts_quality_samples > 0
                else 0.0
            ),
            'mcts_good_target_count': int(total_mcts_quality_stats['mcts_good_target_count']),
            'mcts_good_target_rate': (
                float(total_mcts_quality_stats['mcts_good_target_count']) / float(mcts_quality_samples)
                if mcts_quality_samples > 0
                else 0.0
            ),
            'mcts_explored_prior_mass_sum': float(total_mcts_quality_stats['mcts_explored_prior_mass_sum']),
            'mcts_explored_prior_mass_mean': (
                float(total_mcts_quality_stats['mcts_explored_prior_mass_sum']) / float(mcts_quality_samples)
                if mcts_quality_samples > 0
                else 0.0
            ),
            'mcts_visited_move_count_sum': float(total_mcts_quality_stats['mcts_visited_move_count_sum']),
            'mcts_visited_move_count_mean': (
                float(total_mcts_quality_stats['mcts_visited_move_count_sum']) / float(mcts_quality_samples)
                if mcts_quality_samples > 0
                else 0.0
            ),
            'mcts_legal_move_count_sum': float(total_mcts_quality_stats['mcts_legal_move_count_sum']),
            'mcts_legal_move_count_mean': (
                float(total_mcts_quality_stats['mcts_legal_move_count_sum']) / float(mcts_quality_samples)
                if mcts_quality_samples > 0
                else 0.0
            ),
            'mcts_visit_coverage_ratio_sum': float(total_mcts_quality_stats['mcts_visit_coverage_ratio_sum']),
            'mcts_visit_coverage_ratio_mean': (
                float(total_mcts_quality_stats['mcts_visit_coverage_ratio_sum']) / float(mcts_quality_samples)
                if mcts_quality_samples > 0
                else 0.0
            ),
            'mcts_q_delta_samples': int(mcts_q_delta_samples),
            'mcts_q_delta_sum': float(total_mcts_quality_stats['mcts_q_delta_sum']),
            'mcts_q_delta_hist': mcts_q_delta_hist,
            'mcts_q_delta_mean': (
                float(total_mcts_quality_stats['mcts_q_delta_sum']) / float(mcts_q_delta_samples)
                if mcts_q_delta_samples > 0
                else 0.0
            ),
            'mcts_q_delta_p10': (
                _q_delta_percentile_from_histogram(mcts_q_delta_hist, 10)
                if sum(mcts_q_delta_hist or []) > 0
                else float(np.percentile(np.asarray(mcts_q_delta_values, dtype=np.float32), 10))
                if mcts_q_delta_values
                else 0.0
            ),
            'mcts_q_delta_p50': (
                _q_delta_percentile_from_histogram(mcts_q_delta_hist, 50)
                if sum(mcts_q_delta_hist or []) > 0
                else float(np.percentile(np.asarray(mcts_q_delta_values, dtype=np.float32), 50))
                if mcts_q_delta_values
                else 0.0
            ),
            'mcts_q_delta_p90': (
                _q_delta_percentile_from_histogram(mcts_q_delta_hist, 90)
                if sum(mcts_q_delta_hist or []) > 0
                else float(np.percentile(np.asarray(mcts_q_delta_values, dtype=np.float32), 90))
                if mcts_q_delta_values
                else 0.0
            ),
            'mcts_changed_to_lower_q_count': int(total_mcts_quality_stats['mcts_changed_to_lower_q_count']),
            'mcts_changed_to_lower_q_rate': (
                float(total_mcts_quality_stats['mcts_changed_to_lower_q_count']) / float(mcts_q_delta_samples)
                if mcts_q_delta_samples > 0
                else 0.0
            ),
            'mcts_changed_to_higher_q_count': int(total_mcts_quality_stats['mcts_changed_to_higher_q_count']),
            'mcts_changed_q_delta_samples': int(mcts_changed_q_delta_samples),
            'mcts_changed_q_delta_sum': float(total_mcts_quality_stats['mcts_changed_q_delta_sum']),
            'mcts_changed_q_delta_hist': mcts_changed_q_delta_hist,
            'mcts_changed_q_delta_mean': (
                float(total_mcts_quality_stats['mcts_changed_q_delta_sum']) / float(mcts_changed_q_delta_samples)
                if mcts_changed_q_delta_samples > 0
                else 0.0
            ),
            'mcts_changed_q_delta_p10': (
                _q_delta_percentile_from_histogram(mcts_changed_q_delta_hist, 10)
                if sum(mcts_changed_q_delta_hist or []) > 0
                else float(np.percentile(np.asarray(mcts_changed_q_delta_values, dtype=np.float32), 10))
                if mcts_changed_q_delta_values
                else 0.0
            ),
            'mcts_changed_q_delta_p50': (
                _q_delta_percentile_from_histogram(mcts_changed_q_delta_hist, 50)
                if sum(mcts_changed_q_delta_hist or []) > 0
                else float(np.percentile(np.asarray(mcts_changed_q_delta_values, dtype=np.float32), 50))
                if mcts_changed_q_delta_values
                else 0.0
            ),
            'mcts_changed_q_delta_p90': (
                _q_delta_percentile_from_histogram(mcts_changed_q_delta_hist, 90)
                if sum(mcts_changed_q_delta_hist or []) > 0
                else float(np.percentile(np.asarray(mcts_changed_q_delta_values, dtype=np.float32), 90))
                if mcts_changed_q_delta_values
                else 0.0
            ),
            'mcts_changed_to_higher_q_rate': (
                float(total_mcts_quality_stats['mcts_changed_to_higher_q_count']) / float(mcts_changed_q_delta_samples)
                if mcts_changed_q_delta_samples > 0
                else 0.0
            ),
            'mcts_changed_to_lower_q_when_changed_rate': (
                float(total_mcts_quality_stats['mcts_changed_to_lower_q_count']) / float(mcts_changed_q_delta_samples)
                if mcts_changed_q_delta_samples > 0
                else 0.0
            ),
            'total_games': int(total_games),
            'profile': self._aggregate_engine_profile_stats(),
        }
        return all_positions, game_lengths

    def _report_progress(self):
        progress = self._progress_base + self._games_completed
        if self._progress_file is None:
            return
        try:
            with open(self._progress_file, 'w') as _pf:
                _pf.write(str(progress))
        except Exception:
            pass

    def _mark_game_completed(self, gs):
        if gs.get('_completion_reported', False):
            return
        gs['_completion_reported'] = True
        self._games_completed += 1
        if (
            self._games_completed == 1
            or (self._games_completed % self.progress_report_interval_games) == 0
        ):
            self._report_progress()

    def _finalize_completed_game_states(self, completed_game_states):
        """Convert finished games to replay rows without retaining them for the batch."""
        positions = []
        game_lengths = []
        stats = {
            'total_games': 0,
            'dropped_positions': 0,
            'truncated_games': 0,
            'claimable_draw_ended_games': 0,
            'adjudicated_games': 0,
            'syzygy_ended_games': 0,
            'syzygy_probe_positions': 0,
            'syzygy_probe_hits': 0,
            'resigned_games': 0,
            'completed_length_sum': 0,
            'truncated_length_sum': 0,
            'completed_white_wins': 0,
            'completed_black_wins': 0,
            'completed_draws': 0,
            'learner_wins': 0,
            'learner_draws': 0,
            'learner_losses': 0,
            'decisive_games': 0,
            'decisive_length_sum': 0,
            'curriculum_dropped_positions': 0,
            'cap_dropped_positions': 0,
            'teacher_cap_kld_selected_sum': 0.0,
            'teacher_cap_kld_selected_count': 0,
            'teacher_cap_kld_dropped_sum': 0.0,
            'teacher_cap_kld_dropped_count': 0,
            'hard_start_games': 0,
            'opening_prefix_sampled_games': 0,
            'opening_prefix_games': 0,
            'opening_prefix_plies_sum': 0,
            'opening_sequence_counts': {},
            'opponent_source_counts': {},
            'opponent_source_results': {},
        }
        history_positions = int(self.config.get('model', {}).get('history_positions', 0))

        for gs in completed_game_states:
            stats['total_games'] += 1
            board = gs['board']
            opponent_label = str(
                gs.get('opponent_source_label', self.opponent_source_label) or "current"
            )
            source_counts = stats['opponent_source_counts']
            source_counts[opponent_label] = int(source_counts.get(opponent_label, 0)) + 1
            ended_by_claimable_draw = bool(gs.get('ended_by_auto_claim_draw', False))
            stats['claimable_draw_ended_games'] += int(ended_by_claimable_draw)
            adjudicated_result = gs.get('adjudicated_result')
            stats['adjudicated_games'] += int(adjudicated_result is not None)
            syzygy_result = gs.get('syzygy_result')
            stats['syzygy_ended_games'] += int(syzygy_result is not None)
            stats['syzygy_probe_positions'] += int(gs.get('syzygy_probe_positions', 0) or 0)
            stats['syzygy_probe_hits'] += int(gs.get('syzygy_probe_hits', 0) or 0)
            resigned_result = gs.get('resigned_result')
            stats['resigned_games'] += int(resigned_result is not None)
            result = (
                resigned_result
                if resigned_result is not None
                else adjudicated_result
                if adjudicated_result is not None
                else syzygy_result
                if syzygy_result is not None
                else ('1/2-1/2' if ended_by_claimable_draw else chess.result(board, claim_draw=False))
            )
            game_ply_len = int(gs.get('move_count', len(gs['game_history'])))
            game_lengths.append(game_ply_len)
            if result == '*':
                stats['truncated_games'] += 1
                stats['dropped_positions'] += len(gs['game_history'])
                stats['truncated_length_sum'] += game_ply_len
                continue

            is_hard_start = bool(gs.get('_hard_start', False))
            stats['hard_start_games'] += int(is_hard_start)
            if not is_hard_start:
                prefix_plies = int(gs.get('_opening_prefix_plies', 0) or 0)
                stats['opening_prefix_sampled_games'] += int(
                    bool(gs.get('_opening_prefix_sampled', False))
                )
                stats['opening_prefix_games'] += int(prefix_plies > 0)
                stats['opening_prefix_plies_sum'] += prefix_plies
                opening_sequence = tuple(gs.get('_opening_sequence', ()) or ())
                if opening_sequence:
                    sequence_key = ' '.join(opening_sequence)
                    sequence_counts = stats['opening_sequence_counts']
                    sequence_counts[sequence_key] = int(
                        sequence_counts.get(sequence_key, 0)
                    ) + 1

            if result == '1-0':
                outcome = 1.0
                stats['completed_white_wins'] += 1
                stats['decisive_games'] += 1
            elif result == '0-1':
                outcome = -1.0
                stats['completed_black_wins'] += 1
                stats['decisive_games'] += 1
            else:
                outcome = 0.0
                stats['completed_draws'] += 1

            if opponent_label in self.opponent_mcts_by_label:
                learner_color = gs.get('learner_color', chess.WHITE)
                learner_outcome = outcome if learner_color == chess.WHITE else -outcome
                result_stats = stats['opponent_source_results'].setdefault(
                    opponent_label,
                    {'wins': 0, 'draws': 0, 'losses': 0, 'games': 0},
                )
                if learner_outcome > 0.0:
                    stats['learner_wins'] += 1
                    result_stats['wins'] += 1
                elif learner_outcome < 0.0:
                    stats['learner_losses'] += 1
                    result_stats['losses'] += 1
                else:
                    stats['learner_draws'] += 1
                    result_stats['draws'] += 1
                result_stats['games'] += 1

            stats['completed_length_sum'] += game_ply_len
            if outcome != 0.0:
                stats['decisive_length_sum'] += game_ply_len
            _, curriculum_dropped, cap_dropped = self._append_selected_positions_from_game(
                positions,
                gs,
                outcome,
                history_positions=history_positions,
            )
            stats['curriculum_dropped_positions'] += curriculum_dropped
            stats['cap_dropped_positions'] += cap_dropped
            for key in (
                'teacher_cap_kld_selected_sum',
                'teacher_cap_kld_selected_count',
                'teacher_cap_kld_dropped_sum',
                'teacher_cap_kld_dropped_count',
            ):
                stats[key] += gs.get(f'_{key}', 0)

        return positions, game_lengths, stats

    def _play_batch(
        self,
        batch_size,
        batch_plan_labels=None,
        game_job_queue=None,
        stream_task_id=None,
        initial_game_jobs=None,
        completed_chunk_callback=None,
        completed_chunk_games=8,
    ):
        max_moves = self.max_moves

        streaming_games = game_job_queue is not None
        total_games_to_play = max(0, int(batch_size))
        active_limit = (
            self.max_batch_games_per_worker
            if streaming_games
            else min(self.max_batch_games_per_worker, total_games_to_play)
        )
        games_started = 0
        game_source_exhausted = False
        initial_jobs = list(initial_game_jobs or [])
        initial_job_cursor = 0
        game_states = []
        completed_game_states = []
        output_positions = []
        output_game_lengths = []
        finalized_game_stats = None

        def _merge_finalized_stats(target, source):
            return _merge_finalized_game_stats(target, source)

        def _flush_completed_games(force=False):
            nonlocal finalized_game_stats
            limit = max(1, int(completed_chunk_games or 1))
            if not completed_game_states or (not force and len(completed_game_states) < limit):
                return
            states = list(completed_game_states)
            completed_game_states.clear()
            chunk_positions, chunk_lengths, chunk_stats = (
                self._finalize_completed_game_states(states)
            )
            chunk_job_ids = [
                int(gs['_stream_job_id'])
                for gs in states
                if gs.get('_stream_job_id') is not None
            ]
            finalized_game_stats = _merge_finalized_stats(finalized_game_stats, chunk_stats)
            if completed_chunk_callback is None:
                output_positions.extend(chunk_positions)
                output_game_lengths.extend(chunk_lengths)
            else:
                completed_chunk_callback(chunk_positions, chunk_lengths, chunk_job_ids)

        def _new_game_state(game_idx, game_spec=None):
            game_spec = dict(game_spec or {})
            game_opponent_label = (
                str(game_spec.get('opponent_label'))
                if game_spec.get('opponent_label') is not None
                else str(batch_plan_labels[game_idx])
                if batch_plan_labels is not None and game_idx < len(batch_plan_labels)
                else self.opponent_source_label
            )
            opponent_mcts = self.opponent_mcts_by_label.get(game_opponent_label)
            if game_opponent_label != "current" and opponent_mcts is None:
                raise RuntimeError(
                    "Opponent plan references "
                    f"{game_opponent_label!r}, but this worker has no matching model."
                )
            has_frozen_opponent = opponent_mcts is not None
            hard_start = game_spec.get('hard_start')
            if hard_start is None and game_idx < len(self.hard_start_positions):
                candidate = self.hard_start_positions[game_idx]
                if isinstance(candidate, dict) and candidate.get('fen'):
                    hard_start = candidate
            initial_board = chess.new_board(hard_start.get('fen')) if hard_start else chess.new_board()
            opponent_history_positions = int(
                opponent_mcts.history_positions if opponent_mcts is not None else 0
            )
            max_history_positions = max(
                self.history_positions,
                opponent_history_positions,
            )
            all_hard_history_fens = list(
                (hard_start or {}).get('history_fens', []) or []
            )
            if max_history_positions > 0:
                all_hard_history_fens = all_hard_history_fens[-max_history_positions:]
            else:
                all_hard_history_fens = []
            if hard_start:
                position_counts = _hard_start_position_counts(hard_start, initial_board)
            else:
                position_counts = {_board_position_key(initial_board): 1}
            position_history_complete = bool(
                not hard_start
                or 'position_history_uci' in hard_start
                or int(initial_board.halfmove_clock) == 0
            )
            hard_history_repetition_counts = _hard_start_history_repetition_counts(
                hard_start,
                initial_board,
                all_hard_history_fens,
            )
            def _encode_hard_history(search_mcts):
                depth = int(search_mcts.history_positions)
                if depth <= 0:
                    return []
                history_fens = all_hard_history_fens[-depth:]
                repetition_counts = hard_history_repetition_counts[-len(history_fens):]
                return [
                    search_mcts._encode_history_entry(
                        chess.new_board(history_fen),
                        repetition_count=repetition_count,
                    )
                    for history_fen, repetition_count in zip(
                        history_fens,
                        repetition_counts,
                    )
                ]

            encoded_hard_history = _encode_hard_history(self.mcts)
            share_history_cache = bool(
                opponent_mcts is not None
                and self.mcts.input_encoder_id == opponent_mcts.input_encoder_id
                and self.history_positions == opponent_history_positions
            )
            encoded_opponent_history = (
                encoded_hard_history
                if share_history_cache
                else _encode_hard_history(opponent_mcts)
                if opponent_mcts is not None
                else []
            )
            learner_session = SearchSession(self.mcts, tree_key=object())
            opponent_session = (
                SearchSession(opponent_mcts, tree_key=object())
                if opponent_mcts is not None
                else None
            )
            fen_parts = chess.board_fen(initial_board).split()
            try:
                fullmove = max(1, int(fen_parts[5]))
            except (IndexError, TypeError, ValueError):
                fullmove = 1
            initial_ply = (fullmove - 1) * 2 + (0 if initial_board.turn == chess.WHITE else 1)
            gs = {
                'board': initial_board,
                'board_history': encoded_hard_history,
                'opponent_board_history': encoded_opponent_history,
                'fen_history': all_hard_history_fens[-self.history_positions:] if self.history_positions > 0 else [],
                'repetition_history': hard_history_repetition_counts[-self.history_positions:] if self.history_positions > 0 else [],
                'position_counts': position_counts,
                'position_history_complete': position_history_complete,
                '_search_session': learner_session,
                '_opponent_search_session': opponent_session,
                'game_history': [],
                'move_count': initial_ply,
                'done': False,
                'white_advantage_streak': 0,
                'black_advantage_streak': 0,
                'adjudicated_result': None,
                'syzygy_result': None,
                'syzygy_probe_positions': 0,
                'syzygy_probe_hits': 0,
                'resigned_result': None,
                'resign_streak': 0,
                'resignation_disabled': bool(np.random.random() < self.resignation_disable_fraction),
                'opponent_source_label': game_opponent_label,
                'opponent_mcts': opponent_mcts,
                'has_frozen_opponent': has_frozen_opponent,
                'learner_color': (
                    chess.WHITE
                    if not has_frozen_opponent or not self.randomize_learner_color
                    else (chess.WHITE if np.random.random() < 0.5 else chess.BLACK)
                ),
                '_completion_reported': False,
                '_finalized_for_batch': False,
                '_hard_start': bool(hard_start),
                '_opening_sequence': [],
                '_opening_prefix_sampled': False,
                '_opening_prefix_plies': 0,
                '_played_action_indices': {},
                '_archive_id': int((hard_start or {}).get('archive_id', -1)),
                '_stream_job_id': game_spec.get('job_id'),
                # The global dispatcher id is stable across workers for this
                # iteration. Replay combines it with insertion iteration, so
                # ids may safely restart from zero in the next generation.
                '_replay_game_id': (
                    int(game_spec['job_id'])
                    if game_spec.get('job_id') is not None
                    else -1
                ),
            }
            if not hard_start:
                self._apply_opening_prefix(gs)
            return gs

        def _fill_active_slots():
            nonlocal games_started, game_source_exhausted, total_games_to_play, initial_job_cursor
            while len(game_states) < active_limit and not game_source_exhausted:
                game_spec = None
                if streaming_games:
                    if initial_job_cursor < len(initial_jobs):
                        game_spec = initial_jobs[initial_job_cursor]
                        initial_job_cursor += 1
                    else:
                        game_spec = game_job_queue.get()
                    if str(game_spec.get('task_id', '')) != str(stream_task_id or ''):
                        raise RuntimeError('Self-play game stream task-id mismatch.')
                    if game_spec.get('cmd') == 'end_game_stream':
                        game_source_exhausted = True
                        break
                    total_games_to_play += 1
                elif games_started >= total_games_to_play:
                    game_source_exhausted = True
                    break
                game_states.append(_new_game_state(games_started, game_spec=game_spec))
                games_started += 1

        def _retire_completed_games():
            if not game_states:
                return
            active = []
            for gs in game_states:
                if gs.get('done', False):
                    if not gs.get('_finalized_for_batch', False):
                        gs['_finalized_for_batch'] = True
                        completed_game_states.append(gs)
                        self._close_game_search_sessions(gs)
                        _flush_completed_games()
                else:
                    active.append(gs)
            game_states[:] = active
            _flush_completed_games()

        _fill_active_slots()

        # Initialize search statistics used across this batch
        search_stats = {
            'sim_used': 0,
            'fresh_sim_used': 0,
            'inherited_visit_credit': 0,
            'sim_budget': 0,
            'samples': 0,
            'samples_list': [],
            'budget_samples_list': [],
            'gumbel_action_budget_sum': 0,
            'gumbel_considered_actions_sum': 0,
            'gumbel_initial_round_visits_sum': 0,
            'gumbel_width_adapted_count': 0,
            'difficulty_samples': 0,
            'difficulty_sum': 0.0,
            'difficulty_sq_sum': 0.0,
            'difficulty_budget_cross_sum': 0.0,
            'budget_sq_sum': 0.0,
            'tree_reuse_attempts': 0,
            'tree_reuse_hits': 0,
            'tree_inherited_visits_sum': 0,
            'tree_reuse_credit_samples': 0,
            'tree_reuse_quality_sum': 0.0,
            'tree_reuse_candidate_coverage_sum': 0.0,
            'tree_reuse_visited_prior_mass_sum': 0.0,
            'tree_reuse_fresh_floor_sum': 0,
            'tree_reuse_scout_stability_sum': 0.0,
            'tree_reuse_scout_extra_credit_sum': 0,
            'tree_reuse_scout_reduced_count': 0,
            'shared_tree_searches': 0,
        }
        target_quality = {
            'samples': 0,
            'policy_target_sample_count': 0,
            'policy_target_challenge_delta_intervention_count': 0,
            'changed': 0,
            'agreement_sum': 0.0,
            'prior_top_visit_prob_sum': 0.0,
            'mcts_top_prior_prob_sum': 0.0,
            'policy_kl_sum': 0.0,
            'top_visit_prob_sum': 0.0,
            'visit_gap_sum': 0.0,
            'visit_entropy_sum': 0.0,
            'good_target_count': 0,
            'explored_prior_mass_sum': 0.0,
            'visited_move_count_sum': 0.0,
            'legal_move_count_sum': 0.0,
            'visit_coverage_ratio_sum': 0.0,
            'q_comparable': 0,
            'q_delta_sum': 0.0,
            'q_delta_values': [],
            'changed_to_lower_q': 0,
            'changed_to_higher_q': 0,
            'changed_q_comparable': 0,
            'changed_q_delta_sum': 0.0,
            'changed_q_delta_values': [],
        }
        for phase in ('opening', 'middlegame', 'endgame'):
            target_quality[f'{phase}_samples'] = 0
            target_quality[f'{phase}_changed_count'] = 0
        for budget in (64, 128, 192, 256, 320):
            prefix = f'mcts_budget_{budget}'
            target_quality[f'{prefix}_samples'] = 0
            target_quality[f'{prefix}_useful_change_count'] = 0
            target_quality[f'{prefix}_policy_kl_sum'] = 0.0
            target_quality[f'{prefix}_target_entropy_sum'] = 0.0
            target_quality[f'{prefix}_fresh_sim_sum'] = 0.0
            target_quality[f'{prefix}_budget_sum'] = 0.0
        mcts_budget_quality_levels = {
            str(budget): _new_mcts_budget_quality_bucket()
            for budget in range(64, 321, 16)
        }
        mcts_budget_quality_levels['other'] = _new_mcts_budget_quality_bucket()

        def _accumulate_target_quality(search_metadata, board):
            if not isinstance(search_metadata, dict):
                return
            agree = search_metadata.get('prior_mcts_agree', None)
            if agree is None:
                return
            target_quality['samples'] += 1
            target_quality['policy_target_sample_count'] += 1
            if bool(search_metadata.get('policy_target_intervention_applied', False)):
                target_quality['policy_target_challenge_delta_intervention_count'] += 1
            agree_value = float(agree)
            changed_top = agree_value < 0.5
            phase = self._mcts_phase_for_board(board)
            target_quality[f'{phase}_samples'] += 1
            if changed_top:
                target_quality[f'{phase}_changed_count'] += 1
            target_quality['agreement_sum'] += agree_value
            if changed_top:
                target_quality['changed'] += 1
            for meta_key, sum_key in [
                ('prior_top_visit_prob', 'prior_top_visit_prob_sum'),
                ('mcts_top_prior_prob', 'mcts_top_prior_prob_sum'),
                ('mcts_policy_kl', 'policy_kl_sum'),
                ('top_visit_prob', 'top_visit_prob_sum'),
                ('visit_gap', 'visit_gap_sum'),
                ('visit_entropy', 'visit_entropy_sum'),
                ('explored_prior_mass', 'explored_prior_mass_sum'),
            ]:
                value = search_metadata.get(meta_key, None)
                if value is not None:
                    target_quality[sum_key] += float(value)
            try:
                top_visit_prob = float(search_metadata.get('top_visit_prob', 0.0) or 0.0)
                visit_gap = float(search_metadata.get('visit_gap', 0.0) or 0.0)
            except (TypeError, ValueError):
                top_visit_prob = 0.0
                visit_gap = 0.0
            if (
                top_visit_prob >= float(self.mcts_good_target_min_top_visit_prob)
                and visit_gap >= float(self.mcts_good_target_min_visit_gap)
            ):
                target_quality['good_target_count'] += 1
            visited_count = search_metadata.get('visited_move_count', None)
            legal_count = search_metadata.get('legal_move_count', None)
            if visited_count is not None and legal_count is not None:
                visited_count = float(visited_count)
                legal_count = float(legal_count)
                target_quality['visited_move_count_sum'] += float(visited_count)
                target_quality['legal_move_count_sum'] += float(legal_count)
                if legal_count > 0:
                    target_quality['visit_coverage_ratio_sum'] += float(visited_count) / float(legal_count)
            q_delta = search_metadata.get('mcts_q_delta', None)
            if q_delta is not None:
                target_quality['q_comparable'] += 1
                q_delta_value = float(q_delta)
                target_quality['q_delta_sum'] += q_delta_value
                target_quality['q_delta_values'].append(q_delta_value)
                if changed_top:
                    target_quality['changed_q_comparable'] += 1
                    target_quality['changed_q_delta_sum'] += q_delta_value
                    target_quality['changed_q_delta_values'].append(q_delta_value)
                    if q_delta_value < -0.02:
                        target_quality['changed_to_lower_q'] += 1
                    elif q_delta_value > 0.02:
                        target_quality['changed_to_higher_q'] += 1
            budget = _optional_nonnegative_search_count(
                search_metadata.get('simulation_budget')
            )
            if budget is not None:
                budget_key = str(budget) if str(budget) in mcts_budget_quality_levels else 'other'
                level = mcts_budget_quality_levels[budget_key]
                level['samples'] += 1
                if changed_top and q_delta is not None and float(q_delta) > 0.02:
                    level['useful_change_count'] += 1
                level['policy_kl_sum'] += float(
                    search_metadata.get('mcts_policy_kl', 0.0) or 0.0
                )
                level['target_entropy_sum'] += float(
                    search_metadata.get('visit_entropy', 0.0) or 0.0
                )
                fresh = _optional_nonnegative_search_count(
                    search_metadata.get('fresh_simulations_used')
                )
                if fresh is not None:
                    level['fresh_sim_sum'] += float(fresh)
                    level['fresh_sim_samples'] += 1
                    level['fresh_budget_sum'] += float(budget)
            if budget in (64, 128, 192, 256, 320):
                prefix = f'mcts_budget_{budget}'
                target_quality[f'{prefix}_samples'] += 1
                target_quality[f'{prefix}_policy_kl_sum'] += float(
                    search_metadata.get('mcts_policy_kl', 0.0) or 0.0
                )
                target_quality[f'{prefix}_target_entropy_sum'] += float(
                    search_metadata.get('visit_entropy', 0.0) or 0.0
                )
                target_quality[f'{prefix}_fresh_sim_sum'] += float(
                    search_metadata.get('fresh_simulations_used', budget) or 0.0
                )
                target_quality[f'{prefix}_budget_sum'] += float(budget)
                if changed_top and q_delta is not None and float(q_delta) > 0.02:
                    target_quality[f'{prefix}_useful_change_count'] += 1

        while game_states:
            active_indices = []
            learner_indices = []
            grouped_opponent_indices = {}
            for i, gs in enumerate(game_states):
                if gs['done']:
                    continue
                board = gs['board']
                syzygy_t0 = time.perf_counter() if self.profile_enabled else None
                self._maybe_finish_with_syzygy(gs, board)
                if self.profile_enabled:
                    self._profile_add('syzygy_time', time.perf_counter() - syzygy_t0)
                    self._profile_inc('syzygy_calls', 1)
                if gs['done']:
                    continue

                active_indices.append(i)
                if not gs.get('has_frozen_opponent', False):
                    gs['_learner_turn_cache'] = True
                    learner_indices.append(i)
                    continue

                learner_turn = bool(board.turn == gs.get('learner_color', chess.WHITE))
                gs['_learner_turn_cache'] = learner_turn
                if learner_turn:
                    learner_indices.append(i)
                else:
                    label = str(gs.get('opponent_source_label', self.opponent_source_label) or "current")
                    grouped_opponent_indices.setdefault(label, []).append(i)

            if not active_indices:
                _retire_completed_games()
                _fill_active_slots()
                if not game_states:
                    break
                continue

            visit_counts_by_index = {}

            def _run_search_for_indices(indices, mcts_ref, history_key, session_key):
                if not indices:
                    return
                group_states = []
                for i in indices:
                    gs = game_states[i]
                    session = gs.get(session_key)
                    if session is None:
                        raise RuntimeError(
                            f"Missing search session {session_key!r} for active self-play game"
                        )
                    repetition_known = bool(
                        gs.get('position_history_complete', True)
                    )
                    group_states.append(session.make_state(
                        gs['board'],
                        board_history=gs[history_key],
                        position_counts=gs.get('position_counts'),
                        repetition_known=repetition_known,
                        simulation_budget_override=None,
                    ))
                visit_counts_list_group, search_metadata_group = mcts_ref.search_many(
                    group_states,
                    num_simulations=self.num_simulations,
                    add_root_noise=True,
                    return_search_metadata=True,
                )
                for gs_idx, local_state, visit_counts, search_metadata in zip(
                    indices,
                    group_states,
                    visit_counts_list_group,
                    search_metadata_group,
                ):
                    gs = game_states[gs_idx]
                    session = gs[session_key]
                    session.commit(local_state)
                    visit_counts_by_index[gs_idx] = (visit_counts, search_metadata)
                    used = int(search_metadata.get('simulations_used', 0)) if isinstance(search_metadata, dict) else 0
                    search_stats['sim_used'] += used
                    if isinstance(search_metadata, dict):
                        search_stats['fresh_sim_used'] += int(
                            search_metadata.get('fresh_simulations_used', used) or 0
                        )
                        search_stats['inherited_visit_credit'] += int(
                            search_metadata.get('inherited_visit_credit', 0) or 0
                        )
                        budget = int(search_metadata.get('simulation_budget', self.num_simulations) or self.num_simulations)
                        search_stats['sim_budget'] += budget
                        search_stats['budget_samples_list'].append(budget)
                        search_stats['gumbel_action_budget_sum'] += int(
                            search_metadata.get('gumbel_action_budget', 0) or 0
                        )
                        search_stats['gumbel_considered_actions_sum'] += int(
                            search_metadata.get('gumbel_considered_actions', 0) or 0
                        )
                        search_stats['gumbel_initial_round_visits_sum'] += int(
                            search_metadata.get('gumbel_initial_round_visits', 0) or 0
                        )
                        search_stats['gumbel_width_adapted_count'] += int(bool(
                            search_metadata.get('gumbel_width_adapted', False)
                        ))
                    else:
                        search_stats['fresh_sim_used'] += used
                        search_stats['sim_budget'] += int(self.num_simulations)
                        search_stats['budget_samples_list'].append(int(self.num_simulations))
                    search_stats['samples'] += 1
                    search_stats['samples_list'].append(used)
                    if isinstance(search_metadata, dict):
                        reuse_attempted = bool(search_metadata.get('tree_reuse_attempted', False))
                        tree_reused = bool(search_metadata.get('tree_reused', False))
                        search_stats['tree_reuse_attempts'] += int(reuse_attempted)
                        search_stats['tree_reuse_hits'] += int(tree_reused)
                        search_stats['tree_inherited_visits_sum'] += int(
                            search_metadata.get('tree_inherited_visits', 0) or 0
                        )
                        if tree_reused:
                            search_stats['tree_reuse_credit_samples'] += 1
                            search_stats['tree_reuse_quality_sum'] += float(
                                search_metadata.get('tree_reuse_quality', 0.0) or 0.0
                            )
                            search_stats['tree_reuse_candidate_coverage_sum'] += float(
                                search_metadata.get('tree_reuse_candidate_coverage', 0.0) or 0.0
                            )
                            search_stats['tree_reuse_visited_prior_mass_sum'] += float(
                                search_metadata.get('tree_reuse_visited_prior_mass', 0.0) or 0.0
                            )
                            search_stats['tree_reuse_fresh_floor_sum'] += int(
                                search_metadata.get('tree_reuse_fresh_floor', budget) or budget
                            )
                            search_stats['tree_reuse_scout_stability_sum'] += float(
                                search_metadata.get('tree_reuse_scout_stability', 0.0) or 0.0
                            )
                            search_stats['tree_reuse_scout_extra_credit_sum'] += int(
                                search_metadata.get('tree_reuse_scout_extra_credit', 0) or 0
                            )
                            search_stats['tree_reuse_scout_reduced_count'] += int(bool(
                                search_metadata.get('tree_reuse_scout_search_reduced', False)
                            ))
                        search_stats['shared_tree_searches'] += int(
                            self.share_trees and not bool(gs.get('has_frozen_opponent', False))
                        )
                        difficulty = float(search_metadata.get('dynamic_budget_difficulty', 0.0) or 0.0)
                        if math.isfinite(difficulty):
                            search_stats['difficulty_samples'] += 1
                            search_stats['difficulty_sum'] += difficulty
                            search_stats['difficulty_sq_sum'] += difficulty * difficulty
                            search_stats['difficulty_budget_cross_sum'] += difficulty * float(budget)
                            search_stats['budget_sq_sum'] += float(budget) * float(budget)
            if not self.opponent_mcts_by_label:
                _run_search_for_indices(
                    active_indices,
                    self.mcts,
                    'board_history',
                    '_search_session',
                )
            else:
                _run_search_for_indices(
                    learner_indices,
                    self.mcts,
                    'board_history',
                    '_search_session',
                )
                for label, indices in grouped_opponent_indices.items():
                    opponent_mcts = self.opponent_mcts_by_label.get(label)
                    if opponent_mcts is None:
                        continue
                    _run_search_for_indices(
                        indices,
                        opponent_mcts,
                        'opponent_board_history',
                        '_opponent_search_session',
                    )
            for idx in active_indices:
                gs = game_states[idx]
                board = gs['board']
                visit_payload = visit_counts_by_index.get(idx, None)
                if visit_payload is None:
                    continue
                visit_counts, search_metadata = visit_payload

                if self.temp_threshold > 0 and gs['move_count'] < self.temp_threshold:
                    temperature = self.temperature
                else:
                    temperature = 0.0
                learner_turn = bool(gs.get('_learner_turn_cache', True))
                game_opponent_mcts = gs.get('opponent_mcts')
                session_key = (
                    '_search_session'
                    if learner_turn or game_opponent_mcts is None
                    else '_opponent_search_session'
                )
                search_session = gs.get(session_key)
                root = search_session.root if search_session is not None else None
                adjudication_t0 = time.perf_counter() if self.profile_enabled else None
                adjudicated_result = self._maybe_adjudicate_game(gs, root, board)
                if self.profile_enabled:
                    self._profile_add('adjudication_time', time.perf_counter() - adjudication_t0)
                    self._profile_inc('adjudication_calls', 1)
                if adjudicated_result is not None:
                    gs['adjudicated_result'] = adjudicated_result
                    gs['done'] = True
                    self._clear_game_search_state(gs)
                    self._mark_game_completed(gs)
                    continue

                resigned_result = self._maybe_resign_game(gs, root, board)
                if resigned_result is not None:
                    gs['resigned_result'] = resigned_result
                    gs['done'] = True
                    self._clear_game_search_state(gs)
                    self._mark_game_completed(gs)
                    continue

                move_t0 = time.perf_counter() if self.profile_enabled else None
                selected_move_override = (
                    search_metadata.get('selected_move_override')
                    if isinstance(search_metadata, dict)
                    else None
                )
                if selected_move_override in visit_counts:
                    # Gumbel noise already supplies self-play exploration; the
                    # Sequential-Halving winner is the action prescribed by the
                    # algorithm, independent of the legacy visit temperature.
                    move = selected_move_override
                else:
                    move = self._select_move_from_visits(visit_counts, temperature)
                if (
                    isinstance(search_metadata, dict)
                    and root is not None
                    and root.expanded
                    and root.edges is not None
                ):
                    played_edge_idx = root.edges._get_move_index(move)
                    if played_edge_idx is not None:
                        played_edge_visits = int(root.edges.visit_counts[int(played_edge_idx)])
                        if played_edge_visits > 0:
                            search_metadata['played_q'] = float(max(
                                -1.0,
                                min(
                                    1.0,
                                    -float(root.edges.value_sums[int(played_edge_idx)])
                                    / float(played_edge_visits),
                                ),
                            ))
                if self.profile_enabled:
                    self._profile_add('move_selection_time', time.perf_counter() - move_t0)
                    self._profile_inc('move_selection_calls', 1)
                store_policy_position = self._should_store_policy_position(
                    learner_turn,
                    game_opponent_mcts,
                    gs.get('opponent_source_label', self.opponent_source_label),
                )
                if store_policy_position:
                    _accumulate_target_quality(search_metadata, board)
                    policy_t0 = time.perf_counter() if self.profile_enabled else None
                    target_visit_counts = visit_counts
                    policy_is_probability_target = False
                    if isinstance(search_metadata, dict):
                        probability_target = search_metadata.get('policy_target_probs_override')
                        if isinstance(probability_target, dict) and probability_target:
                            target_visit_counts = probability_target
                            policy_is_probability_target = True
                        else:
                            override_visit_counts = search_metadata.get('policy_visit_counts_override')
                            if isinstance(override_visit_counts, dict) and override_visit_counts:
                                target_visit_counts = override_visit_counts
                    policy_visit_counts = (
                        self._prune_policy_target_weights(target_visit_counts)
                        if policy_is_probability_target
                        else self._prune_policy_target_visits(target_visit_counts)
                    )
                    policy_indices, policy_values = _build_sparse_policy_target_from_visits(policy_visit_counts, board)
                    if root is not None:
                        # The root was expanded by this search, so its cached
                        # legal indices are exactly the current board's legal
                        # mask.  Reusing them avoids regenerating legal moves
                        # and remapping every move for replay storage.
                        if self.mcts.input_encoder_id == 'planes_history_v2':
                            cached_legal_indices = self.mcts._encode_legal_indices_native(
                                [root],
                                [root.get_legal_moves()],
                            )[0]
                        else:
                            _, cached_legal_indices = root.get_legal_moves_and_indices()
                        legal_indices_full = torch.from_numpy(
                            cached_legal_indices.astype(np.int16, copy=False)
                        )
                    else:
                        legal_moves = chess.legal_moves(board)
                        if self.mcts.input_encoder_id == 'planes_history_v2':
                            native_indices = self.mcts.encode_legal_move_indices(
                                board,
                                legal_moves,
                            )
                            legal_indices_full = torch.from_numpy(
                                native_indices.astype(np.int16, copy=False)
                            )
                        else:
                            legal_indices_full = torch.tensor(
                                [move_to_index(legal_move, board) for legal_move in legal_moves],
                                dtype=torch.int16,
                            )
                    history_count = len(gs['board_history'])
                    # The active replay cap is deliberately evenly spaced and
                    # training is game-balanced, so importance ranking is not a
                    # sampling input. The compact history sequence exposes the
                    # legacy constant slot to postgame replay construction.
                    # Policy weight comes from completed effective visits when
                    # budget-based teacher weighting is active. The assigned
                    # budget alone is not evidence that the search completed.
                    search_changed_top, search_q_delta = (
                        _search_correction_metadata(search_metadata)
                    )
                    policy_weight = 1.0
                    if self.teacher_policy_budget_weighting_enabled:
                        effective_simulations = (
                            search_metadata.get('simulations_used')
                            if isinstance(search_metadata, dict)
                            else None
                        )
                        budget_weight = teacher_policy_weight_from_effective_simulations(
                            effective_simulations,
                            nominal_simulations=self.num_simulations,
                            min_budget_ratio=self.teacher_policy_min_budget_ratio,
                        )
                        if budget_weight is not None:
                            policy_weight = float(budget_weight)
                    weak_teacher_target = policy_weight <= 0.0
                    replay_source_code = _replay_source_code(
                        learner_turn,
                        game_opponent_mcts,
                        gs.get('opponent_source_label', self.opponent_source_label),
                    )
                    # PCR no longer splits roots into full/fast searches. Every
                    # completed root now owns valid search metadata; preserve it
                    # directly in replay instead of gating it on the removed
                    # ``full_search`` flag.
                    replay_search_metadata = (
                        search_metadata if isinstance(search_metadata, dict) else {}
                    )
                    gs['game_history'].append(_CompactSelfPlayHistoryEntry(
                        history_count=history_count,
                        ply_index=int(gs.get('move_count', len(gs['game_history']))),
                        policy_indices=policy_indices,
                        policy_values=policy_values,
                        turn=board.turn,
                        policy_weight=policy_weight,
                        source_code=replay_source_code,
                        legal_indices=legal_indices_full,
                        fen=chess.board_fen(board),
                        root_q=(
                            float(replay_search_metadata.get('root_value'))
                            if (
                                not weak_teacher_target
                                and replay_search_metadata.get('root_value') is not None
                            )
                            else float('nan')
                        ),
                        history_fens=tuple(
                            gs.get('fen_history', [])[-self.history_positions:]
                        ),
                        repetition_count=_game_repetition_count_before_current(gs, board),
                        history_repetition_counts=tuple(
                            gs.get('repetition_history', [])[-self.history_positions:]
                        ),
                        played_action_index=int(
                            self.mcts.encode_move_index(move, board, root=root)
                        ),
                        search_changed_top=search_changed_top,
                        search_q_delta=search_q_delta,
                        best_q=(
                            float(replay_search_metadata.get('best_q'))
                            if (
                                not weak_teacher_target
                                and replay_search_metadata.get('best_q') is not None
                            )
                            else float('nan')
                        ),
                        played_q=(
                            float(replay_search_metadata.get('played_q'))
                            if (
                                not weak_teacher_target
                                and replay_search_metadata.get('played_q') is not None
                            )
                            else float('nan')
                        ),
                        orig_q=(
                            float(replay_search_metadata.get('orig_q'))
                            if (
                                not weak_teacher_target
                                and replay_search_metadata.get('orig_q') is not None
                            )
                            else float('nan')
                        ),
                        policy_kld=(
                            float(replay_search_metadata.get('policy_kld'))
                            if replay_search_metadata.get('policy_kld') is not None
                            else float('nan')
                        ),
                        search_visits=int(
                            replay_search_metadata.get('search_visits', 0) or 0
                        ),
                        search_budget_assigned=replay_search_metadata.get(
                            'simulation_budget'
                        ),
                        search_simulations_effective=replay_search_metadata.get(
                            'simulations_used'
                        ),
                        search_simulations_fresh=replay_search_metadata.get(
                            'fresh_simulations_used'
                        ),
                        search_visits_inherited_credit=replay_search_metadata.get(
                            'inherited_visit_credit'
                        ),
                    ))
                    if self.profile_enabled:
                        self._profile_add('policy_target_build_time', time.perf_counter() - policy_t0)
                        self._profile_inc('policy_target_build_calls', 1)

                # Update history BEFORE making the move
                # Store cached tensors for both POVs to avoid repeated FEN parse + tensor rebuild.
                repetition_count = _game_repetition_count_before_current(gs, board)
                gs['_played_action_indices'][int(gs['move_count'])] = int(
                    self.mcts.encode_move_index(move, board, root=root)
                )
                gs['board_history'].append(
                    self.mcts._encode_history_entry(
                        board,
                        repetition_count=repetition_count,
                    )
                )
                game_opponent_mcts = gs.get('opponent_mcts')
                if (
                    game_opponent_mcts is not None
                    and gs.get('opponent_board_history') is not gs['board_history']
                ):
                    gs['opponent_board_history'].append(
                        game_opponent_mcts._encode_history_entry(
                            board,
                            repetition_count=repetition_count,
                        )
                    )
                gs.setdefault('fen_history', []).append(chess.board_fen(board))
                gs.setdefault('repetition_history', []).append(repetition_count)
                self._trim_history_cache(gs['board_history'])
                self._trim_history_cache(
                    gs.get('opponent_board_history', []),
                    history_positions=(
                        game_opponent_mcts.history_positions
                        if game_opponent_mcts is not None
                        else 0
                    ),
                )
                self._trim_history_cache(gs['fen_history'])
                self._trim_history_cache(gs['repetition_history'])

                if (
                    not gs.get('_hard_start', False)
                    and len(gs['_opening_sequence']) < _OPENING_DIVERSITY_SEQUENCE_PLIES
                ):
                    gs['_opening_sequence'].append(move.uci())

                # Preserve the explicit no-sharing mode. Frozen opponents have
                # separate model sessions and both must observe every actual ply.
                keep_model_trees = self.share_trees or gs['has_frozen_opponent']
                if not keep_model_trees:
                    self._clear_game_search_state(gs)

                chess.apply_move(board, move)
                gs['move_count'] += 1
                _record_position_count(gs['position_counts'], board)
                if keep_model_trees:
                    self._advance_game_search_sessions(gs, move)

                forced_game_over = chess.is_game_over(board, claim_draw=False)
                auto_claim_draw = self._should_auto_claim_draw(board, gs['move_count'])
                if forced_game_over or auto_claim_draw or gs['move_count'] >= max_moves:
                    gs['done'] = True
                    gs['ended_by_auto_claim_draw'] = auto_claim_draw
                    # Free up memory immediately
                    self._clear_game_search_state(gs)
                    self._mark_game_completed(gs)
            _retire_completed_games()
            _fill_active_slots()

        _flush_completed_games(force=True)
        positions = output_positions
        game_lengths = output_game_lengths
        finalized_game_stats = finalized_game_stats or {}
        dropped_positions = int(finalized_game_stats.get('dropped_positions', 0))
        truncated_games = int(finalized_game_stats.get('truncated_games', 0))
        claimable_draw_ended_games = int(finalized_game_stats.get('claimable_draw_ended_games', 0))
        adjudicated_games = int(finalized_game_stats.get('adjudicated_games', 0))
        syzygy_ended_games = int(finalized_game_stats.get('syzygy_ended_games', 0))
        syzygy_probe_positions = int(finalized_game_stats.get('syzygy_probe_positions', 0))
        syzygy_probe_hits = int(finalized_game_stats.get('syzygy_probe_hits', 0))
        resigned_games = int(finalized_game_stats.get('resigned_games', 0))
        completed_length_sum = int(finalized_game_stats.get('completed_length_sum', 0))
        truncated_length_sum = int(finalized_game_stats.get('truncated_length_sum', 0))
        completed_white_wins = int(finalized_game_stats.get('completed_white_wins', 0))
        completed_black_wins = int(finalized_game_stats.get('completed_black_wins', 0))
        completed_draws = int(finalized_game_stats.get('completed_draws', 0))
        learner_wins = int(finalized_game_stats.get('learner_wins', 0))
        learner_draws = int(finalized_game_stats.get('learner_draws', 0))
        learner_losses = int(finalized_game_stats.get('learner_losses', 0))
        opponent_source_counts = dict(finalized_game_stats.get('opponent_source_counts', {}) or {})
        opponent_source_results = dict(finalized_game_stats.get('opponent_source_results', {}) or {})
        decisive_games = int(finalized_game_stats.get('decisive_games', 0))
        decisive_length_sum = int(finalized_game_stats.get('decisive_length_sum', 0))
        curriculum_dropped_positions = int(finalized_game_stats.get('curriculum_dropped_positions', 0))
        cap_dropped_positions = int(finalized_game_stats.get('cap_dropped_positions', 0))
        finalized_game_count = int(finalized_game_stats.get('total_games', 0))
        hard_start_games = int(finalized_game_stats.get('hard_start_games', 0))
        opening_prefix_sampled_games = int(
            finalized_game_stats.get('opening_prefix_sampled_games', 0)
        )
        opening_prefix_games = int(finalized_game_stats.get('opening_prefix_games', 0))
        opening_prefix_plies_sum = int(
            finalized_game_stats.get('opening_prefix_plies_sum', 0)
        )
        opening_sequence_counts = dict(
            finalized_game_stats.get('opening_sequence_counts', {}) or {}
        )

        source_label = self.opponent_source_label
        if len(opponent_source_counts) > 1:
            source_label = 'mixed'
        elif len(opponent_source_counts) == 1:
            source_label = next(iter(opponent_source_counts.keys()))
        target_quality_samples = int(target_quality['samples'])
        target_quality_q_samples = int(target_quality['q_comparable'])
        target_quality_changed_q_samples = int(target_quality['changed_q_comparable'])
        q_delta_values = list(target_quality.get('q_delta_values', []) or [])
        q_delta_hist = _q_delta_histogram(q_delta_values)
        changed_q_delta_values = list(target_quality.get('changed_q_delta_values', []) or [])
        changed_q_delta_hist = _q_delta_histogram(changed_q_delta_values)
        target_phase_stats = {}
        for phase in ('opening', 'middlegame', 'endgame'):
            samples = float(target_quality.get(f'{phase}_samples', 0) or 0)
            changed = float(target_quality.get(f'{phase}_changed_count', 0) or 0)
            target_phase_stats[f'mcts_phase_{phase}_samples'] = int(samples)
            target_phase_stats[f'mcts_phase_{phase}_changed_count'] = int(changed)
            target_phase_stats[f'mcts_changed_{phase}_rate'] = changed / samples if samples > 0.0 else 0.0
        budget_quality_stats = {}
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
                budget_quality_stats[f'{prefix}_{suffix}'] = target_quality[f'{prefix}_{suffix}']
        budget_quality_stats['mcts_budget_quality_levels_raw'] = {
            key: dict(value) for key, value in mcts_budget_quality_levels.items()
        }
        return positions, game_lengths, {
            'total_games': finalized_game_count,
            'truncated_games': int(truncated_games),
            'dropped_positions': int(dropped_positions),
            'claimable_draw_ended_games': int(claimable_draw_ended_games),
            'adjudicated_games': int(adjudicated_games),
            'syzygy_ended_games': int(syzygy_ended_games),
            'syzygy_probe_positions': int(syzygy_probe_positions),
            'syzygy_probe_hits': int(syzygy_probe_hits),
            'search_simulations_used_sum': int(search_stats['sim_used']),
            'search_fresh_simulations_used_sum': int(search_stats['fresh_sim_used']),
            'search_inherited_visit_credit_sum': int(search_stats['inherited_visit_credit']),
            'search_simulations_budget_sum': int(search_stats['sim_budget']),
            'search_samples': int(search_stats['samples']),
            'search_simulations_used_samples': list(search_stats['samples_list']),
            'search_simulations_budget_samples': list(search_stats['budget_samples_list']),
            'gumbel_action_budget_sum': int(search_stats['gumbel_action_budget_sum']),
            'gumbel_considered_actions_sum': int(
                search_stats['gumbel_considered_actions_sum']
            ),
            'gumbel_initial_round_visits_sum': int(
                search_stats['gumbel_initial_round_visits_sum']
            ),
            'gumbel_width_adapted_count': int(
                search_stats['gumbel_width_adapted_count']
            ),
            'search_difficulty_samples': int(search_stats['difficulty_samples']),
            'search_difficulty_sum': float(search_stats['difficulty_sum']),
            'search_difficulty_sq_sum': float(search_stats['difficulty_sq_sum']),
            'search_difficulty_budget_cross_sum': float(search_stats['difficulty_budget_cross_sum']),
            'search_budget_sq_sum': float(search_stats['budget_sq_sum']),
            **budget_quality_stats,
            'tree_reuse_attempts': int(search_stats['tree_reuse_attempts']),
            'tree_reuse_hits': int(search_stats['tree_reuse_hits']),
            'tree_inherited_visits_sum': int(search_stats['tree_inherited_visits_sum']),
            'tree_reuse_credit_samples': int(search_stats['tree_reuse_credit_samples']),
            'tree_reuse_quality_sum': float(search_stats['tree_reuse_quality_sum']),
            'tree_reuse_candidate_coverage_sum': float(
                search_stats['tree_reuse_candidate_coverage_sum']
            ),
            'tree_reuse_visited_prior_mass_sum': float(
                search_stats['tree_reuse_visited_prior_mass_sum']
            ),
            'tree_reuse_fresh_floor_sum': int(search_stats['tree_reuse_fresh_floor_sum']),
            'tree_reuse_scout_stability_sum': float(
                search_stats['tree_reuse_scout_stability_sum']
            ),
            'tree_reuse_scout_extra_credit_sum': int(
                search_stats['tree_reuse_scout_extra_credit_sum']
            ),
            'tree_reuse_scout_reduced_count': int(
                search_stats['tree_reuse_scout_reduced_count']
            ),
            'shared_tree_searches': int(search_stats['shared_tree_searches']),
            'hard_start_games': hard_start_games,
            'opening_prefix_sampled_games': opening_prefix_sampled_games,
            'opening_prefix_games': opening_prefix_games,
            'opening_prefix_applied_games': opening_prefix_games,
            'opening_prefix_plies_sum': opening_prefix_plies_sum,
            'opening_sequence_counts': opening_sequence_counts,
            'mcts_prior_agreement_samples': target_quality_samples,
            'policy_target_sample_count': int(target_quality['policy_target_sample_count']),
            'policy_target_challenge_delta_intervention_count': int(
                target_quality['policy_target_challenge_delta_intervention_count']
            ),
            'mcts_prior_agreement_sum': float(target_quality['agreement_sum']),
            'mcts_prior_changed_count': int(target_quality['changed']),
            'mcts_prior_agreement_rate': (
                float(target_quality['agreement_sum']) / float(target_quality_samples)
                if target_quality_samples > 0
                else 0.0
            ),
            'mcts_prior_changed_rate': (
                float(target_quality['changed']) / float(target_quality_samples)
                if target_quality_samples > 0
                else 0.0
            ),
            **target_phase_stats,
            'mcts_prior_top_visit_prob_sum': float(target_quality['prior_top_visit_prob_sum']),
            'mcts_prior_top_visit_prob_mean': (
                float(target_quality['prior_top_visit_prob_sum']) / float(target_quality_samples)
                if target_quality_samples > 0
                else 0.0
            ),
            'mcts_top_prior_prob_sum': float(target_quality['mcts_top_prior_prob_sum']),
            'mcts_top_prior_prob_mean': (
                float(target_quality['mcts_top_prior_prob_sum']) / float(target_quality_samples)
                if target_quality_samples > 0
                else 0.0
            ),
            'mcts_policy_kl_sum': float(target_quality['policy_kl_sum']),
            'mcts_policy_kl_mean': (
                float(target_quality['policy_kl_sum']) / float(target_quality_samples)
                if target_quality_samples > 0
                else 0.0
            ),
            'mcts_top_visit_prob_sum': float(target_quality['top_visit_prob_sum']),
            'mcts_top_visit_prob_mean': (
                float(target_quality['top_visit_prob_sum']) / float(target_quality_samples)
                if target_quality_samples > 0
                else 0.0
            ),
            'mcts_visit_gap_sum': float(target_quality['visit_gap_sum']),
            'mcts_visit_gap_mean': (
                float(target_quality['visit_gap_sum']) / float(target_quality_samples)
                if target_quality_samples > 0
                else 0.0
            ),
            'mcts_visit_entropy_sum': float(target_quality['visit_entropy_sum']),
            'mcts_visit_entropy_mean': (
                float(target_quality['visit_entropy_sum']) / float(target_quality_samples)
                if target_quality_samples > 0
                else 0.0
            ),
            'mcts_good_target_count': int(target_quality['good_target_count']),
            'mcts_good_target_rate': (
                float(target_quality['good_target_count']) / float(target_quality_samples)
                if target_quality_samples > 0
                else 0.0
            ),
            'mcts_explored_prior_mass_sum': float(target_quality['explored_prior_mass_sum']),
            'mcts_explored_prior_mass_mean': (
                float(target_quality['explored_prior_mass_sum']) / float(target_quality_samples)
                if target_quality_samples > 0
                else 0.0
            ),
            'mcts_visited_move_count_sum': float(target_quality['visited_move_count_sum']),
            'mcts_visited_move_count_mean': (
                float(target_quality['visited_move_count_sum']) / float(target_quality_samples)
                if target_quality_samples > 0
                else 0.0
            ),
            'mcts_legal_move_count_sum': float(target_quality['legal_move_count_sum']),
            'mcts_legal_move_count_mean': (
                float(target_quality['legal_move_count_sum']) / float(target_quality_samples)
                if target_quality_samples > 0
                else 0.0
            ),
            'mcts_visit_coverage_ratio_sum': float(target_quality['visit_coverage_ratio_sum']),
            'mcts_visit_coverage_ratio_mean': (
                float(target_quality['visit_coverage_ratio_sum']) / float(target_quality_samples)
                if target_quality_samples > 0
                else 0.0
            ),
            'mcts_q_delta_samples': target_quality_q_samples,
            'mcts_q_delta_sum': float(target_quality['q_delta_sum']),
            'mcts_q_delta_values': q_delta_values,
            'mcts_q_delta_hist': q_delta_hist,
            'mcts_q_delta_mean': (
                float(target_quality['q_delta_sum']) / float(target_quality_q_samples)
                if target_quality_q_samples > 0
                else 0.0
            ),
            'mcts_q_delta_p10': (
                _q_delta_percentile_from_histogram(q_delta_hist, 10)
                if sum(q_delta_hist or []) > 0
                else 0.0
            ),
            'mcts_q_delta_p50': (
                _q_delta_percentile_from_histogram(q_delta_hist, 50)
                if sum(q_delta_hist or []) > 0
                else 0.0
            ),
            'mcts_q_delta_p90': (
                _q_delta_percentile_from_histogram(q_delta_hist, 90)
                if sum(q_delta_hist or []) > 0
                else 0.0
            ),
            'mcts_changed_to_lower_q_count': int(target_quality['changed_to_lower_q']),
            'mcts_changed_to_lower_q_rate': (
                float(target_quality['changed_to_lower_q']) / float(target_quality_q_samples)
                if target_quality_q_samples > 0
                else 0.0
            ),
            'mcts_changed_to_higher_q_count': int(target_quality['changed_to_higher_q']),
            'mcts_changed_q_delta_samples': int(target_quality_changed_q_samples),
            'mcts_changed_q_delta_sum': float(target_quality['changed_q_delta_sum']),
            'mcts_changed_q_delta_values': changed_q_delta_values,
            'mcts_changed_q_delta_hist': changed_q_delta_hist,
            'mcts_changed_q_delta_mean': (
                float(target_quality['changed_q_delta_sum']) / float(target_quality_changed_q_samples)
                if target_quality_changed_q_samples > 0
                else 0.0
            ),
            'mcts_changed_q_delta_p10': (
                _q_delta_percentile_from_histogram(changed_q_delta_hist, 10)
                if sum(changed_q_delta_hist or []) > 0
                else 0.0
            ),
            'mcts_changed_q_delta_p50': (
                _q_delta_percentile_from_histogram(changed_q_delta_hist, 50)
                if sum(changed_q_delta_hist or []) > 0
                else 0.0
            ),
            'mcts_changed_q_delta_p90': (
                _q_delta_percentile_from_histogram(changed_q_delta_hist, 90)
                if sum(changed_q_delta_hist or []) > 0
                else 0.0
            ),
            'mcts_changed_to_higher_q_rate': (
                float(target_quality['changed_to_higher_q']) / float(target_quality_changed_q_samples)
                if target_quality_changed_q_samples > 0
                else 0.0
            ),
            'mcts_changed_to_lower_q_when_changed_rate': (
                float(target_quality['changed_to_lower_q']) / float(target_quality_changed_q_samples)
                if target_quality_changed_q_samples > 0
                else 0.0
            ),
            'resigned_games': int(resigned_games),
            'completed_length_sum': int(completed_length_sum),
            'truncated_length_sum': int(truncated_length_sum),
            'completed_white_wins': int(completed_white_wins),
            'completed_black_wins': int(completed_black_wins),
            'completed_draws': int(completed_draws),
            'learner_wins': int(learner_wins),
            'learner_draws': int(learner_draws),
            'learner_losses': int(learner_losses),
            'decisive_games': int(decisive_games),
            'decisive_length_sum': int(decisive_length_sum),
            'curriculum_dropped_positions': int(curriculum_dropped_positions),
            'cap_dropped_positions': int(cap_dropped_positions),
            'teacher_cap_kld_selected_sum': float(
                finalized_game_stats.get('teacher_cap_kld_selected_sum', 0.0) or 0.0
            ),
            'teacher_cap_kld_selected_count': int(
                finalized_game_stats.get('teacher_cap_kld_selected_count', 0) or 0
            ),
            'teacher_cap_kld_dropped_sum': float(
                finalized_game_stats.get('teacher_cap_kld_dropped_sum', 0.0) or 0.0
            ),
            'teacher_cap_kld_dropped_count': int(
                finalized_game_stats.get('teacher_cap_kld_dropped_count', 0) or 0
            ),
            'opponent_source': source_label,
            'opponent_source_counts': opponent_source_counts,
            'opponent_source_results': opponent_source_results,
        }

    def _select_move_from_visits(self, visit_counts, temperature):
        return _select_move_from_visits_safe(visit_counts, temperature)
