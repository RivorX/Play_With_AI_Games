"""
Replay buffer for RL training.
"""

import math

import numpy as np
import torch

from src.mcts.policy_budget import (
    completed_search_count,
    search_count,
    teacher_budget_ratio,
    policy_weight_from_ratio,
    mask_search_q,
)
from src.mcts.native import get_native_mcts
from src.models.data.se_cnn_v9.helpers import ACTION_SIZE, MAX_LEGAL_MOVES
from src.models.data.nested_cnn_v10.encoder import (
    CURRENT_METADATA_START,
    HALFMOVE_CLOCK_OFFSET,
    MATERIAL_BALANCE_OFFSET,
    MATERIAL_BALANCE_PLANES,
    PLANES_PER_POSITION,
    REPETITION_PLANE_OFFSET,
    history_positions_from_input_planes,
    normalize_repetition_plane_mode,
)
from src.models.data.nested_cnn_v10.history_integrity import (
    exact_repetition_history_valid_rows,
)
from src.mcts.q_delta import USEFUL_SEARCH_Q_DELTA_MIN
from .batch import policy_target_reliability


_DEFAULT_MAX_POLICY_TARGETS = 256
EXPERIMENTAL_MIN_POLICY_GAP = 0.02
_REPLAY_STATE_VERSION = 13
_UNKNOWN_SEARCH_COUNT = -1
_MAX_SEARCH_COUNT = (1 << 31) - 1
_COMPACT_BOARD_CODEC_V1 = "planes_history_v1"
_COMPACT_BOARD_CODEC_V2 = "planes_history_v2"
_COMPACT_BOARD_STORAGE_PACKED_V1 = "packed_binary_planes_v1"
_DENSE_BOARD_STORAGE = "dense"
_REPLAY_TENSOR_FIELDS = (
    "_boards",
    "_values",
    "_policy_indices",
    "_policy_values",
    "_policy_lengths",
    "_legal_indices",
    "_legal_lengths",
    "_importance",
    "_policy_sample_weights",
    "_value_sample_weights",
    "_moves_left",
    "_insertion_iterations",
    "_source_codes",
    "_root_q_targets",
    "_search_changed_top",
    "_search_q_deltas",
    "_best_q_targets",
    "_played_q_targets",
    "_orig_q_targets",
    "_policy_kld_targets",
    "_search_visits",
    "_search_budget_assigned",
    "_search_simulations_effective",
    "_search_simulations_fresh",
    "_search_visits_inherited_credit",
    "_game_ids",
    "_game_ply_indices",
    "_regret_targets",
    "_archive_ids",
    "_policy_target_iterations",
    "_last_reanalysis_iterations",
    "_reanalysis_counts",
    "_policy_gaps",
    "_training_exposures",
    "_reply_action_indices",
    "_reply_targets",
    "_policy_target_proven",
    "_actor_top_indices",
    "_actor_top_probs",
    "_actor_versions",
    "_target_versions",
)
REPLAY_SOURCE_UNKNOWN = 0
REPLAY_SOURCE_LEARNER = 1
REPLAY_SOURCE_FROZEN_BEST = 2
REPLAY_SOURCE_FROZEN_HISTORY = 3
# Source codes remain stable for replay/checkpoint compatibility.
REPLAY_SOURCE_CHAMPION = REPLAY_SOURCE_FROZEN_BEST
REPLAY_SOURCE_LABELS = {
    REPLAY_SOURCE_UNKNOWN: "unknown",
    REPLAY_SOURCE_LEARNER: "learner",
    REPLAY_SOURCE_FROZEN_BEST: "frozen_best",
    REPLAY_SOURCE_FROZEN_HISTORY: "frozen_history",
}


def _search_count_or_unknown(value):
    """Normalize optional search accounting without inventing legacy values."""
    count = search_count(value)
    return _UNKNOWN_SEARCH_COUNT if count is None else count


def _coerce_version(value):
    try:
        version = int(value)
    except (TypeError, ValueError, OverflowError):
        return -1
    if isinstance(value, bool) or version != value or not -1 <= version <= _MAX_SEARCH_COUNT:
        return -1
    return version


def _reanalysis_metadata(row):
    """Convert optional search measurements before any replay rows are replaced."""
    metadata = dict(row or {})
    for key, limit in (
        ("root_q", 1.0), ("best_q", 1.0), ("orig_q", 1.0),
        ("search_q_delta", 2.0), ("policy_kld", torch.finfo(torch.float32).max),
    ):
        raw = metadata.get(key)
        value = float(raw) if raw is not None else math.nan
        if not math.isnan(value) and abs(value) > limit:
            raise ValueError(f"Reanalysis {key} is out of range: {value}")
        metadata[key] = value
    metadata["search_visits"] = search_count(metadata.get("search_visits")) or 0
    metadata["search_changed_top"] = bool(metadata.get("search_changed_top", False))
    return metadata


def _fen_resets_repetition_history(fen):
    """Return True when prior positions cannot affect repetition from this FEN.

    A zero halfmove clock follows a pawn move or capture, so no position before
    the FEN can legally recur.  This makes a FEN-only hard start exact without
    retaining a full Python move stack for every replay row.
    """
    try:
        parts = str(fen or "").split()
        return len(parts) >= 5 and int(parts[4]) == 0
    except (TypeError, ValueError):
        return False


def _has_reanalysis_suffix(fen, history):
    """Cheap prefilter. MCTS verifies legal transitions on selected rows."""
    try:
        clock = int(fen.split()[4])
        return clock == 0 or (
            0 < clock <= len(history or ())
            and _fen_resets_repetition_history(history[-clock])
        )
    except (AttributeError, IndexError, TypeError, ValueError):
        return False


def _reanalysis_priority_weights(
    regret,
    q_delta,
    changed_top,
    target_age,
    policy_kld,
    *,
    min_staleness,
):
    """Bound replay refresh priority by regret, target age, and actor surprise.

    ``policy_kld`` is stored KL(MCTS target || self-play actor prior), not a
    current-learner difficulty estimate. Missing KL receives a neutral factor.
    """
    regret = np.asarray(regret, dtype=np.float64).reshape(-1)
    q_delta = np.asarray(q_delta, dtype=np.float64).reshape(-1)
    changed_top = np.asarray(changed_top, dtype=bool).reshape(-1)
    target_age = np.asarray(target_age, dtype=np.float64).reshape(-1)
    policy_kld = np.asarray(policy_kld, dtype=np.float64).reshape(-1)
    if not (
        regret.shape == q_delta.shape == changed_top.shape
        == target_age.shape == policy_kld.shape
    ):
        raise ValueError("Reanalysis priority inputs must have matching row counts")

    safe_regret = np.nan_to_num(regret, nan=0.0, posinf=0.0, neginf=0.0)
    priority = 0.25 + np.sqrt(np.maximum(0.0, safe_regret))
    priority *= 1.0 + np.where(
        changed_top & np.isfinite(q_delta) & (q_delta > USEFUL_SEARCH_Q_DELTA_MIN),
        np.clip(q_delta, 0.0, 0.50) / 0.20,
        0.0,
    )

    safe_age = np.nan_to_num(target_age, nan=float(min_staleness))
    age_excess = np.maximum(0.0, safe_age - float(min_staleness))
    age_factor = 1.0 + 0.5 * np.clip(age_excess / 4.0, 0.0, 1.0)

    valid_kl = np.isfinite(policy_kld) & (policy_kld >= 0.0)
    surprise_factor = np.ones_like(priority)
    log_surprise = np.log1p(np.maximum(policy_kld[valid_kl], 0.0))
    reference_surprise = float(np.median(log_surprise)) if log_surprise.size else 0.0
    if reference_surprise > 1e-8:
        ratio = np.log1p(np.maximum(policy_kld[valid_kl], 0.0)) / reference_surprise
        surprise_factor[valid_kl] = 0.5 + 0.5 * np.clip(ratio, 0.0, 2.0)

    return priority * age_factor * surprise_factor


class ReplayBuffer:
    """
    Replay buffer backed by preallocated tensors.
    """

    def __init__(
        self,
        max_size,
        max_policy_targets=_DEFAULT_MAX_POLICY_TARGETS,
        use_fp16=False,
        compact_boards=False,
        compact_board_codec=_COMPACT_BOARD_CODEC_V1,
        store_hard_positions=True,
        repetition_plane_mode="unknown",
    ):
        self.max_size = int(max_size)
        self.max_policy_targets = max(1, int(max_policy_targets))
        self.use_fp16 = bool(use_fp16)
        self.compact_boards = bool(compact_boards)
        self.compact_board_codec = str(compact_board_codec or _COMPACT_BOARD_CODEC_V1)
        self.store_hard_positions = bool(store_hard_positions)
        self.repetition_plane_mode = normalize_repetition_plane_mode(
            repetition_plane_mode
        )
        self.decisive_value_epsilon = 0.05
        self.value_balance_epsilon = 0.05
        self.recent_window_fraction = 0.25
        self.size = 0
        self.position = 0

        self._boards = None
        self._board_shape = None
        self._board_storage_format = None
        self._board_binary_channels = ()
        self._board_metadata_channels = ()
        self._board_binary_channel_positions = {}
        self._board_metadata_channel_positions = {}
        self._packed_binary_bytes = 0
        self._packed_board_width = 0
        self._packed_decode_offsets = None
        self._packed_decode_kinds = None
        self._values = None
        self._policy_indices = None
        self._policy_values = None
        self._policy_lengths = None
        self._legal_indices = None
        self._legal_lengths = None
        self._importance = None
        self._policy_sample_weights = None
        self._value_sample_weights = None
        self._moves_left = None
        self._insertion_iterations = None
        self._source_codes = None
        self._root_q_targets = None
        self._search_changed_top = None
        self._search_q_deltas = None
        self._best_q_targets = None
        self._played_q_targets = None
        self._orig_q_targets = None
        self._policy_kld_targets = None
        self._search_visits = None
        self._search_budget_assigned = None
        self._search_simulations_effective = None
        self._search_simulations_fresh = None
        self._search_visits_inherited_credit = None
        self._game_ids = None
        self._game_ply_indices = None
        self._regret_targets = None
        self._archive_ids = None
        self._policy_target_iterations = None
        self._last_reanalysis_iterations = None
        self._reanalysis_counts = None
        self._policy_gaps = None
        self._training_exposures = None
        self._reply_action_indices = None
        self._policy_target_proven = None
        self._actor_top_indices = None
        self._actor_top_probs = None
        self._actor_versions = None
        self._target_versions = None
        self._reply_targets = None
        self._fens = []
        self._history_fens = []
        self._scratch = {}
        self.current_iteration = 0
        self.current_actor_version = -1
        self.last_sample_age_stats = {}
        self.last_sample_ages = np.empty(0, dtype=np.float32)
        self.last_sample_selection_stats = {}
        self.last_reanalysis_selection_stats = {
            "eligible_rows": 0,
            "selected_rows": 0,
            "selected_target_age_mean": 0.0,
            "selected_actor_kl_mean": 0.0,
            "selected_actor_kl_coverage": 0.0,
        }
        self.last_reanalysis_apply_stats = {}
        self.total_overwritten_positions = 0
        self.total_resize_dropped_positions = 0
        self.history_integrity_dropped_positions = 0
        self.history_integrity_dropped_on_load = 0

    def _ordered_indices_oldest_to_newest(self):
        if self.size <= 0:
            return np.empty(0, dtype=np.int64)
        if self.size < self.max_size:
            return np.arange(self.size, dtype=np.int64)
        return np.concatenate(
            (
                np.arange(self.position, self.max_size, dtype=np.int64),
                np.arange(0, self.position, dtype=np.int64),
            )
        )

    def _ensure_storage_initialized(self, board):
        if self._boards is not None:
            return

        if not torch.is_tensor(board):
            board = torch.as_tensor(board)

        board_shape = tuple(board.shape)
        if self.compact_boards:
            self._configure_compact_board_layout(board_shape)
            self._board_storage_format = _COMPACT_BOARD_STORAGE_PACKED_V1
        else:
            self._board_shape = board_shape
            self._board_storage_format = _DENSE_BOARD_STORAGE
        board_dtype = torch.uint8 if self.compact_boards else (
            torch.float16 if self.use_fp16 else torch.float32
        )
        value_dtype = torch.float16 if self.use_fp16 else torch.float32
        probs_dtype = torch.float16 if self.use_fp16 else torch.float32

        if self._board_storage_format == _COMPACT_BOARD_STORAGE_PACKED_V1:
            self._boards = torch.empty(
                (self.max_size, self._packed_board_width), dtype=torch.uint8
            )
        else:
            self._boards = torch.empty((self.max_size, *board_shape), dtype=board_dtype)
        self._values = torch.empty((self.max_size, 1), dtype=value_dtype)
        self._policy_indices = torch.full(
            (self.max_size, min(64, self.max_policy_targets)),
            -1,
            dtype=torch.int16,
        )
        self._policy_values = torch.zeros(
            self._policy_indices.shape,
            dtype=probs_dtype,
        )
        self._policy_lengths = torch.zeros((self.max_size,), dtype=torch.int16)
        self._legal_indices = torch.full(
            (self.max_size, min(64, MAX_LEGAL_MOVES)),
            -1,
            dtype=torch.int16,
        )
        self._legal_lengths = torch.zeros((self.max_size,), dtype=torch.int16)
        self._importance = torch.zeros((self.max_size,), dtype=torch.float32)
        self._policy_sample_weights = torch.ones((self.max_size,), dtype=torch.float32)
        self._value_sample_weights = torch.ones((self.max_size,), dtype=torch.float32)
        self._moves_left = torch.full((self.max_size, 1), -1.0, dtype=torch.float32)
        self._insertion_iterations = torch.zeros((self.max_size,), dtype=torch.int32)
        self._source_codes = torch.zeros((self.max_size,), dtype=torch.int8)
        self._root_q_targets = torch.full((self.max_size, 1), float("nan"), dtype=torch.float32)
        self._search_changed_top = torch.zeros((self.max_size,), dtype=torch.bool)
        self._search_q_deltas = torch.full((self.max_size,), float("nan"), dtype=torch.float32)
        self._best_q_targets = torch.full((self.max_size, 1), float("nan"), dtype=torch.float32)
        self._played_q_targets = torch.full((self.max_size, 1), float("nan"), dtype=torch.float32)
        self._orig_q_targets = torch.full((self.max_size, 1), float("nan"), dtype=torch.float32)
        self._policy_kld_targets = torch.full((self.max_size,), float("nan"), dtype=torch.float32)
        self._search_visits = torch.zeros((self.max_size,), dtype=torch.int32)
        self._search_budget_assigned = torch.full(
            (self.max_size,), _UNKNOWN_SEARCH_COUNT, dtype=torch.int32
        )
        self._search_simulations_effective = torch.full(
            (self.max_size,), _UNKNOWN_SEARCH_COUNT, dtype=torch.int32
        )
        self._search_simulations_fresh = torch.full(
            (self.max_size,), _UNKNOWN_SEARCH_COUNT, dtype=torch.int32
        )
        self._search_visits_inherited_credit = torch.full(
            (self.max_size,), _UNKNOWN_SEARCH_COUNT, dtype=torch.int32
        )
        self._game_ids = torch.full((self.max_size,), -1, dtype=torch.int64)
        self._game_ply_indices = torch.full((self.max_size,), -1, dtype=torch.int16)
        self._regret_targets = torch.full((self.max_size,), float("nan"), dtype=torch.float32)
        self._archive_ids = torch.full((self.max_size,), -1, dtype=torch.int64)
        self._reply_action_indices = torch.full((self.max_size,), -1, dtype=torch.int16)
        self._reply_targets = torch.full((self.max_size,), -1, dtype=torch.int16)
        self._policy_target_proven = torch.zeros((self.max_size,), dtype=torch.bool)
        self._actor_top_indices = torch.full((self.max_size,), -1, dtype=torch.int16)
        self._actor_top_probs = torch.full((self.max_size,), float("nan"), dtype=torch.float16)
        self._actor_versions = torch.full((self.max_size,), -1, dtype=torch.int32)
        self._target_versions = torch.full((self.max_size,), -1, dtype=torch.int32)
        self._policy_target_iterations = torch.zeros((self.max_size,), dtype=torch.int32)
        self._last_reanalysis_iterations = torch.zeros((self.max_size,), dtype=torch.int32)
        self._reanalysis_counts = torch.zeros((self.max_size,), dtype=torch.uint8)
        self._policy_gaps = torch.full((self.max_size,), float("nan"), dtype=torch.float32)
        self._training_exposures = torch.zeros((self.max_size,), dtype=torch.int32)
        if self.store_hard_positions:
            self._fens = [None] * self.max_size
            self._history_fens = [None] * self.max_size

    @staticmethod
    def _sparse_storage_width(required, limit):
        # Reserve a small amount of space for future rows without allocating
        # the theoretical chess move maximum for every replay position.
        return min(int(limit), max(64, ((int(required) + 15) // 16) * 16))

    def _resize_sparse_storage(self, policy_width, legal_width):
        """Change physical padding while preserving every active target."""
        for field, width, fill in (
            ("_policy_indices", policy_width, -1),
            ("_policy_values", policy_width, 0),
            ("_legal_indices", legal_width, -1),
        ):
            old = getattr(self, field)
            if old.shape[1] == width:
                continue
            new = torch.full((self.max_size, width), fill, dtype=old.dtype)
            copied_width = min(int(old.shape[1]), width)
            new[:self.size, :copied_width].copy_(old[:self.size, :copied_width])
            setattr(self, field, new)

    def _ensure_sparse_storage_width(self, policy_count, legal_count):
        policy_width = int(self._policy_indices.shape[1])
        legal_width = int(self._legal_indices.shape[1])
        if policy_count > policy_width or legal_count > legal_width:
            self._resize_sparse_storage(
                max(policy_width, self._sparse_storage_width(policy_count, self.max_policy_targets)),
                max(legal_width, self._sparse_storage_width(legal_count, MAX_LEGAL_MOVES)),
            )

    def _configure_compact_board_layout(self, board_shape):
        board_shape = tuple(int(dim) for dim in board_shape)
        if len(board_shape) != 3 or board_shape[1:] != (8, 8):
            raise ValueError(
                "Compact replay boards require [planes, 8, 8] tensors, "
                f"got {board_shape}."
            )
        channels = int(board_shape[0])
        if self.compact_board_codec == _COMPACT_BOARD_CODEC_V1:
            if channels < 16 or channels % 16:
                raise ValueError(
                    f"Compact replay codec {self.compact_board_codec!r} does not "
                    f"support board shape {board_shape}."
                )
            metadata_channels = tuple(
                channel
                for offset in range(0, channels, 16)
                for channel in (offset + 14, offset + 15)
            )
            # Native decoder metadata kind IDs: V9 clocks are 1 and 2.
            metadata_kinds = {
                channel: (1 if channel % 16 == 14 else 2) for channel in metadata_channels
            }
        elif self.compact_board_codec == _COMPACT_BOARD_CODEC_V2:
            try:
                history_positions = history_positions_from_input_planes(channels)
            except ValueError as exc:
                raise ValueError(
                    f"Compact replay codec {self.compact_board_codec!r} does not "
                    f"support board shape {board_shape}."
                ) from exc
            repetition_channels = tuple(
                frame * PLANES_PER_POSITION + REPETITION_PLANE_OFFSET
                for frame in range(history_positions + 1)
            )
            halfmove_channel = (
                CURRENT_METADATA_START(history_positions) + HALFMOVE_CLOCK_OFFSET
            )
            material_start = (
                history_positions * PLANES_PER_POSITION + MATERIAL_BALANCE_OFFSET
            )
            metadata_channels = tuple(sorted(
                repetition_channels
                + (halfmove_channel,)
                + tuple(range(material_start, material_start + MATERIAL_BALANCE_PLANES))
            ))
            # V10 repetition, halfmove clock and material are kinds 3–5.
            metadata_kinds = {channel: 3 for channel in repetition_channels}
            metadata_kinds[halfmove_channel] = 4
            metadata_kinds.update({
                channel: 5 for channel in range(material_start, material_start + MATERIAL_BALANCE_PLANES)
            })
        else:
            raise ValueError(
                f"Compact replay codec {self.compact_board_codec!r} does not "
                f"support board shape {board_shape}."
            )

        metadata_set = set(metadata_channels)
        self._board_shape = board_shape
        self._board_metadata_channels = metadata_channels
        self._board_binary_channels = tuple(
            channel for channel in range(channels) if channel not in metadata_set
        )
        self._board_binary_channel_positions = {
            channel: position
            for position, channel in enumerate(self._board_binary_channels)
        }
        self._board_metadata_channel_positions = {
            channel: position
            for position, channel in enumerate(self._board_metadata_channels)
        }
        self._packed_binary_bytes = len(self._board_binary_channels) * 8
        self._packed_board_width = (
            self._packed_binary_bytes + len(self._board_metadata_channels) * 64
        )
        self._packed_decode_offsets = np.empty(channels, dtype=np.int32)
        self._packed_decode_kinds = np.zeros(channels, dtype=np.int32)
        for channel, position in self._board_binary_channel_positions.items():
            self._packed_decode_offsets[channel] = position * 8
        for channel, position in self._board_metadata_channel_positions.items():
            self._packed_decode_offsets[channel] = self._packed_binary_bytes + position * 64
            self._packed_decode_kinds[channel] = metadata_kinds[channel]

    def _encode_compact_planes(self, destination, source):
        """Apply the established lossless metadata codes to a dense byte block."""
        if source.dtype == torch.uint8:
            destination.copy_(source)
            return
        destination.copy_(source)
        channels = int(source.shape[-3])
        if self.compact_board_codec == _COMPACT_BOARD_CODEC_V2:
            history_positions = history_positions_from_input_planes(channels)
            for frame in range(history_positions + 1):
                repetition_channel = (
                    frame * PLANES_PER_POSITION + REPETITION_PLANE_OFFSET
                )
                repetitions = source[..., repetition_channel, :, :].float()
                valid_repetitions = (
                    (repetitions == -1.0)
                    | (repetitions == 0.0)
                    | (repetitions == 0.5)
                    | (repetitions == 1.0)
                )
                if not bool(valid_repetitions.all().item()):
                    raise ValueError(
                        "Compact planes_history_v2 replay requires repetition "
                        "planes encoded as -1, 0, 0.5, or 1."
                    )
                codes = torch.where(
                    repetitions < 0.0,
                    torch.zeros_like(repetitions),
                    torch.round(repetitions * 2.0) + 2.0,
                )
                destination[..., repetition_channel, :, :].copy_(
                    codes.to(dtype=torch.uint8)
                )

            halfmove_channel = (
                CURRENT_METADATA_START(history_positions) + HALFMOVE_CLOCK_OFFSET
            )
            halfmove = source[..., halfmove_channel, :, :].float()
            scaled_halfmove = halfmove * 150.0
            rounded_halfmove = torch.round(scaled_halfmove)
            valid_halfmove = (
                torch.isfinite(scaled_halfmove)
                & (scaled_halfmove >= 0.0)
                & (scaled_halfmove <= 150.0)
                & ((scaled_halfmove - rounded_halfmove).abs() <= 0.05)
            )
            if not bool(valid_halfmove.all().item()):
                raise ValueError(
                    "Compact planes_history_v2 replay requires halfmove-clock "
                    "metadata normalized from integer clocks in [0, 150]."
                )
            destination[..., halfmove_channel, :, :].copy_(
                rounded_halfmove.clamp_(0.0, 150.0).to(dtype=torch.uint8)
            )
            current_start = history_positions * PLANES_PER_POSITION
            material_start = current_start + MATERIAL_BALANCE_OFFSET
            material_end = material_start + MATERIAL_BALANCE_PLANES
            scaled_material = (
                source[..., material_start:material_end, :, :].float() * 16.0
            )
            rounded_material = torch.round(scaled_material)
            material_constant = (
                scaled_material - scaled_material[..., :1, :1]
            ).abs() <= 0.05
            valid_material = (
                torch.isfinite(scaled_material)
                & (scaled_material >= -16.0)
                & (scaled_material <= 16.0)
                & ((scaled_material - rounded_material).abs() <= 0.05)
                & material_constant
            )
            if not bool(valid_material.all().item()):
                raise ValueError(
                    "Compact planes_history_v2 replay requires constant material "
                    "difference planes containing signed integer counts normalized by 16."
                )
            destination[..., material_start:material_end, :, :].copy_(
                (rounded_material + 16.0).to(dtype=torch.uint8)
            )
            return

        for offset in range(0, channels, 16):
            destination[..., offset + 14, :, :].copy_(
                torch.round(source[..., offset + 14, :, :].float() * 50.0)
                .clamp_(0.0, 50.0)
                .to(dtype=torch.uint8)
            )
            destination[..., offset + 15, :, :].copy_(
                torch.round(source[..., offset + 15, :, :].float() * 100.0)
                .clamp_(0.0, 100.0)
                .to(dtype=torch.uint8)
            )

    def _copy_boards_to_packed_storage(self, destination, source):
        if tuple(source.shape[1:]) != self._board_shape:
            raise ValueError(
                f"Replay board shape {tuple(source.shape[1:])} does not match "
                f"initialized shape {self._board_shape}."
            )
        if int(destination.shape[1]) != self._packed_board_width:
            raise ValueError("Packed replay board storage has an invalid row width.")
        binary_indices = torch.tensor(
            self._board_binary_channels, dtype=torch.long, device=source.device
        )
        metadata_indices = torch.tensor(
            self._board_metadata_channels, dtype=torch.long, device=source.device
        )
        for start in range(0, int(source.shape[0]), 2048):
            stop = min(int(source.shape[0]), start + 2048)
            source_chunk = source[start:stop]
            if source.dtype != torch.uint8:
                binary = source_chunk.index_select(1, binary_indices)
                if not bool(((binary == 0) | (binary == 1)).all().item()):
                    raise ValueError(
                        "Compact replay binary planes must contain only finite 0/1 values."
                    )
                del binary
                encoded = torch.empty(
                    (stop - start, *self._board_shape),
                    dtype=torch.uint8,
                    device=source.device,
                )
                self._encode_compact_planes(encoded, source_chunk)
            else:
                encoded = source_chunk
            binary = encoded.index_select(1, binary_indices)
            valid_encoded_binary = (binary == 0) | (binary == 1)
            if not bool(valid_encoded_binary.all().item()):
                raise ValueError(
                    "Compact replay binary planes must encode only 0/1 values."
                )
            packed_binary = torch.zeros(
                binary.shape[:-1], dtype=torch.uint8, device=source.device
            )
            for bit in range(8):
                packed_binary.bitwise_or_(binary[..., bit] << bit)
            packed_binary = packed_binary.reshape(
                stop - start, self._packed_binary_bytes
            )
            metadata = encoded.index_select(1, metadata_indices)
            output = destination[start:stop]
            output[:, :self._packed_binary_bytes].copy_(packed_binary)
            output[:, self._packed_binary_bytes:].copy_(metadata.reshape(stop - start, -1))

    def _copy_boards_to_storage(self, destination, source):
        """Store encoder planes compactly, packing binary planes losslessly.

        Piece/castling/en-passant/attack/occupancy/checker planes are binary.
        Repetition, halfmove clock and current material differences use exact
        uint8 codes; the latter encode signed counts in [-16, 16] with offset 16.
        """
        if self._board_storage_format == _COMPACT_BOARD_STORAGE_PACKED_V1:
            self._copy_boards_to_packed_storage(destination, source)
            return
        if not self.compact_boards:
            destination.copy_(source.to(dtype=destination.dtype))
            return
        self._encode_compact_planes(destination, source)

    def _decode_boards_from_storage(
        self, destination, source, indices=None, packed_destination=None
    ):
        if self._board_storage_format == _COMPACT_BOARD_STORAGE_PACKED_V1:
            if indices is not None:
                if packed_destination is None:
                    packed_source = source.index_select(0, indices)
                else:
                    torch.index_select(source, 0, indices, out=packed_destination)
                    packed_source = packed_destination
            else:
                packed_source = source
            get_native_mcts().decode_replay_planes(
                packed_source.numpy(),
                self._packed_decode_offsets,
                self._packed_decode_kinds,
                destination.numpy(),
            )
            return
        elif indices is not None and source.dtype == destination.dtype:
            # Gather directly into the cached output. Advanced indexing followed
            # by copy_ would hold a second full sampled board batch temporarily.
            torch.index_select(source, 0, indices, out=destination)
        else:
            selected = source if indices is None else source[indices]
            destination.copy_(selected)
        if not self.compact_boards:
            return
        channels = int(destination.shape[-3])
        if self.compact_board_codec == _COMPACT_BOARD_CODEC_V2:
            history_positions = history_positions_from_input_planes(channels)
            for frame in range(history_positions + 1):
                repetition_channel = (
                    frame * PLANES_PER_POSITION + REPETITION_PLANE_OFFSET
                )
                destination[..., repetition_channel, :, :].mul_(0.5).sub_(1.0)
            halfmove_channel = (
                CURRENT_METADATA_START(history_positions)
                + HALFMOVE_CLOCK_OFFSET
            )
            destination[..., halfmove_channel, :, :].div_(150.0)
            current_start = history_positions * PLANES_PER_POSITION
            material_start = current_start + MATERIAL_BALANCE_OFFSET
            material_end = material_start + MATERIAL_BALANCE_PLANES
            material_codes = destination[..., material_start:material_end, :, :]
            if bool((material_codes > 32).any().item()):
                raise ValueError(
                    "Compact planes_history_v2 replay contains an invalid "
                    "material-difference code."
                )
            material_codes.sub_(16.0).div_(16.0)
            return
        for offset in range(0, channels, 16):
            destination[..., offset + 14, :, :].div_(50.0)
            destination[..., offset + 15, :, :].div_(100.0)

    def _stored_board_value(self, row, channel, rank, file):
        if self._board_storage_format != _COMPACT_BOARD_STORAGE_PACKED_V1:
            return self._boards[int(row), int(channel), int(rank), int(file)].item()
        metadata_position = self._board_metadata_channel_positions.get(int(channel))
        if metadata_position is not None:
            offset = (
                self._packed_binary_bytes
                + metadata_position * 64
                + int(rank) * 8
                + int(file)
            )
            return self._boards[int(row), offset].item()
        binary_position = self._board_binary_channel_positions[int(channel)]
        packed_byte = int(self._boards[int(row), binary_position * 8 + int(rank)].item())
        return (packed_byte >> int(file)) & 1

    def history_integrity_keep_mask(
        self,
        boards,
        *,
        packed_board_shape=None,
        game_ply_indices=None,
    ):
        """Return exact-mode rows safe to insert or optimize.

        Packed v10 rows are inspected directly through their binary-piece and
        metadata offsets. This keeps checkpoint scrubbing bounded and avoids
        expanding the replay tensor into dense boards.
        """
        if self.repetition_plane_mode != "exact" or self.compact_board_codec != _COMPACT_BOARD_CODEC_V2:
            dimensions = int(getattr(boards, "ndim", 0))
            count = (
                1 if dimensions == 3
                else int(boards.shape[0]) if dimensions > 0
                else 0
            )
            return torch.ones(count, dtype=torch.bool)

        if packed_board_shape is None:
            dense = torch.as_tensor(boards)
            if dense.ndim == 3:
                dense = dense.unsqueeze(0)
            return exact_repetition_history_valid_rows(
                dense,
                game_ply_indices=game_ply_indices,
                repetition_plane_codes=(
                    dense.dtype == torch.uint8 and self.compact_boards
                ),
            )

        packed_board_shape = tuple(int(dim) for dim in packed_board_shape)
        if self._board_shape is None:
            self._configure_compact_board_layout(packed_board_shape)
        if (
            self._board_storage_format != _COMPACT_BOARD_STORAGE_PACKED_V1
            or self._board_shape != packed_board_shape
            or getattr(boards, "ndim", 0) != 2
            or int(boards.shape[1]) != self._packed_board_width
        ):
            raise ValueError("Packed history validation does not match the v10 replay layout.")

        rows = torch.as_tensor(boards).detach().to(device="cpu", dtype=torch.uint8).contiguous().numpy()
        count = int(rows.shape[0])
        history_positions = history_positions_from_input_planes(packed_board_shape[0])
        valid = np.ones(count, dtype=np.bool_)
        seen_populated_frame = np.zeros(count, dtype=np.bool_)
        actual_frames = np.zeros(count, dtype=np.int64)

        def frame_piece_presence(frame_index):
            populated = np.zeros(count, dtype=np.bool_)
            channel_start = frame_index * PLANES_PER_POSITION
            for channel in range(channel_start, channel_start + REPETITION_PLANE_OFFSET):
                binary_position = self._board_binary_channel_positions[channel]
                begin = binary_position * 8
                populated |= np.any(rows[:, begin:begin + 8] != 0, axis=1)
            return populated

        def repetition_state(frame_index):
            channel = frame_index * PLANES_PER_POSITION + REPETITION_PLANE_OFFSET
            metadata_position = self._board_metadata_channel_positions[channel]
            begin = self._packed_binary_bytes + metadata_position * 64
            plane = rows[:, begin:begin + 64]
            codes = plane[:, 0]
            uniform = np.all(plane == codes[:, None], axis=1)
            exact = uniform & np.isin(codes, (2, 3, 4))
            unknown = uniform & (codes == 0)
            malformed = ~uniform | ~((codes == 0) | (codes == 2) | (codes == 3) | (codes == 4))
            return exact, unknown, malformed

        for frame_index in range(history_positions):
            populated = frame_piece_presence(frame_index)
            exact, unknown, malformed = repetition_state(frame_index)
            leading_padding = ~populated & ~seen_populated_frame & unknown
            valid &= ~malformed & np.where(populated, exact, leading_padding)
            seen_populated_frame |= populated
            actual_frames += populated

        if game_ply_indices is not None and history_positions > 0:
            plies = torch.as_tensor(game_ply_indices).reshape(-1).cpu().numpy()
            if int(plies.size) != count:
                raise ValueError("Game-ply metadata does not match packed history rows.")
            known_ply = plies >= 0
            expected_frames = np.clip(plies, 0, history_positions)
            valid &= ~known_ply | (actual_frames == expected_frames)

        current_frame = history_positions
        current_exact, _current_unknown, current_malformed = repetition_state(current_frame)
        current_populated = frame_piece_presence(current_frame)
        valid &= ~current_malformed & current_exact & current_populated
        return torch.from_numpy(valid)

    @staticmethod
    def _select_replay_rows(value, indices, row_count):
        if value is None:
            return None
        if torch.is_tensor(value):
            if value.ndim > 0 and int(value.shape[0]) == int(row_count):
                device_indices = indices.to(device=value.device)
                return value.index_select(0, device_indices)
            return value
        if isinstance(value, np.ndarray) and value.ndim > 0 and int(value.shape[0]) == int(row_count):
            return value[indices.cpu().numpy()]
        if isinstance(value, (list, tuple)) and len(value) == int(row_count):
            selected = [value[int(index)] for index in indices.tolist()]
            return tuple(selected) if isinstance(value, tuple) else selected
        return value

    def _compact_active_rows(self, keep_mask):
        keep_mask = torch.as_tensor(keep_mask, dtype=torch.bool, device="cpu").reshape(-1)
        if int(keep_mask.numel()) != int(self.size):
            raise ValueError("Replay history mask does not match active replay size.")
        rejected = int((~keep_mask).sum().item())
        if rejected <= 0:
            return 0

        # A full ring's logical order starts at ``position``. Rotate rows in
        # bounded chunks before stable compaction so sampling and future FIFO
        # overwrites keep the same chronological semantics.
        if self.size == self.max_size and self.position:
            shift = int(self.position) % int(self.size)
            keep_mask = torch.cat((keep_mask[shift:], keep_mask[:shift]))
            self._rotate_active_rows_left(shift)
            if self.store_hard_positions:
                self._fens = self._fens[shift:] + self._fens[:shift]
                self._history_fens = self._history_fens[shift:] + self._history_fens[:shift]
            self.position = 0

        keep_indices = torch.nonzero(keep_mask, as_tuple=False).reshape(-1)
        keep_size = int(keep_indices.numel())
        for field in _REPLAY_TENSOR_FIELDS:
            tensor = getattr(self, field)
            if not torch.is_tensor(tensor):
                continue
            for destination_start in range(0, keep_size, 2048):
                destination_end = min(keep_size, destination_start + 2048)
                source_indices = keep_indices[destination_start:destination_end]
                chunk = tensor.index_select(0, source_indices)
                tensor[destination_start:destination_end].copy_(chunk)

        if self.store_hard_positions:
            kept_fens = [self._fens[int(index)] for index in keep_indices.tolist()]
            kept_history = [self._history_fens[int(index)] for index in keep_indices.tolist()]
            self._fens[:keep_size] = kept_fens
            self._history_fens[:keep_size] = kept_history
            for index in range(keep_size, self.max_size):
                self._fens[index] = None
                self._history_fens[index] = ()

        self.size = keep_size
        self.position = keep_size if keep_size < self.max_size else 0
        self._scratch = {}
        self.history_integrity_dropped_positions += rejected
        return rejected

    @staticmethod
    def _reverse_tensor_rows(tensor, start, stop, *, chunk_size=2048):
        left = int(start)
        right = int(stop)
        while left < right:
            count = min(int(chunk_size), (right - left) // 2)
            if count <= 0:
                break
            left_end = left + count
            right_start = right - count
            left_rows = tensor[left:left_end].clone()
            right_rows = torch.flip(tensor[right_start:right], dims=(0,))
            tensor[left:left_end].copy_(right_rows)
            tensor[right_start:right].copy_(torch.flip(left_rows, dims=(0,)))
            left = left_end
            right = right_start

    def _rotate_active_rows_left(self, shift):
        size = int(self.size)
        shift = int(shift) % size if size else 0
        if size <= 1 or shift == 0:
            return
        for field in _REPLAY_TENSOR_FIELDS:
            tensor = getattr(self, field)
            if not torch.is_tensor(tensor):
                continue
            self._reverse_tensor_rows(tensor, 0, shift)
            self._reverse_tensor_rows(tensor, shift, size)
            self._reverse_tensor_rows(tensor, 0, size)

    def _prune_invalid_history_rows(self):
        if self.size <= 0 or self._boards is None:
            return 0
        packed_shape = (
            self._board_shape
            if self._board_storage_format == _COMPACT_BOARD_STORAGE_PACKED_V1
            else None
        )
        keep_parts = []
        for start in range(0, int(self.size), 2048):
            stop = min(int(self.size), start + 2048)
            keep_parts.append(self.history_integrity_keep_mask(
                self._boards[start:stop],
                packed_board_shape=packed_shape,
                game_ply_indices=self._game_ply_indices[start:stop],
            ))
        keep_mask = torch.cat(keep_parts) if keep_parts else torch.empty(0, dtype=torch.bool)
        return self._compact_active_rows(keep_mask)

    def set_current_iteration(self, iteration):
        try:
            self.current_iteration = max(0, int(iteration))
        except Exception:
            self.current_iteration = 0

    def set_actor_version(self, version):
        """Set the actor model version stamped on newly collected positions."""
        try:
            value = int(version)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("Actor version must be an int32 value or -1.") from exc
        if isinstance(version, bool) or value != version or not -1 <= value <= _MAX_SEARCH_COUNT:
            raise ValueError("Actor version must be an int32 value or -1.")
        self.current_actor_version = value

    def checkpoint_state(self):
        """Return a tensor-only snapshot suitable for an RL replay sidecar.

        Storage tensors are deliberately not cloned: checkpointing a large
        replay must not transiently double host RAM. ``torch.save`` consumes
        this mapping synchronously before training mutates the buffer again.
        """
        return {
            "format_version": _REPLAY_STATE_VERSION,
            "max_size": int(self.max_size),
            "max_policy_targets": int(self.max_policy_targets),
            "use_fp16": bool(self.use_fp16),
            "compact_boards": bool(self.compact_boards),
            "compact_board_codec": self.compact_board_codec,
            "board_shape": (
                tuple(self._board_shape) if self._board_shape is not None else None
            ),
            "board_storage_format": self._board_storage_format or _DENSE_BOARD_STORAGE,
            "store_hard_positions": bool(self.store_hard_positions),
            "size": int(self.size),
            "position": int(self.position),
            "current_iteration": int(self.current_iteration),
            "current_actor_version": int(self.current_actor_version),
            "total_overwritten_positions": int(self.total_overwritten_positions),
            "total_resize_dropped_positions": int(self.total_resize_dropped_positions),
            "history_integrity_dropped_positions": int(
                self.history_integrity_dropped_positions
            ),
            "storage": {
                field: getattr(self, field)
                for field in _REPLAY_TENSOR_FIELDS
                if getattr(self, field) is not None
            },
            "fens": list(self._fens) if self.store_hard_positions else [],
            "history_fens": (
                [tuple(items or ()) for items in self._history_fens]
                if self.store_hard_positions
                else []
            ),
        }

    def load_checkpoint_state(self, state):
        """Restore an exact ring-buffer snapshot created by ``checkpoint_state``."""
        if not isinstance(state, dict):
            raise TypeError("Replay checkpoint state must be a mapping.")
        version = int(state.get("format_version", 0) or 0)
        if not 1 <= version <= _REPLAY_STATE_VERSION:
            raise ValueError(
                f"Unsupported replay checkpoint version {version}; "
                f"expected 1 through {_REPLAY_STATE_VERSION}."
            )

        storage = state.get("storage")
        if not isinstance(storage, dict):
            raise ValueError("Replay checkpoint is missing tensor storage.")
        boards = storage.get("_boards")
        stored_max_size = max(1, int(state.get("max_size", 1) or 1))
        size = max(0, min(int(state.get("size", 0) or 0), stored_max_size))
        if size > 0 and not torch.is_tensor(boards):
            raise ValueError("Non-empty replay checkpoint is missing board storage.")
        compact_boards = bool(state.get("compact_boards", self.compact_boards))
        compact_board_codec = str(
            state.get("compact_board_codec", self.compact_board_codec)
            or _COMPACT_BOARD_CODEC_V1
        )
        board_storage_format = (
            str(state.get("board_storage_format", _DENSE_BOARD_STORAGE))
            if version >= 8
            else _DENSE_BOARD_STORAGE
        )
        saved_board_shape = state.get("board_shape") if version >= 8 else None
        self.compact_boards = compact_boards
        self.compact_board_codec = compact_board_codec
        if torch.is_tensor(boards):
            if boards.ndim < 2 or int(boards.shape[0]) != stored_max_size:
                raise ValueError(
                    "Replay board storage capacity does not match checkpoint metadata."
                )
            if board_storage_format == _COMPACT_BOARD_STORAGE_PACKED_V1:
                if not compact_boards or boards.ndim != 2 or saved_board_shape is None:
                    raise ValueError("Packed replay checkpoint has invalid board metadata.")
                board_shape = tuple(int(dim) for dim in saved_board_shape)
                try:
                    self._configure_compact_board_layout(board_shape)
                except ValueError as exc:
                    if compact_board_codec == _COMPACT_BOARD_CODEC_V2:
                        raise ValueError(
                            "Replay checkpoint uses the previous planes_history_v2 input "
                            "layout (including the old 128-plane H8 profile). Current v10 "
                            "requires 32 current planes plus 13 planes per history position; "
                            "start a fresh v10 replay buffer."
                        ) from exc
                    raise
                if int(boards.shape[1]) != self._packed_board_width:
                    raise ValueError("Packed replay board storage has an invalid row width.")
                self._board_storage_format = _COMPACT_BOARD_STORAGE_PACKED_V1
            else:
                if board_storage_format != _DENSE_BOARD_STORAGE:
                    raise ValueError(
                        f"Unsupported replay board storage format {board_storage_format!r}."
                    )
                board_shape = tuple(int(dim) for dim in boards.shape[1:])
                if saved_board_shape is not None and tuple(saved_board_shape) != board_shape:
                    raise ValueError("Dense replay board shape does not match checkpoint metadata.")
                if compact_boards:
                    try:
                        self._configure_compact_board_layout(board_shape)
                    except ValueError as exc:
                        if compact_board_codec == _COMPACT_BOARD_CODEC_V2:
                            raise ValueError(
                                "Replay checkpoint uses the previous planes_history_v2 input "
                                "layout (including the old 128-plane H8 profile). Current v10 "
                                "requires 32 current planes plus 13 planes per history position; "
                                "start a fresh v10 replay buffer."
                            ) from exc
                        raise
                self._board_shape = board_shape
                self._board_storage_format = _DENSE_BOARD_STORAGE
        else:
            self._board_shape = (
                tuple(int(dim) for dim in saved_board_shape)
                if saved_board_shape is not None
                else None
            )
            self._board_storage_format = board_storage_format

        if torch.is_tensor(boards):
            legacy_optional = {
                "_regret_targets", "_archive_ids", "_policy_target_iterations",
                "_last_reanalysis_iterations", "_reanalysis_counts",
            }
            provenance_fields = {
                "_search_budget_assigned",
                "_search_simulations_effective",
                "_search_simulations_fresh",
                "_search_visits_inherited_credit",
            }
            reply_fields = {"_reply_action_indices", "_reply_targets"}
            actor_provenance_fields = {
                "_actor_top_indices", "_actor_top_probs",
                "_actor_versions", "_target_versions",
            }
            for field in _REPLAY_TENSOR_FIELDS:
                tensor = storage.get(field)
                if version < 6 and field == "_policy_gaps" and not torch.is_tensor(tensor):
                    setattr(
                        self,
                        field,
                        torch.full((stored_max_size,), float("nan"), dtype=torch.float32),
                    )
                    continue
                if version < 6 and field == "_training_exposures" and not torch.is_tensor(tensor):
                    setattr(
                        self,
                        field,
                        torch.zeros((stored_max_size,), dtype=torch.int32),
                    )
                    continue
                if version < 6 and field in reply_fields and not torch.is_tensor(tensor):
                    setattr(
                        self,
                        field,
                        torch.full((stored_max_size,), -1, dtype=torch.int16),
                    )
                    continue
                if version < 7 and field == "_policy_target_proven" and not torch.is_tensor(tensor):
                    setattr(
                        self,
                        field,
                        torch.zeros((stored_max_size,), dtype=torch.bool),
                    )
                    continue
                if version < 13 and field in actor_provenance_fields and not torch.is_tensor(tensor):
                    if field == "_actor_top_indices":
                        default = torch.full((stored_max_size,), -1, dtype=torch.int16)
                    elif field == "_actor_top_probs":
                        default = torch.full((stored_max_size,), float("nan"), dtype=torch.float16)
                    else:
                        default = torch.full((stored_max_size,), -1, dtype=torch.int32)
                    setattr(self, field, default)
                    continue
                if version < 6 and field in provenance_fields and not torch.is_tensor(tensor):
                    setattr(
                        self,
                        field,
                        torch.full(
                            (stored_max_size,),
                            _UNKNOWN_SEARCH_COUNT,
                            dtype=torch.int32,
                        ),
                    )
                    continue
                if version == 1 and field in legacy_optional and not torch.is_tensor(tensor):
                    setattr(self, field, None)
                    continue
                if not torch.is_tensor(tensor):
                    raise ValueError(f"Replay checkpoint is missing tensor {field!r}.")
                if int(tensor.shape[0]) != stored_max_size:
                    raise ValueError(
                        f"Replay tensor {field!r} has capacity {tensor.shape[0]}, "
                        f"expected {stored_max_size}."
                    )
                setattr(self, field, tensor.cpu())
            if version < 9:
                # Old exploration means cannot be reconstructed as policy
                # expectations without per-edge N/Q. Keep proofs and all
                # non-Q labels, and let reanalysis refill missing values.
                self._root_q_targets = self._root_q_targets.masked_fill(
                    ~self._policy_target_proven.reshape_as(self._root_q_targets),
                    float('nan'),
                )
            if version < 12:
                # Invalidate only the old mixed-perspective regret and its
                # archive links. Real outcomes, policy and search Q remain valid.
                self._regret_targets = torch.full((stored_max_size,), float("nan"), dtype=torch.float32)
                self._archive_ids = torch.full((stored_max_size,), -1, dtype=torch.int64)
            if version == 1:
                self._policy_target_iterations = self._insertion_iterations.clone()
                self._last_reanalysis_iterations = torch.zeros((stored_max_size,), dtype=torch.int32)
                self._reanalysis_counts = torch.zeros((stored_max_size,), dtype=torch.uint8)
        else:
            for field in _REPLAY_TENSOR_FIELDS:
                setattr(self, field, None)

        self.max_size = stored_max_size
        self.max_policy_targets = max(
            1,
            int(state.get("max_policy_targets", self.max_policy_targets) or 1),
        )
        self.use_fp16 = bool(state.get("use_fp16", self.use_fp16))
        self.compact_boards = compact_boards
        self.compact_board_codec = compact_board_codec
        self.size = size
        if torch.is_tensor(boards):
            policy_count = int(self._policy_lengths[:size].max()) if size else 0
            legal_count = int(self._legal_lengths[:size].max()) if size else 0
            if (
                policy_count > min(self._policy_indices.shape[1], self._policy_values.shape[1], self.max_policy_targets)
                or legal_count > min(self._legal_indices.shape[1], MAX_LEGAL_MOVES)
            ):
                raise ValueError("Replay move counts exceed stored policy or legal support.")
            self._resize_sparse_storage(
                self._sparse_storage_width(policy_count, self.max_policy_targets),
                self._sparse_storage_width(legal_count, MAX_LEGAL_MOVES),
            )
        self.position = int(state.get("position", 0) or 0) % self.max_size
        self.current_iteration = max(0, int(state.get("current_iteration", 0) or 0))
        self.set_actor_version(state.get("current_actor_version", -1))
        self.total_overwritten_positions = max(
            0, int(state.get("total_overwritten_positions", 0) or 0)
        )
        self.total_resize_dropped_positions = max(
            0, int(state.get("total_resize_dropped_positions", 0) or 0)
        )
        self.history_integrity_dropped_positions = max(
            0, int(state.get("history_integrity_dropped_positions", 0) or 0)
        )

        if self.store_hard_positions:
            saved_fens = list(state.get("fens") or [])
            saved_history = list(state.get("history_fens") or [])
            self._fens = (saved_fens + [None] * self.max_size)[:self.max_size]
            self._history_fens = [
                tuple(items or ())
                for items in (saved_history + [()] * self.max_size)[:self.max_size]
            ]
        else:
            self._fens = []
            self._history_fens = []
        self._scratch = {}
        dropped_before_prune = int(self.history_integrity_dropped_positions)
        self._prune_invalid_history_rows()
        if version < 11 and self.compact_board_codec == _COMPACT_BOARD_CODEC_V2 and self.size:
            self._mask_legacy_promotion_replies()
        self.history_integrity_dropped_on_load = max(
            0,
            int(self.history_integrity_dropped_positions) - dropped_before_prune,
        )
        self.last_sample_age_stats = {}
        self.last_sample_ages = np.empty(0, dtype=np.float32)
        self.last_sample_selection_stats = {}
        return self.size

    def _mask_legacy_promotion_replies(self):
        """Old V10 cached move lookup collapsed underpromotions onto queens.

        Either ply can be ambiguous. Check the pawn planes in the original
        position, before the first move. Retain all other supervision.
        """
        from src.game import backend as chess
        from src.models.data.se_cnn_v9.policy import index_to_move

        origins = np.full(ACTION_SIZE, -1, dtype=np.int16)
        for action in range(ACTION_SIZE):
            move = index_to_move(action)
            origin = chess.move_origin_index(move)
            destination = chess.move_destination_index(move)
            if origin // 8 == 6 and destination // 8 == 7 and abs(destination % 8 - origin % 8) <= 1:
                origins[action] = origin
        current = history_positions_from_input_planes(self._board_shape[0]) * PLANES_PER_POSITION
        actions = self._reply_action_indices[:self.size].numpy()
        replies = self._reply_targets[:self.size].numpy()
        valid = (actions >= 0) & (actions < ACTION_SIZE) & (replies >= 0) & (replies < ACTION_SIZE)
        for indices, opponent in ((actions, False), (replies, True)):
            rows = np.flatnonzero(valid)
            squares = origins[indices[rows]]
            for offset in np.flatnonzero(squares >= 0):
                row = int(rows[offset])
                # Reply indices are in the next player's rotated POV.
                square = int(squares[offset]) ^ (63 if opponent else 0)
                if self._stored_board_value(row, current + (6 if opponent else 0), square // 8, square % 8):
                    self._reply_targets[row] = -1
                    valid[row] = False

    def relabel_iteration_source(self, iteration, source_code):
        """Relabel active rows inserted by one self-play iteration."""
        if self.size <= 0 or self._source_codes is None or self._insertion_iterations is None:
            return 0
        active_size = min(int(self.size), int(self.max_size))
        iteration = int(iteration)
        mask = self._insertion_iterations[:active_size] == iteration
        changed = int(mask.sum().item())
        if changed > 0:
            self._source_codes[:active_size][mask] = int(source_code)
        return changed

    def clear(self):
        """Drop logical contents while retaining the allocated tensor storage."""
        self.size = 0
        self.position = 0
        self.last_sample_age_stats = {}
        self.last_sample_ages = np.empty(0, dtype=np.float32)
        self.last_sample_selection_stats = {}
        if self._fens:
            self._fens[:] = [None] * len(self._fens)
        if self._history_fens:
            self._history_fens[:] = [None] * len(self._history_fens)

    def _get_scratch_batch(self, batch_size, max_len, max_legal_len):
        key = int(batch_size)
        scratch = self._scratch.get(key)
        if scratch is not None:
            return scratch

        # Keep one maximum-width scratch per active batch size. Policy/legal
        # lengths vary between samples, but do not require new board batches.
        self._scratch.clear()

        board_shape = tuple(self._board_shape or self._boards.shape[1:])
        board_dtype = torch.float16 if self.use_fp16 else torch.float32
        probs_dtype = self._policy_values.dtype

        scratch = {
            "boards": torch.empty((batch_size, *board_shape), dtype=board_dtype),
            "values": torch.empty((batch_size, 1), dtype=board_dtype),
            "policy_indices": torch.full(
                (batch_size, self.max_policy_targets), -1, dtype=torch.int16
            ),
            "policy_values": torch.zeros(
                (batch_size, self.max_policy_targets), dtype=probs_dtype
            ),
            "policy_mask": torch.zeros(
                (batch_size, self.max_policy_targets), dtype=torch.bool
            ),
            "legal_indices": torch.full(
                (batch_size, MAX_LEGAL_MOVES), -1, dtype=torch.int16
            ),
            "legal_mask": torch.zeros((batch_size, MAX_LEGAL_MOVES), dtype=torch.bool),
            "policy_sample_weights": torch.ones((batch_size,), dtype=torch.float32),
            "value_sample_weights": torch.ones((batch_size,), dtype=torch.float32),
            "moves_left": torch.zeros((batch_size, 1), dtype=torch.float32),
            "root_q_targets": torch.full((batch_size, 1), float("nan"), dtype=torch.float32),
            "search_changed_top": torch.zeros((batch_size,), dtype=torch.bool),
            "search_q_deltas": torch.full((batch_size,), float("nan"), dtype=torch.float32),
            "best_q_targets": torch.full((batch_size, 1), float("nan"), dtype=torch.float32),
            "played_q_targets": torch.full((batch_size, 1), float("nan"), dtype=torch.float32),
            "orig_q_targets": torch.full((batch_size, 1), float("nan"), dtype=torch.float32),
            "policy_kld_targets": torch.full((batch_size,), float("nan"), dtype=torch.float32),
            "search_visits": torch.zeros((batch_size,), dtype=torch.int32),
            "search_budget_assigned": torch.full(
                (batch_size,), _UNKNOWN_SEARCH_COUNT, dtype=torch.int32
            ),
            "search_simulations_effective": torch.full(
                (batch_size,), _UNKNOWN_SEARCH_COUNT, dtype=torch.int32
            ),
            "search_simulations_fresh": torch.full(
                (batch_size,), _UNKNOWN_SEARCH_COUNT, dtype=torch.int32
            ),
            "search_visits_inherited_credit": torch.full(
                (batch_size,), _UNKNOWN_SEARCH_COUNT, dtype=torch.int32
            ),
            "reply_action_indices": torch.full(
                (batch_size,), -1, dtype=torch.int16
            ),
            "reply_targets": torch.full((batch_size,), -1, dtype=torch.int16),
            "policy_target_proven": torch.zeros((batch_size,), dtype=torch.bool),
            "game_ply_indices": torch.full((batch_size,), -1, dtype=torch.int16),
            "actor_top_indices": torch.full((batch_size,), -1, dtype=torch.int16),
            "actor_top_probs": torch.full((batch_size,), float("nan"), dtype=torch.float16),
            "actor_versions": torch.full((batch_size,), -1, dtype=torch.int32),
            "target_versions": torch.full((batch_size,), -1, dtype=torch.int32),
            "arange": torch.arange(self.max_policy_targets, dtype=torch.int16),
            "legal_arange": torch.arange(MAX_LEGAL_MOVES, dtype=torch.int16),
        }
        if self._board_storage_format == _COMPACT_BOARD_STORAGE_PACKED_V1:
            scratch["packed_boards"] = torch.empty(
                (batch_size, self._packed_board_width), dtype=torch.uint8
            )
        self._scratch[key] = scratch
        return scratch

    def _normalize_position(self, position):
        if len(position) < 4:
            raise ValueError("Replay position must contain board, policy indices, policy values, and value target.")
        board, policy_indices, policy_values, value = position[:4]
        importance = float(position[4]) if len(position) > 4 else 0.0
        policy_weight = float(position[5]) if len(position) > 5 else 1.0
        value_weight = float(position[6]) if len(position) > 6 else 1.0
        source_code = int(position[7]) if len(position) > 7 else REPLAY_SOURCE_UNKNOWN
        moves_left = float(position[8]) if len(position) > 8 else -1.0
        legal_indices = position[9] if len(position) > 9 and position[9] is not None else policy_indices
        fen = str(position[10]) if len(position) > 10 and position[10] else None
        root_q = float(position[11]) if len(position) > 11 and position[11] is not None else float("nan")
        history_fens = tuple(position[12] or ()) if len(position) > 12 else ()
        search_changed_top = bool(position[13]) if len(position) > 13 else False
        search_q_delta = float(position[14]) if len(position) > 14 and position[14] is not None else float("nan")
        best_q = float(position[15]) if len(position) > 15 and position[15] is not None else float("nan")
        played_q = float(position[16]) if len(position) > 16 and position[16] is not None else float("nan")
        orig_q = float(position[17]) if len(position) > 17 and position[17] is not None else float("nan")
        policy_kld = float(position[18]) if len(position) > 18 and position[18] is not None else float("nan")
        search_visits = int(position[19]) if len(position) > 19 and position[19] is not None else 0
        game_id = int(position[20]) if len(position) > 20 and position[20] is not None else -1
        game_ply_index = int(position[21]) if len(position) > 21 and position[21] is not None else -1
        regret_target = float(position[22]) if len(position) > 22 and position[22] is not None else float("nan")
        archive_id = int(position[23]) if len(position) > 23 and position[23] is not None else -1
        search_budget_assigned = _search_count_or_unknown(position[24]) if len(position) > 24 else _UNKNOWN_SEARCH_COUNT
        search_simulations_effective = _search_count_or_unknown(position[25]) if len(position) > 25 else _UNKNOWN_SEARCH_COUNT
        search_simulations_fresh = _search_count_or_unknown(position[26]) if len(position) > 26 else _UNKNOWN_SEARCH_COUNT
        search_visits_inherited_credit = _search_count_or_unknown(position[27]) if len(position) > 27 else _UNKNOWN_SEARCH_COUNT
        reply_action_index = int(position[28]) if len(position) > 28 and position[28] is not None else -1
        reply_target = int(position[29]) if len(position) > 29 and position[29] is not None else -1
        policy_target_proven = bool(position[30]) if len(position) > 30 else False
        actor_top_index = int(position[31]) if len(position) > 31 and position[31] is not None else -1
        actor_top_prob = float(position[32]) if len(position) > 32 and position[32] is not None else float("nan")
        if actor_top_index < 0 or actor_top_index >= ACTION_SIZE:
            actor_top_index = -1
            actor_top_prob = float("nan")
        elif math.isinf(actor_top_prob) or (math.isfinite(actor_top_prob) and not 0.0 <= actor_top_prob <= 1.0):
            raise ValueError("Actor top-move probability must be in [0, 1] or NaN.")
        if policy_target_proven:
            policy_weight = 1.0
        if self.use_fp16:
            board = board.half().contiguous()
            policy_values = policy_values.half().contiguous()
            value = value.half().contiguous()
        else:
            board = board.contiguous()
            policy_values = policy_values.contiguous()
            value = value.contiguous()

        policy_indices = policy_indices.to(dtype=torch.int16).contiguous()
        if not torch.is_tensor(legal_indices):
            legal_indices = torch.as_tensor(legal_indices)
        legal_indices = legal_indices.to(dtype=torch.int16).contiguous()
        value = value.reshape(1).contiguous()
        return (
            board, policy_indices, policy_values, value, importance, policy_weight,
            value_weight, source_code, moves_left, legal_indices, fen, root_q, history_fens,
            search_changed_top, search_q_delta,
            best_q, played_q, orig_q, policy_kld, search_visits,
            game_id, game_ply_index,
            regret_target, archive_id,
            search_budget_assigned, search_simulations_effective,
            search_simulations_fresh, search_visits_inherited_credit,
            reply_action_index, reply_target, policy_target_proven,
            actor_top_index, actor_top_prob,
        )

    def _store_at_slot(self, slot, position):
        (
            board,
            policy_indices,
            policy_values,
            value,
            importance,
            policy_weight,
            value_weight,
            source_code,
            moves_left,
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
            search_visits,
            game_id,
            game_ply_index,
            regret_target,
            archive_id,
            search_budget_assigned,
            search_simulations_effective,
            search_simulations_fresh,
            search_visits_inherited_credit,
            reply_action_index,
            reply_target,
            policy_target_proven,
            actor_top_index,
            actor_top_prob,
        ) = self._normalize_position(position)

        count = int(policy_indices.numel())
        if count > self.max_policy_targets:
            count = self.max_policy_targets
            policy_indices = policy_indices[:count]
            policy_values = policy_values[:count]
        legal_count = min(int(legal_indices.numel()), MAX_LEGAL_MOVES)
        self._ensure_sparse_storage_width(count, legal_count)

        self._copy_boards_to_storage(
            self._boards[slot:slot + 1],
            board.unsqueeze(0),
        )
        self._values[slot].copy_(value.to(dtype=self._values.dtype))
        self._policy_indices[slot].fill_(-1)
        self._policy_values[slot].zero_()
        if count > 0:
            self._policy_indices[slot, :count].copy_(policy_indices)
            self._policy_values[slot, :count].copy_(policy_values.to(dtype=self._policy_values.dtype))
        self._policy_lengths[slot] = count
        self._legal_indices[slot].fill_(-1)
        if legal_count > 0:
            self._legal_indices[slot, :legal_count].copy_(legal_indices[:legal_count])
        self._legal_lengths[slot] = legal_count
        self._importance[slot] = float(importance)
        self._policy_sample_weights[slot] = float(policy_weight)
        self._value_sample_weights[slot] = float(value_weight)
        self._moves_left[slot] = float(moves_left)
        self._insertion_iterations[slot] = int(self.current_iteration)
        self._source_codes[slot] = int(source_code)
        self._root_q_targets[slot] = float(root_q)
        self._search_changed_top[slot] = bool(search_changed_top)
        self._search_q_deltas[slot] = float(search_q_delta)
        self._best_q_targets[slot] = float(best_q)
        self._played_q_targets[slot] = float(played_q)
        self._orig_q_targets[slot] = float(orig_q)
        self._policy_kld_targets[slot] = float(policy_kld)
        self._search_visits[slot] = max(0, int(search_visits))
        self._game_ids[slot] = int(game_id)
        self._game_ply_indices[slot] = int(game_ply_index)
        self._regret_targets[slot] = float(regret_target)
        self._archive_ids[slot] = int(archive_id)
        self._search_budget_assigned[slot] = int(search_budget_assigned)
        self._search_simulations_effective[slot] = int(search_simulations_effective)
        self._search_simulations_fresh[slot] = int(search_simulations_fresh)
        self._search_visits_inherited_credit[slot] = int(search_visits_inherited_credit)
        self._reply_action_indices[slot] = int(reply_action_index)
        self._reply_targets[slot] = int(reply_target)
        self._policy_target_proven[slot] = bool(policy_target_proven)
        self._actor_top_indices[slot] = int(actor_top_index)
        self._actor_top_probs[slot] = float(actor_top_prob)
        self._actor_versions[slot] = int(self.current_actor_version)
        self._target_versions[slot] = int(self.current_actor_version)
        self._policy_target_iterations[slot] = int(self.current_iteration)
        self._last_reanalysis_iterations[slot] = 0
        self._reanalysis_counts[slot] = 0
        self._policy_gaps[slot] = float("nan")
        self._training_exposures[slot] = 0
        if self.store_hard_positions:
            self._fens[slot] = fen
            self._history_fens[slot] = tuple(history_fens)

    def _build_batch_from_indices(self, indices):
        idx = torch.as_tensor(indices, dtype=torch.long)
        batch_size = int(idx.numel())
        lengths = self._policy_lengths[idx].to(dtype=torch.int16)
        legal_lengths = self._legal_lengths[idx].to(dtype=torch.int16)
        max_len = int(lengths.max().item()) if batch_size > 0 else 0
        max_legal_len = int(legal_lengths.max().item()) if batch_size > 0 else 0

        scratch = self._get_scratch_batch(batch_size, max_len, max_legal_len)
        boards = scratch["boards"]
        values = scratch["values"]
        policy_sample_weights = scratch["policy_sample_weights"]
        value_sample_weights = scratch["value_sample_weights"]
        moves_left = scratch["moves_left"]
        root_q_targets = scratch["root_q_targets"]
        search_changed_top = scratch["search_changed_top"]
        search_q_deltas = scratch["search_q_deltas"]
        best_q_targets = scratch["best_q_targets"]
        played_q_targets = scratch["played_q_targets"]
        orig_q_targets = scratch["orig_q_targets"]
        policy_kld_targets = scratch["policy_kld_targets"]
        search_visits = scratch["search_visits"]
        search_budget_assigned = scratch["search_budget_assigned"]
        search_simulations_effective = scratch["search_simulations_effective"]
        search_simulations_fresh = scratch["search_simulations_fresh"]
        search_visits_inherited_credit = scratch["search_visits_inherited_credit"]
        reply_action_indices = scratch["reply_action_indices"]
        reply_targets = scratch["reply_targets"]
        policy_target_proven = scratch["policy_target_proven"]
        game_ply_indices = scratch["game_ply_indices"]
        actor_top_indices = scratch["actor_top_indices"]
        actor_top_probs = scratch["actor_top_probs"]
        actor_versions = scratch["actor_versions"]
        target_versions = scratch["target_versions"]
        self._decode_boards_from_storage(
            boards,
            self._boards,
            indices=idx,
            packed_destination=scratch.get("packed_boards"),
        )

        def gather_into(destination, source):
            # Write each selected field into its reusable batch buffer instead
            # of allocating an indexed tensor and copying it immediately.
            torch.index_select(source, 0, idx, out=destination)

        gather_into(values, self._values)
        gather_into(policy_sample_weights, self._policy_sample_weights)
        gather_into(value_sample_weights, self._value_sample_weights)
        gather_into(moves_left, self._moves_left)
        gather_into(root_q_targets, self._root_q_targets)
        gather_into(search_changed_top, self._search_changed_top)
        gather_into(search_q_deltas, self._search_q_deltas)
        gather_into(best_q_targets, self._best_q_targets)
        gather_into(played_q_targets, self._played_q_targets)
        gather_into(orig_q_targets, self._orig_q_targets)
        gather_into(policy_kld_targets, self._policy_kld_targets)
        gather_into(search_visits, self._search_visits)
        gather_into(search_budget_assigned, self._search_budget_assigned)
        gather_into(search_simulations_effective, self._search_simulations_effective)
        gather_into(search_simulations_fresh, self._search_simulations_fresh)
        gather_into(search_visits_inherited_credit, self._search_visits_inherited_credit)
        gather_into(reply_action_indices, self._reply_action_indices)
        gather_into(reply_targets, self._reply_targets)
        gather_into(policy_target_proven, self._policy_target_proven)
        gather_into(game_ply_indices, self._game_ply_indices)
        gather_into(actor_top_indices, self._actor_top_indices)
        gather_into(actor_top_probs, self._actor_top_probs)
        gather_into(actor_versions, self._actor_versions)
        gather_into(target_versions, self._target_versions)

        if max_len <= 0:
            policy_indices = scratch["policy_indices"][:, :0]
            policy_values = scratch["policy_values"][:, :0]
            policy_mask = scratch["policy_mask"][:, :0]
            legal_indices = scratch["legal_indices"][:, :max_legal_len]
            legal_mask = scratch["legal_mask"][:, :max_legal_len]
            if max_legal_len > 0:
                gather_into(legal_indices, self._legal_indices[:self.size, :max_legal_len])
                legal_mask.copy_(
                    scratch["legal_arange"][:max_legal_len].unsqueeze(0)
                    < legal_lengths.unsqueeze(1)
                )
            return (
                boards, policy_indices, policy_values, policy_mask, values,
                policy_sample_weights, value_sample_weights, moves_left,
                legal_indices, legal_mask, root_q_targets, search_changed_top,
                search_q_deltas, best_q_targets, played_q_targets,
                orig_q_targets, policy_kld_targets, search_visits,
                search_budget_assigned, search_simulations_effective,
                search_simulations_fresh, search_visits_inherited_credit,
                reply_action_indices, reply_targets,
                policy_target_proven,
                game_ply_indices,
                actor_top_indices, actor_top_probs, actor_versions, target_versions,
            )

        policy_indices = scratch["policy_indices"][:, :max_len]
        policy_values = scratch["policy_values"][:, :max_len]
        policy_mask = scratch["policy_mask"][:, :max_len]
        legal_indices = scratch["legal_indices"][:, :max_legal_len]
        legal_mask = scratch["legal_mask"][:, :max_legal_len]

        gather_into(policy_indices, self._policy_indices[:self.size, :max_len])
        gather_into(policy_values, self._policy_values[:self.size, :max_len])
        policy_mask.copy_(
            scratch["arange"][:max_len].unsqueeze(0) < lengths.unsqueeze(1)
        )
        if max_legal_len > 0:
            gather_into(legal_indices, self._legal_indices[:self.size, :max_legal_len])
            legal_mask.copy_(
                scratch["legal_arange"][:max_legal_len].unsqueeze(0)
                < legal_lengths.unsqueeze(1)
            )
        return (
            boards, policy_indices, policy_values, policy_mask, values,
            policy_sample_weights, value_sample_weights, moves_left,
            legal_indices, legal_mask, root_q_targets, search_changed_top,
            search_q_deltas, best_q_targets, played_q_targets, orig_q_targets,
            policy_kld_targets, search_visits, search_budget_assigned,
            search_simulations_effective, search_simulations_fresh,
            search_visits_inherited_credit,
            reply_action_indices, reply_targets,
            policy_target_proven,
            game_ply_indices,
            actor_top_indices, actor_top_probs, actor_versions, target_versions,
        )

    def add(self, position):
        board = position[0]
        self._ensure_storage_initialized(board)
        game_ply_index = position[21] if len(position) > 21 else None
        keep_mask = self.history_integrity_keep_mask(
            board,
            game_ply_indices=[game_ply_index] if game_ply_index is not None else None,
        )
        if not bool(keep_mask.reshape(-1)[0].item()):
            self.history_integrity_dropped_positions += 1
            return False
        if self.size >= self.max_size:
            self.total_overwritten_positions += 1
        self._store_at_slot(self.position, position)
        self.position = (self.position + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
        return True

    def add_packed_batch(
        self,
        boards,
        policy_indices,
        policy_values,
        policy_lengths,
        values,
        importance_scores=None,
        policy_weights=None,
        value_weights=None,
        moves_left=None,
        legal_indices=None,
        legal_lengths=None,
        source_codes=None,
        fens=None,
        root_q_targets=None,
        history_fens=None,
        search_changed_top=None,
        search_q_deltas=None,
        best_q_targets=None,
        played_q_targets=None,
        orig_q_targets=None,
        policy_kld_targets=None,
        search_visits=None,
        game_ids=None,
        game_ply_indices=None,
        regret_targets=None,
        archive_ids=None,
        search_budget_assigned=None,
        search_simulations_effective=None,
        search_simulations_fresh=None,
        search_visits_inherited_credit=None,
        reply_action_indices=None,
        reply_targets=None,
        policy_gaps=None,
        training_exposures=None,
        policy_target_proven=None,
        packed_board_shape=None,
        actor_top_indices=None,
        actor_top_probs=None,
        actor_versions=None,
        target_versions=None,
        _history_integrity_checked=False,
    ):
        if boards is None or int(boards.shape[0]) <= 0:
            return 0

        if packed_board_shape is None:
            self._ensure_storage_initialized(boards[0])
        else:
            # Internal replay-to-replay transfer of already validated packed
            # boards with an identical codec. Avoid expanding the full chunk.
            packed_board_shape = tuple(packed_board_shape)
            if not self.compact_boards or boards.ndim != 2 or boards.dtype != torch.uint8:
                raise ValueError("Packed board transfer requires compact uint8 replay storage.")
            if self._boards is None:
                self._ensure_storage_initialized(torch.empty(packed_board_shape))
            if (
                self._board_storage_format != _COMPACT_BOARD_STORAGE_PACKED_V1
                or self._board_shape != packed_board_shape
                or boards.shape[1] != self._packed_board_width
            ):
                raise ValueError("Packed board transfer does not match the receiving replay layout.")
        incoming_count = int(boards.shape[0])
        if _history_integrity_checked:
            keep_indices = torch.arange(incoming_count, dtype=torch.long)
            rejected = 0
        else:
            keep_mask = self.history_integrity_keep_mask(
                boards,
                packed_board_shape=packed_board_shape,
                game_ply_indices=game_ply_indices,
            )
            keep_mask = torch.as_tensor(keep_mask, dtype=torch.bool, device="cpu").reshape(-1)
            keep_indices = torch.nonzero(keep_mask, as_tuple=False).reshape(-1)
            rejected = incoming_count - int(keep_indices.numel())
        self.history_integrity_dropped_positions += rejected
        if keep_indices.numel() <= 0:
            return 0
        if rejected:
            row_fields = (
                boards,
                policy_indices,
                policy_values,
                policy_lengths,
                values,
                importance_scores,
                policy_weights,
                value_weights,
                moves_left,
                legal_indices,
                legal_lengths,
                source_codes,
                fens,
                root_q_targets,
                history_fens,
                search_changed_top,
                search_q_deltas,
                best_q_targets,
                played_q_targets,
                orig_q_targets,
                policy_kld_targets,
                search_visits,
                game_ids,
                game_ply_indices,
                regret_targets,
                archive_ids,
                search_budget_assigned,
                search_simulations_effective,
                search_simulations_fresh,
                search_visits_inherited_credit,
                reply_action_indices,
                reply_targets,
                policy_gaps,
                training_exposures,
                policy_target_proven,
                actor_top_indices,
                actor_top_probs,
                actor_versions,
                target_versions,
            )
            (
                boards,
                policy_indices,
                policy_values,
                policy_lengths,
                values,
                importance_scores,
                policy_weights,
                value_weights,
                moves_left,
                legal_indices,
                legal_lengths,
                source_codes,
                fens,
                root_q_targets,
                history_fens,
                search_changed_top,
                search_q_deltas,
                best_q_targets,
                played_q_targets,
                orig_q_targets,
                policy_kld_targets,
                search_visits,
                game_ids,
                game_ply_indices,
                regret_targets,
                archive_ids,
                search_budget_assigned,
                search_simulations_effective,
                search_simulations_fresh,
                search_visits_inherited_credit,
                reply_action_indices,
                reply_targets,
                policy_gaps,
                training_exposures,
                policy_target_proven,
                actor_top_indices,
                actor_top_probs,
                actor_versions,
                target_versions,
            ) = tuple(
                self._select_replay_rows(value, keep_indices, incoming_count)
                for value in row_fields
            )
        boards = boards.contiguous()
        values = values.reshape(-1, 1).to(dtype=self._values.dtype).contiguous()
        policy_indices = policy_indices.to(dtype=torch.int16).contiguous()
        policy_values = policy_values.to(dtype=self._policy_values.dtype).contiguous()
        policy_lengths = policy_lengths.to(dtype=torch.int16).contiguous()
        if importance_scores is None:
            importance_scores = torch.zeros((int(boards.shape[0]),), dtype=torch.float32)
        else:
            importance_scores = importance_scores.reshape(-1).to(dtype=torch.float32).contiguous()
        if policy_weights is None:
            policy_weights = torch.ones((int(boards.shape[0]),), dtype=torch.float32)
        else:
            policy_weights = policy_weights.reshape(-1).to(dtype=torch.float32).contiguous()
        if value_weights is None:
            value_weights = torch.ones((int(boards.shape[0]),), dtype=torch.float32)
        else:
            value_weights = value_weights.reshape(-1).to(dtype=torch.float32).contiguous()
        if moves_left is None:
            moves_left = torch.full((int(boards.shape[0]), 1), -1.0, dtype=torch.float32)
        else:
            moves_left = moves_left.reshape(-1, 1).to(dtype=torch.float32).contiguous()
        if legal_indices is None:
            legal_indices = policy_indices
            legal_lengths = policy_lengths
        else:
            legal_indices = legal_indices.to(dtype=torch.int16).contiguous()
            if legal_lengths is None:
                legal_lengths = (legal_indices >= 0).sum(dim=1).to(dtype=torch.int16)
            else:
                legal_lengths = legal_lengths.to(dtype=torch.int16).contiguous()
        if source_codes is None:
            source_codes = torch.zeros((int(boards.shape[0]),), dtype=torch.int8)
        else:
            source_codes = source_codes.reshape(-1).to(dtype=torch.int8).contiguous()
        batch_size = int(boards.shape[0])
        if root_q_targets is None:
            root_q_targets = torch.full((batch_size, 1), float("nan"), dtype=torch.float32)
        else:
            root_q_targets = root_q_targets.reshape(-1, 1).to(dtype=torch.float32).contiguous()
        if search_changed_top is None:
            search_changed_top = torch.zeros((batch_size,), dtype=torch.bool)
        else:
            search_changed_top = search_changed_top.reshape(-1).to(dtype=torch.bool).contiguous()
        if search_q_deltas is None:
            search_q_deltas = torch.full((batch_size,), float("nan"), dtype=torch.float32)
        else:
            search_q_deltas = search_q_deltas.reshape(-1).to(dtype=torch.float32).contiguous()
        if best_q_targets is None:
            best_q_targets = torch.full((batch_size, 1), float("nan"), dtype=torch.float32)
        else:
            best_q_targets = best_q_targets.reshape(-1, 1).to(dtype=torch.float32).contiguous()
        if played_q_targets is None:
            played_q_targets = torch.full((batch_size, 1), float("nan"), dtype=torch.float32)
        else:
            played_q_targets = played_q_targets.reshape(-1, 1).to(dtype=torch.float32).contiguous()
        if orig_q_targets is None:
            orig_q_targets = torch.full((batch_size, 1), float("nan"), dtype=torch.float32)
        else:
            orig_q_targets = orig_q_targets.reshape(-1, 1).to(dtype=torch.float32).contiguous()
        if policy_kld_targets is None:
            policy_kld_targets = torch.full((batch_size,), float("nan"), dtype=torch.float32)
        else:
            policy_kld_targets = policy_kld_targets.reshape(-1).to(dtype=torch.float32).contiguous()
        if search_visits is None:
            search_visits = torch.zeros((batch_size,), dtype=torch.int32)
        else:
            search_visits = search_visits.reshape(-1).to(dtype=torch.int32).contiguous()
        if game_ids is None:
            game_ids = torch.full((batch_size,), -1, dtype=torch.int64)
        else:
            game_ids = game_ids.reshape(-1).to(dtype=torch.int64).contiguous()
        if game_ply_indices is None:
            game_ply_indices = torch.full((batch_size,), -1, dtype=torch.int16)
        else:
            game_ply_indices = game_ply_indices.reshape(-1).to(dtype=torch.int16).contiguous()
        if regret_targets is None:
            regret_targets = torch.full((batch_size,), float("nan"), dtype=torch.float32)
        else:
            regret_targets = regret_targets.reshape(-1).to(dtype=torch.float32).contiguous()
        if archive_ids is None:
            archive_ids = torch.full((batch_size,), -1, dtype=torch.int64)
        else:
            archive_ids = archive_ids.reshape(-1).to(dtype=torch.int64).contiguous()
        search_budget_assigned = self._normalize_search_count_batch(
            search_budget_assigned, batch_size
        )
        search_simulations_effective = self._normalize_search_count_batch(
            search_simulations_effective, batch_size
        )
        search_simulations_fresh = self._normalize_search_count_batch(
            search_simulations_fresh, batch_size
        )
        search_visits_inherited_credit = self._normalize_search_count_batch(
            search_visits_inherited_credit, batch_size
        )
        reply_action_indices = self._normalize_action_index_batch(
            reply_action_indices, batch_size
        )
        reply_targets = self._normalize_action_index_batch(reply_targets, batch_size)
        if policy_target_proven is None:
            policy_target_proven = torch.zeros((batch_size,), dtype=torch.bool)
        else:
            policy_target_proven = torch.as_tensor(
                policy_target_proven, device="cpu", dtype=torch.bool
            ).reshape(-1).contiguous()
            if int(policy_target_proven.numel()) != batch_size:
                raise ValueError("Replay proof flags do not match batch size.")
        actor_top_indices = self._normalize_action_index_batch(actor_top_indices, batch_size)
        if actor_top_probs is None:
            actor_top_probs = torch.full((batch_size,), float("nan"), dtype=torch.float16)
        else:
            actor_top_probs = torch.as_tensor(
                actor_top_probs, device="cpu", dtype=torch.float32,
            ).reshape(-1)
            if int(actor_top_probs.numel()) != batch_size:
                raise ValueError("Actor top-move probabilities do not match replay rows.")
            # NaN represents missing evidence. Both infinities are out of range.
            if bool(((actor_top_probs < 0.0) | (actor_top_probs > 1.0)).any()):
                raise ValueError("Actor top-move probabilities must be in [0, 1] or NaN.")
            actor_top_probs = actor_top_probs.to(dtype=torch.float16).contiguous()
        actor_top_probs = actor_top_probs.masked_fill(actor_top_indices < 0, float("nan"))
        actor_versions = self._normalize_version_batch(
            actor_versions, batch_size, default=self.current_actor_version
        )
        target_versions = self._normalize_version_batch(
            target_versions, batch_size, default=self.current_actor_version
        )
        policy_weights = policy_weights.masked_fill(policy_target_proven, 1.0)
        if policy_gaps is None:
            policy_gaps = torch.full((batch_size,), float("nan"), dtype=torch.float32)
        else:
            policy_gaps = policy_gaps.reshape(-1).to(dtype=torch.float32).contiguous()
            if int(policy_gaps.numel()) != batch_size:
                raise ValueError("Replay policy gaps do not match batch size.")
            finite_gaps = torch.isfinite(policy_gaps)
            if bool(torch.isinf(policy_gaps).any()) or bool((finite_gaps & (policy_gaps < 0.0)).any()):
                raise ValueError("Replay policy gaps must be non-negative finite values or NaN.")
        if training_exposures is None:
            training_exposures = torch.zeros((batch_size,), dtype=torch.int32)
        else:
            training_exposures = training_exposures.reshape(-1).to(dtype=torch.int32).contiguous()
            if int(training_exposures.numel()) != batch_size:
                raise ValueError("Replay exposure counts do not match batch size.")
        if bool((training_exposures < 0).any()):
            raise ValueError("Replay exposure counts must be non-negative.")
        fens = list(fens or [None] * batch_size)
        history_fens = list(history_fens or [()] * batch_size)
        max_len = int(policy_indices.shape[1]) if policy_indices.dim() == 2 else 0
        if max_len > self.max_policy_targets:
            max_len = self.max_policy_targets
            policy_indices = policy_indices[:, :max_len]
            policy_values = policy_values[:, :max_len]
            policy_lengths = torch.clamp(policy_lengths, max=max_len)
        max_legal_len = int(legal_indices.shape[1]) if legal_indices.dim() == 2 else 0
        if max_legal_len > MAX_LEGAL_MOVES:
            max_legal_len = MAX_LEGAL_MOVES
            legal_indices = legal_indices[:, :max_legal_len]
            legal_lengths = torch.clamp(legal_lengths, max=max_legal_len)

        # Incoming batches may themselves include unused padding. Grow only
        # for the largest actual legal or policy row, not their matrix widths.
        max_len = min(max_len, max(0, int(policy_lengths.max())))
        max_legal_len = min(max_legal_len, max(0, int(legal_lengths.max())))
        if int(policy_lengths.max()) > max_len or int(legal_lengths.max()) > max_legal_len:
            raise ValueError("Replay move counts exceed the supplied sparse matrices.")
        self._ensure_sparse_storage_width(max_len, max_legal_len)

        self.total_overwritten_positions += max(
            0,
            int(self.size) + batch_size - int(self.max_size),
        )
        remaining = batch_size
        src_start = 0
        while remaining > 0:
            dst_start = self.position
            count = min(remaining, self.max_size - dst_start)
            src_end = src_start + count
            dst_slice = slice(dst_start, dst_start + count)
            src_slice = slice(src_start, src_end)

            if packed_board_shape is None:
                self._copy_boards_to_storage(
                    self._boards[dst_slice],
                    boards[src_slice],
                )
            else:
                self._boards[dst_slice].copy_(boards[src_slice])
            self._values[dst_slice].copy_(values[src_slice])
            self._policy_indices[dst_slice].fill_(-1)
            self._policy_values[dst_slice].zero_()
            if max_len > 0:
                self._policy_indices[dst_slice, :max_len].copy_(policy_indices[src_slice, :max_len])
                self._policy_values[dst_slice, :max_len].copy_(policy_values[src_slice, :max_len])
            self._policy_lengths[dst_slice].copy_(policy_lengths[src_slice])
            self._legal_indices[dst_slice].fill_(-1)
            if max_legal_len > 0:
                self._legal_indices[dst_slice, :max_legal_len].copy_(legal_indices[src_slice, :max_legal_len])
            self._legal_lengths[dst_slice].copy_(legal_lengths[src_slice])
            self._importance[dst_slice].copy_(importance_scores[src_slice])
            self._policy_sample_weights[dst_slice].copy_(policy_weights[src_slice])
            self._value_sample_weights[dst_slice].copy_(value_weights[src_slice])
            self._moves_left[dst_slice].copy_(moves_left[src_slice])
            self._insertion_iterations[dst_slice].fill_(int(self.current_iteration))
            self._source_codes[dst_slice].copy_(source_codes[src_slice])
            self._root_q_targets[dst_slice].copy_(root_q_targets[src_slice])
            self._search_changed_top[dst_slice].copy_(search_changed_top[src_slice])
            self._search_q_deltas[dst_slice].copy_(search_q_deltas[src_slice])
            self._best_q_targets[dst_slice].copy_(best_q_targets[src_slice])
            self._played_q_targets[dst_slice].copy_(played_q_targets[src_slice])
            self._orig_q_targets[dst_slice].copy_(orig_q_targets[src_slice])
            self._policy_kld_targets[dst_slice].copy_(policy_kld_targets[src_slice])
            self._search_visits[dst_slice].copy_(search_visits[src_slice])
            self._game_ids[dst_slice].copy_(game_ids[src_slice])
            self._game_ply_indices[dst_slice].copy_(game_ply_indices[src_slice])
            self._regret_targets[dst_slice].copy_(regret_targets[src_slice])
            self._archive_ids[dst_slice].copy_(archive_ids[src_slice])
            self._search_budget_assigned[dst_slice].copy_(search_budget_assigned[src_slice])
            self._search_simulations_effective[dst_slice].copy_(search_simulations_effective[src_slice])
            self._search_simulations_fresh[dst_slice].copy_(search_simulations_fresh[src_slice])
            self._search_visits_inherited_credit[dst_slice].copy_(search_visits_inherited_credit[src_slice])
            self._reply_action_indices[dst_slice].copy_(reply_action_indices[src_slice])
            self._reply_targets[dst_slice].copy_(reply_targets[src_slice])
            self._policy_target_proven[dst_slice].copy_(policy_target_proven[src_slice])
            self._actor_top_indices[dst_slice].copy_(actor_top_indices[src_slice])
            self._actor_top_probs[dst_slice].copy_(actor_top_probs[src_slice])
            self._actor_versions[dst_slice].copy_(actor_versions[src_slice])
            self._target_versions[dst_slice].copy_(target_versions[src_slice])
            self._policy_target_iterations[dst_slice].fill_(int(self.current_iteration))
            self._last_reanalysis_iterations[dst_slice].zero_()
            self._reanalysis_counts[dst_slice].zero_()
            self._policy_gaps[dst_slice].copy_(policy_gaps[src_slice])
            self._training_exposures[dst_slice].copy_(training_exposures[src_slice])
            for offset in range(count):
                src_idx = src_start + offset
                dst_idx = dst_start + offset
                if self.store_hard_positions:
                    self._fens[dst_idx] = str(fens[src_idx]) if src_idx < len(fens) and fens[src_idx] else None
                    self._history_fens[dst_idx] = tuple(history_fens[src_idx] or ()) if src_idx < len(history_fens) else ()
            self.position = (dst_start + count) % self.max_size
            self.size = min(self.size + count, self.max_size)
            remaining -= count
            src_start = src_end
        return int(keep_indices.numel())

    @staticmethod
    def _normalize_search_count_batch(values, batch_size):
        if values is None:
            return torch.full(
                (int(batch_size),), _UNKNOWN_SEARCH_COUNT, dtype=torch.int32
            )
        try:
            raw = torch.as_tensor(values, device="cpu").reshape(-1)
            tensor = raw.to(dtype=torch.int64)
            if raw.dtype == torch.bool:
                tensor.fill_(_UNKNOWN_SEARCH_COUNT)
            elif raw.is_floating_point():
                tensor[raw != tensor] = _UNKNOWN_SEARCH_COUNT
        except (TypeError, ValueError, RuntimeError):
            tensor = torch.tensor(
                [_search_count_or_unknown(value) for value in values],
                dtype=torch.int64,
            )
        if int(tensor.numel()) != int(batch_size):
            raise ValueError(
                "Search provenance batch length does not match replay rows."
            )
        # Normalize before int32 conversion so large counters cannot wrap into
        # plausible-looking nonnegative values.
        valid = (tensor >= 0) & (tensor <= _MAX_SEARCH_COUNT)
        return torch.where(
            valid, tensor, torch.full_like(tensor, _UNKNOWN_SEARCH_COUNT)
        ).to(dtype=torch.int32)

    @staticmethod
    def _normalize_version_batch(values, batch_size, *, default=-1):
        if values is None:
            return torch.full((int(batch_size),), int(default), dtype=torch.int32)
        raw = torch.as_tensor(values, device="cpu").reshape(-1)
        if int(raw.numel()) != int(batch_size):
            raise ValueError("Replay version batch length does not match replay rows.")
        if raw.dtype == torch.int32:
            return raw.clamp_min(-1)
        if raw.dtype == torch.bool:
            return torch.full_like(raw, -1, dtype=torch.int32)
        tensor = raw.to(dtype=torch.int64)
        valid = (tensor >= 0) & (tensor <= _MAX_SEARCH_COUNT)
        if raw.is_floating_point():
            valid &= raw == tensor
        return torch.where(valid, tensor, -1).to(dtype=torch.int32)

    @staticmethod
    def _normalize_action_index_batch(values, batch_size):
        if values is None:
            return torch.full((int(batch_size),), -1, dtype=torch.int16)
        tensor = torch.as_tensor(values, device="cpu").reshape(-1).to(dtype=torch.int64)
        if int(tensor.numel()) != int(batch_size):
            raise ValueError("Action index batch length does not match replay rows.")
        valid = (tensor >= 0) & (tensor < int(ACTION_SIZE))
        return torch.where(valid, tensor, torch.full_like(tensor, -1)).to(dtype=torch.int16)

    def _sample_indices_uniform(self, batch_size):
        return np.random.choice(self.size, batch_size, replace=False)

    @staticmethod
    def _allocate_quotas(sample_size, fractions, *, expected_categories=3):
        fractions = np.asarray(fractions, dtype=np.float64).reshape(-1)
        if (
            fractions.size != int(expected_categories)
            or not np.isfinite(fractions).all()
            or np.any(fractions < 0.0)
        ):
            raise ValueError(
                f"Replay fractions must be {int(expected_categories)} finite non-negative values."
            )
        mass = float(fractions.sum())
        if mass <= 0.0:
            raise ValueError("At least one experimental replay fraction must be positive.")
        exact = fractions * (int(sample_size) / mass)
        quotas = np.floor(exact).astype(np.int64)
        remainder = int(sample_size) - int(quotas.sum())
        if remainder > 0:
            order = np.argsort(-(exact - quotas), kind="stable")
            quotas[order[:remainder]] += 1
        return quotas

    @staticmethod
    def _select_diverse_candidates(candidates, count, rng, iterations, game_ids):
        """Draw disjoint game-balanced rounds and shuffle their emission order."""
        candidates = np.asarray(candidates, dtype=np.int64).reshape(-1)
        sample_size = min(max(0, int(count)), int(candidates.size))
        if not sample_size:
            return np.empty(0, dtype=np.int64)
        # Stable grouping after one global shuffle gives independent random
        # row orders within games, including games spanning the ring boundary.
        # Avoid structured np.unique and Python objects per position.
        shuffled = rng.permutation(candidates)
        generations = np.asarray(iterations)[shuffled]
        games = np.asarray(game_ids)[shuffled]
        order = np.lexsort((games, generations))
        grouped_rows = shuffled[order]
        games, generations = games[order], generations[order]
        # Unknown game IDs are independent singletons, even in the same run.
        boundary = (
            (games[1:] != games[:-1]) | (generations[1:] != generations[:-1])
            | (games[1:] < 0)
        )
        starts = np.r_[0, np.flatnonzero(boundary) + 1]
        sizes = np.diff(np.r_[starts, candidates.size])
        del shuffled, order, games, generations, boundary

        active = np.arange(starts.size)
        rounds = []
        remaining = sample_size
        while remaining:
            rng.shuffle(active)
            take = min(remaining, active.size)
            rounds.append(grouped_rows[starts[active[:take]] + len(rounds)])
            remaining -= take
            if remaining:
                active = active[sizes[active] > len(rounds)]
        # Avoid ending every epoch with the longest games.
        return np.concatenate([rounds[i] for i in rng.permutation(len(rounds))])

    def select_experimental_indices(
        self,
        sample_size,
        *,
        current_iteration=None,
        recent_window_iterations=8,
        category_fractions=(40.0 / 95.0, 30.0 / 95.0, 25.0 / 95.0),
        seed=None,
    ):
        """Select a disjoint, game-diverse experimental replay batch.

        The requested strata are current-iteration rows, other rows in the
        recent iteration window, and confirmed useful corrections among prior
        iterations. Corrections take precedence over recency, so they cannot be
        counted in both quotas. Unfilled quotas are drawn from remaining replay
        rows without replacement. This opt-in selector leaves ``select_indices``
        and its uniform default unchanged.
        """
        if self.size <= 0:
            raise ValueError("Cannot sample from an empty replay buffer.")
        sample_size = max(1, min(int(sample_size), int(self.size)))
        current = int(self.current_iteration if current_iteration is None else current_iteration)
        window = max(1, int(recent_window_iterations))
        rng = np.random.default_rng(seed)
        quotas = self._allocate_quotas(sample_size, category_fractions)
        category_names = ("current", "recent", "correction")
        if self._insertion_iterations is None:
            selected = self._sample_indices_uniform(sample_size)
            self.last_sample_selection_stats = {
                "target_count": int(sample_size),
                "selected_count": int(selected.size),
                "recent_window_iterations": int(window),
                "category_target_counts": dict(zip(category_names, quotas.tolist())),
                "category_eligible_counts": {name: 0 for name in category_names},
                "category_selected_counts": {"fallback": int(selected.size)},
                "category_selected_fractions": {"fallback": 1.0},
                "fallback_count": int(selected.size),
            }
            return selected.astype(np.int64, copy=False)

        insertions = self._insertion_iterations[:self.size].cpu().numpy().astype(np.int64, copy=False)
        game_ids = self._game_ids[:self.size].cpu().numpy().astype(np.int64, copy=False)
        ages = current - insertions
        prior = ages > 0
        changed = self._search_changed_top[:self.size].cpu().numpy().astype(bool, copy=False)
        q_delta = self._search_q_deltas[:self.size].cpu().numpy()
        policy_weight = self._policy_sample_weights[:self.size].cpu().numpy()
        policy_gap = self._policy_gaps[:self.size].cpu().numpy()
        correction = (
            prior & changed & (policy_weight > 0.0) & np.isfinite(q_delta)
            & (q_delta > USEFUL_SEARCH_Q_DELTA_MIN)
            & (~np.isfinite(policy_gap) | (policy_gap >= EXPERIMENTAL_MIN_POLICY_GAP))
        )
        candidates = np.flatnonzero(correction)
        correction[candidates] = self._reliable_policy_target_mask_for_indices(
            torch.as_tensor(candidates, dtype=torch.long)
        ).cpu().numpy()
        current_mask = insertions == current
        recent_mask = (
            prior
            & (ages <= window)
            & ~correction
        )
        category_masks = {
            "current": current_mask, "recent": recent_mask, "correction": correction,
            "older": prior & (ages > window) & ~correction,
        }
        if np.any(ages < 0):
            raise ValueError("Replay contains positions newer than the current iteration")
        eligible_counts = {name: int(mask.sum()) for name, mask in category_masks.items()}
        selected_parts = []
        available = np.ones(self.size, dtype=np.bool_)
        for name, quota in zip(category_names, quotas):
            chosen = self._select_diverse_candidates(
                np.flatnonzero(category_masks[name]), quota, rng, insertions, game_ids
            )
            selected_parts.append(chosen)
            available[chosen] = False

        remaining_count = sample_size - sum(part.size for part in selected_parts)
        fallback_from_older = 0
        if remaining_count:
            # Stay within the configured window whenever possible.
            for older in (False, True):
                pool = np.flatnonzero(available & (category_masks["older"] == older))
                fallback = self._select_diverse_candidates(
                    pool, remaining_count, rng, insertions, game_ids
                )
                selected_parts.append(fallback)
                if older:
                    fallback_from_older = int(fallback.size)
                remaining_count -= fallback.size
                if remaining_count <= 0:
                    break
        fallback_count = sum(part.size for part in selected_parts[len(category_names):])
        selected = np.concatenate(selected_parts).astype(np.int64, copy=False)
        if selected.size != sample_size or np.unique(selected).size != selected.size:
            raise RuntimeError("Experimental replay selection did not produce a unique full batch.")
        rng.shuffle(selected)
        selected_masks = {
            name: category_masks[name][selected]
            for name in category_masks
        }
        selected_counts = {
            name: int(mask.sum()) for name, mask in selected_masks.items()
        }
        selected_fractions = {
            name: float(count) / float(selected.size)
            for name, count in selected_counts.items()
        }
        selected_games = np.column_stack((insertions[selected], game_ids[selected]))
        known_games = game_ids[selected] >= 0
        unique_games = (
            np.unique(selected_games[known_games], axis=0).shape[0]
            if bool(known_games.any()) else int(selected.size)
        )
        selected_ages = np.maximum(0, ages[selected])
        self.last_sample_selection_stats = {
            "target_count": int(sample_size),
            "selected_count": int(selected.size),
            "recent_window_iterations": int(window),
            "category_target_counts": dict(zip(category_names, quotas.tolist())),
            "category_eligible_counts": eligible_counts,
            "category_selected_counts": selected_counts,
            "category_selected_fractions": selected_fractions,
            "fallback_counts": {
                "older": int(fallback_from_older),
                "remaining": int(
                    fallback_count - fallback_from_older
                ),
            },
            "fallback_count": int(fallback_count),
            "fallback_from_older_count": int(fallback_from_older),
            "selected_insertion_age_mean": float(np.mean(selected_ages)) if selected.size else 0.0,
            "selected_unique_games": int(unique_games),
            "selected_game_coverage": float(unique_games) / float(max(1, selected.size)),
        }
        return selected

    @staticmethod
    def _select_resize_keep_indices(ordered_indices, keep_size):
        keep_size = max(0, int(keep_size))
        if keep_size <= 0:
            return np.empty(0, dtype=np.int64)
        return np.asarray(ordered_indices[-keep_size:], dtype=np.int64)

    def wdl_calibration_split(self, *, seed, max_rows=8192):
        """Split the first training generation by game, excluding unfinished rows."""
        if not self.size:
            return None
        games = self._game_ids[:self.size].numpy()
        outcomes = self._values[:self.size].numpy().reshape(-1)
        weights = self._value_sample_weights[:self.size].numpy().reshape(-1)
        eligible = np.flatnonzero(
            (games >= 0) & np.isfinite(outcomes) & np.isfinite(weights) & (weights > 0)
        )
        rng = np.random.default_rng(seed)
        if eligible.size > max_rows:
            eligible = rng.choice(eligible, max_rows, replace=False)
        game_ids, first = np.unique(games[eligible], return_index=True)
        if game_ids.size < 16:
            return None
        # A decisive game alternates signs but never changes draw status.
        # Split whole games, keeping draws and decisive results on both sides.
        draws = outcomes[eligible[first]] == 0
        groups = (game_ids[draws], game_ids[~draws])
        if min(map(len, groups)) < 2:
            return None
        check_games = np.concatenate([
            rng.permutation(group)[:max(1, round(len(group) / 4))] for group in groups
        ])
        check = np.isin(games[eligible], check_games)
        return eligible[~check], eligible[check], game_ids.size - len(check_games)

    def select_indices(self, sample_size):
        if self.size <= 0:
            raise ValueError("Cannot sample from an empty replay buffer.")
        sample_size = max(1, min(int(sample_size), int(self.size)))
        return self._sample_indices_uniform(sample_size)

    def select_game_balanced_indices(self, sample_size, *, seed=None):
        """Interleave games and draw at most one row per game in each round.

        This is a small-run counterpart of Hanse sampling. It retains multiple
        positions per game, which is necessary with only about 1k new games per
        generation, but prevents long games from arriving as correlated runs
        and gives every represented game equal opportunity before taking a
        second position from any game. Shuffle the selected rounds before
        emitting them: otherwise every epoch ends with only the longest games,
        biasing the last optimizer updates and BatchNorm running statistics.
        """
        if self.size <= 0:
            raise ValueError("Cannot sample from an empty replay buffer.")
        sample_size = max(1, min(int(sample_size), int(self.size)))
        if self._game_ids is None or self._insertion_iterations is None:
            return self._sample_indices_uniform(sample_size)

        rng = np.random.default_rng(seed)
        game_ids = self._game_ids[:self.size].cpu().numpy().astype(np.int64, copy=False)
        iterations = self._insertion_iterations[:self.size].cpu().numpy().astype(np.int64, copy=False)
        return self._select_diverse_candidates(
            np.arange(self.size, dtype=np.int64), sample_size, rng, iterations, game_ids,
        )

    def game_diversity_stats(self, selection=None):
        """Summarize independent-game coverage for replay diagnostics."""
        if self.size <= 0 or self._game_ids is None:
            return {
                "replay_games": 0,
                "replay_positions_per_game_mean": 0.0,
                "replay_positions_per_game_p90": 0.0,
                "train_game_coverage": 0.0,
            }
        game_ids = self._game_ids[:self.size].cpu().numpy().astype(np.int64, copy=False)
        iterations = self._insertion_iterations[:self.size].cpu().numpy().astype(np.int64, copy=False)
        known = game_ids >= 0
        if not np.any(known):
            return {
                "replay_games": int(self.size),
                "replay_positions_per_game_mean": 1.0,
                "replay_positions_per_game_p90": 1.0,
                "train_game_coverage": 1.0,
            }
        keys = np.column_stack((iterations[known], game_ids[known]))
        unique_keys, counts = np.unique(keys, axis=0, return_counts=True)
        selected_coverage = 0.0
        if selection is not None and unique_keys.size > 0:
            selected = np.asarray(selection)
            if selected.dtype == np.bool_:
                selected_rows = np.flatnonzero(selected[:self.size])
            else:
                selected_rows = selected.astype(np.int64, copy=False).reshape(-1)
            selected_rows = selected_rows[(selected_rows >= 0) & (selected_rows < self.size)]
            selected_known = selected_rows[game_ids[selected_rows] >= 0]
            if selected_known.size > 0:
                selected_keys = np.column_stack(
                    (iterations[selected_known], game_ids[selected_known])
                )
                selected_coverage = float(np.unique(selected_keys, axis=0).shape[0]) / float(
                    unique_keys.shape[0]
                )
        return {
            "replay_games": int(unique_keys.shape[0]),
            "replay_positions_per_game_mean": float(np.mean(counts)),
            "replay_positions_per_game_p90": float(np.percentile(counts, 90)),
            "train_game_coverage": selected_coverage,
        }

    @staticmethod
    def _reliable_policy_target_mask(policy_values, policy_lengths):
        """Apply the shared target top-1/gap contract to stored sparse targets."""
        columns = torch.arange(policy_values.size(1), device=policy_values.device)
        valid = columns.unsqueeze(0) < policy_lengths.long().reshape(-1, 1)
        return policy_target_reliability(policy_values, valid)[0]

    def _reliable_policy_target_mask_for_indices(self, indices):
        # Bound peak scratch RAM for a multi-generation reanalysis scan.
        if len(indices) > 8192:
            return torch.cat([
                self._reliable_policy_target_mask_for_indices(chunk)
                for chunk in indices.split(8192)
            ])
        return self._reliable_policy_target_mask(
            self._policy_values[indices],
            self._policy_lengths[indices],
        )

    def _useful_policy_correction_mask(self, indices):
        """Use the learner's eligibility criteria for both rehearsal and audits."""
        idx = torch.as_tensor(indices, dtype=torch.long)
        weight = self._policy_sample_weights[idx]
        delta = self._search_q_deltas[idx]
        return (
            (self._policy_lengths[idx] > 0)
            & (self._legal_lengths[idx] > 0)
            & torch.isfinite(weight) & (weight > 0.0)
            & self._search_changed_top[idx]
            & torch.isfinite(delta) & (delta > USEFUL_SEARCH_Q_DELTA_MIN)
            & self._reliable_policy_target_mask_for_indices(idx)
        ).cpu().numpy()

    def select_iteration_indices(
        self,
        iteration,
        max_count=None,
        *,
        prefer_useful_search_corrections=False,
    ):
        """Return positions inserted by one self-play iteration.

        The optional preference is intentionally limited to the pinned champion
        reservoir. Keep useful corrections to half the capped selection when
        possible. If either group is too small, fill from the other without
        duplicating positions or shrinking the reservoir.
        """
        if self.size <= 0 or self._insertion_iterations is None:
            return np.empty(0, dtype=np.int64)
        inserted = self._insertion_iterations[:self.size].cpu().numpy()
        indices = np.flatnonzero(inserted == int(iteration)).astype(np.int64, copy=False)
        if max_count is not None and indices.size > int(max_count):
            max_count = max(0, int(max_count))
            if max_count <= 0:
                return np.empty(0, dtype=np.int64)
            if prefer_useful_search_corrections:
                useful_mask = self._useful_policy_correction_mask(indices)
                useful = indices[useful_mask]
                other = indices[~useful_mask]
                # The fill pool must exclude *all* useful rows. Excluding only
                # the selected ones samples corrections twice in expectation.
                useful_quota = min(useful.size, max(max_count // 2, max_count - other.size))
                selected_useful = np.random.choice(useful, useful_quota, replace=False)
                selected_other = np.random.choice(other, max_count - useful_quota, replace=False)
                indices = np.concatenate((selected_useful, selected_other))
                np.random.shuffle(indices)
            else:
                indices = np.random.choice(indices, max_count, replace=False).astype(np.int64)
        return indices

    def copy_indices_to(self, target, indices, source_code=None, chunk_size=4096):
        """Copy selected rows into another ReplayBuffer without Python row decoding."""
        indices = np.asarray(indices, dtype=np.int64)
        if indices.size <= 0:
            return 0
        copied = 0
        chunk_size = max(1, int(chunk_size))
        same_packed_layout = (
            self._board_storage_format == _COMPACT_BOARD_STORAGE_PACKED_V1
            and target.compact_boards
            and self.compact_board_codec == target.compact_board_codec
            and (
                target._boards is None
                or (
                    target._board_storage_format == _COMPACT_BOARD_STORAGE_PACKED_V1
                    and self._board_shape == target._board_shape
                )
            )
        )
        must_decode_boards = not same_packed_layout and (
            self._board_storage_format == _COMPACT_BOARD_STORAGE_PACKED_V1
            or (
                self.compact_boards
                and (
                    not target.compact_boards
                    or self.compact_board_codec != target.compact_board_codec
                )
            )
        )
        for start in range(0, int(indices.size), chunk_size):
            chunk = indices[start:start + chunk_size]
            idx = torch.as_tensor(chunk, dtype=torch.long)
            if must_decode_boards:
                decode_dtype = (
                    torch.float32
                    if self.compact_boards
                    else (torch.float16 if self.use_fp16 else torch.float32)
                )
                copied_boards = torch.empty(
                    (int(idx.numel()), *self._board_shape),
                    dtype=decode_dtype,
                )
                self._decode_boards_from_storage(
                    copied_boards,
                    self._boards,
                    indices=idx,
                )
            else:
                copied_boards = torch.index_select(self._boards, 0, idx)
            if source_code is None:
                source_codes = torch.index_select(self._source_codes, 0, idx)
            else:
                source_codes = torch.full(
                    (int(idx.numel()),), int(source_code), dtype=torch.int8,
                )
            accepted = target.add_packed_batch(
                copied_boards,
                torch.index_select(self._policy_indices, 0, idx),
                torch.index_select(self._policy_values, 0, idx),
                torch.index_select(self._policy_lengths, 0, idx),
                torch.index_select(self._values, 0, idx),
                importance_scores=torch.index_select(self._importance, 0, idx),
                policy_weights=torch.index_select(self._policy_sample_weights, 0, idx),
                value_weights=torch.index_select(self._value_sample_weights, 0, idx),
                moves_left=torch.index_select(self._moves_left, 0, idx),
                legal_indices=torch.index_select(self._legal_indices, 0, idx),
                legal_lengths=torch.index_select(self._legal_lengths, 0, idx),
                source_codes=source_codes,
                fens=(
                    [self._fens[int(row)] for row in chunk]
                    if self.store_hard_positions else None
                ),
                root_q_targets=torch.index_select(self._root_q_targets, 0, idx),
                history_fens=(
                    [self._history_fens[int(row)] for row in chunk]
                    if self.store_hard_positions else None
                ),
                search_changed_top=torch.index_select(self._search_changed_top, 0, idx),
                search_q_deltas=torch.index_select(self._search_q_deltas, 0, idx),
                best_q_targets=torch.index_select(self._best_q_targets, 0, idx),
                played_q_targets=torch.index_select(self._played_q_targets, 0, idx),
                orig_q_targets=torch.index_select(self._orig_q_targets, 0, idx),
                policy_kld_targets=torch.index_select(self._policy_kld_targets, 0, idx),
                search_visits=torch.index_select(self._search_visits, 0, idx),
                game_ids=torch.index_select(self._game_ids, 0, idx),
                game_ply_indices=torch.index_select(self._game_ply_indices, 0, idx),
                regret_targets=torch.index_select(self._regret_targets, 0, idx),
                archive_ids=torch.index_select(self._archive_ids, 0, idx),
                search_budget_assigned=torch.index_select(self._search_budget_assigned, 0, idx),
                search_simulations_effective=torch.index_select(self._search_simulations_effective, 0, idx),
                search_simulations_fresh=torch.index_select(self._search_simulations_fresh, 0, idx),
                search_visits_inherited_credit=torch.index_select(self._search_visits_inherited_credit, 0, idx),
                reply_action_indices=torch.index_select(self._reply_action_indices, 0, idx),
                reply_targets=torch.index_select(self._reply_targets, 0, idx),
                policy_target_proven=torch.index_select(self._policy_target_proven, 0, idx),
                policy_gaps=torch.index_select(self._policy_gaps, 0, idx),
                training_exposures=torch.index_select(self._training_exposures, 0, idx),
                actor_top_indices=torch.index_select(self._actor_top_indices, 0, idx),
                actor_top_probs=torch.index_select(self._actor_top_probs, 0, idx),
                actor_versions=torch.index_select(self._actor_versions, 0, idx),
                target_versions=torch.index_select(self._target_versions, 0, idx),
                packed_board_shape=self._board_shape if same_packed_layout else None,
            )
            copied += int(accepted or 0)
        return copied

    def sample_from_indices(self, indices, *, retain=False):
        """Return reusable batch views, or transfer ownership for a retained audit."""
        indices = np.asarray(indices, dtype=np.int64)
        if indices.size <= 0:
            raise ValueError("Cannot build an empty replay batch.")
        self._record_sample_age_stats(indices)
        batch = self._build_batch_from_indices(indices)
        if retain:
            # Every field was gathered into scratch. Hand it to the caller
            # instead of cloning dense boards and keeping the originals too.
            # Narrow sparse targets still need their padding stripped.
            self._scratch.clear()
            return tuple(tensor.contiguous() for tensor in batch)
        return batch

    def record_training_exposures(self, indices):
        """Record row appearances after a successful optimizer update."""
        indices = np.asarray(indices, dtype=np.int64).reshape(-1)
        if indices.size == 0:
            return 0
        if self.size <= 0 or self._training_exposures is None:
            raise ValueError("Cannot record exposure for an uninitialized replay buffer.")
        if np.any(indices < 0) or np.any(indices >= self.size):
            raise IndexError("Replay exposure index is outside active replay.")
        unique, counts = np.unique(indices, return_counts=True)
        idx = torch.as_tensor(unique, dtype=torch.long)
        increments = torch.as_tensor(counts, dtype=torch.int64)
        max_count = torch.iinfo(torch.int32).max
        updated = self._training_exposures[idx].to(dtype=torch.int64) + increments
        self._training_exposures[idx] = updated.clamp_(max=max_count).to(dtype=torch.int32)
        return int(indices.size)

    def record_policy_gaps(self, indices, gaps):
        """Store measured learner KL for rows, leaving unavailable values NaN."""
        indices = np.asarray(indices, dtype=np.int64).reshape(-1)
        gaps = np.asarray(gaps, dtype=np.float32).reshape(-1)
        if indices.size != gaps.size:
            raise ValueError("Replay policy gaps do not match index count.")
        if indices.size == 0:
            return 0
        if self.size <= 0 or self._policy_gaps is None:
            raise ValueError("Cannot record policy gaps for an uninitialized replay buffer.")
        if np.any(indices < 0) or np.any(indices >= self.size):
            raise IndexError("Replay policy gap index is outside active replay.")
        finite = np.isfinite(gaps)
        if np.isinf(gaps).any() or np.any(gaps[finite] < 0.0):
            raise ValueError("Replay policy gaps must be non-negative finite values or NaN.")
        self._policy_gaps[torch.as_tensor(indices, dtype=torch.long)] = torch.as_tensor(
            gaps, dtype=torch.float32
        )
        return int(indices.size)

    def game_ids_for_indices(self, indices):
        """Return game IDs in the same order as a sampled batch."""
        return torch.index_select(self._game_ids, 0, torch.as_tensor(indices, dtype=torch.long))

    def effective_search_counts(self, indices):
        """Return completed simulations for auditing, preserving unknown totals."""
        rows = torch.as_tensor(indices, dtype=torch.long)
        if rows.numel() == 0:
            return torch.empty(0, dtype=torch.long)
        effective = self._search_simulations_effective[rows].long()
        fresh = self._search_simulations_fresh[rows].long()
        credit = self._search_visits_inherited_credit[rows].long()
        total = fresh + credit
        reconstruct = (effective < 0) & (fresh >= 0) & (credit >= 0) & (total <= _MAX_SEARCH_COUNT)
        return torch.where(reconstruct, total, effective)

    def training_exposure_stats(self, indices=None):
        """Summarize lifetime training exposures and age of the current targets."""
        if self.size <= 0 or self._training_exposures is None:
            return {
                "rows": 0,
                "model_iteration": int(self.current_iteration),
                "training_exposure_total": 0,
                "training_exposure_mean": 0.0,
                "training_exposure_zero_fraction": 0.0,
            }
        if indices is None:
            rows = np.arange(self.size, dtype=np.int64)
        else:
            rows = np.asarray(indices, dtype=np.int64).reshape(-1)
            if np.any(rows < 0) or np.any(rows >= self.size):
                raise IndexError("Replay exposure stats index is outside active replay.")
            rows = np.unique(rows)
        if rows.size == 0:
            return {"rows": 0, "model_iteration": int(self.current_iteration)}
        idx = torch.as_tensor(rows, dtype=torch.long)
        values = self._training_exposures[idx].to(dtype=torch.float64)
        target_ages = (
            int(self.current_iteration)
            - self._policy_target_iterations[idx].to(dtype=torch.int64)
        ).to(dtype=torch.float64)
        stats = {
            "rows": int(rows.size),
            "model_iteration": int(self.current_iteration),
            "training_exposure_total": int(values.sum().item()),
            "training_exposure_mean": float(values.mean().item()),
            "training_exposure_p50": float(torch.quantile(values, 0.50).item()),
            "training_exposure_p90": float(torch.quantile(values, 0.90).item()),
            "training_exposure_max": int(values.max().item()),
            "training_exposure_zero_fraction": float((values == 0).double().mean().item()),
            "target_age_mean": float(target_ages.mean().item()),
            "target_age_p50": float(torch.quantile(target_ages, 0.50).item()),
            "target_age_p90": float(torch.quantile(target_ages, 0.90).item()),
            "target_age_min": int(target_ages.min().item()),
            "target_age_max": int(target_ages.max().item()),
        }
        return stats

    def sample(self, batch_size):
        return self.sample_from_indices(self.select_indices(batch_size))

    def sample_audit_indices(self, candidates, max_count, *, seed):
        """Sample retained rows independently of the order workers wrote them."""
        candidates = np.asarray(candidates, dtype=np.int64).reshape(-1)
        if not candidates.size:
            return candidates
        # Preserve batch order too. Game IDs can repeat in later generations.
        order = np.lexsort((
            self._game_ply_indices.numpy()[candidates],
            self._game_ids.numpy()[candidates],
            self._insertion_iterations.numpy()[candidates],
        ))
        if 0 < max_count < candidates.size:
            rng = np.random.default_rng(int(seed))
            order = order[np.sort(rng.choice(candidates.size, max_count, replace=False))]
        return candidates[order]

    def select_policy_correction_audit_indices(
        self,
        candidate_indices,
        max_count,
        *,
        seed=0,
    ):
        """Select the exact useful top-move corrections seen by training.

        Keep this cohort aligned with the correction rank objective. Mixing in
        high-KL rows whose winner already agrees with the prior made the audit
        start near 50% top-1 and hid whether changed winners were absorbed.
        """
        candidates = np.asarray(candidate_indices, dtype=np.int64).reshape(-1)
        if candidates.size <= 0 or self.size <= 0:
            return np.empty(0, dtype=np.int64)
        candidates = np.unique(candidates[(candidates >= 0) & (candidates < self.size)])
        if candidates.size <= 0:
            return candidates

        selected = candidates[self._useful_policy_correction_mask(candidates)]
        max_count = max(0, int(max_count))
        if max_count <= 0 or selected.size <= max_count:
            return selected
        return self.sample_audit_indices(selected, max_count, seed=seed)

    def select_hard_position_indices(self, sample_size, min_age=0):
        """Select reconstructable positions with emphasis on unresolved search corrections."""
        if self.size <= 0 or not self.store_hard_positions or not self._fens:
            return np.empty(0, dtype=np.int64)
        eligible = np.asarray(
            [
                idx
                for idx in range(self.size)
                if self._fens[idx] and _fen_resets_repetition_history(self._fens[idx])
            ],
            dtype=np.int64,
        )
        if eligible.size <= 0:
            return eligible
        if self._insertion_iterations is not None:
            inserted = self._insertion_iterations[:self.size].cpu().numpy()
            ages = np.maximum(0, int(self.current_iteration) - inserted)
            eligible = eligible[ages[eligible] >= max(0, int(min_age))]
        if eligible.size <= 0:
            return eligible
        sample_size = min(max(1, int(sample_size)), int(eligible.size))
        eligible_idx = torch.as_tensor(eligible, dtype=torch.long)
        importance = self._importance[eligible_idx].float().cpu().numpy()
        changed = self._search_changed_top[eligible_idx].cpu().numpy()
        q_deltas = self._search_q_deltas[eligible_idx].float().cpu().numpy()
        reliable_target = np.zeros(eligible.size, dtype=np.bool_)
        for start in range(0, eligible.size, 8192):
            stop = min(eligible.size, start + 8192)
            chunk_idx = eligible_idx[start:stop]
            reliable_target[start:stop] = (
                self._reliable_policy_target_mask_for_indices(chunk_idx)
                .cpu()
                .numpy()
            )
        correction_strength = np.where(
            changed
            & reliable_target
            & np.isfinite(q_deltas)
            & (q_deltas > USEFUL_SEARCH_Q_DELTA_MIN),
            np.clip(q_deltas, 0.0, 0.50) / 0.20,
            0.0,
        )
        # Reanalyse exists primarily to refresh decisions where search corrected
        # the policy. Keep importance for tactical diversity, but make a useful
        # correction several times more likely than an equally important row.
        weights = np.square(np.maximum(0.0, importance) + 0.10)
        weights *= 1.0 + 3.0 * np.clip(correction_strength, 0.0, 1.0)
        weights /= max(1e-12, float(weights.sum()))
        return np.random.choice(eligible, sample_size, replace=False, p=weights).astype(np.int64)

    def hard_positions_for_indices(self, indices):
        if not self.store_hard_positions:
            return []
        result = []
        for idx in np.asarray(indices, dtype=np.int64).tolist():
            item = {
                "fen": self._fens[int(idx)],
                "history_fens": list(self._history_fens[int(idx)] or ()),
                "importance": float(self._importance[int(idx)].item()),
                "search_visits": int(self._search_visits[int(idx)].item()),
                "search_budget_assigned": int(
                    self._search_budget_assigned[int(idx)].item()
                ),
                "search_simulations_effective": _search_count_or_unknown(completed_search_count(
                    self._search_simulations_effective[int(idx)].item(),
                    self._search_simulations_fresh[int(idx)].item(),
                    self._search_visits_inherited_credit[int(idx)].item(),
                )),
                "search_simulations_fresh": int(
                    self._search_simulations_fresh[int(idx)].item()
                ),
            }
            if (
                self.compact_board_codec == _COMPACT_BOARD_CODEC_V2
                and self._boards is not None
            ):
                channels = int(self._board_shape[0])
                history_positions = history_positions_from_input_planes(channels)
                history_count = min(
                    history_positions,
                    len(item["history_fens"]),
                )
                first_frame = history_positions - history_count

                def repetition_count_for_frame(frame):
                    channel = (
                        frame * PLANES_PER_POSITION + REPETITION_PLANE_OFFSET
                    )
                    value = self._stored_board_value(idx, channel, 0, 0)
                    if self.compact_boards:
                        code = int(value)
                        if code == 0:
                            return None
                        if code in (2, 3, 4):
                            return code - 2
                        raise ValueError(
                            f"Invalid compact v2 repetition code {code} in replay row {idx}."
                        )
                    normalized = float(value)
                    if normalized < 0.0:
                        return None
                    repetitions = int(round(normalized * 2.0))
                    if (
                        repetitions not in (0, 1, 2)
                        or abs(normalized * 2.0 - repetitions) > 1e-3
                    ):
                        raise ValueError(
                            f"Invalid v2 repetition plane value {normalized} in replay row {idx}."
                        )
                    return repetitions

                item["history_repetition_counts"] = [
                    repetition_count_for_frame(frame)
                    for frame in range(first_frame, history_positions)
                ]
                item["repetition_count"] = repetition_count_for_frame(
                    history_positions
                )
            result.append(item)
        return result

    def restore_archive_history(self, entries):
        """Recover missing V10 features from matching legacy sidecar rows only."""
        if not self.store_hard_positions or self.compact_board_codec != _COMPACT_BOARD_CODEC_V2:
            return
        missing = {
            (entry["fen"], tuple(entry["history_fens"])): entry
            for entry in entries
            if entry.get("history_fens") and entry.get("history_repetition_counts") is None
        }
        if not missing:
            return
        matches = {}
        for idx in range(self.size):
            key = (self._fens[idx], tuple(self._history_fens[idx] or ()))
            if key not in missing:
                continue
            counts = self.hard_positions_for_indices([idx])[0]["history_repetition_counts"]
            # Identical FEN sequences can have different earlier game histories.
            if key in matches and matches[key] != counts:
                matches[key] = None
            else:
                matches[key] = counts
        for key, counts in matches.items():
            if counts is not None:
                missing[key]["history_repetition_counts"] = counts

    def search_control_candidates(self, iteration):
        """Return at most one highest-regret exact restart from each new game."""
        if self.size <= 0 or not self.store_hard_positions or not self._fens:
            return []
        active = torch.arange(self.size, dtype=torch.long)
        mask = (
            (self._insertion_iterations[:self.size] == int(iteration))
            & torch.isfinite(self._regret_targets[:self.size])
            & (self._regret_targets[:self.size] > 0.0)
            & (self._game_ids[:self.size] >= 0)
        )
        indices = active[mask].tolist()
        best_by_game = {}
        for idx in indices:
            fen = self._fens[int(idx)]
            if not fen or not _fen_resets_repetition_history(fen):
                continue
            game_id = int(self._game_ids[int(idx)].item())
            regret = float(self._regret_targets[int(idx)].item())
            previous = best_by_game.get(game_id)
            if previous is None or regret > previous[0]:
                best_by_game[game_id] = (regret, int(idx))
        positions = self.hard_positions_for_indices([idx for _, idx in best_by_game.values()])
        return [
            {
                "fen": position["fen"],
                "history_fens": position["history_fens"],
                "history_repetition_counts": position.get("history_repetition_counts"),
                "regret": regret,
                "game_id": game_id,
                "game_ply_index": int(self._game_ply_indices[idx].item()),
            }
            for (game_id, (regret, idx)), position in zip(best_by_game.items(), positions)
        ]

    def search_control_replay_updates(self, iteration):
        """Return the earliest retained regret for every archive-start game."""
        if self.size <= 0:
            return {}
        updates = {}
        earliest = {}
        mask = (
            (self._insertion_iterations[:self.size] == int(iteration))
            & (self._archive_ids[:self.size] >= 0)
            & torch.isfinite(self._regret_targets[:self.size])
        )
        for idx in torch.nonzero(mask, as_tuple=True)[0].tolist():
            archive_id = int(self._archive_ids[idx].item())
            regret = float(self._regret_targets[idx].item())
            ply = int(self._game_ply_indices[idx].item())
            if archive_id not in earliest or ply < earliest[archive_id][0]:
                earliest[archive_id] = (ply, regret)
        for archive_id, (_, regret) in earliest.items():
            updates[int(archive_id)] = float(regret)
        return updates

    def reanalysis_category_labels(self, indices, *, stale_age=6):
        """Classify rows by target age, correction reliability and instability.

        Staleness takes precedence. Confirmed rows have a reliable policy target
        and a useful search top-move correction. Unstable rows have a stored
        target but lack a reliable distribution or have an unresolved top-move
        correction. Control rows are drawn independently before classification.
        """
        indices = np.asarray(indices, dtype=np.int64).reshape(-1)
        if indices.size == 0:
            return np.empty(0, dtype=object)
        if np.any(indices < 0) or np.any(indices >= self.size):
            raise IndexError("Reanalysis category index is outside active replay.")
        current = int(self.current_iteration)
        idx = torch.as_tensor(indices, dtype=torch.long)
        target_age = current - self._policy_target_iterations[idx].cpu().numpy()
        stale = target_age >= max(0, int(stale_age))
        reliable = self._reliable_policy_target_mask_for_indices(idx).cpu().numpy()
        changed = self._search_changed_top[idx].cpu().numpy().astype(bool, copy=False)
        q_delta = self._search_q_deltas[idx].float().cpu().numpy()
        policy_weight = self._policy_sample_weights[idx].float().cpu().numpy()
        policy_length = self._policy_lengths[idx].cpu().numpy()
        policy_gap = self._policy_gaps[idx].float().cpu().numpy()
        confirmed = (
            reliable & (policy_weight > 0.0) & changed
            & np.isfinite(q_delta) & (q_delta > USEFUL_SEARCH_Q_DELTA_MIN)
            & (~np.isfinite(policy_gap) | (policy_gap >= EXPERIMENTAL_MIN_POLICY_GAP))
        )
        unstable = (
            (policy_length > 0)
            & (~reliable | (changed & ~np.isfinite(q_delta)))
            & ~confirmed
        )
        labels = np.full(indices.size, "other", dtype=object)
        labels[unstable] = "unstable"
        labels[confirmed] = "confirmed"
        labels[stale] = "stale"
        return labels

    def select_reanalysis_indices(
        self,
        sample_size,
        *,
        min_age=2,
        min_staleness=2,
        max_refreshes=2,
        seed=0,
        category_fractions=None,
        stale_age=6,
        measure_gaps=None,
    ):
        """Select reconstructable rows once per generation.

        Passing four ``category_fractions`` opts into disjoint stale / confirmed
        / unstable / random cohorts. Omitting them retains the legacy priority
        sampler exactly.
        """
        if self.size <= 0 or not self.store_hard_positions or not self._fens:
            self.last_reanalysis_selection_stats = {
                "eligible_rows": 0,
                "selected_rows": 0,
                "selected_target_age_mean": 0.0,
                "selected_actor_kl_mean": 0.0,
                "selected_actor_kl_coverage": 0.0,
            }
            return np.empty(0, dtype=np.int64)
        current = int(self.current_iteration)
        rows = np.arange(self.size, dtype=np.int64)
        insertion_age = current - self._insertion_iterations[:self.size].cpu().numpy()
        target_age_all = current - self._policy_target_iterations[:self.size].cpu().numpy()
        last_reanalysis = self._last_reanalysis_iterations[:self.size].cpu().numpy()
        reanalysis_counts = self._reanalysis_counts[:self.size].cpu().numpy()
        candidate_mask = (
            (insertion_age >= int(min_age))
            & (target_age_all >= int(min_staleness))
            & (last_reanalysis < current)
            & (reanalysis_counts < int(max_refreshes))
            & ~self._policy_target_proven[:self.size].cpu().numpy()
        )
        candidates = rows[candidate_mask]
        # FEN reconstruction history remains the exact final guard, but expensive
        # Python/string work runs only for rows that pass vectorized age/count gates.
        allow_suffix = (
            self.compact_board_codec == _COMPACT_BOARD_CODEC_V2
            and self.repetition_plane_mode == "exact"
        )
        eligible = np.fromiter(
            (
                idx for idx in candidates.tolist()
                if self._fens[idx]
                and _has_reanalysis_suffix(
                    self._fens[idx], self._history_fens[idx] if allow_suffix else (),
                )
            ),
            dtype=np.int64,
        )
        if eligible.size <= 0:
            self.last_reanalysis_selection_stats = {
                "eligible_rows": 0,
                "selected_rows": 0,
                "selected_target_age_mean": 0.0,
                "selected_actor_kl_mean": 0.0,
                "selected_actor_kl_coverage": 0.0,
            }
            return eligible
        count = min(max(0, int(sample_size)), int(eligible.size))
        if count <= 0:
            self.last_reanalysis_selection_stats = {
                "eligible_rows": int(eligible.size),
                "selected_rows": 0,
                "selected_target_age_mean": 0.0,
                "selected_actor_kl_mean": 0.0,
                "selected_actor_kl_coverage": 0.0,
            }
            return np.empty(0, dtype=np.int64)
        idx = torch.as_tensor(eligible, dtype=torch.long)
        target_age = current - self._policy_target_iterations[idx].cpu().numpy()
        rng = np.random.default_rng(int(seed))
        category_target_counts = {}
        category_eligible_counts = {}
        control = np.empty(0, dtype=np.int64)
        measured_gap_mean = None
        if category_fractions is None:
            regret = self._regret_targets[idx].float().cpu().numpy()
            q_delta = self._search_q_deltas[idx].float().cpu().numpy()
            changed = self._search_changed_top[idx].cpu().numpy()
            policy_kld = self._policy_kld_targets[idx].float().cpu().numpy()
            priority = _reanalysis_priority_weights(
                regret,
                q_delta,
                changed,
                target_age,
                policy_kld,
                min_staleness=min_staleness,
            )
            priority /= max(1e-12, float(priority.sum()))
            selected = np.sort(
                rng.choice(eligible, count, replace=False, p=priority)
            ).astype(np.int64)
        else:
            category_names = ("stale", "confirmed", "unstable", "random")
            if isinstance(category_fractions, dict):
                fractions = [category_fractions.get(name, 0.0) for name in category_names]
            else:
                fractions = category_fractions
            quotas = self._allocate_quotas(
                count, fractions, expected_categories=len(category_names)
            )
            # Reserve the control uniformly across the entire eligible bank,
            # before applying any difficulty or game-diversity preferences.
            control = rng.choice(eligible, int(quotas[3]), replace=False)
            pool = np.setdiff1d(eligible, control, assume_unique=True)
            labels = self.reanalysis_category_labels(pool, stale_age=stale_age)
            category_target_counts = dict(zip(category_names, quotas.tolist()))
            category_eligible_counts = {
                name: int(np.count_nonzero(labels == name)) for name in category_names[:3]
            }
            category_eligible_counts["random"] = int(eligible.size)
            insertions = self._insertion_iterations[:self.size].cpu().numpy()
            game_ids = self._game_ids[:self.size].cpu().numpy()
            selected_parts = [control]
            excluded = [control]
            for name in category_names[:3]:
                quota = category_target_counts[name]
                probe = name == "confirmed" and measure_gaps is not None
                chosen = self._select_diverse_candidates(
                    pool[labels == name], quota * (2 if probe else 1), rng, insertions, game_ids,
                )
                if probe and chosen.size:
                    gaps = np.asarray(measure_gaps(chosen), dtype=np.float32)
                    finite = np.isfinite(gaps)
                    self.record_policy_gaps(chosen[finite], gaps[finite])
                    if finite.any():
                        measured_gap_mean = float(gaps[finite].mean())
                    unresolved = finite & (gaps >= EXPERIMENTAL_MIN_POLICY_GAP)
                    excluded.append(chosen[~unresolved])
                    order = np.argsort(-gaps[unresolved], kind="stable")
                    chosen = chosen[unresolved][order[:quota]]
                selected_parts.append(chosen)
                excluded.append(chosen)
            remaining = count - sum(len(part) for part in selected_parts)
            if remaining > 0:
                unselected = np.setdiff1d(eligible, np.concatenate(excluded))
                selected_parts.append(self._select_diverse_candidates(
                    unselected, remaining, rng, insertions, game_ids
                ))
            selected = np.concatenate(selected_parts).astype(np.int64, copy=False)
            rng.shuffle(selected)
        selected_age = current - self._policy_target_iterations[
            torch.as_tensor(selected, dtype=torch.long)
        ].cpu().numpy()
        selected_kl = self._policy_kld_targets[
            torch.as_tensor(selected, dtype=torch.long)
        ].float().cpu().numpy()
        finite_kl = np.isfinite(selected_kl) & (selected_kl >= 0.0)
        selected_labels = self.reanalysis_category_labels(selected, stale_age=stale_age)
        selected_labels[np.isin(selected, control)] = "random"
        selected_category_counts = {
            name: int(np.count_nonzero(selected_labels == name))
            for name in ("stale", "confirmed", "unstable", "random", "other")
        }
        selected_category_age_means = {}
        for name in selected_category_counts:
            category_ages = selected_age[selected_labels == name]
            selected_category_age_means[name] = (
                float(np.mean(category_ages)) if category_ages.size else 0.0
            )
        selected_games = self._game_ids[torch.as_tensor(selected, dtype=torch.long)].cpu().numpy()
        known = selected_games >= 0
        selected_game_count = len(np.unique(np.column_stack((
            self._insertion_iterations[selected].cpu().numpy()[known], selected_games[known]
        )), axis=0))
        selected_exposures = self.training_exposure_stats(selected)
        selected_search_effort = self._search_simulations_effective[
            torch.as_tensor(selected, dtype=torch.long)
        ].cpu().numpy()
        known_effort = selected_search_effort >= 0
        self.last_reanalysis_selection_stats = {
            "eligible_rows": int(eligible.size),
            "selected_rows": int(selected.size),
            "selected_target_age_mean": float(np.mean(selected_age)) if selected_age.size else 0.0,
            "selected_actor_kl_mean": (
                float(np.mean(selected_kl[finite_kl])) if finite_kl.any() else 0.0
            ),
            "selected_actor_kl_coverage": (
                float(np.count_nonzero(finite_kl)) / float(selected.size)
                if selected.size else 0.0
            ),
            "category_target_counts": category_target_counts,
            "category_eligible_counts": category_eligible_counts,
            "category_selected_counts": selected_category_counts,
            "learner_gap_mean": measured_gap_mean,
            "category_selected_fractions": {
                name: float(selected_category_counts[name]) / float(max(1, selected.size))
                for name in selected_category_counts
            },
            "category_selected_target_age_mean": selected_category_age_means,
            "selected_unique_games": selected_game_count,
            "selected_game_coverage": float(selected_game_count) / float(max(1, selected.size)),
            "selected_search_effort_coverage": (
                float(np.count_nonzero(known_effort)) / float(max(1, selected.size))
            ),
            "selected_search_effort_mean": (
                float(np.mean(selected_search_effort[known_effort]))
                if known_effort.any() else 0.0
            ),
            **{
                f"selected_{key}": value
                for key, value in selected_exposures.items()
                if key != "rows"
            },
        }
        return selected

    def reweight_policy_targets_from_budget(
        self,
        *,
        nominal_simulations,
        min_budget_ratio,
        min_q_budget_ratio=None,
    ):
        """Idempotently apply completed-search policy weights to replay rows.

        Rows already ineligible for policy learning stay at zero until a valid
        reanalysis replaces their target. Unknown budget provenance preserves
        the current weight. Value/outcome weights are never changed here.
        """
        size = int(self.size)
        stats = dict(reweighted=0, masked=0, q_masked=0, policy_only=0, unknown=0)
        if size <= 0 or self._policy_sample_weights is None:
            return stats

        policy_weights = self._policy_sample_weights[:size]
        finite_weight = torch.isfinite(policy_weights)
        try:
            nominal = int(nominal_simulations)
            threshold = float(min_budget_ratio)
            q_threshold = threshold if min_q_budget_ratio is None else float(min_q_budget_ratio)
        except (TypeError, ValueError, OverflowError):
            return dict(stats, unknown=int(finite_weight.sum().item()))
        if nominal <= 0 or not np.isfinite(threshold) or not np.isfinite(q_threshold):
            return dict(stats, unknown=int(finite_weight.sum().item()))
        threshold = min(1.0, max(0.0, threshold))
        q_threshold = min(1.0, max(threshold, q_threshold))

        proven = self._policy_target_proven[:size]
        if bool(proven.any()):
            policy_weights[proven] = 1.0

        # Never double count inherited visits when the effective total exists.
        effective = self._search_simulations_effective[:size].to(dtype=torch.int64)
        fresh = self._search_simulations_fresh[:size].to(dtype=torch.int64)
        visits = self._search_visits[:size].to(dtype=torch.int64)
        effective_known = effective >= 0
        credit = self._search_visits_inherited_credit[:size].long().clamp_min(0)
        reconstructed = fresh + credit
        fresh_known = ~effective_known & (fresh >= 0) & (reconstructed <= _MAX_SEARCH_COUNT)
        legacy_known = ~(effective_known | fresh_known) & (visits > 0)
        known = effective_known | fresh_known | legacy_known
        actual = torch.where(
            effective_known,
            effective,
            torch.where(fresh_known, reconstructed, torch.where(legacy_known, visits, 0)),
        )
        actionable = finite_weight & known & ~proven
        unknown = finite_weight & ~known
        ratio = actual.to(dtype=torch.float64) / float(nominal)
        below_threshold = ratio < threshold
        masked_rows = actionable & below_threshold & (policy_weights > 0.0)
        reweighted_rows = actionable & ~below_threshold & (policy_weights > 0.0)
        if bool(masked_rows.any()):
            policy_weights[masked_rows] = 0.0
        desired = policy_weight_from_ratio(ratio, threshold).to(dtype=policy_weights.dtype)
        changed = reweighted_rows & (policy_weights != desired)
        if bool(changed.any()):
            policy_weights[changed] = desired[changed]

        # Clear every search-derived Q field for below-threshold rows, even if
        # policy learning was already disabled for that position.
        has_searched_q = (
            torch.isfinite(self._root_q_targets[:size]).reshape(size, -1).any(dim=1)
            | torch.isfinite(self._best_q_targets[:size]).reshape(size, -1).any(dim=1)
            | torch.isfinite(self._played_q_targets[:size]).reshape(size, -1).any(dim=1)
            | torch.isfinite(self._orig_q_targets[:size]).reshape(size, -1).any(dim=1)
            | torch.isfinite(self._search_q_deltas[:size]).reshape(size, -1).any(dim=1)
            | self._search_changed_top[:size]
        )
        below_q = ratio < q_threshold
        q_masked_rows = actionable & (below_q | (actual == 0)) & has_searched_q
        if bool(q_masked_rows.any()):
            self._root_q_targets[:size][q_masked_rows] = float('nan')
            self._best_q_targets[:size][q_masked_rows] = float('nan')
            self._played_q_targets[:size][q_masked_rows] = float('nan')
            self._orig_q_targets[:size][q_masked_rows] = float('nan')
            self._search_q_deltas[:size][q_masked_rows] = float('nan')
            self._search_changed_top[:size][q_masked_rows] = False

        return {
            'reweighted': int(reweighted_rows.sum().item()),
            'masked': int(masked_rows.sum().item()),
            'q_masked': int(q_masked_rows.sum().item()),
            'policy_only': int((reweighted_rows & below_q & (policy_weights > 0.0)).sum().item()),
            'unknown': int(unknown.sum().item()),
        }

    def apply_reanalysis(
        self,
        indices,
        policy_targets,
        metadata_rows,
        *,
        target_iteration,
        policy_budget_weighting_enabled=False,
        nominal_simulations=192,
        min_budget_ratio=0.60,
        min_q_budget_ratio=None,
        require_higher_effort=False,
        target_version=None,
    ):
        """Atomically replace search-derived fields while preserving game outcomes."""
        target_iteration = search_count(target_iteration)
        if target_iteration is None:
            raise ValueError("Reanalysis requires a non-negative int32 target iteration.")
        if target_version is not None:
            normalized_target_version = _coerce_version(target_version)
            if normalized_target_version == -1 and target_version != -1:
                raise ValueError("Reanalysis target version must be an int32 value or -1.")
            target_version = normalized_target_version
        indices = np.asarray(indices, dtype=np.int64).reshape(-1)
        if len(set(indices.tolist())) != int(indices.size):
            raise ValueError("Reanalysis indices must be unique.")
        if len(policy_targets) != int(indices.size) or len(metadata_rows) != int(indices.size):
            raise ValueError("Reanalysis payload lengths do not match selected indices.")
        self.last_reanalysis_apply_stats = {
            "submitted_rows": int(indices.size),
            "accepted_rows": 0,
            "accepted_indices": [],
            "skipped_not_higher_effort": 0,
            "accepted_search_effort_mean": 0.0,
            "accepted_search_effort_min": 0,
            "accepted_search_effort_max": 0,
        }
        prepared = []
        skipped_not_higher_effort = 0
        skipped_weaker_target = 0
        # Compare completed searches before acceptance filters. Otherwise losing
        # target support would hide precisely the unstable corrections we audit.
        old_corrections = set(self.select_policy_correction_audit_indices(indices, 0))
        correction_checks = []
        prior_reliable = (
            self._reliable_policy_target_mask_for_indices(torch.as_tensor(indices, dtype=torch.long))
            if require_higher_effort and indices.size else None
        )
        accepted_effort = []
        for row, (idx, target, metadata) in enumerate(zip(indices.tolist(), policy_targets, metadata_rows)):
            if idx < 0 or idx >= self.size:
                raise IndexError(f"Reanalysis index {idx} is outside active replay.")
            policy_indices, policy_values = target
            policy_indices = torch.as_tensor(policy_indices, device="cpu").reshape(-1)
            policy_values = torch.as_tensor(policy_values, device="cpu", dtype=torch.float32).reshape(-1)
            count = policy_indices.numel()
            if count != policy_values.numel():
                raise ValueError("Reanalysis action and probability counts must match.")
            if count <= 0:
                raise ValueError("Reanalysis policy target is empty.")
            if (
                policy_indices.dtype == torch.bool
                or policy_indices.is_floating_point()
                or policy_indices.is_complex()
            ):
                raise ValueError("Reanalysis action indices must be integers.")
            if not torch.isfinite(policy_values).all() or bool((policy_values < 0.0).any()):
                raise ValueError("Reanalysis policy probabilities must be finite and non-negative.")
            legal_count = int(self._legal_lengths[idx].item())
            legal = set(int(value) for value in self._legal_indices[idx, :legal_count].tolist())
            actions = set(policy_indices.tolist())
            if len(actions) != count:
                raise ValueError("Reanalysis policy contains duplicate actions.")
            if not actions.issubset(legal):
                raise ValueError("Reanalysis policy contains an illegal action index.")
            if count > self.max_policy_targets:
                # Legal move order is not probability order. Keep the winner
                # even when an older replay has a narrower support limit.
                count = self.max_policy_targets
                keep = policy_values.argsort(descending=True, stable=True)[:count]
                policy_indices, policy_values = policy_indices[keep], policy_values[keep]
            mass = float(policy_values.sum().item())
            if not math.isfinite(mass) or mass <= 0.0:
                raise ValueError("Reanalysis policy requires finite positive probability mass.")
            policy_indices = policy_indices.to(torch.int16)
            metadata = _reanalysis_metadata(metadata)
            prior_policy_weight = float(self._policy_sample_weights[idx].item())
            if idx in old_corrections:
                previous = self._policy_indices[idx, self._policy_values[idx].argmax()]
                same_move = bool(previous == policy_indices[policy_values.argmax()])
                old_q = float(self._root_q_targets[idx])
                new_q = metadata["root_q"]
                drift = (
                    abs(old_q - new_q)
                    if abs(old_q) <= 1.0 and math.isfinite(new_q)
                    else None
                )
                correction_checks.append((same_move, drift))
            completed = completed_search_count(
                metadata.get('simulations_used'), metadata.get('fresh_simulations_used'),
                metadata.get('inherited_visit_credit'),
            )
            if completed is not None:
                metadata['simulations_used'] = completed
            budget_ratio = None
            if policy_budget_weighting_enabled:
                actual_simulations = completed if completed is not None else metadata.get('search_visits')
                budget_ratio = teacher_budget_ratio(
                    actual_simulations,
                    nominal_simulations=nominal_simulations,
                    min_budget_ratio=min_budget_ratio,
                    policy_target_proven=bool(metadata.get("policy_target_proven", False)),
                )
                policy_weight = (
                    prior_policy_weight if budget_ratio is None
                    else policy_weight_from_ratio(budget_ratio, min_budget_ratio)
                )
            else:
                policy_weight = 1.0
            weak_teacher_target = mask_search_q(
                policy_weight, budget_ratio,
                min_budget_ratio if min_q_budget_ratio is None else min_q_budget_ratio,
            )
            policy_target_proven = bool(metadata.get("policy_target_proven", False))
            if bool(self._policy_target_proven[idx]) and not policy_target_proven:
                skipped_weaker_target += 1
                continue
            search_effort = _search_count_or_unknown(completed)
            prior_completed = completed_search_count(
                self._search_simulations_effective[idx].item(),
                self._search_simulations_fresh[idx].item(),
                self._search_visits_inherited_credit[idx].item(),
            )
            prior_efforts = (
                _search_count_or_unknown(prior_completed),
                int(self._search_budget_assigned[idx].item()),
            )
            known_prior_efforts = [effort for effort in prior_efforts if effort >= 0]
            old_effort = max(known_prior_efforts) if known_prior_efforts else _UNKNOWN_SEARCH_COUNT
            if require_higher_effort and not policy_target_proven and (
                search_effort <= 0
                or (old_effort >= 0 and search_effort <= old_effort)
            ):
                skipped_not_higher_effort += 1
                continue
            if require_higher_effort and not policy_target_proven and prior_policy_weight > 0.0:
                loses_q = math.isfinite(float(self._root_q_targets[idx])) and (
                    weak_teacher_target or not math.isfinite(metadata["root_q"])
                )
                loses_support = bool(prior_reliable[row]) and not bool(
                    self._reliable_policy_target_mask(policy_values[None], torch.tensor([count]))[0]
                )
                if loses_q or loses_support or policy_weight < prior_policy_weight:
                    skipped_weaker_target += 1
                    continue
            prepared.append((
                idx,
                policy_indices,
                policy_values / mass,
                metadata,
                float(policy_weight),
                policy_target_proven,
                weak_teacher_target,
            ))
            if search_effort >= 0:
                accepted_effort.append(int(search_effort))

        changed_targets = 0
        root_q_changes = []
        if prepared:
            self._ensure_sparse_storage_width(
                max(int(row[1].numel()) for row in prepared), 0
            )
        for (idx, policy_indices, policy_values, metadata, policy_weight,
             policy_target_proven, weak_teacher_target) in prepared:
            old_top = self._policy_indices[idx, self._policy_values[idx].argmax()]
            changed_targets += int(old_top != policy_indices[policy_values.argmax()])
            old_q = float(self._root_q_targets[idx])
            new_q = metadata["root_q"]
            if not weak_teacher_target and math.isfinite(old_q) and math.isfinite(new_q):
                root_q_changes.append(abs(old_q - new_q))
            count = int(policy_indices.numel())
            self._policy_indices[idx].fill_(-1)
            self._policy_values[idx].zero_()
            self._policy_indices[idx, :count].copy_(policy_indices)
            self._policy_values[idx, :count].copy_(policy_values.to(self._policy_values.dtype))
            self._policy_lengths[idx] = count
            self._policy_sample_weights[idx] = float(policy_weight)
            self._policy_target_proven[idx] = bool(policy_target_proven)
            self._root_q_targets[idx] = math.nan if weak_teacher_target else new_q
            self._best_q_targets[idx] = math.nan if weak_teacher_target else metadata["best_q"]
            self._played_q_targets[idx] = math.nan
            self._orig_q_targets[idx] = math.nan if weak_teacher_target else metadata["orig_q"]
            self._policy_kld_targets[idx] = metadata["policy_kld"]
            self._search_changed_top[idx] = not weak_teacher_target and metadata["search_changed_top"]
            self._search_q_deltas[idx] = math.nan if weak_teacher_target else metadata["search_q_delta"]
            self._search_visits[idx] = metadata["search_visits"]
            # A reanalyzed policy supersedes the old search target. When the
            # producer lacks explicit accounting, clear provenance to unknown
            # rather than attributing the previous search to the new target.
            self._search_budget_assigned[idx] = _search_count_or_unknown(
                metadata.get("simulation_budget")
            )
            self._search_simulations_effective[idx] = _search_count_or_unknown(
                metadata.get("simulations_used")
            )
            self._search_simulations_fresh[idx] = _search_count_or_unknown(
                metadata.get("fresh_simulations_used")
            )
            self._search_visits_inherited_credit[idx] = _search_count_or_unknown(
                metadata.get("inherited_visit_credit")
            )
            self._policy_target_iterations[idx] = int(target_iteration)
            self._last_reanalysis_iterations[idx] = int(target_iteration)
            self._reanalysis_counts[idx] = min(255, int(self._reanalysis_counts[idx].item()) + 1)
            self._policy_gaps[idx] = float("nan")
            self._target_versions[idx] = -1 if target_version is None else int(target_version)
        self.last_reanalysis_apply_stats = {
            "submitted_rows": int(indices.size),
            "accepted_rows": int(len(prepared)),
            "accepted_indices": [int(row[0]) for row in prepared],
            "correction_checks": correction_checks,
            "changed_targets": changed_targets,
            "root_q_abs_change_sum": sum(root_q_changes),
            "root_q_comparisons": len(root_q_changes),
            "skipped_not_higher_effort": int(skipped_not_higher_effort),
            "skipped_weaker_target": skipped_weaker_target,
            "accepted_search_effort_mean": (
                float(np.mean(accepted_effort)) if accepted_effort else 0.0
            ),
            "accepted_search_effort_min": min(accepted_effort) if accepted_effort else 0,
            "accepted_search_effort_max": max(accepted_effort) if accepted_effort else 0,
        }
        return len(prepared)

    def _record_sample_age_stats(self, indices):
        if self._insertion_iterations is None:
            self.last_sample_ages = np.empty(0, dtype=np.float32)
            self.last_sample_age_stats = {}
            return
        indices = np.asarray(indices, dtype=np.int64)
        if indices.size <= 0:
            self.last_sample_ages = np.empty(0, dtype=np.float32)
            self.last_sample_age_stats = {}
            return

        idx = torch.as_tensor(indices, dtype=torch.long)
        inserted = self._insertion_iterations[idx].to(dtype=torch.float32).cpu().numpy()
        ages = np.maximum(0.0, float(self.current_iteration) - inserted).astype(np.float32, copy=False)
        self.last_sample_ages = ages
        self.last_sample_age_stats = {
            "avg": float(np.mean(ages)),
            "p10": float(np.percentile(ages, 10)),
            "p50": float(np.percentile(ages, 50)),
            "p90": float(np.percentile(ages, 90)),
        }

    def resize(self, new_max_size):
        new_max_size = max(1, int(new_max_size))
        if new_max_size == self.max_size:
            return False

        if self._boards is None:
            self.max_size = new_max_size
            self.size = min(self.size, self.max_size)
            self.position = min(self.position, max(0, self.max_size - 1))
            self._scratch = {}
            return True

        # Sample batches are disposable views into this buffer's reusable
        # scratch storage. Drop cached shapes before allocating replacement
        # replay tensors, so a resize does not retain old training batches for
        # the duration of the copy.
        self._scratch = {}

        old_size = int(self.size)
        keep_size = min(old_size, new_max_size)
        self.total_resize_dropped_positions += max(0, old_size - keep_size)
        ordered_indices = self._ordered_indices_oldest_to_newest()
        keep_indices = self._select_resize_keep_indices(ordered_indices, keep_size)

        old_boards = self._boards
        old_values = self._values
        old_policy_indices = self._policy_indices
        old_policy_values = self._policy_values
        old_policy_lengths = self._policy_lengths
        old_legal_indices = self._legal_indices
        old_legal_lengths = self._legal_lengths
        old_importance = self._importance
        old_policy_sample_weights = self._policy_sample_weights
        old_value_sample_weights = self._value_sample_weights
        old_moves_left = self._moves_left
        old_insertion_iterations = self._insertion_iterations
        old_source_codes = self._source_codes
        old_root_q_targets = self._root_q_targets
        old_search_changed_top = self._search_changed_top
        old_search_q_deltas = self._search_q_deltas
        old_best_q_targets = self._best_q_targets
        old_played_q_targets = self._played_q_targets
        old_orig_q_targets = self._orig_q_targets
        old_policy_kld_targets = self._policy_kld_targets
        old_search_visits = self._search_visits
        old_search_budget_assigned = self._search_budget_assigned
        old_search_simulations_effective = self._search_simulations_effective
        old_search_simulations_fresh = self._search_simulations_fresh
        old_search_visits_inherited_credit = self._search_visits_inherited_credit
        old_game_ids = self._game_ids
        old_game_ply_indices = self._game_ply_indices
        old_regret_targets = self._regret_targets
        old_archive_ids = self._archive_ids
        old_policy_target_iterations = self._policy_target_iterations
        old_last_reanalysis_iterations = self._last_reanalysis_iterations
        old_reanalysis_counts = self._reanalysis_counts
        old_policy_gaps = self._policy_gaps
        old_training_exposures = self._training_exposures
        old_reply_action_indices = self._reply_action_indices
        old_reply_targets = self._reply_targets
        old_policy_target_proven = self._policy_target_proven
        old_actor_top_indices = self._actor_top_indices
        old_actor_top_probs = self._actor_top_probs
        old_actor_versions = self._actor_versions
        old_target_versions = self._target_versions
        old_fens = self._fens
        old_history_fens = self._history_fens

        board_dtype = old_boards.dtype
        probs_dtype = old_policy_values.dtype

        self.max_size = new_max_size
        if self._board_storage_format == _COMPACT_BOARD_STORAGE_PACKED_V1:
            self._boards = torch.empty(
                (self.max_size, self._packed_board_width), dtype=board_dtype
            )
        else:
            board_shape = tuple(old_boards.shape[1:])
            self._boards = torch.empty((self.max_size, *board_shape), dtype=board_dtype)
        self._values = torch.empty((self.max_size, 1), dtype=old_values.dtype)
        self._policy_indices = torch.full(
            (self.max_size, old_policy_indices.shape[1]),
            -1,
            dtype=old_policy_indices.dtype,
        )
        self._policy_values = torch.zeros(
            (self.max_size, old_policy_values.shape[1]),
            dtype=probs_dtype,
        )
        self._policy_lengths = torch.zeros((self.max_size,), dtype=old_policy_lengths.dtype)
        self._legal_indices = torch.full(
            (self.max_size, old_legal_indices.shape[1]),
            -1,
            dtype=old_legal_indices.dtype,
        )
        self._legal_lengths = torch.zeros((self.max_size,), dtype=old_legal_lengths.dtype)
        self._importance = torch.zeros((self.max_size,), dtype=old_importance.dtype)
        self._policy_sample_weights = torch.ones((self.max_size,), dtype=old_policy_sample_weights.dtype)
        self._value_sample_weights = torch.ones((self.max_size,), dtype=old_value_sample_weights.dtype)
        self._moves_left = torch.full((self.max_size, 1), -1.0, dtype=old_moves_left.dtype)
        self._insertion_iterations = torch.zeros((self.max_size,), dtype=old_insertion_iterations.dtype)
        self._source_codes = torch.zeros((self.max_size,), dtype=old_source_codes.dtype)
        self._root_q_targets = torch.full((self.max_size, 1), float("nan"), dtype=torch.float32)
        self._search_changed_top = torch.zeros((self.max_size,), dtype=torch.bool)
        self._search_q_deltas = torch.full((self.max_size,), float("nan"), dtype=torch.float32)
        self._best_q_targets = torch.full((self.max_size, 1), float("nan"), dtype=torch.float32)
        self._played_q_targets = torch.full((self.max_size, 1), float("nan"), dtype=torch.float32)
        self._orig_q_targets = torch.full((self.max_size, 1), float("nan"), dtype=torch.float32)
        self._policy_kld_targets = torch.full((self.max_size,), float("nan"), dtype=torch.float32)
        self._search_visits = torch.zeros((self.max_size,), dtype=torch.int32)
        self._search_budget_assigned = torch.full(
            (self.max_size,), _UNKNOWN_SEARCH_COUNT, dtype=torch.int32
        )
        self._search_simulations_effective = torch.full(
            (self.max_size,), _UNKNOWN_SEARCH_COUNT, dtype=torch.int32
        )
        self._search_simulations_fresh = torch.full(
            (self.max_size,), _UNKNOWN_SEARCH_COUNT, dtype=torch.int32
        )
        self._search_visits_inherited_credit = torch.full(
            (self.max_size,), _UNKNOWN_SEARCH_COUNT, dtype=torch.int32
        )
        self._game_ids = torch.full((self.max_size,), -1, dtype=torch.int64)
        self._game_ply_indices = torch.full((self.max_size,), -1, dtype=torch.int16)
        self._regret_targets = torch.full((self.max_size,), float("nan"), dtype=torch.float32)
        self._archive_ids = torch.full((self.max_size,), -1, dtype=torch.int64)
        self._policy_target_iterations = torch.zeros((self.max_size,), dtype=torch.int32)
        self._last_reanalysis_iterations = torch.zeros((self.max_size,), dtype=torch.int32)
        self._reanalysis_counts = torch.zeros((self.max_size,), dtype=torch.uint8)
        self._policy_gaps = torch.full((self.max_size,), float("nan"), dtype=torch.float32)
        self._training_exposures = torch.zeros((self.max_size,), dtype=torch.int32)
        self._reply_action_indices = torch.full((self.max_size,), -1, dtype=torch.int16)
        self._reply_targets = torch.full((self.max_size,), -1, dtype=torch.int16)
        self._policy_target_proven = torch.zeros((self.max_size,), dtype=torch.bool)
        self._actor_top_indices = torch.full((self.max_size,), -1, dtype=torch.int16)
        self._actor_top_probs = torch.full((self.max_size,), float("nan"), dtype=torch.float16)
        self._actor_versions = torch.full((self.max_size,), -1, dtype=torch.int32)
        self._target_versions = torch.full((self.max_size,), -1, dtype=torch.int32)
        self._fens = [None] * self.max_size if self.store_hard_positions else []
        self._history_fens = [None] * self.max_size if self.store_hard_positions else []

        if keep_size > 0:
            idx = torch.as_tensor(keep_indices, dtype=torch.long)

            def gather_into(destination, source):
                # Advanced indexing (`source[idx]`) allocates another full
                # selected tensor. Write the gather straight into the new
                # storage instead to avoid that resize-time memory spike.
                torch.index_select(
                    source,
                    0,
                    idx,
                    out=destination[:keep_size],
                )

            gather_into(self._boards, old_boards)
            gather_into(self._values, old_values)
            gather_into(self._policy_indices, old_policy_indices)
            gather_into(self._policy_values, old_policy_values)
            gather_into(self._policy_lengths, old_policy_lengths)
            gather_into(self._legal_indices, old_legal_indices)
            gather_into(self._legal_lengths, old_legal_lengths)
            gather_into(self._importance, old_importance)
            gather_into(self._policy_sample_weights, old_policy_sample_weights)
            gather_into(self._value_sample_weights, old_value_sample_weights)
            gather_into(self._moves_left, old_moves_left)
            gather_into(self._insertion_iterations, old_insertion_iterations)
            gather_into(self._source_codes, old_source_codes)
            gather_into(self._root_q_targets, old_root_q_targets)
            gather_into(self._search_changed_top, old_search_changed_top)
            gather_into(self._search_q_deltas, old_search_q_deltas)
            gather_into(self._best_q_targets, old_best_q_targets)
            gather_into(self._played_q_targets, old_played_q_targets)
            gather_into(self._orig_q_targets, old_orig_q_targets)
            gather_into(self._policy_kld_targets, old_policy_kld_targets)
            gather_into(self._search_visits, old_search_visits)
            gather_into(self._search_budget_assigned, old_search_budget_assigned)
            gather_into(self._search_simulations_effective, old_search_simulations_effective)
            gather_into(self._search_simulations_fresh, old_search_simulations_fresh)
            gather_into(self._search_visits_inherited_credit, old_search_visits_inherited_credit)
            gather_into(self._game_ids, old_game_ids)
            gather_into(self._game_ply_indices, old_game_ply_indices)
            gather_into(self._regret_targets, old_regret_targets)
            gather_into(self._archive_ids, old_archive_ids)
            gather_into(self._policy_target_iterations, old_policy_target_iterations)
            gather_into(self._last_reanalysis_iterations, old_last_reanalysis_iterations)
            gather_into(self._reanalysis_counts, old_reanalysis_counts)
            gather_into(self._policy_gaps, old_policy_gaps)
            gather_into(self._training_exposures, old_training_exposures)
            gather_into(self._reply_action_indices, old_reply_action_indices)
            gather_into(self._reply_targets, old_reply_targets)
            gather_into(self._policy_target_proven, old_policy_target_proven)
            gather_into(self._actor_top_indices, old_actor_top_indices)
            gather_into(self._actor_top_probs, old_actor_top_probs)
            gather_into(self._actor_versions, old_actor_versions)
            gather_into(self._target_versions, old_target_versions)
            if self.store_hard_positions:
                for dst_idx, src_idx in enumerate(keep_indices):
                    self._fens[dst_idx] = old_fens[int(src_idx)]
                    self._history_fens[dst_idx] = old_history_fens[int(src_idx)]

        self.size = keep_size
        self.position = 0 if keep_size >= self.max_size else keep_size
        self._scratch = {}
        return True

    def storage_rotation_stats(self):
        """Return exact FIFO/resize losses accumulated by this buffer."""
        tensor_storage_bytes = sum(
            int(getattr(self, field).untyped_storage().nbytes())
            for field in _REPLAY_TENSOR_FIELDS
            if torch.is_tensor(getattr(self, field))
        )
        return {
            "overwritten_positions": int(self.total_overwritten_positions),
            "resize_dropped_positions": int(self.total_resize_dropped_positions),
            "history_integrity_dropped_positions": int(
                self.history_integrity_dropped_positions
            ),
            "tensor_storage_bytes": int(tensor_storage_bytes),
            "evicted_positions": int(
                self.total_overwritten_positions + self.total_resize_dropped_positions
            ),
        }

    def quality_stats(self, recent_window_fraction=None):
        """Return cheap aggregate stats describing replay target quality."""
        stats = {
            "size": int(self.size),
            "capacity": int(self.max_size),
            "fill_rate": float(self.size) / float(max(1, self.max_size)),
            "replay_search_budget_provenance_rows": 0,
            "replay_search_budget_provenance_coverage": 0.0,
            "replay_search_budget_provenance_partial_rows": 0,
            "replay_search_budget_accounting_mismatch_rows": 0,
            "replay_search_budget_assigned_sum": 0,
            "replay_search_simulations_effective_sum": 0,
            "replay_search_simulations_fresh_sum": 0,
            "replay_search_visits_inherited_credit_sum": 0,
            "replay_search_budget_assigned_mean": 0.0,
            "replay_search_simulations_effective_mean": 0.0,
            "replay_search_simulations_fresh_mean": 0.0,
            "replay_search_visits_inherited_credit_mean": 0.0,
            **self.storage_rotation_stats(),
        }
        if self.size <= 0 or self._boards is None:
            return stats

        provenance = (
            self._search_budget_assigned[:self.size],
            self._search_simulations_effective[:self.size],
            self._search_simulations_fresh[:self.size],
            self._search_visits_inherited_credit[:self.size],
        )
        known_fields = tuple(field >= 0 for field in provenance)
        provenance_known = known_fields[0]
        provenance_any_known = known_fields[0]
        for field_known in known_fields[1:]:
            provenance_known = provenance_known & field_known
            provenance_any_known = provenance_any_known | field_known
        provenance_rows = int(provenance_known.sum().item())
        partial_rows = int((provenance_any_known & ~provenance_known).sum().item())
        mismatch_mask = provenance_known & (
            provenance[1].to(dtype=torch.int64)
            != provenance[2].to(dtype=torch.int64)
            + provenance[3].to(dtype=torch.int64)
        )
        stats.update({
            "replay_search_budget_provenance_rows": provenance_rows,
            "replay_search_budget_provenance_coverage": (
                float(provenance_rows) / float(self.size)
            ),
            "replay_search_budget_provenance_partial_rows": partial_rows,
            "replay_search_budget_accounting_mismatch_rows": int(
                mismatch_mask.sum().item()
            ),
        })
        provenance_names = (
            "replay_search_budget_assigned",
            "replay_search_simulations_effective",
            "replay_search_simulations_fresh",
            "replay_search_visits_inherited_credit",
        )
        if provenance_rows > 0:
            for name, field in zip(provenance_names, provenance):
                known_values = field[provenance_known].to(dtype=torch.int64)
                total = int(known_values.sum().item())
                stats[f"{name}_sum"] = total
                stats[f"{name}_mean"] = float(total) / float(provenance_rows)

        values = self._values[:self.size].reshape(-1).float()
        policy_lengths = self._policy_lengths[:self.size].to(dtype=torch.float32)
        reliable_policy_targets = torch.zeros(self.size, dtype=torch.bool)
        for start in range(0, self.size, 8192):
            stop = min(self.size, start + 8192)
            reliable_policy_targets[start:stop] = self._reliable_policy_target_mask(
                self._policy_values[start:stop],
                self._policy_lengths[start:stop],
            )
        policy_weights = self._policy_sample_weights[:self.size].float()
        value_weights = self._value_sample_weights[:self.size].float()
        importance = self._importance[:self.size].float()
        root_q_targets = self._root_q_targets[:self.size].reshape(-1).float()
        root_q_mask = torch.isfinite(root_q_targets)
        best_q_targets = self._best_q_targets[:self.size].reshape(-1).float()
        best_q_mask = torch.isfinite(best_q_targets)
        played_q_targets = self._played_q_targets[:self.size].reshape(-1).float()
        played_q_mask = torch.isfinite(played_q_targets)
        orig_q_targets = self._orig_q_targets[:self.size].reshape(-1).float()
        orig_q_mask = torch.isfinite(orig_q_targets)
        policy_kld_targets = self._policy_kld_targets[:self.size].float()
        policy_kld_mask = torch.isfinite(policy_kld_targets)
        deblunder_mask = value_weights < 0.999
        search_changed_top = self._search_changed_top[:self.size]
        search_q_deltas = self._search_q_deltas[:self.size].float()
        policy_rows_mask = policy_weights > 0.0
        correction_mask = (
            policy_rows_mask
            & search_changed_top
            & torch.isfinite(search_q_deltas)
            & (search_q_deltas > USEFUL_SEARCH_Q_DELTA_MIN)
            & reliable_policy_targets
        )
        source_codes = self._source_codes[:self.size].to(dtype=torch.int16)
        finite_value_mask = torch.isfinite(values)
        finite_value_count = int(finite_value_mask.sum().item())
        valid_values = values[finite_value_mask]
        decisive_mask = finite_value_mask & (
            torch.abs(values) > float(self.decisive_value_epsilon)
        )
        draw_mask = finite_value_mask & ~decisive_mask
        positive_mask = values > float(self.value_balance_epsilon)
        negative_mask = values < -float(self.value_balance_epsilon)
        neutral_mask = finite_value_mask & ~(positive_mask | negative_mask)

        def _safe_mean(tensor):
            if tensor.numel() <= 0:
                return 0.0
            return float(tensor.mean().item())

        def _safe_std(tensor):
            if tensor.numel() <= 0:
                return 0.0
            return float(tensor.std(unbiased=False).item())

        def _safe_quantile(tensor, q):
            if tensor.numel() <= 0:
                return 0.0
            try:
                return float(torch.quantile(tensor.float(), float(q)).item())
            except Exception:
                return float(np.quantile(tensor.float().cpu().numpy(), float(q)))

        stats.update({
            "value_target_coverage": float(finite_value_count) / float(self.size),
            "value_target_unknown_fraction": (
                float(self.size - finite_value_count) / float(self.size)
            ),
            "decisive_fraction": (
                float(decisive_mask.sum().item()) / float(finite_value_count)
                if finite_value_count else 0.0
            ),
            "draw_fraction": (
                float(draw_mask.sum().item()) / float(finite_value_count)
                if finite_value_count else 0.0
            ),
            "value_mean": _safe_mean(valid_values),
            "value_std": _safe_std(valid_values),
            "value_positive_fraction": (
                float(positive_mask.sum().item()) / float(finite_value_count)
                if finite_value_count else 0.0
            ),
            "value_neutral_fraction": (
                float(neutral_mask.sum().item()) / float(finite_value_count)
                if finite_value_count else 0.0
            ),
            "value_negative_fraction": (
                float(negative_mask.sum().item()) / float(finite_value_count)
                if finite_value_count else 0.0
            ),
            "policy_weight_mean": _safe_mean(policy_weights),
            "policy_weight_p10": _safe_quantile(policy_weights, 0.10),
            "policy_weight_low_fraction": float((policy_weights < 0.75).float().mean().item()),
            "policy_weight_zero_fraction": float((policy_weights == 0.0).float().mean().item()),
            "value_weight_mean": _safe_mean(value_weights),
            "root_q_coverage": float(root_q_mask.float().mean().item()),
            "root_q_mean": _safe_mean(root_q_targets[root_q_mask]),
            "root_q_std": _safe_std(root_q_targets[root_q_mask]),
            "best_q_coverage": float(best_q_mask.float().mean().item()),
            "best_q_mean": _safe_mean(best_q_targets[best_q_mask]),
            "played_q_coverage": float(played_q_mask.float().mean().item()),
            "orig_q_coverage": float(orig_q_mask.float().mean().item()),
            "policy_kld_coverage": float(policy_kld_mask.float().mean().item()),
            "policy_kld_mean": _safe_mean(policy_kld_targets[policy_kld_mask]),
            "deblunder_value_fraction": float(deblunder_mask.float().mean().item()),
            "value_weight_p10": _safe_quantile(value_weights, 0.10),
            "value_weight_low_fraction": float((value_weights < 0.75).float().mean().item()),
            "policy_target_len_mean": _safe_mean(policy_lengths),
            "policy_target_len_p90": _safe_quantile(policy_lengths, 0.90),
            "importance_mean": _safe_mean(importance),
            "importance_p90": _safe_quantile(importance, 0.90),
            "policy_correction_fraction": (
                float(correction_mask.sum().item()) / float(max(1, policy_rows_mask.sum().item()))
            ),
            "policy_correction_q_delta_mean": _safe_mean(search_q_deltas[correction_mask]),
            "policy_correction_weight_share": (
                float(policy_weights[correction_mask].sum().item())
                / max(1e-8, float(policy_weights.sum().item()))
            ),
        })
        policy_weight_total = max(1e-8, float(policy_weights.sum().item()))
        source_counts = {}
        source_policy_weight_sums = {}
        for source_code, source_label in REPLAY_SOURCE_LABELS.items():
            source_mask = source_codes == int(source_code)
            source_count = int(source_mask.sum().item())
            source_policy_weight_sum = float(policy_weights[source_mask].sum().item()) if source_count > 0 else 0.0
            source_counts[source_label] = source_count
            source_policy_weight_sums[source_label] = source_policy_weight_sum
            stats[f"source_{source_label}_fraction"] = float(source_count) / float(self.size)
            stats[f"source_{source_label}_policy_weight_share"] = source_policy_weight_sum / policy_weight_total
        stats["source_counts"] = source_counts
        stats["source_policy_weight_sums"] = source_policy_weight_sums

        policy_values = self._policy_values[:self.size].float()
        if policy_values.numel() > 0:
            valid_mask = self._policy_indices[:self.size] >= 0
            probs = torch.where(valid_mask, torch.clamp(policy_values, min=0.0), torch.zeros_like(policy_values))
            entropy = -(probs * torch.log(torch.clamp(probs, min=1e-12))).sum(dim=1)
            top1 = probs.max(dim=1).values
            non_empty = policy_lengths > 0
            topk_count = min(3, int(probs.shape[1])) if probs.dim() == 2 else 0
            top3 = (
                torch.topk(probs, k=topk_count, dim=1).values.sum(dim=1)
                if topk_count > 0
                else torch.zeros_like(top1)
            )
            entropy_mean = _safe_mean(entropy[non_empty])
            stats["policy_target_entropy_mean"] = _safe_mean(entropy[non_empty])
            stats["policy_target_top1_prob_mean"] = _safe_mean(top1[non_empty])
            stats["policy_target_top3_prob_mean"] = _safe_mean(top3[non_empty])
            stats["policy_target_effective_moves"] = float(np.exp(entropy_mean)) if entropy_mean > 0.0 else 0.0
        else:
            stats["policy_target_entropy_mean"] = 0.0
            stats["policy_target_top1_prob_mean"] = 0.0
            stats["policy_target_top3_prob_mean"] = 0.0
            stats["policy_target_effective_moves"] = 0.0

        recent_fraction = (
            self.recent_window_fraction
            if recent_window_fraction is None
            else max(0.01, min(1.0, float(recent_window_fraction)))
        )
        recent_count = max(1, int(round(float(self.size) * float(recent_fraction))))
        recent_indices = self._ordered_indices_oldest_to_newest()[-recent_count:]
        if recent_indices.size > 0:
            idx = torch.as_tensor(recent_indices, dtype=torch.long)
            recent_values = self._values[idx].reshape(-1).float()
            recent_finite_mask = torch.isfinite(recent_values)
            recent_finite_count = int(recent_finite_mask.sum().item())
            recent_valid_values = recent_values[recent_finite_mask]
            recent_decisive = recent_finite_mask & (
                torch.abs(recent_values) > float(self.decisive_value_epsilon)
            )
            recent_positive = recent_values > float(self.value_balance_epsilon)
            recent_negative = recent_values < -float(self.value_balance_epsilon)
            recent_neutral = recent_finite_mask & ~(recent_positive | recent_negative)
            recent_weights = self._policy_sample_weights[idx].float()
            stats.update({
                "recent_count": int(recent_indices.size),
                "recent_value_target_coverage": (
                    float(recent_finite_count) / float(recent_indices.size)
                ),
                "recent_value_target_unknown_fraction": (
                    float(recent_indices.size - recent_finite_count)
                    / float(recent_indices.size)
                ),
                "recent_decisive_fraction": (
                    float(recent_decisive.sum().item()) / float(recent_finite_count)
                    if recent_finite_count else 0.0
                ),
                "recent_draw_fraction": (
                    float((recent_finite_mask & ~recent_decisive).sum().item())
                    / float(recent_finite_count)
                    if recent_finite_count else 0.0
                ),
                "recent_value_mean": _safe_mean(recent_valid_values),
                "recent_value_std": _safe_std(recent_valid_values),
                "recent_value_positive_fraction": (
                    float(recent_positive.sum().item()) / float(recent_finite_count)
                    if recent_finite_count else 0.0
                ),
                "recent_value_neutral_fraction": (
                    float(recent_neutral.sum().item()) / float(recent_finite_count)
                    if recent_finite_count else 0.0
                ),
                "recent_value_negative_fraction": (
                    float(recent_negative.sum().item()) / float(recent_finite_count)
                    if recent_finite_count else 0.0
                ),
                "recent_policy_weight_mean": _safe_mean(recent_weights),
            })
        return stats

    def __len__(self):
        return self.size
