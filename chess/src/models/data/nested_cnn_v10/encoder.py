"""Input contract for the nested CNN v10 chess model."""

from __future__ import annotations

ENCODER_ID = "planes_history_v2"
POLICY_CODEC_ID = "lc0_1858_v1"
PLANES_PER_POSITION = 13
REPETITION_PLANE_OFFSET = 12
CURRENT_METADATA_PLANES = 7
CASTLING_RIGHTS_PLANES = 4
EN_PASSANT_PLANE_OFFSET = CASTLING_RIGHTS_PLANES
CURRENT_ATTACK_PLANES = 4
CURRENT_BASE_POSITION_PLANES = (
    PLANES_PER_POSITION + CURRENT_METADATA_PLANES + CURRENT_ATTACK_PLANES
)
CURRENT_ATTACK_OFFSET = PLANES_PER_POSITION + CURRENT_METADATA_PLANES
CURRENT_EXTRA_OFFSET = CURRENT_BASE_POSITION_PLANES
CURRENT_EXTRA_PLANES = 8
OWN_OCCUPANCY_OFFSET = CURRENT_EXTRA_OFFSET
ENEMY_OCCUPANCY_OFFSET = CURRENT_EXTRA_OFFSET + 1
CHECKER_SOURCES_OFFSET = CURRENT_EXTRA_OFFSET + 2
MATERIAL_BALANCE_OFFSET = CURRENT_EXTRA_OFFSET + 3
MATERIAL_BALANCE_PLANES = 5
CURRENT_POSITION_PLANES = CURRENT_BASE_POSITION_PLANES + CURRENT_EXTRA_PLANES
HALFMOVE_CLOCK_OFFSET = 5
REPETITION_PLANE_MODE_UNKNOWN = "unknown"
REPETITION_PLANE_MODE_EXACT = "exact"
REPETITION_PLANE_MODES = frozenset(
    {REPETITION_PLANE_MODE_UNKNOWN, REPETITION_PLANE_MODE_EXACT}
)


def CURRENT_METADATA_START(history_positions: int) -> int:
    """Return the first current-position metadata plane in a history tensor."""
    history_positions = int(history_positions)
    if history_positions < 0:
        raise ValueError("history_positions must be nonnegative")
    return PLANES_PER_POSITION * (history_positions + 1)


def current_attack_plane_start(history_positions: int) -> int:
    """Return the first current attack plane in a history tensor."""
    history_positions = int(history_positions)
    if history_positions < 0:
        raise ValueError("history_positions must be nonnegative")
    return PLANES_PER_POSITION * history_positions + CURRENT_ATTACK_OFFSET


def history_positions_from_input_planes(planes: int) -> int:
    """Decode v10 tensor width; reject the previous 128-plane profile."""
    planes = int(planes)
    history_and_current = planes - CURRENT_POSITION_PLANES
    if history_and_current < 0 or history_and_current % PLANES_PER_POSITION:
        raise ValueError(
            f"Invalid v10 input plane count {planes}; expected 32 + 13*history_positions"
        )
    return history_and_current // PLANES_PER_POSITION


def normalize_repetition_plane_mode(mode=None) -> str:
    """Normalize the v10 repetition feature contract, defaulting to legacy-safe unknown."""
    normalized = str(mode or REPETITION_PLANE_MODE_UNKNOWN).strip().lower()
    if normalized not in REPETITION_PLANE_MODES:
        raise ValueError(
            "repetition_plane_mode must be 'unknown' or 'exact', "
            f"got {mode!r}"
        )
    return normalized


def resolve_repetition_plane_mode(model_spec=None, model_config=None) -> str:
    """Resolve how a checkpoint was trained to interpret repetition planes.

    A checkpoint model_spec takes precedence over the active runtime config.
    Missing metadata in historical v10 specs means unknown, matching the old
    compact-PGN training pipeline which did not persist repetition provenance.
    """
    input_spec = (
        model_spec.get("input_spec", {})
        if isinstance(model_spec, dict)
        else {}
    ) or {}
    if isinstance(model_spec, dict) and isinstance(input_spec, dict):
        return normalize_repetition_plane_mode(
            input_spec.get("repetition_plane_mode", REPETITION_PLANE_MODE_UNKNOWN)
        )
    model_config = model_config if isinstance(model_config, dict) else {}
    return normalize_repetition_plane_mode(
        model_config.get("repetition_plane_mode", REPETITION_PLANE_MODE_UNKNOWN)
    )


def repetition_count_for_mode(mode, exact_count):
    """Return a count only when the checkpoint was explicitly trained on it."""
    mode = normalize_repetition_plane_mode(mode)
    return exact_count if mode == REPETITION_PLANE_MODE_EXACT else None


def input_planes(history_positions: int) -> int:
    history_positions = int(history_positions)
    if history_positions < 0:
        raise ValueError("history_positions must be nonnegative")
    return PLANES_PER_POSITION * history_positions + CURRENT_POSITION_PLANES


def encode(
    board,
    flip_perspective=None,
    dtype=None,
    *,
    out=None,
    repetition_count=None,
):
    """Encode one board as 13 state, 7 metadata, 4 attack and 8 tactical planes.

    A repetition count is the number of *previous* occurrences of this exact
    position, clipped to [0, 2]. Pass ``None`` when its provenance is unknown;
    the repetition plane is then filled with -1.
    """
    from src.models.data.nested_cnn_v10.helpers import board_to_tensor

    kwargs = {"flip_perspective": flip_perspective, "repetition_count": repetition_count}
    if dtype is not None:
        kwargs["dtype"] = dtype
    if out is not None:
        kwargs["out"] = out
    return board_to_tensor(board, **kwargs)


def encode_pair(board, dtype=None, *, repetition_count=None):
    """Encode one board from both player POVs."""
    from src.models.data.nested_cnn_v10.helpers import board_to_tensor_pair

    kwargs = {"repetition_count": repetition_count}
    if dtype is not None:
        kwargs["dtype"] = dtype
    return board_to_tensor_pair(board, **kwargs)


def encode_history_pair(board, dtype=None, *, repetition_count=None):
    """Encode both 13-plane history frames, omitting current-only features.

    White is returned first and black second. This is the compact frame
    contract used by MCTS history caches; callers needing the complete current
    input should continue to use :func:`encode_pair`.
    """
    from src.models.data.nested_cnn_v10.helpers import board_to_history_tensor_pair

    kwargs = {"repetition_count": repetition_count}
    if dtype is not None:
        kwargs["dtype"] = dtype
    return board_to_history_tensor_pair(board, **kwargs)


def encode_history(
    current_board,
    history_boards=(),
    history_positions=0,
    *,
    repetition_counts=None,
    flip_perspective=None,
    dtype=None,
):
    """Encode chronological history and the 32-plane current frame.

    ``repetition_counts`` corresponds to ``history_boards`` followed by the
    current board. Unknown values must be ``None`` and are represented by -1.
    History frames are oldest first and contain only their 12 piece planes and
    repetition plane. The current frame has seven metadata, four native attack,
    and eight native occupancy/check/material planes after its 13 state planes.
    """
    from src.models.data.nested_cnn_v10.helpers import encode_history

    kwargs = {
        "repetition_counts": repetition_counts,
        "flip_perspective": flip_perspective,
    }
    if dtype is not None:
        kwargs["dtype"] = dtype
    return encode_history(
        current_board,
        history_boards=history_boards,
        history_positions=history_positions,
        **kwargs,
    )


def stack_history(current_tensor, history_tensors, history_positions, dtype=None):
    """Stack 13-plane history frames with the current 32-plane v10 frame."""
    from src.models.data.nested_cnn_v10.helpers import stack_encoded_history

    return stack_encoded_history(
        current_tensor,
        history_tensors,
        history_positions,
        dtype=dtype,
    )

