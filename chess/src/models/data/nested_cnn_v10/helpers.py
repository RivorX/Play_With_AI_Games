"""CNN v10 board tensor construction.

Channel layout for a single board (32 x 8 x 8):
  0:6   POV own pieces, P/N/B/R/Q/K
  6:12  opponent pieces, P/N/B/R/Q/K
  12    previous occurrences of this position (0, 0.5, 1); -1 if unknown
  13:17 current side castling rights, K/Q then opponent K/Q (constant planes)
  17    en-passant target square
  18    halfmove clock clipped at 150 and normalized by 150
  19    constant all-one board extent plane
  20    own geometric attacks
  21    opponent geometric attacks
  22    own slider attacks
  23    opponent slider attacks
  24    own occupancy
  25    opponent occupancy
  26    checker sources attacking the POV king
  27:32 per-piece material balance (own minus opponent, /16), P/N/B/R/Q

For a history stack, each prior position contributes only planes 0:13;
the current position contributes planes 0:32. Prior frames are chronological.
Missing padded history has empty piece planes and repetition=-1.
"""

from __future__ import annotations

from numbers import Integral

import numpy as np

from src.game import backend as chess
from src.models.data.nested_cnn_v10.encoder import (
    CURRENT_POSITION_PLANES,
    PLANES_PER_POSITION,
    REPETITION_PLANE_OFFSET,
)


_PIECE_TYPES = (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)
_CASTLING_FLAGS = {chess.castling_rights_from_flags(i): i for i in range(16)}


def _opposite_color(color):
    return chess.BLACK if color == chess.WHITE else chess.WHITE


def _normalize_repetition_count(repetition_count):
    if repetition_count is None:
        return -1.0
    # MCTS already returns a bounded Python int. Avoid the Integral ABC
    # check for every leaf while retaining validation for external inputs.
    if type(repetition_count) is int and 0 <= repetition_count <= 2:
        return repetition_count * 0.5
    if isinstance(repetition_count, bool) or not isinstance(repetition_count, Integral):
        raise TypeError("repetition_count must be an integer or None")
    value = int(repetition_count)
    if value < 0:
        raise ValueError("repetition_count must be nonnegative or None")
    return min(value, 2) / 2.0


def _piece_masks_for_pov(board, pov_color):
    """Return P/N/B/R/Q/K bitboards for the requested POV."""
    return np.asarray(
        [
            int(board[color, piece_type])
            for color in (pov_color, _opposite_color(pov_color))
            for piece_type in _PIECE_TYPES
        ],
        dtype=np.uint64,
    )


def _piece_masks_white(board):
    """Return canonical white-first P/N/B/R/Q/K bitboards for the native kernel."""
    return _piece_masks_for_pov(board, chess.WHITE)


def _current_metadata_values(board):
    castling_flags = _CASTLING_FLAGS[board.castling_rights]
    target = board.en_passant_square
    en_passant_square = -1 if target is None else chess.square_index(target)
    halfmove_clock = int(board.halfmove_clock)
    if halfmove_clock < 0:
        raise ValueError(f"halfmove_clock must be nonnegative, got {halfmove_clock}")
    return castling_flags, en_passant_square, halfmove_clock


def _write_native_current_planes(
    piece_masks,
    output,
    black_to_move,
    castling_flags,
    en_passant_square,
    halfmove_clock,
    repetition_value,
):
    """Write native piece, attack, occupancy, checker, and material planes."""
    if output.shape != (CURRENT_POSITION_PLANES, 8, 8):
        raise ValueError(
            f"current destination must have shape ({CURRENT_POSITION_PLANES}, 8, 8), "
            f"got {output.shape}"
        )
    if output.dtype not in (np.dtype(np.float16), np.dtype(np.float32)):
        raise TypeError(
            "native v10 current planes require float16 or float32 output, "
            f"got {output.dtype}"
        )
    from src.mcts.native import get_native_mcts

    kernels = get_native_mcts()
    writer = getattr(kernels, "write_v10_current_frame_planes", None)
    if writer is None:
        raise RuntimeError(
            "Required native v10 current-frame kernel is unavailable; "
            "update the native MCTS extension."
        )
    writer(
        piece_masks,
        bool(black_to_move),
        castling_flags,
        en_passant_square,
        halfmove_clock,
        repetition_value,
        output,
    )


def _write_frame(board, tensor, pov_color, repetition_count):
    if tensor.shape != (PLANES_PER_POSITION, 8, 8):
        raise ValueError(
            f"frame destination must have shape ({PLANES_PER_POSITION}, 8, 8), got {tensor.shape}"
        )
    write_tensor = (
        tensor
        if tensor.flags.c_contiguous and tensor.flags.aligned and tensor.flags.writeable
        else np.empty(tensor.shape, dtype=tensor.dtype)
    )
    from src.mcts.native import get_native_mcts

    kernels = get_native_mcts()
    writer = getattr(kernels, "write_v10_history_frame_planes", None)
    if writer is None:
        raise RuntimeError(
            "Required native v10 history-frame kernel is unavailable; "
            "update the native MCTS extension."
        )
    writer(
        _piece_masks_white(board),
        pov_color == chess.BLACK,
        _normalize_repetition_count(repetition_count),
        write_tensor,
    )
    if write_tensor is not tensor:
        np.copyto(tensor, write_tensor)


def board_to_tensor(
    board,
    flip_perspective=None,
    dtype=np.float32,
    out=None,
    *,
    repetition_count=None,
):
    """Encode a board as ``(32, 8, 8)`` for one explicit or default POV.

    The default POV is the side to move. Repetition provenance is never guessed
    from the halfmove clock or a FEN: pass a known previous-occurrence count, or
    leave it ``None`` to use the documented -1 unknown sentinel.
    """
    if flip_perspective is None:
        pov_color = board.turn
    elif isinstance(flip_perspective, (bool, np.bool_)):
        pov_color = chess.BLACK if bool(flip_perspective) else chess.WHITE
    else:
        raise TypeError("flip_perspective must be bool or None")
    if out is None:
        tensor = np.empty((CURRENT_POSITION_PLANES, 8, 8), dtype=dtype)
    else:
        tensor = np.asarray(out)
        if tensor.shape != (CURRENT_POSITION_PLANES, 8, 8):
            raise ValueError(
                "board_to_tensor out must have shape "
                f"({CURRENT_POSITION_PLANES}, 8, 8), got {tensor.shape}"
            )
    write_tensor = (
        tensor
        if tensor.flags.c_contiguous and tensor.flags.aligned and tensor.flags.writeable
        else np.empty(tensor.shape, dtype=tensor.dtype)
    )
    piece_masks = _piece_masks_white(board)
    castling_flags, en_passant_square, halfmove_clock = _current_metadata_values(board)
    repetition_value = _normalize_repetition_count(repetition_count)
    black_to_move = pov_color == chess.BLACK
    _write_native_current_planes(
        piece_masks,
        write_tensor,
        black_to_move,
        castling_flags,
        en_passant_square,
        halfmove_clock,
        repetition_value,
    )
    if write_tensor is not tensor:
        np.copyto(tensor, write_tensor)
    return tensor


def board_to_tensor_pair(board, dtype=np.float32, *, repetition_count=None):
    """Encode both color POVs in one fused native call."""
    pair = np.empty((2, CURRENT_POSITION_PLANES, 8, 8), dtype=dtype)
    piece_masks = _piece_masks_white(board)
    castling_flags, en_passant_square, halfmove_clock = _current_metadata_values(board)
    repetition_value = _normalize_repetition_count(repetition_count)
    from src.mcts.native import get_native_mcts

    kernels = get_native_mcts()
    writer = getattr(kernels, "write_v10_current_frame_pair_planes", None)
    if writer is None:
        raise RuntimeError(
            "Required native v10 current-frame-pair kernel is unavailable; "
            "update the native MCTS extension."
        )
    writer(
        piece_masks,
        castling_flags,
        en_passant_square,
        halfmove_clock,
        repetition_value,
        pair,
    )
    return pair[0], pair[1]


def board_to_history_tensor_pair(board, dtype=np.float32, *, repetition_count=None):
    """Encode only the 13 state/repetition planes for both player POVs.

    MCTS history caches never consume current-only castling, en-passant,
    halfmove, attack, or tactical planes. The native writer emits both history
    frames directly, avoiding a full 32-plane pair followed by a 13-plane slice.
    """
    pair = np.empty((2, PLANES_PER_POSITION, 8, 8), dtype=dtype)
    piece_masks = _piece_masks_white(board)
    repetition_value = _normalize_repetition_count(repetition_count)
    from src.mcts.native import get_native_mcts

    kernels = get_native_mcts()
    writer = getattr(kernels, "write_v10_history_pair_planes", None)
    if writer is None:
        raise RuntimeError(
            "Required native v10 history-pair kernel is unavailable; "
            "update the native MCTS extension."
        )
    writer(piece_masks, repetition_value, pair)
    return pair[0], pair[1]


def empty_history_frame(dtype=np.float32):
    """Return an explicit missing-history frame: no pieces, unknown repetition."""
    frame = np.zeros((13, 8, 8), dtype=dtype)
    frame[REPETITION_PLANE_OFFSET].fill(-1.0)
    return frame


def stack_encoded_history(current_tensor, history_tensors, history_positions, dtype=None):
    """Compose 13-plane history frames and one 32-plane current frame."""
    history_positions = int(history_positions)
    if history_positions < 0:
        raise ValueError("history_positions must be nonnegative")
    current = np.asarray(current_tensor)
    if current.shape != (CURRENT_POSITION_PLANES, 8, 8):
        raise ValueError(
            f"current_tensor must have shape ({CURRENT_POSITION_PLANES}, 8, 8), got {current.shape}"
        )
    history = list(history_tensors or ())[-history_positions:] if history_positions else []
    for index, tensor in enumerate(history):
        history[index] = np.asarray(tensor)
        if history[index].shape not in ((PLANES_PER_POSITION, 8, 8), (CURRENT_POSITION_PLANES, 8, 8)):
            raise ValueError(
                f"history tensor {index} must have shape ({PLANES_PER_POSITION}, 8, 8) "
                f"or ({CURRENT_POSITION_PLANES}, 8, 8), got {history[index].shape}"
            )

    output_dtype = np.dtype(dtype if dtype is not None else current.dtype)
    frames = [empty_history_frame(output_dtype) for _ in range(history_positions - len(history))]
    frames.extend(np.asarray(item[:13], dtype=output_dtype) for item in history)
    frames.append(np.asarray(current[:13], dtype=output_dtype))
    frames.append(np.asarray(current[PLANES_PER_POSITION:CURRENT_POSITION_PLANES], dtype=output_dtype))
    return np.concatenate(frames, axis=0)


def encode_history(
    current_board,
    history_boards=(),
    history_positions=0,
    *,
    repetition_counts=None,
    flip_perspective=None,
    dtype=np.float32,
):
    """Encode chronological prior boards plus the current board.

    ``repetition_counts`` (if supplied) describes the untruncated sequence
    ``history_boards`` followed by ``current_board``. If omitted, repetition is
    unknown for every encoded frame. History metadata other than piece state and
    repetition is intentionally omitted; only current metadata follows the stack.
    """
    history_positions = int(history_positions)
    if history_positions < 0:
        raise ValueError("history_positions must be nonnegative")
    history_boards = list(history_boards or ())
    board_count = len(history_boards) + 1
    if repetition_counts is None:
        counts = [None] * board_count
    else:
        counts = list(repetition_counts)
        if len(counts) != board_count:
            raise ValueError(
                "repetition_counts must match history_boards followed by current_board "
                f"({board_count} entries), got {len(counts)}"
            )

    selected_start = max(0, len(history_boards) - history_positions)
    selected_boards = history_boards[selected_start:] if history_positions else []
    selected_counts = counts[selected_start:]
    if flip_perspective is None:
        pov_color = current_board.turn
    elif isinstance(flip_perspective, (bool, np.bool_)):
        pov_color = chess.BLACK if bool(flip_perspective) else chess.WHITE
    else:
        raise TypeError("flip_perspective must be bool or None")

    output = np.empty(
        (PLANES_PER_POSITION * history_positions + CURRENT_POSITION_PLANES, 8, 8),
        dtype=dtype,
    )
    history_output = output[:PLANES_PER_POSITION * history_positions].reshape(
        history_positions, PLANES_PER_POSITION, 8, 8
    )
    padding = history_positions - len(selected_boards)
    if padding:
        history_output[:padding].fill(0.0)
        history_output[:padding, REPETITION_PLANE_OFFSET].fill(-1.0)
    for index, (board, repetition_count) in enumerate(
        zip(selected_boards, selected_counts[:-1]),
        start=padding,
    ):
        _write_frame(board, history_output[index], pov_color, repetition_count)

    board_to_tensor(
        current_board,
        flip_perspective=pov_color == chess.BLACK,
        dtype=dtype,
        out=output[PLANES_PER_POSITION * history_positions:],
        repetition_count=selected_counts[-1],
    )
    return output


def compact_to_history_frame(
    compact_board,
    turn=chess.WHITE,
    flip_perspective=False,
    dtype=np.float32,
    *,
    repetition_count=None,
):
    """Encode only the 13 state/repetition planes stored for a prior ply."""
    if turn not in (chess.WHITE, chess.BLACK):
        raise ValueError(f"turn must be chess.WHITE or chess.BLACK, got {turn!r}")
    if isinstance(flip_perspective, (bool, np.bool_)):
        pov_color = chess.BLACK if bool(flip_perspective) else chess.WHITE
    else:
        raise TypeError("flip_perspective must be bool")
    frame = np.empty((PLANES_PER_POSITION, 8, 8), dtype=dtype)
    from src.mcts.native import get_native_mcts

    get_native_mcts().write_v10_compact_frame(
        compact_board,
        pov_color == chess.BLACK,
        _normalize_repetition_count(repetition_count),
        frame,
        history=True,
    )
    return frame


def compact_to_tensor(
    compact_board,
    turn=chess.WHITE,
    flip_perspective=False,
    dtype=np.float32,
    *,
    repetition_count=None,
):
    """Encode a compact board record as the complete current v10 input frame.

    The record contains exact castling rights, en-passant square and halfmove
    clock. Pass a known repetition count when the caller has position history.
    The plane stays unknown (-1) when repetition provenance is unavailable.
    """
    if turn not in (chess.WHITE, chess.BLACK):
        raise ValueError(f"turn must be chess.WHITE or chess.BLACK, got {turn!r}")
    if flip_perspective is None:
        flip_perspective = turn == chess.BLACK
    if not isinstance(flip_perspective, (bool, np.bool_)):
        raise TypeError("flip_perspective must be bool")
    tensor = np.empty((CURRENT_POSITION_PLANES, 8, 8), dtype=dtype)
    from src.mcts.native import get_native_mcts

    get_native_mcts().write_v10_compact_frame(
        compact_board,
        bool(flip_perspective),
        _normalize_repetition_count(repetition_count),
        tensor,
        history=False,
    )
    return tensor

