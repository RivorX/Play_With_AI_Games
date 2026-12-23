"""Validation helpers for exact v10 repetition-history inputs."""

from __future__ import annotations

import torch

from .encoder import (
    PLANES_PER_POSITION,
    REPETITION_PLANE_OFFSET,
    history_positions_from_input_planes,
)


def exact_repetition_history_valid_rows(
    boards,
    history_positions=None,
    game_ply_indices=None,
    repetition_plane_codes=False,
):
    """Return rows with complete exact repetition features.

    Empty history frames are valid only as leading left-padding. Every populated
    historical frame and the current frame must carry one uniform, exact count.
    """
    if not torch.is_tensor(boards) or boards.ndim != 4:
        raise ValueError("Exact v10 history validation expects [batch, planes, 8, 8] tensors.")
    if tuple(boards.shape[-2:]) != (8, 8):
        raise ValueError("Exact v10 history validation expects 8x8 board planes.")
    channels = int(boards.shape[1])
    inferred_history = history_positions_from_input_planes(channels)
    if history_positions is not None and int(history_positions) != inferred_history:
        raise ValueError(
            "Exact v10 history depth does not match the model input width: "
            f"{int(history_positions)} != {inferred_history}."
        )
    # All frames share the same 13-plane prefix, including the current
    # position. Reduce directly over piece planes without a dense bool copy.
    frame_count = inferred_history + 1
    frames = boards[:, :frame_count * PLANES_PER_POSITION].unflatten(
        1, (frame_count, PLANES_PER_POSITION)
    )
    populated = frames[:, :, :REPETITION_PLANE_OFFSET].any(dim=(2, 3, 4)).bool()
    repetition = frames[:, :, REPETITION_PLANE_OFFSET].float()
    first = repetition[:, :, 0, 0]
    uniform = (repetition == first[:, :, None, None]).all(dim=(2, 3))
    if repetition_plane_codes:
        exact = (first == 2.0) | (first == 3.0) | (first == 4.0)
        unknown = first == 0.0
    else:
        exact = (first == 0.0) | (first == 0.5) | (first == 1.0)
        unknown = first == -1.0

    valid = (uniform & torch.where(populated, exact, unknown)).all(dim=1)
    valid &= populated[:, -1]
    if inferred_history > 0:
        # Only a contiguous prefix may be padding. Once any frame is
        # populated, the next frame must be populated as well.
        valid &= ~(populated[:, :-1] & ~populated[:, 1:]).any(dim=1)
        if game_ply_indices is not None:
            plies = torch.as_tensor(game_ply_indices, device=boards.device).reshape(-1)
            if int(plies.numel()) != int(boards.shape[0]):
                raise ValueError("Game-ply metadata does not match exact-history rows.")
            expected = plies.to(dtype=torch.int64).clamp(min=0, max=inferred_history)
            valid &= ~(plies >= 0) | (populated[:, :-1].sum(dim=1) == expected)
    return valid
