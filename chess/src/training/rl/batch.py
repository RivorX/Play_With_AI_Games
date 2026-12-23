"""Named compatibility view for the positional replay batch format."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from src.mcts.q_delta import RELIABLE_POLICY_TARGET_GAP_MIN, RELIABLE_POLICY_TARGET_TOP1_MIN


def policy_target_reliability(policy_values, policy_mask):
    """Use the same normalized winner and gap for replay selection and rank loss."""
    if policy_values.dim() != 2 or not policy_values.numel():
        empty = policy_values.new_zeros(policy_values.size(0), dtype=torch.bool)
        return empty, empty.float()
    values = policy_values.float().clamp_min(0.0).masked_fill_(~policy_mask, 0.0)
    mass = values.sum(dim=1, keepdim=True)
    # A common positive divisor preserves order. Normalize only the two
    # leading probabilities rather than allocating another full replay matrix.
    winners = values.topk(min(2, values.size(1)), dim=1).values / mass.clamp_min(1e-8)
    top = winners[:, 0]
    gap = top - winners[:, 1] if winners.size(1) > 1 else top
    reliable = (
        (mass.squeeze(1) > 0.0)
        & (top >= RELIABLE_POLICY_TARGET_TOP1_MIN)
        & (gap >= RELIABLE_POLICY_TARGET_GAP_MIN)
    )
    return reliable, gap


@dataclass(frozen=True)
class ReplayBatch:
    boards: torch.Tensor
    policy_indices: torch.Tensor
    policy_values: torch.Tensor
    policy_mask: torch.Tensor
    value_targets: torch.Tensor
    policy_sample_weights: torch.Tensor
    value_sample_weights: torch.Tensor
    moves_left_targets: torch.Tensor
    legal_indices: torch.Tensor
    legal_mask: torch.Tensor
    root_q_targets: torch.Tensor
    search_changed_top: torch.Tensor
    search_q_deltas: torch.Tensor
    best_q_targets: torch.Tensor
    played_q_targets: torch.Tensor
    orig_q_targets: torch.Tensor
    policy_kld_targets: torch.Tensor
    search_visits: torch.Tensor
    search_budget_assigned: torch.Tensor
    search_simulations_effective: torch.Tensor
    search_simulations_fresh: torch.Tensor
    search_visits_inherited_credit: torch.Tensor
    reply_action_indices: torch.Tensor
    reply_targets: torch.Tensor
    policy_target_proven: torch.Tensor
    game_ply_indices: torch.Tensor
    actor_top_indices: torch.Tensor
    actor_top_probs: torch.Tensor
    actor_versions: torch.Tensor
    target_versions: torch.Tensor

    @classmethod
    def from_tuple(cls, batch: Sequence[torch.Tensor]) -> "ReplayBatch":
        """Decode supported legacy layouts and supply their historical defaults."""
        if isinstance(batch, cls):
            return batch
        if len(batch) >= 18:
            fields = list(batch[:30])
        elif len(batch) >= 13:
            fields = list(batch[:13]) + [None] * 11
        elif len(batch) >= 11:
            fields = list(batch[:11]) + [None] * 13
        elif len(batch) >= 10:
            fields = list(batch[:10]) + [None] * 14
        elif len(batch) >= 8:
            # Older batches use sparse policy support as their legal support.
            fields = list(batch[:8]) + [None] * 16
            fields[8:10] = fields[1], fields[3]
        elif len(batch) >= 7:
            fields = list(batch[:7]) + [None] * 17
            fields[7] = torch.full_like(fields[4], -1.0, dtype=torch.float32)
            fields[8:10] = fields[1], fields[3]
        else:
            # Preserve the original six-field fallback, including its unpacking
            # failure for malformed shorter batches.
            boards, policy_indices, policy_values, policy_mask, value_targets, policy_sample_weights = batch
            value_sample_weights = torch.ones_like(policy_sample_weights, dtype=torch.float32)
            moves_left_targets = torch.full_like(value_targets, -1.0, dtype=torch.float32)
            fields = [
                boards, policy_indices, policy_values, policy_mask, value_targets,
                policy_sample_weights, value_sample_weights, moves_left_targets,
                policy_indices, policy_mask,
            ] + [None] * 10

        if len(fields) < 30:
            fields.extend([None] * (30 - len(fields)))

        value_targets = fields[4]
        policy_sample_weights = fields[5]
        defaults = (
            (10, value_targets, float("nan"), torch.float32),
            (11, policy_sample_weights, 0, torch.bool),
            (12, policy_sample_weights, float("nan"), torch.float32),
            (13, value_targets, float("nan"), torch.float32),
            (14, value_targets, float("nan"), torch.float32),
            (15, value_targets, float("nan"), torch.float32),
            (16, policy_sample_weights, float("nan"), torch.float32),
            (17, policy_sample_weights, 0, torch.int32),
            (18, policy_sample_weights, -1, torch.int32),
            (19, policy_sample_weights, -1, torch.int32),
            (20, policy_sample_weights, -1, torch.int32),
            (21, policy_sample_weights, -1, torch.int32),
            (22, policy_sample_weights, -1, torch.int16),
            (23, policy_sample_weights, -1, torch.int16),
            (24, policy_sample_weights, False, torch.bool),
            (25, policy_sample_weights, -1, torch.int16),
            (26, policy_sample_weights, -1, torch.int16),
            (27, policy_sample_weights, float("nan"), torch.float16),
            (28, policy_sample_weights, -1, torch.int32),
            (29, policy_sample_weights, -1, torch.int32),
        )
        for index, template, fill_value, dtype in defaults:
            if fields[index] is None:
                fields[index] = torch.full_like(
                    template,
                    fill_value,
                    dtype=dtype,
                )
        return cls(*fields)


def replay_fullmove_indices(boards, game_ply_indices, input_encoder_id, *, max_fullmove=None):
    """Use current-position metadata when available, otherwise physical game ply.

    V10 history frames contain piece/repetition planes only, so plane 15 is a
    historical piece plane. Its actual current fullmove is not encoded; replay
    retains the game's physical ply for phase diagnostics instead. V9 stacks
    history first and the current frame last.
    """
    if input_encoder_id == "planes_history_v2":
        if game_ply_indices is None:
            return None
        plies = game_ply_indices.to(device=boards.device, dtype=torch.float32).reshape(-1)
        valid = torch.isfinite(plies) & (plies >= 0.0)
        fullmoves = torch.where(
            valid,
            torch.floor(plies / 2.0) + 1.0,
            torch.full_like(plies, float("nan")),
        )
    elif input_encoder_id == "planes_history_v1":
        if boards.dim() < 4 or boards.size(1) < 16:
            return None
        current_fullmove_plane = boards.size(1) - 1
        fullmoves = torch.round(boards[:, current_fullmove_plane, 0, 0].float() * 100.0)
        fullmoves = torch.where(
            fullmoves > 0.0,
            fullmoves,
            torch.full_like(fullmoves, float("nan")),
        )
    else:
        return None
    if max_fullmove is not None:
        fullmoves = fullmoves.clamp(min=1.0, max=float(max_fullmove))
    return fullmoves
