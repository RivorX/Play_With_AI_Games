"""Controlled before/after audit for useful MCTS policy corrections."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .batch import ReplayBatch, replay_fullmove_indices


CORRECTION_AUDIT_MAX_ROWS = 2048
CORRECTION_AUDIT_BATCH_SIZE = 1024


@dataclass(frozen=True)
class CorrectionAuditSnapshot:
    """Per-position policy diagnostics for one immutable correction cohort."""

    top1: torch.Tensor
    target_probability: torch.Tensor
    target_kl: torch.Tensor
    value_wdl_ce: torch.Tensor
    value_brier: torch.Tensor
    value_mae: torch.Tensor
    root_q_error: torch.Tensor
    phase: torch.Tensor
    search_q_delta: torch.Tensor | None = None
    target_entropy: torch.Tensor | None = None
    bn_top1: torch.Tensor | None = None
    bn_target_probability: torch.Tensor | None = None
    bn_target_kl: torch.Tensor | None = None
    bn_target_entropy: torch.Tensor | None = None
    bn_value_wdl_ce: torch.Tensor | None = None
    bn_value_brier: torch.Tensor | None = None
    bn_value_mae: torch.Tensor | None = None
    bn_root_q_error: torch.Tensor | None = None
    wdl_calibration: dict | None = None
    valid_policy_rows: torch.Tensor | None = None
    target_rank: torch.Tensor | None = None

    @property
    def rows(self) -> int:
        return int(self.top1.numel())


def _training_aux_owner(model):
    owner = model
    seen = set()
    while owner is not None and id(owner) not in seen:
        seen.add(id(owner))
        nested = getattr(owner, "_orig_mod", None)
        if nested is None:
            nested = getattr(owner, "module", None)
        if nested is None or nested is owner:
            break
        owner = nested
    return owner


def _model_outputs(
    model, boards: torch.Tensor, *, use_batch_stats_for_bn: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    owner = _training_aux_owner(model)
    if bool(getattr(owner, "supports_training_aux", False)) and not bool(
        getattr(owner, "_is_fvi_inference_copy", False)
    ):
        outputs = model(
            boards,
            apply_log_softmax=False,
            return_training_aux=True,
            dropout_profile="rl",
            include_soft_policy=False,
            diagnostic_bn_batch_stats=use_batch_stats_for_bn,
        )
        main_policy, main_value, _, _ = outputs["main"]
        bn_outputs = outputs.get("bn")
        if bn_outputs is None:
            return main_policy, main_value, None, None
        bn_policy, bn_value, _, _ = bn_outputs
        return main_policy, main_value, bn_policy, bn_value
    output = model(
        boards,
        apply_log_softmax=False,
    )
    if isinstance(output, (tuple, list)):
        value = output[1] if len(output) > 1 else None
        return output[0], value, None, None
    return output, None, None, None


def _wdl_calibration(probabilities, outcomes, phases):
    """Unweighted classwise ECE over ten equal-width bins on completed games."""
    report = {}
    finite = torch.isfinite(probabilities).all(dim=1)
    for phase, name in ((None, "all"), (0, "opening"), (1, "middlegame"), (2, "endgame")):
        selected = outcomes >= 0
        if phase is not None:
            selected &= phases == phase
        mask = selected & finite
        rows = int(mask.sum())
        group = {"rows": rows, "invalid_predictions": int((selected & ~finite).sum())}
        report[name] = group
        if not rows:
            continue
        for i, label in enumerate(("win", "draw", "loss")):
            p = probabilities[mask, i]
            actual = (outcomes[mask] == i).float()
            bins = (p * 10).long().clamp(0, 9)
            errors = torch.bincount(bins, weights=p - actual, minlength=10)
            group[label] = {
                "predicted": float(p.mean()),
                "observed": float(actual.mean()),
                "ece": float(errors.abs().sum() / rows),
            }
        # A lower Brier score may hide a systematic side-to-move advantage.
        score = probabilities[mask, 0] - probabilities[mask, 2]
        result = 1.0 - outcomes[mask].float()
        group["score_bias"] = float((score - result).mean())
        decisive = result != 0
        group["decisive_rows"] = int(decisive.sum())
        if group["decisive_rows"]:
            group["decisive_sign_accuracy"] = float(
                (score[decisive].sign() == result[decisive]).float().mean()
            )
    return report


def evaluate_correction_cohort(
    model,
    batch: tuple[torch.Tensor, ...],
    device,
    *,
    use_amp: bool,
    use_bfloat16: bool,
    use_batch_stats_for_bn: bool = True,
    batch_size: int = CORRECTION_AUDIT_BATCH_SIZE,
    value_phase_opening_max: int = 12,
    value_phase_endgame_min: int = 40,
    collect_wdl_calibration: bool = False,
) -> CorrectionAuditSnapshot:
    """Evaluate exactly the stored MCTS target moves without augmentation."""

    if len(batch) < 10:
        raise ValueError("Correction audit requires policy and legal-move replay fields.")

    replay_batch = ReplayBatch.from_tuple(batch)
    boards = replay_batch.boards
    policy_indices = replay_batch.policy_indices
    policy_values = replay_batch.policy_values
    policy_mask = replay_batch.policy_mask
    value_targets = replay_batch.value_targets
    game_ply_indices = replay_batch.game_ply_indices
    legal_indices = replay_batch.legal_indices
    legal_mask = replay_batch.legal_mask
    root_q_targets = replay_batch.root_q_targets
    search_q_deltas = replay_batch.search_q_deltas
    search_visits = replay_batch.search_visits
    row_count = int(boards.shape[0])
    # Value-only replay may have no sparse actions at all. Give argmax a
    # masked slot so that calibration can still see the valid outcomes.
    if policy_indices.size(1) == 0:
        policy_indices = policy_indices.new_full((row_count, 1), -1)
        policy_values = policy_values.new_zeros((row_count, 1))
        policy_mask = policy_mask.new_zeros((row_count, 1))
    if legal_indices.size(1) == 0:
        legal_indices = legal_indices.new_full((row_count, 1), -1)
        legal_mask = legal_mask.new_zeros((row_count, 1))
    if row_count <= 0:
        empty_bool = torch.empty(0, dtype=torch.bool)
        empty_float = torch.empty(0, dtype=torch.float32)
        return CorrectionAuditSnapshot(
            empty_bool, empty_float, empty_float, empty_float, empty_float,
            empty_float, empty_float,
            torch.empty(0, dtype=torch.int8),
        )

    device = torch.device(device)
    chunk_size = max(1, int(batch_size))
    amp_enabled = bool(use_amp and device.type == "cuda")
    amp_dtype = torch.bfloat16 if use_bfloat16 else torch.float16
    input_dtype = boards.dtype if amp_enabled else next(model.parameters(), boards).dtype
    # The learner may deliberately keep some submodules (for example a frozen
    # BatchNorm layer) in eval mode while the rest of the model trains. A single
    # root-level flag cannot restore that mixed state.
    module_modes = tuple((module, bool(module.training)) for module in model.modules())
    model.eval()

    chunks = []
    field_names = None
    calibration_parts = []
    try:
        with torch.inference_mode():
            for start in range(0, row_count, chunk_size):
                end = min(row_count, start + chunk_size)
                board_chunk = boards[start:end].to(
                    device,
                    dtype=input_dtype,
                    memory_format=torch.channels_last,
                    non_blocking=True,
                )
                policy_index_chunk = policy_indices[start:end].to(device, non_blocking=True).long()
                policy_value_chunk = policy_values[start:end].to(device, non_blocking=True).float()
                policy_mask_chunk = policy_mask[start:end].to(device, non_blocking=True).bool()
                legal_index_chunk = legal_indices[start:end].to(device, non_blocking=True).long()
                legal_mask_chunk = legal_mask[start:end].to(device, non_blocking=True).bool()
                value_target_chunk = value_targets[start:end].to(device, non_blocking=True).float().view(-1)
                root_q_chunk = root_q_targets[start:end].to(device, non_blocking=True).float().view(-1)
                search_q_delta_chunk = search_q_deltas[start:end].to(
                    device, non_blocking=True
                ).float().view(-1)
                search_visits_chunk = search_visits[start:end].to(
                    device, non_blocking=True
                ).float().view(-1)
                value_weights = replay_batch.value_sample_weights[start:end].to(
                    device, non_blocking=True
                ).float().reshape(-1)
                proven = replay_batch.policy_target_proven[
                    start:end
                ].to(device, non_blocking=True).bool().reshape(-1)
                has_root_q = (
                    (proven | (torch.isfinite(search_visits_chunk) & (search_visits_chunk > 0)))
                    & torch.isfinite(value_weights) & (value_weights > 0)
                )

                with torch.amp.autocast(
                    "cuda",
                    enabled=amp_enabled,
                    dtype=amp_dtype,
                ):
                    policy_logits, value_logits, bn_policy_logits, bn_value_logits = _model_outputs(
                        model, board_chunk, use_batch_stats_for_bn=use_batch_stats_for_bn,
                    )
                    policy_logits = policy_logits.float()
                    if value_logits is not None:
                        value_logits = value_logits.float()
                    if bn_policy_logits is not None:
                        bn_policy_logits = bn_policy_logits.float()
                    if bn_value_logits is not None:
                        bn_value_logits = bn_value_logits.float()

                policy_size = int(policy_logits.shape[1])
                valid_policy = (
                    policy_mask_chunk
                    & (policy_index_chunk >= 0)
                    & (policy_index_chunk < policy_size)
                    & torch.isfinite(policy_value_chunk)
                    & (policy_value_chunk >= 0.0)
                )
                valid_legal = (
                    legal_mask_chunk
                    & (legal_index_chunk >= 0)
                    & (legal_index_chunk < policy_size)
                )
                target_slots = policy_value_chunk.masked_fill(
                    ~valid_policy,
                    -torch.inf,
                ).argmax(dim=1, keepdim=True)
                safe_policy_indices = policy_index_chunk.clamp(0, max(0, policy_size - 1))
                target_moves = torch.gather(safe_policy_indices, 1, target_slots).squeeze(1)

                safe_legal_indices = legal_index_chunk.clamp(0, max(0, policy_size - 1))
                legal_logits = torch.gather(policy_logits, 1, safe_legal_indices).masked_fill(
                    ~valid_legal,
                    -torch.inf,
                )
                dense_targets = torch.zeros_like(policy_logits)
                dense_targets.scatter_add_(
                    1,
                    safe_policy_indices,
                    torch.where(
                        valid_policy,
                        torch.clamp(policy_value_chunk, min=0.0),
                        torch.zeros_like(policy_value_chunk),
                    ),
                )
                legal_targets = torch.gather(dense_targets, 1, safe_legal_indices)
                legal_targets = torch.where(
                    valid_legal, legal_targets, torch.zeros_like(legal_targets)
                )
                legal_targets = legal_targets / legal_targets.sum(
                    dim=1, keepdim=True
                ).clamp_min(1e-8)
                legal_log_probs = torch.log_softmax(legal_logits, dim=1)
                # Padded legal slots have log-probability -inf. Multiplying
                # those by a zero target yields 0*inf -> NaN, which poisoned
                # every logged KL despite otherwise valid rows.
                legal_log_probs = torch.where(
                    valid_legal,
                    legal_log_probs,
                    torch.zeros_like(legal_log_probs),
                )
                positive_targets = legal_targets > 0.0
                safe_target_logs = torch.where(
                    positive_targets,
                    torch.log(legal_targets.clamp_min(1e-12)),
                    torch.zeros_like(legal_targets),
                )
                target_kl = (
                    legal_targets * (safe_target_logs - legal_log_probs)
                ).sum(dim=1)
                target_entropy = -(legal_targets * safe_target_logs).sum(dim=1)
                valid_value_target = (
                    torch.isfinite(value_target_chunk)
                    & torch.isfinite(value_weights) & (value_weights > 0)
                )
                value_probs = None
                if (
                    value_logits is not None
                    and value_logits.ndim == 2
                    and int(value_logits.shape[1]) == 3
                ):
                    target_scalar = torch.where(
                        value_target_chunk.abs() <= 1e-6,
                        torch.zeros_like(value_target_chunk),
                        torch.sign(value_target_chunk),
                    )
                    target_class = torch.where(
                        target_scalar > 0.0,
                        torch.zeros_like(target_scalar, dtype=torch.long),
                        torch.where(
                            target_scalar < 0.0,
                            torch.full_like(target_scalar, 2, dtype=torch.long),
                            torch.ones_like(target_scalar, dtype=torch.long),
                        ),
                    )
                    value_log_probs = torch.log_softmax(value_logits, dim=1)
                    value_probs = torch.softmax(value_logits, dim=1)
                    safe_target_class = torch.where(
                        valid_value_target, target_class, torch.zeros_like(target_class)
                    )
                    value_wdl_ce = -torch.gather(
                        value_log_probs, 1, target_class.unsqueeze(1)
                    ).squeeze(1)
                    value_target_wdl = torch.nn.functional.one_hot(
                        target_class, num_classes=3
                    ).float()
                    value_brier = torch.square(value_probs - value_target_wdl).sum(dim=1)
                    value_scalar = value_probs[:, 0] - value_probs[:, 2]
                    value_mae = torch.abs(value_scalar - target_scalar)
                    root_q_error = torch.where(
                        torch.isfinite(root_q_chunk) & has_root_q,
                        value_scalar - torch.clamp(root_q_chunk, -1.0, 1.0),
                        torch.full_like(value_scalar, float("nan")),
                    )
                    value_wdl_ce = torch.where(
                        valid_value_target, value_wdl_ce,
                        torch.full_like(value_wdl_ce, float("nan")),
                    )
                    value_brier = torch.where(
                        valid_value_target, value_brier,
                        torch.full_like(value_brier, float("nan")),
                    )
                    value_mae = torch.where(
                        valid_value_target, value_mae,
                        torch.full_like(value_mae, float("nan")),
                    )
                else:
                    value_wdl_ce = torch.full(
                        (end - start,), float("nan"), device=device
                    )
                    value_brier = torch.full_like(value_wdl_ce, float("nan"))
                    value_mae = torch.full_like(value_wdl_ce, float("nan"))
                    root_q_error = torch.full_like(value_wdl_ce, float("nan"))
                if bn_policy_logits is not None:
                    bn_legal_logits = torch.gather(
                        bn_policy_logits, 1, safe_legal_indices
                    ).masked_fill(~valid_legal, -torch.inf)
                    bn_legal_log_probs = torch.log_softmax(bn_legal_logits, dim=1)
                    bn_legal_log_probs = torch.where(
                        valid_legal, bn_legal_log_probs,
                        torch.zeros_like(bn_legal_log_probs),
                    )
                    bn_target_kl = (
                        legal_targets * (safe_target_logs - bn_legal_log_probs)
                    ).sum(dim=1)
                    bn_predicted_slots = bn_legal_logits.argmax(dim=1, keepdim=True)
                    bn_predicted_moves = torch.gather(
                        safe_legal_indices, 1, bn_predicted_slots
                    ).squeeze(1)
                    bn_target_probability = None
                else:
                    bn_target_kl = bn_predicted_moves = bn_target_probability = None
                if bn_value_logits is not None and bn_value_logits.ndim == 2 and int(bn_value_logits.shape[1]) == 3:
                    bn_value_log_probs = torch.log_softmax(bn_value_logits, dim=1)
                    bn_value_probs = torch.softmax(bn_value_logits, dim=1)
                    bn_value_wdl_ce = -torch.gather(
                        bn_value_log_probs, 1, safe_target_class.unsqueeze(1)
                    ).squeeze(1)
                    bn_value_target_wdl = torch.nn.functional.one_hot(
                        safe_target_class, num_classes=3
                    ).float()
                    bn_value_brier = torch.square(
                        bn_value_probs - bn_value_target_wdl
                    ).sum(dim=1)
                    bn_value_scalar = bn_value_probs[:, 0] - bn_value_probs[:, 2]
                    bn_value_mae = torch.abs(bn_value_scalar - target_scalar)
                    bn_root_q_error = torch.where(
                        torch.isfinite(root_q_chunk) & has_root_q,
                        bn_value_scalar - torch.clamp(root_q_chunk, -1.0, 1.0),
                        torch.full_like(bn_value_scalar, float("nan")),
                    )
                    invalid_value = torch.full_like(
                        bn_value_wdl_ce, float("nan")
                    )
                    bn_value_wdl_ce = torch.where(
                        valid_value_target, bn_value_wdl_ce, invalid_value
                    )
                    bn_value_brier = torch.where(
                        valid_value_target, bn_value_brier, invalid_value
                    )
                    bn_value_mae = torch.where(
                        valid_value_target, bn_value_mae, invalid_value
                    )
                else:
                    bn_value_wdl_ce = bn_value_brier = bn_value_mae = bn_root_q_error = None
                input_encoder_id = (
                    getattr(model, "input_encoder_id", None)
                    or (getattr(model, "model_spec", {}) or {}).get("input_spec", {}).get("encoder_id")
                )
                fullmoves = replay_fullmove_indices(
                    board_chunk,
                    game_ply_indices[start:end],
                    input_encoder_id,
                )
                phase = torch.full(
                    (end - start,), -1, dtype=torch.int8, device=device
                )
                if fullmoves is not None:
                    valid_phase = torch.isfinite(fullmoves)
                    phase[valid_phase & (fullmoves <= float(value_phase_opening_max))] = 0
                    phase[valid_phase & (fullmoves >= float(value_phase_endgame_min))] = 2
                    phase[
                        valid_phase
                        & (fullmoves > float(value_phase_opening_max))
                        & (fullmoves < float(value_phase_endgame_min))
                    ] = 1
                if collect_wdl_calibration and value_probs is not None:
                    # Include value-only rows even if the policy target is masked.
                    labels = torch.where(valid_value_target, target_class, -1)
                    calibration_parts.append(torch.cat((
                        value_probs, labels[:, None].float(), phase[:, None].float(),
                    ), dim=1))
                target_legal_matches = (
                    valid_legal & (safe_legal_indices == target_moves.unsqueeze(1))
                )
                target_is_legal = target_legal_matches.any(dim=1)
                valid_rows = (
                    valid_policy.any(dim=1)
                    & valid_legal.any(dim=1)
                    & target_is_legal
                    & torch.isfinite(legal_targets).all(dim=1)
                    & (legal_targets.sum(dim=1) > 0.0)
                )
                predicted_slots = legal_logits.argmax(dim=1, keepdim=True)
                predicted_moves = torch.gather(
                    safe_legal_indices,
                    1,
                    predicted_slots,
                ).squeeze(1)
                target_legal_slots = target_legal_matches.to(torch.int64).argmax(
                    dim=1, keepdim=True
                )
                if bn_policy_logits is not None:
                    bn_target_probability = torch.exp(torch.gather(
                        bn_legal_log_probs, 1, target_legal_slots
                    ).squeeze(1))
                target_probabilities = torch.exp(
                    torch.gather(legal_log_probs, 1, target_legal_slots).squeeze(1)
                )
                target_logits = torch.gather(legal_logits, 1, target_legal_slots).squeeze(1)
                legal_slots = torch.arange(
                    legal_logits.shape[1], device=device
                ).unsqueeze(0)
                # Match argmax's deterministic first-slot tie break. Store one
                # scalar rank per row; the full policy tensor is discarded.
                target_rank = 1 + (
                    valid_legal
                    & ((legal_logits > target_logits[:, None])
                       | ((legal_logits == target_logits[:, None])
                          & (legal_slots < target_legal_slots)))
                ).sum(dim=1)
                # Pack once per chunk. Boolean indexing on CUDA separately
                # for each metric otherwise synchronizes the device repeatedly.
                fields = dict(
                    valid_policy_rows=valid_rows,
                    top1=predicted_moves == target_moves,
                    target_probability=target_probabilities,
                    target_kl=target_kl,
                    target_rank=target_rank,
                    value_wdl_ce=value_wdl_ce,
                    value_brier=value_brier,
                    value_mae=value_mae,
                    root_q_error=root_q_error,
                    phase=phase,
                    search_q_delta=search_q_delta_chunk,
                    target_entropy=target_entropy,
                )
                if bn_predicted_moves is not None:
                    fields.update(
                        bn_top1=bn_predicted_moves == target_moves,
                        bn_target_probability=bn_target_probability,
                        bn_target_kl=bn_target_kl,
                    )
                if bn_value_wdl_ce is not None:
                    fields.update(
                        bn_value_wdl_ce=bn_value_wdl_ce,
                        bn_value_brier=bn_value_brier,
                        bn_value_mae=bn_value_mae,
                        bn_root_q_error=bn_root_q_error,
                    )
                if field_names is None:
                    field_names = tuple(fields)
                elif tuple(fields) != field_names:
                    raise RuntimeError("Audit heads changed across chunks of one replay batch.")
                chunks.append(torch.stack(tuple(fields.values()), dim=1))
    finally:
        # Restore the root through its public mode transition so architectures
        # with eval-time reparameterization can restore their training graph.
        model.train(module_modes[0][1])
        for module, was_training in module_modes[1:]:
            module.training = was_training

    calibration = None
    if calibration_parts:
        data = torch.cat(calibration_parts).cpu()
        calibration = _wdl_calibration(data[:, :3], data[:, 3], data[:, 4])
    packed = torch.cat(chunks).cpu()
    valid = packed[:, 0].bool()
    columns = dict(zip(field_names, packed[valid].unbind(1), strict=True))
    columns['valid_policy_rows'] = valid
    columns['phase'] = columns['phase'].to(torch.int8)
    columns['top1'] = columns['top1'].bool()
    if 'bn_top1' in columns:
        columns['bn_top1'] = columns['bn_top1'].bool()
        columns['bn_target_entropy'] = columns['target_entropy']
    return CorrectionAuditSnapshot(**columns, wdl_calibration=calibration)


def _finite_mean(tensor: torch.Tensor | None) -> float:
    if tensor is None:
        return float("nan")
    finite = tensor[torch.isfinite(tensor)]
    return float(finite.float().mean().item()) if finite.numel() else float("nan")


def _paired_means(before, after):
    """Missing predictions must not change the cohort between measurements."""
    if before is None or after is None:
        return float("nan"), float("nan")
    valid = torch.isfinite(before) & torch.isfinite(after)
    if not valid.any():
        return float("nan"), float("nan")
    return before[valid].float().mean().item(), after[valid].float().mean().item()


def _same_policy_rows(before, after):
    if before is None or after is None or not before.rows or before.rows != after.rows:
        return False
    left, right = before.valid_policy_rows, after.valid_policy_rows
    if left is None or right is None:
        return left is right
    return torch.equal(left, right)


def _audit_vector(snapshot, values, dtype):
    """Align a vector from the original replay batch after skipping invalid rows."""
    data = torch.as_tensor(values, dtype=dtype).reshape(-1)
    if snapshot.valid_policy_rows is not None:
        if data.numel() != snapshot.valid_policy_rows.numel():
            return None
        data = data[snapshot.valid_policy_rows]
    return data if data.numel() == snapshot.rows else None


def holdout_brier_change(before, after, game_ids):
    """Paired Brier reduction with a game-clustered standard error.

    Keep the position-weighted estimate used in the CSV. All positions of
    one game share its outcome, so aggregate residuals before squaring.
    """
    if not _same_policy_rows(before, after):
        return None
    games = _audit_vector(before, game_ids, torch.long)
    if games is None:
        return None
    return _game_cluster_change(before.value_brier.double() - after.value_brier.double(), games)


def _game_cluster_change(change, games):
    """Positions from one game share the same trajectory and are correlated."""
    valid = torch.isfinite(change)
    change, games = change[valid], games[valid]
    if not change.numel() or (games < 0).any():
        return None
    labels, index = torch.unique(games, return_inverse=True)
    count = labels.numel()
    if count < 2:
        return None
    gain = change.mean()
    residuals = change.new_zeros(count).scatter_add_(0, index, change - gain)
    variance = residuals.square().sum() * (count / (count - 1)) / change.numel() ** 2
    return {
        "positions": change.numel(), "games": count,
        "reduction": float(gain), "game_cluster_se": float(variance.sqrt()),
    }


def _missed_correction_ranks(before, after, mask):
    """Keep the original difficulty mix visible even when top-1 barely changes."""
    initial, final = before.target_rank, after.target_rank
    if initial is None or final is None:
        return {}
    missed = mask & ~before.top1 & torch.isfinite(initial) & torch.isfinite(final)
    buckets = {}
    for label, ranks in (("second", initial == 2), ("third_or_lower", initial >= 3)):
        rows = missed & ranks
        if rows.any():
            buckets[label] = {
                "rows": int(rows.sum()),
                "acquired": int(after.top1[rows].sum()),
                "improved": int((final[rows] < initial[rows]).sum()),
                "worsened": int((final[rows] > initial[rows]).sum()),
                "probability_gain": _finite_mean(
                    after.target_probability[rows] - before.target_probability[rows]
                ),
            }
    return buckets


def holdout_policy_transfer(before, after, batch, correction_mask, *, game_ids=None):
    """Count acquired and lost winners on the same held-out positions."""
    if not _same_policy_rows(before, after) or batch is None or correction_mask is None:
        return {}
    replay = ReplayBatch.from_tuple(batch)
    corrections = _audit_vector(before, correction_mask, torch.bool)
    if corrections is None:
        return {}
    # Missing search evidence is not a measured agreement with the actor.
    agreement = _audit_vector(before, (
        ~replay.search_changed_top.reshape(-1).bool()
        & torch.isfinite(replay.search_q_deltas.reshape(-1))
        & (replay.policy_sample_weights.reshape(-1) > 0)
    ), torch.bool)
    if agreement is None:
        return {}
    valid = torch.isfinite(before.target_kl) & torch.isfinite(after.target_kl)
    games = _audit_vector(before, game_ids, torch.long) if game_ids is not None else None
    gained = ~before.top1 & after.top1
    lost = before.top1 & ~after.top1
    groups = {}
    for key, mask in (
        ('all', valid), ('corrections', valid & corrections),
        ('prior_agreement', valid & agreement & ~corrections),
    ):
        if mask.any():
            groups[key] = {
                'rows': int(mask.sum()),
                'correct_before': int(before.top1[mask].sum()),
                'correct_after': int(after.top1[mask].sum()),
                'gained': int(gained[mask].sum()),
                'lost': int(lost[mask].sum()),
                'kl_reduction': float((before.target_kl[mask] - after.target_kl[mask]).mean()),
            }
            if key == 'corrections':
                groups[key]['by_initial_rank'] = _missed_correction_ranks(before, after, mask)
            if key == 'all' and before.target_rank is not None and after.target_rank is not None:
                rank_mask = mask & torch.isfinite(before.target_rank) & torch.isfinite(after.target_rank)
                if rank_mask.any():
                    rank_before = before.target_rank[rank_mask].double()
                    rank_after = after.target_rank[rank_mask].double()
                    groups[key].update(
                        top3_before=float((rank_before <= 3).double().mean()),
                        top3_after=float((rank_after <= 3).double().mean()),
                        mrr_before=float(rank_before.reciprocal().mean()),
                        mrr_after=float(rank_after.reciprocal().mean()),
                    )
            if games is not None:
                if key == 'all':
                    kl_stats = _game_cluster_change(
                        before.target_kl[mask].double() - after.target_kl[mask].double(),
                        games[mask],
                    )
                    if kl_stats is not None:
                        groups[key].update(
                            kl_reduction_games=kl_stats['games'],
                            kl_reduction_game_cluster_se=kl_stats['game_cluster_se'],
                        )
                delta = after.top1[mask].double() - before.top1[mask].double()
                stats = _game_cluster_change(delta, games[mask])
                if stats is not None:
                    # Monitoring only. Neither this overlap metric nor this
                    # approximate error bar is a playing-strength test.
                    se = stats["game_cluster_se"]
                    groups[key].update(
                        games=stats["games"], top1_game_cluster_se=se,
                        regression_warning=bool(
                            stats["games"] >= 20 and stats["reduction"] < -2.0 * se
                        ),
                    )
    return groups


def holdout_metrics(
    before: CorrectionAuditSnapshot | None,
    after: CorrectionAuditSnapshot | None,
    *, noncorrection_mask=None,
) -> dict[str, float | int]:
    """Measure generalization on fresh positions excluded from optimizer replay."""
    metrics: dict[str, float | int] = {
        "holdout_rows": 0,
        "holdout_noncorrection_rows": 0,
        "holdout_noncorrection_kl_reduction": float("nan"),
        "holdout_policy_kl_before": float("nan"),
        "holdout_policy_kl_after": float("nan"),
        "holdout_policy_kl_reduction": float("nan"),
        "holdout_policy_kl_bn_before": float("nan"),
        "holdout_policy_kl_bn_after": float("nan"),
        "holdout_policy_kl_bn_reduction": float("nan"),
        "holdout_value_wdl_ce_before": float("nan"),
        "holdout_value_wdl_ce_after": float("nan"),
        "holdout_value_wdl_ce_reduction": float("nan"),
        "holdout_value_brier_before": float("nan"),
        "holdout_value_brier_after": float("nan"),
        "holdout_value_brier_reduction": float("nan"),
        "holdout_value_mae_before": float("nan"),
        "holdout_value_mae_after": float("nan"),
        "holdout_value_mae_reduction": float("nan"),
        "holdout_root_q_mae_before": float("nan"),
        "holdout_root_q_mae_after": float("nan"),
        "holdout_root_q_mae_reduction": float("nan"),
        "holdout_value_wdl_ce_bn_before": float("nan"),
        "holdout_value_wdl_ce_bn_after": float("nan"),
        "holdout_value_wdl_ce_bn_reduction": float("nan"),
        "holdout_value_brier_bn_before": float("nan"),
        "holdout_value_brier_bn_after": float("nan"),
        "holdout_value_brier_bn_reduction": float("nan"),
        "holdout_value_mae_bn_before": float("nan"),
        "holdout_value_mae_bn_after": float("nan"),
        "holdout_value_mae_bn_reduction": float("nan"),
        "holdout_root_q_mae_bn_before": float("nan"),
        "holdout_root_q_mae_bn_after": float("nan"),
        "holdout_root_q_mae_bn_reduction": float("nan"),
    }
    for phase_name in ("opening", "middlegame", "endgame"):
        metrics[f"holdout_root_q_mae_{phase_name}_reduction"] = float("nan")
    if not _same_policy_rows(before, after):
        return metrics

    if noncorrection_mask is not None:
        mask = _audit_vector(before, noncorrection_mask, torch.bool)
        if mask is not None:
            finite = mask & torch.isfinite(before.target_kl) & torch.isfinite(after.target_kl)
            metrics["holdout_noncorrection_rows"] = int(finite.sum())
            metrics["holdout_noncorrection_kl_reduction"] = _finite_mean(
                before.target_kl[finite] - after.target_kl[finite]
            )

    policy_before, policy_after = _paired_means(before.target_kl, after.target_kl)
    policy_bn_before, policy_bn_after = _paired_means(before.bn_target_kl, after.bn_target_kl)
    value_ce_before, value_ce_after = _paired_means(before.value_wdl_ce, after.value_wdl_ce)
    value_brier_before, value_brier_after = _paired_means(before.value_brier, after.value_brier)
    value_mae_before, value_mae_after = _paired_means(before.value_mae, after.value_mae)
    root_q_mae_before, root_q_mae_after = _paired_means(before.root_q_error.abs(), after.root_q_error.abs())
    value_ce_bn_before, value_ce_bn_after = _paired_means(before.bn_value_wdl_ce, after.bn_value_wdl_ce)
    value_brier_bn_before, value_brier_bn_after = _paired_means(before.bn_value_brier, after.bn_value_brier)
    value_mae_bn_before, value_mae_bn_after = _paired_means(before.bn_value_mae, after.bn_value_mae)
    root_q_bn_before, root_q_bn_after = _paired_means(
        before.bn_root_q_error.abs() if before.bn_root_q_error is not None else None,
        after.bn_root_q_error.abs() if after.bn_root_q_error is not None else None,
    )
    metrics.update({
        "holdout_rows": int(after.rows),
        "holdout_policy_kl_before": policy_before,
        "holdout_policy_kl_after": policy_after,
        "holdout_policy_kl_reduction": policy_before - policy_after,
        "holdout_policy_kl_bn_before": policy_bn_before,
        "holdout_policy_kl_bn_after": policy_bn_after,
        "holdout_policy_kl_bn_reduction": policy_bn_before - policy_bn_after,
        "holdout_value_wdl_ce_before": value_ce_before,
        "holdout_value_wdl_ce_after": value_ce_after,
        "holdout_value_wdl_ce_reduction": value_ce_before - value_ce_after,
        "holdout_value_brier_before": value_brier_before,
        "holdout_value_brier_after": value_brier_after,
        "holdout_value_brier_reduction": value_brier_before - value_brier_after,
        "holdout_value_mae_before": value_mae_before,
        "holdout_value_mae_after": value_mae_after,
        "holdout_value_mae_reduction": value_mae_before - value_mae_after,
        "holdout_root_q_mae_before": root_q_mae_before,
        "holdout_root_q_mae_after": root_q_mae_after,
        "holdout_root_q_mae_reduction": root_q_mae_before - root_q_mae_after,
        "holdout_value_wdl_ce_bn_before": value_ce_bn_before,
        "holdout_value_wdl_ce_bn_after": value_ce_bn_after,
        "holdout_value_wdl_ce_bn_reduction": value_ce_bn_before - value_ce_bn_after,
        "holdout_value_brier_bn_before": value_brier_bn_before,
        "holdout_value_brier_bn_after": value_brier_bn_after,
        "holdout_value_brier_bn_reduction": value_brier_bn_before - value_brier_bn_after,
        "holdout_value_mae_bn_before": value_mae_bn_before,
        "holdout_value_mae_bn_after": value_mae_bn_after,
        "holdout_value_mae_bn_reduction": value_mae_bn_before - value_mae_bn_after,
        "holdout_root_q_mae_bn_before": root_q_bn_before,
        "holdout_root_q_mae_bn_after": root_q_bn_after,
        "holdout_root_q_mae_bn_reduction": root_q_bn_before - root_q_bn_after,
    })
    for phase_id, phase_name in enumerate(("opening", "middlegame", "endgame")):
        paired_mask = (
            before.phase.eq(phase_id)
            & after.phase.eq(phase_id)
            & torch.isfinite(before.root_q_error)
            & torch.isfinite(after.root_q_error)
        )
        if bool(paired_mask.any()):
            before_mae = float(before.root_q_error[paired_mask].abs().mean().item())
            after_mae = float(after.root_q_error[paired_mask].abs().mean().item())
            metrics[f"holdout_root_q_mae_{phase_name}_reduction"] = before_mae - after_mae
    return metrics


def trained_correction_metrics(before, after, applied):
    """Measure fit on fresh sampled corrections that reached an optimizer step."""
    metrics = {
        "trained_correction_rows": 0,
        "trained_correction_top1_before": float("nan"),
        "trained_correction_top1_after": float("nan"),
        "trained_correction_top1_gain": float("nan"),
        "trained_correction_probability_gain": float("nan"),
        "trained_correction_kl_reduction": float("nan"),
    }
    if not _same_policy_rows(before, after):
        return metrics
    mask = _audit_vector(before, applied, torch.bool)
    if mask is None:
        return metrics
    mask = mask.clone()
    for snapshot in (before, after):
        mask &= torch.isfinite(snapshot.target_probability) & torch.isfinite(snapshot.target_kl)
    if not mask.any():
        return metrics
    first = before.top1[mask].float().mean().item()
    last = after.top1[mask].float().mean().item()
    metrics.update({
        "trained_correction_rows": int(mask.sum().item()),
        "trained_correction_top1_before": first,
        "trained_correction_top1_after": last,
        "trained_correction_top1_gain": last - first,
        "trained_correction_probability_gain": (
            after.target_probability[mask] - before.target_probability[mask]
        ).mean().item(),
        "trained_correction_kl_reduction": (
            before.target_kl[mask] - after.target_kl[mask]
        ).mean().item(),
    })
    return metrics


def correction_transfer_by_budget(before, after, counts, nominal, *, applied=None):
    """Compare the same corrections before/after, grouped by effective root work."""
    if not _same_policy_rows(before, after) or not nominal:
        return {}
    counts = torch.as_tensor(counts, dtype=torch.long).reshape(-1)
    expected = before.valid_policy_rows.numel() if before.valid_policy_rows is not None else before.rows
    if counts.numel() != expected:
        return {}
    eligible = torch.ones_like(counts, dtype=torch.bool)
    if applied is not None:
        applied = torch.as_tensor(applied, dtype=torch.bool).reshape(-1)
        if applied.numel() != expected:
            return {}
        eligible &= applied
    result = {}
    for label, group in (
        ("unknown", counts < 0),
        ("below_nominal", (counts >= 0) & (counts < nominal)),
        ("nominal_to_4_3", (counts >= nominal) & (3 * counts < 4 * nominal)),
        ("at_least_4_3", 3 * counts >= 4 * nominal),
    ):
        metrics = trained_correction_metrics(before, after, eligible & group)
        if metrics["trained_correction_rows"]:
            result[label] = {
                name.removeprefix("trained_correction_"): value
                for name, value in metrics.items()
            }
    return result


def correction_audit_metrics(
    before: CorrectionAuditSnapshot | None,
    after: CorrectionAuditSnapshot | None,
    *,
    previous_after: CorrectionAuditSnapshot | None = None,
    previous_now: CorrectionAuditSnapshot | None = None,
) -> dict[str, float | int]:
    """Summarize direct uptake and one-iteration retention."""

    metrics: dict[str, float | int] = {
        "correction_audit_rows": 0,
        "correction_audit_q_delta_mean": float("nan"),
        "correction_audit_target_entropy_mean": float("nan"),
        "correction_audit_candidate_rows": 0,
        "correction_audit_eligible_rows": 0,
        "correction_audit_correction_fraction": float("nan"),
        "correction_audit_coverage": float("nan"),
        "correction_audit_top1_before": float("nan"),
        "correction_audit_top1_after": float("nan"),
        "correction_audit_top1_gain": float("nan"),
        "correction_audit_target_probability_before": float("nan"),
        "correction_audit_target_probability_after": float("nan"),
        "correction_audit_target_probability_gain": float("nan"),
        "correction_audit_target_kl_before": float("nan"),
        "correction_audit_target_kl_after": float("nan"),
        "correction_audit_target_kl_reduction": float("nan"),
        "correction_audit_target_kl_closed_fraction": float("nan"),
        "correction_audit_bn_top1_before": float("nan"),
        "correction_audit_bn_top1_after": float("nan"),
        "correction_audit_bn_top1_gain": float("nan"),
        "correction_audit_bn_target_probability_before": float("nan"),
        "correction_audit_bn_target_probability_after": float("nan"),
        "correction_audit_bn_target_probability_gain": float("nan"),
        "correction_audit_bn_target_kl_before": float("nan"),
        "correction_audit_bn_target_kl_after": float("nan"),
        "correction_audit_bn_target_kl_reduction": float("nan"),
        "correction_audit_bn_target_kl_closed_fraction": float("nan"),
        "correction_audit_retention": float("nan"),
        "correction_audit_retention_rows": 0,
        "correction_audit_retention_target_probability_delta": float("nan"),
        "correction_audit_retention_target_kl_delta": float("nan"),
        "correction_audit_retention_top1_gained": float("nan"),
        "correction_audit_retention_top1_lost": float("nan"),
    }
    if _same_policy_rows(before, after):
        top1_before = float(before.top1.float().mean().item())
        top1_after = float(after.top1.float().mean().item())
        probability_before, probability_after = _paired_means(before.target_probability, after.target_probability)
        target_kl_before, target_kl_after = _paired_means(before.target_kl, after.target_kl)
        target_kl_reduction = target_kl_before - target_kl_after

        bn_top1_before, bn_top1_after = _paired_means(before.bn_top1, after.bn_top1)
        bn_probability_before, bn_probability_after = _paired_means(before.bn_target_probability, after.bn_target_probability)
        bn_target_kl_before, bn_target_kl_after = _paired_means(before.bn_target_kl, after.bn_target_kl)
        bn_target_kl_reduction = bn_target_kl_before - bn_target_kl_after

        metrics.update({
            "correction_audit_rows": after.rows,
            "correction_audit_q_delta_mean": _finite_mean(before.search_q_delta),
            "correction_audit_target_entropy_mean": _finite_mean(before.target_entropy),
            "correction_audit_top1_before": top1_before,
            "correction_audit_top1_after": top1_after,
            "correction_audit_top1_gain": top1_after - top1_before,
            "correction_audit_target_probability_before": probability_before,
            "correction_audit_target_probability_after": probability_after,
            "correction_audit_target_probability_gain": probability_after - probability_before,
            "correction_audit_target_kl_before": target_kl_before,
            "correction_audit_target_kl_after": target_kl_after,
            "correction_audit_target_kl_reduction": target_kl_reduction,
            "correction_audit_target_kl_closed_fraction": (
                target_kl_reduction / max(1e-8, target_kl_before)
            ),
            "correction_audit_bn_top1_before": bn_top1_before,
            "correction_audit_bn_top1_after": bn_top1_after,
            "correction_audit_bn_top1_gain": bn_top1_after - bn_top1_before,
            "correction_audit_bn_target_probability_before": bn_probability_before,
            "correction_audit_bn_target_probability_after": bn_probability_after,
            "correction_audit_bn_target_probability_gain": (
                bn_probability_after - bn_probability_before
            ),
            "correction_audit_bn_target_kl_before": bn_target_kl_before,
            "correction_audit_bn_target_kl_after": bn_target_kl_after,
            "correction_audit_bn_target_kl_reduction": bn_target_kl_reduction,
            "correction_audit_bn_target_kl_closed_fraction": (
                bn_target_kl_reduction / max(1e-8, bn_target_kl_before)
            ),
        })

    if _same_policy_rows(previous_after, previous_now):
        resolved = previous_after.top1.bool()
        current = previous_now.top1.bool()
        resolved_count = int(resolved.sum().item())
        metrics["correction_audit_retention_rows"] = resolved_count
        # Count transitions on all paired rows. Measure confidence drift only
        # on previously correct moves, including those that have since flipped.
        metrics["correction_audit_retention_top1_gained"] = int((~resolved & current).sum().item())
        metrics["correction_audit_retention_top1_lost"] = int((resolved & ~current).sum().item())
        if resolved_count > 0:
            metrics["correction_audit_retention"] = float(
                current[resolved].float().mean().item()
            )
            metrics["correction_audit_retention_target_probability_delta"] = _finite_mean(
                (previous_now.target_probability - previous_after.target_probability)[resolved]
            )
            metrics["correction_audit_retention_target_kl_delta"] = _finite_mean(
                (previous_now.target_kl - previous_after.target_kl)[resolved]
            )
    return metrics
