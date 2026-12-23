"""Iteration-level observations only. Never used to choose moves or promote models."""

from __future__ import annotations

import math
from dataclasses import dataclass


def number(value):
    try:
        value = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return value if math.isfinite(value) else None


def get(data, *path):
    for key in path:
        if not isinstance(data, dict):
            return None
        data = data.get(key)
    return data


def difference(first, second):
    a, b = number(first), number(second)
    return a - b if a is not None and b is not None else None


def ratio(numerator, denominator):
    n, d = number(numerator), number(denominator)
    return n / d if n is not None and d is not None and d > 0 else None


@dataclass
class UpdateCounts:
    """Only call record() on a step accepted by the optimizer guard."""

    applied: int = 0
    policy_steps: int = 0
    value_steps: int = 0
    policy_rows: int = 0
    wdl_rows: int = 0
    reply_rows: int = 0
    reply_ce_sum: float = 0.0

    def record(self, metrics):
        self.applied += 1
        self.policy_steps += int(metrics["policy_active"])
        self.value_steps += int(metrics["value_active"])
        if metrics["train_policy_loss"]:
            self.policy_rows += metrics["positive_weight_policy_rows"]
        if metrics["train_value_loss"]:
            self.wdl_rows += metrics["value_rows"]
        replies = metrics["reply_head_rows"]
        if replies:
            self.reply_rows += replies
            self.reply_ce_sum += replies * metrics["reply_head_loss"]

    def summary(self, *, warmup, planned, draws, fresh):
        if not self.applied:
            phase = "no_update"
        elif warmup:
            phase = "value_warmup"
        elif self.policy_steps and self.value_steps:
            phase = "joint"
        elif self.policy_steps:
            phase = "policy_only"
        else:
            phase = "value_only"
        return {
            "training_phase": phase,
            "optimizer_steps_planned": planned,
            "optimizer_steps_applied": self.applied,
            "policy_update_steps": self.policy_steps,
            "value_update_steps": self.value_steps,
            "train_applied_draws": draws,
            "train_fresh_applied_draws": fresh,
            "train_policy_supervised_draws": self.policy_rows,
            "train_wdl_supervised_draws": self.wdl_rows,
            "reply_head_rows": self.reply_rows,
            "reply_head_loss": ratio(self.reply_ce_sum, self.reply_rows),
        }


def audit_signals(exposure):
    """Project the same per-iteration data for new CSVs and older JSON sidecars."""
    transfer = get(exposure, "holdout_policy_transfer")
    all_rows = get(transfer, "all")
    calibration = get(exposure, "il_wdl_calibration")
    optimizer = get(calibration, "holdout_optimizer_brier_change")
    brier = get(exposure, "holdout_brier_change")
    # When the calibration was applied, only the separately measured snapshot
    # isolates the optimizer. Never fill a missing snapshot with the whole change.
    calibrated = get(calibration, "main", "accepted")
    if "il_wdl_calibration" in exposure and (
        calibration is None or calibrated is False or get(calibration, "reason")
    ):
        optimizer = brier
    result = {
        "holdout_policy_rows": number(get(all_rows, "rows")),
        "holdout_policy_games": number(get(all_rows, "kl_reduction_games")) or number(get(all_rows, "games")),
        "holdout_top1_before": ratio(get(all_rows, "correct_before"), get(all_rows, "rows")),
        "holdout_top1_after": ratio(get(all_rows, "correct_after"), get(all_rows, "rows")),
        "holdout_top1_gained": number(get(all_rows, "gained")),
        "holdout_top1_lost": number(get(all_rows, "lost")),
        "holdout_top1_gain_se": number(get(all_rows, "top1_game_cluster_se")),
        "holdout_top1_regression_warning": get(all_rows, "regression_warning"),
        "holdout_policy_kl_reduction_se": number(get(all_rows, "kl_reduction_game_cluster_se")),
        "holdout_wdl_games": number(get(brier, "games")),
        "holdout_wdl_rows": number(get(brier, "positions")),
        "holdout_brier_reduction_se": number(get(brier, "game_cluster_se")),
        "il_wdl_calibration_applied": calibrated,
        "holdout_optimizer_brier_reduction": number(get(optimizer, "reduction")),
        "holdout_optimizer_brier_se": number(get(optimizer, "game_cluster_se")),
        "holdout_calibration_brier_reduction": (
            difference(get(brier, "reduction"), get(optimizer, "reduction")) if calibrated else None
        ),
    }
    for key in ("top3", "mrr"):
        for when in ("before", "after"):
            result[f"holdout_{key}_{when}"] = number(get(all_rows, f"{key}_{when}"))
    for key in ("top1", "top3", "mrr"):
        result[f"holdout_{key}_gain"] = difference(result[f"holdout_{key}_after"], result[f"holdout_{key}_before"])
    for group in ("corrections", "prior_agreement"):
        for key in ("rows", "gained", "lost"):
            result[f"holdout_{group}_{key}"] = number(get(transfer, group, key))
    for when in ("before", "after"):
        stats = get(exposure, "holdout_wdl_calibration", when, "all")
        for key in ("win", "draw", "loss"):
            result[f"holdout_{key}_bias_{when}"] = difference(
                get(stats, key, "predicted"), get(stats, key, "observed"),
            )
        result[f"holdout_decisive_accuracy_{when}"] = number(get(stats, "decisive_sign_accuracy"))
    return result


def replay_signals(exposure):
    drift = get(exposure, "policy_drift")
    fresh = get(exposure, "fresh_policy_corrections")
    result = {
        "actor_version": number(get(drift, "actor_version")),
        "learner_version_before": number(get(drift, "learner_version")),
        "replay_version_weight_applied": number(get(exposure, "version_weight")),
        "backbone_lr_factor": number(get(drift, "backbone_lr_factor")),
        "next_backbone_lr_factor": number(get(drift, "next_backbone_lr_factor")),
        "adaptive_policy_protection": number(get(drift, "adaptive_policy_protection")),
        "policy_drift_mean": number(get(drift, "mean_absolute_change")),
        "older_policy_drift_mean": number(get(drift, "older_mean_absolute_change")),
        "iteration_policy_kl_penalty": number(get(exposure, "iteration_kl", "mean_policy_penalty")),
        "iteration_wdl_kl_penalty": number(get(exposure, "iteration_kl", "mean_wdl_penalty")),
    }
    for key in ("drift_rows", "older_rows", "retention_rows", "discount_rows"):
        result["policy_" + key] = number(get(drift, key))
    for key in ("eligible_unique", "planned_unique", "applied_unique"):
        result["fresh_corrections_" + key] = number(get(fresh, key))
    return result


def arena_signals(arena):
    return {"arena_" + key: get(arena, key) for key in (
        "test_method", "status", "reason", "null_score", "alternative_score",
        "log_e_value_accept", "log_e_value_reject",
    )}


ITERATION_COLUMNS = (
    "averaged_snapshots",
    "selfplay_actor", "best_iteration_before", "policy_loss_weight", "train_policy_entropy",
    "mcts_eval_scheduled", "nn_eval_scheduled", "mcts_eval_in_iterations",
    *UpdateCounts().summary(warmup=False, planned=0, draws=0, fresh=0),
    *audit_signals({}), *replay_signals({}), *arena_signals({}),
)
