"""Read-only projections of the RL logs. No dependency on a learner or checkpoint."""

from __future__ import annotations

import csv
import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

from src.common.logger_helpers import _CSV_CONFIG_METADATA_KEY, _CSV_RESUME_METADATA_KEY
from .telemetry import arena_signals, audit_signals, difference, get as _get, number, ratio, replay_signals


def _object(raw):
    try:
        value = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


@dataclass
class Log:
    rows: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)
    resumes: list = field(default_factory=list)


def read_log(path):
    """Key by completed iteration, even if a side log is sparse after a resume."""
    log = Log()
    if not path or not Path(path).is_file():
        return log
    with open(path, newline="", encoding="utf-8-sig", errors="replace") as stream:
        header = None
        for line in csv.reader(stream):
            if not line:
                continue
            key = line[0].strip()
            if key.startswith("#"):
                if len(line) > 1 and key in (_CSV_CONFIG_METADATA_KEY, _CSV_RESUME_METADATA_KEY):
                    data = _object(line[1].replace("\0", ""))
                    config = data.get("reinforcement_learning")
                    if isinstance(config, dict):
                        log.config = config
                    markers = data.get("markers")
                    for marker in markers if isinstance(markers, list) else ():
                        x = number(_get(marker, "x"))
                        step = number(_get(marker, "completed_iteration"))
                        if step is None:
                            step = number(_get(marker, "completed_epoch"))
                        if x is not None or step is not None:
                            log.resumes.append(x if x is not None else step + 0.5)
                continue
            if header is None:
                header = line
                continue
            row = dict(zip(header, (cell.replace("\0", "") for cell in line)))
            step = number(row.get("iteration"))
            if step is not None and step >= 0 and step.is_integer():
                log.rows[int(step)] = row
    return log


def _scaled(value, scale):
    n = number(value)
    return n * scale if n is not None else None


def _score(row, prefix, field):
    count = number(row.get(prefix + "games"))
    if count is not None and count <= 0:
        return None
    key = prefix + field
    if key == "eval_score_rate":
        key = "score_rate"
    return _scaled(row.get(key), 100)


def progress_row(iteration, main, quality, performance, exposure):
    """Keep missing evaluations empty. A score of zero is a valid observation."""
    def metric(key):
        value = number(main.get(key))
        return value if value is not None else number(quality.get(key))

    def net(group):
        return difference(metric(f"holdout_{group}_gained"), metric(f"holdout_{group}_lost"))

    # Only a previously missed correction can be acquired. Only a previously
    # correct agreement can be lost. Keep empty cohorts distinct from 0%.
    transfer = _get(exposure, "holdout_policy_transfer")
    missed = difference(
        _get(transfer, "corrections", "rows"), _get(transfer, "corrections", "correct_before"),
    )
    confirmed = _get(transfer, "prior_agreement", "correct_before")
    ranks = _get(transfer, "corrections", "by_initial_rank")
    reanalysis = _object(quality.get("reanalyse_log_json"))
    stability = reanalysis.get("correction_stability_before_filter")
    same = number(_get(stability, "confirmed", "rows"))
    changed = number(_get(stability, "changed", "rows"))
    rechecked = same + changed if same is not None and changed is not None else None

    def acquired_pct(group):
        return _scaled(ratio(_get(ranks, group, "acquired"), _get(ranks, group, "rows")), 100)

    def pct(key):
        return _scaled(metric(key), 100)

    planned = metric("optimizer_steps_planned")
    arena = _object(main.get("promotion_arena_json"))
    valid_arena = arena.get("status") in {"accept", "reject", "inconclusive"}
    warning = main.get("holdout_top1_regression_warning")
    if isinstance(warning, str):
        warning = {"true": True, "false": False, "1": True, "0": False}.get(warning.lower())

    return {
        "iteration": iteration,
        "training_phase": main.get("training_phase"),
        "learner_version_before": metric("learner_version_before"),
        "selfplay_actor": main.get("selfplay_actor") or quality.get("selfplay_actor"),
        "actor_version": metric("actor_version"),
        "best_iteration_before": metric("best_iteration_before"),
        "best_iteration": metric("best_iteration"),
        "guard_failures_after": metric("learner_guard_failures"),
        "learner_safe_after": metric("learner_actor_safe"),
        "mcts_eval_scheduled": metric("mcts_eval_scheduled"),
        "mcts_eval_in_iterations": metric("mcts_eval_in_iterations"),
        "eval_stage": main.get("eval_stage"),
        "arena_test_method": main.get("arena_test_method"),
        "arena_status": main.get("arena_status"),
        "arena_reason": main.get("arena_reason") or arena.get("reason"),
        "arena_dispatches": number(arena.get("dispatches")),
        "arena_dispatched_games": number(arena.get("dispatched_games")),
        "arena_promote_e": number(arena.get("e_value_accept")) if valid_arena else None,
        "arena_promote_threshold": ratio(1, arena.get("alpha")) if valid_arena else None,
        "arena_reject_e": number(arena.get("e_value_reject")) if valid_arena else None,
        "arena_reject_threshold": ratio(1, arena.get("beta")) if valid_arena else None,
        "eval_games": metric("eval_games"),
        "eval_unique_openings": metric("eval_unique_openings"),
        **{key: metric(key) for key in ("eval_wins", "eval_draws", "eval_losses", "eval_unresolved")},
        "arena_avg_simulations": metric("eval_mcts_avg_simulations"),
        "arena_pct": _score(main, "eval_", "score_rate"),
        "arena_se_pp": _score(main, "eval_", "score_se"),
        "nn_games": metric("no_mcts_games"),
        "nn_pct": _score(main, "no_mcts_", "score_rate"),
        "nn_se_pp": _score(main, "no_mcts_", "score_se"),
        "anchor_games": metric("anchor_games"),
        "anchor_pct": _score(main, "anchor_", "score_rate"),
        "historical_eval_reference": main.get("historical_eval_reference"),
        "historical_eval_iteration": metric("historical_eval_iteration"),
        "historical_eval_games": metric("historical_eval_games"),
        "historical_eval_pct": _score(main, "historical_eval_", "score_rate"),
        "promotion_status": main.get("promotion_status"),
        **{f"estimated_elo_{model}{suffix}": metric(f"estimated_elo_{model}{suffix}")
           for model in ("nn", "mcts") for suffix in ("", "_ci95_low", "_ci95_high")},
        "estimated_elo_mcts_simulations": metric("estimated_elo_mcts_simulations"),
        "played_positions": metric("played_positions"),
        "positions_added": metric("positions_added"),
        "selfplay_completed_games": metric("selfplay_completed_games"),
        "selfplay_draw_pct": _scaled(quality.get("selfplay_draw_rate"), 100),
        "mcts_changed_pct": _scaled(quality.get("mcts_prior_changed_rate"), 100),
        "train_draws_per_new_position": metric("train_applied_draw_ratio"),
        "train_draws_per_replay_position": ratio(metric("train_applied_draws"), metric("replay_size")),
        "optimizer_steps_planned": planned if planned is not None else metric("train_steps"),
        "optimizer_steps_applied": metric("optimizer_steps_applied"),
        "averaged_snapshots": metric("averaged_snapshots"),
        "policy_update_steps": metric("policy_update_steps"),
        "value_update_steps": metric("value_update_steps"),
        "train_applied_draws": metric("train_applied_draws"),
        "train_policy_supervised_draws": metric("train_policy_supervised_draws"),
        "train_wdl_supervised_draws": metric("train_wdl_supervised_draws"),
        "policy_loss_weight": metric("policy_loss_weight"),
        "avg_loss": metric("avg_loss"),
        "policy_loss": metric("policy_loss"),
        "value_loss": metric("value_loss"),
        "train_policy_top1_pct": _scaled(main.get("policy_top1_acc"), 100),
        "learning_rate": metric("learning_rate"),
        "grad_total_norm_max": metric("grad_total_norm_max"),
        "grad_clip_pct": pct("grad_clip_fraction"),
        "holdout_rows": metric("holdout_policy_rows") or metric("holdout_rows"),
        "holdout_policy_games": metric("holdout_policy_games"),
        "holdout_top1_before_pct": pct("holdout_top1_before"),
        "holdout_top1_after_pct": pct("holdout_top1_after"),
        "holdout_top1_gain_pp": pct("holdout_top1_gain"),
        "holdout_top3_gain_pp": pct("holdout_top3_gain"),
        "holdout_mrr_gain": metric("holdout_mrr_gain"),
        "top1_gained": metric("holdout_top1_gained"),
        "top1_lost": metric("holdout_top1_lost"),
        "top1_net": net("top1"),
        "corrections_net": net("corrections"),
        "corrections_rank2_rows": number(_get(ranks, "second", "rows")),
        "corrections_rank2_to_top1_pct": acquired_pct("second"),
        "corrections_rank3plus_rows": number(_get(ranks, "third_or_lower", "rows")),
        "corrections_rank3plus_to_top1_pct": acquired_pct("third_or_lower"),
        "prior_agreement_net": net("prior_agreement"),
        "corrections_learned_pct": _scaled(ratio(_get(transfer, "corrections", "gained"), missed), 100),
        "prior_agreement_forgotten_pct": _scaled(ratio(_get(transfer, "prior_agreement", "lost"), confirmed), 100),
        "top1_se_pp": pct("holdout_top1_gain_se"),
        "top1_regression_warning": warning,
        "trained_correction_gain_pp": pct("trained_correction_top1_gain"),
        "heldout_correction_gain_pp": pct("correction_audit_top1_gain"),
        "trained_correction_kl_reduction": metric("trained_correction_kl_reduction"),
        "heldout_correction_kl_reduction": metric("correction_audit_target_kl_reduction"),
        "reanalyse_trained": number(reanalysis.get("trained_unique")),
        "rechecked_corrections": rechecked,
        "rechecked_same_move_pct": _scaled(ratio(same, rechecked), 100),
        "correction_retention_pct": pct("correction_audit_retention"),
        "retention_rows": metric("correction_audit_retention_rows"),
        "holdout_policy_kl_reduction": metric("holdout_policy_kl_reduction"),
        "holdout_policy_kl_reduction_se": metric("holdout_policy_kl_reduction_se"),
        "holdout_value_brier_reduction": metric("holdout_value_brier_reduction"),
        "brier_se": metric("holdout_brier_reduction_se"),
        "holdout_wdl_games": metric("holdout_wdl_games"),
        "holdout_calibration_brier_reduction": metric("holdout_calibration_brier_reduction"),
        "holdout_optimizer_brier_reduction": metric("holdout_optimizer_brier_reduction"),
        "holdout_optimizer_brier_se": metric("holdout_optimizer_brier_se"),
        "draw_bias_pp": pct("holdout_draw_bias_after"),
        "fresh_applied_pct": _scaled(exposure.get("fresh_applied_fraction"), 100),
        "fresh_corrections_drawn_pct": _scaled(ratio(
            metric("fresh_corrections_applied_unique"), metric("fresh_corrections_eligible_unique"),
        ), 100),
        "replay_version_weight_applied": metric("replay_version_weight_applied"),
        "adaptive_policy_protection": metric("adaptive_policy_protection"),
        "backbone_lr_factor": metric("backbone_lr_factor"),
        "next_backbone_lr_factor": metric("next_backbone_lr_factor"),
        "policy_drift_pp": pct("policy_drift_mean"),
        "older_policy_drift_pp": pct("older_policy_drift_mean"),
        "grad_skipped_steps": metric("grad_skipped_steps"),
        "grad_no_active_objective_steps": metric("grad_no_active_objective_steps"),
        "played_positions_per_sec": number(performance.get("played_positions_per_sec")),
        "train_samples_per_sec": metric("train_samples_per_sec"),
        "iteration_min": _scaled(performance.get("iteration_total_time_s"), 1 / 60),
    }


def records(main, quality, performance, *, primary):
    """Build the same signals for the dashboard and the compact export."""
    for i in sorted(primary.rows):
        if i == 0:  # Initial rating only, never a learner update.
            continue
        m, q, p = (log.rows.get(i, {}) for log in (main, quality, performance))
        exposure = _object(q.get("train_exposures_json"))
        # Older schema versions stored paired metrics only in JSON. Prefer
        # observed flat columns, including a real zero or False, when present.
        signals = {**audit_signals(exposure), **replay_signals(exposure),
                   **arena_signals(_object(m.get("promotion_arena_json")))}
        m = {**m, **{k: v for k, v in signals.items() if m.get(k) in ("", None)}}
        progress = progress_row(i, m, q, p, exposure)
        row = {**p, **q, **m, **progress}
        for key in ("trained_correction_top1_gain", "correction_audit_top1_gain",
                    "correction_audit_retention_top1_gained", "correction_audit_retention_top1_lost"):
            if number(row.get(key)) is None:
                row[key] = number(q.get(key))
        row["versions"] = exposure.get("versions")
        for group in ("below_nominal", "nominal_to_4_3", "at_least_4_3"):
            subset = _get(exposure, "correction_transfer_by_budget", "holdout", group)
            if (number(_get(subset, "rows")) or 0) > 0:
                row["gain_" + group] = _scaled(_get(subset, "top1_gain"), 100)
                row["count_" + group] = number(subset["rows"])
        row["all_pp"] = progress["holdout_top1_gain_pp"]
        for group in ("corrections", "prior_agreement"):
            row[group + "_pp"] = _scaled(ratio(progress[group + "_net"], m.get("holdout_" + group + "_rows")), 100)
        row["progress"] = progress
        yield row


def write_progress(path, rows):
    """Replace as a unit. A spreadsheet locking the summary must not stop training."""
    path = Path(path)
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode="w", newline="", encoding="utf-8", dir=path.parent,
                                prefix=path.stem + ".", delete=False) as out:
            tmp = Path(out.name)
            writer = csv.DictWriter(out, fieldnames=list(rows[0]["progress"]))
            writer.writeheader()
            for row in rows:
                writer.writerow({
                    key: format(value, ".9g") if isinstance(value, float) else value
                    for key, value in row["progress"].items()
                })
        tmp.replace(path)
    except OSError as exc:
        warnings.warn(f"Cannot update RL summary {path}: {exc}", RuntimeWarning)
    finally:
        if tmp is not None and tmp.exists():
            tmp.unlink(missing_ok=True)
