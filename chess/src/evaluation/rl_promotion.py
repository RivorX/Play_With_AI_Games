"""Shared statistical contracts for RL checkpoint selection and promotion.

MCTS selector and independent confirmation decide promotion. Raw-NN results
remain diagnostic and are never pooled into an MCTS promotion decision.
"""

from __future__ import annotations

import math
from collections import defaultdict
from numbers import Real
from statistics import NormalDist


def empty_eval_stats():
    return {
        "wins": 0,
        "draws": 0,
        "losses": 0,
        "unresolved": 0,
        "score_rate": 0.0,
        "win_rate": 0.0,
        "draw_rate": 0.0,
        "loss_rate": 0.0,
        "num_games": 0,
        "resolved_games": 0,
    }


def safe_score_rate(wins, draws, losses):
    total = int(wins or 0) + int(draws or 0) + int(losses or 0)
    return (
        (float(wins or 0) + 0.5 * float(draws or 0)) / float(total)
        if total > 0 else 0.0
    )


def score_rate_standard_error(score_rate, num_games, standard_error=None):
    games = max(1.0, float(num_games or 1))
    score = max(0.0, min(1.0, float(score_rate or 0.0)))
    if standard_error is None:
        return math.sqrt(score * (1.0 - score) / games)
    error = float(standard_error)
    # Invalid telemetry is missing evidence, never zero uncertainty.
    return max(0.0, error) if math.isfinite(error) else float("inf")


def score_rate_lower_bound(score_rate, num_games, z=1.28, standard_error=None):
    """Conservative one-sided normal lower bound for a [0, 1] game score."""
    score = max(0.0, min(1.0, float(score_rate or 0.0)))
    z_value = max(0.0, float(z or 0.0))
    return max(0.0, score - z_value * score_rate_standard_error(
        score, num_games, standard_error
    ))


def score_rate_upper_bound(score_rate, num_games, z=1.28, standard_error=None):
    """One-sided normal upper bound paired with ``score_rate_lower_bound``."""
    score = max(0.0, min(1.0, float(score_rate or 0.0)))
    z_value = max(0.0, float(z or 0.0))
    return min(1.0, score + z_value * score_rate_standard_error(
        score, num_games, standard_error
    ))


def paired_score_standard_error(game_scores, opening_count=None):
    """Estimate score uncertainty from paired colors, clustered by opening."""
    pairs = defaultdict(list)
    for game_idx, score in dict(game_scores or {}).items():
        pairs[int(game_idx) // 2].append(float(score))
    indexed_pair_scores = [
        (pair_idx, sum(values) / 2.0)
        for pair_idx, values in pairs.items()
        if len(values) == 2
    ]
    pair_scores = [score for _, score in indexed_pair_scores]
    pair_count = len(pair_scores)
    try:
        opening_count = int(opening_count) if opening_count is not None else 0
    except (TypeError, ValueError):
        opening_count = 0
    if opening_count > 0:
        clustered = defaultdict(list)
        for pair_idx, score in indexed_pair_scores:
            clustered[int(pair_idx) % opening_count].append(float(score))
        independent_scores = [
            sum(values) / len(values) for values in clustered.values()
        ]
    else:
        independent_scores = pair_scores
    independent_count = len(independent_scores)
    if independent_count < 2:
        return None, pair_count, independent_count
    mean = sum(independent_scores) / independent_count
    sample_variance = sum(
        (value - mean) ** 2 for value in independent_scores
    ) / (independent_count - 1)
    # Identical outcomes cannot imply certainty; the guard decays with n.
    smoothed_mean = (sum(independent_scores) + 0.5) / (independent_count + 1)
    variance_guard = smoothed_mean * (1.0 - smoothed_mean) / (
        independent_count * (independent_count + 1)
    )
    return math.sqrt(max(sample_variance / independent_count, variance_guard)), pair_count, independent_count


def attach_paired_score_stats(stats, game_scores, opening_count=None):
    stats = dict(stats or {})
    scores = {int(key): float(value) for key, value in dict(game_scores or {}).items()}
    score_se, pair_count, independent_count = paired_score_standard_error(
        scores, opening_count=opening_count
    )
    stats["game_scores"] = scores
    stats["paired_score_pairs"] = int(pair_count)
    stats["paired_score_unique_openings"] = int(independent_count)
    stats["paired_opening_count"] = int(opening_count or 0)
    stats["paired_score_se"] = score_se
    return stats


def combine_eval_stats(*stats_items):
    combined = empty_eval_stats()
    total_games = weighted_wins = weighted_draws = 0.0
    weighted_losses = weighted_unresolved = 0.0
    game_scores = {}
    seen_game_indices = set()
    duplicate_game_indices = set()
    inherited_errors = []
    opening_counts = set()
    combined_profile = {}
    for item in stats_items:
        if not item:
            continue
        weight = 1.0
        stats = item
        if isinstance(item, (tuple, list)) and len(item) == 2:
            stats, weight = item
        weight = max(0.0, float(weight or 0.0))
        if weight <= 0.0 or not stats:
            continue
        if stats.get("infrastructure_error"):
            inherited_errors.append(str(stats["infrastructure_error"]))
        weighted_wins += weight * float(stats.get("wins", 0) or 0)
        weighted_draws += weight * float(stats.get("draws", 0) or 0)
        weighted_losses += weight * float(stats.get("losses", 0) or 0)
        weighted_unresolved += weight * float(stats.get("unresolved", 0) or 0)
        total_games += weight * float(stats.get("num_games", 0) or 0)
        for key, value in dict(stats.get("profile", {}) or {}).items():
            if isinstance(value, (int, float)):
                combined_profile[key] = combined_profile.get(key, 0) + weight * value
        if weight == 1.0:
            for key, value in dict(stats.get("game_scores", {}) or {}).items():
                try:
                    index = int(key)
                    score = float(value)
                except (TypeError, ValueError, OverflowError):
                    continue
                if index in seen_game_indices:
                    duplicate_game_indices.add(index)
                seen_game_indices.add(index)
                game_scores[index] = score
            opening_count = int(stats.get("paired_opening_count", 0) or 0)
            if opening_count > 0:
                opening_counts.add(opening_count)

    combined["wins"] = int(round(weighted_wins))
    combined["draws"] = int(round(weighted_draws))
    combined["losses"] = int(round(weighted_losses))
    combined["unresolved"] = int(round(weighted_unresolved))
    combined["num_games"] = int(round(total_games))
    combined["resolved_games"] = max(0, combined["num_games"] - combined["unresolved"])
    if total_games > 0:
        combined["score_rate"] = float(
            (weighted_wins + 0.5 * (weighted_draws + weighted_unresolved)) / total_games
        )
        combined["win_rate"] = float(weighted_wins / total_games)
        combined["draw_rate"] = float((weighted_draws + weighted_unresolved) / total_games)
        combined["loss_rate"] = float(weighted_losses / total_games)
    combined["profile"] = combined_profile
    opening_count = next(iter(opening_counts)) if len(opening_counts) == 1 else None
    combined = attach_paired_score_stats(combined, game_scores, opening_count=opening_count)
    if duplicate_game_indices:
        indices = ", ".join(str(index) for index in sorted(duplicate_game_indices)[:8])
        inherited_errors.append("duplicate game indices while combining evaluation stages: " + indices)
    if len(opening_counts) > 1:
        inherited_errors.append("inconsistent paired opening counts while combining evaluation stages")
    if inherited_errors:
        combined["infrastructure_error"] = "; ".join(inherited_errors)
    return combined


def _paired_evidence_error(stats, expected_games, *, start_index=0, expected_openings=None):
    """Return a fail-closed reason unless all paired-game telemetry agrees."""
    stats = dict(stats or {})
    try:
        expected_games = int(expected_games)
        start_index = int(start_index)
        raw_games = stats["num_games"]
        if isinstance(raw_games, bool) or not isinstance(raw_games, Real):
            return "game count must be a numeric integer"
        games = int(raw_games)
        if float(raw_games) != games:
            return "game count must be a numeric integer"
        counts = [stats.get(key, 0) for key in ("wins", "draws", "losses", "unresolved")]
        if any(isinstance(value, bool) or not isinstance(value, Real) for value in counts):
            return "WDL counts must be numeric integers"
        parsed_counts = [int(value) for value in counts]
        if any(float(value) != parsed for value, parsed in zip(counts, parsed_counts)):
            return "WDL counts must be integers"
        wins, draws, losses, unresolved = parsed_counts
        score_map = dict(stats["game_scores"])
        parsed_scores = {}
        for key, value in score_map.items():
            if isinstance(key, bool):
                return "game score indices must be integers"
            if isinstance(key, Real):
                if not math.isfinite(float(key)) or float(key) != int(key):
                    return "game score indices must be integers"
                index = int(key)
            elif isinstance(key, str):
                # Historical JSON maps use stringified integer keys.
                index = int(key)
            else:
                return "game score indices must be integers"
            if index in parsed_scores:
                return "duplicate game indices in score map"
            if isinstance(value, bool) or not isinstance(value, Real):
                return "game scores must be numeric values"
            parsed_scores[index] = float(value)
        raw_pair_counts = (
            stats["paired_score_pairs"],
            stats["paired_score_unique_openings"],
            stats.get("paired_opening_count", 0) or 0,
        )
        if any(
            isinstance(value, bool) or not isinstance(value, Real)
            or float(value) != int(value)
            for value in raw_pair_counts
        ):
            return "paired counts must be numeric integers"
        reported_pairs, reported_openings, opening_count = map(int, raw_pair_counts)
        reported_se = float(stats["paired_score_se"])
        score_rate = float(stats["score_rate"])
    except (KeyError, TypeError, ValueError, OverflowError):
        return "required paired evaluation evidence is missing or malformed"
    if expected_games <= 0 or expected_games % 2 or start_index % 2:
        return "requested evaluation must contain complete colour-swapped pairs"
    if games != expected_games:
        return f"reported {games} games, expected {expected_games}"
    expected_indices = set(range(start_index, start_index + expected_games))
    if set(parsed_scores) != expected_indices:
        return "game score indices are not the requested contiguous range"
    scores = list(parsed_scores.values())
    if any(not math.isfinite(value) or value not in (0.0, 0.5, 1.0) for value in scores):
        return "game scores must be finite win/draw/loss values"
    if min(wins, draws, losses, unresolved) < 0:
        return "WDL counts cannot be negative"
    if wins + draws + losses + unresolved != expected_games:
        return "WDL counts do not sum to the requested game count"
    score_wins = sum(value == 1.0 for value in scores)
    score_draws = sum(value == 0.5 for value in scores)
    score_losses = sum(value == 0.0 for value in scores)
    if (wins, draws + unresolved, losses) != (score_wins, score_draws, score_losses):
        return "WDL counts disagree with per-game outcomes"
    expected_score = (wins + 0.5 * (draws + unresolved)) / float(expected_games)
    evidence_score = sum(scores) / float(expected_games)
    if (
        not math.isfinite(score_rate) or not 0.0 <= score_rate <= 1.0
        or abs(score_rate - expected_score) > 1e-9
        or abs(score_rate - evidence_score) > 1e-9
    ):
        return "aggregate score disagrees with WDL counts or per-game scores"
    if expected_openings is None:
        expected_openings = expected_games // 2
    if reported_pairs != expected_games // 2 or reported_openings != int(expected_openings):
        return "paired game or unique-opening counts do not match the requested suite"
    if opening_count < 0 or (opening_count and opening_count < expected_openings):
        return "paired opening count is inconsistent with the requested suite"
    derived_se, pair_count, independent_count = paired_score_standard_error(
        parsed_scores, opening_count=opening_count or None
    )
    if pair_count != expected_games // 2 or independent_count != int(expected_openings):
        return "per-game scores do not form the requested complete opening pairs"
    if (
        derived_se is None or not math.isfinite(reported_se) or reported_se < 0.0
        or abs(reported_se - derived_se) > max(1e-9, 1e-6 * derived_se)
    ):
        return "reported paired standard error disagrees with per-game evidence"
    return None


def promotion_eval_has_full_evidence(eval_stage, stats, expected_games):
    """Only complete paired selector evidence may nominate a checkpoint."""
    expected_games = int(expected_games)
    stats = dict(stats or {})
    try:
        reported_opening_count = int(stats.get("paired_opening_count", 0) or 0)
    except (TypeError, ValueError, OverflowError):
        return False
    return bool(
        str(eval_stage or "") == "funnel:advanced"
        and not stats.get("infrastructure_error")
        and reported_opening_count == expected_games // 2
        and _paired_evidence_error(stats, expected_games) is None
    )


def promotion_anchor_safety_decision(
    anchor_score_rate,
    anchor_score_lower_bound,
    anchor_no_mcts_score_rate,
    anchor_no_mcts_score_lower_bound,
    rl_cfg,
):
    """Keep every promoted best above the configured anchor floor."""
    if not bool(rl_cfg.get("promotion_require_anchor_non_regression", True)):
        return True, "anchor guard disabled"
    if anchor_score_rate is None or anchor_score_lower_bound is None:
        return False, "anchor evidence unavailable"
    score_floor = float(rl_cfg.get("promotion_anchor_min_score_rate", 0.50))
    lower_bound_floor = float(rl_cfg.get("promotion_anchor_score_lower_bound_min", 0.47))
    score = float(anchor_score_rate)
    lower_bound = float(anchor_score_lower_bound)
    mcts_safe = score >= score_floor and lower_bound >= lower_bound_floor
    reason = (
        f"anchor MCTS {score:.1%}, LB {lower_bound:.1%}; "
        f"required {score_floor:.1%}/{lower_bound_floor:.1%}"
    )
    if not bool(rl_cfg.get("promotion_anchor_no_mcts_gate_enabled", False)):
        return bool(mcts_safe), reason

    raw_score_floor = float(
        rl_cfg.get("promotion_anchor_no_mcts_score_rate_min", 0.50)
    )
    raw_lower_bound_floor = float(
        rl_cfg.get("promotion_anchor_no_mcts_score_lower_bound_min", 0.47)
    )
    if anchor_no_mcts_score_rate is None or anchor_no_mcts_score_lower_bound is None:
        return False, reason + "; anchor raw-NN evidence unavailable"
    try:
        raw_score = float(anchor_no_mcts_score_rate)
        raw_lower_bound = float(anchor_no_mcts_score_lower_bound)
    except (TypeError, ValueError, OverflowError):
        return False, reason + "; anchor raw-NN evidence invalid"
    if (
        not math.isfinite(raw_score)
        or not math.isfinite(raw_lower_bound)
        or not 0.0 <= raw_score <= 1.0
        or not 0.0 <= raw_lower_bound <= 1.0
    ):
        return False, reason + "; anchor raw-NN evidence invalid"
    raw_safe = (
        raw_score >= raw_score_floor
        and raw_lower_bound >= raw_lower_bound_floor
    )
    reason += (
        f"; anchor raw NN {raw_score:.1%}, LB {raw_lower_bound:.1%}; "
        f"required {raw_score_floor:.1%}/{raw_lower_bound_floor:.1%}"
    )
    return bool(mcts_safe and raw_safe), reason


def promotion_confirmation_decision(
    stats,
    *,
    suite_id,
    expected_suite_id,
    expected_games=192,
    expected_openings=96,
    score_min=0.53,
    lower_bound_min=0.50,
    z=1.645,
    expected_suite_ids=None,
):
    """Require complete paired evidence from a named independent suite."""
    stats = dict(stats or {})
    try:
        observed_games = int(stats.get("num_games", 0) or 0)
        observed_openings = int(stats.get("paired_score_unique_openings", 0) or 0)
        observed_pairs = int(stats.get("paired_score_pairs", 0) or 0)
        observed_opening_count = int(stats.get("paired_opening_count", 0) or 0)
        score_map = dict(stats.get("game_scores") or {})
        score_indices = {int(index) for index in score_map}
        score_values = [float(value) for value in score_map.values()]
        outcome_count = sum(
            int(stats.get(key, 0) or 0)
            for key in ("wins", "draws", "losses", "unresolved")
        )
    except (TypeError, ValueError):
        observed_games = observed_openings = observed_pairs = 0
        observed_opening_count = outcome_count = 0
        score_map, score_indices, score_values = {}, set(), []
    result = {
        "passed": False,
        "status": "",
        "score_rate": None,
        "score_lower_bound": None,
        "score_upper_bound": None,
        "score_se": None,
        "games": observed_games,
        "unique_openings": observed_openings,
        "suite_id": str(suite_id or ""),
        "simulations": None,
    }
    if stats.get("infrastructure_error"):
        result["status"] = "blocked: confirmation infrastructure error"
        result["error"] = str(stats.get("infrastructure_error"))
        return result
    if not expected_suite_id or str(suite_id or "") != str(expected_suite_id):
        result["status"] = "blocked: confirmation suite ID mismatch"
        return result
    if expected_suite_ids is not None:
        expected_suite_ids = [str(value) for value in expected_suite_ids]
        observed_suite_ids = [
            str(value) for value in (stats.get("suite_ids") or [])
        ]
        result["suite_ids"] = observed_suite_ids
        if not expected_suite_ids or observed_suite_ids != expected_suite_ids:
            result["status"] = "blocked: confirmation suite IDs mismatch"
            return result
    identity_fields = (
        ("candidate_model_state_sha256_before", "candidate_model_state_sha256_after"),
        ("opponent_model_state_sha256_before", "opponent_model_state_sha256_after"),
    )
    for before_key, after_key in identity_fields:
        before = stats.get(before_key)
        after = stats.get(after_key)
        if before is not None and after is not None and str(before) != str(after):
            result["status"] = "blocked: model state SHA changed during confirmation"
            result["error"] = f"{before_key} does not match {after_key}"
            return result
    expected_games = int(expected_games)
    expected_openings = int(expected_openings)
    if expected_games != 2 * expected_openings:
        result["status"] = "blocked: incomplete confirmation evidence"
        return result
    evidence_error = _paired_evidence_error(
        stats, expected_games, start_index=0, expected_openings=expected_openings
    )
    if evidence_error or observed_opening_count != expected_openings:
        result["status"] = "blocked: incomplete confirmation evidence"
        result["error"] = evidence_error or "paired opening count does not match the confirmation suite"
        return result
    try:
        score = float(stats["score_rate"])
        score_se = float(stats["paired_score_se"])
    except (KeyError, TypeError, ValueError):
        result["status"] = "blocked: confirmation score or paired SE unavailable"
        return result
    if (
        not math.isfinite(score) or not 0.0 <= score <= 1.0
        or not math.isfinite(score_se) or score_se < 0.0
    ):
        result["status"] = "blocked: invalid confirmation score or paired SE"
        return result
    if abs(sum(score_values) / float(expected_games) - score) > 1e-9:
        result["status"] = "blocked: confirmation score disagrees with game evidence"
        return result
    expected_score = (
        float(stats.get("wins", 0) or 0)
        + 0.5 * float(stats.get("draws", 0) or 0)
        + 0.5 * float(stats.get("unresolved", 0) or 0)
    ) / float(expected_games)
    if abs(expected_score - score) > 1e-9:
        result["status"] = "blocked: confirmation score disagrees with WDL counts"
        return result
    lower_bound = score_rate_lower_bound(score, expected_games, z, standard_error=score_se)
    upper_bound = score_rate_upper_bound(score, expected_games, z, standard_error=score_se)
    result.update({
        "score_rate": score,
        "score_se": score_se,
        "score_lower_bound": lower_bound,
        "score_upper_bound": upper_bound,
    })
    if score < float(score_min):
        result["status"] = f"blocked: holdout score {score:.1%} < {float(score_min):.1%}"
    elif lower_bound < float(lower_bound_min):
        result["status"] = f"blocked: holdout LB {lower_bound:.1%} < {float(lower_bound_min):.1%}"
    else:
        result["passed"] = True
        result["status"] = "passed: independent promotion confirmation"
    return result


def _promotion_stake(*, seen, excess, squared_errors, population, horizon, target_z):
    """Approximate the slope of log P(reaching a target excess at the cap).

    The normal tail only sizes the next bet from *previous* opening pairs.
    It is not a p-value. Validity comes from the conditional null and capped
    linear factor below, even when this variance approximation is inaccurate.
    """
    # Twelve pseudo-observations stabilize the first look at a paired SD of 0.30.
    variance = (12 * 0.09 + squared_errors) / (12 + seen)
    remaining_fraction = (population - horizon) / (population - seen)
    scale = math.sqrt(variance * (horizon - seen) * remaining_fraction)
    target = target_z * math.sqrt(variance * horizon * (1 - horizon / population))
    z = (target - excess * remaining_fraction) / scale
    # Inverse Mills ratio. Avoid 0/0 deep in the positive tail.
    hazard = (
        z + 1 / z if z > 8.0 else
        math.sqrt(2 / math.pi) * math.exp(-0.5 * z * z) / math.erfc(z / math.sqrt(2))
    )
    return hazard * remaining_fraction / scale


def _finite_population_linear_bet_log_evalue(
    observations, *, null_mean, alternative_mean, population_size,
    promotion_horizon=None, alpha=0.05,
):
    """Return a finite-population e-process log value for one-sided superiority.

    At each draw the linear likelihood factor is ``1 + lambda * (x - m0)``,
    where ``m0`` is the conditional-mean upper bound implied by the finite
    population null. The predictable stake targets the remaining promotion
    budget or the configured rejection alternative, and is capped so every
    factor stays positive. For a finite population with mean at most ``null``
    the conditional expectation of each factor is at most one. A prefix whose
    sum already exceeds the entire null allowance is impossible under that null.
    """
    population_size = int(population_size)
    if population_size < 1 or len(observations) > population_size:
        raise ValueError("paired arena population is inconsistent with its observations")
    null_mean = float(null_mean)
    alternative_mean = float(alternative_mean)
    if not math.isfinite(null_mean) or not 0.0 <= null_mean <= 1.0:
        raise ValueError("paired arena null means must be within [0, 1]")
    if not math.isfinite(alternative_mean) or not null_mean < alternative_mean <= 1.0:
        raise ValueError("paired arena alternative mean must exceed its null mean")

    # With a full census the conditional terminal variance is zero; keep
    # the fixed alternative bet and exact finite-population boundaries.
    if promotion_horizon is not None and (
        not 1 <= promotion_horizon <= population_size or len(observations) > promotion_horizon
    ):
        raise ValueError("invalid paired promotion horizon")
    use_horizon = promotion_horizon is not None and promotion_horizon < population_size
    if use_horizon:
        # Aim beyond the nominal normal quantile to leave room for overshoot.
        target_z = -NormalDist().inv_cdf(max(1e-15, 0.60 * alpha))
    residual_square_sum = 0.0
    residual_count = 0
    log_value = 0.0
    prefix_sum = 0.0
    impossible_null = False
    last_stake = 0.0
    total_null_allowance = population_size * null_mean
    for index, value in enumerate(observations, start=1):
        value = float(value)
        if not math.isfinite(value) or not 0.0 <= value <= 1.0:
            raise ValueError("paired opening scores must be finite values in [0, 1]")
        if prefix_sum > total_null_allowance + 1e-12:
            impossible_null = True
            log_value = 700.0
            break
        remaining = population_size - index + 1
        conditional_null_mean = (total_null_allowance - prefix_sum) / float(remaining)
        if conditional_null_mean < -1e-12:
            impossible_null = True
            log_value = 700.0
            break
        conditional_null_mean = min(1.0, max(0.0, conditional_null_mean))
        if conditional_null_mean <= 1e-12 and value > 1e-12:
            impossible_null = True
            log_value = 700.0
            break

        if use_horizon:
            stake = _promotion_stake(
                seen=residual_count, excess=prefix_sum - residual_count * null_mean,
                squared_errors=residual_square_sum, population=population_size,
                horizon=promotion_horizon, target_z=target_z,
            )
        else:
            variance_estimate = (1.0 + residual_square_sum) / (4.0 + residual_count)
            stake = (alternative_mean - null_mean) / variance_estimate
        if conditional_null_mean > 0.0:
            stake = min(stake, 0.9 / conditional_null_mean)
        else:
            stake = 0.0
        factor = 1.0 + stake * (value - conditional_null_mean)
        if not math.isfinite(factor) or factor <= 0.0:
            raise ArithmeticError("paired arena linear bet produced a nonpositive factor")
        log_value += math.log(factor)
        residual_square_sum += (value - conditional_null_mean) ** 2
        residual_count += 1
        last_stake = stake
        prefix_sum += value
        if prefix_sum > total_null_allowance + 1e-12:
            impossible_null = True
            log_value = 700.0
            break
    return log_value, impossible_null, last_stake


def paired_arena_decision(
    pair_scores,
    *,
    population_size,
    max_openings=128,
    min_openings=4,
    null_score=0.50,
    alternative_score=0.55,
    alpha=0.05,
    beta=0.10,
):
    """Decide a frozen candidate-vs-champion arena at an anytime-valid look.

    Each observation is the mean score from both color-swapped games on one
    unique opening root, so paired games never inflate the sample count. The
    linear betting e-process targets the mean over the full eligible finite
    root bank, sampled uniformly without replacement and evaluated in randomized order.
    It tests the composite hypotheses ``mean <= null_score`` and
    ``mean >= alternative_score``; the interval between them is an indifference
    zone. ``accept`` and ``reject`` have separate alpha/beta guarantees under
    that sampling design. Reaching the cap without a boundary is inconclusive.
    """
    scores = [float(value) for value in (pair_scores or ())]
    population_size = int(population_size)
    max_openings = int(max_openings)
    min_openings = int(min_openings)
    alpha = float(alpha)
    beta = float(beta)
    null_score = float(null_score)
    alternative_score = float(alternative_score)
    if not 0.0 < alpha < 1.0 or not 0.0 < beta < 1.0:
        raise ValueError("paired arena alpha and beta must be between zero and one")
    if not 0.0 <= null_score < alternative_score <= 1.0:
        raise ValueError("paired arena requires 0 <= null score < alternative score <= 1")
    if min_openings < 1 or max_openings < min_openings:
        raise ValueError("paired arena opening look bounds are invalid")
    if max_openings > population_size:
        raise ValueError("paired arena cannot sample more unique roots than the population")
    if len(scores) > max_openings:
        raise ValueError("paired arena received more openings than its configured cap")
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in scores):
        raise ValueError("paired opening scores must be finite values in [0, 1]")

    log_accept, accept_null_impossible, accept_last_stake = _finite_population_linear_bet_log_evalue(
        scores,
        null_mean=null_score,
        alternative_mean=alternative_score,
        population_size=population_size,
        promotion_horizon=max_openings,
        alpha=alpha,
    )
    log_reject, reject_null_impossible, reject_last_stake = _finite_population_linear_bet_log_evalue(
        [1.0 - value for value in scores],
        null_mean=1.0 - alternative_score,
        alternative_mean=1.0 - null_score,
        population_size=population_size,
    )
    count = len(scores)
    score = sum(scores) / count if count else None
    pentanomial = [0, 0, 0, 0, 0]
    for value in scores:
        pentanomial[min(4, max(0, int(round(value * 4.0))))] += 1
    e_accept = math.exp(min(700.0, log_accept))
    e_reject = math.exp(min(700.0, log_reject))
    accept_crossed = e_accept >= 1.0 / alpha and score is not None and score > null_score
    reject_crossed = reject_null_impossible or e_reject >= 1.0 / beta
    if accept_null_impossible and reject_null_impossible:
        status = "inconclusive"
        reason = "both composite decision nulls are impossible for the observed prefix"
    elif accept_null_impossible:
        status = "accept"
        reason = "observed finite-population prefix makes the candidate null impossible"
    elif reject_null_impossible:
        status = "reject"
        reason = "observed finite-population prefix makes the superiority alternative impossible"
    elif count < min_openings:
        status = "continue"
        reason = f"minimum look is {min_openings} unique opening pairs"
    elif accept_crossed and reject_crossed:
        status = "inconclusive"
        reason = "both composite decision boundaries crossed at the same look"
    elif accept_crossed:
        status = "accept"
        reason = "anytime-valid evidence favors candidate superiority"
    elif reject_crossed:
        status = "reject"
        reason = "anytime-valid evidence favors the null-side composite"
    elif count >= max_openings:
        status = "inconclusive"
        reason = "maximum unique-opening budget reached without a boundary crossing"
    else:
        status = "continue"
        reason = "neither anytime-valid decision boundary has been crossed"
    return {
        "status": status,
        "reason": reason,
        "test_method": "finite_population_horizon_bets_v2",
        "games": 2 * count,
        "unique_openings": count,
        "population_size": population_size,
        "max_openings": max_openings,
        "score_rate": score,
        "null_score": null_score,
        "alternative_score": alternative_score,
        "alpha": alpha,
        "beta": beta,
        "e_value_accept": e_accept,
        "e_value_reject": e_reject,
        "log_e_value_accept": log_accept,
        "log_e_value_reject": log_reject,
        "accept_null_impossible": bool(accept_null_impossible),
        "reject_null_impossible": bool(reject_null_impossible),
        "accept_last_stake": accept_last_stake,
        "reject_last_stake": reject_last_stake,
        "pentanomial_counts": {
            "0": pentanomial[0],
            "0.5": pentanomial[1],
            "1": pentanomial[2],
            "1.5": pentanomial[3],
            "2": pentanomial[4],
        },
    }


def evaluate_paired_arena(
    *,
    evaluate_batch,
    population_size,
    batch_games=32,
    batches_per_dispatch=1,
    max_games=256,
    min_games=None,
    game_index_offset=0,
    opening_count=None,
    null_score=0.50,
    alternative_score=0.55,
    alpha=0.05,
    beta=0.10,
):
    """Evaluate the same ordered statistical looks even when dispatching ahead.

    ``evaluate_batch(offset_games, num_games)`` must return complete paired
    WDL stats with exact per-game score indices. When combining batches it
    must identify unresolved games separately from draws. Extra games after
    the first crossing count only toward compute cost. A callback error, partial batch
    or malformed evidence fails closed and leaves only previously validated
    full batches in the returned aggregate.
    """
    if not callable(evaluate_batch):
        raise TypeError("paired arena requires an evaluation batch callback")
    batch_games = int(batch_games)
    batches_per_dispatch = int(batches_per_dispatch)
    if batches_per_dispatch < 1:
        raise ValueError("paired arena requires a positive dispatch size")
    max_games = int(max_games)
    game_index_offset = int(game_index_offset)
    if min_games is None:
        min_games = min(batch_games, max_games)
    min_games = int(min_games)
    if (
        batch_games <= 0 or batch_games % 2
        or max_games <= 0 or max_games % 2
        or min_games < 4 or min_games % 2
        or game_index_offset % 2
        or min_games > max_games
    ):
        raise ValueError(
            "paired arena budgets require complete game pairs and at least two unique openings"
        )
    max_openings = max_games // 2
    min_openings = min_games // 2
    population_size = int(population_size)
    if population_size < max_openings:
        raise ValueError("paired arena sample cap exceeds available unique opening roots")
    if opening_count is not None and max_games > 2 * int(opening_count):
        raise ValueError("paired arena budget exceeds its reserved unique-opening plan")

    valid_batches = []
    completed_games = 0
    unresolved_indices = set()

    def _failed(error, *, batch=None, expected_games=0, offset=None):
        combined = combine_eval_stats(*valid_batches) if valid_batches else empty_eval_stats()
        combined["infrastructure_error"] = str(error)
        decision = paired_arena_decision(
            [],
            population_size=population_size,
            max_openings=max_openings,
            min_openings=min_openings,
            null_score=null_score,
            alternative_score=alternative_score,
            alpha=alpha,
            beta=beta,
        )
        decision.update({
            "status": "infrastructure_error",
            "reason": str(error),
            "games": completed_games,
            "unique_openings": completed_games // 2,
        })
        if batch is not None:
            decision["failed_batch_games"] = int(expected_games)
            decision["failed_batch_offset"] = int(offset)
            combined["failed_batch_stats"] = dict(batch)
        return combined, decision

    while completed_games < max_games:
        requested_games = min(batch_games * batches_per_dispatch, max_games - completed_games)
        # A final isolated pair has no estimable between-opening variance.
        if max_games - completed_games - requested_games == 2:
            requested_games += 2
        offset = game_index_offset + completed_games
        try:
            batch_stats = evaluate_batch(offset, requested_games)
        except Exception as error:
            return _failed(
                f"paired arena batch callback failed: {type(error).__name__}: {error}",
                expected_games=requested_games,
                offset=offset,
            )
        if not isinstance(batch_stats, dict):
            return _failed(
                "paired arena batch callback returned a non-mapping result",
                batch={"result_type": type(batch_stats).__name__},
                expected_games=requested_games,
                offset=offset,
            )
        if batch_stats.get("infrastructure_error"):
            return _failed(
                str(batch_stats["infrastructure_error"]),
                batch=batch_stats,
                expected_games=requested_games,
                offset=offset,
            )
        if batch_stats.get("cancelled"):
            return _failed(
                "paired arena batch was cancelled",
                batch=batch_stats,
                expected_games=requested_games,
                offset=offset,
            )
        evidence_error = _paired_evidence_error(
            batch_stats,
            requested_games,
            start_index=offset,
            expected_openings=requested_games // 2,
        )
        if evidence_error:
            return _failed(
                f"invalid paired arena batch evidence: {evidence_error}",
                batch=batch_stats,
                expected_games=requested_games,
                offset=offset,
            )
        if batches_per_dispatch > 1 or max_games % batch_games == 2:
            try:
                indices = tuple(batch_stats.get("unresolved_indices", ()))
                if (
                    len(indices) != len(set(indices))
                    or len(indices) != int(batch_stats.get("unresolved", 0))
                    or any(
                        isinstance(i, bool) or not isinstance(i, int)
                        or batch_stats["game_scores"].get(i) != 0.5
                        for i in indices
                    )
                ):
                    raise ValueError("unresolved indices disagree with game scores")
            except (TypeError, ValueError, AttributeError) as error:
                return _failed(
                    f"invalid paired arena outcomes: {error}", batch=batch_stats,
                    expected_games=requested_games, offset=offset,
                )
            unresolved_indices.update(indices)
        previous_games = completed_games
        valid_batches.append(batch_stats)
        completed_games += requested_games
        try:
            combined = combine_eval_stats(*valid_batches)
        except Exception as error:
            valid_batches.pop()
            completed_games -= requested_games
            return _failed(
                f"could not combine paired arena batches: {type(error).__name__}: {error}",
                batch=batch_stats,
                expected_games=requested_games,
                offset=offset,
            )
        evidence_error = _paired_evidence_error(
            combined,
            completed_games,
            start_index=game_index_offset,
            expected_openings=completed_games // 2,
        )
        if evidence_error:
            valid_batches.pop()
            completed_games -= requested_games
            return _failed(
                f"invalid combined paired arena evidence: {evidence_error}",
                batch=batch_stats,
                expected_games=requested_games,
                offset=offset,
            )
        game_scores = dict(combined.get("game_scores", {}) or {})
        pair_scores = [
            (
                float(game_scores[game_index_offset + 2 * pair_index])
                + float(game_scores[game_index_offset + 2 * pair_index + 1])
            ) / 2.0
            for pair_index in range(completed_games // 2)
        ]
        for start in range(previous_games, completed_games, batch_games):
            look = min(start + batch_games, completed_games)
            prefix = pair_scores[:look // 2]
            decision = paired_arena_decision(
                prefix, population_size=population_size, max_openings=max_openings,
                min_openings=min_openings, null_score=null_score,
                alternative_score=alternative_score, alpha=alpha, beta=beta,
            )
            if decision["status"] == "continue":
                continue
            decision.update(
                dispatched_games=completed_games,
                dispatches=len(valid_batches),
                # Integer quarter-points preserve order for exact audit/replay.
                pair_quarters=[round(x * 4) for x in prefix],
            )
            if look < completed_games:
                end = game_index_offset + look
                scores = {i: v for i, v in game_scores.items() if i < end}
                wins = sum(v == 1 for v in scores.values())
                losses = sum(v == 0 for v in scores.values())
                unresolved = sum(i < end for i in unresolved_indices)
                combined = combine_eval_stats({
                    "num_games": look, "wins": wins, "losses": losses,
                    "draws": look - wins - losses - unresolved, "unresolved": unresolved,
                    "game_scores": scores, "paired_opening_count": combined["paired_opening_count"],
                    # Runtime counters cover the whole physical dispatch.
                    "profile": combined["profile"],
                })
            return combined, decision
    return combined, decision


def promotion_raw_nn_decision(
    score_rate,
    num_games,
    z,
    rl_cfg,
    *,
    enabled_override=None,
    standard_error=None,
):
    """Classify a raw-NN diagnostic without making it a promotion gate.

    ``enabled_override`` is retained for callers loading legacy configs; the
    persisted promotion gate setting is intentionally ignored.
    """
    # Legacy callers may still pass this override to suppress telemetry. The
    # persisted config flag cannot control promotion or diagnostic scheduling.
    enabled = True if enabled_override is None else bool(enabled_override)
    score_floor = float(rl_cfg.get("promotion_no_mcts_score_rate_min", 0.48) or 0.48)
    if not enabled:
        return True, "", score_floor, None, "disabled"
    if (
        score_rate is None or not math.isfinite(float(score_rate))
        or int(num_games or 0) <= 0
    ):
        return False, "diagnostic unavailable", score_floor, None, "unavailable"
    score = float(score_rate)
    upper = score_rate_upper_bound(score, num_games, z, standard_error=standard_error)
    lower = score_rate_lower_bound(score, num_games, z, standard_error=standard_error)
    if lower >= score_floor:
        return True, "", score_floor, upper, "passed"
    if upper < score_floor:
        return False, (
            f"diagnostic below floor: UB {upper:.1%} < {score_floor:.1%}"
        ), score_floor, upper, "regression"
    return False, (
        f"diagnostic inconclusive: LB {lower:.1%} < floor {score_floor:.1%} "
        f"<= UB {upper:.1%}"
    ), score_floor, upper, "inconclusive"


def anchor_candidate_needs_more_games(
    score_rate,
    num_games,
    *,
    min_score_rate,
    min_score_lower_bound,
    z,
    max_games,
    score_standard_error=None,
):
    games = max(1, int(num_games or 0))
    if games >= max(1, int(max_games)):
        return False
    lower = score_rate_lower_bound(score_rate, games, z, standard_error=score_standard_error)
    if float(score_rate or 0.0) >= float(min_score_rate) and lower >= float(min_score_lower_bound):
        return False
    upper = score_rate_upper_bound(score_rate, games, z, standard_error=score_standard_error)
    return upper >= float(min_score_rate)


def eval_mcts_move_metrics(eval_stats, prefix):
    profile = dict((eval_stats or {}).get("profile", {}) or {})
    base = f"eval_mcts_{prefix}"
    samples = int(profile.get(f"{base}_move_samples", 0) or 0)
    changed = int(profile.get(f"{base}_changed_count", 0) or 0)
    q_samples = int(profile.get(f"{base}_changed_q_samples", 0) or 0)
    higher = int(profile.get(f"{base}_higher_q_count", 0) or 0)
    lower = int(profile.get(f"{base}_lower_q_count", 0) or 0)
    q_sum = float(profile.get(f"{base}_changed_q_delta_sum", 0.0) or 0.0)
    budget_samples = int(profile.get(f"{base}_budget_samples", 0) or 0)
    budget_sum = float(profile.get(f"{base}_budget_sum", 0.0) or 0.0)
    reduced_budgets = int(profile.get(f"{base}_reduced_budget_count", 0) or 0)
    return {
        "samples": samples,
        "avg_simulations": budget_sum / float(budget_samples) if budget_samples else None,
        "reduced_budget_rate": float(reduced_budgets) / float(budget_samples) if budget_samples else None,
        "changed_rate": float(changed) / float(samples) if samples else None,
        "higher_q_when_changed_rate": float(higher) / float(q_samples) if q_samples else None,
        "lower_q_when_changed_rate": float(lower) / float(q_samples) if q_samples else None,
        "changed_q_delta_mean": q_sum / float(q_samples) if q_samples else None,
    }


def evaluate_mcts_selector_funnel(
    *,
    model,
    best_model,
    config,
    device,
    preliminary_games,
    preliminary_simulations,
    medium_games,
    medium_simulations,
    advanced_games,
    advanced_simulations,
    preliminary_score_rate,
    preliminary_true_win_rate=0.0,
    medium_score_rate=0.53,
    medium_true_win_rate=0.0,
    force_medium=False,
    game_index_offset=0,
    use_fixed_openings=True,
    central_runtime=None,
    evaluate_stage=None,
    build_config=None,
    opening_count=None,
    combine_stats=None,
    score_upper_bound=None,
    progress_factory=None,
):
    """Run cumulative, paired MCTS selector stages through injected runtime APIs."""
    preliminary_games = max(1, int(preliminary_games))
    medium_games = max(0, int(medium_games))
    advanced_games = max(0, int(advanced_games))
    if any(games % 2 for games in (preliminary_games, medium_games, advanced_games)) or int(game_index_offset) % 2:
        raise ValueError("Promotion stages require complete colour-swapped opening pairs.")
    if len({int(preliminary_simulations), int(medium_simulations), int(advanced_simulations)}) != 1:
        raise ValueError("Cumulative promotion evidence requires the same MCTS budget in every stage.")
    if use_fixed_openings and opening_count is not None and game_index_offset + preliminary_games + medium_games + advanced_games > 2 * int(opening_count):
        raise ValueError("Promotion budget exceeds the unique fixed opening suite.")
    if evaluate_stage is None or build_config is None or combine_stats is None or score_upper_bound is None:
        raise TypeError("Promotion funnel requires evaluation, config, combine, and CI adapters.")
    stage_configs = [
        build_config(config, preliminary_simulations),
        build_config(config, medium_simulations),
        build_config(config, advanced_simulations),
    ]
    total_games = preliminary_games + medium_games + advanced_games
    offsets = [
        int(game_index_offset),
        int(game_index_offset) + preliminary_games,
        int(game_index_offset) + preliminary_games + medium_games,
    ]
    progress = progress_factory(total_games) if progress_factory is not None else None
    rejecting_looks = int(not bool(force_medium) and (medium_games > 0 or advanced_games > 0))
    rejecting_looks += int(advanced_games > 0)
    nominal_alpha = 1.0 - NormalDist().cdf(1.28)
    early_z = (
        NormalDist().inv_cdf(1.0 - nominal_alpha / rejecting_looks)
        if rejecting_looks > 0 else 1.28
    )

    def _stage_failure(stats, expected_games, offset):
        reason = _paired_evidence_error(
            stats, expected_games, start_index=offset,
        )
        if reason:
            failed = dict(stats or {})
            failed["infrastructure_error"] = f"invalid paired evaluation evidence: {reason}"
            return failed
        return None

    def _upper_bound(score, games, standard_error):
        try:
            return score_upper_bound(
                score, games, z=early_z, standard_error=standard_error
            )
        except TypeError:
            # Preserve compatibility with injected legacy adapters. The local
            # implementation retains the corrected bound and supplied SE.
            return score_rate_upper_bound(
                score, games, z=early_z, standard_error=standard_error
            )

    try:
        preliminary_stats = evaluate_stage(
            model, best_model, stage_configs[0], device, preliminary_games,
            offsets[0], use_fixed_openings, central_runtime,
            progress=progress, progress_desc="Eval vs best",
        )
        if (preliminary_stats or {}).get("infrastructure_error"):
            return preliminary_stats, "infrastructure_error"
        failure = _stage_failure(preliminary_stats, preliminary_games, offsets[0])
        if failure:
            return failure, "infrastructure_error"
        score = float((preliminary_stats or {}).get("score_rate", 0.0) or 0.0)
        true_win = float((preliminary_stats or {}).get("win_rate", 0.0) or 0.0)
        if (
            not bool(force_medium)
            and (
                _upper_bound(
                    score, preliminary_stats.get("num_games", preliminary_games),
                    preliminary_stats.get("paired_score_se"),
                ) < float(preliminary_score_rate)
                or true_win < float(preliminary_true_win_rate)
            )
        ):
            return preliminary_stats, "funnel:preliminary_reject"
        if medium_games <= 0:
            return preliminary_stats, "funnel:preliminary_only"
        medium_stats = evaluate_stage(
            model, best_model, stage_configs[1], device, medium_games,
            offsets[1], use_fixed_openings, central_runtime,
            progress=progress, progress_desc="Eval vs best",
        )
        if (medium_stats or {}).get("infrastructure_error"):
            return medium_stats, "infrastructure_error"
        failure = _stage_failure(medium_stats, medium_games, offsets[1])
        if failure:
            return failure, "infrastructure_error"
        through_medium = combine_stats(preliminary_stats, medium_stats)
        failure = _stage_failure(
            through_medium, preliminary_games + medium_games, offsets[0]
        )
        if failure:
            return failure, "infrastructure_error"
        score = float((through_medium or {}).get("score_rate", 0.0) or 0.0)
        true_win = float((through_medium or {}).get("win_rate", 0.0) or 0.0)
        if (
            _upper_bound(
                score, through_medium.get("num_games", preliminary_games + medium_games),
                through_medium.get("paired_score_se"),
            ) < float(medium_score_rate)
            or true_win < float(medium_true_win_rate)
        ):
            return through_medium, "funnel:medium_reject"
        if advanced_games <= 0:
            return through_medium, "funnel:medium_only"
        advanced_stats = evaluate_stage(
            model, best_model, stage_configs[2], device, advanced_games,
            offsets[2], use_fixed_openings, central_runtime,
            progress=progress, progress_desc="Eval vs best",
        )
        if (advanced_stats or {}).get("infrastructure_error"):
            return advanced_stats, "infrastructure_error"
        failure = _stage_failure(advanced_stats, advanced_games, offsets[2])
        if failure:
            return failure, "infrastructure_error"
        combined = combine_stats(through_medium, advanced_stats)
        failure = _stage_failure(combined, total_games, offsets[0])
        if failure:
            return failure, "infrastructure_error"
        combined["promotion_mcts_simulations"] = int(advanced_simulations)
        return combined, "funnel:advanced"
    finally:
        if progress is not None:
            progress.close()
