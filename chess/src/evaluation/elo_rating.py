"""Pure Elo rating math shared by every evaluation execution path."""

from __future__ import annotations

import math
from dataclasses import dataclass


LADDER_RATING_PROTOCOL = "adaptive_local_ladder_v4"


@dataclass(frozen=True)
class LadderRating:
    """Result of a local, cluster-aware fit to an Elo opponent ladder.

    ``rating`` is the point estimate. ``ci95`` is a pointwise approximate
    interval using a Student-t critical value based on the number of local
    independent opening clusters, with a modest inflation for adaptive local
    selection. It is not an anytime-valid confidence sequence or a guarantee
    of 95% coverage under every ladder and stopping policy.
    """

    rating: float | None
    standard_error: float | None
    ci95: tuple[float, float] | None
    levels: tuple[int, ...]
    bracket: tuple[int, int] | None
    method: str
    independent_clusters: int


_LOCAL_RADIUS_ELO = 250.0
_LOGIT_SLOPE_PRIOR = -math.log(10.0) / 400.0
_LOGIT_SLOPE_PRIOR_SD = 0.0075
_REPORTING_LOGIT_SLOPE_PRIOR_SD = 0.003
_RAW_SLOPE_SIGNIFICANCE_Z = 1.96
_MIN_USEFUL_NEGATIVE_SLOPE = 1e-4
_MAX_LOCAL_EXTRAPOLATION = 800.0
_MAX_STANDARD_ERROR = 2000.0


def _finite_float(value: object) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return result if math.isfinite(result) else None


def _logit(probability: float) -> float:
    probability = max(1e-12, min(1.0 - 1e-12, probability))
    return math.log(probability / (1.0 - probability))


def _expit(value: float) -> float:
    # Avoid overflow for severe but finite provisional fits.
    value = max(-40.0, min(40.0, value))
    return 1.0 / (1.0 + math.exp(-value))


_T_975_SMALL_DF = (
    12.706204736, 4.30265273, 3.182446305, 2.776445105, 2.570581836,
    2.446911851, 2.364624252, 2.306004135, 2.262157163, 2.228138852,
    2.20098516, 2.17881283, 2.160368656, 2.144786688, 2.131449546,
    2.119905299, 2.109815578, 2.10092204, 2.093024054, 2.085963447,
    2.079613845, 2.073873068, 2.06865761, 2.063898562, 2.059538553,
    2.055529439, 2.051830516, 2.048407142, 2.045229642, 2.042272456,
)
# A t adjustment alone remained mildly under-covering under a small adaptive,
# correlated-opening simulation, so widen the reported approximate interval.
# This empirical guard is not a formal correction for every stopping policy.
_ADAPTIVE_CI_INFLATION = 1.25


def _t_975(degrees_of_freedom: int) -> float:
    """Two-sided 95% Student-t critical value without an optional dependency."""
    if degrees_of_freedom <= 0:
        return math.inf
    if degrees_of_freedom <= len(_T_975_SMALL_DF):
        return _T_975_SMALL_DF[degrees_of_freedom - 1]
    # Cornish-Fisher expansion about the normal quantile is accurate in this
    # range and converges to the familiar 1.96 multiplier.
    z = 1.959963984540054
    z2 = z * z
    df = float(degrees_of_freedom)
    return max(
        1.96,
        z
        + (z * z2 + z) / (4.0 * df)
        + (5.0 * z * z2 * z2 + 16.0 * z * z2 + 3.0 * z) / (96.0 * df * df)
        + (3.0 * z * z2 * z2 * z2 + 19.0 * z * z2 * z2 + 17.0 * z * z2 - 15.0 * z)
        / (384.0 * df * df * df),
    )


def _interval(
    rating: float | None,
    standard_error: float | None,
    independent_clusters: int,
) -> tuple[float, float] | None:
    if rating is None or standard_error is None:
        return None
    if not math.isfinite(rating) or not math.isfinite(standard_error):
        return None
    # One cluster cannot estimate between-opening variation. Return the point
    # estimate without a misleading interval until two independent clusters
    # contribute to the local fit.
    if independent_clusters < 2:
        return None
    radius = (
        _ADAPTIVE_CI_INFLATION
        * _t_975(independent_clusters - 1)
        * min(_MAX_STANDARD_ERROR, max(0.0, standard_error))
    )
    return (rating - radius, rating + radius)


def _cluster_key(cluster_id: object, index: int, use_ids: bool) -> object:
    if not use_ids:
        return ("independent_observation", index)
    try:
        hash(cluster_id)
    except (TypeError, ValueError):
        # Malformed, unhashable identifiers cannot safely identify a shared
        # cluster. Treat that observation as independent instead of failing.
        return ("unhashable_observation", index)
    return cluster_id


def _weighted_ladder_center(groups: list[dict]) -> tuple[float, tuple[int, ...]]:
    """Robust center from information-weighted per-level provisional ratings."""
    anchors = []
    for group in groups:
        probability = float(group["probability"])
        information = (float(group["count"]) + 1.0) * probability * (1.0 - probability)
        provisional = float(group["level"]) - float(group["logit"]) / _LOGIT_SLOPE_PRIOR
        anchors.append((provisional, max(1e-12, information), int(group["level"])))
    anchors.sort(key=lambda item: (item[0], item[2]))
    total_weight = sum(item[1] for item in anchors)
    halfway = total_weight / 2.0
    accumulated = 0.0
    for index, (rating, weight, level) in enumerate(anchors):
        accumulated += weight
        if accumulated > halfway:
            return rating, (level,)
        if math.isclose(accumulated, halfway, rel_tol=1e-12, abs_tol=1e-12):
            if index + 1 < len(anchors):
                next_rating, _, next_level = anchors[index + 1]
                return 0.5 * (rating + next_rating), (level, next_level)
            return rating, (level,)
    rating, _, level = anchors[-1]
    return rating, (level,)


def _bracket_around(
    groups: list[dict],
    rating: float,
    allowed_levels: set[int] | None = None,
) -> tuple[int, int] | None:
    candidates = groups if allowed_levels is None else [
        group for group in groups if group["level"] in allowed_levels
    ]
    lower = [group for group in candidates if group["level"] < rating and group["logit"] > 0.0]
    upper = [group for group in candidates if group["level"] > rating and group["logit"] < 0.0]
    if not lower or not upper:
        return None
    return int(max(lower, key=lambda group: group["level"])["level"]), int(
        min(upper, key=lambda group: group["level"])["level"]
    )


def _crossing_summary(lower: dict, upper: dict) -> tuple[float, float]:
    gap = float(upper["level"] - lower["level"])
    z_lower = float(lower["logit"])
    z_upper = float(upper["logit"])
    denominator = z_lower - z_upper
    crossing = float(lower["level"]) + gap * z_lower / denominator
    var_lower = 1.0 / ((lower["count"] + 1.0) * lower["probability"] * (1.0 - lower["probability"]))
    var_upper = 1.0 / ((upper["count"] + 1.0) * upper["probability"] * (1.0 - upper["probability"]))
    crossing_se = gap * math.sqrt(
        z_upper * z_upper * var_lower + z_lower * z_lower * var_upper
    ) / (denominator * denominator)
    return crossing, crossing_se


def _stable_local_crossing(
    groups: list[dict],
    allowed_levels: set[int],
    center: float,
) -> tuple[dict, dict, float] | None:
    """Choose the least uncertain strict crossing within fitted support."""
    candidates = [group for group in groups if group["level"] in allowed_levels]
    options: list[tuple[tuple[float, float, float], dict, dict, float]] = []
    for lower_index, lower in enumerate(candidates):
        if lower["logit"] <= 0.0:
            continue
        for upper in candidates[lower_index + 1:]:
            if upper["logit"] >= 0.0:
                continue
            crossing, crossing_se = _crossing_summary(lower, upper)
            gap = float(upper["level"] - lower["level"])
            options.append(((crossing_se, gap, abs(crossing - center)), lower, upper, crossing))
    if not options:
        return None
    _, lower, upper, crossing = min(options, key=lambda item: item[0])
    return lower, upper, crossing


def _cluster_delta_variance(
    influence_by_observation: list[float],
    residual_by_observation: list[float],
    cluster_keys: list[object],
) -> tuple[float, float, int]:
    """Return empirical sandwich variance and a conservative bounded-score guard."""
    grouped: dict[object, list[int]] = {}
    for index, key in enumerate(cluster_keys):
        grouped.setdefault(key, []).append(index)
    cluster_count = len(grouped)
    empirical = 0.0
    if cluster_count >= 2:
        cluster_contributions = [
            sum(influence_by_observation[index] * residual_by_observation[index] for index in indexes)
            for indexes in grouped.values()
        ]
        empirical = (
            float(cluster_count) / float(cluster_count - 1)
            * sum(value * value for value in cluster_contributions)
        )
    # Scores are in [0, 1], so variance is at most 1/4. This is a weak
    # pseudocluster floor, not the full perfectly-correlated bound: mature
    # between-opening variation should set the reported error. A lone opening
    # gets the full guard, while repeated identical outcomes across many
    # openings retain a small positive uncertainty instead of a false zero.
    guard = 0.25 * sum(
        sum(abs(influence_by_observation[index]) for index in indexes) ** 2
        for indexes in grouped.values()
    ) / float(cluster_count + 1 if cluster_count > 1 else 1)
    return empirical, guard, cluster_count


def _fit_local_logit(
    center: float,
    groups: list[dict],
    observations: list[dict],
    included_levels: set[int],
    cluster_keys: list[object],
    *,
    slope_prior_sd: float = _LOGIT_SLOPE_PRIOR_SD,
    estimate_raw_slope_error: bool = False,
) -> tuple[float, float, float, float, float | None, int] | None:
    """Fit a compact weighted local line in log-odds and estimate its error."""
    local_groups = [group for group in groups if group["level"] in included_levels]
    if not local_groups:
        return None

    # The kernel is exactly zero at the radius, so distant opponents cannot
    # dominate the crossing. Group weights use the Jeffreys-smoothed score and
    # its binomial logit information; the weak slope prior matters chiefly when
    # one level or a flat/noisy neighborhood cannot identify a slope.
    h00 = 0.0
    h01 = 0.0
    data_h11 = 0.0
    data_rhs0 = 0.0
    data_rhs1 = 0.0
    h11 = 1.0 / (slope_prior_sd * slope_prior_sd)
    rhs0 = 0.0
    rhs1 = h11 * _LOGIT_SLOPE_PRIOR
    for group in local_groups:
        delta = float(group["level"]) - center
        distance = abs(delta) / _LOCAL_RADIUS_ELO
        kernel = max(0.0, 1.0 - distance * distance) ** 2
        p = float(group["probability"])
        weight = (float(group["count"]) + 1.0) * p * (1.0 - p) * kernel
        z = float(group["logit"])
        h00 += weight
        h01 += weight * delta
        data_h11 += weight * delta * delta
        data_rhs0 += weight * z
        data_rhs1 += weight * delta * z
        h11 += weight * delta * delta
        rhs0 += weight * z
        rhs1 += weight * delta * z

    determinant = h00 * h11 - h01 * h01
    if not math.isfinite(determinant) or determinant <= 1e-18:
        return None
    inv00 = h11 / determinant
    inv01 = -h01 / determinant
    inv11 = h00 / determinant
    intercept = inv00 * rhs0 + inv01 * rhs1
    slope = inv01 * rhs0 + inv11 * rhs1
    if not math.isfinite(intercept) or not math.isfinite(slope):
        return None
    data_determinant = h00 * data_h11 - h01 * h01
    raw_slope = (
        (h00 * data_rhs1 - h01 * data_rhs0) / data_determinant
        if data_determinant > 1e-18 else 0.0
    )
    if not math.isfinite(raw_slope):
        raw_slope = 0.0

    included_observations = [
        (index, observation)
        for index, observation in enumerate(observations)
        if int(observation["level"]) in included_levels
        and abs(float(observation["level"]) - center) < _LOCAL_RADIUS_ELO
    ]
    local_cluster_keys = [cluster_keys[index] for index, _ in included_observations]
    residuals: list[float] = []
    observation_kernels: list[float] = []
    deltas: list[float] = []
    for _, observation in included_observations:
        delta = float(observation["level"]) - center
        distance = abs(delta) / _LOCAL_RADIUS_ELO
        kernel = max(0.0, 1.0 - distance * distance) ** 2
        prediction = _expit(intercept + slope * delta)
        residuals.append(float(observation["score"]) - prediction)
        observation_kernels.append(kernel)
        deltas.append(delta)

    # Delta-method gradient for r = center - intercept / slope.
    safe_slope = slope
    if abs(safe_slope) < _MIN_USEFUL_NEGATIVE_SLOPE:
        safe_slope = -_MIN_USEFUL_NEGATIVE_SLOPE
    gradient0 = -1.0 / safe_slope
    gradient1 = intercept / (safe_slope * safe_slope)
    influence: list[float] = []
    for kernel, delta in zip(observation_kernels, deltas):
        # H^-1 X times the derivative of the empirical score equation.
        parameter0 = inv00 * kernel + inv01 * kernel * delta
        parameter1 = inv01 * kernel + inv11 * kernel * delta
        influence.append(gradient0 * parameter0 + gradient1 * parameter1)
    empirical, guard, cluster_count = _cluster_delta_variance(
        influence,
        residuals,
        local_cluster_keys,
    )
    standard_error = math.sqrt(max(empirical, guard))
    if not math.isfinite(standard_error):
        standard_error = _MAX_STANDARD_ERROR
    standard_error = min(_MAX_STANDARD_ERROR, max(1e-9, standard_error))

    raw_slope_error = None
    if estimate_raw_slope_error and data_determinant > 1e-18:
        raw_inv01 = -h01 / data_determinant
        raw_inv11 = h00 / data_determinant
        raw_intercept = (
            data_h11 * data_rhs0 - h01 * data_rhs1
        ) / data_determinant
        raw_slope_influence = []
        raw_residuals = []
        for kernel, delta, (_, observation) in zip(
            observation_kernels,
            deltas,
            included_observations,
        ):
            raw_slope_influence.append(
                kernel * (raw_inv01 + raw_inv11 * delta)
            )
            prediction = _expit(raw_intercept + raw_slope * delta)
            raw_residuals.append(float(observation["score"]) - prediction)
        raw_empirical, raw_guard, _ = _cluster_delta_variance(
            raw_slope_influence,
            raw_residuals,
            local_cluster_keys,
        )
        raw_slope_error = math.sqrt(max(raw_empirical, raw_guard))
        if not math.isfinite(raw_slope_error):
            raw_slope_error = None

    return intercept, slope, raw_slope, standard_error, raw_slope_error, cluster_count


def _pair_crossing_standard_error(
    lower: dict,
    upper: dict,
    lower_indices: list[int],
    upper_indices: list[int],
    observations: list[dict],
    cluster_keys: list[object],
) -> tuple[float, int]:
    """Cluster-robust delta-method SE for a two-level empirical interpolation."""
    z_lower = float(lower["logit"])
    z_upper = float(upper["logit"])
    gap = float(upper["level"] - lower["level"])
    denominator = z_lower - z_upper
    if denominator <= 0.0:
        return _MAX_STANDARD_ERROR, len({cluster_keys[index] for index in lower_indices + upper_indices})
    derivative_lower = gap * (-z_upper) / (denominator * denominator)
    derivative_upper = gap * z_lower / (denominator * denominator)
    obs_influence = [0.0] * len(observations)
    for index in lower_indices:
        p = float(lower["probability"])
        obs_influence[index] = derivative_lower / ((float(lower["count"]) + 1.0) * p * (1.0 - p))
    for index in upper_indices:
        p = float(upper["probability"])
        obs_influence[index] = derivative_upper / ((float(upper["count"]) + 1.0) * p * (1.0 - p))
    lower_mean = sum(observations[index]["score"] for index in lower_indices) / max(1, len(lower_indices))
    upper_mean = sum(observations[index]["score"] for index in upper_indices) / max(1, len(upper_indices))
    residuals = [0.0] * len(observations)
    for index in lower_indices:
        residuals[index] = float(observations[index]["score"]) - lower_mean
    for index in upper_indices:
        residuals[index] = float(observations[index]["score"]) - upper_mean
    active = sorted(set(lower_indices) | set(upper_indices))
    active_keys = [cluster_keys[index] for index in active]
    empirical, guard, cluster_count = _cluster_delta_variance(
        [obs_influence[index] for index in active],
        [residuals[index] for index in active],
        active_keys,
    )
    error = math.sqrt(max(empirical, guard))
    return min(_MAX_STANDARD_ERROR, max(1e-9, error)), cluster_count


def estimate_ladder_rating(
    opponent_elos: list[float],
    scores: list[float],
    cluster_ids: list[object] | None = None,
    *,
    regularize_weak_reversal: bool = False,
) -> LadderRating:
    """Estimate a rating from an adaptively sampled Stockfish Elo ladder.

    A compact, distance-limited local regression pools observations around the
    50% region. It estimates the score slope from the observed ladder and uses
    a weak textbook-logistic slope prior only when the local data are sparse or
    flat. Jeffreys smoothing keeps all-win/all-loss provisional fits finite.
    Opening IDs are used verbatim across levels, so shared openings contribute
    one cluster to the sandwich variance. The point estimate is unchanged by
    interval calibration. The approximate, inflated Student-t interval
    accounts for a small number of observed opening clusters and some residual
    selection uncertainty. Adaptive stopping can still reduce its coverage.
    ``regularize_weak_reversal`` is for the final report only. It strengthens
    the slope prior when a cluster-robust check finds that a local reversal is
    too weak to distinguish from noise. Scheduling callers retain the default
    fit so their opponent selection and stopping behavior stay unchanged.
    """
    empty = LadderRating(None, None, None, (), None, "no_data", 0)
    if len(opponent_elos) != len(scores):
        return LadderRating(None, None, None, (), None, "invalid_input", 0)

    use_cluster_ids = cluster_ids is not None and len(cluster_ids) == len(scores)
    observations: list[dict] = []
    grouped_indices: dict[int, list[int]] = {}
    keys: list[object] = []
    for index, (opponent_value, score_value) in enumerate(zip(opponent_elos, scores)):
        opponent = _finite_float(opponent_value)
        score = _finite_float(score_value)
        if opponent is None or score is None or score < 0.0 or score > 1.0:
            continue
        level = int(round(opponent))
        raw_id = cluster_ids[index] if use_cluster_ids else None
        observation = {"level": level, "score": score, "cluster_id": raw_id}
        observations.append(observation)
        row_index = len(observations) - 1
        grouped_indices.setdefault(level, []).append(row_index)
        keys.append(_cluster_key(raw_id, row_index, use_cluster_ids))
    if not observations:
        return empty

    groups: list[dict] = []
    for level in sorted(grouped_indices):
        indices = grouped_indices[level]
        total = sum(float(observations[index]["score"]) for index in indices)
        count = len(indices)
        probability = (total + 0.5) / (float(count) + 1.0)
        groups.append({
            "level": level,
            "count": count,
            "indices": indices,
            "probability": probability,
            "logit": _logit(probability),
        })
    if len(groups) == 1:
        group = groups[0]
        indices = group["indices"]
        level_scores = [float(observations[index]["score"]) for index in indices]
        level_clusters = (
            [observations[index]["cluster_id"] for index in indices]
            if use_cluster_ids else None
        )
        rating, standard_error = local_performance_rating_clustered(
            float(group["level"]),
            level_scores,
            level_clusters,
        )
        if rating is not None:
            rating = max(float(group["level"]) - _MAX_LOCAL_EXTRAPOLATION,
                         min(float(group["level"]) + _MAX_LOCAL_EXTRAPOLATION, rating))
        if standard_error is not None:
            standard_error = min(_MAX_STANDARD_ERROR, max(1e-9, standard_error))
        return LadderRating(
            rating,
            standard_error,
            _interval(rating, standard_error, len(set(keys[index] for index in indices))),
            (int(group["level"]),),
            None,
            "single_level_prior",
            len(set(keys[index] for index in indices)),
        )

    raw_center, center_support = _weighted_ladder_center(groups)
    center = max(float(groups[0]["level"]), min(float(groups[-1]["level"]), raw_center))
    crossing_candidates: list[tuple[tuple[float, float, int], dict, dict, float]] = []
    for lower_index, lower in enumerate(groups):
        if lower["logit"] <= 0.0:
            continue
        for upper in groups[lower_index + 1:]:
            if upper["logit"] >= 0.0:
                continue
            gap = float(upper["level"] - lower["level"])
            if gap <= 0.0:
                continue
            crossing, crossing_se = _crossing_summary(lower, upper)
            # Prefer a crossing near the observed 50% region and avoid treating
            # one noisy adjacent pair as decisive when a better-supported local
            # crossing exists.
            rank = (abs(crossing - center) + 0.5 * crossing_se, crossing_se, gap)
            crossing_candidates.append((rank, lower, upper, crossing))

    selected = min(crossing_candidates, key=lambda item: item[0]) if crossing_candidates else None
    if selected is not None:
        _, lower, upper, _ = selected
    else:
        lower = upper = None

    included_groups = {
        group["level"]
        for group in groups
        if abs(float(group["level"]) - center) < _LOCAL_RADIUS_ELO
    }
    fit = _fit_local_logit(
        center,
        groups,
        observations,
        included_groups,
        keys,
        slope_prior_sd=(
            _REPORTING_LOGIT_SLOPE_PRIOR_SD
            if regularize_weak_reversal
            else _LOGIT_SLOPE_PRIOR_SD
        ),
        estimate_raw_slope_error=regularize_weak_reversal,
    )
    if fit is None:
        if selected is None:
            center_clusters = len({
                keys[index]
                for level in center_support
                for index in grouped_indices[level]
            })
            return LadderRating(
                raw_center,
                _MAX_STANDARD_ERROR,
                _interval(raw_center, _MAX_STANDARD_ERROR, center_clusters),
                center_support,
                None,
                "fit_unavailable",
                center_clusters,
            )
        gap = float(upper["level"] - lower["level"])
        rating = float(lower["level"]) + gap * lower["logit"] / (lower["logit"] - upper["logit"])
        standard_error, local_clusters = _pair_crossing_standard_error(
            lower,
            upper,
            lower["indices"],
            upper["indices"],
            observations,
            keys,
        )
        return LadderRating(
            rating,
            standard_error,
            _interval(rating, standard_error, local_clusters),
            (int(lower["level"]), int(upper["level"])),
            (int(lower["level"]), int(upper["level"])),
            "local_interpolated_crossing",
            local_clusters,
        )
    intercept, slope, raw_slope, fit_se, raw_slope_error, fit_cluster_count = fit
    fitted_rating: float | None = None
    if slope < 0.0:
        fitted_rating = center - intercept / slope
        fitted_rating = max(center - _MAX_LOCAL_EXTRAPOLATION,
                            min(center + _MAX_LOCAL_EXTRAPOLATION, fitted_rating))

    weak_reversal = (
        regularize_weak_reversal
        and raw_slope_error is not None
        and raw_slope <= _RAW_SLOPE_SIGNIFICANCE_Z * raw_slope_error
    )

    if (
        fitted_rating is not None
        and slope <= -_MIN_USEFUL_NEGATIVE_SLOPE
        and (raw_slope <= -_MIN_USEFUL_NEGATIVE_SLOPE or weak_reversal)
        and included_groups
        and min(included_groups) <= fitted_rating <= max(included_groups)
    ):
        rating = fitted_rating
        standard_error = fit_se
        bracket = _bracket_around(groups, rating, included_groups)
        regularized_method = (
            regularize_weak_reversal
            and raw_slope_error is not None
            and raw_slope > -_RAW_SLOPE_SIGNIFICANCE_Z * raw_slope_error
        )
        if bracket is not None:
            method = "local_regularized_crossing" if regularized_method else "local_pooled_crossing"
        else:
            method = "local_regularized_provisional" if regularized_method else "local_pooled_provisional"
        local_clusters = fit_cluster_count
        support_levels = tuple(sorted(included_groups))
    elif selected is not None:
        local_crossing = _stable_local_crossing(groups, included_groups, center)
        if local_crossing is not None:
            lower, upper, _ = local_crossing
        # If local support has no empirical crossing, use the most stable
        # selected strict pair; the interpolation then owns its own support.
        lower_indices = lower["indices"]
        upper_indices = upper["indices"]
        rating, _ = _crossing_summary(lower, upper)
        standard_error, local_clusters = _pair_crossing_standard_error(
            lower,
            upper,
            lower_indices,
            upper_indices,
            observations,
            keys,
        )
        bracket = (int(lower["level"]), int(upper["level"]))
        method = "local_interpolated_crossing"
        support_levels = bracket
    else:
        # A reversed or locally flat ladder has no identifiable pooled slope.
        # Use the information-weighted median of level-specific provisional
        # ratings instead of selecting the noisiest observed score nearest 50%.
        rating = raw_center
        standard_error = fit_se
        bracket = None
        method = "robust_center_provisional_reversed" if raw_slope > 0.0 else "robust_center_provisional_flat"
        support_levels = center_support
        local_clusters = len({keys[index] for level in support_levels for index in grouped_indices[level]})

    if rating is not None:
        rating = max(center - _MAX_LOCAL_EXTRAPOLATION,
                     min(center + _MAX_LOCAL_EXTRAPOLATION, float(rating)))
    if standard_error is not None:
        standard_error = min(_MAX_STANDARD_ERROR, max(1e-9, float(standard_error)))
    return LadderRating(
        rating,
        standard_error,
        _interval(rating, standard_error, int(local_clusters)),
        support_levels,
        bracket,
        method,
        int(local_clusters),
    )


def expected_score(elo_a: float, elo_b: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((elo_b - elo_a) / 400.0))


def performance_rating(opponent_elos: list[float], scores: list[float]) -> float | None:
    """Maximum-likelihood performance rating for fractional game scores."""
    if not scores or len(opponent_elos) != len(scores):
        return None
    score_pct = float(sum(scores)) / float(len(scores))
    avg_opp = float(sum(opponent_elos)) / float(len(opponent_elos))
    if score_pct <= 0.0:
        return avg_opp - 800.0
    if score_pct >= 1.0:
        return avg_opp + 800.0
    lo, hi = avg_opp - 1000.0, avg_opp + 1000.0
    for _ in range(64):
        mid = (lo + hi) / 2.0
        expected = sum(expected_score(mid, opponent) for opponent in opponent_elos) / len(scores)
        if expected < score_pct:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def elo_standard_error(opponent_elos: list[float], estimated_elo: float | None) -> float | None:
    if estimated_elo is None or not opponent_elos:
        return None
    scale = math.log(10.0) / 400.0
    information = 0.0
    for opponent in opponent_elos:
        p = expected_score(float(estimated_elo), float(opponent))
        information += (scale * scale) * max(1e-6, p * (1.0 - p))
    return None if information <= 0.0 else 1.0 / math.sqrt(information)


def local_performance_rating(opponent_elo: float, scores: list[float]) -> tuple[float | None, float | None]:
    if not scores:
        return None, None
    n = len(scores)
    p = (float(sum(scores)) + 0.5) / float(n + 1)
    p = max(1e-6, min(1.0 - 1e-6, p))
    rating = float(opponent_elo) + 400.0 * math.log10(p / (1.0 - p))
    scale = math.log(10.0) / 400.0
    standard_error = 1.0 / max(1e-12, scale * math.sqrt(float(n) * p * (1.0 - p)))
    return rating, standard_error


def local_performance_rating_clustered(
    opponent_elo: float,
    scores: list[float],
    cluster_ids: list[object] | None = None,
) -> tuple[float | None, float | None]:
    """Return the usual local point estimate with a cluster-robust SE.

    Color-swapped games from one opening are deliberately paired.  Their
    scores are not independent samples, so use their score-sum residuals as
    independent clusters.  A cancelled/failed half of a pair remains a valid
    one-observation cluster instead of being silently discarded.
    """
    rating, iid_standard_error = local_performance_rating(opponent_elo, scores)
    if (
        rating is None
        or not cluster_ids
        or len(cluster_ids) != len(scores)
    ):
        return rating, iid_standard_error

    clusters: dict[object, list[float]] = {}
    for cluster_id, score in zip(cluster_ids, scores):
        clusters.setdefault(cluster_id, []).append(float(score))
    total_games = float(len(scores))
    p = (float(sum(scores)) + 0.5) / float(total_games + 1.0)
    p = max(1e-6, min(1.0 - 1e-6, p))
    cluster_count = len(clusters)
    cluster_size_square_sum = sum(
        float(len(cluster_scores) ** 2)
        for cluster_scores in clusters.values()
    )
    # A zero empirical between-cluster residual is not evidence of zero
    # uncertainty (notably all draws, or every pair scoring 1/2).  Add a weak
    # one-pseudocluster variance guard.  It remains below iid variance once
    # several independent opening clusters exhibit genuine anti-correlation,
    # but gives a single paired opening its full cluster-level uncertainty.
    guard_variance = (
        p * (1.0 - p) * cluster_size_square_sum / (total_games * total_games)
        / float(cluster_count + 1 if cluster_count > 1 else 1)
    )
    residual_sum_squares = sum(
        (sum(cluster_scores) - len(cluster_scores) * p) ** 2
        for cluster_scores in clusters.values()
    )
    if cluster_count >= 2:
        empirical_variance = (
            float(cluster_count) / float(cluster_count - 1)
            * residual_sum_squares
            / (total_games * total_games)
        )
    else:
        empirical_variance = 0.0
    score_variance = max(guard_variance, empirical_variance)
    scale = math.log(10.0) / 400.0
    standard_error = math.sqrt(max(0.0, score_variance)) / max(
        1e-12,
        scale * p * (1.0 - p),
    )
    return rating, standard_error


def nearest_level_rating(
    opponent_elos: list[float],
    scores: list[float],
    cluster_ids: list[object] | None = None,
) -> tuple[float | None, float | None, int | None, int]:
    """Estimate strength from the tested level carrying the most local evidence.

    Stockfish ``UCI_Elo`` levels are not guaranteed to follow the textbook Elo
    slope under a fixed, short time control. The level closest to a 50% score is
    therefore the honest local calibration point; distant levels remain useful
    for bracketing but must not pull the reported rating away from that crossing.
    """
    if not scores or len(opponent_elos) != len(scores):
        return None, None, None, 0
    grouped: dict[int, list[tuple[float, object | None]]] = {}
    valid_clusters = cluster_ids is not None and len(cluster_ids) == len(scores)
    for index, (opponent, score) in enumerate(zip(opponent_elos, scores)):
        cluster_id = cluster_ids[index] if valid_clusters else None
        grouped.setdefault(int(round(float(opponent))), []).append((float(score), cluster_id))
    if not grouped:
        return None, None, None, 0

    def local_key(item):
        level, observations = item
        n = len(observations)
        smoothed_score = (float(sum(score for score, _ in observations)) + 0.5) / float(n + 1)
        return abs(smoothed_score - 0.5), -n, level

    level, observations = min(grouped.items(), key=local_key)
    level_scores = [score for score, _ in observations]
    level_clusters = [cluster_id for _, cluster_id in observations]
    rating, standard_error = local_performance_rating_clustered(
        float(level),
        level_scores,
        level_clusters if valid_clusters else None,
    )
    return rating, standard_error, int(level), int(len(level_scores))


def elo_fit_diagnostics(
    opponent_elos: list[float],
    scores: list[float],
    estimated_elo: float | None,
) -> dict:
    """Diagnose how well a fixed-slope textbook Elo curve fits the ladder."""
    model_se = elo_standard_error(opponent_elos, estimated_elo)
    result = {
        "model_standard_error": model_se,
        "standard_error": model_se,
        "overdispersion": 1.0,
        "pearson_chi2": 0.0,
        "degrees_of_freedom": 0,
        "fit_warning": False,
        "calibration_warning": False,
    }
    if estimated_elo is None or not opponent_elos or len(opponent_elos) != len(scores):
        return result
    grouped: dict[int, list[float]] = {}
    for opponent, score in zip(opponent_elos, scores):
        grouped.setdefault(int(round(float(opponent))), []).append(float(score))
    if len(grouped) < 3:
        return result
    pearson = 0.0
    for level, level_scores in grouped.items():
        n = float(len(level_scores))
        expected = expected_score(float(estimated_elo), float(level))
        variance = max(1e-6, n * expected * (1.0 - expected))
        pearson += ((float(sum(level_scores)) - n * expected) ** 2) / variance
    degrees_of_freedom = max(1, len(grouped) - 1)
    raw_dispersion = pearson / float(degrees_of_freedom)
    overdispersion = max(1.0, raw_dispersion)
    result.update(
        {
            "standard_error": None if model_se is None else model_se * math.sqrt(overdispersion),
            "overdispersion": overdispersion,
            "pearson_chi2": pearson,
            "degrees_of_freedom": degrees_of_freedom,
            "fit_warning": raw_dispersion >= 1.5,
            "calibration_warning": raw_dispersion >= 1.5,
        }
    )
    return result
