"""Policy target weighting from completed MCTS root-search work."""

import math


def policy_weight_from_ratio(ratio, min_budget_ratio):
    """Ramp from the policy floor to the half-budget scout, then cap at 1.

    The input is eligible completed effort. The caller handles unknown counts
    and hard masks. Use the same curve for one root and a whole replay tensor.
    """
    floor = float(min_budget_ratio)
    if isinstance(ratio, (int, float)):
        if floor < 0.5 and ratio < 0.5:
            return max(0.0, (ratio - floor) * (0.5 / (0.5 - floor)))
        return min(ratio, 1.0)
    if floor < 0.5:
        ramp = (ratio - floor).mul_(0.5 / (0.5 - floor))
        return ramp.minimum(ratio).clamp_(0.0, 1.0)
    return ratio.clamp_max(1.0)


def mask_search_q(policy_weight, budget_ratio, min_q_budget_ratio):
    """Gate Q by completed effort, independent of the policy loss curve.

    Unknown search counts preserve the producer's decision. A policy-only
    scout cannot supervise Q, search consistency or correction ranking.
    """
    return policy_weight <= 0.0 or (
        budget_ratio is not None and budget_ratio < min_q_budget_ratio
    )


def search_count(value):
    """Validate an optional non-negative count before storing it in int32 replay."""
    if value is None or isinstance(value, bool):
        return None
    if type(value) is int:
        return value if 0 <= value <= 2**31 - 1 else None
    try:
        count = int(value)
        if 0 <= count <= 2**31 - 1 and float(value) == count:
            return count
    except (TypeError, ValueError, OverflowError):
        pass
    return None


def completed_search_count(effective, fresh, inherited_credit):
    """Prefer the completed total. Credit only visits explicitly granted by MCTS."""
    total = search_count(effective)
    if total is not None:
        return total
    new_visits = search_count(fresh)
    if new_visits is None:
        return None
    return search_count(new_visits + (search_count(inherited_credit) or 0))


def teacher_budget_ratio(
    effective_simulations,
    *,
    nominal_simulations,
    min_budget_ratio,
    policy_target_proven=False,
):
    """Return eligible completed effort before applying the policy curve.

    ``effective_simulations`` must be the completed ``simulations_used`` count
    (fresh visits plus any credited inherited visits), never the assigned
    ``simulation_budget``. ``None`` means the count is unavailable or invalid;
    callers can then preserve an existing replay weight. Below the configured
    threshold, policy learning is masked. An exact policy proof has unit
    weight regardless of search effort. A positive ratio is also the evidence
    used for the independent search-Q threshold.
    """
    if policy_target_proven:
        return 1.0
    if effective_simulations is None or isinstance(effective_simulations, bool):
        return None
    try:
        actual = float(effective_simulations)
        nominal = int(nominal_simulations)
        threshold = float(min_budget_ratio)
    except (TypeError, ValueError, OverflowError):
        return None
    if (
        not math.isfinite(actual)
        or actual < 0.0
        or not actual.is_integer()
        or nominal <= 0
        or not math.isfinite(threshold)
    ):
        return None
    threshold = min(1.0, max(0.0, threshold))
    actual_count = int(actual)
    if actual_count / float(nominal) < threshold:
        return 0.0
    return actual_count / float(nominal)
