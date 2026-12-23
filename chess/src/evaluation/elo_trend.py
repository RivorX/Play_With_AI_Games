"""Descriptive training telemetry. Never used for rating fits or promotion."""

import json
import math
from collections import defaultdict, deque
from statistics import median


def trailing_elo(values, errors):
    """Causal five-measurement average with bounded inverse-variance weights."""
    window = deque(maxlen=5)
    trend = []
    for value, error in zip(values, errors, strict=True):
        se = float(error) if error is not None else 0.0
        window.append((float(value), se if math.isfinite(se) and se > 0 else None))
        typical = median([s for _, s in window if s] or [1.0])
        # A noisy SE from a small opening sample must not dominate the curve.
        weights = [max(0.5, min(2.0, (typical / (s or typical)) ** 2)) for _, s in window]
        trend.append(sum(w * v for w, (v, _) in zip(weights, window)) / sum(weights))
    return trend


def _matched_scores(previous, current):
    """Compare equal-weight color pairs, clustering repeated openings across levels."""
    groups = defaultdict(list)
    for key in previous.keys() & current.keys():
        groups[key[1]].append(current[key] - previous[key])
    n = sum(map(len, groups.values()))
    if not n:
        return None
    change = sum(map(sum, groups.values())) / n
    count = len(groups)
    se = None
    if count >= 8:
        residuals = [sum(ds) - change * len(ds) for ds in groups.values()]
        variance = sum(r * r for r in residuals) * count / (count - 1) / n**2
        # Identical differences provide no empirical estimate of dispersion.
        if variance > 0:
            se = round(100 * math.sqrt(variance), 2)
    return dict(pairs=n, openings=count, delta_pp=round(100 * change, 2), se_pp=se)


class TrainingEloHistory:
    """One bounded history per exact evaluation protocol in this training process."""

    def __init__(self):
        self._series = defaultdict(lambda: deque(maxlen=5))

    def record(self, step, result):
        protocol = result.get("elo_protocol_settings")
        if not protocol or result.get("estimated_elo") is None or result.get("cancelled") or result.get("error"):
            return
        history = self._series[json.dumps(protocol, sort_keys=True)]
        if history and step <= history[-1][0]:
            return
        scores = {(level, opening): score for level, opening, score in result.get("opening_pair_scores", [])}
        previous = history[-1] if history else None
        history.append((step, result["estimated_elo"], result.get("elo_std_error"), scores))
        if not previous:
            return
        trend = trailing_elo([h[1] for h in history], [h[2] for h in history])[-1]
        result["elo_trend"] = round(trend, 1)
        result["elo_trend_count"] = len(history)
        print(f"  Elo trend ({len(history)} measurements): {trend:.1f}")
        match = _matched_scores(previous[3], scores)
        if match:
            result["matched_score"] = dict(previous_step=previous[0], **match)
            uncertainty = f" +/- {match['se_pp']:.1f} pp SE" if match["se_pp"] is not None else " (SE unavailable)"
            print(f"  Score vs step {previous[0]}: {match['delta_pp']:+.1f} pp{uncertainty}"
                  f" on {match['pairs']} matched pairs, {match['openings']} openings")
