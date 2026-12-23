"""Pure adaptive Elo scheduling shared by raw-NN and MCTS evaluators.

This module knows which Stockfish levels and color-paired games to schedule.
It deliberately knows nothing about Torch, chess engines, NN inference or MCTS.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

from src.evaluation.elo_rating import (
    LadderRating,
    estimate_ladder_rating,
)


GameTask = tuple[int, int, bool]  # Stockfish Elo, game index, model plays white


def build_stockfish_elo_levels(
    minimum: int,
    maximum: int,
    *,
    initial_elo: float | None = None,
) -> list[int]:
    """Build a compact ladder from the UCI_Elo range reported by Stockfish."""
    minimum = int(minimum)
    maximum = int(maximum)
    if maximum < minimum:
        minimum, maximum = maximum, minimum
    if maximum == minimum:
        return [minimum]

    span = maximum - minimum
    coarse_step = 100 if span <= 800 else 200
    levels = {minimum, maximum}
    first_aligned = int(math.ceil(minimum / coarse_step) * coarse_step)
    levels.update(range(first_aligned, maximum + 1, coarse_step))

    try:
        center = float(initial_elo) if initial_elo is not None else None
    except (TypeError, ValueError):
        center = None
    if center is not None and math.isfinite(center):
        center = max(float(minimum), min(float(maximum), center))
        # A stored estimate such as 1906 is only a scheduling hint. Using it as
        # a literal UCI level created redundant pairs such as 1800/1806 and
        # 2000/2006, splitting evidence between indistinguishable opponents.
        center = float(int(round(center / 100.0)) * 100)
        # Dense local opponents give much more information than another sweep
        # over saturated 0%/100% levels. Wider offsets still recover if strength
        # changed substantially since the previous checkpoint measurement.
        for offset in (0, -100, 100, -200, 200, -400, 400, -600, 600, -800, 800):
            levels.add(max(minimum, min(maximum, int(round(center + offset)))))
    return sorted(levels)


class AdaptiveEloSchedule:
    """Stateful, inference-agnostic probe/focus/precision game selector."""

    def __init__(
        self,
        levels: Iterable[int],
        config: dict,
        *,
        max_total_games: int,
        workers: int,
        probe_games: int,
        focus_games: int,
        extra_round: int,
    ):
        self.levels = sorted({int(level) for level in levels})
        self.config = dict(config or {})
        self.max_total_games = max(1, int(max_total_games))
        self.probe_games = max(2, int(probe_games))
        self.focus_games = max(self.probe_games, int(focus_games))
        self.extra_round = max(2, int(extra_round))
        self.target_focus = max(
            1 if len(self.levels) == 1 else 2,
            int(self.config.get("adaptive_target_focus_levels", 4) or 4),
        )
        self.high_skip = float(self.config.get("adaptive_skip_high_score", 0.92) or 0.92)
        self.low_stop = float(self.config.get("adaptive_stop_low_score", 0.08) or 0.08)
        self.focus_min = float(self.config.get("adaptive_focus_min_score", 0.20) or 0.20)
        self.focus_max = float(self.config.get("adaptive_focus_max_score", 0.80) or 0.80)
        self.focus_min_games = min(self.focus_games, max(self.probe_games * 2, 16))
        self.target_se = float(self.config.get("adaptive_target_standard_error", 0.0) or 0.0)
        self.min_games_for_se_stop = max(
            self.probe_games * self.target_focus,
            int(self.config.get("adaptive_min_games_for_se_stop", 0) or 0),
        )
        min_batch = int(self.config.get("adaptive_min_batch_games", 0) or 0)
        if min_batch <= 0:
            min_batch = max(int(workers) * 2, self.probe_games * 3)
        self.min_batch_games = max(self.probe_games, min(self.max_total_games, min_batch))
        self.probe_levels_per_wave = max(
            1,
            min(len(self.levels), int(math.ceil(self.min_batch_games / max(1, self.probe_games)))),
        )
        initial = self.config.get("adaptive_initial_elo")
        try:
            initial = float(initial) if initial is not None else None
        except (TypeError, ValueError):
            initial = None
        self.initial_elo = initial if initial is not None and math.isfinite(initial) else None
        try:
            configured_min = self.config.get("stockfish_elo_min")
            configured_max = self.config.get("stockfish_elo_max")
            self.stockfish_elo_min = int(configured_min) if configured_min is not None else min(self.levels)
            self.stockfish_elo_max = int(configured_max) if configured_max is not None else max(self.levels)
        except (TypeError, ValueError):
            self.stockfish_elo_min = min(self.levels)
            self.stockfish_elo_max = max(self.levels)
        self.stockfish_elo_min, self.stockfish_elo_max = sorted(
            (self.stockfish_elo_min, self.stockfish_elo_max)
        )
        self.paired_games = bool(self.config.get("paired_openings_enabled", True))
        self.opening_suite_positions = max(
            0,
            int(self.config.get("opening_suite_positions", 0) or 0),
        )
        self.opening_offset_by_level = {
            level: self._opening_offset(level)
            for level in self.levels
        }
        # A low game-level SE can still be unstable when only a handful of
        # independent openings support it. Pairing is unchanged; this floor is
        # small relative to the normal minimum-game stop threshold.
        default_min_clusters = 8 if self.paired_games else 2
        self.min_independent_clusters = max(
            default_min_clusters,
            int(
                self.config.get(
                    "adaptive_min_independent_clusters_for_se_stop",
                    default_min_clusters,
                )
                or default_min_clusters
            ),
        )

        self.played_by_level = {level: 0 for level in self.levels}
        self.scheduled_by_level = {level: 0 for level in self.levels}
        self.scores_by_level: dict[int, list[float]] = {level: [] for level in self.levels}
        self.all_opponent_elos: list[float] = []
        self.all_scores: list[float] = []
        self.all_cluster_ids: list[object] = []
        # ``None`` means the caller did not provide a game index, so a color
        # pair cannot be verified and must not enter paired rating evidence.
        self.all_model_white: list[bool | None] = []
        self.rating_levels: list[int] = []
        self._bracket_seen_during_focus = False
        self._summary_cache: LadderRating | None = None
        self._report_summary_cache: LadderRating | None = None
        self._rating_indices_cache: tuple[int, ...] | None = None
        self.total_scheduled = 0

    @staticmethod
    def summarize(scores: list[float]) -> dict:
        wins = sum(score == 1.0 for score in scores)
        draws = sum(score == 0.5 for score in scores)
        losses = sum(score == 0.0 for score in scores)
        total = wins + draws + losses
        return {
            "wins": wins,
            "draws": draws,
            "losses": losses,
            "total": total,
            "score": (wins + 0.5 * draws) / total if total else 0.0,
        }

    def _opening_offset(self, level: int) -> int:
        if self.opening_suite_positions <= 0 or len(self.levels) <= 1:
            return 0
        # Stable by Stockfish level, not ladder position, so the same level
        # starts with the same deterministic opening across checkpoints even
        # if the surrounding candidate set changes.
        mixed = 37 * (int(level) // 100) + (int(level) % 100)
        return mixed % self.opening_suite_positions

    @staticmethod
    def _interleaved_order(levels: list[int]) -> list[int]:
        if len(levels) <= 2:
            return list(levels)
        # Breadth-first interval bisection brackets an unknown model quickly:
        # midpoint, lower midpoint, upper midpoint, then progressively finer
        # gaps. It avoids spending the first wave only on saturated extremes.
        order: list[int] = []
        intervals = [(0, len(levels) - 1)]
        seen: set[int] = set()
        while intervals:
            next_intervals = []
            for lo, hi in intervals:
                if lo > hi:
                    continue
                middle = (lo + hi) // 2
                if middle not in seen:
                    seen.add(middle)
                    order.append(levels[middle])
                if lo <= middle - 1:
                    next_intervals.append((lo, middle - 1))
                if middle + 1 <= hi:
                    next_intervals.append((middle + 1, hi))
            intervals = next_intervals
        return order

    @property
    def probe_order(self) -> list[int]:
        if self.initial_elo is None:
            return self._interleaved_order(self.levels)
        # Match the candidate grid so jitter around e.g. 1800 does not
        # alternate the second opponent between 1700 and 1900.
        center = round(self.initial_elo / 100.0) * 100
        nearest = min(self.levels, key=lambda level: (abs(float(level) - center), level))
        lower = sorted(
            (level for level in self.levels if level < nearest),
            key=lambda level: abs(float(level) - center),
        )
        upper = sorted(
            (level for level in self.levels if level > nearest),
            key=lambda level: abs(float(level) - center),
        )
        order = [nearest]
        first_side, second_side = (upper, lower) if float(nearest) < center else (lower, upper)
        for index in range(max(len(lower), len(upper))):
            if index < len(first_side):
                order.append(first_side[index])
            if index < len(second_side):
                order.append(second_side[index])
        return order

    def probe_waves(self):
        while True:
            levels = self.next_probe_levels()
            if not levels:
                return
            yield levels

    def _score_sides(self) -> tuple[list[int], list[int]]:
        evidence = [
            (level, self._stable_score(level))
            for level in self.played_levels()
        ]
        evidence = [(level, score) for level, score in evidence if score is not None]
        at_or_above = [level for level, score in evidence if score >= 0.5]
        at_or_below = [level for level, score in evidence if score <= 0.5]
        return at_or_above, at_or_below

    def has_rating_bracket(self) -> bool:
        """Whether the coherent ladder estimate has a genuine crossing."""
        return self.rating_summary().bracket is not None

    def rating_bracket(self) -> tuple[int | None, int | None]:
        """Return the estimator's correctly ordered Stockfish crossing, if any."""
        bracket = self.rating_summary().bracket
        if bracket is None:
            return None, None
        return int(bracket[0]), int(bracket[1])

    def probe_direction(self) -> int:
        """Return +1 above the probed range, -1 below it, else 0."""
        if self.rating_summary().bracket is not None:
            return 0
        at_or_above, at_or_below = self._score_sides()
        if at_or_above and not at_or_below:
            return 1
        if at_or_below and not at_or_above:
            return -1
        return 0

    def bracket_status(self) -> str:
        if self.rating_summary().bracket is not None:
            return "bracketed"
        played = self._rated_levels()
        if not played:
            return "unprobed"
        direction = self.probe_direction()
        if (
            direction > 0
            and max(played) >= self.stockfish_elo_max
            and self._edge_supported(max(played), direction)
        ):
            return "above_stockfish_range"
        if (
            direction < 0
            and min(played) <= self.stockfish_elo_min
            and self._edge_supported(min(played), direction)
        ):
            return "below_stockfish_range"
        return "unbracketed"

    def _score_guided_probe_center(self, level: int, direction: int) -> float | None:
        """Project a saturated frontier toward a more informative opponent level."""
        scores_by_cluster: dict[object, list[float]] = {}
        for index in self._rating_indices():
            if int(round(self.all_opponent_elos[index])) == int(level):
                scores_by_cluster.setdefault(self.all_cluster_ids[index], []).append(
                    float(self.all_scores[index])
                )
        cluster_scores = [
            sum(scores) / len(scores)
            for scores in scores_by_cluster.values()
        ]
        if not cluster_scores:
            return None
        score = sum(cluster_scores) / len(cluster_scores)
        if direction > 0 and score <= self.high_skip:
            return None
        if direction < 0 and score >= self.low_stop:
            return None

        probability = (sum(cluster_scores) + 0.5) / (len(cluster_scores) + 1.0)
        target_probability = 0.65 if direction > 0 else 0.35
        offset = 400.0 * math.log10(
            probability * (1.0 - target_probability)
            / (target_probability * (1.0 - probability))
        )
        minimum_step = min(
            (upper - lower for lower, upper in zip(self.levels, self.levels[1:])),
            default=100,
        )
        offset = min(max(600.0, float(minimum_step)), max(float(minimum_step), abs(offset)))
        return float(level) + direction * offset

    def next_probe_levels(self) -> list[int]:
        """Choose the next wave around the rating, expanding toward 50% evidence."""
        raw_played = set(self.played_levels())
        played = self._rated_levels()
        unplayed = [level for level in self.levels if level not in raw_played]
        if not unplayed:
            return []
        remaining_budget = self.max_total_games - self.total_scheduled
        if remaining_budget <= 0 or (self.paired_games and remaining_budget < 2):
            return []
        count = min(self.probe_levels_per_wave, len(unplayed))
        if self.initial_elo is not None:
            # A prior is a scheduling hint, so begin with the nearest opponent
            # and at most one adjacent level. Keep later waves local too: the
            # observed outcomes choose expansion direction, rather than
            # opening several distant opponents just to fill a batch.
            count = min(count, 2)
        if not raw_played:
            return self.probe_order[:count]

        direction = self.probe_direction()
        center = self.current_rating()
        if center is None:
            center = self.initial_elo
        if center is None:
            center = 0.5 * (min(self.levels) + max(self.levels))

        if direction > 0:
            directional = [level for level in unplayed if not played or level > max(played)]
            directional.sort(key=lambda level: (abs(float(level) - center), level))
            if played:
                score_guided_center = self._score_guided_probe_center(max(played), direction)
                if score_guided_center is not None:
                    directional.sort(
                        key=lambda level: (abs(float(level) - max(center, score_guided_center)), level)
                    )
        elif direction < 0:
            directional = [level for level in unplayed if not played or level < min(played)]
            directional.sort(key=lambda level: (abs(float(level) - center), -level))
            if played:
                score_guided_center = self._score_guided_probe_center(min(played), direction)
                if score_guided_center is not None:
                    directional.sort(
                        key=lambda level: (abs(float(level) - min(center, score_guided_center)), -level)
                    )
        else:
            directional = sorted(
                unplayed,
                key=lambda level: (abs(float(level) - center), level),
            )
        return directional[:count]

    def _build_level_tasks(self, level: int, count: int) -> list[GameTask]:
        scheduled_count = max(0, self.scheduled_by_level.get(int(level), 0))
        count = max(0, min(int(count), self.max_total_games - self.total_scheduled))
        if self.paired_games and self.opening_suite_positions > 0:
            # Replaying a deterministic opening does not add independent evidence.
            count = min(count, max(0, 2 * self.opening_suite_positions - scheduled_count))
        if self.paired_games:
            # Finish an existing half-pair if there is one, then schedule only
            # complete pairs. At an even starting index an odd cap leaves one
            # unused game instead of an unmatched color.
            if scheduled_count % 2:
                count = 1 + 2 * ((count - 1) // 2) if count else 0
            else:
                count -= count % 2
        tasks = []
        for offset in range(count):
            logical_index = scheduled_count + offset
            if self.paired_games and self.opening_suite_positions > 0:
                pair_index = (
                    self.opening_offset_by_level.get(int(level), 0)
                    + logical_index // 2
                ) % self.opening_suite_positions
                game_index = 2 * pair_index + logical_index % 2
            else:
                game_index = logical_index
            tasks.append((int(level), game_index, game_index % 2 == 0))
        return tasks

    def _commit_tasks(self, tasks: list[GameTask]) -> list[GameTask]:
        self.total_scheduled += len(tasks)
        for level, _, _ in tasks:
            self.scheduled_by_level[int(level)] = self.scheduled_by_level.get(int(level), 0) + 1
        return tasks

    def probe_tasks(self, wave_levels: Iterable[int]) -> list[GameTask]:
        tasks: list[GameTask] = []
        for level in dict.fromkeys(int(level) for level in wave_levels):
            remaining = self.max_total_games - self.total_scheduled - len(tasks)
            if remaining <= 0:
                break
            tasks.extend(self._build_level_tasks(level, min(self.probe_games, remaining)))
        return self._commit_tasks(tasks)

    def record_batch(
        self,
        opponent_elos: list[float],
        scores: list[float],
        game_indices: list[int] | None = None,
    ):
        if len(opponent_elos) != len(scores) or (game_indices is not None and len(game_indices) != len(scores)):
            raise ValueError("Every Elo score requires a matching opponent and, when supplied, game index.")
        valid_indices = game_indices is not None and len(game_indices) == len(scores)
        game_index_limit = (
            2 * self.opening_suite_positions
            if self.paired_games and self.opening_suite_positions > 0
            else self.max_total_games
        )
        for index, (opponent, score) in enumerate(zip(opponent_elos, scores)):
            level = int(round(float(opponent)))
            self.all_opponent_elos.append(float(opponent))
            self.all_scores.append(float(score))
            if valid_indices:
                try:
                    raw_game_index = float(game_indices[index])
                    if (
                        not math.isfinite(raw_game_index)
                        or not raw_game_index.is_integer()
                        or raw_game_index < 0
                        or raw_game_index >= game_index_limit
                    ):
                        raise ValueError
                    game_index = int(raw_game_index)
                except (TypeError, ValueError, OverflowError):
                    cluster_id = (level, "invalid_game_index", len(self.all_scores) - 1)
                    model_is_white = None
                else:
                    pair_index = game_index // 2 if self.paired_games else game_index
                    if self.paired_games and self.opening_suite_positions > 0:
                        pair_index %= self.opening_suite_positions
                        cluster_id = ("opening", pair_index)
                    else:
                        cluster_id = (level, pair_index)
                    model_is_white = game_index % 2 == 0
            else:
                # Legacy callers supplied no identity. Do not accidentally
                # merge unrelated waves by restarting the index at zero.
                cluster_id = (level, "unknown", len(self.all_scores) - 1)
                model_is_white = None
            self.all_cluster_ids.append(cluster_id)
            self.all_model_white.append(model_is_white)
            self.played_by_level[level] = self.played_by_level.get(level, 0) + 1
            self.scores_by_level.setdefault(level, []).append(float(score))
        if scores:
            self._summary_cache = None
            self._report_summary_cache = None
            self._rating_indices_cache = None

    def score(self, level: int) -> float | None:
        """Mean score from valid complete pairs (or all valid games when unpaired)."""
        selected = [
            float(self.all_scores[index])
            for index in self._rating_indices()
            if int(round(self.all_opponent_elos[index])) == int(level)
        ]
        return sum(selected) / len(selected) if selected else None

    def games(self, level: int) -> int:
        return int(self.played_by_level.get(int(level), 0) or 0)

    def complete_pair_scores(self) -> list[list[float | int]]:
        """Return [opponent Elo, opening index, paired mean] for valid pairs.

        Keep this panel independent of rating-level selection so training can
        compare checkpoints using every completed probe and focus opening.
        """
        if not self.paired_games or self.opening_suite_positions <= 0:
            return []
        totals = {}
        for i in self._rating_indices():
            level = int(round(self.all_opponent_elos[i]))
            opening = self.all_cluster_ids[i][1]
            key = (level, opening)
            totals[key] = totals.get(key, 0.0) + self.all_scores[i]
        return [[level, opening, total / 2] for (level, opening), total in sorted(totals.items())]

    def played_levels(self) -> list[int]:
        return [level for level in self.levels if self.games(level) > 0]

    def _rated_levels(self) -> list[int]:
        """Levels with at least one valid complete pair when pairing is on."""
        return [level for level in self.played_levels() if self._stable_score(level) is not None]

    def useful_candidate_count(self) -> int:
        return sum(
            score is not None and self.low_stop < score < self.high_skip
            for level in self.played_levels()
            for score in [self._stable_score(level)]
        )

    def should_stop_probing(self, wave_levels: Iterable[int]) -> bool:
        enough = self.useful_candidate_count() >= self.target_focus
        if enough and self.rating_summary().bracket is not None:
            return True
        direction = self.probe_direction()
        played = self._rated_levels()
        if direction > 0 and played and max(played) >= self.stockfish_elo_max:
            return True
        if direction < 0 and played and min(played) <= self.stockfish_elo_min:
            return True
        return not self.next_probe_levels()

    def rating_observations(self) -> tuple[list[float], list[float], list[object]]:
        # Keep full fit support intact: a moving focus set could discard one
        # side of a real crossing and change the reported estimate by
        # selection. Paired ratings include only verifiable white/black pairs;
        # cluster IDs remain shared across opponent levels for the clustered
        # variance calculation.
        indices = self._rating_indices()
        return (
            [self.all_opponent_elos[index] for index in indices],
            [self.all_scores[index] for index in indices],
            [self.all_cluster_ids[index] for index in indices],
        )

    def _rating_indices(self) -> tuple[int, ...]:
        if self._rating_indices_cache is not None:
            return self._rating_indices_cache
        indices = self._valid_rating_indices()
        if self.paired_games:
            indices = self._complete_pair_indices(indices)
        self._rating_indices_cache = tuple(indices)
        return self._rating_indices_cache

    def _valid_rating_indices(self) -> list[int]:
        indices = []
        for index, (opponent, score) in enumerate(zip(self.all_opponent_elos, self.all_scores)):
            try:
                opponent_value = float(opponent)
                score_value = float(score)
            except (TypeError, ValueError, OverflowError):
                continue
            if math.isfinite(opponent_value) and math.isfinite(score_value) and 0.0 <= score_value <= 1.0:
                indices.append(index)
        return indices

    def _complete_pair_indices(self, valid_indices: list[int]) -> list[int]:
        """Return both legs of exactly one white/black pair per level/cluster."""
        pair_indices: dict[tuple[int, object], list[int]] = {}
        pair_colors: dict[tuple[int, object], dict[bool, int]] = {}
        for index in valid_indices:
            opponent = self.all_opponent_elos[index]
            cluster_id = self.all_cluster_ids[index]
            model_white = self.all_model_white[index]
            if model_white is None:
                continue
            try:
                hash(cluster_id)
            except (TypeError, ValueError):
                continue
            key = (int(round(float(opponent))), cluster_id)
            pair_indices.setdefault(key, []).append(index)
            colors = pair_colors.setdefault(key, {True: 0, False: 0})
            colors[model_white] += 1
        return sorted(
            index
            for key, indices in pair_indices.items()
            if pair_colors[key][True] == 1 and pair_colors[key][False] == 1
            for index in indices
        )

    def rating_summary(self) -> LadderRating:
        """Return the unregularized estimate used to choose opponents."""
        if self._summary_cache is not None:
            return self._summary_cache
        opponents, scores, cluster_ids = self.rating_observations()
        self._summary_cache = estimate_ladder_rating(opponents, scores, cluster_ids)
        return self._summary_cache

    def report_rating_summary(self) -> LadderRating:
        """Return the regularized estimate used by the final report and precision target."""
        if self._report_summary_cache is not None:
            return self._report_summary_cache
        opponents, scores, cluster_ids = self.rating_observations()
        self._report_summary_cache = estimate_ladder_rating(
            opponents,
            scores,
            cluster_ids,
            regularize_weak_reversal=True,
        )
        return self._report_summary_cache

    def current_rating(self) -> float | None:
        return self.rating_summary().rating

    def current_standard_error(self) -> float | None:
        return self.report_rating_summary().standard_error

    def independent_cluster_count(self) -> int:
        return int(self.rating_summary().independent_clusters)

    def _independent_clusters_at(self, level: int) -> int:
        opponents, _, cluster_ids = self.rating_observations()
        return len({
            cluster_id
            for opponent, cluster_id in zip(opponents, cluster_ids)
            if int(round(opponent)) == int(level)
        })

    def _edge_supported(self, level: int, direction: int) -> bool:
        """Require strong pair-level evidence before reporting range censoring."""
        rated_opponents, rated_scores, rated_cluster_ids = self.rating_observations()
        cluster_scores: dict[object, list[float]] = {}
        for opponent, score, cluster_id in zip(rated_opponents, rated_scores, rated_cluster_ids):
            if int(round(opponent)) == int(level):
                cluster_scores.setdefault(cluster_id, []).append(float(score))
        pair_means = [
            sum(scores) / len(scores)
            for scores in cluster_scores.values()
            if not self.paired_games or len(scores) == 2
        ]
        if len(pair_means) < 8:
            return False
        n = float(len(pair_means))
        p = max(0.0, min(1.0, sum(pair_means) / n))
        z = 1.6448536269514722  # one-sided 95% Wilson bound
        z2 = z * z
        denominator = 1.0 + z2 / n
        center = p + z2 / (2.0 * n)
        margin = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
        lower = (center - margin) / denominator
        upper = (center + margin) / denominator
        return lower > 0.5 if direction > 0 else upper < 0.5

    def precise_enough(self) -> bool:
        if self.target_se <= 0.0:
            return False
        summary = self.report_rating_summary()
        if summary.bracket is None:
            return self.bracket_status() in {"above_stockfish_range", "below_stockfish_range"}
        support = {int(level) for level in summary.levels}
        rated_opponents, _, _ = self.rating_observations()
        support_games = sum(
            int(round(opponent)) in support
            for opponent in rated_opponents
        )
        if support_games < self.min_games_for_se_stop:
            return False
        if int(summary.independent_clusters) < self.min_independent_clusters:
            return False
        standard_error = summary.standard_error
        return standard_error is not None and float(standard_error) <= self.target_se

    def extend_game_budget(self, new_max_total_games: int) -> bool:
        """Increase the global budget without resetting accumulated evidence."""
        new_limit = max(self.max_total_games, int(new_max_total_games))
        if new_limit <= self.max_total_games:
            return False
        self.max_total_games = new_limit
        return True

    def _stable_score(self, level: int) -> float | None:
        # Direction and focus use validated, complete-pair evidence just like
        # the rating fit. Orphan legs contribute only to raw game accounting.
        return self.score(level)

    def _focus_sort_key(self, level: int):
        score = self._stable_score(level)
        center = self.current_rating()
        center_penalty = 0.0 if center is None else abs(float(level) - center) / 400.0
        score_penalty = 0.0 if score is None else abs(score - 0.5)
        rated_games = sum(
            int(round(self.all_opponent_elos[index])) == int(level)
            for index in self._rating_indices()
        )
        return center_penalty + score_penalty, rated_games, score_penalty

    def select_rating_levels(self) -> list[int]:
        candidates = self.played_levels()
        if not candidates:
            self.rating_levels = []
            return []
        summary = self.rating_summary()
        selected: list[int] = []
        lower, upper = self.rating_bracket()
        for level in (lower, upper):
            if level is not None and level in candidates and level not in selected:
                selected.append(level)
        direction = self.probe_direction()
        evidence_levels = self._rated_levels()
        if direction > 0 and evidence_levels and max(evidence_levels) >= self.stockfish_elo_max:
            selected.append(max(evidence_levels))
        elif direction < 0 and evidence_levels and min(evidence_levels) <= self.stockfish_elo_min:
            selected.append(min(evidence_levels))
        fitted_levels = sorted(
            (int(level) for level in summary.levels if int(level) in candidates and int(level) not in selected),
            key=self._focus_sort_key,
        )
        selected.extend(fitted_levels)
        selected = list(dict.fromkeys(selected))

        rest = sorted((level for level in candidates if level not in selected), key=self._focus_sort_key)
        informative = [
            level
            for level in rest
            if (score := self._stable_score(level)) is not None
            and self.low_stop < score < self.high_skip
        ]
        selected.extend(informative)
        selected.extend(level for level in rest if level not in selected)
        self.rating_levels = selected[: max(self.target_focus, len([lower, upper]) if lower is not None and upper is not None else 0)]
        self._bracket_seen_during_focus = summary.bracket is not None
        return list(self.rating_levels)

    def focus_tasks(self) -> list[GameTask]:
        self._append_directional_recovery_levels()
        tasks: list[GameTask] = []
        for level in self.rating_levels:
            focus_goal = self._focus_goal(level)
            if self.total_scheduled + len(tasks) >= self.max_total_games or self.games(level) >= focus_goal:
                continue
            if self.games(level) >= self.focus_min_games:
                score = self._stable_score(level)
                is_uncertain_edge = (
                    int(level) >= self.stockfish_elo_max and self.probe_direction() > 0
                ) or (
                    int(level) <= self.stockfish_elo_min and self.probe_direction() < 0
                )
                if score is not None and (score <= self.low_stop or score >= self.high_skip) and not (
                    is_uncertain_edge and not self._edge_supported(level, self.probe_direction())
                ):
                    continue
            count = min(
                self.extra_round,
                focus_goal - self.games(level),
                self.max_total_games - self.total_scheduled - len(tasks),
            )
            tasks.extend(self._build_level_tasks(level, count))
        return self._commit_tasks(tasks)

    def focus_complete(self) -> bool:
        if self._bracket_seen_during_focus and self.rating_summary().bracket is None:
            if self.next_probe_levels():
                return False
        return not any(self.games(level) < self._focus_goal(level) for level in self.rating_levels)

    def _append_directional_recovery_levels(self) -> None:
        if not self._bracket_seen_during_focus or self.rating_summary().bracket is not None:
            return
        for level in self.next_probe_levels():
            if level not in self.rating_levels:
                self.rating_levels.append(level)

    def _focus_goal(self, level: int) -> int:
        direction = self.probe_direction()
        is_range_edge = (
            (direction > 0 and int(level) >= self.stockfish_elo_max)
            or (direction < 0 and int(level) <= self.stockfish_elo_min)
        )
        goal = max(self.focus_games, 16 if self.paired_games else 8) if is_range_edge else self.focus_games
        if self.opening_suite_positions > 0 and self.paired_games:
            goal = min(goal, 2 * self.opening_suite_positions)
        return goal

    def precision_levels(self) -> list[int]:
        summary = self.rating_summary()
        support = [int(level) for level in summary.levels if int(level) in self.levels]
        required: list[int] = []
        if summary.bracket is not None:
            required.extend(int(level) for level in summary.bracket)
        direction = self.probe_direction()
        played = self._rated_levels()
        raw_played = set(self.played_levels())
        unplayed = [level for level in self.levels if level not in raw_played]
        if summary.bracket is None and direction > 0:
            beyond = sorted(level for level in unplayed if not played or level > max(played))
            if beyond:
                required.append(beyond[0])
            elif played and max(played) >= self.stockfish_elo_max:
                required.append(max(played))
        elif summary.bracket is None and direction < 0:
            beyond = sorted((level for level in unplayed if not played or level < min(played)), reverse=True)
            if beyond:
                required.append(beyond[0])
            elif played and min(played) <= self.stockfish_elo_min:
                required.append(min(played))
        elif summary.bracket is None and played:
            # A noisy/non-monotone ladder can lose its crossing after focus.
            # Recheck the closest observed boundary while budget remains.
            required.extend(sorted(played, key=self._focus_sort_key)[:2])

        # Spread precision games over informative nearby fitted levels instead
        # of repeatedly sampling a single nearest-looking noisy opponent.
        rating = summary.rating
        support.sort(key=lambda level: (
            abs(float(level) - float(rating)) if rating is not None else self._focus_sort_key(level)[0],
            self.games(level),
        ))
        informative = sorted(
            (
                level for level in played
                if (score := self._stable_score(level)) is not None
                and self.focus_min <= score <= self.focus_max
            ),
            key=lambda level: (
                abs(float(level) - float(rating)) if rating is not None else self._focus_sort_key(level)[0],
                self.games(level),
            ),
        )
        ordered = list(dict.fromkeys(required + support + informative))
        max_levels = max(self.target_focus, len(set(required)))
        result = []
        for level in ordered:
            if level not in self.levels:
                continue
            if self.opening_suite_positions > 0 and self.paired_games:
                if self.scheduled_by_level.get(level, 0) >= 2 * self.opening_suite_positions:
                    continue
            result.append(level)
            if len(result) >= max_levels:
                break
        return result

    def precision_tasks(self) -> tuple[list[int], list[GameTask]]:
        levels = self.precision_levels()
        tasks: list[GameTask] = []
        for index, level in enumerate(levels):
            remaining = self.max_total_games - self.total_scheduled - len(tasks)
            if remaining <= 0:
                break
            waves_left = len(levels) - index
            target_share = max(1, remaining // max(1, waves_left))
            count = min(
                self.extra_round,
                target_share,
                remaining,
            )
            if count <= 0:
                break
            tasks.extend(self._build_level_tasks(level, count))
        return levels, self._commit_tasks(tasks)
