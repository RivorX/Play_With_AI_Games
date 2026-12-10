"""Deterministic, feedback-driven epoch sampling for the v10 IL candidate pool."""

from __future__ import annotations

import hashlib
import time

import numpy as np
from torch.utils.data import Sampler


_STATE_VERSION = 2
_LEGACY_STATE_VERSION = 1
_MAX_ERROR_NATS = 8.0
_ERROR_SCALE = np.log1p(_MAX_ERROR_NATS)
_STATE_NIBBLE_MASK = 0x0F
_AGE_SHIFT = 4
_DIFFICULTY_SHIFT = 8
_PROGRESS_SHIFT = 12
_WEIGHT_CHUNK_ROWS = 1_000_000
_PROGRESS_HISTOGRAM_BINS = 1024
_PROGRESS_TELEMETRY_CHUNK_ROWS = 65_536
# Just above one quantization bin in the packed difficulty estimate.
_PROGRESS_NOISE_FLOOR = 0.08
_PROGRESS_SIGNAL_SCALE = 0.25
_REPLAY_PRIORITY_FLOOR = 0.08
_REPLAY_PRIORITY_SCALE = 0.64
_STABLE_REPLAY_MIX = 0.45
_DECAY_REPLAY_MIX = 0.25
_REPLAY_COVERAGE_RAMP = 0.55
_FEATURE_STATS_CHUNK_ROWS = 4_000_000
_LOCALITY_BLOCK_ROWS = 1 << 14
_LOCALITY_BLOCKS_PER_BATCH = 32


def _minimum_cap_for_target(group_counts, target_count):
    """Find the smallest per-position cap that can supply ``target_count`` rows.

    This is used only when the weighted-rank prefix reached the complete pool
    and the normal diversity cap cannot fill the epoch. Compressing the
    positive group sizes first makes the binary search independent of pool
    size in the usual case (many positions share the same small group size).
    """
    positive_count = int(np.count_nonzero(group_counts))
    if positive_count == 0:
        return 1

    positive = np.empty(positive_count, dtype=group_counts.dtype)
    write = 0
    for start in range(0, len(group_counts), _WEIGHT_CHUNK_ROWS):
        chunk = group_counts[start : start + _WEIGHT_CHUNK_ROWS]
        present = chunk[chunk > 0]
        end = write + len(present)
        positive[write:end] = present
        write = end

    sizes, frequencies = np.unique(positive, return_counts=True)
    prefix_groups = np.cumsum(frequencies, dtype=np.uint64)
    prefix_rows = np.cumsum(
        sizes.astype(np.uint64) * frequencies.astype(np.uint64), dtype=np.uint64
    )

    def capacity(cap):
        boundary = int(np.searchsorted(sizes, cap, side="right"))
        rows = int(prefix_rows[boundary - 1]) if boundary else 0
        larger_groups = positive_count - (
            int(prefix_groups[boundary - 1]) if boundary else 0
        )
        return rows + cap * larger_groups

    if capacity(int(sizes[-1])) < int(target_count):
        raise RuntimeError("position cap cannot supply the requested epoch size")
    low, high = 1, int(sizes[-1])
    while low < high:
        middle = (low + high) // 2
        if capacity(middle) >= target_count:
            high = middle
        else:
            low = middle + 1
    return low


def _build_priority_lookup():
    """Precompute bounded learnability scores for every packed row state."""
    packed = np.arange(1 << 16, dtype=np.uint16)
    exposures = (packed & _STATE_NIBBLE_MASK).astype(np.float32)
    ages = ((packed >> _AGE_SHIFT) & _STATE_NIBBLE_MASK).astype(np.float32)
    difficulty = (
        ((packed >> _DIFFICULTY_SHIFT) & _STATE_NIBBLE_MASK).astype(np.float32)
        / 15.0
    )
    progress = (packed >> _PROGRESS_SHIFT).astype(np.float32) / 15.0

    # A medium residual is more useful for learning than either a solved row
    # or an extreme residual that repeatedly fails to move. Progress retains
    # a bounded boost, discounted after long gaps; repeated residual-only
    # exposures steadily reduce the remaining adaptive bonus. The residual
    # preference itself also goes stale while exploration keeps revisiting rows.
    learnability = np.clip(1.0 - np.abs(difficulty - 0.45) / 0.55, 0.0, 1.0)
    learnability *= np.exp(-ages / 10.0)
    repeat_damping = 1.0 / (1.0 + 0.18 * np.maximum(exposures - 1.0, 0.0))
    progress_signal = np.sqrt(progress) * np.exp(-ages / 4.0)
    priority = 0.65 * learnability * repeat_damping + 0.35 * progress_signal
    priority *= (exposures > 0.0)
    return priority.astype(np.float32, copy=False)


def _summarize_observed_progress(progress, eligible):
    """Summarize repeat-only progress without sorting or copying the full batch.

    The strongest-decile mean uses a bounded histogram. Its score resolution is
    1 / 1024, while the mean and improving share are exact for the measurements.
    """
    count = 0
    positive = 0
    total = 0.0
    histogram_counts = np.zeros(_PROGRESS_HISTOGRAM_BINS, dtype=np.int64)
    histogram_sums = np.zeros(_PROGRESS_HISTOGRAM_BINS, dtype=np.float64)
    for start in range(0, len(progress), _PROGRESS_TELEMETRY_CHUNK_ROWS):
        end = min(len(progress), start + _PROGRESS_TELEMETRY_CHUNK_ROWS)
        valid = eligible[start:end]
        if not np.any(valid):
            continue
        values = progress[start:end][valid]
        count += len(values)
        total += float(values.sum(dtype=np.float64))
        positive += int(np.count_nonzero(values > 0.0))
        bins = np.minimum(
            (values * _PROGRESS_HISTOGRAM_BINS).astype(np.int32),
            _PROGRESS_HISTOGRAM_BINS - 1,
        )
        histogram_counts += np.bincount(
            bins, minlength=_PROGRESS_HISTOGRAM_BINS
        )
        histogram_sums += np.bincount(
            bins, weights=values, minlength=_PROGRESS_HISTOGRAM_BINS
        )

    if count == 0:
        return None, None, None, 0

    top_count = max(1, int(np.ceil(count * 0.10)))
    remaining = top_count
    top_total = 0.0
    for bucket in range(_PROGRESS_HISTOGRAM_BINS - 1, -1, -1):
        bucket_count = int(histogram_counts[bucket])
        if bucket_count == 0:
            continue
        selected = min(remaining, bucket_count)
        top_total += float(histogram_sums[bucket]) * (selected / bucket_count)
        remaining -= selected
        if remaining == 0:
            break
    return total / count, top_total / top_count, positive / count, count


_PRIORITY_LOOKUP = _build_priority_lookup()


class AdaptiveEpochSampler(Sampler):
    """Draw a diverse, reproducible epoch from a larger curated pool.

    Per-row state stores a saturating exposure count, elapsed-epoch age, the
    last measured excess loss, and smoothed improvement since that measurement.
    Four four-bit fields use 16 bits per candidate, or 36 MB for an
    18-million-row pool when checkpointed.
    One epoch combines broad exploration, representative coverage, and a capped
    preference for rows whose policy or value prediction is still improvable.
    """

    def __init__(self, features, epoch_size, *, dataset_id, seed,
                 locality_batch_size=None):
        self.features = features
        self.pool_size = int(len(features))
        requested_epoch_size = int(epoch_size)
        if self.pool_size <= 0:
            raise ValueError("adaptive sampler requires a non-empty candidate pool")
        if requested_epoch_size <= 0:
            raise ValueError("epoch_size must be positive")
        if self.pool_size > np.iinfo(np.uint32).max:
            raise ValueError("adaptive sampler pool exceeds its uint32 row index contract")
        self.epoch_size = min(requested_epoch_size, self.pool_size)
        self.locality_batch_size = (
            None if locality_batch_size is None else int(locality_batch_size)
        )
        if self.locality_batch_size is not None and self.locality_batch_size <= 0:
            raise ValueError("locality_batch_size must be positive when provided")
        self.dataset_id = str(dataset_id)
        if not self.dataset_id:
            raise ValueError("dataset_id must be non-empty")
        self.seed = int(seed)
        self._dataset_seed = int.from_bytes(
            hashlib.blake2b(self.dataset_id.encode("utf-8"), digest_size=8).digest(),
            "little",
        )

        required = {"game", "position", "bucket", "quality", "rarity"}
        names = set(features.dtype.names or ())
        missing = required - names
        if missing:
            raise ValueError(f"sampler features are missing fields: {sorted(missing)}")
        if np.dtype(features.dtype["game"]).kind not in "ui":
            raise TypeError("sampler game ids must be unsigned or signed integers")
        if np.dtype(features.dtype["position"]).kind not in "ui":
            raise TypeError("sampler position keys must be unsigned or signed integers")
        if np.dtype(features.dtype["bucket"]).kind not in "ui":
            raise TypeError("sampler bucket ids must be unsigned or signed integers")
        if "position_group" in names:
            if np.dtype(features.dtype["position_group"]).kind not in "ui":
                raise TypeError("sampler position groups must be unsigned or signed integers")

        game_ids = features["game"]
        bucket_ids = features["bucket"]
        group_ids = features["position_group"] if "position_group" in names else None
        soft_scores = features["soft_score"] if "soft_score" in names else None
        game_unsigned = np.dtype(features.dtype["game"]).kind == "u"
        bucket_unsigned = np.dtype(features.dtype["bucket"]).kind == "u"
        group_unsigned = (
            np.dtype(features.dtype["position_group"]).kind == "u"
            if group_ids is not None
            else True
        )

        # Structured mmap fields are strided. Gather immutable extrema in
        # bounded chunks instead of materializing a full int64 game-ID copy.
        game_max = 0
        game_min = 0
        bucket_max = 0
        bucket_min = 0
        group_max = 0
        group_min = 0
        soft_positive_count = 0
        game_chunk_ranges = []
        for start in range(0, self.pool_size, _FEATURE_STATS_CHUNK_ROWS):
            end = min(self.pool_size, start + _FEATURE_STATS_CHUNK_ROWS)
            game_chunk = game_ids[start:end]
            chunk_game_min = int(game_chunk.min())
            game_chunk_ranges.append((start, end, chunk_game_min))
            game_max = max(game_max, int(game_chunk.max()))
            if not game_unsigned:
                game_min = min(game_min, chunk_game_min)

            bucket_chunk = bucket_ids[start:end]
            bucket_max = max(bucket_max, int(bucket_chunk.max()))
            if not bucket_unsigned:
                bucket_min = min(bucket_min, int(bucket_chunk.min()))

            if group_ids is not None:
                group_chunk = group_ids[start:end]
                group_max = max(group_max, int(group_chunk.max()))
                if not group_unsigned:
                    group_min = min(group_min, int(group_chunk.min()))

        if group_ids is not None:
            if not group_unsigned and group_min < 0:
                raise ValueError("sampler position groups must be non-negative")
            if group_max >= self.pool_size:
                raise ValueError("sampler position-group IDs exceed the pool-size bound")
        if game_max > np.iinfo(np.int32).max:
            raise ValueError("sampler game id exceeds the supported int32 range")
        if not game_unsigned and game_min < 0:
            raise ValueError("sampler game ids must be non-negative")
        if not bucket_unsigned and bucket_min < 0:
            raise ValueError("bincount input must be non-negative")

        # Exposure count, recency, mastery, and progress occupy one nibble each.
        # Exposure counts saturate after 15 to keep the checkpoint compact.
        self._row_state = np.zeros(self.pool_size, dtype=np.uint16)
        self._game_counts = np.zeros(game_max + 1, dtype=np.int64)
        self._bucket_counts = np.zeros(bucket_max + 1, dtype=np.int64)
        for start, end, game_offset in game_chunk_ranges:
            local_game_ids = game_ids[start:end].astype(np.int64, copy=True)
            np.subtract(local_game_ids, game_offset, out=local_game_ids)
            game_histogram = np.bincount(local_game_ids)
            game_histogram_end = game_offset + len(game_histogram)
            np.add(
                self._game_counts[game_offset:game_histogram_end],
                game_histogram,
                out=self._game_counts[game_offset:game_histogram_end],
            )
            bucket_histogram = np.bincount(
                bucket_ids[start:end], minlength=len(self._bucket_counts)
            )
            np.add(self._bucket_counts, bucket_histogram, out=self._bucket_counts)
            if soft_scores is not None:
                soft_positive_count += int(
                    np.count_nonzero(
                        np.asarray(soft_scores[start:end], dtype=np.float32) > 0.0
                    )
                )
        self._nonempty_games = int(np.count_nonzero(self._game_counts))

        self._sampled_rows = np.empty(0, dtype=np.uint32)
        self._epoch = -1
        self._phase = "warmup"
        self._total_exposures = 0
        self._unique_exposures = 0
        self._draw_seconds = 0.0
        self._feedback_seconds = 0.0
        self._last_feedback_rows = 0
        self._last_feedback_repeat_rows = 0
        self._last_observed_progress_mean = None
        self._last_observed_progress_top10_mean = None
        self._last_observed_progress_positive_fraction = None
        self._last_observed_progress_rows = 0
        self._last_priority_mean = 0.0
        self._last_policy_gap_mean = 0.0
        self._last_value_gap_mean = 0.0
        self._sampled_unique_games = 0
        self._sampled_unique_positions = 0
        self._sampled_soft_fraction = 0.0
        self._sampled_unseen_fraction = 0.0
        self._sampled_revisit_fraction = 0.0
        self._sampled_replay_eligible_fraction = 0.0
        self._sampled_mastered_soft_fraction = 0.0
        # Candidate phase IDs are shared with curation: 0 opening, 1 middlegame,
        # 2 endgame. Exposure is measured just before this epoch's draw.
        self._phase_sample_counts = np.zeros(3, dtype=np.int64)
        self._phase_exposure_sums = np.zeros(3, dtype=np.float64)
        self._phase_soft_counts = np.zeros(3, dtype=np.int64)
        self._phase_progress_sums = np.zeros(3, dtype=np.float64)
        self._phase_progress_counts = np.zeros(3, dtype=np.int64)
        self._replay_weight_mix = 0.0
        self._has_soft_score = "soft_score" in names
        self._has_position_group = "position_group" in names
        self._position_group_count = group_max + 1 if self._has_position_group else 0
        self._pool_soft_fraction = (
            soft_positive_count / float(self.pool_size)
            if soft_scores is not None
            else 0.0
        )

    def __len__(self):
        return self.epoch_size

    def __iter__(self):
        if len(self._sampled_rows) != self.epoch_size:
            self.set_epoch(self._epoch + 1)
        return (int(row) for row in self._sampled_rows)

    def _advance_recency(self, epoch):
        if self._epoch < 0 or epoch <= self._epoch:
            return
        delta = min(epoch - self._epoch, 15)
        state = self._row_state
        packed = np.arange(1 << 16, dtype=np.uint16)
        counts = packed & _STATE_NIBBLE_MASK
        ages = ((packed >> _AGE_SHIFT) & _STATE_NIBBLE_MASK).astype(np.uint32)
        advanced_ages = np.minimum(15, ages + delta).astype(np.uint16)
        advanced_ages[counts == 0] = 0
        recency_lookup = (
            (packed & np.uint16(0xFF0F))
            | (advanced_ages << _AGE_SHIFT)
        )
        # Bound scratch memory independently of the full 136M-row candidate
        # pool; the 65K-entry LUT changes only the age nibble.
        for start in range(0, self.pool_size, _WEIGHT_CHUNK_ROWS):
            end = min(self.pool_size, start + _WEIGHT_CHUNK_ROWS)
            chunk = state[start:end]
            chunk[:] = recency_lookup[chunk]

    def _replay_mix(self, phase):
        """Return the replay interpolation coefficient, never a row quota.

        The ramp uses rows with actual feedback because coverage counters are
        advanced only by update_feedback(). Replay therefore stays off until
        the sampler has evidence to rank; during later phases it grows smoothly
        while broad coverage keeps a non-zero share of every row's weight.
        """
        if phase == "warmup":
            return 0.0
        phase_cap = (
            _STABLE_REPLAY_MIX if phase == "stable" else _DECAY_REPLAY_MIX
        )
        feedback_coverage = self._unique_exposures / float(self.pool_size)
        maturity = min(1.0, feedback_coverage / _REPLAY_COVERAGE_RAMP)
        return phase_cap * maturity

    def _sampling_weights(self, phase, start, end, bucket_factors):
        features = self.features
        mean_game_rows = self.pool_size / max(1, self._nonempty_games)
        row_state = self._row_state[start:end]
        exposures = (row_state & _STATE_NIBBLE_MASK).astype(np.float32)
        ages = ((row_state >> _AGE_SHIFT) & _STATE_NIBBLE_MASK).astype(np.float32)
        priority = _PRIORITY_LOOKUP[row_state]
        replay_mix = self._replay_mix(phase)
        difficulty_code = (row_state >> _DIFFICULTY_SHIFT) & _STATE_NIBBLE_MASK
        progress_code = row_state >> _PROGRESS_SHIFT
        recent_or_old = 0.65 + 0.35 * (ages / 15.0)
        novelty = np.where(
            exposures == 0.0,
            1.15,
            recent_or_old / np.sqrt(np.maximum(exposures, 1.0)),
        )
        game_rows = self._game_counts[features["game"][start:end]]
        game_balance = np.power(
            mean_game_rows / np.maximum(game_rows, 1), 0.25
        ).astype(np.float32)
        np.clip(game_balance, 0.70, 1.40, out=game_balance)

        quality = np.clip(features["quality"][start:end], 0.0, 1.0)
        rarity = np.clip(features["rarity"][start:end], 0.0, 1.0)
        representative = 0.55 + 0.25 * quality + 0.10 * rarity
        representative *= game_balance
        representative *= bucket_factors[features["bucket"][start:end]]
        coverage_weight = representative * novelty

        if self._has_soft_score:
            soft_score = np.clip(features["soft_score"][start:end], 0.0, 1.0)
            soft_reliability = 0.35 + 0.65 * quality
            # Keep soft targets useful for fresh and still-learnable positions.
            # Repeated, low-residual rows whose progress has stalled stop gaining
            # a permanent odds boost; their non-zero base sampling weight remains.
            mastered = (
                (exposures >= 2.0)
                & (difficulty_code <= 2)
                & (progress_code <= 1)
            )
            soft_retention = np.where(
                exposures == 0.0,
                1.0,
                np.where(
                    mastered,
                    0.05 + 0.10 * (ages / 15.0),
                    0.55 + 0.45 * priority,
                ),
            )
            soft_factor = 1.0 + (
                1.5 * soft_score * soft_reliability * soft_retention
            )
            coverage_weight *= soft_factor

        # Replay is a separate, bounded branch: it receives no weight for
        # unseen rows and little weight for solved or stalled rows. The signal
        # comes from the already available policy/value feedback state.
        # This coefficient interpolates row weights. It is not a promise that
        # the same fraction of selected rows comes from a replay bucket.
        if replay_mix > 0.0:
            replay_signal = np.clip(
                (priority - _REPLAY_PRIORITY_FLOOR) / _REPLAY_PRIORITY_SCALE,
                0.0,
                1.0,
            )
            stalled_hard = (
                (exposures >= 3.0)
                & (difficulty_code >= 9)
                & (progress_code <= 1)
            )
            # A large residual alone is not evidence that another pass will
            # teach the model. After repeated high-error measurements without
            # progress, reduce replay pressure while preserving the coverage
            # branch; let the replay pressure recover after a long idle period.
            stalled_discount = 0.40 + 0.30 * (ages / 15.0)
            replay_signal *= np.where(stalled_hard, stalled_discount, 1.0)
            quality_gate = 0.25 + 0.75 * quality
            replay_weight = representative * (1.5 * replay_signal * quality_gate)
            if self._has_soft_score:
                replay_weight *= soft_factor
            row_weights = (
                (1.0 - replay_mix) * coverage_weight
                + replay_mix * replay_weight
            )
        else:
            row_weights = coverage_weight
        np.maximum(row_weights, np.float32(1.0e-6), out=row_weights)
        return row_weights

    def _cap_ranked_candidates(
        self, candidate_scores, candidate_ids, position_cap, *, position_counts=None
    ):
        """Keep the best weighted-rank rows per canonical chess position."""
        if self._has_position_group:
            candidate_groups = self.features["position_group"][candidate_ids]
            if position_counts is None:
                # A pool can contain 136M+ groups while the initial ranked
                # prefix contains only 20M candidates. Avoid a pool-sized
                # int64 bincount in that common case; its output alone can
                # exceed 1 GB. Sparse inverse IDs are bounded by the prefix.
                use_sparse_counts = self._position_group_count > max(
                    1_000_000, 2 * len(candidate_ids)
                )
                if use_sparse_counts:
                    _, group_inverse, group_counts = np.unique(
                        candidate_groups,
                        return_inverse=True,
                        return_counts=True,
                    )
                    over_cap = (group_counts > int(position_cap))[group_inverse]
                else:
                    group_counts = np.bincount(
                        candidate_groups, minlength=self._position_group_count
                    )
                    over_cap = np.empty(len(candidate_ids), dtype=np.bool_)
                    for start in range(0, len(candidate_ids), _WEIGHT_CHUNK_ROWS):
                        end = min(len(candidate_ids), start + _WEIGHT_CHUNK_ROWS)
                        groups = candidate_groups[start:end]
                        np.greater(
                            group_counts[groups],
                            int(position_cap),
                            out=over_cap[start:end],
                        )
            else:
                # Reuse full-pool counts when relaxing the cap after the
                # initial pass. This avoids another histogram and, critically,
                # avoids recomputing every weighted race score.
                group_counts = position_counts
                over_cap = np.empty(len(candidate_ids), dtype=np.bool_)
                for start in range(0, len(candidate_ids), _WEIGHT_CHUNK_ROWS):
                    end = min(len(candidate_ids), start + _WEIGHT_CHUNK_ROWS)
                    groups = candidate_groups[start:end]
                    np.greater(
                        group_counts[groups],
                        int(position_cap),
                        out=over_cap[start:end],
                    )
            distinct_groups = int(
                np.count_nonzero(group_counts)
                if len(group_counts) == self._position_group_count
                else len(group_counts)
            )
            if not np.any(over_cap):
                return candidate_ids, candidate_scores, distinct_groups, group_counts

            np.logical_not(over_cap, out=over_cap)
            non_duplicate_ids = candidate_ids[over_cap]
            non_duplicate_scores = candidate_scores[over_cap]
            np.logical_not(over_cap, out=over_cap)
            duplicate_ids = candidate_ids[over_cap]
            duplicate_groups = candidate_groups[over_cap]
            duplicate_scores = candidate_scores[over_cap]
            duplicate_order = np.lexsort((duplicate_scores, duplicate_groups))
            sorted_groups = duplicate_groups[duplicate_order]
            group_start_mask = np.empty(len(duplicate_order), dtype=np.bool_)
            group_start_mask[0] = True
            group_start_mask[1:] = sorted_groups[1:] != sorted_groups[:-1]
            group_starts = np.flatnonzero(group_start_mask)
            group_ends = np.r_[group_starts[1:], len(duplicate_order)]
            group_lengths = group_ends - group_starts
            group_ranks = (
                np.arange(len(duplicate_order), dtype=np.uint64)
                - np.repeat(group_starts.astype(np.uint64), group_lengths)
            )
            retained_duplicate_order = duplicate_order[group_ranks < int(position_cap)]
            retained_duplicate_ids = duplicate_ids[retained_duplicate_order]
            return (
                np.concatenate((non_duplicate_ids, retained_duplicate_ids)),
                np.concatenate(
                    (non_duplicate_scores, duplicate_scores[retained_duplicate_order])
                ),
                distinct_groups,
                group_counts,
            )

        candidate_positions = self.features["position"][candidate_ids]
        order = np.lexsort((candidate_scores, candidate_positions))
        sorted_positions = candidate_positions[order]
        group_start_mask = np.empty(len(order), dtype=np.bool_)
        group_start_mask[0] = True
        group_start_mask[1:] = sorted_positions[1:] != sorted_positions[:-1]
        group_starts = np.flatnonzero(group_start_mask)
        group_ends = np.r_[group_starts[1:], len(order)]
        group_lengths = group_ends - group_starts
        group_ranks = (
            np.arange(len(order), dtype=np.uint64)
            - np.repeat(group_starts.astype(np.uint64), group_lengths)
        )
        retained_order = order[group_ranks < int(position_cap)]
        return (
            candidate_ids[retained_order],
            candidate_scores[retained_order],
            len(group_starts),
            group_lengths,
        )

    def _draw_with_position_cap(self, rng, bucket_factors, phase, max_per_position=2):
        """Weighted sampling without replacement via exponential race ranks.

        The score ``Exp(1) / weight`` gives the Plackett-Luce ordering. Keeping
        its global prefix preserves row weight order. Position diversity only
        removes the lower-ranked variants within a position. The cutoff expands
        only when that cap leaves too few rows. A float32 first-pass cutoff is
        only a monotone superset filter; exact float64 scores still determine
        the candidate prefix and its row-ID tie order.
        """
        target_count = self.epoch_size
        score_rng_state = rng.bit_generator.state
        candidate_count = target_count
        position_cap = int(max_per_position)

        def score_chunk(start, end):
            weights = self._sampling_weights(phase, start, end, bucket_factors)
            scores = rng.random(end - start, dtype=np.float64)
            np.maximum(scores, np.finfo(np.float64).tiny, out=scores)
            np.log(scores, out=scores)
            np.negative(scores, out=scores)
            np.divide(scores, weights, out=scores)
            return scores

        def reconstruct_exact_prefix(cutoff, needed_equal, post_score_rng_state):
            candidate_ids = np.empty(candidate_count, dtype=np.uint32)
            candidate_scores = np.empty(candidate_count, dtype=np.float64)
            write = 0
            rng.bit_generator.state = score_rng_state
            for start in range(0, self.pool_size, _WEIGHT_CHUNK_ROWS):
                end = min(self.pool_size, start + _WEIGHT_CHUNK_ROWS)
                scores = score_chunk(start, end)
                less = np.flatnonzero(scores < cutoff)
                less_end = write + len(less)
                candidate_ids[write:less_end] = (less + start).astype(
                    np.uint32, copy=False
                )
                candidate_scores[write:less_end] = scores[less]
                write = less_end
                if needed_equal:
                    equal = np.flatnonzero(scores == cutoff)
                    take = min(needed_equal, len(equal))
                    if take:
                        candidate_ids[write : write + take] = (
                            equal[:take] + start
                        ).astype(np.uint32, copy=False)
                        candidate_scores[write : write + take] = cutoff
                        write += take
                        needed_equal -= take
            rng.bit_generator.state = post_score_rng_state
            if write != candidate_count:
                raise RuntimeError("weighted sampler could not reconstruct its cutoff")
            return candidate_ids, candidate_scores

        def finish_selection(eligible, eligible_scores, distinct_positions):
            if len(eligible) > target_count:
                selected_order = np.argpartition(
                    eligible_scores, target_count - 1
                )[:target_count]
                selected = eligible[selected_order]
                del selected_order
            else:
                selected = eligible.copy()
            if candidate_count == target_count:
                self._sampled_unique_positions = int(distinct_positions)
            elif self._has_position_group:
                self._sampled_unique_positions = int(
                    np.unique(self.features["position_group"][selected]).size
                )
            else:
                self._sampled_unique_positions = int(
                    np.unique(self.features["position"][selected]).size
                )
            if self.locality_batch_size is None:
                rng.shuffle(selected)
                return selected
            return self._interleave_local_rows(selected, rng)

        while True:
            rng.bit_generator.state = score_rng_state
            race_scores = np.empty(self.pool_size, dtype=np.float32)
            finite_rounded_scores = True
            for start in range(0, self.pool_size, _WEIGHT_CHUNK_ROWS):
                end = min(self.pool_size, start + _WEIGHT_CHUNK_ROWS)
                scores = score_chunk(start, end)
                rounded = scores.astype(np.float32)
                if not np.all(np.isfinite(rounded)):
                    finite_rounded_scores = False
                race_scores[start:end] = rounded
            post_score_rng_state = rng.bit_generator.state

            use_exact_route = not finite_rounded_scores
            candidate_total = 0
            if not use_exact_route:
                race_scores.partition(candidate_count - 1)
                cutoff_rounded = float(race_scores[candidate_count - 1])
                if not np.isfinite(cutoff_rounded):
                    use_exact_route = True
                else:
                    for start in range(0, self.pool_size, _WEIGHT_CHUNK_ROWS):
                        end = min(self.pool_size, start + _WEIGHT_CHUNK_ROWS)
                        candidate_total += int(
                            np.count_nonzero(race_scores[start:end] <= cutoff_rounded)
                        )
                    refinement_limit = min(
                        self.pool_size,
                        candidate_count + max(4096, candidate_count // 16),
                    )
                    if (
                        candidate_total < candidate_count
                        or candidate_total > refinement_limit
                    ):
                        use_exact_route = True
            del race_scores

            if use_exact_route:
                # Preserve the legacy path for NaNs, overflow, or unusually
                # wide rounded ties; this branch is uncommon for valid data.
                rng.bit_generator.state = score_rng_state
                exact_race_scores = np.empty(self.pool_size, dtype=np.float64)
                for start in range(0, self.pool_size, _WEIGHT_CHUNK_ROWS):
                    end = min(self.pool_size, start + _WEIGHT_CHUNK_ROWS)
                    exact_race_scores[start:end] = score_chunk(start, end)
                post_score_rng_state = rng.bit_generator.state
                exact_race_scores.partition(candidate_count - 1)
                cutoff = exact_race_scores[candidate_count - 1]
                less_count = 0
                for start in range(0, candidate_count, _WEIGHT_CHUNK_ROWS):
                    end = min(candidate_count, start + _WEIGHT_CHUNK_ROWS)
                    less_count += int(
                        np.count_nonzero(exact_race_scores[start:end] < cutoff)
                    )
                del exact_race_scores
                candidate_ids, candidate_scores = reconstruct_exact_prefix(
                    cutoff, candidate_count - less_count, post_score_rng_state
                )
            else:
                # Release the pool-sized threshold before allocating this
                # bounded, near-top-k candidate superset.
                superset_ids = np.empty(candidate_total, dtype=np.uint32)
                superset_scores = np.empty(candidate_total, dtype=np.float64)
                write = 0
                rng.bit_generator.state = score_rng_state
                for start in range(0, self.pool_size, _WEIGHT_CHUNK_ROWS):
                    end = min(self.pool_size, start + _WEIGHT_CHUNK_ROWS)
                    scores = score_chunk(start, end)
                    rounded = scores.astype(np.float32)
                    included = np.flatnonzero(rounded <= cutoff_rounded)
                    included_end = write + len(included)
                    superset_ids[write:included_end] = (included + start).astype(
                        np.uint32, copy=False
                    )
                    superset_scores[write:included_end] = scores[included]
                    write = included_end
                rng.bit_generator.state = post_score_rng_state
                if write != candidate_total:
                    raise RuntimeError("weighted sampler could not rebuild its rounded prefix")

                if candidate_total == candidate_count:
                    cutoff = float(superset_scores.max())
                else:
                    order = np.argpartition(superset_scores, candidate_count - 1)
                    cutoff = float(superset_scores[order[candidate_count - 1]])
                    del order
                less_count = 0
                for start in range(0, candidate_total, _WEIGHT_CHUNK_ROWS):
                    end = min(candidate_total, start + _WEIGHT_CHUNK_ROWS)
                    less_count += int(
                        np.count_nonzero(superset_scores[start:end] < cutoff)
                    )

                # Match the original per-chunk order exactly: lower scores in
                # each chunk precede equal-cutoff rows, with ties by row ID.
                candidate_ids = np.empty(candidate_count, dtype=np.uint32)
                candidate_scores = np.empty(candidate_count, dtype=np.float64)
                needed_equal = candidate_count - less_count
                write = 0
                cursor = 0
                for start in range(0, self.pool_size, _WEIGHT_CHUNK_ROWS):
                    end = min(self.pool_size, start + _WEIGHT_CHUNK_ROWS)
                    chunk_start = cursor
                    # Superset IDs were appended in ascending source-row order.
                    # Locate each source chunk boundary with a vectorized binary
                    # search instead of advancing this Python cursor once per
                    # candidate (millions of interpreter iterations per epoch).
                    cursor = int(np.searchsorted(superset_ids, end, side="left"))
                    chunk_scores = superset_scores[chunk_start:cursor]
                    less = np.flatnonzero(chunk_scores < cutoff)
                    less_end = write + len(less)
                    candidate_ids[write:less_end] = superset_ids[chunk_start + less]
                    candidate_scores[write:less_end] = chunk_scores[less]
                    write = less_end
                    if needed_equal:
                        equal = np.flatnonzero(chunk_scores == cutoff)
                        take = min(needed_equal, len(equal))
                        if take:
                            candidate_ids[write : write + take] = superset_ids[
                                chunk_start + equal[:take]
                            ]
                            candidate_scores[write : write + take] = cutoff
                            write += take
                            needed_equal -= take
                del superset_ids, superset_scores
                rng.bit_generator.state = post_score_rng_state
                if write != candidate_count:
                    raise RuntimeError("weighted sampler could not reconstruct its cutoff")

            rng.bit_generator.state = post_score_rng_state
            eligible, eligible_scores, distinct_positions, position_counts = (
                self._cap_ranked_candidates(
                    candidate_scores, candidate_ids, position_cap
                )
            )
            if len(eligible) >= target_count:
                return finish_selection(
                    eligible, eligible_scores, distinct_positions
                )
            if candidate_count < self.pool_size:
                candidate_count = min(
                    self.pool_size,
                    max(candidate_count + 1, int(np.ceil(candidate_count * 1.25))),
                )
                del candidate_ids, candidate_scores, eligible, eligible_scores
                if self._has_position_group:
                    del position_counts
                continue

            # At the complete pool, incremental cap increases can require
            # millions of full-pool rescoring passes for a skewed distribution.
            position_cap = _minimum_cap_for_target(position_counts, target_count)
            eligible, eligible_scores, distinct_positions, _ = (
                self._cap_ranked_candidates(
                    candidate_scores,
                    candidate_ids,
                    position_cap,
                    position_counts=position_counts
                    if self._has_position_group
                    else None,
                )
            )
            if len(eligible) < target_count:
                raise RuntimeError("relaxed position cap could not fill the epoch")
            return finish_selection(eligible, eligible_scores, distinct_positions)


    def _interleave_local_rows(self, selected, rng):
        """Shuffle within mmap-local windows and mix many windows per batch."""
        if len(selected) < 2:
            return selected
        selected.sort(kind="quicksort")
        block_count = (self.pool_size + _LOCALITY_BLOCK_ROWS - 1) // _LOCALITY_BLOCK_ROWS
        block_starts = np.searchsorted(
            selected,
            np.arange(block_count, dtype=np.uint64) * _LOCALITY_BLOCK_ROWS,
            side="left",
        ).astype(np.int64, copy=False)
        block_ends = np.r_[block_starts[1:], len(selected)]
        block_sizes = block_ends - block_starts
        active_blocks = np.flatnonzero(block_sizes)
        if len(active_blocks) <= 1:
            rng.shuffle(selected)
            return selected

        for block_id in active_blocks:
            start = int(block_starts[block_id])
            stop = int(block_ends[block_id])
            rng.shuffle(selected[start:stop])

        batch_size = int(self.locality_batch_size)
        fanout = min(_LOCALITY_BLOCKS_PER_BATCH, batch_size, len(active_blocks))
        rows_per_block = max(1, batch_size // max(1, fanout))
        block_order = active_blocks.copy()
        rng.shuffle(block_order)
        lane_blocks = np.full(fanout, -1, dtype=np.int64)
        lane_cursor = np.zeros(fanout, dtype=np.int64)
        initial_lanes = min(fanout, len(block_order))
        lane_blocks[:initial_lanes] = block_order[:initial_lanes]
        next_block = initial_lanes
        lane_order = np.arange(fanout, dtype=np.int64)
        ordered = np.empty_like(selected)
        written = 0
        while written < len(selected):
            rng.shuffle(lane_order)
            active_lanes = []
            for lane in lane_order:
                block_id = int(lane_blocks[lane])
                if block_id < 0:
                    continue
                block_stop = int(block_ends[block_id])
                start = int(block_starts[block_id]) + int(lane_cursor[lane])
                stop = min(start + rows_per_block, block_stop)
                count = stop - start
                if count:
                    lane_rows = selected[start:stop]
                    # The lane still draws from its shuffled block, but emit
                    # this small slice in source-row order. This preserves the
                    # cross-block batch mix while keeping each window's reads
                    # moving forward through the mapped records.
                    lane_rows.sort(kind="quicksort")
                    ordered[written:written + count] = lane_rows
                    written += count
                    lane_cursor[lane] += count
                if int(lane_cursor[lane]) < block_stop - int(block_starts[block_id]):
                    active_lanes.append(int(lane))
                elif next_block < len(block_order):
                    lane_blocks[lane] = block_order[next_block]
                    next_block += 1
                    lane_cursor[lane] = 0
                    active_lanes.append(int(lane))
                else:
                    lane_blocks[lane] = -1
                    lane_cursor[lane] = 0
                if written == len(selected):
                    break
            if not active_lanes and written != len(selected):
                raise RuntimeError("locality shuffle exhausted its source blocks early")
        if written != len(selected):
            raise RuntimeError(
                f"locality shuffle emitted {written:,}/{len(selected):,} sampled rows"
            )
        return ordered

    def set_epoch(self, epoch, phase=None):
        """Prepare an exact deterministic epoch and preserve caller-selected phase."""
        epoch = int(epoch)
        if epoch < 0:
            raise ValueError("epoch must be non-negative")
        phase = self._phase if phase is None else str(phase).lower()
        if phase not in {"warmup", "stable", "decay"}:
            raise ValueError(f"unsupported sampler phase: {phase!r}")
        if (
            self._epoch == epoch
            and self._phase == phase
            and len(self._sampled_rows) == self.epoch_size
        ):
            return

        self._last_observed_progress_mean = None
        self._last_observed_progress_top10_mean = None
        self._last_observed_progress_positive_fraction = None
        self._last_observed_progress_rows = 0
        self._phase_progress_sums.fill(0.0)
        self._phase_progress_counts.fill(0)
        started = time.perf_counter()
        self._advance_recency(epoch)
        dataset_low = self._dataset_seed & 0xFFFFFFFF
        dataset_high = (self._dataset_seed >> 32) & 0xFFFFFFFF
        seed_low = self.seed & 0xFFFFFFFF
        seed_high = (self.seed >> 32) & 0xFFFFFFFF
        epoch_low = epoch & 0xFFFFFFFF
        epoch_high = (epoch >> 32) & 0xFFFFFFFF
        rng = np.random.default_rng(
            np.random.SeedSequence(
                [seed_low, seed_high, epoch_low, epoch_high, dataset_low, dataset_high]
            )
        )
        bucket_counts = self._bucket_counts
        present = bucket_counts > 0
        bucket_factors = np.ones(len(bucket_counts), dtype=np.float32)
        if int(present.sum()) > 1:
            geometric_scale = np.exp(
                np.mean(np.log(bucket_counts[present].astype(np.float64)))
            )
            bucket_factors[present] = np.power(
                geometric_scale / bucket_counts[present], 0.12
            ).astype(np.float32)
            np.clip(bucket_factors, 0.75, 1.35, out=bucket_factors)
        self._sampled_rows = self._draw_with_position_cap(
            rng, bucket_factors, phase
        )
        self._epoch = epoch
        self._phase = phase
        self._replay_weight_mix = self._replay_mix(phase)
        self._sampled_unique_games = int(
            np.count_nonzero(
                np.bincount(
                    self.features["game"][self._sampled_rows],
                    minlength=len(self._game_counts),
                )
            )
        )
        state = self._row_state
        fresh_rows = 0
        replay_eligible_rows = 0
        mastered_soft_rows = 0
        priority_sum = 0.0
        sampled_soft_rows = 0
        self._phase_sample_counts.fill(0)
        self._phase_exposure_sums.fill(0.0)
        self._phase_soft_counts.fill(0)
        for start in range(0, self.epoch_size, _WEIGHT_CHUNK_ROWS):
            end = min(self.epoch_size, start + _WEIGHT_CHUNK_ROWS)
            selected = self._sampled_rows[start:end]
            sampled_state = state[selected]
            sampled_exposures = sampled_state & _STATE_NIBBLE_MASK
            sampled_unseen = sampled_exposures == 0
            sampled_priority = _PRIORITY_LOOKUP[sampled_state]
            sampled_buckets = np.asarray(
                self.features["bucket"][selected], dtype=np.int64
            )
            self._phase_sample_counts += np.bincount(sampled_buckets, minlength=3)[:3]
            self._phase_exposure_sums += np.bincount(
                sampled_buckets, weights=sampled_exposures, minlength=3
            )[:3]
            fresh_rows += int(np.count_nonzero(sampled_unseen))
            # This is the exact positive-signal boundary used by replay weights.
            replay_eligible_rows += int(
                np.count_nonzero(
                    (~sampled_unseen)
                    & (sampled_priority > _REPLAY_PRIORITY_FLOOR)
                )
            )
            priority_sum += float(sampled_priority.sum(dtype=np.float64))
            if self._has_soft_score:
                sampled_soft = self.features["soft_score"][selected] > 0.0
                sampled_soft_rows += int(np.count_nonzero(sampled_soft))
                self._phase_soft_counts += np.bincount(
                    sampled_buckets[sampled_soft], minlength=3
                )[:3]
                sampled_difficulty = (
                    (sampled_state >> _DIFFICULTY_SHIFT) & _STATE_NIBBLE_MASK
                )
                sampled_progress = sampled_state >> _PROGRESS_SHIFT
                mastered_soft_rows += int(
                    np.count_nonzero(
                        sampled_soft
                        & (sampled_exposures >= 2)
                        & (sampled_difficulty <= 2)
                        & (sampled_progress <= 1)
                    )
                )

        self._sampled_unseen_fraction = fresh_rows / float(self.epoch_size)
        self._sampled_revisit_fraction = 1.0 - self._sampled_unseen_fraction
        self._sampled_replay_eligible_fraction = (
            replay_eligible_rows / float(self.epoch_size)
        )
        self._sampled_soft_fraction = (
            sampled_soft_rows / float(self.epoch_size)
        )
        self._sampled_mastered_soft_fraction = (
            mastered_soft_rows / float(self.epoch_size)
        )
        self._last_priority_mean = priority_sum / float(self.epoch_size)
        self._draw_seconds = time.perf_counter() - started

    def update_feedback(self, sample_ids, policy_gap, value_gap, *, unique_ids=False):
        """Update per-row mastery, learning progress, exposure and recency state."""
        started = time.perf_counter()
        ids = np.asarray(sample_ids).reshape(-1)
        policy = np.asarray(policy_gap, dtype=np.float32).reshape(-1)
        value = np.asarray(value_gap, dtype=np.float32).reshape(-1)
        if not (len(ids) == len(policy) == len(value)):
            raise ValueError("sample_ids and feedback arrays must have matching lengths")
        if len(ids) == 0:
            return
        if ids.dtype.kind not in "ui":
            raise TypeError("sample_ids must contain integers")
        if ids.size and (ids.min() < 0 or ids.max() >= self.pool_size):
            raise ValueError("feedback contains a row outside the candidate pool")
        if not np.all(np.isfinite(policy)) or not np.all(np.isfinite(value)):
            raise ValueError("feedback losses must be finite")

        ids = ids.astype(np.uint32, copy=False)
        if not unique_ids:
            order = np.argsort(ids, kind="stable")
            ids = ids[order]
            policy = policy[order]
            value = value[order]
            ids, first = np.unique(ids, return_index=True)
            policy = policy[first]
            value = value[first]
        old_state = self._row_state[ids]
        exposure = (old_state & _STATE_NIBBLE_MASK).astype(np.uint16)
        age = ((old_state >> _AGE_SHIFT) & _STATE_NIBBLE_MASK).astype(np.uint16)
        old_difficulty = (
            ((old_state >> _DIFFICULTY_SHIFT) & _STATE_NIBBLE_MASK).astype(np.float32)
            / 15.0
        )

        # Clip into private work arrays: np.asarray may alias caller-owned
        # arrays (including the trainer's detached feedback buffers).
        policy_difficulty = np.empty_like(policy)
        np.clip(policy, 0.0, _MAX_ERROR_NATS, out=policy_difficulty)
        policy_gap_mean = float(policy_difficulty.mean())
        np.log1p(policy_difficulty, out=policy_difficulty)
        np.divide(policy_difficulty, _ERROR_SCALE, out=policy_difficulty)
        np.sqrt(policy_difficulty, out=policy_difficulty)
        value_difficulty = np.empty_like(value)
        np.clip(value, 0.0, _MAX_ERROR_NATS, out=value_difficulty)
        value_gap_mean = float(value_difficulty.mean())
        np.log1p(value_difficulty, out=value_difficulty)
        np.divide(value_difficulty, _ERROR_SCALE, out=value_difficulty)
        np.sqrt(value_difficulty, out=value_difficulty)
        difficulty = np.clip(
            0.65 * policy_difficulty + 0.35 * value_difficulty, 0.0, 1.0
        )
        prior_measurement = exposure > 0
        old_progress = (old_state >> _PROGRESS_SHIFT).astype(np.float32) / 15.0
        progress_delta = old_difficulty - difficulty - _PROGRESS_NOISE_FLOOR
        observed_progress = np.clip(
            progress_delta / _PROGRESS_SIGNAL_SCALE, 0.0, 1.0
        )
        age_discount = np.exp(-age.astype(np.float32) / 3.0)
        observed_progress *= age_discount
        stale_progress = old_progress * age_discount
        progress = np.where(
            prior_measurement,
            0.5 * stale_progress + 0.5 * observed_progress,
            0.0,
        )
        difficulty_code = np.rint(difficulty * 15.0).astype(np.uint16)
        progress_code = np.rint(np.clip(progress, 0.0, 1.0) * 15.0).astype(np.uint16)
        exposure = np.minimum(exposure + 1, 15)
        self._row_state[ids] = (
            (progress_code << _PROGRESS_SHIFT)
            | (difficulty_code << _DIFFICULTY_SHIFT)
            | exposure
        ).astype(np.uint16)

        newly_seen = int(np.count_nonzero((old_state & _STATE_NIBBLE_MASK) == 0))
        repeated = len(ids) - newly_seen
        if repeated:
            for start in range(0, len(ids), _WEIGHT_CHUNK_ROWS):
                stop = min(start + _WEIGHT_CHUNK_ROWS, len(ids))
                revisits = prior_measurement[start:stop]
                if not np.any(revisits):
                    continue
                revisit_buckets = np.asarray(
                    self.features["bucket"][ids[start:stop][revisits]], dtype=np.int64
                )
                self._phase_progress_sums += np.bincount(
                    revisit_buckets, weights=observed_progress[start:stop][revisits], minlength=3
                )[:3]
                self._phase_progress_counts += np.bincount(revisit_buckets, minlength=3)[:3]
            (
                self._last_observed_progress_mean,
                self._last_observed_progress_top10_mean,
                self._last_observed_progress_positive_fraction,
                self._last_observed_progress_rows,
            ) = _summarize_observed_progress(observed_progress, prior_measurement)
        self._total_exposures += len(ids)
        self._unique_exposures += newly_seen
        self._last_feedback_rows = len(ids)
        self._last_feedback_repeat_rows = int(repeated)
        self._last_priority_mean = float(
            _PRIORITY_LOOKUP[self._row_state[ids]].mean()
        )
        self._last_policy_gap_mean = policy_gap_mean
        self._last_value_gap_mean = value_gap_mean
        self._feedback_seconds = time.perf_counter() - started

    def stats(self):
        """Return numeric diagnostics suitable for epoch logs."""
        result = {
            "pool_size": int(self.pool_size),
            "epoch_size": int(self.epoch_size),
            "epoch": int(self._epoch),
            "pool_coverage": self._unique_exposures / float(self.pool_size),
            "exposures_total": int(self._total_exposures),
            "exposures_per_pool_row": self._total_exposures / float(self.pool_size),
            "feedback_rows": int(self._last_feedback_rows),
            "feedback_repeat_rows": int(self._last_feedback_repeat_rows),
            "observed_progress_mean": self._last_observed_progress_mean,
            "observed_progress_top10_mean": self._last_observed_progress_top10_mean,
            "observed_progress_positive_fraction": self._last_observed_progress_positive_fraction,
            "observed_progress_rows": int(self._last_observed_progress_rows),
            "sampled_unique_games": int(self._sampled_unique_games),
            "sampled_unique_positions": int(self._sampled_unique_positions),
            "pool_soft_target_fraction": float(self._pool_soft_fraction),
            "sampled_soft_target_fraction": float(self._sampled_soft_fraction),
            "sampled_unseen_fraction": float(self._sampled_unseen_fraction),
            "sampled_revisit_fraction": float(self._sampled_revisit_fraction),
            "sampled_replay_eligible_fraction": float(
                self._sampled_replay_eligible_fraction
            ),
            "sampled_mastered_soft_fraction": float(
                self._sampled_mastered_soft_fraction
            ),
            "replay_weight_mix": float(self._replay_weight_mix),
            "priority_mean": float(self._last_priority_mean),
            "policy_excess_loss_mean": float(self._last_policy_gap_mean),
            "value_excess_loss_mean": float(self._last_value_gap_mean),
            "draw_seconds": float(self._draw_seconds),
            "feedback_seconds": float(self._feedback_seconds),
        }
        phase_names = ("opening", "middlegame", "endgame")
        epoch_size = max(1, self.epoch_size)
        for phase_id, phase_name in enumerate(phase_names):
            count = int(self._phase_sample_counts[phase_id])
            progress_count = int(self._phase_progress_counts[phase_id])
            prefix = f"phase_{phase_name}_"
            result[prefix + "share"] = count / float(epoch_size)
            result[prefix + "mean_exposure"] = (
                float(self._phase_exposure_sums[phase_id] / count) if count else None
            )
            result[prefix + "soft_fraction"] = (
                float(self._phase_soft_counts[phase_id] / count)
                if count and self._has_soft_score else None
            )
            result[prefix + "learning_progress"] = (
                float(self._phase_progress_sums[phase_id] / progress_count)
                if progress_count else None
            )
        return result

    def state_dict(self):
        """Return a checkpoint-safe, packed snapshot of all adaptive state."""
        return {
            "version": _STATE_VERSION,
            "dataset_id": self.dataset_id,
            "pool_size": self.pool_size,
            "epoch_size": self.epoch_size,
            "seed": self.seed,
            "epoch": self._epoch,
            "phase": self._phase,
            "total_exposures": self._total_exposures,
            "unique_exposures": self._unique_exposures,
            "row_state_16bit": self._row_state.tobytes(),
        }

    def load_state_dict(self, state):
        version = int(state.get("version", -1))
        if version not in {_LEGACY_STATE_VERSION, _STATE_VERSION}:
            raise ValueError("unsupported adaptive sampler state version")
        if str(state.get("dataset_id", "")) != self.dataset_id:
            raise ValueError(
                "adaptive sampler checkpoint belongs to a different curated dataset"
            )
        if int(state.get("pool_size", -1)) != self.pool_size:
            raise ValueError("adaptive sampler checkpoint pool size does not match")
        if int(state.get("epoch_size", -1)) != self.epoch_size:
            raise ValueError("adaptive sampler checkpoint epoch size does not match")
        if int(state.get("seed", self.seed)) != self.seed:
            raise ValueError("adaptive sampler checkpoint seed does not match")
        packed_state = np.frombuffer(state["row_state_16bit"], dtype=np.uint16)
        if len(packed_state) != self.pool_size:
            raise ValueError("adaptive sampler checkpoint row-state size is invalid")
        self._row_state = packed_state.copy()
        if version == _LEGACY_STATE_VERSION:
            # Version 1 packed a raw positive loss delta into the progress
            # nibble. Convert it to the new deadbanded, half-strength trend
            # estimate without changing exposure, recency, or difficulty.
            legacy_progress = (
                (self._row_state >> _PROGRESS_SHIFT).astype(np.float32) / 15.0
            )
            migrated_progress = 0.5 * np.clip(
                (legacy_progress - _PROGRESS_NOISE_FLOOR)
                / _PROGRESS_SIGNAL_SCALE,
                0.0,
                1.0,
            )
            progress_code = np.rint(migrated_progress * 15.0).astype(np.uint16)
            self._row_state = (
                (self._row_state & 0x0FFF) | (progress_code << _PROGRESS_SHIFT)
            ).astype(np.uint16, copy=False)
        self._total_exposures = int(state.get("total_exposures", 0))
        self._unique_exposures = int(state.get("unique_exposures", 0))
        if not (0 <= self._unique_exposures <= self.pool_size):
            raise ValueError("adaptive sampler checkpoint coverage is invalid")
        if self._total_exposures < self._unique_exposures:
            raise ValueError("adaptive sampler checkpoint exposure total is invalid")
        self._epoch = int(state.get("epoch", -1))
        self._phase = str(state.get("phase", "warmup"))
        if self._phase not in {"warmup", "stable", "decay"}:
            raise ValueError("adaptive sampler checkpoint phase is invalid")
        self._sampled_rows = np.empty(0, dtype=np.uint32)
        self._phase_sample_counts.fill(0)
        self._phase_exposure_sums.fill(0.0)
        self._phase_soft_counts.fill(0)
        self._phase_progress_sums.fill(0.0)
        self._phase_progress_counts.fill(0)

