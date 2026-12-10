"""Bounded-memory, partition-local reduction of IL target observations.

Each partition owns a disjoint range of global group IDs. Reducers keep only
that range's accumulators resident and publish compact summary arrays
atomically, so the corpus itself is never materialized by this module.
"""

from __future__ import annotations

import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .aggregation_spill import POLICY_EVENT, WDL_EVENT, iter_partition


WDL_SUMMARY = np.dtype([
    ("counts", "<f4", (3,)),
    ("quality_mass", "<f4"),
    ("observations", "<u4"),
])

_REDUCE_BLOCK_ROWS = 65_536


def policy_summary_dtype(policy_top_k: int) -> np.dtype:
    """Return the compact per-position target summary layout."""
    top_k = int(policy_top_k)
    if top_k <= 0:
        raise ValueError("policy_top_k must be positive")
    return np.dtype([
        ("moves", "<i2", (top_k,)),
        ("tracked", "<f4", (top_k,)),
        ("total", "<f4"),
        ("occurrences", "<u4"),
    ])


@contextmanager
def _atomic_memmap(path, dtype, shape):
    """Yield a temporary .npy memmap and atomically install it on success."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(descriptor)
    mapped = None
    try:
        mapped = np.lib.format.open_memmap(
            temporary_name, mode="w+", dtype=dtype, shape=shape
        )
        yield mapped
        mapped.flush()
        mmap = getattr(mapped, "_mmap", None)
        if mmap is not None:
            mmap.close()
        mapped = None
        with open(temporary_name, "r+b") as output_file:
            os.fsync(output_file.fileno())
        os.replace(temporary_name, destination)
        if os.name != "nt":
            directory_fd = os.open(destination.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    except BaseException:
        if mapped is not None:
            mmap = getattr(mapped, "_mmap", None)
            if mmap is not None and not mmap.closed:
                mmap.close()
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise


def _partition_group_count(partition_id: int, partition_rows: int,
                            group_count: int) -> tuple[int, int]:
    part = int(partition_id)
    rows = int(partition_rows)
    groups = int(group_count)
    if part < 0 or rows <= 0 or groups < 0:
        raise ValueError("partition_id/group_count must be nonnegative and partition_rows positive")
    start = part * rows
    return start, max(0, min(rows, groups - start))


def _local_ids(events, start: int, count: int) -> np.ndarray:
    global_ids = events["id"]
    if len(global_ids) and (
        np.any(global_ids < start) or np.any(global_ids >= start + count)
    ):
        raise ValueError("spill partition contains a group outside its assigned ID range")
    return global_ids.astype(np.int64, copy=False) - start


def reduce_policy(directory, partition_id: int, partition_rows: int,
                  group_count: int, policy_top_k: int, output_path):
    """Aggregate policy observations for one disjoint group-ID partition.

    Peak reducer state is ``(10 * policy_top_k + 12) * local_groups`` bytes,
    plus bounded event-block temporaries and the streamed output mapping.
    """
    start, local_count = _partition_group_count(
        partition_id, partition_rows, group_count
    )
    top_k = int(policy_top_k)
    if top_k <= 0:
        raise ValueError("policy_top_k must be positive")

    # These are the same state dtypes as the original in-memory aggregation:
    # Space-Saving counters/errors are float32, total weight is float64, and
    # counts are uint32. Keeping them per partition bounds resident state.
    moves = np.zeros((local_count, top_k), dtype=np.int16)
    tracked_counts = np.zeros((local_count, top_k), dtype=np.float32)
    replacement_errors = np.zeros((local_count, top_k), dtype=np.float32)
    total_weight = np.zeros(local_count, dtype=np.float64)
    occurrences = np.zeros(local_count, dtype=np.uint32)
    replacements = 0
    replacement_error_weight = 0.0

    for events in iter_partition(directory, "policy", int(partition_id), POLICY_EVENT):
        if not len(events):
            continue
        ids = _local_ids(events, start, local_count)
        weights = events["weight"]
        np.add.at(occurrences, ids, 1)
        np.add.at(total_weight, ids, weights)

        # Match the original per-chunk grouping: pair codes are sorted by
        # (position, move), and float64 bincount sums are rounded to float32
        # before Space-Saving updates.
        action_indices = events["move"]
        pair_codes = ids.astype(np.uint64) * np.uint64(65_536)
        pair_codes += action_indices.astype(np.uint16, copy=False).astype(np.uint64)
        unique_pairs, pair_inverse = np.unique(pair_codes, return_inverse=True)
        pair_weights = np.bincount(
            pair_inverse, weights=weights, minlength=len(unique_pairs)
        ).astype(np.float32)
        pair_ids = (unique_pairs >> np.uint64(16)).astype(np.int64)
        pair_moves = (unique_pairs & np.uint64(0xFFFF)).astype(np.int16) + np.int16(1)

        pair_slots = moves[pair_ids]
        pair_matches = pair_slots == pair_moves[:, None]
        has_slot = np.any(pair_matches, axis=1)
        if np.any(has_slot):
            slot_ids = np.argmax(pair_matches[has_slot], axis=1)
            np.add.at(
                tracked_counts,
                (pair_ids[has_slot], slot_ids),
                pair_weights[has_slot],
            )

        missed_positions = np.flatnonzero(~has_slot)
        missed_ids = pair_ids[missed_positions]
        missed_moves = pair_moves[missed_positions]
        missed_weights = pair_weights[missed_positions]
        if len(missed_positions):
            missed_slots = moves[missed_ids]
            empty_mask = missed_slots == 0
            empty_counts = empty_mask.sum(axis=1)
            group_starts = np.r_[
                0, np.flatnonzero(missed_ids[1:] != missed_ids[:-1]) + 1
            ]
            group_ends = np.r_[group_starts[1:], len(missed_ids)]
            within_group = np.arange(len(missed_ids)) - np.repeat(
                group_starts, group_ends - group_starts
            )
            fill_empty = within_group < empty_counts
            if np.any(fill_empty):
                empty_ranks = np.cumsum(empty_mask[fill_empty], axis=1)
                slot_ids = np.argmax(
                    empty_ranks == (within_group[fill_empty, None] + 1), axis=1
                )
                moves[missed_ids[fill_empty], slot_ids] = missed_moves[fill_empty]
                tracked_counts[missed_ids[fill_empty], slot_ids] = missed_weights[fill_empty]
                replacement_errors[missed_ids[fill_empty], slot_ids] = 0.0
            remaining_positions = np.flatnonzero(~fill_empty)
        else:
            remaining_positions = np.empty(0, dtype=np.int64)

        # The replacement pass is intentionally sequential in sorted pair
        # order, matching the original Space-Saving tie-breaking/update order.
        for pair_id, move, weight in zip(
            missed_ids[remaining_positions],
            missed_moves[remaining_positions],
            missed_weights[remaining_positions],
        ):
            slot_id = int(np.argmin(tracked_counts[pair_id]))
            old_count = float(tracked_counts[pair_id, slot_id])
            moves[pair_id, slot_id] = move
            replacement_errors[pair_id, slot_id] = old_count
            tracked_counts[pair_id, slot_id] = old_count + float(weight)
            replacements += 1
            replacement_error_weight += old_count

    summary_dtype = policy_summary_dtype(top_k)
    max_occurrence = int(occurrences.max()) if local_count else 0
    with _atomic_memmap(output_path, summary_dtype, (local_count,)) as summary:
        for row_start in range(0, local_count, _REDUCE_BLOCK_ROWS):
            row_stop = min(row_start + _REDUCE_BLOCK_ROWS, local_count)
            move_rows = moves[row_start:row_stop]
            encoded_moves = move_rows - np.int16(1)
            encoded_moves[move_rows == 0] = -1
            summary["moves"][row_start:row_stop] = encoded_moves

            tracked = tracked_counts[row_start:row_stop] - replacement_errors[row_start:row_stop]
            np.maximum(tracked, np.float32(0.0), out=tracked)
            summary["tracked"][row_start:row_stop] = tracked
            summary["total"][row_start:row_stop] = total_weight[row_start:row_stop]
            summary["occurrences"][row_start:row_stop] = occurrences[row_start:row_stop]

    return replacements, replacement_error_weight, max_occurrence


def reduce_wdl(directory, partition_id: int, partition_rows: int,
               group_count: int, output_path) -> None:
    """Aggregate WDL observations for one disjoint context-ID partition."""
    start, local_count = _partition_group_count(
        partition_id, partition_rows, group_count
    )
    counts = np.zeros((local_count, 3), dtype=np.float64)
    quality_mass = np.zeros(local_count, dtype=np.float64)
    observations = np.zeros(local_count, dtype=np.uint32)

    for events in iter_partition(directory, "wdl", int(partition_id), WDL_EVENT):
        if not len(events):
            continue
        ids = _local_ids(events, start, local_count)
        classes = events["class_id"]
        if np.any(classes > 2):
            raise ValueError("spill partition contains an invalid WDL class")
        weights = events["weight"]
        np.add.at(counts, (ids, classes), weights)
        np.add.at(quality_mass, ids, weights)
        np.add.at(observations, ids, 1)

    with _atomic_memmap(output_path, WDL_SUMMARY, (local_count,)) as summary:
        for row_start in range(0, local_count, _REDUCE_BLOCK_ROWS):
            row_stop = min(row_start + _REDUCE_BLOCK_ROWS, local_count)
            summary["counts"][row_start:row_stop] = counts[row_start:row_stop]
            summary["quality_mass"][row_start:row_stop] = quality_mass[row_start:row_stop]
            summary["observations"][row_start:row_stop] = observations[row_start:row_stop]
