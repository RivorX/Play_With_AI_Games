"""Bounded-memory restoration of candidate-order IL summaries.

Reducer summaries are grouped by dense policy/WDL IDs. This module transposes
those summaries back to candidate-row order using framed disk partitions. RAM
is bounded by the configured output stripe and one spill frame; no candidate
pool-sized gather or accumulator is materialized.
"""

from __future__ import annotations

import operator
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .aggregation_reduce import WDL_SUMMARY, policy_summary_dtype
from .aggregation_spill import PartitionWriter, iter_partition, partition_path


_CHUNK_ROWS = 262_144
_REQUEST_DTYPE = np.dtype([("id", "<u4"), ("row", "<u4")])


@contextmanager
def _scratch_writer(directory, prefix, partition_rows, dtype, row_count):
    """Use a bounded writer without fsyncing disposable scratch files."""
    writer = PartitionWriter(
        directory, prefix, partition_rows, dtype,
        max_open_partitions=(row_count + partition_rows - 1) // partition_rows,
    )
    try:
        yield writer
    finally:
        writer.close(durable=False)


def _positive_int(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    try:
        result = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be a positive integer") from error
    if result <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _lookup_ids(keys, queries, key_name):
    """Map one bounded candidate block to sorted dense key IDs."""
    if not len(keys):
        if len(queries):
            raise ValueError(f"candidate {key_name} keys are empty")
        return np.empty(0, dtype=np.uint32)
    ids = np.searchsorted(keys, queries)
    in_range = ids < len(keys)
    if not np.all(in_range):
        raise ValueError(f"candidate {key_name} is absent from its key index")
    if np.any(keys[ids] != queries):
        raise ValueError(f"candidate {key_name} is absent from its key index")
    if len(keys) > np.iinfo(np.uint32).max + 1:
        raise ValueError(f"candidate {key_name} key index exceeds uint32 IDs")
    return ids.astype(np.uint32, copy=False)


def _open_summary(path, expected_dtype, expected_rows, kind):
    try:
        summary = np.load(path, mmap_mode="r", allow_pickle=False)
    except FileNotFoundError as error:
        raise FileNotFoundError(f"missing reduced {kind} summary: {path}") from error
    if summary.ndim != 1 or summary.dtype != expected_dtype:
        mmap = getattr(summary, "_mmap", None)
        if mmap is not None:
            mmap.close()
        raise ValueError(f"invalid reduced {kind} summary schema: {path}")
    if len(summary) != expected_rows:
        mmap = getattr(summary, "_mmap", None)
        if mmap is not None:
            mmap.close()
        raise ValueError(
            f"reduced {kind} summary has {len(summary):,} rows; "
            f"expected {expected_rows:,}: {path}"
        )
    return summary


def _summary_output_dtype(name, summary_dtype):
    return np.dtype([("id", "<u4"), (name, summary_dtype)])


def _write_grouped_outputs(
    work_dir,
    request_dir,
    output_dir,
    kind,
    group_count,
    partition_rows,
    output_rows,
    row_count,
    summary_dtype,
    output_dtype,
    output_prefix,
    progress=None,
):
    partition_count = (group_count + partition_rows - 1) // partition_rows
    summary_dir = Path(work_dir) / "summaries"
    request_prefix = f"{kind}-request"
    if progress is not None:
        progress.start(
            f"Transpose candidate {kind} summaries",
            row_count,
            "candidate rows",
        )

    with _scratch_writer(output_dir, output_prefix, output_rows, output_dtype, row_count) as output:
        for partition_id in range(partition_count):
            local_start = partition_id * partition_rows
            local_count = min(partition_rows, group_count - local_start)
            summary_path = summary_dir / f"{kind}-{partition_id:06d}.npy"
            summary = _open_summary(
                summary_path, summary_dtype, local_count, kind
            )
            try:
                for requests in iter_partition(
                    request_dir, request_prefix, partition_id, _REQUEST_DTYPE
                ):
                    global_ids = requests["id"]
                    rows = requests["row"]
                    if len(global_ids) and (
                        np.any(global_ids < local_start)
                        or np.any(global_ids >= local_start + local_count)
                    ):
                        raise ValueError(
                            f"{kind} request escaped its summary partition"
                        )
                    local_ids = global_ids.astype(np.int64, copy=False) - local_start
                    expanded = np.empty(len(requests), dtype=output_dtype)
                    expanded["id"] = rows
                    if "position_id" in output_dtype.names:
                        expanded["position_id"] = global_ids
                    expanded["summary"] = summary[local_ids]
                    output.append(expanded)
                    if progress is not None:
                        progress.advance(len(requests))
            finally:
                mmap = getattr(summary, "_mmap", None)
                if mmap is not None and not mmap.closed:
                    mmap.close()
            partition_path(request_dir, request_prefix, partition_id).unlink(missing_ok=True)

    if progress is not None:
        progress.finish(f"{group_count:,} {kind} groups")


def _read_aligned_outputs(
    row_count,
    output_rows,
    output_dir,
    policy_dtype,
    wdl_dtype,
    policy_output_dtype,
    progress=None,
):
    wdl_output_dtype = _summary_output_dtype("summary", wdl_dtype)
    stripe_count = (row_count + output_rows - 1) // output_rows
    if progress is not None:
        progress.start("Restore candidate order and write targets", row_count, "candidate rows")

    for stripe_id in range(stripe_count):
        stripe_start = stripe_id * output_rows
        stripe_stop = min(row_count, stripe_start + output_rows)
        stripe_size = stripe_stop - stripe_start
        position_ids = np.empty(stripe_size, dtype=np.uint32)
        policy_rows = np.empty(stripe_size, dtype=policy_dtype)
        wdl_rows = np.empty(stripe_size, dtype=wdl_dtype)
        policy_seen = np.zeros(stripe_size, dtype=np.uint8)
        wdl_seen = np.zeros(stripe_size, dtype=np.uint8)
        policy_count = 0
        wdl_count = 0

        for records in iter_partition(
            output_dir, "policy-output", stripe_id, policy_output_dtype
        ):
            row_ids = records["id"]
            if len(row_ids) and (
                np.any(row_ids < stripe_start) or np.any(row_ids >= stripe_stop)
            ):
                raise ValueError("policy output escaped its candidate stripe")
            offsets = row_ids.astype(np.int64, copy=False) - stripe_start
            position_ids[offsets] = records["position_id"]
            policy_rows[offsets] = records["summary"]
            policy_seen[offsets] = 1
            policy_count += len(records)

        for records in iter_partition(
            output_dir, "wdl-output", stripe_id, wdl_output_dtype
        ):
            row_ids = records["id"]
            if len(row_ids) and (
                np.any(row_ids < stripe_start) or np.any(row_ids >= stripe_stop)
            ):
                raise ValueError("WDL output escaped its candidate stripe")
            offsets = row_ids.astype(np.int64, copy=False) - stripe_start
            wdl_rows[offsets] = records["summary"]
            wdl_seen[offsets] = 1
            wdl_count += len(records)

        if policy_count != stripe_size or not np.all(policy_seen):
            raise ValueError(
                f"policy output covers {policy_count:,}/{stripe_size:,} rows "
                f"in candidate stripe {stripe_id}"
            )
        if wdl_count != stripe_size or not np.all(wdl_seen):
            raise ValueError(
                f"WDL output covers {wdl_count:,}/{stripe_size:,} rows "
                f"in candidate stripe {stripe_id}"
            )

        for start in range(stripe_start, stripe_stop, _CHUNK_ROWS):
            stop = min(stripe_stop, start + _CHUNK_ROWS)
            local_start = start - stripe_start
            local_stop = stop - stripe_start
            yield (
                start,
                stop,
                position_ids[local_start:local_stop],
                policy_rows[local_start:local_stop],
                wdl_rows[local_start:local_stop],
            )
            if progress is not None:
                progress.advance(stop - start)

    if progress is not None:
        progress.finish()


@contextmanager
def build_candidate_output(
    work_dir,
    candidate_positions,
    candidate_values,
    position_keys,
    value_keys,
    partition_rows,
    policy_top_k,
    output_rows,
    progress=None,
):
    """Build a disk-backed, candidate-ordered stream of reduced summaries.

    The yielded iterator produces ``(start, stop, position_ids, policy, wdl)``.
    Ranges align to the historical 262,144-row stats/write boundaries, even
    when the larger temporary output stripe uses ``output_rows`` rows.
    """
    partition_rows = _positive_int(partition_rows, "partition_rows")
    output_rows = _positive_int(output_rows, "output_rows")
    policy_top_k = _positive_int(policy_top_k, "policy_top_k")
    if output_rows < _CHUNK_ROWS or output_rows % _CHUNK_ROWS:
        raise ValueError(
            f"output_rows must be a multiple of {_CHUNK_ROWS:,} and at least that large"
        )

    row_count = len(candidate_positions)
    if len(candidate_values) != row_count:
        raise ValueError("candidate policy and WDL key arrays have different lengths")
    if row_count > np.iinfo(np.uint32).max + 1:
        raise ValueError("candidate row count exceeds uint32 row ordinals")
    position_count = len(position_keys)
    value_count = len(value_keys)
    if position_count > np.iinfo(np.uint32).max + 1:
        raise ValueError("policy group count exceeds uint32 IDs")
    if value_count > np.iinfo(np.uint32).max + 1:
        raise ValueError("WDL group count exceeds uint32 IDs")

    root = Path(work_dir)
    root.mkdir(parents=True, exist_ok=True)
    policy_dtype = policy_summary_dtype(policy_top_k)
    policy_output_dtype = np.dtype([
        ("id", "<u4"),
        ("position_id", "<u4"),
        ("summary", policy_dtype),
    ])
    wdl_output_dtype = np.dtype([("id", "<u4"), ("summary", WDL_SUMMARY)])
    if progress is not None:
        stripe_gib = row_count * (policy_output_dtype.itemsize + wdl_output_dtype.itemsize) / 1024**3
        progress.status(f"Candidate-order spill: about {stripe_gib:.1f} GiB of temporary SSD data")

    # A terminated process can leave transpose files behind. This directory
    # belongs to the locked split build, so only discard its own stale output.
    resolved_root = root.resolve()
    for stale in root.glob(".candidate-output-*"):
        if stale.is_dir() and stale.resolve() == resolved_root / stale.name:
            shutil.rmtree(stale)

    with tempfile.TemporaryDirectory(prefix=".candidate-output-", dir=root) as temporary:
        temporary = Path(temporary)
        request_dir = temporary / "requests"
        output_dir = temporary / "output"
        request_dir.mkdir()
        output_dir.mkdir()

        if progress is not None:
            progress.start("Index candidate summary lookups", row_count, "candidate rows")
        with (
            _scratch_writer(
                request_dir, "policy-request", partition_rows, _REQUEST_DTYPE, position_count,
            ) as policy_requests,
            _scratch_writer(
                request_dir, "wdl-request", partition_rows, _REQUEST_DTYPE, value_count,
            ) as wdl_requests,
        ):
            for start in range(0, row_count, _CHUNK_ROWS):
                stop = min(row_count, start + _CHUNK_ROWS)
                policy_ids = _lookup_ids(
                    position_keys, candidate_positions[start:stop], "policy"
                )
                wdl_ids = _lookup_ids(
                    value_keys, candidate_values[start:stop], "WDL"
                )
                rows = np.arange(start, stop, dtype=np.uint32)
                policy_block = np.empty(stop - start, dtype=_REQUEST_DTYPE)
                policy_block["id"] = policy_ids
                policy_block["row"] = rows
                wdl_block = np.empty(stop - start, dtype=_REQUEST_DTYPE)
                wdl_block["id"] = wdl_ids
                wdl_block["row"] = rows
                policy_requests.append(policy_block)
                wdl_requests.append(wdl_block)
                if progress is not None:
                    progress.advance(stop - start)
        if progress is not None:
            progress.finish()

        _write_grouped_outputs(
            root,
            request_dir,
            output_dir,
            "policy",
            position_count,
            partition_rows,
            output_rows,
            row_count,
            policy_dtype,
            policy_output_dtype,
            "policy-output",
            progress,
        )
        _write_grouped_outputs(
            root,
            request_dir,
            output_dir,
            "wdl",
            value_count,
            partition_rows,
            output_rows,
            row_count,
            WDL_SUMMARY,
            wdl_output_dtype,
            "wdl-output",
            progress,
        )

        # Candidate requests are no longer needed. Removing them before stripe
        # restoration lowers peak disk use and avoids rereading the corpus.
        request_dir.rmdir()

        # Main's target writer consumes policy group IDs for sampler features.
        iterator = _read_aligned_outputs(
            row_count,
            output_rows,
            output_dir,
            policy_dtype,
            WDL_SUMMARY,
            policy_output_dtype,
            progress,
        )
        try:
            yield iterator
        finally:
            iterator.close()
