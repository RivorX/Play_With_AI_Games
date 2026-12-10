"""Bounded-memory, sequential spill files for IL target aggregation.

Each append is partitioned in bounded chunks. Rows stay in their input order
within a partition, and each chunk is written as an independent frame so a
reader can stream a partition without loading it into memory.
"""

from __future__ import annotations

import json
import os
import operator
import re
import struct
import tempfile
from collections import OrderedDict
from pathlib import Path

import numpy as np

if os.name != "nt":
    import resource


POLICY_EVENT = np.dtype([("id", "<u4"), ("move", "<u2"), ("weight", "<f4")])
WDL_EVENT = np.dtype([("id", "<u4"), ("class_id", "u1"), ("weight", "<f4")])

# Capping the local sort bounds index/key/copy temporaries even if a caller
# passes a larger mmap slice. The resulting frame is also small enough to read
# back without competing with the aggregation's memory budget.
_MAX_BLOCK_ROWS = 262_144
_DEFAULT_OPEN_PARTITIONS = 128
_MAX_OPEN_PARTITIONS = 448
_FILE_BUFFER_BYTES = 128 * 1024
_FRAME_HEADER = struct.Struct("<I")
_SAFE_PREFIX = re.compile(r"^[A-Za-z0-9_.-]+$")


def _validate_dtype(dtype: np.dtype) -> np.dtype:
    value = np.dtype(dtype)
    if value.names is None or "id" not in value.names:
        raise TypeError("spill dtype must be structured and contain an 'id' field")
    if value.hasobject:
        raise TypeError("spill dtype cannot contain Python object fields")
    id_dtype = value.fields["id"][0]
    if id_dtype.kind not in "ui" or id_dtype.itemsize not in (4, 8):
        raise TypeError("spill 'id' field must be a 32-bit or 64-bit integer")
    return value


def partition_path(directory: str | os.PathLike[str], prefix: str, partition_id: int) -> Path:
    """Return the stable path used for one spill partition."""
    if not isinstance(prefix, str) or not _SAFE_PREFIX.fullmatch(prefix) or prefix in (".", ".."):
        raise ValueError("prefix must contain only letters, digits, dot, underscore or dash")
    if isinstance(partition_id, bool):
        raise ValueError("partition_id must be a nonnegative integer")
    try:
        partition_id = operator.index(partition_id)
    except TypeError as error:
        raise ValueError("partition_id must be a nonnegative integer") from error
    if partition_id < 0:
        raise ValueError("partition_id must be a nonnegative integer")
    return Path(directory) / f"{prefix}-{partition_id:06d}.bin"


class PartitionWriter:
    """Write structured event rows to bounded, append-only partition files.

    Partition IDs are ``records['id'] // partition_rows``. ``append`` does not
    require sorted input and preserves input order separately for each
    partition. Memory use is bounded by one local block plus one small file
    buffer per currently open partition. Wider caches use smaller buffers to
    hold the same total byte budget. The writer is single-threaded to preserve
    source block ordering.
    """

    def __init__(
        self,
        directory: str | os.PathLike[str],
        prefix: str,
        partition_rows: int,
        dtype: np.dtype,
        *,
        max_open_partitions: int = _DEFAULT_OPEN_PARTITIONS,
    ) -> None:
        if isinstance(partition_rows, bool):
            raise ValueError("partition_rows must be a positive integer")
        try:
            partition_rows = operator.index(partition_rows)
        except TypeError as error:
            raise ValueError("partition_rows must be a positive integer") from error
        if partition_rows <= 0:
            raise ValueError("partition_rows must be a positive integer")
        if not isinstance(prefix, str) or not _SAFE_PREFIX.fullmatch(prefix) or prefix in (".", ".."):
            raise ValueError("prefix must contain only letters, digits, dot, underscore or dash")
        self.directory = Path(directory)
        self.prefix = prefix
        self.partition_rows = partition_rows
        self._partition_shift = (
            partition_rows.bit_length() - 1 if partition_rows & (partition_rows - 1) == 0 else None
        )
        self.dtype = _validate_dtype(dtype)
        id_dtype = self.dtype.fields["id"][0]
        self._key_dtype = np.dtype(
            f"<{id_dtype.kind}{id_dtype.itemsize}"
        )
        self._max_open = min(_MAX_OPEN_PARTITIONS, max(1, operator.index(max_open_partitions)))
        if os.name != "nt":
            soft_limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
            if soft_limit != resource.RLIM_INFINITY:
                # Policy and WDL writers can be open together.
                self._max_open = min(self._max_open, max(1, (soft_limit - 64) // 2))
        self._file_buffer_bytes = min(
            _FILE_BUFFER_BYTES,
            (_DEFAULT_OPEN_PARTITIONS * _FILE_BUFFER_BYTES) // self._max_open,
        )
        self._open: OrderedDict[int, object] = OrderedDict()
        self._partition_counts: dict[int, int] = {}
        self._closed = False
        self.directory.mkdir(parents=True, exist_ok=True)

    @property
    def partition_counts(self) -> dict[int, int]:
        """Return the number of records written to each partition."""
        return dict(self._partition_counts)

    def __enter__(self) -> "PartitionWriter":
        if self._closed:
            raise ValueError("cannot re-enter a closed PartitionWriter")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        if exc_type is None:
            self.close(durable=True)
        else:
            # A failed stage has no completion marker. Flush/close what was
            # written without paying for a durability sync before propagating
            # the original failure.
            try:
                self.close(durable=False)
            except BaseException:
                pass
        return False

    def _path(self, partition_id: int) -> Path:
        return partition_path(self.directory, self.prefix, partition_id)

    def _close_stream(self, stream) -> None:
        try:
            stream.flush()
        finally:
            stream.close()

    def _stream(self, partition_id: int):
        stream = self._open.pop(partition_id, None)
        if stream is not None:
            self._open[partition_id] = stream
            return stream
        if len(self._open) >= self._max_open:
            _, oldest = self._open.popitem(last=False)
            self._close_stream(oldest)
        stream = self._path(partition_id).open("ab", buffering=self._file_buffer_bytes)
        self._open[partition_id] = stream
        return stream

    @staticmethod
    def _write_all(stream, data: memoryview) -> None:
        written = stream.write(data)
        if written != len(data):
            raise OSError(f"short spill write: {written} of {len(data)} bytes")

    def _write_frame(self, partition_id: int, records: np.ndarray) -> None:
        if not len(records):
            return
        stream = self._stream(partition_id)
        self._partition_counts[partition_id] = (
            self._partition_counts.get(partition_id, 0) + len(records)
        )
        self._write_all(stream, memoryview(_FRAME_HEADER.pack(len(records))))
        self._write_all(stream, memoryview(records).cast("B"))

    def append(self, records: np.ndarray) -> int:
        """Partition and append a structured row block; return rows accepted."""
        if self._closed:
            raise ValueError("cannot append to a closed PartitionWriter")
        rows = np.asarray(records)
        if rows.ndim != 1:
            raise ValueError("spill records must be a one-dimensional structured array")
        if rows.dtype != self.dtype:
            raise TypeError(f"spill records have dtype {rows.dtype!r}; expected {self.dtype!r}")
        if not len(rows):
            return 0

        id_dtype = rows.dtype.fields["id"][0]
        if id_dtype.kind == "i" and np.any(rows["id"] < 0):
            raise ValueError("spill record IDs must be nonnegative")

        for offset in range(0, len(rows), _MAX_BLOCK_ROWS):
            block = rows[offset : offset + _MAX_BLOCK_ROWS]
            partition_keys = np.empty(len(block), dtype=self._key_dtype)
            if self.partition_rows > np.iinfo(self._key_dtype).max:
                partition_keys.fill(0)
            elif self._partition_shift is not None:
                shift = np.asarray(self._partition_shift, dtype=self._key_dtype)
                np.right_shift(block["id"], shift, out=partition_keys)
            else:
                divisor = np.asarray(self.partition_rows, dtype=self._key_dtype)
                np.floor_divide(block["id"], divisor, out=partition_keys)
            order = np.argsort(partition_keys, kind="stable")
            sorted_keys = partition_keys[order]
            sorted_records = block[order]
            # One boundary vector per bounded block avoids a Python scan over
            # every event while keeping peak scratch memory independent of the
            # full input size.
            boundaries = np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1
            start = 0
            for boundary in boundaries:
                end = int(boundary)
                self._write_frame(int(sorted_keys[start]), sorted_records[start:end])
                start = end
            self._write_frame(int(sorted_keys[start]), sorted_records[start:])
        return len(rows)

    def close(self, durable: bool = True) -> None:
        """Close spill handles and, by default, sync all touched files to disk.

        Callers should write the stage completion manifest only after this
        method returns successfully. ``durable=False`` is available for
        disposable intermediate files.
        """
        if self._closed:
            return
        self._closed = True
        first_error: BaseException | None = None
        open_ids = set(self._open)
        while self._open:
            _, stream = self._open.popitem(last=False)
            try:
                self._close_stream(stream)
            except BaseException as error:
                if first_error is None:
                    first_error = error

        if durable and first_error is None:
            # Some partitions were evicted from the bounded descriptor cache;
            # fsync those too before a caller publishes its completion marker.
            try:
                touched = self._partition_counts.keys()
                for partition_id in sorted(touched - open_ids):
                    with self._path(partition_id).open("ab", buffering=0) as stream:
                        os.fsync(stream.fileno())
                for partition_id in sorted(touched & open_ids):
                    with self._path(partition_id).open("ab", buffering=0) as stream:
                        os.fsync(stream.fileno())
            except BaseException as error:
                first_error = error
        if first_error is not None:
            raise first_error


def iter_partition(
    directory: str | os.PathLike[str],
    prefix: str,
    partition_id: int,
    dtype: np.dtype,
):
    """Yield framed blocks for a partition, or yield nothing if it is absent.

    Each returned array owns its frame bytes, so it remains valid after the
    generator advances. A truncated/corrupt frame raises ``ValueError`` rather
    than silently dropping observations.
    """
    row_dtype = _validate_dtype(dtype)
    path = partition_path(directory, prefix, partition_id)
    try:
        stream = path.open("rb", buffering=_FILE_BUFFER_BYTES)
    except FileNotFoundError:
        return

    with stream:
        file_size = os.fstat(stream.fileno()).st_size
        while True:
            header = stream.read(_FRAME_HEADER.size)
            if not header:
                return
            if len(header) != _FRAME_HEADER.size:
                raise ValueError(f"truncated spill frame header in {path}")
            (row_count,) = _FRAME_HEADER.unpack(header)
            if row_count == 0 or row_count > _MAX_BLOCK_ROWS:
                raise ValueError(f"invalid spill frame row count {row_count} in {path}")
            byte_count = row_count * row_dtype.itemsize
            if stream.tell() + byte_count > file_size:
                raise ValueError(f"truncated spill frame body in {path}")
            payload = stream.read(byte_count)
            if len(payload) != byte_count:
                raise ValueError(f"truncated spill frame body in {path}")
            yield np.frombuffer(payload, dtype=row_dtype, count=row_count)


def atomic_json(path: str | os.PathLike[str], payload: dict) -> None:
    """Durably replace a JSON manifest using a same-directory temp file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{target.name}.", suffix=".tmp", dir=target.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(payload, stream, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, target)
        # Persist the rename on POSIX filesystems where directory fsync is
        # available. Windows does not permit opening a directory this way.
        if os.name == "posix":
            directory_fd = os.open(target.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    except BaseException:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def read_manifest(path: str | os.PathLike[str]) -> dict | None:
    """Read a JSON manifest; return ``None`` only when it does not exist."""
    try:
        with Path(path).open("r", encoding="utf-8") as stream:
            value = json.load(stream)
    except FileNotFoundError:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"spill manifest must contain a JSON object: {path}")
    return value
