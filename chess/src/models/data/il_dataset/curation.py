"""Versioned, streaming curation for the shared imitation-learning dataset.

The PGN extractor stores every usable mainline observation. This module owns
the later split, overlap removal, candidate selection, deduplication and target
aggregation stages. Build products are immutable and can be reopened by ID.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed, wait
from contextlib import closing, contextmanager, nullcontext
from itertools import islice
from pathlib import Path

import numpy as np
from filelock import FileLock, Timeout

from .progress import BuildProgress
from src.training.il.pool_budget import resolve_pool_budget


_ALGORITHM_VERSION = 2
_RECORD_SIZE = 52
_CHUNK_ROWS = 262_144
_SELECTION_HISTOGRAM_BINS = 32_768
_MAX_SELECTION_THREADS = 8
_CANDIDATE_GAME_CHUNK = 2_048
_CANDIDATE_SPAN_SCAN_THRESHOLD = 4 * 1024**3
_CANDIDATE_INDEX_MMAP_THRESHOLD = 16_000_000
_SOFT_PREPASS_MAX_ROWS = 4_000_000
_DEDUP_DISK_THRESHOLD_ROWS = 8_000_000
_DEDUP_SORT_MAX_ROWS = 2_000_000
_DEDUP_HASH_CHUNK_ROWS = 262_144
_DEDUP_SCATTER_WINDOW_ROWS = 16_777_216
_DEDUP_BUCKET_BUFFER_BYTES = 64 * 1024
_RANK_LEAF_MAX_ROWS = 8_000_000
_HASH_ROW_DTYPE = np.dtype([("hash", "<u8"), ("ordinal", "<u4")])
_WDL_PRIOR_STRENGTH = 1.0
_SPLIT_SEED = 0x563130494C
_UINT64_MASK = (1 << 64) - 1
_BYTE_HASH_TAIL_SALT = np.uint64(4 * 0xE7037ED1A0B428DB & _UINT64_MASK)


def _close_mmaps_in_exception(error):
    visited = set()
    closed_mmaps = set()

    def close_value(value):
        value_id = id(value)
        if value_id in visited:
            return
        visited.add(value_id)
        if isinstance(value, np.ndarray):
            mmap = getattr(value, "_mmap", None)
            if mmap is not None and id(mmap) not in closed_mmaps:
                closed_mmaps.add(id(mmap))
                if not mmap.closed:
                    mmap.close()
            base = getattr(value, "base", None)
            if isinstance(base, np.ndarray):
                close_value(base)
        elif isinstance(value, dict):
            for item in value.values():
                close_value(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                close_value(item)

    traceback = error.__traceback__
    while traceback is not None:
        for value in traceback.tb_frame.f_locals.values():
            close_value(value)
        traceback = traceback.tb_next


@contextmanager
def _close_mmaps_when_build_fails():
    try:
        yield
    except BaseException as error:
        _close_mmaps_in_exception(error)
        raise


def _data_config(config):
    return (config or {}).get("data", {}) or {}


def _curation_config(config):
    data_config = _data_config(config)
    canonical = data_config.get("il_dataset", {}) or {}
    legacy = data_config.get("v10_dataset", {}) or {}
    if not isinstance(canonical, dict) or not isinstance(legacy, dict):
        raise TypeError("data.il_dataset and data.v10_dataset must be mappings")
    settings = {**canonical, **legacy}
    canonical_sampling = canonical.get("sampling", {}) or {}
    legacy_sampling = legacy.get("sampling", {}) or {}
    if not isinstance(canonical_sampling, dict) or not isinstance(legacy_sampling, dict):
        raise TypeError("data.il_dataset.sampling and data.v10_dataset.sampling must be mappings")
    if canonical_sampling or legacy_sampling:
        settings["sampling"] = {**canonical_sampling, **legacy_sampling}
    return settings


def _dataset_root(config):
    value = _curation_config(config).get("path", "data/v10_observations")
    path = Path(value)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path.resolve()


def _jsonable(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _source_fingerprint(shard):
    fingerprint = str(shard.get("fingerprint", "")).strip()
    if fingerprint:
        return fingerprint
    digest = hashlib.sha256()
    for key in ("binary_file", "repetition_file", "games_file"):
        path = shard.get(key)
        if not path:
            continue
        file_path = Path(path)
        digest.update(key.encode("utf8"))
        digest.update(str(file_path.stat().st_size).encode("ascii"))
        with file_path.open("rb") as stream:
            while True:
                block = stream.read(8 * 1024 * 1024)
                if not block:
                    break
                digest.update(block)
    return digest.hexdigest()


def _resolve_shard_paths(shards):
    resolved = []
    for shard in shards:
        item = dict(shard)
        for key in ("binary_file", "repetition_file", "games_file"):
            if item.get(key) is not None:
                item[key] = str(Path(item[key]).resolve())
        item["fingerprint"] = _source_fingerprint(item)
        resolved.append(item)
    return sorted(resolved, key=lambda item: item["fingerprint"])


def _build_identity(shards, settings):
    digest = hashlib.sha256()
    digest.update(f"v10-curation-{_ALGORITHM_VERSION}\n".encode("ascii"))
    digest.update(_jsonable([shard["fingerprint"] for shard in shards]).encode("ascii"))
    # Horizon and mode are planning metadata. The resolved candidate count is
    # the data-affecting input, so equivalent budgets share one immutable build.
    identity_settings = {
        key: value for key, value in settings.items()
        if key not in {"pool_mode", "target_mean_exposure", "planned_total_epochs", "pool_factor"}
    }
    digest.update(_jsonable(identity_settings).encode("ascii"))
    return f"v{_ALGORITHM_VERSION}-{digest.hexdigest()[:24]}"


def _resolve_pool_budget(cur_cfg, total_epochs, common_sampling=None):
    """Resolve V10's local-over-global pool budget without changing its cache ID."""
    common_sampling = common_sampling or {}
    local_sampling = (cur_cfg or {}).get("sampling", {}) or {}
    if not isinstance(common_sampling, dict):
        raise TypeError("data.sampling must be a mapping")
    if not isinstance(local_sampling, dict):
        raise TypeError("data.il_dataset.sampling must be a mapping")
    settings = {
        "epoch_positions": (cur_cfg or {}).get("epoch_positions", 17_000_000),
        "sampling": {**common_sampling, **local_sampling},
    }
    return resolve_pool_budget(settings, total_epochs, legacy_factor=(cur_cfg or {}).get("pool_factor"))


def _available_curation_cpus():
    process_cpu_count = getattr(os, "process_cpu_count", None)
    try:
        available = process_cpu_count() if process_cpu_count is not None else None
    except OSError:
        available = None
    return max(1, int(available or os.cpu_count() or 1))


def _resolve_curation_threads(cur_cfg):
    available_cpus = _available_curation_cpus()
    settings = cur_cfg or {}

    def resolve(key, default):
        value = settings.get(key, default)
        if (key == "workers" and not value) or str(value).strip().lower() == "auto":
            return available_cpus
        try:
            count = int(value)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError(f"data.il_dataset.{key} must be 'auto' or a positive integer") from error
        if count <= 0:
            raise ValueError(f"data.il_dataset.{key} must be 'auto' or a positive integer")
        return count

    return min(available_cpus, resolve("workers", "auto"), resolve("curation_workers", "auto"))


def _resolve_selection_threads(worker_count):
    return min(max(1, int(worker_count)), _MAX_SELECTION_THREADS)


def resolve_curated_pool_plan(config, total_epochs):
    """Resolve nominal curation targets using the exact dataset precedence.

    This is also used by the CLI before preprocessing so its displayed pool
    budget cannot drift from the immutable curation builder. Legacy
    ``data.v10_dataset`` values override ``data.il_dataset`` field by field,
    while local sampling options override shared ``data.sampling`` options.
    Returned counts are targets/caps; available unique observations may cap
    the actual pool below them.
    """
    data_cfg = _data_config(config)
    cur_cfg = _curation_config(config)
    pool_budget = _resolve_pool_budget(
        cur_cfg,
        total_epochs,
        data_cfg.get("sampling", {}),
    )
    try:
        epoch_positions = max(1, int(cur_cfg.get("epoch_positions", 17_000_000)))
        validation_positions = max(
            1,
            int(cur_cfg.get("validation_positions", 200_000)),
        )
        validation_fraction = min(
            0.5,
            max(0.01, float(cur_cfg.get("validation_fraction", 0.05))),
        )
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("Invalid IL dataset epoch or validation target") from error
    return {
        **pool_budget,
        "epoch_positions": epoch_positions,
        "validation_positions": validation_positions,
        "validation_fraction": validation_fraction,
    }


def open_curated_dataset(dataset_id, config):
    """Load a completed immutable curation by ID without inspecting PGNs."""
    if not dataset_id:
        raise ValueError("dataset_id is required to open a curated IL dataset")
    if not re.fullmatch(r"v\d+-[0-9a-f]{24}", str(dataset_id)):
        raise ValueError(f"Invalid curated IL dataset ID: {dataset_id!r}")
    dataset_dir = _dataset_root(config) / str(dataset_id)
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Curated IL dataset manifest is missing: {manifest_path}")
    with manifest_path.open("r", encoding="utf8") as stream:
        manifest = json.load(stream)
    if manifest.get("status") != "complete" or manifest.get("dataset_id") != str(dataset_id):
        raise ValueError(f"Curated IL dataset is incomplete or has a mismatched ID: {manifest_path}")

    def resolve(path):
        result = dataset_dir / path
        if not result.is_file():
            raise FileNotFoundError(f"Curated IL dataset file is missing: {result}")
        return str(result)

    result = dict(manifest)
    result["version_path"] = str(dataset_dir)
    result["binary_file"] = resolve(manifest["binary_file"])
    result["repetition_file"] = resolve(manifest["repetition_file"])
    result["game_lengths"] = resolve(manifest["game_lengths"])
    for split_name in ("train", "val"):
        split = dict(manifest[split_name])
        split["indices"] = resolve(split["indices"])
        split["sampler_features"] = resolve(split["sampler_features"])
        split["targets"] = {key: resolve(path) for key, path in split["targets"].items()}
        result[split_name] = split
    return result


def _splitmix64(values, xor_values=None, salt=0):
    values = np.asarray(values, dtype=np.uint64).copy()
    scratch = np.empty_like(values)
    with np.errstate(over="ignore"):
        if xor_values is not None:
            np.bitwise_xor(values, xor_values, out=values)
        if salt:
            np.bitwise_xor(values, np.uint64(salt), out=values)
        values += np.uint64(0x9E3779B97F4A7C15)
        np.right_shift(values, np.uint64(30), out=scratch)
        np.bitwise_xor(values, scratch, out=values)
        np.multiply(values, np.uint64(0xBF58476D1CE4E5B9), out=values)
        np.right_shift(values, np.uint64(27), out=scratch)
        np.bitwise_xor(values, scratch, out=values)
        np.multiply(values, np.uint64(0x94D049BB133111EB), out=values)
        np.right_shift(values, np.uint64(31), out=scratch)
        np.bitwise_xor(values, scratch, out=values)
    return values


def _hash_piece_words(words):
    value = _splitmix64(words[:, 0], salt=np.uint64(0xA0761D6478BD642F))
    for column in range(1, 4):
        value = _splitmix64(
            value,
            words[:, column],
            np.uint64(column * 0xE7037ED1A0B428DB & _UINT64_MASK),
        )
    return value


def _hash_byte_matrix(data):
    """Hash rows of bytes with a vectorized 64-bit avalanche hash."""
    rows = len(data)
    padded = np.zeros((rows, 40), dtype=np.uint8)
    padded[:, : data.shape[1]] = data
    return _hash_padded_byte_matrix(padded)


def _hash_padded_byte_matrix(padded):
    """Hash already-padded 40-byte rows without making another copy."""
    rows = len(padded)
    words = padded.view("<u8").reshape(rows, 5)
    return _splitmix64(_hash_piece_words(words), words[:, 4], _BYTE_HASH_TAIL_SALT)


def _canonical_current(records, repetitions):
    """Build current input identity in side-to-move POV coordinates."""
    count = len(records)
    canonical = np.zeros((count, 40), dtype=np.uint8)
    if not count:
        return canonical
    canonical[:, :32] = records[:, :32]
    move_indices = np.ndarray(
        shape=(count,), dtype="<u2", buffer=records, offset=42,
        strides=(_RECORD_SIZE,),
    )
    black_to_move = (move_indices & 1) != 0
    if np.any(black_to_move):
        rows = np.flatnonzero(black_to_move)
        canonical[rows, :32] = _BLACK_FRAME_BYTE_LUT[records[rows, 31::-1]]

    rights = records[:, 32]
    black_rights = rights[black_to_move]
    canonical[black_to_move, 32] = ((black_rights & 0x03) << 2) | ((black_rights & 0x0C) >> 2)
    canonical[~black_to_move, 32] = rights[~black_to_move]
    ep = records[:, 33].copy()
    ep[black_to_move & (ep < 64)] ^= 63
    canonical[:, 33] = ep
    halfmove = np.ndarray(
        shape=(count,), dtype="<u2", buffer=records, offset=34,
        strides=(_RECORD_SIZE,),
    )
    canonical[:, 34:36] = np.minimum(halfmove, 150).astype("<u2", copy=False).view(np.uint8).reshape(-1, 2)
    canonical[:, 36] = repetitions
    return canonical


def _game_ids_view(binary_rows):
    return np.ndarray(
        shape=(len(binary_rows),), dtype="<u4", buffer=binary_rows, offset=38,
        strides=(_RECORD_SIZE,),
    )


def _black_frame_byte_lookup():
    piece_colors = np.arange(16, dtype=np.uint8)
    piece_colors[1:7] += 6
    piece_colors[7:] -= 6
    packed = np.arange(256, dtype=np.uint16)
    return ((piece_colors[packed & 0x0F] << 4) | piece_colors[packed >> 4]).astype(np.uint8)


_BLACK_FRAME_BYTE_LUT = _black_frame_byte_lookup()


def _full_input_hashes(binary_rows, repetition_rows, game_ids, indices, history_positions):
    indices = np.asarray(indices, dtype=np.uint64)
    if not len(indices):
        return np.empty(0, dtype=np.uint64)
    current_records = binary_rows[indices]
    current_repetitions = repetition_rows[indices]
    canonical = _canonical_current(current_records, current_repetitions)
    hashes = _hash_padded_byte_matrix(canonical)
    move_indices = np.ndarray(
        shape=(len(current_records),), dtype="<u2", buffer=current_records,
        offset=42, strides=(_RECORD_SIZE,),
    )
    current_turn = (move_indices & 1) != 0
    current_game_ids = game_ids[indices]

    for distance in range(history_positions, 0, -1):
        prior_indices = indices - np.uint64(distance)
        rows = np.flatnonzero(indices >= distance)
        if len(rows):
            same_game = game_ids[prior_indices[rows]] == current_game_ids[rows]
            rows = rows[same_game]
        frame_bytes = np.zeros((len(indices), 40), dtype=np.uint8)
        frame_bytes[:, 32] = 255
        if len(rows):
            prior_pieces = binary_rows[prior_indices[rows], :32]
            black_mask = current_turn[rows]
            if np.any(black_mask):
                source = prior_pieces[black_mask, ::-1]
                prior_pieces[black_mask] = _BLACK_FRAME_BYTE_LUT[source]
            frame_bytes[rows, :32] = prior_pieces
            frame_bytes[rows, 32] = repetition_rows[prior_indices[rows]]
        frame_hashes = _hash_padded_byte_matrix(frame_bytes)
        hashes = _splitmix64(
            hashes,
            frame_hashes,
            np.uint64(distance * 0x9E3779B97F4A7C15 & _UINT64_MASK),
        )
    return hashes


class _PositionBloom:
    def __init__(self, expected_rows, max_bytes=256 * 1024 * 1024, hashes=5):
        byte_count = max(1 * 1024 * 1024, min(max_bytes, max(1, int(expected_rows)) * 4))
        self.bits = byte_count * 8
        self._power_of_two_bits = self.bits > 0 and (self.bits & (self.bits - 1)) == 0
        self._bit_mask = np.uint64(self.bits - 1) if self._power_of_two_bits else None
        self._byte_masks = np.left_shift(np.uint8(1), np.arange(8, dtype=np.uint8))
        self.hashes = int(hashes)
        self.data = np.zeros(byte_count, dtype=np.uint8)

    def _probe_locations(self, first, second, index):
        value = first + np.uint64(index) * second
        if self._power_of_two_bits:
            return value & self._bit_mask
        return value % np.uint64(self.bits)

    def _locations(self, keys, index):
        first = np.asarray(keys, dtype=np.uint64)
        second = _splitmix64(first ^ np.uint64(0xD6E8FEB86659FD93)) | np.uint64(1)
        return self._probe_locations(first, second, index)

    def add(self, keys):
        first = np.asarray(keys, dtype=np.uint64)
        second = _splitmix64(first ^ np.uint64(0xD6E8FEB86659FD93)) | np.uint64(1)
        for index in range(self.hashes):
            locations = self._probe_locations(first, second, index)
            masks = self._byte_masks[(locations & 7).astype(np.uint8)]
            np.bitwise_or.at(self.data, locations >> 3, masks)

    def contains(self, keys):
        keys = np.asarray(keys, dtype=np.uint64)
        second = _splitmix64(keys ^ np.uint64(0xD6E8FEB86659FD93)) | np.uint64(1)
        found = np.ones(len(keys), dtype=bool)
        for index in range(self.hashes):
            locations = self._probe_locations(keys, second, index)
            masks = self._byte_masks[(locations & 7).astype(np.uint8)]
            found &= (self.data[locations >> 3] & masks) != 0
        return found

    def estimated_false_positive_rate(self, inserted_rows):
        fraction = 1.0 - math.exp(-self.hashes * float(inserted_rows) / max(1, self.bits))
        return fraction ** self.hashes


def _atomic_save_npy(path, array):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.save(stream, array, allow_pickle=False)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _merge_shards(shards, stage_dir, progress=None):
    game_tables = [np.load(shard["games_file"], mmap_mode="r", allow_pickle=False) for shard in shards]
    total_games = sum(len(table) for table in game_tables)
    total_rows = 0
    for shard in shards:
        size = Path(shard["binary_file"]).stat().st_size
        if size % _RECORD_SIZE:
            raise ValueError(f"Compact shard has a partial position record: {shard['binary_file']}")
        total_rows += size // _RECORD_SIZE

    binary_path = stage_dir / "observations.bin"
    repetition_path = stage_dir / "repetitions.bin"
    game_lengths = np.lib.format.open_memmap(
        stage_dir / "game_lengths.npy", mode="w+", dtype=np.uint32, shape=(total_games,)
    )
    game_starts = np.lib.format.open_memmap(
        stage_dir / "game_starts.npy", mode="w+", dtype=np.uint64, shape=(total_games,)
    )
    game_keys = np.lib.format.open_memmap(
        stage_dir / "game_keys.npy", mode="w+", dtype=np.uint64, shape=(total_games,)
    )
    game_quality = np.lib.format.open_memmap(
        stage_dir / "game_quality.npy", mode="w+", dtype=np.float32, shape=(total_games,)
    )

    row_offset = 0
    game_offset = 0
    if progress is not None:
        progress.start("Merge extracted PGN shards", total_rows, "positions")
    with binary_path.open("wb") as binary_out, repetition_path.open("wb") as repetition_out:
        for shard, games in zip(shards, game_tables):
            source_size = Path(shard["binary_file"]).stat().st_size
            source_rows = (
                np.memmap(shard["binary_file"], mode="r", dtype=np.uint8).reshape(-1, _RECORD_SIZE)
                if source_size else np.empty((0, _RECORD_SIZE), dtype=np.uint8)
            )
            if shard.get("repetition_file") and Path(shard["repetition_file"]).is_file() and len(source_rows):
                source_repetitions = np.memmap(shard["repetition_file"], mode="r", dtype=np.uint8)
                if len(source_repetitions) != len(source_rows):
                    raise ValueError(f"Repetition sidecar is misaligned: {shard['repetition_file']}")
            else:
                source_repetitions = None
            lengths = np.asarray(games["stop"] - games["start"], dtype=np.uint64)
            if len(games) and (int(games[0]["start"]) != 0 or int(games[-1]["stop"]) != len(source_rows)):
                raise ValueError(f"Game ranges do not span compact shard: {shard['games_file']}")
            if len(games) > 1 and np.any(games[1:]["start"] != games[:-1]["stop"]):
                raise ValueError(f"Game ranges have gaps or overlaps: {shard['games_file']}")
            game_lengths[game_offset : game_offset + len(games)] = lengths.astype(np.uint32)
            game_starts[game_offset : game_offset + len(games)] = games["start"] + row_offset
            game_keys[game_offset : game_offset + len(games)] = games["key"]
            game_quality[game_offset : game_offset + len(games)] = np.clip(games["quality"], 0.0, 1.0)
            for start in range(0, len(source_rows), _CHUNK_ROWS):
                stop = min(start + _CHUNK_ROWS, len(source_rows))
                chunk = np.array(source_rows[start:stop], copy=True)
                # The output chunk is already a private writable copy. View its
                # unaligned little-endian game-ID field directly to avoid an
                # extra 4-byte-per-row copy and the matching writeback pass.
                ids = np.ndarray(
                    shape=(len(chunk),), dtype="<u4", buffer=chunk,
                    offset=38, strides=(_RECORD_SIZE,),
                )
                if len(games) and np.any(ids >= len(games)):
                    raise ValueError(f"Compact shard contains an invalid local game ID: {shard['binary_file']}")
                if not len(games) and len(source_rows):
                    raise ValueError(f"Compact shard has position rows but no game metadata: {shard['binary_file']}")
                ids += np.uint32(game_offset)
                # ``chunk`` is already the writable copy needed to remap the
                # game ID column. Passing its buffer directly avoids a second
                # full-chunk allocation from ``tobytes()`` on large shards.
                binary_out.write(memoryview(chunk).cast("B"))
                if source_repetitions is None:
                    repetition_out.write(bytes([255]) * len(chunk))
                else:
                    repetition_out.write(memoryview(source_repetitions[start:stop]))
                if progress is not None:
                    progress.advance(len(chunk))
                del ids
            row_offset += len(source_rows)
            game_offset += len(games)
            del source_rows, source_repetitions

    for array in (game_lengths, game_starts, game_keys, game_quality):
        array.flush()
        mmap = getattr(array, "_mmap", None)
        if mmap is not None:
            mmap.close()
    del array
    del game_lengths, game_starts, game_keys, game_quality
    for table in game_tables:
        mmap = getattr(table, "_mmap", None)
        if mmap is not None:
            mmap.close()
    if progress is not None:
        progress.finish(f"{total_games:,} games")
    return total_rows, total_games


def _game_split_flags(game_keys, validation_fraction):
    mixed = _splitmix64(np.asarray(game_keys, dtype=np.uint64) ^ np.uint64(_SPLIT_SEED))
    threshold = int(float(validation_fraction) * (1 << 64))
    return mixed < np.uint64(threshold)


def _selection_score_chunk(binary_rows, game_ids, game_lengths, game_quality,
                           split_games, included_games, start, stop,
                           split_name, round_index, median_length, game_starts=None):
    if game_starts is None:
        row_ids = np.arange(start, stop, dtype=np.uint64)
        chunk_game_ids = game_ids[start:stop]
        split_mask = split_games[chunk_game_ids] & included_games[chunk_game_ids]
        if not np.any(split_mask):
            return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.float64)
        row_ids = row_ids[split_mask]
        selected_games = chunk_game_ids[split_mask]
    else:
        # Game spans are compact metadata and avoid faulting in every 52-byte
        # record just to read its strided game ID. Build only this split's row
        # IDs, so validation ranking doesn't score the much larger train split.
        first_game = int(np.searchsorted(game_starts, start, side="right") - 1)
        last_game = int(np.searchsorted(game_starts, stop - 1, side="right") - 1)
        chunk_games = np.arange(first_game, last_game + 1, dtype=np.intp)
        game_row_starts = np.asarray(game_starts[chunk_games], dtype=np.uint64)
        game_row_stops = game_row_starts + np.asarray(game_lengths[chunk_games], dtype=np.uint64)
        clipped_starts = np.maximum(game_row_starts, np.uint64(start))
        clipped_stops = np.minimum(game_row_stops, np.uint64(stop))
        selected = (
            (clipped_stops > clipped_starts)
            & split_games[chunk_games]
            & included_games[chunk_games]
        )
        if not np.any(selected):
            return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.float64)
        selected_game_ids = chunk_games[selected]
        selected_lengths = (clipped_stops[selected] - clipped_starts[selected]).astype(
            np.intp, copy=False
        )
        row_bases = np.repeat(
            clipped_starts[selected]
            - (
                np.cumsum(selected_lengths, dtype=np.uint64)
                - selected_lengths.astype(np.uint64, copy=False)
            ),
            selected_lengths,
        )
        row_ids = row_bases + np.arange(int(np.sum(selected_lengths)), dtype=np.uint64)
        row_lengths = np.repeat(
            np.asarray(game_lengths[selected_game_ids], dtype=np.float32), selected_lengths
        )
        row_quality = np.maximum(
            0.20,
            np.repeat(
                np.asarray(game_quality, dtype=np.float32)[selected_game_ids],
                selected_lengths,
            ),
        )
    split_seed = 0xA5A5A5A5 if split_name == "train" else 0x5A5A5A5A
    random_values = _splitmix64(
        row_ids ^ np.uint64(_SPLIT_SEED ^ split_seed ^ (round_index * 0x9E3779B9))
    )
    uniform = (random_values.astype(np.float64) + 1.0) / (float(1 << 64) + 1.0)
    if game_starts is None:
        row_lengths = np.asarray(game_lengths)[selected_games].astype(np.float32, copy=False)
        row_quality = np.maximum(0.20, np.asarray(game_quality, dtype=np.float32)[selected_games])
    scales = np.sqrt(np.maximum(1.0, row_lengths / median_length)) / row_quality
    scores = -np.log(uniform) * scales
    return row_ids.astype(np.uint32, copy=False), scores


def _ordered_candidate_chunks(function, starts, worker_count, thread_name):
    """Keep a bounded window of in-flight chunks and yield in source order."""
    starts = iter(starts)
    if worker_count <= 1:
        yield from map(function, starts)
        return

    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix=thread_name) as executor:
        pending = deque()
        try:
            for start in islice(starts, worker_count):
                pending.append(executor.submit(function, start))
            for start in starts:
                result = pending.popleft().result()
                pending.append(executor.submit(function, start))
                yield result
            while pending:
                yield pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()


def _iter_selection_score_chunks(binary_rows, game_ids, game_lengths, game_quality,
                                 split_games, included_games, split_name, round_index,
                                 median_length, worker_count, game_starts=None):
    """Score bounded row batches concurrently while keeping reductions in order."""
    total_rows = len(binary_rows)

    def score_range(start):
        stop = min(total_rows, start + _CHUNK_ROWS)
        rows, scores = _selection_score_chunk(
            binary_rows,
            game_ids,
            game_lengths,
            game_quality,
            split_games,
            included_games,
            start,
            stop,
            split_name,
            round_index,
            median_length,
            game_starts,
        )
        return start, stop, rows, scores

    yield from _ordered_candidate_chunks(
        score_range, range(0, total_rows, _CHUNK_ROWS), worker_count, "il-select",
    )


def _selection_scores_for_indices(binary_rows, candidate_indices, game_lengths, game_quality,
                                   split_name, round_index, median_length=None):
    """Recompute the original weighted-race priorities after deduplication."""
    row_ids = np.asarray(candidate_indices)
    if not len(row_ids):
        return np.empty(0, dtype=np.float64)
    if median_length is None:
        median_length = max(1.0, float(np.median(game_lengths)) if len(game_lengths) else 1.0)
    split_seed = 0xA5A5A5A5 if split_name == "train" else 0x5A5A5A5A
    seed = np.uint64(_SPLIT_SEED ^ split_seed ^ (round_index * 0x9E3779B9))
    game_ids_all = _game_ids_view(binary_rows)
    priorities = np.empty(len(row_ids), dtype=np.float64)
    for start in range(0, len(row_ids), _CHUNK_ROWS):
        stop = min(start + _CHUNK_ROWS, len(row_ids))
        rows = row_ids[start:stop].astype(np.uint64, copy=False)
        game_ids = game_ids_all[rows]
        random_values = _splitmix64(rows ^ seed)
        uniform = (random_values.astype(np.float64) + 1.0) / (float(1 << 64) + 1.0)
        lengths = np.asarray(game_lengths)[game_ids].astype(np.float32, copy=False)
        quality = np.maximum(0.20, np.asarray(game_quality, dtype=np.float32)[game_ids])
        scales = np.sqrt(np.maximum(1.0, lengths / median_length)) / quality
        priorities[start:stop] = -np.log(uniform) * scales
    return priorities


def _score_bins(scores, log_score_max):
    normalized = np.log1p(scores) / log_score_max
    return np.minimum(
        _SELECTION_HISTOGRAM_BINS - 1,
        (normalized * _SELECTION_HISTOGRAM_BINS).astype(np.int32),
    )


def _candidate_index_buffer(count, scratch_dir=None, *, label="candidate-indices"):
    """Allocate large row-index buffers on disk so selection stays RAM-bounded."""
    count = int(count)
    if scratch_dir is None or count < _CANDIDATE_INDEX_MMAP_THRESHOLD:
        return np.empty(count, dtype=np.uint32)
    scratch_dir = Path(scratch_dir)
    scratch_dir.mkdir(parents=True, exist_ok=True)
    fd, path = tempfile.mkstemp(prefix=f".{label}-", suffix=".bin", dir=scratch_dir)
    os.close(fd)
    try:
        return np.memmap(path, dtype=np.uint32, mode="w+", shape=(count,))
    except BaseException:
        Path(path).unlink(missing_ok=True)
        raise


def _close_candidate_index_buffer(array):
    """Close and unlink a temporary mapped row-index buffer if it has one."""
    if array is None:
        return
    mmap = getattr(array, "_mmap", None)
    path = getattr(array, "filename", None)
    if mmap is not None:
        if not mmap.closed:
            mmap.close()
        if path:
            Path(path).unlink(missing_ok=True)


def _remove_candidate_index_buffers(scratch_dir):
    """Remove only disposable buffers created by the candidate selector."""
    if scratch_dir is None:
        return
    scratch = Path(scratch_dir).resolve()
    for path in scratch.glob(".*-raw-*.bin"):
        if not path.is_symlink() and path.resolve().parent == scratch:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                # The failing selection's traceback can temporarily retain a
                # mapped view on Windows. The next candidate restart retries it.
                pass
    for path in scratch.glob(".*-pool-*.bin"):
        if not path.is_symlink() and path.resolve().parent == scratch:
            try:
                path.unlink(missing_ok=True)
            except OSError:
                pass


def _close_candidate_index_buffers_in_exception(error, scratch_dir):
    """Close selector-owned maps retained by an exception traceback on Windows."""
    if scratch_dir is None:
        return
    scratch = Path(scratch_dir).resolve()
    visited = set()

    def close_value(value):
        if id(value) in visited:
            return
        visited.add(id(value))
        if isinstance(value, np.ndarray):
            path = getattr(value, "filename", None)
            if path:
                path = Path(path)
                if (
                    path.parent.resolve() == scratch
                    and path.name.startswith((".train-raw-", ".val-raw-", ".train-pool-", ".val-pool-"))
                ):
                    _close_candidate_index_buffer(value)
                    return
            base = getattr(value, "base", None)
            if isinstance(base, np.ndarray):
                close_value(base)
        elif isinstance(value, dict):
            for item in value.values():
                close_value(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                close_value(item)

    traceback = error.__traceback__
    while traceback is not None:
        for value in traceback.tb_frame.f_locals.values():
            close_value(value)
        traceback = traceback.tb_next
def _eligible_row_indices_from_game_spans(game_starts, game_lengths, eligible_games,
                                          expected_rows, progress=None, split_name="train",
                                          output=None):
    """Materialize eligible row IDs from contiguous game ranges without scanning records."""
    row_indices = output if output is not None else np.empty(int(expected_rows), dtype=np.uint32)
    written = 0
    if progress is not None:
        progress.start(
            f"Collect {split_name} candidate positions from game spans",
            expected_rows,
            "candidate positions",
        )
    for game_offset in range(0, len(game_lengths), _CANDIDATE_GAME_CHUNK):
        game_stop = min(game_offset + _CANDIDATE_GAME_CHUNK, len(game_lengths))
        local_eligible = np.flatnonzero(eligible_games[game_offset:game_stop])
        if not len(local_eligible):
            continue
        game_ids = game_offset + local_eligible
        lengths = np.asarray(game_lengths[game_ids], dtype=np.uint64)
        row_starts = np.asarray(game_starts[game_ids], dtype=np.uint64)
        chunk_rows = int(np.sum(lengths, dtype=np.uint64))
        compact_offsets = np.cumsum(lengths, dtype=np.uint64) - lengths
        row_ids = np.repeat(
            (row_starts - compact_offsets).astype(np.uint32),
            lengths.astype(np.intp, copy=False),
        )
        row_ids += np.arange(chunk_rows, dtype=np.uint32)
        next_written = written + chunk_rows
        if next_written > len(row_indices):
            raise RuntimeError("eligible game spans exceed the expected candidate row count")
        row_indices[written:next_written] = row_ids
        written = next_written
        if progress is not None:
            progress.advance(chunk_rows)
    if written != len(row_indices):
        raise RuntimeError(
            f"eligible game spans produced {written:,} rows, expected {len(row_indices):,}"
        )
    if progress is not None:
        progress.finish(f"{split_name} split positions collected")
    return row_indices


def _select_raw_candidates(binary_rows, game_lengths, game_quality, validation_games, included_games, split_name,
                           target_count, oversample, round_index=0, progress=None,
                           worker_count=1, *, game_starts, scratch_dir=None):
    if target_count <= 0:
        return np.empty(0, dtype=np.uint32)
    total_rows = len(binary_rows)
    split_games = validation_games if split_name == "val" else ~validation_games
    split_rows = int(np.sum(np.asarray(game_lengths, dtype=np.uint64)[split_games & included_games]))
    capacity = min(split_rows, max(target_count, int(math.ceil(target_count * oversample))))
    # When the pool is smaller than the requested oversample, every eligible
    # row survives this stage. Avoid two full scoring passes and a histogram;
    # downstream deduplication computes priorities if it needs to trim rows.
    if capacity == split_rows:
        eligible_games = split_games & included_games
        # A large cold record mmap would fault in the full 52-byte rows just
        # to read one strided game-ID column. Use compact game metadata there;
        # for small/in-memory builds, the vectorized row scan benchmarks faster.
        if int(binary_rows.nbytes) >= _CANDIDATE_SPAN_SCAN_THRESHOLD:
            return _eligible_row_indices_from_game_spans(
                game_starts,
                game_lengths,
                eligible_games,
                split_rows,
                progress=progress,
                split_name=split_name,
                output=_candidate_index_buffer(split_rows, scratch_dir, label=f"{split_name}-raw"),
            )
        all_game_ids = _game_ids_view(binary_rows)
        eligible_rows = _candidate_index_buffer(split_rows, scratch_dir, label=f"{split_name}-raw")
        written = 0
        if progress is not None:
            progress.start(f"Collect {split_name} candidate positions", total_rows, "positions scanned")
        for start in range(0, total_rows, _CHUNK_ROWS):
            stop = min(total_rows, start + _CHUNK_ROWS)
            game_ids = all_game_ids[start:stop]
            keep = split_games[game_ids] & included_games[game_ids]
            if np.any(keep):
                row_ids = np.arange(start, stop, dtype=np.uint32)
                kept_rows = row_ids[keep]
                next_written = written + len(kept_rows)
                if next_written > len(eligible_rows):
                    raise RuntimeError("candidate row scan exceeded the expected split count")
                eligible_rows[written:next_written] = kept_rows
                written = next_written
            if progress is not None:
                progress.advance(stop - start)
        if written == 0:
            if progress is not None:
                progress.finish("no eligible positions")
            if split_rows:
                raise RuntimeError("candidate row scan found no positions in a non-empty split")
            return eligible_rows
        if written != len(eligible_rows):
            raise RuntimeError(
                f"candidate row scan produced {written:,} positions, expected {len(eligible_rows):,}"
            )
        if progress is not None:
            progress.finish(f"{split_name} split positions collected")
        return eligible_rows
    scoring_game_starts = (
        game_starts
        if int(binary_rows.nbytes) >= _CANDIDATE_SPAN_SCAN_THRESHOLD
        else None
    )
    all_game_ids = None if scoring_game_starts is not None else _game_ids_view(binary_rows)
    selection_workers = _resolve_selection_threads(worker_count)
    median_length = max(1.0, float(np.median(game_lengths)) if len(game_lengths) else 1.0)
    max_length = max(1.0, float(np.max(game_lengths)) if len(game_lengths) else 1.0)
    max_scale = math.sqrt(max_length / median_length) / 0.20
    max_exponential = math.log(float(1 << 64) + 1.0)
    log_score_max = math.log1p(max_scale * max_exponential) * (1.0 + 1.0e-12)
    histogram = np.zeros(_SELECTION_HISTOGRAM_BINS, dtype=np.uint64)

    if progress is not None:
        progress.start(
            f"Rank {split_name} candidates ({selection_workers} CPU threads)",
            total_rows,
            "positions scanned",
        )
    with closing(_iter_selection_score_chunks(
        binary_rows,
        all_game_ids,
        game_lengths,
        game_quality,
        split_games,
        included_games,
        split_name,
        round_index,
        median_length,
        selection_workers,
        scoring_game_starts,
    )) as score_chunks:
        for start, stop, _, scores in score_chunks:
            if len(scores):
                histogram += np.bincount(
                    _score_bins(scores, log_score_max),
                    minlength=_SELECTION_HISTOGRAM_BINS,
                ).astype(np.uint64, copy=False)
            if progress is not None:
                progress.advance(stop - start)
    if progress is not None:
        progress.finish("first scoring pass")

    cumulative = np.cumsum(histogram, dtype=np.uint64)
    cutoff_bin = int(np.searchsorted(cumulative, np.uint64(capacity), side="left"))
    lower_count = int(cumulative[cutoff_bin - 1]) if cutoff_bin else 0
    boundary_count = int(histogram[cutoff_bin])
    boundary_take = capacity - lower_count
    selected = _candidate_index_buffer(capacity, scratch_dir, label=f"{split_name}-raw")
    boundary_indices = np.empty(boundary_count, dtype=np.uint32)
    boundary_scores = np.empty(boundary_count, dtype=np.float64)
    lower_offset = 0
    boundary_offset = 0

    if progress is not None:
        progress.start(
            f"Select {split_name} candidate cutoff ({selection_workers} CPU threads)",
            total_rows,
            "positions scanned",
        )
    with closing(_iter_selection_score_chunks(
        binary_rows,
        all_game_ids,
        game_lengths,
        game_quality,
        split_games,
        included_games,
        split_name,
        round_index,
        median_length,
        selection_workers,
        scoring_game_starts,
    )) as score_chunks:
        for start, stop, row_ids, scores in score_chunks:
            if len(scores):
                bins = _score_bins(scores, log_score_max)
                lower_rows = row_ids[bins < cutoff_bin]
                next_lower = lower_offset + len(lower_rows)
                selected[lower_offset:next_lower] = lower_rows
                lower_offset = next_lower
                equal = bins == cutoff_bin
                boundary_rows = row_ids[equal]
                boundary_values = scores[equal]
                boundary_indices[boundary_offset:boundary_offset + len(boundary_rows)] = boundary_rows
                boundary_scores[boundary_offset : boundary_offset + len(boundary_values)] = boundary_values
                boundary_offset += len(boundary_values)
            if progress is not None:
                progress.advance(stop - start)

    if lower_offset != lower_count or boundary_offset != boundary_count:
        raise RuntimeError("candidate score histogram changed between deterministic passes")
    if progress is not None:
        progress.finish("score boundary gathered")
    boundary_choice = np.argpartition(boundary_scores, boundary_take - 1)[:boundary_take]
    boundary_rows = np.sort(boundary_indices[boundary_choice])
    # The lower-bin rows already follow source order. Merge only the smaller
    # cutoff selection into that sorted prefix, moving lower rows backwards in
    # bounded chunks. This avoids both a third score scan and sorting the full
    # candidate pool while keeping the original argpartition tie choice.
    boundary_positions = (
        np.searchsorted(selected[:lower_count], boundary_rows, side="left")
        + np.arange(boundary_take, dtype=np.int64)
    )
    for stop in range(capacity, 0, -_CHUNK_ROWS):
        start = max(0, stop - _CHUNK_ROWS)
        first = int(np.searchsorted(boundary_positions, start, side="left"))
        end = int(np.searchsorted(boundary_positions, stop, side="left"))
        if end == 0:
            break
        block_size = stop - start
        boundary_count_in_block = end - first
        lower_count_in_block = block_size - boundary_count_in_block
        lower_start = start - first
        lower_rows = selected[lower_start:lower_start + lower_count_in_block].copy()
        block = np.empty(block_size, dtype=np.uint32)
        is_boundary = np.zeros(block_size, dtype=np.bool_)
        boundary_offsets = boundary_positions[first:end] - start
        is_boundary[boundary_offsets] = True
        block[is_boundary] = boundary_rows[first:end]
        block[~is_boundary] = lower_rows
        selected[start:stop] = block
    if progress is not None:
        progress.finish(f"{len(selected):,} raw candidates")
    return selected


_CANDIDATE_HASH_MAX_WORKERS = 8
_CANDIDATE_HASH_MAX_INFLIGHT_CHUNKS = 16


def _candidate_hash_worker_count(total_rows, worker_count):
    return min(
        _CANDIDATE_HASH_MAX_WORKERS,
        max(1, int(worker_count)),
        max(1, math.ceil(total_rows / _CHUNK_ROWS)),
    )


def _iter_candidate_hash_chunks(binary_rows, repetition_rows, game_ids,
                                candidate_indices, history_positions, worker_count):
    from concurrent.futures import FIRST_COMPLETED, wait

    total = len(candidate_indices)
    workers = _candidate_hash_worker_count(total, worker_count)

    def hash_range(start):
        stop = min(total, start + _CHUNK_ROWS)
        hashes = _full_input_hashes(
            binary_rows,
            repetition_rows,
            game_ids,
            candidate_indices[start:stop],
            history_positions,
        )
        return start, stop, hashes

    if workers <= 1:
        for start in range(0, total, _CHUNK_ROWS):
            yield hash_range(start)
        return

    # Keep a rolling task window so a slow chunk does not leave workers idle at
    # a batch boundary. Completed chunks remain bounded and are yielded in
    # source order for deterministic output.
    executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="il-hash")
    pending = {}
    completed = {}
    next_submit = 0
    next_yield = 0
    try:
        while next_yield < total:
            window_stop = min(
                total,
                next_yield + _CANDIDATE_HASH_MAX_INFLIGHT_CHUNKS * _CHUNK_ROWS,
            )
            while next_submit < window_stop:
                future = executor.submit(hash_range, next_submit)
                pending[future] = next_submit
                next_submit = min(total, next_submit + _CHUNK_ROWS)

            if next_yield in completed:
                stop, hashes = completed.pop(next_yield)
                yield next_yield, stop, hashes
                next_yield = stop
                continue

            finished, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in finished:
                start = pending.pop(future)
                _, stop, hashes = future.result()
                completed[start] = (stop, hashes)
    finally:
        for future in pending:
            future.cancel()
        executor.shutdown(wait=True, cancel_futures=True)


def _candidate_keys(binary_rows, repetition_rows, candidate_indices, history_positions,
                    progress=None, label="Hash candidate inputs", worker_count=1,
                    output_path=None):
    result = (
        np.memmap(output_path, dtype=np.uint64, mode="w+", shape=(len(candidate_indices),))
        if output_path is not None
        else np.empty(len(candidate_indices), dtype=np.uint64)
    )
    all_game_ids = _game_ids_view(binary_rows)
    hash_workers = _candidate_hash_worker_count(len(candidate_indices), worker_count)
    if progress is not None:
        progress.start(f"{label} ({hash_workers} CPU threads)", len(candidate_indices), "candidate histories")
    try:
        with closing(_iter_candidate_hash_chunks(
            binary_rows,
            repetition_rows,
            all_game_ids,
            candidate_indices,
            history_positions,
            worker_count,
        )) as hash_chunks:
            for start, stop, hashes in hash_chunks:
                result[start:stop] = hashes
                if progress is not None:
                    progress.advance(stop - start)
    except BaseException:
        _close_memmap(result)
        raise
    if progress is not None:
        progress.finish()
    return result


def _close_memmap(array):
    mmap = getattr(array, "_mmap", None)
    if mmap is not None and not mmap.closed:
        mmap.close()


def _partition_hash_rows(count, get_hashes, get_ordinals, output_path, byte_shift,
                         progress=None, worker_count=1, input_path=None):
    """Stable counting-scatter by one hash byte into a file-backed record array."""
    ranges = [
        (start, min(start + _DEDUP_HASH_CHUNK_ROWS, count))
        for start in range(0, count, _DEDUP_HASH_CHUNK_ROWS)
    ]
    workers = min(max(1, int(worker_count)), len(ranges))
    chunk_prefix_counts = np.zeros((len(ranges), 256), dtype=np.uint64)

    def count_chunk(bounds):
        start, stop = bounds
        hashes = get_hashes(start, stop)
        prefix = ((hashes >> np.uint64(byte_shift)) & np.uint64(0xFF)).astype(np.uint8)
        return np.bincount(prefix, minlength=256)

    if progress is not None:
        progress.start("Count candidate hash buckets", count, "hashes")
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="il-hash-count") as executor:
            futures = {
                executor.submit(count_chunk, bounds): (index, bounds[1] - bounds[0])
                for index, bounds in enumerate(ranges)
            }
            try:
                for future in as_completed(futures):
                    index, row_count = futures[future]
                    chunk_prefix_counts[index] = future.result()
                    if progress is not None:
                        progress.advance(row_count)
            except BaseException:
                for future in futures:
                    future.cancel()
                raise
    else:
        for index, bounds in enumerate(ranges):
            chunk_prefix_counts[index] = count_chunk(bounds)
            if progress is not None:
                progress.advance(bounds[1] - bounds[0])
    if progress is not None:
        progress.finish()

    if len(chunk_prefix_counts):
        np.cumsum(chunk_prefix_counts, axis=0, dtype=np.uint64, out=chunk_prefix_counts)
        counts = chunk_prefix_counts[-1].copy()
    else:
        counts = np.zeros(256, dtype=np.uint64)
    offsets = np.cumsum(counts, dtype=np.uint64) - counts
    with open(output_path, "wb") as output_file:
        output_file.truncate(count * _HASH_ROW_DTYPE.itemsize)

    def scatter_chunk(index, output, input_window=None, window_start=0):
        start, stop = ranges[index]
        hashes = (
            input_window[start - window_start:stop - window_start]
            if input_window is not None else get_hashes(start, stop)
        )
        ordinals = get_ordinals(start, stop)
        prefix = ((hashes >> np.uint64(byte_shift)) & np.uint64(0xFF)).astype(np.uint8)
        order = np.argsort(prefix, kind="stable")
        sorted_prefix = prefix[order]
        sorted_records = np.empty(len(order), dtype=_HASH_ROW_DTYPE)
        sorted_records["hash"] = hashes[order]
        sorted_records["ordinal"] = ordinals[order]
        group_starts = np.r_[
            0,
            np.flatnonzero(sorted_prefix[1:] != sorted_prefix[:-1]) + 1,
        ]
        group_stops = np.r_[group_starts[1:], len(order)]
        chunk_offsets = offsets.copy()
        if index:
            chunk_offsets += chunk_prefix_counts[index - 1]
        for group_start, group_stop in zip(group_starts, group_stops):
            key = int(sorted_prefix[group_start])
            write_start = int(chunk_offsets[key])
            write_stop = write_start + int(group_stop - group_start)
            output[write_start:write_stop] = sorted_records[group_start:group_stop]
            chunk_offsets[key] = write_stop
        if not np.array_equal(chunk_offsets, offsets + chunk_prefix_counts[index]):
            raise RuntimeError("candidate hash scatter wrote an incorrect chunk partition")
        return stop - start

    if progress is not None:
        progress.start("Scatter candidate hashes into buckets", count, "hashes")
    window_chunks = max(1, _DEDUP_SCATTER_WINDOW_ROWS // _DEDUP_HASH_CHUNK_ROWS)
    scatter_pool = (
        ThreadPoolExecutor(max_workers=workers, thread_name_prefix="il-hash-scatter")
        if workers > 1 else None
    )
    try:
        for window_start in range(0, len(ranges), window_chunks):
            window_stop = min(window_start + window_chunks, len(ranges))
            row_start = ranges[window_start][0]
            row_stop = ranges[window_stop - 1][1]
            input_window = (
                np.memmap(
                    input_path,
                    dtype=np.uint64,
                    mode="r",
                    offset=row_start * np.dtype(np.uint64).itemsize,
                    shape=(row_stop - row_start,),
                )
                if input_path is not None else None
            )
            output = None
            futures = {}
            try:
                output = np.memmap(output_path, dtype=_HASH_ROW_DTYPE, mode="r+", shape=(count,))
                if scatter_pool is not None:
                    for index in range(window_start, window_stop):
                        future = scatter_pool.submit(
                            scatter_chunk, index, output, input_window, row_start,
                        )
                        futures[future] = index
                    for future in as_completed(futures):
                        row_count = future.result()
                        if progress is not None:
                            progress.advance(row_count)
                else:
                    for index in range(window_start, window_stop):
                        row_count = scatter_chunk(index, output, input_window, row_start)
                        if progress is not None:
                            progress.advance(row_count)
            except BaseException:
                for future in futures:
                    future.cancel()
                wait(futures)
                raise
            finally:
                if output is not None:
                    _close_memmap(output)
                if input_window is not None:
                    _close_memmap(input_window)
    finally:
        if scatter_pool is not None:
            scatter_pool.shutdown(wait=True, cancel_futures=True)
    if progress is not None:
        progress.finish()
    output = np.memmap(output_path, dtype=_HASH_ROW_DTYPE, mode="r", shape=(count,))
    return output, counts, offsets


def _mark_sorted_hash_bucket(records, start, count, keep_mask):
    bucket = records[start:start + count]
    # Radix scattering is stable, so equal hashes are already in source order.
    # Sorting just the scalar hash field is cheaper than tuple comparisons on
    # the 12-byte record. Stability keeps the earliest candidate first.
    order = np.argsort(bucket["hash"], kind="stable")
    sorted_hashes = bucket["hash"][order]
    unique = np.empty(count, dtype=np.bool_)
    unique[0] = True
    np.not_equal(sorted_hashes[1:], sorted_hashes[:-1], out=unique[1:])
    keep_mask[bucket["ordinal"][order[unique]]] = 1
    return int(np.count_nonzero(unique))


def _external_first_hash_mask(hashes, scratch_dir, progress=None, label="Deduplicate candidate hashes",
                              worker_count=1, count=None, input_path=None, selection_pass=None):
    """Mark the first input ordinal for every exact uint64 hash with bounded RAM."""
    scratch_dir = Path(scratch_dir)
    keep_path = scratch_dir / "first-hash-mask.bin"
    count = len(hashes) if count is None else int(count)
    if count > np.iinfo(np.uint32).max:
        raise ValueError("External candidate dedup supports fewer than 2^32 candidate rows")
    if input_path is None:
        get_hashes = lambda start, stop: hashes[start:stop]
    else:
        input_path = Path(input_path)

        def get_hashes(start, stop):
            values = np.fromfile(
                input_path,
                dtype=np.uint64,
                count=stop - start,
                offset=start * np.dtype(np.uint64).itemsize,
            )
            if len(values) != stop - start:
                raise OSError(f"Short read from candidate hash file {input_path}")
            return values
    keep_mask = np.memmap(keep_path, dtype=np.uint8, mode="w+", shape=(count,))
    records = None
    try:
        keep_mask[:] = 0
        root_dir = scratch_dir / "hash-buckets"
        root_dir.mkdir()
        records_path = scratch_dir / "hash-records.bin"
        records, counts, offsets = _partition_hash_rows(
            count,
            get_hashes,
            lambda start, stop: np.arange(start, stop, dtype=np.uint32),
            records_path,
            56,
            progress=progress,
            worker_count=min(max(1, int(worker_count)), 8),
            input_path=input_path,
        )
        _close_memmap(records)
        records = None
        buckets = [
            (bucket_id, int(bucket_count))
            for bucket_id, bucket_count in enumerate(counts)
            if bucket_count
        ]
        active_workers = min(max(1, int(worker_count)), 8, max(1, len(buckets)))
        if progress is not None:
            progress.start(f"{label}: mark first row per exact history", count, "hashes")
        next_temp_id = iter(range(1, 1 << 30))

        def process_file(path, row_count, byte_shift, base_offset=0):
            if row_count <= _DEDUP_SORT_MAX_ROWS:
                bucket = np.fromfile(
                    path,
                    dtype=_HASH_ROW_DTYPE,
                    count=row_count,
                    offset=base_offset * _HASH_ROW_DTYPE.itemsize,
                )
                if len(bucket) != row_count:
                    raise OSError(f"Short read from candidate hash partition {path}")
                return _mark_sorted_hash_bucket(bucket, 0, row_count, keep_mask)

            reference = np.fromfile(
                path,
                dtype=_HASH_ROW_DTYPE,
                count=1,
                offset=base_offset * _HASH_ROW_DTYPE.itemsize,
            )
            if len(reference) != 1:
                raise OSError(f"Missing first row in candidate hash partition {path}")
            reference_hash = reference["hash"][0]
            differing_bits = 0
            for offset in range(0, row_count, _DEDUP_HASH_CHUNK_ROWS):
                rows = np.fromfile(
                    path,
                    dtype=_HASH_ROW_DTYPE,
                    count=min(_DEDUP_HASH_CHUNK_ROWS, row_count - offset),
                    offset=(base_offset + offset) * _HASH_ROW_DTYPE.itemsize,
                )
                differing_bits |= int(np.bitwise_or.reduce(
                    rows["hash"] ^ reference_hash,
                    initial=np.uint64(0),
                ))
            if differing_bits == 0:
                keep_mask[int(reference["ordinal"][0])] = 1
                return 1
            if byte_shift < 0:
                raise RuntimeError("full-hash bucket contains unequal keys after all bytes were partitioned")
            effective_byte_shift = (differing_bits.bit_length() - 1) & ~7
            if effective_byte_shift > byte_shift:
                raise RuntimeError("candidate hash partition differs in an already-partitioned byte")
            required_bytes = row_count * _HASH_ROW_DTYPE.itemsize
            available_bytes = shutil.disk_usage(scratch_dir).free
            if available_bytes < required_bytes:
                raise OSError(
                    f"External candidate dedup needs {required_bytes:,} additional scratch bytes; "
                    f"only {available_bytes:,} are available"
                )
            child_dir = scratch_dir / "hash-buckets" / f"hash-partition-{next(next_temp_id):06d}"
            child_dir.mkdir()

            cached_bounds = None
            cached_records = None

            def read_part(local_start, local_stop):
                nonlocal cached_bounds, cached_records
                bounds = (local_start, local_stop)
                if bounds != cached_bounds:
                    cached_records = np.fromfile(
                        path,
                        dtype=_HASH_ROW_DTYPE,
                        count=local_stop - local_start,
                        offset=(base_offset + local_start) * _HASH_ROW_DTYPE.itemsize,
                    )
                    if len(cached_records) != local_stop - local_start:
                        raise OSError(f"Short read from candidate hash partition {path}")
                    cached_bounds = bounds
                return cached_records

            child_counts = _partition_hash_rows_to_files(
                row_count,
                lambda local_start, local_stop: read_part(local_start, local_stop)["hash"],
                lambda local_start, local_stop: read_part(local_start, local_stop)["ordinal"],
                child_dir,
                "part",
                effective_byte_shift,
                worker_count=1,
            )
            try:
                return sum(
                    process_file(child_path, child_count, effective_byte_shift - 8)
                    for child_path, child_count in child_counts
                )
            finally:
                for child_path, _ in child_counts:
                    child_path.unlink(missing_ok=True)
                child_dir.rmdir()

        unique_count = 0
        if active_workers > 1 and len(buckets) > 1:
            with ThreadPoolExecutor(max_workers=active_workers, thread_name_prefix="il-dedup") as executor:
                futures = {
                    executor.submit(process_file, records_path, rows, 48, int(offsets[bucket_id])): (bucket_id, rows)
                    for bucket_id, rows in buckets
                }
                try:
                    for future in as_completed(futures):
                        _, rows = futures[future]
                        unique_count += future.result()
                        if progress is not None:
                            progress.advance(rows)
                except BaseException:
                    for future in futures:
                        future.cancel()
                    raise
        else:
            for bucket_id, rows in buckets:
                unique_count += process_file(records_path, rows, 48, int(offsets[bucket_id]))
                if progress is not None:
                    progress.advance(rows)
        if progress is not None:
            progress.finish(f"{unique_count:,} unique hashes")
        if selection_pass is not None:
            selection_pass["history_duplicates"] = count - unique_count
        return keep_mask
    except BaseException:
        _close_memmap(keep_mask)
        keep_path.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(scratch_dir / "hash-buckets", ignore_errors=True)
        (scratch_dir / "hash-records.bin").unlink(missing_ok=True)


def _partition_hash_rows_to_files(count, get_hashes, get_ordinals, output_dir,
                                  prefix, byte_shift, progress=None, worker_count=1):
    """Stable byte scatter to bounded buffered files, using one sequential input pass."""
    output_dir = Path(output_dir)
    if progress is not None:
        progress.start("Partition candidate hashes into buffered buckets", count, "hashes")
    ranges = [
        (start, min(start + _DEDUP_HASH_CHUNK_ROWS, count))
        for start in range(0, count, _DEDUP_HASH_CHUNK_ROWS)
    ]
    paths = [None] * 256
    handles = [None] * 256
    row_counts = np.zeros(256, dtype=np.uint64)
    try:
        def prepare_chunk(bounds):
            start, stop = bounds
            hashes = get_hashes(start, stop)
            ordinals = get_ordinals(start, stop)
            prefix_bytes = ((hashes >> np.uint64(byte_shift)) & np.uint64(0xFF)).astype(np.uint8)
            order = np.argsort(prefix_bytes, kind="stable")
            sorted_prefix = prefix_bytes[order]
            records = np.empty(len(order), dtype=_HASH_ROW_DTYPE)
            records["hash"] = hashes[order]
            records["ordinal"] = ordinals[order]
            group_starts = np.r_[0, np.flatnonzero(sorted_prefix[1:] != sorted_prefix[:-1]) + 1]
            group_stops = np.r_[group_starts[1:], len(order)]
            return start, stop, sorted_prefix, records, group_starts, group_stops

        def write_chunk(prepared):
            start, stop, sorted_prefix, records, group_starts, group_stops = prepared
            for group_start, group_stop in zip(group_starts, group_stops):
                key = int(sorted_prefix[group_start])
                if handles[key] is None:
                    path = output_dir / f"{prefix}-{key:03d}.bin"
                    paths[key] = path
                    handles[key] = open(path, "wb", buffering=_DEDUP_BUCKET_BUFFER_BYTES)
                payload = memoryview(records[group_start:group_stop]).cast("B")
                if handles[key].write(payload) != len(payload):
                    raise OSError(f"Short write to candidate hash partition {paths[key]}")
                row_counts[key] += group_stop - group_start
            if progress is not None:
                progress.advance(stop - start)

        workers = min(max(1, int(worker_count)), max(1, len(ranges)))
        if workers == 1:
            for bounds in ranges:
                write_chunk(prepare_chunk(bounds))
        else:
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="il-hash-prep") as executor:
                pending = []
                next_range = iter(ranges)
                for _ in range(workers):
                    bounds = next(next_range, None)
                    if bounds is not None:
                        pending.append(executor.submit(prepare_chunk, bounds))
                while pending:
                    future = pending.pop(0)
                    write_chunk(future.result())
                    bounds = next(next_range, None)
                    if bounds is not None:
                        pending.append(executor.submit(prepare_chunk, bounds))
    finally:
        for handle in handles:
            if handle is not None:
                handle.close()
    if progress is not None:
        progress.finish()
    return [(paths[key], int(row_counts[key])) for key in range(256) if row_counts[key]]


def _candidate_priority_chunk(binary_rows, candidate_indices, candidate_hashes,
                              game_lengths, game_quality, selection_context,
                              start, stop, median_length):
    if selection_context is not None:
        split_name, round_index = selection_context
        return _selection_scores_for_indices(
            binary_rows,
            candidate_indices[start:stop],
            game_lengths,
            game_quality,
            split_name,
            round_index,
            median_length=median_length,
        )

    game_ids = _game_ids_view(binary_rows)[candidate_indices[start:stop]]
    lengths = np.asarray(game_lengths)[game_ids].astype(np.float64, copy=False)
    quality = np.maximum(
        0.20,
        np.asarray(game_quality)[game_ids].astype(np.float64, copy=False),
    )
    weights = quality / np.sqrt(np.maximum(1.0, lengths / median_length))
    random_values = _splitmix64(
        candidate_hashes[start:stop] ^ np.uint64(0x9D6EF0E1A5B347C9)
    )
    uniform = (random_values.astype(np.float64) + 1.0) / (float(1 << 64) + 1.0)
    return -np.log(uniform) / weights


def _rank_file_backed_candidates(binary_rows, unique_indices, unique_hashes,
                                 target_count, game_lengths, game_quality,
                                 selection_context, return_hashes, scratch_path,
                                 progress, label, worker_count=1,
                                 output_buffer=None):
    unique_count = len(unique_indices)
    hashes_needed_for_rank = selection_context is None
    result_hashes_needed = return_hashes or unique_count < target_count
    hash_values = unique_hashes if hashes_needed_for_rank or result_hashes_needed else None
    if unique_count <= target_count:
        if output_buffer is None:
            selected = np.array(unique_indices, dtype=np.uint32, copy=True)
        else:
            selected = output_buffer[:unique_count]
            selected[:] = unique_indices
        selected_hashes = (
            np.array(unique_hashes, dtype=np.uint64, copy=True)
            if result_hashes_needed else np.empty(0, dtype=np.uint64)
        )
        return selected, selected_hashes

    scratch_path = Path(scratch_path)
    rank_path = scratch_path / "ranked-candidates.bin"
    additional_bytes = unique_count * np.dtype(np.uint64).itemsize
    available_bytes = shutil.disk_usage(scratch_path).free
    if available_bytes < additional_bytes:
        raise OSError(
            f"External candidate ranking needs {additional_bytes:,} scratch bytes; "
            f"only {available_bytes:,} are available"
        )
    median_length = max(1.0, float(np.median(game_lengths)) if len(game_lengths) else 1.0)
    rank_candidate_paths = [
        scratch_path / "rank-prefix-a.bin",
        scratch_path / "rank-prefix-b.bin",
    ]
    try:
        digit_bits = 16
        shift = 64 - digit_bits
        histogram = np.zeros(1 << digit_bits, dtype=np.int64)
        workers = min(_resolve_selection_threads(worker_count), math.ceil(unique_count / _CHUNK_ROWS))
        shared_score_key = None
        all_score_keys_equal = True

        def score_chunk(start):
            stop = min(start + _CHUNK_ROWS, unique_count)
            priorities = _candidate_priority_chunk(
                binary_rows,
                unique_indices,
                hash_values,
                game_lengths,
                game_quality,
                selection_context,
                start,
                stop,
                median_length,
            )
            if not np.all(np.isfinite(priorities)) or np.any(priorities < 0.0):
                raise ValueError("Candidate priorities must be finite and nonnegative")
            keys = priorities.view(np.uint64)
            keys &= np.uint64((1 << 63) - 1)
            digits = (keys >> np.uint64(shift)).astype(np.intp)
            return (
                start,
                stop,
                keys,
                np.bincount(digits, minlength=len(histogram)),
                int(keys[0]),
                int(np.min(keys)),
                int(np.max(keys)),
            )

        if progress is not None:
            progress.start(
                f"{label}: score candidate priorities ({workers} CPU threads)",
                unique_count,
                "rows",
            )
        with rank_path.open("wb", buffering=4 * 1024 * 1024) as score_file:
            starts = range(0, unique_count, _CHUNK_ROWS)
            with closing(_ordered_candidate_chunks(
                score_chunk, starts, workers, "il-rank",
            )) as scored_chunks:
                for scored in scored_chunks:
                    start, stop, keys, counts, first_key, min_key, max_key = scored
                    payload = memoryview(keys).cast("B")
                    if score_file.write(payload) != len(payload):
                        raise OSError("Short write while storing candidate priorities")
                    np.add(histogram, counts, out=histogram)
                    if shared_score_key is None:
                        shared_score_key = first_key
                    if min_key != max_key or min_key != shared_score_key:
                        all_score_keys_equal = False
                    if progress is not None:
                        progress.advance(stop - start)
        if progress is not None:
            progress.finish()

        if all_score_keys_equal:
            if progress is not None:
                progress.status(f"{label}: all priority keys are equal; cutoff keeps earliest rows")
            selected = (
                np.empty(target_count, dtype=np.uint32)
                if output_buffer is None else output_buffer[:target_count]
            )
            selected[:] = unique_indices[:target_count]
            selected_hashes = (
                np.array(unique_hashes[:target_count], dtype=np.uint64, copy=True)
                if result_hashes_needed else np.empty(0, dtype=np.uint64)
            )
            return selected, selected_hashes

        remaining_rank = target_count - 1
        prefix = np.uint64(0)
        if progress is not None:
            progress.status(f"{label}: select exact priority cutoff")
        source_path = rank_path
        source_count = unique_count
        prefix_path_index = 0
        cutoff_key = None
        while True:
            cumulative = np.cumsum(histogram, dtype=np.int64)
            chosen_bucket = int(np.searchsorted(cumulative, remaining_rank, side="right"))
            prior_in_prefix = int(cumulative[chosen_bucket - 1]) if chosen_bucket else 0
            remaining_rank -= prior_in_prefix
            prefix = (prefix << np.uint64(digit_bits)) | np.uint64(chosen_bucket)
            if shift == 0:
                cutoff_key = prefix
                break

            prefix_count = int(histogram[chosen_bucket])
            if prefix_count <= _RANK_LEAF_MAX_ROWS:
                leaf = np.empty(prefix_count, dtype=np.uint64)
                filled = 0
                if progress is not None:
                    progress.start(
                        f"{label}: cutoff leaf read ({source_count:,} rows)",
                        source_count,
                        "rows",
                    )
                with source_path.open("rb") as source_file:
                    remaining_source = source_count
                    while remaining_source:
                        keys = np.fromfile(
                            source_file,
                            dtype=np.uint64,
                            count=min(_CHUNK_ROWS, remaining_source),
                        )
                        if not len(keys):
                            raise OSError(f"Short read from candidate priority file {source_path}")
                        remaining_source -= len(keys)
                        matching = keys[(keys >> np.uint64(shift)) == prefix]
                        next_filled = filled + len(matching)
                        if next_filled > prefix_count:
                            raise ValueError("Candidate priority leaf exceeded its histogram count")
                        leaf[filled:next_filled] = matching
                        filled = next_filled
                        if progress is not None:
                            progress.advance(len(keys))
                if filled != prefix_count:
                    raise ValueError("Candidate priority partition has an incorrect row count")
                if progress is not None:
                    progress.finish(f"{filled:,} cutoff candidates")
                leaf.partition(remaining_rank)
                cutoff_key = np.uint64(leaf[remaining_rank])
                remaining_rank -= int(np.count_nonzero(leaf < cutoff_key))
                del leaf
                break

            next_digit_bits = min(11, shift)
            next_shift = shift - next_digit_bits
            next_histogram = np.zeros(1 << next_digit_bits, dtype=np.int64)
            narrows_prefix = prefix_count < source_count
            next_path = source_path
            if narrows_prefix:
                next_path = rank_candidate_paths[prefix_path_index % len(rank_candidate_paths)]
                prefix_path_index += 1
                additional_candidate_bytes = prefix_count * np.dtype(np.uint64).itemsize
                available_bytes = shutil.disk_usage(scratch_path).free
                if available_bytes < additional_candidate_bytes:
                    raise OSError(
                        f"Candidate priority refinement needs {additional_candidate_bytes:,} scratch bytes; "
                        f"only {available_bytes:,} are available"
                    )
            if progress is not None:
                progress.start(
                    f"{label}: refine cutoff prefix ({source_count:,} rows)",
                    source_count,
                    "rows",
                )
            written = 0
            candidate_output = (
                next_path.open("wb", buffering=4 * 1024 * 1024)
                if narrows_prefix else nullcontext(None)
            )
            with source_path.open("rb") as source_file, candidate_output as candidate_file:
                remaining_source = source_count
                while remaining_source:
                    keys = np.fromfile(
                        source_file,
                        dtype=np.uint64,
                        count=min(_CHUNK_ROWS, remaining_source),
                    )
                    if not len(keys):
                        raise OSError(f"Short read from candidate priority file {source_path}")
                    remaining_source -= len(keys)
                    matching = keys[(keys >> np.uint64(shift)) == prefix]
                    if len(matching):
                        written += len(matching)
                        if candidate_file is not None:
                            payload = memoryview(matching).cast("B")
                            if candidate_file.write(payload) != len(payload):
                                raise OSError(f"Short write to candidate priority file {next_path}")
                        digits = (
                            (matching >> np.uint64(next_shift))
                            & np.uint64(len(next_histogram) - 1)
                        ).astype(np.intp)
                        next_histogram += np.bincount(digits, minlength=len(next_histogram))
                    if progress is not None:
                        progress.advance(len(keys))
            if written != prefix_count:
                raise ValueError(
                    f"Candidate priority refinement wrote {written:,}/{prefix_count:,} rows"
                )
            if progress is not None:
                progress.finish(f"{prefix_count:,} prefix candidates")
            if narrows_prefix and source_path != rank_path:
                source_path.unlink(missing_ok=True)
            if narrows_prefix:
                source_path = next_path
            source_count = prefix_count
            digit_bits = next_digit_bits
            shift = next_shift
            histogram = next_histogram
        needed_at_cutoff = remaining_rank + 1

        if progress is not None:
            progress.start(
                f"{label}: gather selected rows in source order",
                unique_count,
                "rows",
            )
        selected = (
            np.empty(target_count, dtype=np.uint32)
            if output_buffer is None else output_buffer[:target_count]
        )
        selected_hashes = (
            np.empty(target_count, dtype=np.uint64)
            if result_hashes_needed else np.empty(0, dtype=np.uint64)
        )
        written = 0
        cutoff_ties_written = 0

        def gather_chunk(start):
            stop = min(start + _CHUNK_ROWS, unique_count)
            keys = np.fromfile(
                rank_path,
                dtype=np.uint64,
                count=stop - start,
                offset=start * np.dtype(np.uint64).itemsize,
            )
            if len(keys) != stop - start:
                raise OSError("Short read while gathering ranked candidates")
            return start, stop, keys < cutoff_key, np.flatnonzero(keys == cutoff_key)

        with closing(_ordered_candidate_chunks(
            gather_chunk,
            range(0, unique_count, _CHUNK_ROWS),
            workers,
            "il-rank-gather",
        )) as gathered_chunks:
            for start, stop, active, tied_rows in gathered_chunks:
                if cutoff_ties_written < needed_at_cutoff:
                    tie_count = min(needed_at_cutoff - cutoff_ties_written, len(tied_rows))
                    active[tied_rows[:tie_count]] = True
                    cutoff_ties_written += tie_count
                chunk_count = int(np.count_nonzero(active))
                next_written = written + chunk_count
                if chunk_count:
                    selected[written:next_written] = unique_indices[start:stop][active]
                    if result_hashes_needed:
                        selected_hashes[written:next_written] = unique_hashes[start:stop][active]
                written = next_written
                if progress is not None:
                    progress.advance(stop - start)
        if written != target_count:
            raise RuntimeError(
                f"External candidate ranking selected {written:,} rows, expected {target_count:,}"
            )
        if cutoff_ties_written != needed_at_cutoff:
            raise RuntimeError(
                f"External candidate ranking resolved {cutoff_ties_written:,}/{needed_at_cutoff:,} cutoff ties"
            )
        if progress is not None:
            progress.finish(f"{target_count:,} candidates")
        return selected, selected_hashes
    finally:
        rank_path.unlink(missing_ok=True)
        for path in rank_candidate_paths:
            path.unlink(missing_ok=True)


def _external_deduplicate_candidate_indices(binary_rows, repetition_rows,
                                            candidate_indices, history_positions,
                                            target_count, game_quality, game_lengths,
                                            selection_context, exclude_hashes,
                                            progress, label, worker_count,
                                            return_hashes, scratch_path,
                                            output_buffer=None, selection_pass=None):
    count = len(candidate_indices)
    hashes_path = scratch_path / "candidate-hashes.bin"
    keep_path = scratch_path / "first-hash-mask.bin"
    unique_indices_path = scratch_path / "unique-indices.bin"
    unique_hashes_path = scratch_path / "unique-hashes.bin"
    hashes = keep = unique_indices = unique_hashes = None
    try:
        hashes = _candidate_keys(
            binary_rows,
            repetition_rows,
            candidate_indices,
            history_positions,
            progress=progress,
            label=f"{label}: hash inputs",
            worker_count=worker_count,
            output_path=hashes_path,
        )
        hash_count = len(hashes)
        _close_memmap(hashes)
        hashes = None
        keep = _external_first_hash_mask(
            None,
            scratch_path,
            progress=progress,
            label=label,
            worker_count=worker_count,
            count=hash_count,
            input_path=hashes_path,
            selection_pass=selection_pass,
        )
        hashes = np.memmap(hashes_path, dtype=np.uint64, mode="r", shape=(hash_count,))
        if exclude_hashes is not None and len(exclude_hashes):
            workers = min(_resolve_selection_threads(worker_count), math.ceil(hash_count / _CHUNK_ROWS))
            if progress is not None:
                progress.start(
                    f"{label}: exclude prior candidates (up to {workers} CPU threads)",
                    hash_count,
                    "hashes",
                )

            def exclude_chunk(start):
                stop = min(start + _CHUNK_ROWS, hash_count)
                active = keep[start:stop].astype(np.bool_)
                keys = hashes[start:stop][active]
                locations = np.searchsorted(exclude_hashes, keys)
                np.minimum(locations, len(exclude_hashes) - 1, out=locations)
                retained = exclude_hashes[locations] != keys
                active[active] = retained
                return start, stop, active, int(np.count_nonzero(retained))

            unique_count = 0
            with closing(_ordered_candidate_chunks(
                exclude_chunk, range(0, hash_count, _CHUNK_ROWS), workers, "il-exclude",
            )) as chunks:
                for start, stop, active, retained_count in chunks:
                    keep[start:stop] = active
                    unique_count += retained_count
                    if progress is not None:
                        progress.advance(stop - start)
            if progress is not None:
                progress.finish(f"{unique_count:,} candidates retained")
        else:
            unique_count = int(np.count_nonzero(keep))
        if selection_pass is not None:
            selection_pass["prior_excluded"] = count - selection_pass["history_duplicates"] - unique_count
            selection_pass["ranking_dropped"] = max(0, unique_count - target_count)
        if unique_count == 0:
            _close_memmap(hashes)
            _close_memmap(keep)
            hashes = keep = None
            hashes_path.unlink(missing_ok=True)
            keep_path.unlink(missing_ok=True)
            return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint64)

        result_hashes_needed = return_hashes or unique_count < target_count
        rank_hashes_needed = selection_context is None and unique_count > target_count
        keep_hashes = result_hashes_needed or rank_hashes_needed
        required_bytes = unique_count * (
            np.dtype(np.uint32).itemsize + (np.dtype(np.uint64).itemsize if keep_hashes else 0)
        )
        available_bytes = shutil.disk_usage(scratch_path).free
        if available_bytes < required_bytes:
            raise OSError(
                f"External candidate dedup needs {required_bytes:,} additional survivor bytes; "
                f"only {available_bytes:,} are available"
            )
        unique_indices = np.memmap(
            unique_indices_path, dtype=np.uint32, mode="w+", shape=(unique_count,),
        )
        if keep_hashes:
            unique_hashes = np.memmap(
                unique_hashes_path, dtype=np.uint64, mode="w+", shape=(unique_count,),
            )
        workers = min(_resolve_selection_threads(worker_count), math.ceil(count / _CHUNK_ROWS))
        written = 0
        if progress is not None:
            progress.start(f"{label}: gather unique candidates", count, "rows")

        def gather_chunk(start):
            stop = min(start + _CHUNK_ROWS, count)
            selected = keep[start:stop].view(np.bool_)
            indices = candidate_indices[start:stop][selected]
            keys = hashes[start:stop][selected] if keep_hashes else None
            return indices, keys, stop - start

        with closing(_ordered_candidate_chunks(
            gather_chunk, range(0, count, _CHUNK_ROWS), workers, "il-unique",
        )) as chunks:
            for indices, keys, scanned in chunks:
                next_written = written + len(indices)
                unique_indices[written:next_written] = indices
                if keys is not None:
                    unique_hashes[written:next_written] = keys
                written = next_written
                if progress is not None:
                    progress.advance(scanned)
        if written != unique_count:
            raise RuntimeError(
                f"External candidate dedup gathered {written:,} rows, expected {unique_count:,}"
            )
        if progress is not None:
            progress.finish(f"{unique_count:,} unique candidates")
        _close_memmap(hashes)
        _close_memmap(keep)
        hashes = keep = None
        hashes_path.unlink(missing_ok=True)
        keep_path.unlink(missing_ok=True)
        selected, selected_hashes = _rank_file_backed_candidates(
            binary_rows,
            unique_indices,
            unique_hashes,
            target_count,
            game_lengths,
            game_quality,
            selection_context,
            return_hashes,
            scratch_path,
            progress,
            label,
            worker_count,
            output_buffer,
        )
        return selected, selected_hashes
    finally:
        for mapped in (hashes, keep, unique_indices, unique_hashes):
            if mapped is not None:
                _close_memmap(mapped)


def _deduplicate_candidate_indices(binary_rows, repetition_rows, candidate_indices, history_positions,
                                  target_count, game_quality, game_lengths,
                                  selection_context=None, exclude_hashes=None,
                                  progress=None, label="Deduplicate candidate histories",
                                  worker_count=1, candidate_indices_sorted=False,
                                  scratch_dir=None, return_hashes=True,
                                  output_buffer=None, selection_pass=None):
    """Keep the earliest row for each history, excluding sorted prior hashes."""
    if len(candidate_indices) == 0:
        return candidate_indices, np.empty(0, dtype=np.uint64)
    candidate_indices = np.asarray(candidate_indices, dtype=np.uint32)
    if not candidate_indices_sorted:
        candidate_indices = np.sort(candidate_indices)
    use_external_sort = scratch_dir is not None and len(candidate_indices) >= _DEDUP_DISK_THRESHOLD_ROWS
    if use_external_sort:
        scratch_root = Path(scratch_dir)
        scratch_root.mkdir(parents=True, exist_ok=True)
        required_bytes = len(candidate_indices) * (
            np.dtype(np.uint64).itemsize + _HASH_ROW_DTYPE.itemsize + np.dtype(np.uint8).itemsize
        )
        available_bytes = shutil.disk_usage(scratch_root).free
        if available_bytes < required_bytes:
            raise OSError(
                f"External candidate dedup needs {required_bytes:,} scratch bytes; "
                f"only {available_bytes:,} are available"
            )
        with tempfile.TemporaryDirectory(prefix="candidate-dedup-", dir=scratch_root) as work_dir:
            return _external_deduplicate_candidate_indices(
                binary_rows,
                repetition_rows,
                candidate_indices,
                history_positions,
                target_count,
                game_quality,
                game_lengths,
                selection_context,
                exclude_hashes,
                progress,
                label,
                worker_count,
                return_hashes,
                Path(work_dir),
                output_buffer,
                selection_pass,
            )

    hashes = _candidate_keys(
        binary_rows,
        repetition_rows,
        candidate_indices,
        history_positions,
        progress=progress,
        label=f"{label}: hash inputs",
        worker_count=worker_count,
    )
    if progress is not None:
        progress.start(f"{label}: sort unique hashes", 1, "operation")
    first = np.unique(hashes, return_index=True)[1]
    first_count = len(first)
    keep = np.zeros(len(candidate_indices), dtype=np.bool_)
    keep[first] = True
    del first
    if progress is not None:
        progress.finish()
    if exclude_hashes is not None and len(exclude_hashes):
        if progress is not None:
            progress.start(f"{label}: exclude prior candidates", len(hashes), "hashes checked")
        for start in range(0, len(hashes), _CHUNK_ROWS):
            stop = min(start + _CHUNK_ROWS, len(hashes))
            mask = keep[start:stop]
            keys = hashes[start:stop][mask]
            locations = np.searchsorted(exclude_hashes, keys)
            np.minimum(locations, len(exclude_hashes) - 1, out=locations)
            mask[mask] = exclude_hashes[locations] != keys
            if progress is not None:
                progress.advance(stop - start)
        if progress is not None:
            progress.finish()
    unique_indices = candidate_indices[keep]
    unique_hashes = hashes[keep]
    del hashes, keep
    if selection_pass is not None:
        selection_pass["history_duplicates"] = len(candidate_indices) - first_count
        selection_pass["prior_excluded"] = first_count - len(unique_indices)
        selection_pass["ranking_dropped"] = max(0, len(unique_indices) - target_count)
    if len(unique_indices) > target_count:
        if progress is not None:
            progress.start(f"{label}: rank unique candidates", 1, "operation")
        if selection_context is None:
            # The soft reserve has already been selected by its position score;
            # use a deterministic identity score only if it unexpectedly has
            # duplicate full inputs.
            median_length = max(1.0, float(np.median(game_lengths)) if len(game_lengths) else 1.0)
            game_ids_all = _game_ids_view(binary_rows)
            priorities = np.empty(len(unique_indices), dtype=np.float64)
            for start in range(0, len(unique_indices), _CHUNK_ROWS):
                stop = min(start + _CHUNK_ROWS, len(unique_indices))
                game_ids = game_ids_all[unique_indices[start:stop]]
                lengths = np.asarray(game_lengths, dtype=np.float64)[game_ids]
                quality = np.maximum(0.20, np.asarray(game_quality, dtype=np.float64)[game_ids])
                weights = quality / np.sqrt(np.maximum(1.0, lengths / median_length))
                random_values = _splitmix64(
                    unique_hashes[start:stop] ^ np.uint64(0x9D6EF0E1A5B347C9)
                )
                uniform = (random_values.astype(np.float64) + 1.0) / (float(1 << 64) + 1.0)
                priorities[start:stop] = -np.log(uniform) / weights
        else:
            split_name, round_index = selection_context
            priorities = _selection_scores_for_indices(
                binary_rows, unique_indices, game_lengths, game_quality,
                split_name, round_index,
            )
        chosen = np.argpartition(priorities, target_count - 1)[:target_count]
        # Unique rows already follow ascending source IDs before selection.
        chosen.sort()
        unique_indices = unique_indices[chosen]
        unique_hashes = unique_hashes[chosen]
        del priorities, chosen
        if progress is not None:
            progress.finish()
    if not return_hashes and len(unique_indices) >= target_count:
        unique_hashes = np.empty(0, dtype=np.uint64)
    return unique_indices, unique_hashes


def _soft_support_reserve(binary_rows, repetition_rows, game_quality, included_games,
                          validation_games, train_rows, reserve_limit, prepass_limit,
                          game_starts, progress=None):
    """Find a small, representative set with observed alternative policy moves.

    A deterministic row-hash sample bounds the sort and aggregation work. The
    target aggregation later uses every observation in the training split, so
    this sample only discovers likely soft-policy positions and chooses one
    input history per position.
    """
    if train_rows <= 0 or reserve_limit <= 0:
        return np.empty(0, dtype=np.uint32), {
            "sampled_rows": 0,
            "prepass_row_budget": 0,
            "positions_seen": 0,
            "multi_move_positions": 0,
            "reserve_rows": 0,
        }

    sample_limit = min(_SOFT_PREPASS_MAX_ROWS, max(1, int(prepass_limit)), train_rows)
    sample_all = sample_limit >= train_rows
    threshold = (sample_limit * (1 << 64)) // train_rows if not sample_all else 0
    game_ids_all = _game_ids_view(binary_rows)
    sampled_indices = []
    sampled_positions = []
    sampled_moves = []

    if progress is not None:
        progress.start("Find soft-policy reserve examples", len(binary_rows), "positions scanned")
    for start in range(0, len(binary_rows), _CHUNK_ROWS):
        stop = min(start + _CHUNK_ROWS, len(binary_rows))
        row_indices = np.arange(start, stop, dtype=np.uint64)
        if sample_all:
            game_ids = game_ids_all[start:stop]
        else:
            # Hash the row ordinals before touching the packed corpus. Game
            # spans identify the shortlisted rows from compact metadata.
            random_values = _splitmix64(row_indices ^ np.uint64(0xB3910A4F32D48C71))
            row_indices = row_indices[random_values < np.uint64(threshold)]
            game_ids = np.searchsorted(game_starts, row_indices, side="right") - 1
        local_rows = row_indices[~validation_games[game_ids] & included_games[game_ids]]
        if not len(local_rows):
            if progress is not None:
                progress.advance(stop - start)
            continue

        record_rows = binary_rows[local_rows]
        position_keys, _ = _position_and_value_keys(
            record_rows,
            repetition_rows[local_rows],
        )
        move_indices = record_rows[:, 44:46].copy().view("<u2").reshape(-1)
        sampled_indices.append(local_rows.astype(np.uint32, copy=False))
        sampled_positions.append(position_keys)
        sampled_moves.append(move_indices)
        if progress is not None:
            progress.advance(stop - start)

    if progress is not None:
        progress.finish(f"{sum(len(indices) for indices in sampled_indices):,} rows sampled")
    if not sampled_indices:
        return np.empty(0, dtype=np.uint32), {
            "sampled_rows": 0,
            "prepass_row_budget": int(sample_limit),
            "positions_seen": 0,
            "multi_move_positions": 0,
            "reserve_rows": 0,
        }

    if progress is not None:
        progress.start("Group and rank soft-policy reserve positions", 1, "operation")
    sample_indices = np.concatenate(sampled_indices)
    sampled_indices.clear()
    position_keys = np.concatenate(sampled_positions)
    sampled_positions.clear()
    move_indices = np.concatenate(sampled_moves)
    sampled_moves.clear()
    if len(sample_indices) > sample_limit:
        sample_hashes = _splitmix64(sample_indices.astype(np.uint64) ^ np.uint64(0xB3910A4F32D48C71))
        selected = np.argpartition(sample_hashes, sample_limit - 1)[:sample_limit]
        sample_indices = sample_indices[selected]
        position_keys = position_keys[selected]
        move_indices = move_indices[selected]

    order = np.lexsort((move_indices, position_keys))
    sorted_positions = position_keys[order]
    sorted_moves = move_indices[order]
    position_starts = np.r_[
        0,
        np.flatnonzero(sorted_positions[1:] != sorted_positions[:-1]) + 1,
    ]
    pair_starts = np.r_[
        0,
        np.flatnonzero(
            (sorted_positions[1:] != sorted_positions[:-1])
            | (sorted_moves[1:] != sorted_moves[:-1])
        ) + 1,
    ]
    pair_counts = np.diff(np.r_[pair_starts, len(order)]).astype(np.float32)
    position_ends = np.r_[position_starts[1:], len(order)]
    move_group_starts = np.searchsorted(pair_starts, position_starts)
    move_group_ends = np.searchsorted(pair_starts, position_ends)
    distinct_moves = move_group_ends - move_group_starts
    pair_to_position = np.repeat(
        np.arange(len(position_starts), dtype=np.int64), distinct_moves
    )
    position_counts = np.bincount(
        pair_to_position,
        weights=pair_counts,
        minlength=len(position_starts),
    ).astype(np.float64)
    probabilities = pair_counts.astype(np.float64) / np.maximum(
        1.0, position_counts[pair_to_position]
    )
    pair_entropy = -probabilities * np.log(np.maximum(probabilities, 1.0e-12))
    entropy = np.bincount(
        pair_to_position,
        weights=pair_entropy,
        minlength=len(position_starts),
    )
    max_entropy = np.log(np.maximum(2, distinct_moves))
    normalized_entropy = entropy / max_entropy
    support_confidence = 1.0 - np.exp(-np.maximum(0.0, position_counts - 1.0) / 2.0)
    soft_scores = np.clip(normalized_entropy * support_confidence, 0.0, 1.0)
    soft_positions = np.flatnonzero((distinct_moves >= 2) & (soft_scores >= 0.08))

    if not len(soft_positions):
        if progress is not None:
            progress.advance(1)
            progress.finish(f"{len(sample_indices):,} rows sampled; no soft reserve found")
        return np.empty(0, dtype=np.uint32), {
            "sampled_rows": int(len(sample_indices)),
            "prepass_row_budget": int(sample_limit),
            "positions_seen": int(len(position_starts)),
            "multi_move_positions": int(np.count_nonzero(distinct_moves >= 2)),
            "reserve_rows": 0,
        }

    sample_game_ids = game_ids_all[sample_indices]
    row_quality = np.clip(game_quality[sample_game_ids], 0.1, 1.0)
    sample_priorities = _splitmix64(
        sample_indices.astype(np.uint64) ^ np.uint64(0x5EED31A4D9C01227)
    )
    sample_uniform = (sample_priorities.astype(np.float64) + 1.0) / (float(1 << 64) + 1.0)
    representative_cost = -np.log(sample_uniform) / row_quality
    sorted_cost = representative_cost[order]
    sorted_group_ids = np.repeat(
        np.arange(len(position_starts), dtype=np.int32), np.diff(np.r_[position_starts, len(order)])
    )
    best_cost = np.full(len(position_starts), np.inf, dtype=np.float64)
    np.minimum.at(best_cost, sorted_group_ids, sorted_cost)
    best_offsets = np.full(len(position_starts), len(order), dtype=np.int64)
    is_best = sorted_cost == best_cost[sorted_group_ids]
    np.minimum.at(best_offsets, sorted_group_ids[is_best], np.flatnonzero(is_best))
    representatives = sample_indices[order[best_offsets[soft_positions]]]

    position_frequency = np.maximum(1.0, position_counts[soft_positions])
    position_quality = row_quality[order[best_offsets[soft_positions]]]
    selection_weights = (
        soft_scores[soft_positions]
        * position_quality
        / np.sqrt(np.log1p(position_frequency))
    )
    reserve_count = min(int(reserve_limit), len(representatives))
    if reserve_count < len(representatives):
        position_priorities = _splitmix64(
            sorted_positions[position_starts[soft_positions]]
            ^ np.uint64(0x739AA10C6D28F1B5)
        )
        uniforms = (position_priorities.astype(np.float64) + 1.0) / (float(1 << 64) + 1.0)
        scores = -np.log(uniforms) / np.maximum(selection_weights, 1.0e-8)
        chosen = np.argpartition(scores, reserve_count - 1)[:reserve_count]
        representatives = representatives[chosen]

    representatives = np.sort(representatives.astype(np.uint32, copy=False))
    if progress is not None:
        progress.advance(1)
        progress.finish(f"{len(representatives):,} reserve candidates")
    return representatives, {
        "sampled_rows": int(len(sample_indices)),
        "prepass_row_budget": int(sample_limit),
        "positions_seen": int(len(position_starts)),
        "multi_move_positions": int(np.count_nonzero(distinct_moves >= 2)),
        "eligible_soft_positions": int(len(soft_positions)),
        "reserve_rows": int(len(representatives)),
        "soft_score_mean_before_reserve": float(np.mean(soft_scores[soft_positions])),
    }


def _write_candidate_pool(binary_rows, repetition_rows, game_lengths, game_quality, validation_games, included_games,
                          train_bloom, split_name, target_count, oversample, history_positions,
                          game_starts, reserve_indices=None, progress=None, worker_count=1,
                          return_hashes=True, scratch_dir=None, selection_passes=None):
    if target_count <= 0:
        return np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.uint64), 0
    selected = _candidate_index_buffer(target_count, scratch_dir, label=f"{split_name}-pool")
    selected_count = 0
    selected_hashes = np.empty(0, dtype=np.uint64)
    overlap_count = 0
    split_games = validation_games if split_name == "val" else ~validation_games
    eligible_rows = int(np.sum(np.asarray(game_lengths, dtype=np.uint64)[split_games & included_games]))

    def record_pass(stage, raw_count):
        if selection_passes is None:
            return None
        record = {
            "stage": stage, "raw": raw_count, "overlap_dropped": 0,
            "history_duplicates": 0, "prior_excluded": 0, "ranking_dropped": 0, "added": 0,
        }
        selection_passes.append(record)
        return record

    if split_name == "train" and reserve_indices is not None and len(reserve_indices):
        reserve_count = min(target_count, len(reserve_indices))
        reserve_pass = record_pass("reserve", reserve_count)
        try:
            reserve_selected, selected_hashes = _deduplicate_candidate_indices(
                binary_rows,
                repetition_rows,
                np.asarray(reserve_indices[:reserve_count], dtype=np.uint32),
                history_positions,
                reserve_count,
                game_quality,
                game_lengths,
                progress=progress,
                label="Deduplicate soft-policy reserve histories",
                worker_count=worker_count,
                candidate_indices_sorted=True,
                scratch_dir=scratch_dir,
                return_hashes=return_hashes or reserve_count < target_count,
                selection_pass=reserve_pass,
            )
        except BaseException:
            _close_candidate_index_buffer(selected)
            raise
        reserve_take = min(target_count, len(reserve_selected))
        if reserve_pass is not None:
            reserve_pass["added"] = reserve_take
        selected[:reserve_take] = reserve_selected[:reserve_take]
        selected_count = reserve_take
        if len(selected_hashes) and (selected_count < target_count or return_hashes):
            selected_hashes.sort()
        elif not return_hashes:
            selected_hashes = np.empty(0, dtype=np.uint64)
    for round_index in range(4):
        remaining = target_count - selected_count
        if remaining <= 0:
            break
        try:
            raw = _select_raw_candidates(
                binary_rows, game_lengths, game_quality, validation_games, included_games, split_name,
                remaining,
                oversample,
                round_index=round_index,
                progress=progress,
                worker_count=worker_count,
                game_starts=game_starts,
                scratch_dir=scratch_dir,
            )
        except BaseException as error:
            _close_candidate_index_buffers_in_exception(error, scratch_dir)
            _close_candidate_index_buffer(selected)
            _remove_candidate_index_buffers(scratch_dir)
            raise
        raw_buffer = raw
        raw_count = len(raw)
        selection_pass = record_pass(f"pass {round_index + 1}", raw_count)
        try:
            if split_name == "val" and len(raw):
                if progress is not None:
                    progress.start(f"Filter validation overlap (pass {round_index + 1})", len(raw), "positions")
                keep = np.empty(len(raw), dtype=np.bool_)
                for start in range(0, len(raw), _CHUNK_ROWS):
                    stop = min(start + _CHUNK_ROWS, len(raw))
                    indices = raw[start:stop]
                    keys = _leakage_keys(binary_rows[indices], repetition_rows[indices])
                    keep[start:stop] = ~train_bloom.contains(keys)
                    if progress is not None:
                        progress.advance(stop - start)
                dropped = len(raw) - int(np.count_nonzero(keep))
                overlap_count += dropped
                if selection_pass is not None:
                    selection_pass["overlap_dropped"] = dropped
                raw = raw[keep]
                if progress is not None:
                    progress.finish(f"{dropped:,} overlapping candidates excluded")
            if len(raw) == 0:
                if not return_hashes:
                    selected_hashes = np.empty(0, dtype=np.uint64)
                break
            raw, raw_hashes = _deduplicate_candidate_indices(
                binary_rows, repetition_rows, raw, history_positions, remaining,
                game_quality, game_lengths, selection_context=(split_name, round_index),
                exclude_hashes=selected_hashes,
                progress=progress,
                label=f"Deduplicate {split_name} histories (pass {round_index + 1})",
                worker_count=worker_count,
                candidate_indices_sorted=True,
                scratch_dir=scratch_dir,
                return_hashes=return_hashes,
                output_buffer=selected[selected_count:selected_count + remaining],
                selection_pass=selection_pass,
            )
        except BaseException as error:
            _close_candidate_index_buffers_in_exception(error, scratch_dir)
            _close_candidate_index_buffer(selected)
            raise
        finally:
            _close_candidate_index_buffer(raw_buffer)
        take = min(remaining, len(raw))
        if selection_pass is not None:
            selection_pass["added"] = take
        selected[selected_count:selected_count + take] = raw[:take]
        selected_count += take
        need_next_round = (
            round_index + 1 < 4
            and selected_count < target_count
            and len(raw) > 0
            and raw_count < eligible_rows
        )
        if return_hashes or need_next_round:
            selected_hashes = np.concatenate((selected_hashes, raw_hashes[:take]))
            selected_hashes.sort()
        else:
            selected_hashes = np.empty(0, dtype=np.uint64)
        if len(raw) == 0 or raw_count >= eligible_rows:
            break
        if not return_hashes and not need_next_round:
            del raw_hashes, raw
            break
    if not return_hashes:
        selected_hashes = np.empty(0, dtype=np.uint64)
    return selected[:selected_count], selected_hashes, overlap_count


def _position_and_value_keys(records, repetitions):
    current = _canonical_current(records, repetitions)
    words = current.view("<u8")
    # Both hashes share the four 8-byte piece words. The policy key keeps
    # only castling and en passant from the last word; WDL uses it in full.
    prefix = _hash_piece_words(words) ^ _BYTE_HASH_TAIL_SALT
    tail = words[:, 4]
    position = _splitmix64(prefix ^ (tail & np.uint64(0xFFFF)))
    value = _splitmix64(prefix ^ tail)
    return position, value


def _leakage_keys(records, repetitions):
    current = _canonical_current(records, repetitions)
    current[:, 33] = 255
    direct = _hash_byte_matrix(current[:, :34])
    no_castling = current[:, 32] == 0
    if np.any(no_castling):
        mirror = current[no_castling, :34].copy()
        source = mirror[:, :32].reshape(-1, 8, 4)[:, :, ::-1].copy().reshape(-1, 32)
        high = source >> 4
        low = source & 0x0F
        mirror[:, :32] = (low << 4) | high
        ep = mirror[:, 33]
        ep_valid = ep < 64
        ep[ep_valid] ^= 7
        direct[no_castling] = np.minimum(direct[no_castling], _hash_byte_matrix(mirror))
    direct[direct == 0] = 1
    return direct


_BLOOM_MAX_WORKERS = 4


def _bloom_worker_limit(worker_count, chunk_count):
    requested = max(1, int(worker_count))
    return min(
        requested,
        max(1, os.cpu_count() or 1),
        _BLOOM_MAX_WORKERS,
        max(1, int(chunk_count)),
    )


def _bloom_prepare_chunk(binary_rows, repetition_rows, validation_games,
                         included_games, chunk):
    start, stop = chunk
    records = binary_rows[start:stop]
    game_ids = _game_ids_view(records)
    keep = ~validation_games[game_ids] & included_games[game_ids]
    if not np.any(keep):
        return start, stop, np.empty(0, dtype=np.uint64)
    repetitions = repetition_rows[start:stop]
    keys = _leakage_keys(records[keep], repetitions[keep])
    return start, stop, keys


def _bloom_prepared_chunks(binary_rows, repetition_rows, validation_games,
                           included_games, worker_count):
    """Prepare Bloom keys concurrently, yielding in source order for insertion."""
    from collections import deque
    from itertools import islice

    chunk_count = (len(binary_rows) + _CHUNK_ROWS - 1) // _CHUNK_ROWS
    workers = _bloom_worker_limit(worker_count, chunk_count)
    chunks = iter(
        (start, min(start + _CHUNK_ROWS, len(binary_rows)))
        for start in range(0, len(binary_rows), _CHUNK_ROWS)
    )
    if workers == 1:
        for chunk in chunks:
            yield _bloom_prepare_chunk(
                binary_rows, repetition_rows, validation_games, included_games, chunk
            )
        return

    def prepare(chunk):
        return _bloom_prepare_chunk(
            binary_rows, repetition_rows, validation_games, included_games, chunk
        )

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="il-bloom") as executor:
        pending = deque(
            (chunk, executor.submit(prepare, chunk))
            for chunk in islice(chunks, workers)
        )

        while pending:
            chunk, future = pending.popleft()
            prepared = future.result()
            next_chunk = next(chunks, None)
            if next_chunk is not None:
                pending.append((next_chunk, executor.submit(prepare, next_chunk)))
            yield prepared


def _bloom_from_training(binary_rows, repetition_rows, game_lengths, validation_games,
                         included_games, max_bytes, progress=None, worker_count=1):
    train_rows = int(np.sum(np.asarray(game_lengths, dtype=np.uint64)[~validation_games & included_games]))
    bloom = _PositionBloom(train_rows, max_bytes=max_bytes)
    chunk_count = (len(binary_rows) + _CHUNK_ROWS - 1) // _CHUNK_ROWS
    workers = _bloom_worker_limit(worker_count, chunk_count)
    if progress is not None:
        progress.start(
            f"Index train positions for validation leak checks ({workers} CPU thread(s))",
            len(binary_rows),
            "positions scanned",
        )
    prepared_chunks = _bloom_prepared_chunks(
        binary_rows, repetition_rows, validation_games, included_games, worker_count
    )
    try:
        for start, stop, keys in prepared_chunks:
            if len(keys):
                bloom.add(keys)
            if progress is not None:
                progress.advance(stop - start)
    finally:
        prepared_chunks.close()
    if progress is not None:
        progress.finish(f"{train_rows:,} train positions indexed")
    return bloom, train_rows


def _allocate_target_arrays(directory, split_name, row_count, policy_top_k):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    specs = {
        "policy_indices": (np.int16, (row_count, policy_top_k)),
        "policy_values": (np.float16, (row_count, policy_top_k)),
        "value_wdl": (np.float32, (row_count, 3)),
        "occurrence_count": (np.float32, (row_count,)),
        "value_occurrence_count": (np.float32, (row_count,)),
        "sample_weight": (np.float32, (row_count,)),
        "value_sample_weight": (np.float32, (row_count,)),
        "moves_left_log": (np.float32, (row_count,)),
        "policy_mass_kept": (np.float32, (row_count,)),
    }
    arrays = {}
    paths = {}
    for name, (dtype, shape) in specs.items():
        path = directory / f"{split_name}_{name}.npy"
        arrays[name] = np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)
        paths[name] = path.name
    # Nonempty target rows are fully overwritten by _aggregate_split; for an
    # empty split the zero-sized files need no initialization.
    return arrays, paths


def _candidate_state_keys(binary_rows, repetition_rows, indices, progress=None,
                          label="Index candidate positions", output_dir=None,
                          worker_count=1):
    if output_dir is None:
        position = np.empty(len(indices), dtype=np.uint64)
        value = np.empty(len(indices), dtype=np.uint64)
    else:
        output_dir = Path(output_dir)
        position = np.lib.format.open_memmap(
            output_dir / "candidate_positions.npy", mode="w+",
            dtype=np.uint64, shape=(len(indices),),
        )
        value = np.lib.format.open_memmap(
            output_dir / "candidate_values.npy", mode="w+",
            dtype=np.uint64, shape=(len(indices),),
        )
    def build_chunk(start):
        stop = min(start + _CHUNK_ROWS, len(indices))
        candidate_chunk = indices[start:stop]
        return start, stop, *_position_and_value_keys(
            binary_rows[candidate_chunk], repetition_rows[candidate_chunk]
        )

    workers = min(_aggregate_worker_limit(worker_count, "train"), max(1, math.ceil(len(indices) / _CHUNK_ROWS)))
    if progress is not None:
        progress.start(f"{label} ({workers} CPU)", len(indices), "candidate positions")
    try:
        if workers == 1:
            for start in range(0, len(indices), _CHUNK_ROWS):
                chunk_start, stop, position_chunk, value_chunk = build_chunk(start)
                position[chunk_start:stop] = position_chunk
                value[chunk_start:stop] = value_chunk
                if progress is not None:
                    progress.advance(stop - chunk_start)
        else:
            batch_rows = workers * _CHUNK_ROWS
            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="il-key-index") as pool:
                for batch_start in range(0, len(indices), batch_rows):
                    batch_stop = min(batch_start + batch_rows, len(indices))
                    futures = [pool.submit(build_chunk, start) for start in range(batch_start, batch_stop, _CHUNK_ROWS)]
                    for future in as_completed(futures):
                        chunk_start, stop, position_chunk, value_chunk = future.result()
                        position[chunk_start:stop] = position_chunk
                        value[chunk_start:stop] = value_chunk
                        if progress is not None:
                            progress.advance(stop - chunk_start)
    except BaseException:
        _close_memmap(position)
        _close_memmap(value)
        raise
    if progress is not None:
        progress.finish()
    return position, value


def _sort_unique_key_index(keys, output_path, chunk_rows=_CHUNK_ROWS,
                           progress=None, label="Sort unique keys", worker_count=1):
    """Build the same ascending dense IDs with a bounded external radix sort."""
    from .aggregation_spill import PartitionWriter, iter_partition, partition_path

    output_path = Path(output_path)
    row_count = len(keys)
    sorted_keys = np.lib.format.open_memmap(
        output_path, mode="w+", dtype=np.uint64, shape=(row_count,)
    )
    unique_count = 0
    key_record = np.dtype([("id", "<u8")])
    leaf_workers = max(1, int(worker_count))

    def sort_leaf(directory, part, count):
        leaf = np.empty(count, dtype=np.uint64)
        written = 0
        with closing(iter_partition(directory, "keys", part, key_record)) as frames:
            for frame in frames:
                leaf[written:written + len(frame)] = frame["id"]
                written += len(frame)
        if written != count:
            raise ValueError("Sorted key partition has an incorrect row count")
        leaf.sort(kind="quicksort")
        keep = np.empty(count, dtype=np.bool_)
        keep[0] = True
        keep[1:] = leaf[1:] != leaf[:-1]
        return leaf[keep]

    def write_sorted(blocks, count, bits, prefix, depth=0):
        nonlocal unique_count
        if count == 0:
            return
        if count <= _DEDUP_SORT_MAX_ROWS:
            leaf = np.empty(count, dtype=np.uint64)
            written = 0
            if progress is not None:
                progress.start(f"{label}: sort bounded key leaf", count, "rows")
            for block in blocks:
                leaf[written:written + len(block)] = block
                written += len(block)
                if progress is not None:
                    progress.advance(len(block))
            if written != count:
                raise ValueError("Sorted key partition has an incorrect row count")
            leaf.sort(kind="quicksort")
            keep = np.empty(count, dtype=np.bool_)
            keep[0] = True
            keep[1:] = leaf[1:] != leaf[:-1]
            partition_unique_count = int(np.count_nonzero(keep))
            unique_stop = unique_count + partition_unique_count
            sorted_keys[unique_count:unique_stop] = leaf[keep]
            unique_count = unique_stop
            if progress is not None:
                progress.finish(f"{partition_unique_count:,} unique keys")
            return

        width = min(7, bits)
        next_bits = bits - width
        minimum, maximum = (1 << 64) - 1, 0
        with tempfile.TemporaryDirectory(prefix=".key-sort-", dir=output_path.parent) as directory:
            writer = PartitionWriter(directory, "keys", 1 << next_bits, key_record)
            if progress is not None:
                progress.start(
                    f"{label}: partition radix keys ({count:,} rows, depth {depth + 1})",
                    count,
                    "rows",
                )
            try:
                for block in blocks:
                    minimum = min(minimum, int(block.min()))
                    maximum = max(maximum, int(block.max()))
                    writer.append(np.asarray(block, dtype="<u8").view(key_record))
                    if progress is not None:
                        progress.advance(len(block))
            finally:
                writer.close(durable=False)
            partition_counts = writer.partition_counts
            if sum(partition_counts.values()) != count:
                raise ValueError("Radix key partition has an incorrect row count")
            if progress is not None:
                progress.finish(f"{len(partition_counts):,} radix partitions")
            if minimum == maximum:
                sorted_keys[unique_count] = minimum
                unique_count += 1
                return

            partitions = sorted(partition_counts.items())
            leaf_run = []

            def flush_leaf_run():
                nonlocal unique_count
                if not leaf_run:
                    return
                run = tuple(leaf_run)
                run_rows = sum(rows for _, rows in run)
                workers = min(leaf_workers, len(run))
                if progress is not None:
                    progress.start(
                        f"{label}: sort {len(run):,} bounded leaves ({run_rows:,} rows, depth {depth + 1})",
                        run_rows,
                        "rows",
                    )
                with closing(_ordered_candidate_chunks(
                    lambda part: sort_leaf(directory, part, partition_counts[part]),
                    (part for part, _ in run),
                    workers,
                    "il-key-sort",
                )) as sorted_leaves:
                    for (part, rows), values in zip(run, sorted_leaves):
                        next_unique_count = unique_count + len(values)
                        if next_unique_count > len(sorted_keys):
                            raise ValueError("Unique key count exceeded the candidate row count")
                        sorted_keys[unique_count:next_unique_count] = values
                        unique_count = next_unique_count
                        if progress is not None:
                            progress.advance(rows)
                        partition_path(directory, "keys", part).unlink()
                if progress is not None:
                    progress.finish(f"{unique_count:,} unique keys written")
                leaf_run.clear()

            for part, partition_rows in partitions:
                if partition_rows <= _DEDUP_SORT_MAX_ROWS:
                    leaf_run.append((part, partition_rows))
                    continue
                flush_leaf_run()
                if progress is not None:
                    progress.status(
                        f"{label}: refining skewed prefix {part} ({partition_rows:,} rows)"
                    )
                with closing(iter_partition(directory, "keys", part, key_record)) as frames:
                    write_sorted(
                        (frame["id"] for frame in frames),
                        partition_rows,
                        next_bits,
                        part,
                        depth + 1,
                    )
                partition_path(directory, "keys", part).unlink()
            flush_leaf_run()

    try:
        blocks = (keys[start:start + chunk_rows] for start in range(0, row_count, chunk_rows))
        write_sorted(blocks, row_count, 64, 0)
    except BaseException:
        _close_memmap(sorted_keys)
        raise
    return sorted_keys, unique_count


def _split_observation_chunks(binary_rows, game_starts, game_lengths, validation_games, included_games, split_name):
    if split_name == "val":
        validation_game_ids = np.flatnonzero(validation_games & included_games)
        for game_id in validation_game_ids:
            game_start = int(game_starts[game_id])
            game_stop = game_start + int(game_lengths[game_id])
            for start in range(game_start, game_stop, _CHUNK_ROWS):
                yield start, min(start + _CHUNK_ROWS, game_stop), True
        return
    for start in range(0, len(binary_rows), _CHUNK_ROWS):
        yield start, min(start + _CHUNK_ROWS, len(binary_rows)), False


_AGGREGATE_MAX_WORKERS = 8
_DEFAULT_MEMORY_BUDGET_BYTES = 8 * 1024**3
_AGGREGATION_SPILL_VERSION = 1


def _aggregate_worker_limit(worker_count, split_name):
    if split_name != "train":
        return 1
    requested = max(1, int(worker_count))
    return min(requested, _available_curation_cpus(), _AGGREGATE_MAX_WORKERS)


def _aggregation_plan(memory_budget_bytes, worker_count, policy_top_k, split_name):
    # Reserve most of the configured budget for the shared indexes, mmap page
    # residency and runtime overhead. Working buffers have their own bounds.
    workspace = memory_budget_bytes // 3
    max_workers = _aggregate_worker_limit(worker_count, "train")
    chunk_bytes = 192 * 1024**2
    scan_workers = min(_aggregate_worker_limit(worker_count, split_name), max(1, workspace // chunk_bytes))
    group_bytes = 12 * policy_top_k + 64
    per_worker = max(1, workspace // max_workers - chunk_bytes)
    partition_capacity = max(_CHUNK_ROWS // 4, min(2**21, per_worker // group_bytes))
    partition_rows = 1 << (partition_capacity.bit_length() - 1)
    partition_bytes = partition_rows * group_bytes + chunk_bytes
    reduce_workers = min(max_workers, max(1, workspace // partition_bytes))
    stripe_bytes = _CHUNK_ROWS * (12 * policy_top_k + 96)
    output_rows = _CHUNK_ROWS * min(8, max(1, workspace // max(1, stripe_bytes)))
    return partition_rows, scan_workers, reduce_workers, output_rows


def _aggregate_prepare_chunk(binary_rows, repetition_rows, validation_games,
                             included_games, position_keys, position_count,
                             chunk):
    """Prepare one read-only observation chunk for ordered aggregation."""
    start, stop, all_rows_are_in_split = chunk
    records = binary_rows[start:stop]
    if all_rows_are_in_split:
        record_rows = records
        rep_rows = repetition_rows[start:stop]
    else:
        game_ids = _game_ids_view(records)
        split_mask = ~validation_games[game_ids] & included_games[game_ids]
        if not np.any(split_mask):
            return None
        record_rows = records[split_mask]
        rep_rows = repetition_rows[start:stop][split_mask]

    position, value = _position_and_value_keys(record_rows, rep_rows)
    target_ids = np.searchsorted(position_keys, position)
    matches = target_ids < position_count
    matches[matches] &= position_keys[target_ids[matches]] == position[matches]
    if not np.any(matches):
        return None

    return (
        target_ids[matches].astype(np.uint32),
        record_rows[matches],
        value[matches],
    )


def _aggregate_prepared_chunks(binary_rows, repetition_rows, validation_games,
                               included_games, position_keys, position_count,
                               chunks, split_name, worker_count):
    """Prefetch bounded read-only preparation while yielding in source order."""
    from collections import deque
    from itertools import chain, islice

    workers = _aggregate_worker_limit(worker_count, split_name)
    initial_chunks = tuple(islice(chunks, workers + 1))
    workers = min(workers, len(initial_chunks))
    if workers <= 1:
        for chunk in chain(initial_chunks, chunks):
            yield chunk, _aggregate_prepare_chunk(
                binary_rows, repetition_rows, validation_games, included_games,
                position_keys, position_count, chunk,
            )
        return

    next_chunks = iter(chain(initial_chunks[workers:], chunks))
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="il-aggregate") as executor:
        pending = deque()
        for chunk in initial_chunks[:workers]:
            pending.append((
                chunk,
                executor.submit(
                    _aggregate_prepare_chunk,
                    binary_rows,
                    repetition_rows,
                    validation_games,
                    included_games,
                    position_keys,
                    position_count,
                    chunk,
                ),
            ))

        while pending:
            chunk, future = pending.popleft()
            prepared = future.result()
            try:
                next_chunk = next(next_chunks)
            except StopIteration:
                next_chunk = None
            if next_chunk is not None:
                pending.append((
                    next_chunk,
                    executor.submit(
                        _aggregate_prepare_chunk,
                        binary_rows,
                        repetition_rows,
                        validation_games,
                        included_games,
                        position_keys,
                        position_count,
                        next_chunk,
                    ),
                ))
            yield chunk, prepared


def _read_aggregation_checkpoint(path):
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _open_aggregation_keys(scratch, row_count):
    marker = _read_aggregation_checkpoint(scratch / "keys.ready.json")
    if marker.get("version") != _AGGREGATION_SPILL_VERSION or marker.get("rows") != row_count:
        return None
    keys = []
    try:
        position_count, value_count = int(marker["policy"]), int(marker["wdl"])
        if not (0 < position_count <= row_count and 0 < value_count <= row_count):
            return None
        for name in ("candidate_positions", "candidate_values", "position_keys", "value_keys"):
            data = np.load(scratch / f"{name}.npy", mmap_mode="r", allow_pickle=False)
            keys.append(data)
            if data.shape != (row_count,) or data.dtype != np.dtype(np.uint64):
                raise ValueError(f"Invalid cached aggregation index: {name}")
        return (*keys, position_count, value_count)
    except (OSError, ValueError, TypeError, KeyError, EOFError):
        for array in keys:
            _close_memmap(array)
        return None


def _spill_aggregation_events(binary_rows, repetition_rows, game_lengths, game_starts,
                              game_quality, validation_games, included_games, split_name,
                              position_keys, value_keys, scratch, partition_rows, worker_count,
                              progress):
    from .aggregation_spill import POLICY_EVENT, WDL_EVENT, PartitionWriter, atomic_json

    events = scratch / "events"
    marker_path = scratch / "events.ready.json"
    layout = {
        "version": _AGGREGATION_SPILL_VERSION,
        "positions": len(position_keys),
        "contexts": len(value_keys),
        "partition_rows": partition_rows,
    }
    ready = _read_aggregation_checkpoint(marker_path)
    if (events.is_dir() and all(ready.get(key) == value for key, value in layout.items())
            and isinstance(ready.get("relevant_rows"), int)):
        event_files = {file.name: file.stat().st_size for file in events.glob("*.bin")}
        if ready.get("files") == event_files:
            if progress is not None:
                progress.status(f"Reuse {split_name} aggregation spill ({ready['relevant_rows']:,} observations)")
            return ready["relevant_rows"]

    marker_path.unlink(missing_ok=True)
    scratch_root = scratch.resolve()
    for directory in (events, scratch / "summaries"):
        if directory.exists():
            if directory.resolve() != scratch_root / directory.name:
                raise ValueError(f"Invalid split aggregation scratch path: {directory}")
            shutil.rmtree(directory)
    events.mkdir()
    selected_rows = (
        int(np.sum(game_lengths, where=validation_games & included_games, dtype=np.uint64))
        if split_name == "val" else len(binary_rows)
    )
    if progress is not None:
        progress.start(f"Partition {split_name} Policy/WDL observations", selected_rows, "positions")
    chunks = iter(_split_observation_chunks(
        binary_rows, game_starts, game_lengths, validation_games, included_games, split_name,
    ))
    relevant_rows = 0
    with (
        PartitionWriter(
            events, "policy", partition_rows, POLICY_EVENT,
            max_open_partitions=math.ceil(len(position_keys) / partition_rows),
        ) as policy,
        PartitionWriter(
            events, "wdl", partition_rows, WDL_EVENT,
            max_open_partitions=math.ceil(len(value_keys) / partition_rows),
        ) as wdl,
        closing(_aggregate_prepared_chunks(
            binary_rows, repetition_rows, validation_games, included_games,
            position_keys, len(position_keys), chunks, split_name, worker_count,
        )) as prepared_chunks,
    ):
        for (start, stop, _), prepared in prepared_chunks:
            if prepared is not None:
                matched_ids, matched_rows, matched_values = prepared
                relevant_rows += len(matched_ids)
                qualities = np.clip(game_quality[_game_ids_view(matched_rows)], 0.1, 1.0)
                elo = matched_rows[:, 50:52].copy().view("<u2").reshape(-1).astype(np.float32)
                ratings = 0.75 + 0.35 * np.clip((elo - 2000.0) / 1000.0, 0.0, 1.0)
                policy_rows = np.empty(len(matched_ids), dtype=POLICY_EVENT)
                policy_rows["id"] = matched_ids
                policy_rows["move"] = matched_rows[:, 44:46].copy().view("<u2").reshape(-1)
                policy_rows["weight"] = qualities * ratings
                policy.append(policy_rows)

                value_ids = np.searchsorted(value_keys, matched_values)
                in_pool = value_ids < len(value_keys)
                in_pool[in_pool] &= value_keys[value_ids[in_pool]] == matched_values[in_pool]
                outcomes = matched_rows[:, 46:50].copy().view("<f4").reshape(-1)
                valid = in_pool & np.isfinite(outcomes)
                if np.any(valid):
                    result = outcomes[valid]
                    wdl_rows = np.empty(len(result), dtype=WDL_EVENT)
                    wdl_rows["id"] = value_ids[valid]
                    wdl_rows["class_id"] = np.where(result > 0.9, 0, np.where(result < -0.9, 2, 1))
                    wdl_rows["weight"] = qualities[valid]
                    wdl.append(wdl_rows)
            if progress is not None:
                progress.advance(stop - start)
    event_files = {file.name: file.stat().st_size for file in events.glob("*.bin")}
    atomic_json(marker_path, {**layout, "relevant_rows": relevant_rows, "files": event_files})
    if progress is not None:
        spill_gib = sum(event_files.values()) / 1024**3
        progress.finish(f"{relevant_rows:,} matched observations, {spill_gib:.2f} GiB spill")
    return relevant_rows


def _reduce_aggregation_partitions(scratch, split_name, position_count, value_count,
                                   partition_rows, policy_top_k, worker_count, progress):
    from .aggregation_reduce import reduce_policy, reduce_wdl
    from .aggregation_spill import atomic_json

    events = scratch / "events"
    summaries = scratch / "summaries"
    summaries.mkdir(exist_ok=True)
    num_policy = math.ceil(position_count / partition_rows)
    num_wdl = math.ceil(value_count / partition_rows)
    policy_stats = {}
    pending = []
    for kind, count in (("policy", num_policy), ("wdl", num_wdl)):
        for part in range(count):
            output = summaries / f"{kind}-{part:06d}.npy"
            marker = output.with_suffix(".ready.json")
            state = _read_aggregation_checkpoint(marker)
            if (output.is_file() and state.get("bytes") == output.stat().st_size
                    and state.get("version") == _AGGREGATION_SPILL_VERSION
                    and (kind == "wdl" or all(key in state for key in ("replacements", "error", "max_occurrence")))):
                if kind == "policy":
                    policy_stats[part] = state
            else:
                pending.append((kind, part, output, marker))

    def reduce_one(job):
        kind, part, output, marker = job
        state = {"version": _AGGREGATION_SPILL_VERSION}
        if kind == "policy":
            replacements, error, max_occurrence = reduce_policy(
                events, part, partition_rows, position_count, policy_top_k, output,
            )
            state.update(replacements=int(replacements), error=float(error), max_occurrence=int(max_occurrence))
        else:
            reduce_wdl(events, part, partition_rows, value_count, output)
        state["bytes"] = output.stat().st_size
        atomic_json(marker, state)
        return kind, part, state

    reused = num_policy + num_wdl - len(pending)
    workers = min(worker_count, max(1, len(pending)))
    if progress is not None:
        progress.start(f"Reduce {split_name} Policy/WDL partitions ({workers} CPU)", num_policy + num_wdl, "partitions")
        progress.advance(reused)
    if pending:
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="il-reduce") as pool:
            futures = {pool.submit(reduce_one, job) for job in pending}
            try:
                for future in as_completed(futures):
                    kind, part, state = future.result()
                    if kind == "policy":
                        policy_stats[part] = state
                    if progress is not None:
                        progress.advance(1)
            finally:
                for future in futures:
                    future.cancel()
    if progress is not None:
        progress.finish(f"{reused:,} recovered, {len(pending):,} reduced")
    return (
        sum(policy_stats[part]["replacements"] for part in range(num_policy)),
        math.fsum(policy_stats[part]["error"] for part in range(num_policy)),
        max((state["max_occurrence"] for state in policy_stats.values()), default=1),
    )


def _aggregate_split(binary_rows, repetition_rows, game_lengths, game_starts, game_quality,
                     validation_games, included_games, split_name, candidate_indices, candidate_path,
                     stage_dir, policy_top_k, history_positions, progress=None,
                     worker_count=1, memory_budget_bytes=_DEFAULT_MEMORY_BUDGET_BYTES):
    row_count = len(candidate_indices)
    if row_count == 0:
        if progress is not None:
            progress.start(f"Create empty {split_name} target files", 1, "operation")
        arrays, paths = _allocate_target_arrays(stage_dir, split_name, 0, policy_top_k)
        for array in arrays.values():
            array.flush()
            mmap = getattr(array, "_mmap", None)
            if mmap is not None:
                mmap.close()
        features_path = Path(stage_dir) / f"{split_name}_sampler_features.npy"
        _atomic_save_npy(features_path, np.empty(0, dtype=[("game", "<u4"), ("position", "<u8"), ("position_group", "<u4"), ("bucket", "u1"), ("quality", "<f4"), ("rarity", "<f4"), ("soft_score", "<f4")]))
        if progress is not None:
            progress.advance(1)
            progress.finish("no candidate rows")
        return {"indices": candidate_path.name, "targets": paths, "sampler_features": features_path.name}, {
            "pool_rows": 0, "unique_policy_positions": 0, "policy_mass_kept_mean": 0.0,
            "first_20_plies": 0,
        }

    from .aggregation_output import build_candidate_output
    from .aggregation_spill import atomic_json

    scratch = Path(stage_dir) / f".{split_name}_aggregate"
    scratch.mkdir(exist_ok=True)
    layout = _aggregation_plan(memory_budget_bytes, worker_count, policy_top_k, split_name)
    partition_rows, scan_workers, reduce_workers, output_rows = layout
    if progress is not None:
        progress.status(
            f"{split_name} out-of-core plan: {partition_rows:,} keys per partition, "
            f"{scan_workers} prepare and {reduce_workers} reduce workers, "
            f"{output_rows:,} candidate rows per output stripe"
        )

    saved_keys = _open_aggregation_keys(scratch, row_count)
    if saved_keys is None:
        (scratch / "keys.ready.json").unlink(missing_ok=True)
        (scratch / "events.ready.json").unlink(missing_ok=True)
        scratch_root = scratch.resolve()
        for stale in scratch.glob(".key-sort-*"):
            if stale.is_dir() and stale.resolve() == scratch_root / stale.name:
                shutil.rmtree(stale)
        candidate_positions, candidate_values = _candidate_state_keys(
            binary_rows, repetition_rows, candidate_indices,
            progress=progress, label=f"Index {split_name} candidate positions",
            output_dir=scratch,
            worker_count=scan_workers,
        )
        position_key_map, position_count = _sort_unique_key_index(
            candidate_positions, scratch / "position_keys.npy",
            progress=progress,
            label=f"Sort unique {split_name} Policy keys",
            worker_count=scan_workers,
        )
        value_key_map, value_count = _sort_unique_key_index(
            candidate_values, scratch / "value_keys.npy",
            progress=progress,
            label=f"Sort unique {split_name} WDL keys",
            worker_count=scan_workers,
        )
        if progress is not None:
            progress.status(f"{position_count:,} Policy keys, {value_count:,} WDL contexts")
        for data in (candidate_positions, candidate_values, position_key_map, value_key_map):
            data.flush()
            with open(data.filename, "r+b") as stream:
                os.fsync(stream.fileno())
        atomic_json(scratch / "keys.ready.json", {
            "version": _AGGREGATION_SPILL_VERSION,
            "rows": row_count,
            "policy": position_count,
            "wdl": value_count,
        })
    else:
        candidate_positions, candidate_values, position_key_map, value_key_map, position_count, value_count = saved_keys
        if progress is not None:
            progress.status(f"Reuse {split_name} Policy/WDL key indexes")

    position_keys = position_key_map[:position_count]
    value_keys = value_key_map[:value_count]
    relevant_rows = _spill_aggregation_events(
        binary_rows, repetition_rows, game_lengths, game_starts, game_quality,
        validation_games, included_games, split_name, position_keys, value_keys,
        scratch, partition_rows, scan_workers, progress,
    )
    policy_replacements, policy_untracked_weight, max_occurrence = _reduce_aggregation_partitions(
        scratch, split_name, position_count, value_count, partition_rows, policy_top_k,
        reduce_workers, progress,
    )

    if progress is not None:
        progress.start(f"Allocate {split_name} target and sampler arrays", 1, "operation")
    target_arrays, target_paths = _allocate_target_arrays(stage_dir, split_name, row_count, policy_top_k)
    prior = float(_WDL_PRIOR_STRENGTH)
    feature_path = Path(stage_dir) / f"{split_name}_sampler_features.npy"
    feature_array = np.lib.format.open_memmap(
        feature_path, mode="w+", dtype=[("game", "<u4"), ("position", "<u8"), ("position_group", "<u4"), ("bucket", "u1"), ("quality", "<f4"), ("rarity", "<f4"), ("soft_score", "<f4")], shape=(row_count,)
    )
    if progress is not None:
        progress.advance(1)
        progress.finish("target and sampler arrays ready")
    policy_mass_sum = 0.0
    policy_entropy_sum = 0.0
    policy_multi_move_rows = 0
    first_20_plies = 0
    soft_score_sum = 0.0
    soft_score_nonzero_rows = 0
    soft_score_high_rows = 0
    wdl_distribution_sum = np.zeros(3, dtype=np.float64)
    all_game_ids = _game_ids_view(binary_rows)
    rarity_denominator = max(1.0, math.log1p(max_occurrence))
    piece_count_lookup = np.asarray(
        [int((index >> 4) != 0) + int((index & 15) != 0) for index in range(256)],
        dtype=np.uint8,
    )
    with build_candidate_output(
        scratch, candidate_positions, candidate_values, position_keys, value_keys,
        partition_rows, policy_top_k, output_rows, progress=progress,
    ) as candidate_chunks:
        for start, stop, candidate_position_ids, policy_rows, wdl_rows in candidate_chunks:
            candidate_chunk = candidate_indices[start:stop]
            game_ids = all_game_ids[candidate_chunk]
            candidate_quality = np.clip(game_quality[game_ids], 0.0, 1.0)

            total_occurrence = policy_rows["occurrences"].astype(np.float32)
            tracked = np.ascontiguousarray(policy_rows["tracked"])
            policy_sums = tracked.sum(axis=1)
            policy_total = policy_rows["total"]
            target_arrays["occurrence_count"][start:stop] = total_occurrence
            kept_mass = np.divide(policy_sums, policy_total, out=np.zeros_like(policy_sums), where=policy_total > 1.0e-8)
            kept_mass = np.minimum(1.0, kept_mass)
            target_arrays["policy_mass_kept"][start:stop] = kept_mass
            policy_mass_sum += float(np.sum(kept_mass))
            target_arrays["sample_weight"][start:stop] = np.clip(candidate_quality, 0.1, 1.0)
            target_arrays["policy_indices"][start:stop] = policy_rows["moves"]
            policy_probabilities = tracked / np.maximum(1.0e-8, policy_sums[:, None])
            target_arrays["policy_values"][start:stop] = policy_probabilities.astype(np.float16)
            positive_policy = policy_probabilities > 0.0
            row_entropy = -np.sum(
                np.where(
                    positive_policy,
                    policy_probabilities * np.log(np.maximum(policy_probabilities, 1.0e-12)),
                    0.0,
                ),
                axis=1,
            )
            policy_entropy_sum += float(np.sum(row_entropy))
            move_counts_per_row = np.count_nonzero(positive_policy, axis=1)
            multi_move = move_counts_per_row > 1
            policy_multi_move_rows += int(np.count_nonzero(multi_move))
            entropy_scale = np.log(np.maximum(2, move_counts_per_row))
            support_confidence = 1.0 - np.exp(-np.maximum(0.0, total_occurrence - 1.0) / 2.0)
            soft_score = np.where(
                multi_move,
                np.clip(row_entropy / entropy_scale, 0.0, 1.0)
                * support_confidence
                * kept_mass,
                0.0,
            ).astype(np.float32)
            feature_array["soft_score"][start:stop] = soft_score
            soft_score_sum += float(np.sum(soft_score))
            soft_score_nonzero_rows += int(np.count_nonzero(soft_score > 0.0))
            soft_score_high_rows += int(np.count_nonzero(soft_score >= 0.5))

            wdl_counts = np.ascontiguousarray(wdl_rows["counts"])
            value_count_rows = wdl_rows["observations"].astype(np.float32)
            quality_mass = wdl_rows["quality_mass"]
            smoothed_wdl = (wdl_counts + prior / 3.0) / (wdl_counts.sum(axis=1, keepdims=True) + prior)
            target_arrays["value_wdl"][start:stop] = smoothed_wdl
            wdl_distribution_sum += np.sum(smoothed_wdl, axis=0)
            target_arrays["value_occurrence_count"][start:stop] = quality_mass
            target_arrays["value_sample_weight"][start:stop] = candidate_quality * np.sqrt(value_count_rows / (value_count_rows + 1.0))

            local_game_positions = candidate_chunk.astype(np.uint64) - game_starts[game_ids]
            first_20_plies += int(np.count_nonzero(local_game_positions < 20))
            remaining = np.maximum(0, game_lengths[game_ids].astype(np.uint64) - local_game_positions - 1)
            target_arrays["moves_left_log"][start:stop] = np.log1p(remaining).astype(np.float32)
            chunk_records = binary_rows[candidate_chunk, :32]
            piece_counts = piece_count_lookup[chunk_records].sum(axis=1)
            feature_array["game"][start:stop] = game_ids
            feature_array["position"][start:stop] = candidate_positions[start:stop]
            feature_array["position_group"][start:stop] = candidate_position_ids.astype(np.uint32, copy=False)
            feature_array["bucket"][start:stop] = np.where(piece_counts >= 22, 0, np.where(piece_counts >= 12, 1, 2)).astype(np.uint8)
            feature_array["quality"][start:stop] = candidate_quality
            feature_array["rarity"][start:stop] = 1.0 / (1.0 + np.log1p(total_occurrence) / rarity_denominator)

    for array in target_arrays.values():
        array.flush()
        mmap = getattr(array, "_mmap", None)
        if mmap is not None:
            mmap.close()
    del array
    feature_array.flush()
    feature_mmap = getattr(feature_array, "_mmap", None)
    if feature_mmap is not None:
        feature_mmap.close()
    policy_mass_kept_mean = policy_mass_sum / max(1, row_count)
    for array in (candidate_positions, candidate_values, position_key_map, value_key_map):
        _close_memmap(array)
    return {"indices": candidate_path.name, "targets": target_paths, "sampler_features": feature_path.name}, {
        "pool_rows": row_count,
        "first_20_plies": first_20_plies,
        "unique_policy_positions": int(position_count),
        "unique_value_contexts": int(value_count),
        "observations_matching_pool": int(relevant_rows),
        "policy_replacements": int(policy_replacements),
        "policy_replacement_error_weight": float(policy_untracked_weight),
        "policy_mass_kept_mean": float(policy_mass_kept_mean),
        "policy_entropy_mean": float(policy_entropy_sum / max(1, row_count)),
        "policy_multi_move_fraction": float(policy_multi_move_rows / max(1, row_count)),
        "soft_score_mean": float(soft_score_sum / max(1, row_count)),
        "soft_score_positive_fraction": float(soft_score_nonzero_rows / max(1, row_count)),
        "soft_score_high_fraction": float(soft_score_high_rows / max(1, row_count)),
        "candidate_wdl_distribution_win_draw_loss": (wdl_distribution_sum / max(1, row_count)).tolist(),
    }


def _build_dataset(shards, config, dataset_id, settings, root, progress, worker_count,
                   memory_budget_bytes=_DEFAULT_MEMORY_BUDGET_BYTES):
    root.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(root / f"{dataset_id}.lock"))
    wait_seconds = 0
    while True:
        try:
            lock.acquire(timeout=1)
            break
        except Timeout:
            wait_seconds += 1
            if wait_seconds == 1:
                print(
                    "IL dataset | Waiting for another process building this dataset ID",
                    flush=True,
                )
    try:
        if wait_seconds:
            print(
                f"IL dataset | Build lock acquired after {wait_seconds}s",
                flush=True,
            )
        else:
            print("IL dataset | Build lock acquired", flush=True)
        return _build_dataset_locked(
            shards,
            config,
            dataset_id,
            settings,
            root,
            progress,
            worker_count,
            memory_budget_bytes=memory_budget_bytes,
        )
    finally:
        lock.release()


_BUILD_CHECKPOINT_SCHEMA = 1
_BUILD_MERGE_FILES = (
    "observations.bin",
    "repetitions.bin",
    "game_lengths.npy",
    "game_starts.npy",
    "game_keys.npy",
    "game_quality.npy",
)


def _build_checkpoint_context(dataset_id, shards):
    return {
        "checkpoint_schema": _BUILD_CHECKPOINT_SCHEMA,
        "dataset_id": str(dataset_id),
        "algorithm_version": int(_ALGORITHM_VERSION),
        "source_fingerprints": [str(item["fingerprint"]) for item in shards],
    }


def _build_checkpoint_dir(stage_dir):
    return Path(stage_dir) / ".checkpoints"


def _atomic_checkpoint_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf8") as stream:
        json.dump(payload, stream, indent=2, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def _ensure_build_checkpoint_dir(stage_dir, context):
    checkpoint_dir = _build_checkpoint_dir(stage_dir)
    if checkpoint_dir.resolve() != Path(stage_dir).resolve() / checkpoint_dir.name:
        raise RuntimeError(f"Invalid IL checkpoint path: {checkpoint_dir}")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    owner_path = checkpoint_dir / "owner.json"
    expected_owner = {
        "checkpoint_schema": context["checkpoint_schema"],
        "dataset_id": context["dataset_id"],
    }
    if owner_path.is_file():
        try:
            with owner_path.open("r", encoding="utf8") as stream:
                owner = json.load(stream)
        except (OSError, json.JSONDecodeError):
            owner = None
        if owner != expected_owner:
            raise RuntimeError(f"Refusing to reuse unrecognized IL checkpoint directory: {checkpoint_dir}")
    else:
        if any(path.name != "owner.json.tmp" for path in checkpoint_dir.iterdir()):
            raise RuntimeError(f"Refusing unowned IL checkpoint files in {checkpoint_dir}")
        (checkpoint_dir / "owner.json.tmp").unlink(missing_ok=True)
        _atomic_checkpoint_json(owner_path, expected_owner)
    return checkpoint_dir


def _checkpoint_file_record(stage_dir, relative_path, sync=False):
    stage_dir = Path(stage_dir)
    relative = Path(relative_path)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Invalid IL checkpoint output path: {relative_path}")
    path = stage_dir / relative
    if path.is_symlink() or not path.resolve().is_relative_to(stage_dir.resolve()):
        raise ValueError(f"IL build output escaped its work directory: {path}")
    if not path.is_file():
        raise FileNotFoundError(f"IL build output is missing before checkpoint: {path}")
    if sync:
        with path.open("r+b") as stream:
            os.fsync(stream.fileno())
    record = {"path": relative.as_posix(), "size_bytes": int(path.stat().st_size)}
    if path.suffix == ".npy":
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        try:
            record["shape"] = [int(value) for value in array.shape]
            record["dtype"] = array.dtype.str
            record["dtype_descr"] = (
                [list(field) for field in array.dtype.descr]
                if array.dtype.fields is not None else None
            )
        finally:
            mmap = getattr(array, "_mmap", None)
            if mmap is not None:
                mmap.close()
    return record


def _validate_checkpoint_file(stage_dir, record):
    try:
        relative = Path(record["path"])
        if relative.is_absolute() or ".." in relative.parts:
            return False
        stage = Path(stage_dir).resolve()
        path = stage / relative
        if path.is_symlink() or not path.resolve().is_relative_to(stage):
            return False
        if not path.is_file() or int(path.stat().st_size) != int(record["size_bytes"]):
            return False
        if "shape" not in record:
            return True
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        try:
            dtype_descr = (
                [list(field) for field in array.dtype.descr]
                if array.dtype.fields is not None else None
            )
            return (
                [int(value) for value in array.shape] == record["shape"]
                and array.dtype.str == record["dtype"]
                and dtype_descr == record.get("dtype_descr")
            )
        finally:
            mmap = getattr(array, "_mmap", None)
            if mmap is not None:
                mmap.close()
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _read_build_checkpoint(stage_dir, context, phase, expected_paths=None):
    path = _build_checkpoint_dir(stage_dir) / f"{phase}.json"
    try:
        with path.open("r", encoding="utf8") as stream:
            checkpoint = json.load(stream)
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(checkpoint, dict) or checkpoint.get("phase") != phase or any(
        checkpoint.get(key) != value for key, value in context.items()
    ):
        return None
    files = checkpoint.get("files")
    if not isinstance(files, list) or not files:
        return None
    paths = [record.get("path") for record in files if isinstance(record, dict)]
    if len(paths) != len(files) or not all(isinstance(item, str) for item in paths) or len(set(paths)) != len(paths):
        return None
    if expected_paths is not None and set(paths) != set(expected_paths):
        return None
    if not all(_validate_checkpoint_file(stage_dir, record) for record in files):
        return None
    return checkpoint


def _publish_build_checkpoint(stage_dir, context, phase, relative_paths, result):
    _ensure_build_checkpoint_dir(stage_dir, context)
    files = [
        _checkpoint_file_record(stage_dir, path, sync=True)
        for path in sorted(set(str(item) for item in relative_paths))
    ]
    checkpoint = {**context, "phase": phase, "files": files, "result": result}
    _atomic_checkpoint_json(_build_checkpoint_dir(stage_dir) / f"{phase}.json", checkpoint)
    return checkpoint


def _invalidate_build_checkpoints(stage_dir, *phases):
    checkpoint_dir = _build_checkpoint_dir(stage_dir)
    for phase in phases:
        path = checkpoint_dir / f"{phase}.json"
        if path.is_file():
            path.unlink()


def _remove_build_owned_split_scratch(stage_dir, *split_names):
    stage = Path(stage_dir).resolve()
    for split_name in (split_names or ("train", "val")):
        scratch = Path(stage_dir) / f".{split_name}_aggregate"
        if not scratch.exists():
            continue
        if scratch.is_symlink() or scratch.resolve() != stage / scratch.name:
            raise RuntimeError(f"Refusing to remove IL scratch outside the work directory: {scratch}")
        if scratch.is_dir():
            shutil.rmtree(scratch)


def _remove_owned_checkpoint_dir(directory, dataset_id):
    checkpoint_dir = Path(directory) / ".checkpoints"
    owner_path = checkpoint_dir / "owner.json"
    if (
        not checkpoint_dir.is_dir()
        or checkpoint_dir.is_symlink()
        or checkpoint_dir.resolve().parent != Path(directory).resolve()
        or not owner_path.is_file()
    ):
        return
    try:
        with owner_path.open("r", encoding="utf8") as stream:
            owner = json.load(stream)
    except (OSError, json.JSONDecodeError):
        return
    if owner == {
        "checkpoint_schema": _BUILD_CHECKPOINT_SCHEMA,
        "dataset_id": str(dataset_id),
    }:
        shutil.rmtree(checkpoint_dir)


def _checkpoint_array_matches(checkpoint, relative_path, shape, dtype):
    files = {item.get("path"): item for item in checkpoint.get("files", [])}
    record = files.get(str(relative_path).replace("\\", "/"))
    return bool(
        record is not None
        and record.get("shape") == [int(value) for value in shape]
        and record.get("dtype") == np.dtype(dtype).str
    )


def _load_or_aggregate_split(stage, context, binary_rows, repetition_rows,
                             game_lengths, game_starts, game_quality,
                             validation_games, included_games, split_name,
                             candidate_indices, candidate_path, policy_top_k,
                             history_positions, pool_rows, progress, worker_count,
                             memory_budget_bytes):
    checkpoint = _read_build_checkpoint(stage, context, split_name)
    result = (checkpoint or {}).get("result", {})
    payload = result.get("payload") if isinstance(result, dict) else None
    stats = result.get("stats") if isinstance(result, dict) else None
    expected_paths = None
    if isinstance(payload, dict) and isinstance(payload.get("targets"), dict):
        expected_paths = {
            str(payload.get("indices", "")),
            *(str(value) for value in payload["targets"].values()),
            str(payload.get("sampler_features", "")),
        }
    checkpoint_paths = {
        item["path"] for item in checkpoint["files"]
    } if checkpoint is not None else set()
    checkpoint_valid = bool(
        checkpoint is not None
        and expected_paths is not None
        and expected_paths == checkpoint_paths
        and payload.get("indices") == Path(candidate_path).name
        and isinstance(stats, dict)
        and int(stats.get("pool_rows", -1)) == int(pool_rows)
    )
    if checkpoint_valid:
        if progress is not None:
            progress.status(f"Resuming completed {split_name} aggregation ({pool_rows:,} rows)")
    else:
        _invalidate_build_checkpoints(stage, split_name)
        payload, stats = _aggregate_split(
            binary_rows, repetition_rows, game_lengths, game_starts, game_quality,
            validation_games, included_games, split_name, candidate_indices, candidate_path,
            stage, policy_top_k, history_positions,
            progress=progress,
            worker_count=worker_count,
            memory_budget_bytes=memory_budget_bytes,
        )
        payload_paths = [
            payload["indices"],
            *payload["targets"].values(),
            payload["sampler_features"],
        ]
        _publish_build_checkpoint(
            stage,
            context,
            split_name,
            payload_paths,
            {"payload": payload, "stats": stats},
        )
    _remove_build_owned_split_scratch(stage, split_name)
    return payload, stats


def _build_dataset_locked(shards, config, dataset_id, settings, root, progress, worker_count,
                          *, memory_budget_bytes=_DEFAULT_MEMORY_BUDGET_BYTES):
    dataset_dir = root / dataset_id
    if dataset_dir.exists():
        try:
            cached = open_curated_dataset(dataset_id, config)
            stats = cached.get("stats", {}) or {}
            train_rows = (stats.get("train_pool", {}) or {}).get("pool_rows")
            val_rows = (stats.get("validation_pool", {}) or {}).get("pool_rows")
            counts = (
                f", train={int(train_rows):,}, validation={int(val_rows):,}"
                if train_rows is not None and val_rows is not None else ""
            )
            print(f"IL dataset | Reusing cached dataset {dataset_id}{counts}", flush=True)
            _remove_owned_checkpoint_dir(dataset_dir, dataset_id)
            return cached
        except (FileNotFoundError, ValueError, KeyError, json.JSONDecodeError) as error:
            raise ValueError(
                f"Existing dataset path is incomplete or invalid and was preserved: {dataset_dir}"
            ) from error

    stage = root / f".{dataset_id}.build"
    if stage.resolve() != root.resolve() / stage.name:
        raise RuntimeError(f"Invalid IL work directory: {stage}")
    if stage.exists() and not stage.is_dir():
        raise RuntimeError(f"IL build checkpoint path is not a directory: {stage}")
    stage.mkdir(parents=True, exist_ok=True)
    context = _build_checkpoint_context(dataset_id, shards)
    _ensure_build_checkpoint_dir(stage, context)

    with _close_mmaps_when_build_fails():
        expected_rows = 0
        expected_games = 0
        for shard in shards:
            binary_size = Path(shard["binary_file"]).stat().st_size
            if binary_size % _RECORD_SIZE:
                raise ValueError(f"Compact shard has a partial position record: {shard['binary_file']}")
            expected_rows += binary_size // _RECORD_SIZE
            games = np.load(shard["games_file"], mmap_mode="r", allow_pickle=False)
            expected_games += len(games)
            mmap = getattr(games, "_mmap", None)
            if mmap is not None:
                mmap.close()

        merged_checkpoint = _read_build_checkpoint(
            stage, context, "merge", expected_paths=_BUILD_MERGE_FILES
        )
        merged_result = (merged_checkpoint or {}).get("result", {})
        merge_files = {item["path"]: item for item in (merged_checkpoint or {}).get("files", [])}
        merge_valid = bool(
            merged_checkpoint is not None
            and int(merged_result.get("total_rows", -1)) == expected_rows
            and int(merged_result.get("total_games", -1)) == expected_games
            and merge_files.get("observations.bin", {}).get("size_bytes") == expected_rows * _RECORD_SIZE
            and merge_files.get("repetitions.bin", {}).get("size_bytes") == expected_rows
            and _checkpoint_array_matches(merged_checkpoint, "game_lengths.npy", (expected_games,), np.uint32)
            and _checkpoint_array_matches(merged_checkpoint, "game_starts.npy", (expected_games,), np.uint64)
            and _checkpoint_array_matches(merged_checkpoint, "game_keys.npy", (expected_games,), np.uint64)
            and _checkpoint_array_matches(merged_checkpoint, "game_quality.npy", (expected_games,), np.float32)
        )
        if merge_valid:
            total_rows = expected_rows
            total_games = expected_games
            if progress is not None:
                progress.status(
                    f"Resuming completed PGN merge ({total_rows:,} positions, {total_games:,} games)"
                )
        else:
            _invalidate_build_checkpoints(stage, "merge", "candidates", "train", "val")
            _remove_build_owned_split_scratch(stage)
            total_rows, total_games = _merge_shards(shards, stage, progress=progress)
            if total_rows != expected_rows or total_games != expected_games:
                raise RuntimeError("Merged observation counts do not match the source shard metadata")
            _publish_build_checkpoint(
                stage,
                context,
                "merge",
                _BUILD_MERGE_FILES,
                {"total_rows": int(total_rows), "total_games": int(total_games)},
            )
        if total_rows == 0:
            raise ValueError("The supplied IL observation shards contain no usable positions")
        if total_rows > np.iinfo(np.uint32).max:
            raise ValueError("The curated IL row index exceeds the uint32 BinaryChessDataset limit")
        binary_rows = np.memmap(stage / "observations.bin", mode="r", dtype=np.uint8).reshape(-1, _RECORD_SIZE)
        repetition_rows = np.memmap(stage / "repetitions.bin", mode="r", dtype=np.uint8)
        game_lengths = np.load(stage / "game_lengths.npy", mmap_mode="r", allow_pickle=False)
        game_starts = np.load(stage / "game_starts.npy", mmap_mode="r", allow_pickle=False)
        game_quality = np.load(stage / "game_quality.npy", mmap_mode="r", allow_pickle=False)
        train_indices_path = stage / "train_indices.npy"
        val_indices_path = stage / "val_indices.npy"
        candidate_paths = (
            "train_indices.npy",
            "val_indices.npy",
            ".checkpoints/validation_games.npy",
            ".checkpoints/included_games.npy",
        )
        candidate_checkpoint = _read_build_checkpoint(
            stage, context, "candidates", expected_paths=candidate_paths
        )
        candidate_result = (candidate_checkpoint or {}).get("result", {})
        candidate_counts_match = bool(
            candidate_checkpoint is not None
            and _checkpoint_array_matches(
                candidate_checkpoint,
                ".checkpoints/validation_games.npy",
                (total_games,),
                np.bool_,
            )
            and _checkpoint_array_matches(
                candidate_checkpoint,
                ".checkpoints/included_games.npy",
                (total_games,),
                np.bool_,
            )
            and int(candidate_result.get("train_pool_count", -1)) >= 0
            and int(candidate_result.get("val_pool_count", -1)) >= 0
            and _checkpoint_array_matches(
                candidate_checkpoint,
                "train_indices.npy",
                (int(candidate_result.get("train_pool_count", -1)),),
                np.uint32,
            )
            and _checkpoint_array_matches(
                candidate_checkpoint,
                "val_indices.npy",
                (int(candidate_result.get("val_pool_count", -1)),),
                np.uint32,
            )
        )
        if candidate_counts_match:
            validation_games = np.load(
                _build_checkpoint_dir(stage) / "validation_games.npy",
                mmap_mode="r",
                allow_pickle=False,
            )
            included_games = np.load(
                _build_checkpoint_dir(stage) / "included_games.npy",
                mmap_mode="r",
                allow_pickle=False,
            )
            train_rows = int(
                np.sum(game_lengths, where=~validation_games & included_games, dtype=np.uint64)
            )
            val_rows = int(
                np.sum(game_lengths, where=validation_games & included_games, dtype=np.uint64)
            )
            train_target = min(train_rows, int(settings["candidate_pool_target"]))
            val_target = min(val_rows, int(settings["validation_positions"]))
            candidate_counts_match = (
                int(candidate_result.get("train_rows", -1)) == train_rows
                and int(candidate_result.get("val_rows", -1)) == val_rows
                and int(candidate_result.get("train_target", -1)) == train_target
                and int(candidate_result.get("val_target", -1)) == val_target
            )
            if not candidate_counts_match:
                for array in (validation_games, included_games):
                    mmap = getattr(array, "_mmap", None)
                    if mmap is not None:
                        mmap.close()
                del validation_games, included_games

        if candidate_counts_match:
            duplicate_games = int(candidate_result["duplicate_games"])
            train_pool_count = int(candidate_result["train_pool_count"])
            val_pool_count = int(candidate_result["val_pool_count"])
            val_overlap_dropped = int(candidate_result["val_overlap_dropped"])
            soft_prepass_stats = candidate_result["soft_prepass_stats"]
            bloom_bytes = int(candidate_result["bloom_bytes"])
            bloom_hashes = int(candidate_result["bloom_hashes"])
            bloom_fpr = float(candidate_result["bloom_fpr"])
            if progress is not None:
                progress.status(
                    f"Resuming completed candidate selection (train={train_pool_count:,}, "
                    f"validation={val_pool_count:,})"
                )
        else:
            _invalidate_build_checkpoints(stage, "candidates", "train", "val")
            _remove_build_owned_split_scratch(stage)
            _remove_candidate_index_buffers(stage)
            if progress is not None:
                progress.start("Assign stable train/validation splits and identify duplicate games", 1, "operation")
            game_keys = np.load(stage / "game_keys.npy", mmap_mode="r", allow_pickle=False)
            validation_games = _game_split_flags(game_keys, settings["validation_fraction"])
            first_game_rows = np.unique(game_keys, return_index=True)[1]
            included_games = np.zeros(total_games, dtype=bool)
            included_games[first_game_rows] = True
            duplicate_games = total_games - len(first_game_rows)
            del first_game_rows
            game_keys._mmap.close()
            del game_keys
            if progress is not None:
                progress.advance(1)
                progress.finish(
                    f"{total_games - duplicate_games:,} unique games; {duplicate_games:,} duplicate trajectories"
                )

            train_rows = int(
                np.sum(game_lengths, where=~validation_games & included_games, dtype=np.uint64)
            )
            val_rows = int(
                np.sum(game_lengths, where=validation_games & included_games, dtype=np.uint64)
            )
            train_target = min(train_rows, int(settings["candidate_pool_target"]))
            val_target = min(val_rows, int(settings["validation_positions"]))
            _atomic_save_npy(
                _build_checkpoint_dir(stage) / "validation_games.npy",
                validation_games.astype(np.bool_, copy=False),
            )
            _atomic_save_npy(
                _build_checkpoint_dir(stage) / "included_games.npy",
                included_games.astype(np.bool_, copy=False),
            )
            print(
                "IL dataset | Candidate targets: "
                f"train up to {train_target:,}, validation up to {val_target:,}; "
                "actual counts may be lower after deduplication and leakage checks",
                flush=True,
            )
            soft_reserve, soft_prepass_stats = _soft_support_reserve(
                binary_rows,
                repetition_rows,
                game_quality,
                included_games,
                validation_games,
                train_rows,
                int(train_target * settings["soft_reserve_fraction"]),
                settings["soft_prepass_rows"],
                game_starts=game_starts,
                progress=progress,
            )
            candidate_passes = {"train": [], "val": []}
            train_indices, _, _ = _write_candidate_pool(
                binary_rows, repetition_rows, game_lengths, game_quality, validation_games, included_games,
                None, "train", train_target, settings["candidate_oversample"], settings["history_positions"],
                reserve_indices=soft_reserve,
                progress=progress,
                worker_count=worker_count,
                game_starts=game_starts,
                return_hashes=False,
                scratch_dir=stage,
                selection_passes=candidate_passes["train"],
            )
            train_pool_count = len(train_indices)
            if progress is not None:
                progress.start("Write train candidate index", 1, "file")
            _atomic_save_npy(train_indices_path, train_indices.astype(np.uint32, copy=False))
            _close_candidate_index_buffer(train_indices)
            del train_indices, soft_reserve
            if progress is not None:
                progress.finish(f"{train_pool_count:,} candidates")

            bloom, _ = _bloom_from_training(
                binary_rows, repetition_rows, game_lengths, validation_games, included_games,
                int(settings["leakage_bloom_bytes"]), progress=progress,
                worker_count=worker_count,
            )
            val_indices, _, val_overlap_dropped = _write_candidate_pool(
                binary_rows, repetition_rows, game_lengths, game_quality, validation_games, included_games,
                bloom, "val", val_target, settings["candidate_oversample"], settings["history_positions"],
                progress=progress,
                worker_count=worker_count,
                game_starts=game_starts,
                return_hashes=False,
                scratch_dir=stage,
                selection_passes=candidate_passes["val"],
            )
            bloom_bytes = len(bloom.data)
            bloom_hashes = bloom.hashes
            bloom_fpr = bloom.estimated_false_positive_rate(train_rows)
            del bloom, _

            val_pool_count = len(val_indices)
            if progress is not None:
                progress.start("Write validation candidate index", 1, "file")
            _atomic_save_npy(val_indices_path, val_indices.astype(np.uint32, copy=False))
            _close_candidate_index_buffer(val_indices)
            del val_indices
            if progress is not None:
                progress.finish(f"{val_pool_count:,} candidates")
            candidate_result = {
                "duplicate_games": int(duplicate_games),
                "train_rows": int(train_rows),
                "val_rows": int(val_rows),
                "train_target": int(train_target),
                "val_target": int(val_target),
                "train_pool_count": int(train_pool_count),
                "val_pool_count": int(val_pool_count),
                "val_overlap_dropped": int(val_overlap_dropped),
                "candidate_passes": candidate_passes,
                "soft_prepass_stats": soft_prepass_stats,
                "bloom_bytes": int(bloom_bytes),
                "bloom_hashes": int(bloom_hashes),
                "bloom_fpr": float(bloom_fpr),
            }
            _publish_build_checkpoint(
                stage,
                context,
                "candidates",
                candidate_paths,
                candidate_result,
            )

        train_indices = np.load(train_indices_path, mmap_mode="r", allow_pickle=False)
        train_payload, train_stats = _load_or_aggregate_split(
            stage, context, binary_rows, repetition_rows, game_lengths, game_starts,
            game_quality, validation_games, included_games, "train", train_indices,
            train_indices_path, settings["policy_top_k"], settings["history_positions"],
            train_pool_count, progress, worker_count, memory_budget_bytes,
        )
        train_indices._mmap.close()
        del train_indices

        val_indices = np.load(val_indices_path, mmap_mode="r", allow_pickle=False)
        val_payload, val_stats = _load_or_aggregate_split(
            stage, context, binary_rows, repetition_rows, game_lengths, game_starts,
            game_quality, validation_games, included_games, "val", val_indices,
            val_indices_path, settings["policy_top_k"], settings["history_positions"],
            val_pool_count, progress, worker_count, memory_budget_bytes,
        )
        val_indices._mmap.close()
        del val_indices

        early_game_lengths = np.minimum(game_lengths, 20)
        train_first_20_plies = int(np.sum(
            early_game_lengths, where=~validation_games & included_games, dtype=np.uint64,
        ))
        validation_first_20_plies = int(np.sum(
            early_game_lengths, where=validation_games & included_games, dtype=np.uint64,
        ))
        del early_game_lengths
        raw_validation_positions = int(np.sum(game_lengths, where=validation_games, dtype=np.uint64))
        skipped_other, skipped_unknown = (
            sum(int(shard[name]) for shard in shards) if all(name in shard for shard in shards) else None
            for name in ("games_skipped", "games_skipped_unknown")
        )
        stats = {
            "raw_positions": int(total_rows),
            "raw_train_positions": int(total_rows) - raw_validation_positions,
            "raw_validation_positions": raw_validation_positions,
            "raw_games": int(total_games),
            "games_skipped_during_extraction": (
                skipped_other + skipped_unknown if skipped_other is not None and skipped_unknown is not None else None
            ),
            "games_skipped_missing_result": skipped_unknown,
            "duplicate_trajectory_games_excluded": int(duplicate_games),
            "candidate_passes": candidate_result.get("candidate_passes"),
            "train_positions": int(train_rows),
            "validation_positions_before_overlap_filter": int(val_rows),
            "train_first_20_plies": train_first_20_plies,
            "validation_first_20_plies": validation_first_20_plies,
            "train_games": int(np.count_nonzero(~validation_games & included_games)),
            "validation_games": int(np.count_nonzero(validation_games & included_games)),
            "train_pool": train_stats,
            "soft_support_prepass": soft_prepass_stats,
            "soft_reserve_fraction": settings["soft_reserve_fraction"],
            "validation_pool": {**val_stats, "overlap_candidates_dropped": int(val_overlap_dropped)},
            "position_overlap_bloom_bytes": int(bloom_bytes),
            "position_overlap_bloom_hashes": int(bloom_hashes),
            "position_overlap_bloom_estimated_false_positive_rate": float(bloom_fpr),
            "train_pool_target_attainment": (
                train_pool_count / max(1, int(settings["candidate_pool_target"]))
            ),
            "train_pool_requested": int(settings["candidate_pool_target"]),
            "train_pool_attainable": int(train_rows),
            "train_pool_projected_mean_exposure": (
                float(settings["epoch_positions"]) * float(settings["planned_total_epochs"])
                / max(1, train_pool_count)
            ),
            "validation_pool_target_attainment": val_pool_count / max(1, val_target),
        }
        manifest = {
            "dataset_id": dataset_id,
            "algorithm_version": _ALGORITHM_VERSION,
            "status": "complete",
            "settings": settings,
            "sources": [{"fingerprint": item["fingerprint"], "binary_file": item["binary_file"]} for item in shards],
            "binary_file": "observations.bin",
            "repetition_file": "repetitions.bin",
            "game_lengths": "game_lengths.npy",
            "train": train_payload,
            "val": val_payload,
            "stats": stats,
        }
        manifest_path = stage / "manifest.json"
        if progress is not None:
            progress.start("Write manifest and publish immutable dataset", 1, "operation")
        with manifest_path.open("w", encoding="utf8") as stream:
            json.dump(manifest, stream, indent=2, sort_keys=True)
            stream.flush()
            os.fsync(stream.fileno())

        for mmap_value in (binary_rows, repetition_rows):
            mmap = getattr(mmap_value, "_mmap", None)
            if mmap is not None:
                mmap.close()
        for mmap_value in (game_lengths, game_starts, game_quality, validation_games, included_games):
            mmap = getattr(mmap_value, "_mmap", None)
            if mmap is not None:
                mmap.close()
        del binary_rows, repetition_rows, game_lengths, game_starts, game_quality
        del validation_games, included_games
        _remove_build_owned_split_scratch(stage)
        os.replace(stage, dataset_dir)
        _remove_owned_checkpoint_dir(dataset_dir, dataset_id)
        if progress is not None:
            progress.advance(1)
            progress.finish("immutable dataset published")

    completed = open_curated_dataset(dataset_id, config)
    print(
        "IL dataset | Dataset ready: "
        f"{dataset_id}, train={train_pool_count:,}, validation={val_pool_count:,}",
        flush=True,
    )
    return completed


def curate_observations(shards, config):
    """Build or open the configured immutable curated IL dataset.

    Args:
        shards: Extractor shard records. Each record points to compact `.bin`,
            repetition sidecar and structured `.npy` game ranges.
        config: Full application config with a ``data.il_dataset`` section.
    """
    cur_cfg = _curation_config(config)
    requested_id = cur_cfg.get("dataset_id")
    if requested_id:
        return open_curated_dataset(requested_id, config)

    resolved_shards = _resolve_shard_paths(list(shards or []))
    if not resolved_shards:
        raise ValueError("No IL observation shards were supplied and no dataset_id was configured")

    pool_plan = resolve_curated_pool_plan(
        config,
        ((config or {}).get("imitation_learning", {}) or {}).get("epochs", 1),
    )
    settings = {
        **pool_plan,
        "policy_top_k": min(32, max(1, int(cur_cfg.get("policy_top_k", 16)))),
        "candidate_oversample": min(4.0, max(1.1, float(cur_cfg.get("candidate_oversample", 1.75)))),
        "soft_reserve_fraction": min(0.30, max(0.0, float(cur_cfg.get("soft_reserve_fraction", 0.15)))),
        "soft_prepass_rows": min(_SOFT_PREPASS_MAX_ROWS, max(100_000, int(cur_cfg.get("soft_prepass_rows", 2_000_000)))),
        "leakage_bloom_bytes": min(1024 * 1024 * 1024, max(8 * 1024 * 1024, int(cur_cfg.get("leakage_bloom_bytes", 256 * 1024 * 1024)))),
        "history_positions": max(0, int(cur_cfg.get("history_positions", 4))),
    }
    dataset_id = _build_identity(resolved_shards, settings)
    try:
        memory_budget_gib = float(cur_cfg.get("memory_budget_gib", 8))
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("data.il_dataset.memory_budget_gib must be a finite number of at least 1") from error
    if not math.isfinite(memory_budget_gib) or memory_budget_gib < 1:
        raise ValueError("data.il_dataset.memory_budget_gib must be a finite number of at least 1")
    memory_budget_bytes = int(memory_budget_gib * 1024**3)
    worker_count = min(_resolve_curation_threads(cur_cfg), max(1, memory_budget_bytes // (512 * 1024**2)))
    print(
        "IL dataset | Preparing shared candidate pool: "
        f"sources={len(resolved_shards)}, "
        f"raw positions={sum(int(item.get('total_positions', 0)) for item in resolved_shards):,}, "
        f"train target={settings['candidate_pool_target']:,}, "
        f"validation cap={settings['validation_positions']:,}, "
        f"working memory budget={memory_budget_gib:g} GiB, curation CPU budget={worker_count} "
        f"(candidate ranking≤{_resolve_selection_threads(worker_count)}, "
        f"train aggregation≤{min(worker_count, _AGGREGATE_MAX_WORKERS)}, "
        "validation scan=1), "
        f"dataset={dataset_id}",
        flush=True,
    )
    with closing(BuildProgress()) as progress:
        return _build_dataset(
            resolved_shards,
            config,
            dataset_id,
            settings,
            _dataset_root(config),
            progress,
            worker_count,
            memory_budget_bytes=memory_budget_bytes,
        )

