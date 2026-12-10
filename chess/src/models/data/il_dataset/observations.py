"""Persistent, full-mainline observation shards for the shared IL dataset."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import bulletchess.pgn as native_pgn
import numpy as np
from filelock import FileLock

from .progress import BuildProgress


EXTRACTOR_VERSION = "v10-observations-v2-native"
POSITION_SIZE = 52
_SOURCE_PROGRESS_GAME_INTERVAL = 10_000
_SOURCE_PROGRESS_INTERVAL_SECONDS = 15.0
_PGN_ERROR_SEPARATOR = ": Error When Parsing PGN: "
_PGN_MOVETEXT_ERRORS = (
    "Too many moves in game, can only store ",
    "Could not read move for the position ",
)
# The typo matches the diagnostic emitted by bulletchess 0.4.0.
_PGN_EXPECTED_TAG_ERROR = "Expected a tag pair begninning with [, got "
_PGN_RESULTS = {"`1-0`", "`0-1`", "`1/2-1/2`", "`*`"}
_TIME_CONTROL = re.compile(r"(?:\d+/)?(\d+)(?:\+(\d+))?")
_GAME_DTYPE = np.dtype([
    ("key", "<u8"), ("start", "<u8"), ("stop", "<u8"), ("quality", "<f4")
])
_GAME_ROW = struct.Struct("<QQQf")
_MERGE_CHUNK_ROWS = 1_000_000
_MIN_PGN_RANGE_BYTES = 16 * 1024 * 1024
_TARGET_PGN_RANGES_PER_WORKER = 4


def _file_identity(path: Path) -> dict:
    stat = path.stat()
    digest = hashlib.sha256()
    with path.open("rb") as source:
        digest.update(source.read(1024 * 1024))
        if stat.st_size > 1024 * 1024:
            source.seek(max(0, stat.st_size - 1024 * 1024))
            digest.update(source.read(1024 * 1024))
    return {
        "path": str(path.resolve()),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
        "edge_sha256": digest.hexdigest(),
    }


def _source_fingerprint(identity: dict, max_games: int) -> str:
    payload = {
        "extractor": EXTRACTOR_VERSION,
        "position_size": POSITION_SIZE,
        "max_games": int(max_games),
        "source": identity,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _header_int(game, tag: str):
    try:
        return int(game[tag] or "")
    except (TypeError, ValueError):
        return None


def _time_score(time_control: str | None) -> float:
    if not time_control:
        return 0.4
    match = _TIME_CONTROL.match(str(time_control).strip())
    if match is None:
        return 0.4
    base_seconds = int(match.group(1))
    increment_seconds = int(match.group(2) or 0)
    effective_seconds = min(3600, max(0, base_seconds + 30 * increment_seconds))
    return min(1.0, math.log1p(effective_seconds) / math.log1p(3600.0))


def _game_quality(game, result_known: bool) -> float:
    ratings = [
        value for tag in ("WhiteElo", "BlackElo")
        if (value := _header_int(game, tag)) is not None and 100 <= value <= 4000
    ]
    rating_score = (
        min(1.0, max(0.0, (sum(ratings) / len(ratings) - 800.0) / 2000.0))
        if ratings else 0.35
    )
    return float(
        min(1.0, max(0.0,
            0.75 * rating_score
            + 0.20 * _time_score(game["TimeControl"])
            + 0.05 * float(result_known)
        ))
    )


def _canonical_game_key(starting_fen: str, moves) -> int:
    fen_fields = starting_fen.split()
    initial_state = " ".join(fen_fields[:4])
    payload = initial_state + "\n" + " ".join(move.uci() for move in moves)
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "little")


def _repetition_key(board, compact_board):
    """Build an exact repetition identity from the already packed board."""
    from src.game import backend as chess

    ep_square = board.en_passant_square
    ep_index = 255
    if ep_square is not None:
        destination = chess.square_index(ep_square)
        source_offsets = (-9, -7) if board.turn == chess.WHITE else (7, 9)
        pawn_mask = int(board[board.turn, chess.PAWN])
        candidate_mask = 0
        for offset in source_offsets:
            source = destination + offset
            if 0 <= source < 64 and abs((source & 7) - (destination & 7)) == 1:
                candidate_mask |= 1 << source
        if pawn_mask & candidate_mask:
            for move in chess.legal_moves(board):
                if chess.is_en_passant(board, move):
                    ep_index = destination
                    break

    turn = int(board.turn == chess.WHITE)
    return compact_board[:33] + bytes((turn, ep_index))


def _extract_game(game, game_id: int):
    from src.game import backend as chess
    from src.models.data.se_cnn_v9.helpers import (
        compute_discounted_outcome,
        move_to_index,
        pack_position_data,
        board_to_compact,
    )

    variant = (game["Variant"] or "standard").strip().casefold()
    if variant not in {"standard", "chess"}:
        return None, "unsupported_variant"

    result = str(game.result)
    if result not in {"1-0", "0-1", "1/2-1/2"}:
        return None, "unknown_result"

    board = chess.copy_board(game.starting_board)
    moves = game.moves
    if not moves:
        return None, "empty_game"

    initial_fen = chess.board_fen(board)
    move_index = max(
        0,
        (int(board.fullmove_number) - 1) * 2
        + int(board.turn == chess.BLACK),
    )
    if move_index + len(moves) > 65535:
        return None, "move_index_overflow"

    setup_fen = game["FEN"]
    repetition_known = not bool(setup_fen)
    white_elo = _header_int(game, "WhiteElo") or 0
    black_elo = _header_int(game, "BlackElo") or 0
    white_outcome = compute_discounted_outcome(result, chess.WHITE)
    black_outcome = compute_discounted_outcome(result, chess.BLACK)
    seen = {}
    records = bytearray()
    repetitions = bytearray()

    for move in moves:
        compact_board = board_to_compact(board)
        if repetition_known:
            repetition_key = _repetition_key(board, compact_board)
            prior_count = seen.get(repetition_key, 0)
            seen[repetition_key] = prior_count + 1
        else:
            prior_count = None
        piece = board[move.origin]
        if piece is None:
            return None, "invalid_move"
        is_pawn_move = piece.piece_type == chess.PAWN
        is_capture = chess.is_capture(board, move)
        castling_before = board.castling_rights
        policy_index = move_to_index(move, board)
        outcome = white_outcome if board.turn == chess.WHITE else black_outcome
        actor_elo = white_elo if board.turn == chess.WHITE else black_elo
        records.extend(
            pack_position_data(
                board,
                game_id,
                move_index,
                policy_index,
                outcome,
                actor_elo=actor_elo,
                compact_board=compact_board,
            )
        )
        repetitions.append(255 if prior_count is None else min(2, prior_count))

        chess.apply_move(board, move)
        castling_rights_lost = board.castling_rights != castling_before
        if is_pawn_move or is_capture or castling_rights_lost:
            seen.clear()
            repetition_known = True
        move_index += 1

    if len(records) != len(moves) * POSITION_SIZE:
        raise ValueError(f"Native PGN move count changed while encoding game {game_id}")
    game_key = _canonical_game_key(initial_fen, moves)
    return (bytes(records), bytes(repetitions), game_key, _game_quality(game, True)), None


def _manifest_path(root: Path, source_name: str, fingerprint: str) -> Path:
    return root / source_name / f"{fingerprint}.json"


def _cached_shard(manifest_path: Path, expected_fingerprint: str):
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("fingerprint") != expected_fingerprint:
            return None
        directory = manifest_path.parent
        binary = directory / manifest["binary_name"]
        repetition = directory / manifest["repetition_name"]
        games_file = directory / manifest["games_name"]
        rows = int(manifest["total_positions"])
        count = int(manifest["game_count"])
        if binary.stat().st_size != rows * POSITION_SIZE or repetition.stat().st_size != rows:
            return None
        games = np.load(games_file, mmap_mode="r", allow_pickle=False)
        if len(games) != count:
            return None
        if count and (int(games[0]["start"]) != 0 or int(games[-1]["stop"]) != rows):
            return None
        return {
            "binary_file": str(binary),
            "repetition_file": str(repetition),
            "games_file": str(games_file),
            "fingerprint": expected_fingerprint,
            "source_file": manifest["source_file"],
            "position_size": POSITION_SIZE,
            "total_positions": rows,
            "game_count": count,
            "games_skipped": int(manifest.get("games_skipped", 0)),
            "games_skipped_unknown": int(manifest.get("games_skipped_unknown", 0)),
            "cache_reused": True,
        }
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        return None


def _atomic_json(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as target:
            json.dump(payload, target, sort_keys=True, separators=(",", ":"))
            target.flush()
            os.fsync(target.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def _build_source_shard(source_path: str, output_root: str, max_games: int, identity=None,
                        *, show_progress: bool = True):
    from src.game import backend as chess
    from src.models.data.se_cnn_v9.helpers import get_position_size

    source_path = Path(source_path).resolve()
    root = Path(output_root)
    identity = identity if identity is not None else _file_identity(source_path)
    fingerprint = _source_fingerprint(identity, max_games)
    source_name = hashlib.sha256(str(source_path).encode("utf-8")).hexdigest()[:20]
    directory = root / source_name
    manifest_path = _manifest_path(root, source_name, fingerprint)
    lock_path = Path(str(manifest_path) + ".lock")
    with FileLock(str(lock_path)):
        cached = _cached_shard(manifest_path, fingerprint)
        if cached is not None:
            return cached

        position_size = get_position_size(history_positions=0)
        if position_size != POSITION_SIZE:
            raise RuntimeError(
                f"The compact position record changed to {position_size} bytes. "
                "Update the v10 observation format before using this extractor."
            )
        directory.mkdir(parents=True, exist_ok=True)
        binary_name = f"{fingerprint}.bin"
        repetition_name = f"{fingerprint}.repetition.bin"
        games_name = f"{fingerprint}.games.npy"
        binary_final = directory / binary_name
        repetition_final = directory / repetition_name
        games_final = directory / games_name
        temp_binary = directory / f".{fingerprint}.building.bin"
        temp_repetition = directory / f".{fingerprint}.building.repetition.bin"
        temp_games = directory / f".{fingerprint}.building.games.npy"
        temp_game_rows = directory / f".{fingerprint}.building.games"
        total_positions = 0
        game_count = 0
        games_skipped = 0
        games_skipped_unknown = 0
        skipped_movetext_error = None
        started = time.monotonic()
        last_progress = started
        if show_progress:
            print(
                f"PGN source started: {source_path.name} "
                f"({identity['size'] / (1024 * 1024):.1f} MiB, pid={os.getpid()})",
                flush=True,
            )

        try:
            with (
                native_pgn.PGNFile.open(str(source_path)) as pgn,
                temp_binary.open("wb") as binary,
                temp_repetition.open("wb") as repetitions,
                temp_game_rows.open("wb") as game_rows,
            ):
                while max_games <= 0 or game_count + games_skipped + games_skipped_unknown < max_games:
                    try:
                        game = pgn.next_game()
                    except ValueError as exc:
                        message = str(exc)
                        _, _, detail = message.rpartition(_PGN_ERROR_SEPARATOR)
                        if message == skipped_movetext_error:
                            raise  # The native reader did not advance.
                        if detail.startswith(_PGN_MOVETEXT_ERRORS):
                            games_skipped += 1
                            skipped_movetext_error = message
                            continue
                        if (skipped_movetext_error is not None
                                and detail.startswith(_PGN_EXPECTED_TAG_ERROR)):
                            # The native reader consumes one remaining movetext token
                            # per failed read until it reaches the next game's tags.
                            token = detail.removeprefix(_PGN_EXPECTED_TAG_ERROR)
                            skipped_movetext_error = None if token in _PGN_RESULTS else message
                            continue
                        raise
                    skipped_movetext_error = None
                    if game is None:
                        break
                    extracted, reason = _extract_game(game, game_count)
                    if extracted is None:
                        if reason == "unknown_result":
                            games_skipped_unknown += 1
                        else:
                            games_skipped += 1
                    else:
                        record_bytes, repetition_bytes, game_key, quality = extracted
                        count = len(record_bytes) // POSITION_SIZE
                        binary.write(record_bytes)
                        repetitions.write(repetition_bytes)
                        game_rows.write(_GAME_ROW.pack(
                            game_key, total_positions, total_positions + count, quality,
                        ))
                        total_positions += count
                        game_count += 1

                    processed_games = game_count + games_skipped + games_skipped_unknown
                    if processed_games % _SOURCE_PROGRESS_GAME_INTERVAL == 0:
                        now = time.monotonic()
                        elapsed = now - started
                        if show_progress and now - last_progress >= _SOURCE_PROGRESS_INTERVAL_SECONDS:
                            print(
                                f"PGN source progress: {source_path.name}; "
                                f"games read={processed_games:,}, "
                                f"positions encoded={total_positions:,}, "
                                f"elapsed={elapsed / 60.0:.1f} min, "
                                f"rate={processed_games / max(elapsed, 1e-6):,.0f} games/s",
                                flush=True,
                            )
                            last_progress = now

                for output in (binary, repetitions, game_rows):
                    output.flush()
                    os.fsync(output.fileno())

            game_rows = (
                np.memmap(temp_game_rows, dtype=_GAME_DTYPE, mode="r", shape=(game_count,))
                if game_count else np.empty((0,), dtype=_GAME_DTYPE)
            )
            with temp_games.open("wb") as output:
                np.save(output, game_rows, allow_pickle=False)
                output.flush()
                os.fsync(output.fileno())
            del game_rows
            os.replace(temp_binary, binary_final)
            os.replace(temp_repetition, repetition_final)
            os.replace(temp_games, games_final)
            manifest = {
                "format": EXTRACTOR_VERSION,
                "fingerprint": fingerprint,
                "source_file": str(source_path),
                "source_identity": identity,
                "position_size": POSITION_SIZE,
                "total_positions": total_positions,
                "game_count": game_count,
                "games_skipped": games_skipped,
                "games_skipped_unknown": games_skipped_unknown,
                "binary_name": binary_name,
                "repetition_name": repetition_name,
                "games_name": games_name,
                "quality_method": "0.75 * clipped((mean valid Elo - 800) / 2000) + 0.20 * log-scaled effective time control + 0.05 * known result; missing Elo uses 0.35 and missing time control uses 0.40",
                "repetition_format": "u8_prior_occurrences_v1, 255 means unknown prehistory",
                "pgn_parser": "bulletchess native PGNFile",
            }
            _atomic_json(manifest_path, manifest)
        finally:
            for path in (temp_binary, temp_repetition, temp_games, temp_game_rows):
                path.unlink(missing_ok=True)

        return {
            "binary_file": str(binary_final),
            "repetition_file": str(repetition_final),
            "games_file": str(games_final),
            "fingerprint": fingerprint,
            "source_file": str(source_path),
            "position_size": POSITION_SIZE,
            "total_positions": total_positions,
            "game_count": game_count,
            "games_skipped": games_skipped,
            "games_skipped_unknown": games_skipped_unknown,
            "cache_reused": False,
        }


def _build_source_indexed_task(args):
    index, path, root, limit, identity = args
    return index, _build_source_shard(
        path, root, limit, identity, show_progress=False,
    ), os.getpid()


def _build_source_range_task(args):
    """Materialize and extract one exact, game-aligned range in a worker."""
    source_index, part_index, source_path, start, stop, stage_root = args
    from src.models.data.il_dataset.pgn_ranges import materialize_pgn_range

    source_path = Path(source_path).resolve()
    part_root = Path(stage_root) / f"part-{part_index:05d}"
    part_root.mkdir(parents=True, exist_ok=True)
    part_size = int(stop) - int(start)
    source_size = source_path.stat().st_size
    materialized_path = None
    try:
        if start == 0 and stop == source_size:
            parse_path = source_path
        else:
            parse_path = part_root / "source-range.pgn"
            materialized_path = parse_path
            materialize_pgn_range(source_path, start, stop, parse_path)
        # Reuse the native parser, extractor and shard writer. The temporary
        # root is unique to this build, so each range owns its outputs/cache.
        result = _build_source_shard(
            str(parse_path),
            str(part_root / "shard-cache"),
            0,
            show_progress=False,
        )
    finally:
        if materialized_path is not None:
            materialized_path.unlink(missing_ok=True)
    return source_index, part_index, int(start), int(stop), result, part_size, os.getpid()


def _plan_source_ranges_task(args):
    source_index, source_path, target_bytes = args
    from src.models.data.il_dataset.pgn_ranges import plan_pgn_ranges

    return source_index, plan_pgn_ranges(source_path, target_bytes)


def _merge_source_ranges(source_path: str, output_root: str, identity: dict,
                         parts: list[dict], stage_root: Path, progress=None):
    """Merge ordered range shards into the unchanged immutable source format."""
    from src.models.data.se_cnn_v9.helpers import get_position_size

    source_path = Path(source_path).resolve()
    root = Path(output_root)
    max_games = 0
    fingerprint = _source_fingerprint(identity, max_games)
    source_name = hashlib.sha256(str(source_path).encode("utf-8")).hexdigest()[:20]
    directory = root / source_name
    manifest_path = _manifest_path(root, source_name, fingerprint)
    lock_path = Path(str(manifest_path) + ".lock")
    position_size = get_position_size(history_positions=0)
    if position_size != POSITION_SIZE:
        raise RuntimeError(
            f"The compact position record changed to {position_size} bytes. "
            "Update the v10 observation format before using this extractor."
        )

    binary_name = f"{fingerprint}.bin"
    repetition_name = f"{fingerprint}.repetition.bin"
    games_name = f"{fingerprint}.games.npy"
    binary_final = directory / binary_name
    repetition_final = directory / repetition_name
    games_final = directory / games_name
    temp_binary = stage_root / "merged.bin"
    temp_repetition = stage_root / "merged.repetition.bin"
    temp_games = stage_root / "merged.games.npy"
    total_game_count = sum(int(part["result"]["game_count"]) for part in parts)
    games_skipped = sum(int(part["result"].get("games_skipped", 0)) for part in parts)
    games_skipped_unknown = sum(
        int(part["result"].get("games_skipped_unknown", 0)) for part in parts
    )
    if total_game_count > (1 << 32):
        raise ValueError("The source shard exceeds the uint32 game ID range")
    total_positions = 0
    game_cursor = 0
    game_id_dtype = np.dtype({
        "names": ["game_id"],
        "formats": ["<u4"],
        "offsets": [38],
        "itemsize": POSITION_SIZE,
    })
    merge_chunk_bytes = _MERGE_CHUNK_ROWS * POSITION_SIZE

    ordered_parts = sorted(parts, key=lambda item: int(item["start"]))
    expected_positions = sum(int(part["result"]["total_positions"]) for part in ordered_parts)
    expected_start = 0
    for part in ordered_parts:
        if int(part["start"]) != expected_start or int(part["stop"]) < expected_start:
            raise RuntimeError(f"PGN range plan has a gap or overlap for {source_path.name}")
        expected_start = int(part["stop"])
    if expected_start != int(identity["size"]):
        raise RuntimeError(
            f"PGN range plan covers {expected_start:,} of {identity['size']:,} bytes "
            f"for {source_path.name}"
        )
    if progress is not None and expected_positions:
        progress.start(f"Merge {source_path.name}", expected_positions, "positions")

    game_rows = (
        np.lib.format.open_memmap(
            temp_games, mode="w+", dtype=_GAME_DTYPE, shape=(total_game_count,),
        )
        if total_game_count else None
    )
    try:
        with (
            temp_binary.open("wb") as binary,
            temp_repetition.open("wb") as repetitions,
        ):
            for part in ordered_parts:
                shard = part["result"]
                part_positions = int(shard["total_positions"])
                part_games = int(shard["game_count"])
                part_binary_path = Path(shard["binary_file"])
                part_repetition_path = Path(shard["repetition_file"])
                part_games_path = Path(shard["games_file"])
                if part_binary_path.stat().st_size != part_positions * POSITION_SIZE:
                    raise ValueError(
                        f"PGN range has misaligned position records: {part_binary_path}"
                    )
                if part_repetition_path.stat().st_size != part_positions:
                    raise ValueError(
                        f"PGN range has misaligned repetition sidecar: {part_repetition_path}"
                    )

                game_id_base = game_cursor
                with part_binary_path.open("rb") as source_binary:
                    while record_chunk := source_binary.read(merge_chunk_bytes):
                        if len(record_chunk) % POSITION_SIZE:
                            raise ValueError(
                                f"PGN range contains a partial position record: {part_binary_path}"
                            )
                        if game_id_base:
                            mutable_chunk = bytearray(record_chunk)
                            records = np.frombuffer(mutable_chunk, dtype=game_id_dtype)
                            np.add(
                                records["game_id"],
                                np.uint32(game_id_base),
                                out=records["game_id"],
                                casting="unsafe",
                            )
                            binary.write(mutable_chunk)
                        else:
                            binary.write(record_chunk)
                        if progress is not None:
                            progress.advance(len(record_chunk) // POSITION_SIZE)
                with part_repetition_path.open("rb") as source_repetitions:
                    while repetition_chunk := source_repetitions.read(merge_chunk_bytes):
                        repetitions.write(repetition_chunk)

                part_game_rows = np.load(part_games_path, mmap_mode="r", allow_pickle=False)
                try:
                    if len(part_game_rows) != part_games:
                        raise ValueError(f"PGN range has an invalid game index: {part_games_path}")
                    if part_games:
                        destination = game_rows[game_cursor:game_cursor + part_games]
                        destination["key"] = part_game_rows["key"]
                        destination["start"] = part_game_rows["start"] + total_positions
                        destination["stop"] = part_game_rows["stop"] + total_positions
                        destination["quality"] = part_game_rows["quality"]
                finally:
                    mmap = getattr(part_game_rows, "_mmap", None)
                    if mmap is not None:
                        mmap.close()

                total_positions += part_positions
                game_cursor += part_games

            for output in (binary, repetitions):
                output.flush()
                os.fsync(output.fileno())
        if game_cursor != total_game_count:
            raise RuntimeError(
                f"Merged {game_cursor:,} game rows, expected {total_game_count:,}"
            )
        if game_rows is not None:
            game_rows.flush()
            game_rows._mmap.close()
            game_rows = None
            with temp_games.open("r+b") as output:
                output.flush()
                os.fsync(output.fileno())
        else:
            with temp_games.open("wb") as output:
                np.save(output, np.empty((0,), dtype=_GAME_DTYPE), allow_pickle=False)
                output.flush()
                os.fsync(output.fileno())
    finally:
        if game_rows is not None:
            mmap = getattr(game_rows, "_mmap", None)
            if mmap is not None:
                mmap.close()

    if _file_identity(source_path) != identity:
        raise RuntimeError(
            f"PGN source changed while its ranges were being extracted: {source_path}"
        )

    directory.mkdir(parents=True, exist_ok=True)
    with FileLock(str(lock_path)):
        cached = _cached_shard(manifest_path, fingerprint)
        if cached is not None:
            if progress is not None and expected_positions:
                progress.finish("existing shard reused")
            return cached
        if _file_identity(source_path) != identity:
            raise RuntimeError(
                f"PGN source changed before its range shard could be published: {source_path}"
            )
        os.replace(temp_binary, binary_final)
        os.replace(temp_repetition, repetition_final)
        os.replace(temp_games, games_final)
        manifest = {
            "format": EXTRACTOR_VERSION,
            "fingerprint": fingerprint,
            "source_file": str(source_path),
            "source_identity": identity,
            "position_size": POSITION_SIZE,
            "total_positions": total_positions,
            "game_count": total_game_count,
            "games_skipped": games_skipped,
            "games_skipped_unknown": games_skipped_unknown,
            "binary_name": binary_name,
            "repetition_name": repetition_name,
            "games_name": games_name,
            "quality_method": "0.75 * clipped((mean valid Elo - 800) / 2000) + 0.20 * log-scaled effective time control + 0.05 * known result; missing Elo uses 0.35 and missing time control uses 0.40",
            "repetition_format": "u8_prior_occurrences_v1, 255 means unknown prehistory",
            "pgn_parser": "bulletchess native PGNFile",
        }
        _atomic_json(manifest_path, manifest)

    if progress is not None and expected_positions:
        progress.finish(f"{total_positions:,} positions")
    return {
        "binary_file": str(binary_final),
        "repetition_file": str(repetition_final),
        "games_file": str(games_final),
        "fingerprint": fingerprint,
        "source_file": str(source_path),
        "position_size": POSITION_SIZE,
        "total_positions": total_positions,
        "game_count": total_game_count,
        "games_skipped": games_skipped,
        "games_skipped_unknown": games_skipped_unknown,
        "cache_reused": False,
    }


def extract_observations(pgn_files, config) -> list[dict]:
    """Return deterministic, persistent full-mainline shards, one per PGN file."""
    data_config = config.get("data", {}) or {}
    canonical = data_config.get("il_dataset", {}) or {}
    legacy = data_config.get("v10_dataset", {}) or {}
    if not isinstance(canonical, dict) or not isinstance(legacy, dict):
        raise TypeError("data.il_dataset and data.v10_dataset must be mappings")
    dataset_config = {**canonical, **legacy}
    output_root = Path(dataset_config.get("path", "data/v10_observations"))
    if not output_root.is_absolute():
        output_root = (Path.cwd() / output_root).resolve()
    max_games = max(0, int(dataset_config.get("max_games_per_source", 0) or 0))
    paths = [str(Path(path).resolve()) for path in pgn_files]
    workers = dataset_config.get("workers", 0)
    auto_workers = not workers or (
        isinstance(workers, str) and workers.strip().casefold() == "auto"
    )
    output_root.mkdir(parents=True, exist_ok=True)
    for path in paths:
        source_name = hashlib.sha256(path.encode("utf-8")).hexdigest()[:20]
        (output_root / source_name).mkdir(parents=True, exist_ok=True)
    # Probe immutable shard manifests in the parent first. The previous path
    # always launched workers, even when every source was already extracted.
    # Fingerprinting is intentionally unchanged (including the edge digest),
    # and misses still pass through the per-shard lock in _build_source_shard.
    results = [None] * len(paths)
    tasks = []
    source_sizes = []
    cached_source_count = 0
    cached_source_bytes = 0
    cache_progress = BuildProgress(position=0, announce_start=False)
    if paths:
        cache_progress.start("PGN cache fingerprint/check", len(paths), "sources")
    try:
        for index, path in enumerate(paths):
            identity = _file_identity(Path(path))
            source_sizes.append(int(identity["size"]))
            fingerprint = _source_fingerprint(identity, max_games)
            source_name = hashlib.sha256(path.encode("utf-8")).hexdigest()[:20]
            manifest_path = _manifest_path(output_root, source_name, fingerprint)
            cached = _cached_shard(manifest_path, fingerprint)
            if cached is not None:
                results[index] = cached
                cached_source_count += 1
                cached_source_bytes += int(identity["size"])
            else:
                tasks.append((index, path, str(output_root), max_games, identity))
            cache_progress.advance(1)
    except BaseException:
        cache_progress.close()
        raise

    total_source_bytes = sum(source_sizes)
    if not paths:
        print("PGN extraction: no sources requested; native worker processes launched=0.", flush=True)
        return results

    cache_detail = f"cached={cached_source_count:,}, misses={len(tasks):,}"
    if not tasks:
        cache_detail += "; workers=0"
    cache_progress.finish(cache_detail)
    if not tasks:
        return results

    cpu_counter = getattr(os, "process_cpu_count", None)
    try:
        available_cpus = cpu_counter() if callable(cpu_counter) else None
        available_cpus = int(available_cpus or os.cpu_count() or 1)
    except (OSError, TypeError, ValueError):
        available_cpus = int(os.cpu_count() or 1)

    if auto_workers:
        requested_workers = available_cpus
        worker_setting = "auto"
    else:
        requested_workers = int(workers)
        if requested_workers <= 0:
            requested_workers = available_cpus
            worker_setting = "auto"
        else:
            worker_setting = str(workers)

    platform_worker_limit = 61 if os.name == "nt" else max(1, requested_workers)
    process_limit = max(1, min(requested_workers, platform_worker_limit))
    work_items = []
    staged_sources = {}
    split_source_count = 0
    planned_range_bytes = None
    source_plans = []
    planned_ranges = {}
    planner_executor = None

    # Do not scan cached sources or files with an explicit game cap. A single
    # configured-worker run also stays on the original direct path.
    if max_games <= 0 and process_limit > 1:
        desired_parts = process_limit * _TARGET_PGN_RANGES_PER_WORKER
        planned_range_bytes = max(
            _MIN_PGN_RANGE_BYTES,
            (sum(source_sizes[index] for index, *_ in tasks) + desired_parts - 1)
            // desired_parts,
        )
        if max(int(task[4]["size"]) for task in tasks) <= planned_range_bytes:
            planned_range_bytes = None
        if planned_range_bytes is not None:
            planner_workers = process_limit
            planning_active_workers = min(planner_workers, len(tasks))
            planning_progress = BuildProgress(position=0)
            planning_progress.start(
                f"PGN range planning ({planning_active_workers}/{planner_workers} workers)",
                len(tasks),
                "sources",
            )
            plan_futures = {}
            try:
                planner_executor = ProcessPoolExecutor(max_workers=planner_workers)
                plan_futures = {
                    planner_executor.submit(
                        _plan_source_ranges_task,
                        (index, path, planned_range_bytes),
                    ): (index, path)
                    for index, path, _, _, _ in tasks
                }
                planned_parts = 0
                for future in as_completed(plan_futures):
                    index, path = plan_futures[future]
                    _, ranges = future.result()
                    planned_ranges[index] = ranges
                    planned_parts += len(ranges)
                    planning_progress.advance(1)
                    if planning_progress.bar.disable:
                        planning_progress.status(
                            f"range plan {len(planned_ranges):,}/{len(tasks):,}: "
                            f"{Path(path).name}, {len(ranges)} part(s)"
                        )
                planning_progress.finish(
                    f"{planned_parts:,} extraction parts; pool capacity={planner_workers}"
                )
            except BaseException:
                planning_progress.close()
                for future in plan_futures:
                    future.cancel()
                if planner_executor is not None:
                    planner_executor.shutdown(wait=True, cancel_futures=True)
                planner_executor = None
                raise

    for index, path, root, limit, identity in tasks:
        source_size = int(identity["size"])
        ranges = planned_ranges.get(index, [(0, source_size)])
        if index in planned_ranges:
            if not ranges:
                raise RuntimeError(f"PGN range planner returned no work for {Path(path).name}")
            expected_start = 0
            for start, stop in ranges:
                empty_source_range = (
                    source_size == 0 and len(ranges) == 1
                    and int(start) == 0 and int(stop) == 0
                )
                if (
                    int(start) != expected_start
                    or int(stop) < int(start)
                    or (int(stop) == int(start) and not empty_source_range)
                ):
                    raise RuntimeError(
                        f"PGN range plan is not a contiguous byte cover for {Path(path).name}"
                    )
                expected_start = int(stop)
            if expected_start != source_size:
                raise RuntimeError(
                    f"PGN range plan covers {expected_start:,} of {source_size:,} bytes "
                    f"for {Path(path).name}"
                )

        source_plans.append((index, path, root, limit, identity, ranges))

    try:
        for index, path, root, limit, identity, ranges in source_plans:
            source_size = int(identity["size"])
            if len(ranges) <= 1:
                work_items.append({
                    "kind": "source",
                    "source_index": index,
                    "source_path": path,
                    "start": 0,
                    "stop": source_size,
                    "size": source_size,
                    "args": (index, path, root, limit, identity),
                })
                continue

            split_source_count += 1
            source_name = hashlib.sha256(path.encode("utf-8")).hexdigest()[:20]
            source_directory = Path(root) / source_name
            source_directory.mkdir(parents=True, exist_ok=True)
            stage = tempfile.TemporaryDirectory(
                prefix=f".{_source_fingerprint(identity, max_games)}.ranges-",
                dir=source_directory,
            )
            staged_sources[index] = {
                "source_path": path,
                "output_root": root,
                "identity": identity,
                "ranges": [(int(start), int(stop)) for start, stop in ranges],
                "parts": [None] * len(ranges),
                "remaining": len(ranges),
                "stage": stage,
            }
            for part_index, (start, stop) in enumerate(ranges):
                args = (
                    index,
                    part_index,
                    path,
                    int(start),
                    int(stop),
                    stage.name,
                )
                work_items.append({
                    "kind": "range",
                    "source_index": index,
                    "source_path": path,
                    "start": int(start),
                    "stop": int(stop),
                    "size": int(stop) - int(start),
                    "part_index": part_index,
                    "part_count": len(ranges),
                    "args": args,
                })
    except BaseException:
        for source_build in staged_sources.values():
            source_build["stage"].cleanup()
        if planner_executor is not None:
            planner_executor.shutdown(wait=True, cancel_futures=True)
            planner_executor = None
        raise

    # Enqueue one part per source in each round so several PGNs start together.
    # The executor takes the resulting FIFO sequence without size priorities.
    work_items.sort(key=lambda item: (item.get("part_index", 0), item["source_index"]))
    worker_count = max(1, min(requested_workers, len(work_items), platform_worker_limit))
    completed_indices = {index for index, item in enumerate(results) if item is not None}
    completed_work_units = 0
    built_positions = 0
    built_count = 0
    worker_pids = set()
    extraction_started = time.monotonic()

    cached_bytes_mb = cached_source_bytes / (1024 * 1024)
    total_bytes_mb = total_source_bytes / (1024 * 1024)
    if worker_count > 1:
        executor_plan = f"native process pool capacity={worker_count} (setting={worker_setting})"
    else:
        executor_plan = "inline native parser (1 worker; process startup avoided)"
    extraction_progress = BuildProgress(position=0)
    extraction_progress.start(
        f"PGN extraction ({worker_count} workers; FIFO)", len(work_items), "parts",
    )
    extraction_progress.status(
        f"{len(paths):,} sources; cached={cached_source_count:,}; "
        f"parts={len(work_items):,}; split sources={split_source_count:,}; "
        f"{executor_plan}; cached weight={cached_bytes_mb:,.1f}/{total_bytes_mb:,.1f} MiB"
        + (f"; target part~{planned_range_bytes / (1024 * 1024):.0f} MiB" if planned_range_bytes else "")
    )

    def report_progress(item, result=None, *, positions_encoded=0, worker_pid=None):
        nonlocal cached_source_count, cached_source_bytes, built_positions, built_count
        nonlocal completed_work_units
        completed_work_units += 1
        if worker_pid is not None:
            worker_pids.add(int(worker_pid))
        built_positions += int(positions_encoded)
        if result is not None:
            source_index = int(item["source_index"])
            results[source_index] = result
            completed_indices.add(source_index)
            if result.get("cache_reused"):
                cached_source_count += 1
                cached_source_bytes += source_sizes[source_index]
            else:
                built_count += 1
                if item["kind"] == "source":
                    built_positions += int(result.get("total_positions", 0))
        elapsed = max(time.monotonic() - extraction_started, 1e-6)
        if item["kind"] == "range":
            part_label = (
                f"{Path(item['source_path']).name} range {int(item['part_index']) + 1}/"
                f"{int(item['part_count'])} "
                f"[{int(item['start']):,}:{int(item['stop']):,}]"
            )
        else:
            part_label = Path(item["source_path"]).name
        pending_count = len(work_items) - completed_work_units
        positions_rate = built_positions / elapsed
        extraction_progress.advance(1)
        progress_message = (
            f"extraction {completed_work_units:,}/{len(work_items):,} parts; {part_label}; "
            f"sources complete={len(completed_indices):,}/{len(paths):,}; "
            f"pending={pending_count:,}; positions encoded={built_positions:,} "
            f"({positions_rate:,.0f}/s); processes used={len(worker_pids)}/{worker_count}"
        )
        if extraction_progress.bar.disable or result is not None:
            extraction_progress.status(progress_message)

    def store_part_result(item, result):
        source_index, part_index, start, stop, shard, part_size, worker_pid = result
        source_build = staged_sources[source_index]
        source_build["parts"][part_index] = {
            "start": start,
            "stop": stop,
            "result": shard,
        }
        source_build["remaining"] -= 1
        if source_build["remaining"] == 0:
            extraction_progress.status(
                f"merging ordered ranges for {Path(source_build['source_path']).name}"
            )
            merge_progress = BuildProgress(position=1)
            try:
                merged = _merge_source_ranges(
                    source_build["source_path"],
                    source_build["output_root"],
                    source_build["identity"],
                    source_build["parts"],
                    Path(source_build["stage"].name),
                    progress=merge_progress,
                )
            finally:
                merge_progress.close()
                source_build["stage"].cleanup()
                staged_sources.pop(source_index, None)
            report_progress(
                item, merged,
                positions_encoded=int(shard["total_positions"]),
                worker_pid=worker_pid,
            )
        else:
            report_progress(
                item,
                positions_encoded=int(shard["total_positions"]),
                worker_pid=worker_pid,
            )

    def run_item(item):
        if item["kind"] == "range":
            return _build_source_range_task(item["args"])
        return _build_source_indexed_task(item["args"])

    def run_with_executor(executor):
        futures = {
            executor.submit(
                _build_source_range_task if item["kind"] == "range"
                else _build_source_indexed_task,
                item["args"],
            ): item
            for item in work_items
        }
        try:
            for future in as_completed(futures):
                item = futures[future]
                result = future.result()
                if item["kind"] == "range":
                    store_part_result(item, result)
                else:
                    index, source_result, worker_pid = result
                    report_progress(item, source_result, worker_pid=worker_pid)
        except BaseException:
            for future in futures:
                future.cancel()
            raise

    try:
        if worker_count > 1 and len(work_items) > 1:
            if planner_executor is not None:
                run_with_executor(planner_executor)
            else:
                with ProcessPoolExecutor(max_workers=worker_count) as executor:
                    run_with_executor(executor)
        else:
            for item in work_items:
                result = run_item(item)
                if item["kind"] == "range":
                    store_part_result(item, result)
                else:
                    index, source_result, worker_pid = result
                    report_progress(item, source_result, worker_pid=worker_pid)
    except BaseException:
        extraction_progress.close()
        raise
    finally:
        if planner_executor is not None:
            planner_executor.shutdown(wait=True, cancel_futures=True)
        for source_build in staged_sources.values():
            source_build["stage"].cleanup()

    elapsed = max(time.monotonic() - extraction_started, 1e-6)
    extraction_progress.finish(
        f"{len(completed_indices):,}/{len(paths):,} sources; cached={cached_source_count:,}; "
        f"built={built_count:,}; positions={built_positions:,} "
        f"({built_positions / elapsed:,.0f}/s); processes used={len(worker_pids)}/{worker_count}"
    )
    return results
