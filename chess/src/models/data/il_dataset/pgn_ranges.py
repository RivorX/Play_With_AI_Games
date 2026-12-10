"""Safe byte-range planning for parallel reads of conventional PGN files.

This module does not parse chess moves. It recognizes the conservative PGN
layout used by the source corpus (one ``[Event "..."]`` tag first in each
header, one tag per line, then a blank line and movetext) and declines to split
files whose structure is ambiguous. Range endpoints are always game starts.
"""

from __future__ import annotations

import mmap
import os
import re
from pathlib import Path


# A practical cap keeps pathological caller settings from creating millions of
# tiny jobs or a correspondingly large boundary table.
_MAX_CUTS = 100_000

_EVENT_LINE = rb'^\[Event[ \t]+"(?:[^"\\\r\n]|\\.)*"\][ \t]*(?:\r?\n|$)'
_HEADER = re.compile(
    rb'\[Event[ \t]+"(?:[^"\\\r\n]|\\.)*"\][ \t]*\r?\n'
    rb'(?:\[[A-Za-z0-9_]+[ \t]+"(?:[^"\\\r\n]|\\.)*"\]'
    rb'[ \t]*\r?\n)*+[ \t]*\r?\n'
)
_TOKEN = re.compile(
    rb'(?P<event>' + _EVENT_LINE + rb')'
    rb'|(?P<result>(?<![A-Za-z0-9_+#=])(?:1/2-1/2|1-0|0-1|\*)'
    rb'(?![A-Za-z0-9_+#=]))'
    rb'|(?P<mark>[{}();"])',
    re.MULTILINE,
)
_FIRST_EVENT = re.compile(_EVENT_LINE, re.MULTILINE)
_EVENT_AT_OFFSET = re.compile(_EVENT_LINE.lstrip(b"^"))
_WHITESPACE = re.compile(rb"[ \t\r\n\v\f]*")
_RESULT = re.compile(
    rb"(?<![A-Za-z0-9_+#=])(?:1/2-1/2|1-0|0-1|\*)(?![A-Za-z0-9_+#=])"
)
_NO_MOVETEXT_CONTEXT = re.compile(
    rb"(?:" + _HEADER.pattern + rb"|[^\[()\"]++)*+\Z", re.DOTALL
)
_EVENT_MARKER = b"\n[Event"


def _is_whitespace(data: mmap.mmap, start: int, stop: int) -> bool:
    """Check a post-result gap in C regex code without copying the mmap slice."""
    return _WHITESPACE.fullmatch(data, start, stop) is not None


def _first_header(data: mmap.mmap, start: int) -> re.Match[bytes] | None:
    return _HEADER.match(data, start)


def _valid_flat_boundary(data: mmap.mmap, first_start: int, boundary: int) -> bool:
    """Verify a candidate line follows a complete result-terminated game."""
    if boundary <= first_start or _FIRST_EVENT.match(data, boundary) is None:
        return False
    header = _first_header(data, boundary)
    if header is None:
        return False

    marker = data.rfind(_EVENT_MARKER, first_start, boundary)
    previous_start = first_start if marker < 0 else marker + 1
    previous_header = _first_header(data, previous_start)
    if previous_header is None:
        return False
    result = _RESULT.search(data, previous_header.end(), boundary)
    return result is not None and _is_whitespace(data, result.end(), boundary)


def _fast_plan_mapped(
    data: mmap.mmap,
    size: int,
    range_count: int,
    cut_count: int,
    first: re.Match[bytes],
    initial_header: re.Match[bytes],
) -> list[tuple[int, int]] | None:
    """Fast path for tag-only headers and unannotated, variation-free PGNs.

    Literal mmap searches and C-regex scans replace Python-level inspection of
    every movetext token. Files with comments, escape lines, quotes, or RAVs
    fall through to the full conservative lexical scanner below.
    """
    if any(data.find(marker) >= 0 for marker in (b"{", b"}", b";")):
        return None
    if data[:1] == b"%" or data.find(b"\n%") >= 0:
        return None
    # This whole-file gate proves there is no quoted string or variation
    # outside a validated tag block, so a nearby Event line cannot be hidden
    # in a comment/RAV/string across a cut. Unusual syntax uses the general
    # lexical scanner below.
    if _NO_MOVETEXT_CONTEXT.fullmatch(data, first.start(), size) is None:
        return None

    last_marker = data.rfind(_EVENT_MARKER, first.start(), size)
    last_start = first.start() if last_marker < 0 else last_marker + 1
    last_header = _first_header(data, last_start)
    if last_header is None:
        return [(0, size)]
    result = _RESULT.search(data, last_header.end(), size)
    if result is None or not _is_whitespace(data, result.end(), size):
        return [(0, size)]

    cuts: list[int] = []
    for index in range(1, range_count):
        desired = (size * index) // range_count
        before_marker = data.rfind(_EVENT_MARKER, first.start(), desired)
        before = first.start() if before_marker < 0 else before_marker + 1
        after_marker = data.find(_EVENT_MARKER, max(first.start(), desired - 1), size)
        after = -1 if after_marker < 0 else after_marker + 1
        if after < desired:
            after_marker = data.find(_EVENT_MARKER, after + 1, size)
            after = -1 if after_marker < 0 else after_marker + 1

        candidates = [candidate for candidate in (before, after) if candidate > first.start()]
        valid = [
            candidate
            for candidate in set(candidates)
            if _valid_flat_boundary(data, first.start(), candidate)
        ]
        if not valid:
            return [(0, size)]
        cut = min(valid, key=lambda candidate: (abs(candidate - desired), -candidate))
        if 0 < cut < size and (not cuts or cut > cuts[-1]):
            cuts.append(cut)

    if not cuts:
        return [(0, size)]
    edges = [0, *cuts, size]
    return list(zip(edges, edges[1:]))


def _plan_mapped(data: mmap.mmap, size: int, target_bytes: int) -> list[tuple[int, int]]:
    if size == 0 or target_bytes <= 0 or size <= target_bytes:
        return [(0, size)]

    range_count = (size + target_bytes - 1) // target_bytes
    cut_count = range_count - 1
    if cut_count <= 0 or cut_count > _MAX_CUTS:
        return [(0, size)]

    bom_offset = 3 if size >= 3 and data[:3] == b"\xef\xbb\xbf" else 0
    if bom_offset:
        first = _EVENT_AT_OFFSET.match(data, bom_offset)
        if first is None:
            first = _FIRST_EVENT.search(data, bom_offset)
    else:
        first = _FIRST_EVENT.search(data)
    if first is None:
        return [(0, size)]

    # Only a BOM and whitespace may precede the first game. Other preambles
    # make byte-level game ownership ambiguous, so retain the original file.
    prefix_start = bom_offset
    if not _is_whitespace(data, prefix_start, first.start()):
        return [(0, size)]
    initial_header = _first_header(data, first.start())
    if initial_header is None:
        return [(0, size)]

    range_count = (size + target_bytes - 1) // target_bytes
    cut_count = range_count - 1
    fast_result = _fast_plan_mapped(
        data, size, range_count, cut_count, first, initial_header
    )
    if fast_result is not None:
        return fast_result

    # Equal-byte targets avoid a short final task. For each target retain only
    # its two neighboring game starts; memory therefore scales with worker
    # count / desired ranges, not with the number of games in the PGN.
    neighbors: list[tuple[int, int | None, int | None]] = []
    next_cut = 1
    previous_game = first.start()
    scan_pos = initial_header.end()
    game_has_result = False
    tail_start: int | None = None
    variation_depth = 0

    while True:
        token = _TOKEN.search(data, scan_pos)
        if token is None:
            break

        kind = token.lastgroup
        if kind == "mark":
            mark = token.group()
            if mark == b"{":
                # Brace comments cannot nest in standard PGN. Treat a nested
                # or unterminated comment as unsupported instead of risking a
                # false split inside it.
                close = data.find(b"}", token.end())
                if close < 0 or data.find(b"{", token.end(), close) >= 0:
                    return [(0, size)]
                if game_has_result:
                    if tail_start is None or not _is_whitespace(data, tail_start, token.start()):
                        return [(0, size)]
                    tail_start = close + 1
                scan_pos = close + 1
                continue
            if mark == b";":
                if game_has_result:
                    if tail_start is None or not _is_whitespace(data, tail_start, token.start()):
                        return [(0, size)]
                    newline = data.find(b"\n", token.end())
                    tail_start = size if newline < 0 else newline + 1
                newline = data.find(b"\n", token.end())
                scan_pos = size if newline < 0 else newline + 1
                continue
            if mark == b"(":
                if game_has_result:
                    return [(0, size)]
                variation_depth += 1
            elif mark == b")":
                if variation_depth == 0:
                    return [(0, size)]
                variation_depth -= 1
            elif mark == b"}":
                return [(0, size)]
            else:  # quotes are only valid inside PGN tag values/comments
                return [(0, size)]
        elif kind == "result":
            if variation_depth == 0:
                if game_has_result:
                    return [(0, size)]
                game_has_result = True
                tail_start = token.end()
        elif kind == "event":
            if variation_depth:
                scan_pos = token.end()
                continue
            if not game_has_result or tail_start is None:
                return [(0, size)]
            if not _is_whitespace(data, tail_start, token.start()):
                return [(0, size)]
            header = _first_header(data, token.start())
            if header is None:
                return [(0, size)]

            current_game = token.start()
            while next_cut <= cut_count:
                desired = (size * next_cut) // range_count
                if current_game < desired:
                    break
                # Either endpoint is a verified Event line. Keeping both lets
                # the final selection prefer the later game on an exact tie.
                neighbors.append((desired, previous_game, current_game))
                next_cut += 1

            previous_game = current_game
            game_has_result = False
            tail_start = None
            variation_depth = 0
            scan_pos = header.end()
            continue

        scan_pos = token.end()

    if variation_depth or not game_has_result or tail_start is None:
        return [(0, size)]
    if not _is_whitespace(data, tail_start, size):
        return [(0, size)]

    cuts: list[int] = []
    for desired, before, after in neighbors:
        if before is None or after is None:
            continue
        cut = after if abs(after - desired) <= abs(before - desired) else before
        if 0 < cut < size and (not cuts or cut > cuts[-1]):
            cuts.append(cut)

    if not cuts:
        return [(0, size)]
    edges = [0, *cuts, size]
    return list(zip(edges, edges[1:]))


def plan_pgn_ranges(path: str | os.PathLike[str], target_bytes: int) -> list[tuple[int, int]]:
    """Plan contiguous, game-aligned byte ranges for a supported PGN file.

    ``target_bytes`` is an approximate desired range size. The planner aims
    for ``ceil(file_size / target_bytes)`` balanced ranges and moves cuts to
    nearby verified game starts. Empty, malformed, nonconventional, or
    unsplittable files are returned intact as ``[(0, size)]``.
    """
    target_bytes = int(target_bytes)
    source = Path(path)
    with source.open("rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        if size == 0:
            return [(0, 0)]
        if target_bytes <= 0 or size <= target_bytes:
            return [(0, size)]
        with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
            return _plan_mapped(data, size, int(target_bytes))


def materialize_pgn_range(
    path: str | os.PathLike[str],
    start: int,
    stop: int,
    target_path: str | os.PathLike[str],
) -> None:
    """Copy exactly ``[start, stop)`` from ``path`` using bounded memory."""
    source = Path(path)
    destination = Path(target_path)
    with source.open("rb") as reader:
        size = os.fstat(reader.fileno()).st_size
        if start < 0 or stop < start or stop > size:
            raise ValueError(f"Invalid PGN byte range [{start}, {stop}) for {size}-byte source")
        reader.seek(start)
        remaining = stop - start
        with destination.open("wb") as writer:
            while remaining:
                block = reader.read(min(8 * 1024 * 1024, remaining))
                if not block:
                    raise OSError("PGN source ended while materializing a planned range")
                writer.write(block)
                remaining -= len(block)


__all__ = ["materialize_pgn_range", "plan_pgn_ranges"]
