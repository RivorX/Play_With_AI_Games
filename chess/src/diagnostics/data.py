"""Deterministic, bounded position sources for checkpoint diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.game import backend as game


@dataclass(frozen=True)
class DiagnosticSample:
    x: np.ndarray
    legal: list[int]
    move: int
    wdl: int
    fen: str
    phase: str
    moves_left: float = -1.0
    reply: int = -1
    reply_legal: list[int] | None = None
    game_id: int = -1
    reply_action: int = -1
    policy_weights: dict[int, float] | None = None
    search_q: float | None = None


def _phase(board) -> str:
    material = game.piece_count(board)
    if material >= 28:
        return "opening"
    if material >= 14:
        return "middlegame"
    return "endgame"


def _encode(spec, frames):
    encoder_id = spec["input_spec"]["encoder_id"]
    depth = int(spec["input_spec"].get("history_positions", 0))
    if encoder_id == "planes_history_v1":
        from src.models.data.se_cnn_v9.encoder import encode_history
        return encode_history(frames[-1][0], [b for b, _ in frames[:-1]], depth)
    if encoder_id == "planes_history_v2":
        from src.models.data.nested_cnn_v10.encoder import encode_history, resolve_repetition_plane_mode
        boards, counts = zip(*frames)
        exact = resolve_repetition_plane_mode(spec) == "exact"
        return encode_history(boards[-1], boards[:-1], depth, repetition_counts=counts if exact else [None] * len(boards))
    raise ValueError(f"Nieobsługiwany koder wejścia: {encoder_id}")


def _random_samples(spec, count, seed):
    rng = random.Random(int(seed))
    from src.models.data.se_cnn_v9.policy import move_to_index

    rows = []
    depth = int(spec["input_spec"].get("history_positions", 0))
    game_id = 0
    while len(rows) < count:
        game_id += 1
        board = game.new_board()
        seen = defaultdict(int)
        frames = []
        positions = []
        for _ in range(180):
            if game.is_game_over(board):
                break
            moves = game.legal_moves(board)
            if not moves:
                break
            key = game.position_key(board)
            frames.append((game.copy_board(board), min(2, seen[key])))
            seen[key] += 1
            move = rng.choice(moves)
            positions.append((len(frames) - 1, move, list(moves)))
            game.apply_move(board, move)
        size = min(len(positions), 16, count - len(rows))
        if size == 0:
            continue
        for pos, chosen, legal_moves in sorted(rng.sample(positions, size), key=lambda x: x[0]):
            history = frames[max(0, pos - depth):pos + 1]
            current = frames[pos][0]
            legal = [int(move_to_index(m, current)) for m in legal_moves]
            rows.append(DiagnosticSample(
                x=np.asarray(_encode(spec, history), dtype=np.float32),
                legal=legal, move=-1, wdl=-1,
                fen=game.board_fen(current), phase=_phase(current), game_id=game_id,
            ))
    return rows


def _pgn_samples(spec, path, count, seed):
    try:
        import bulletchess.pgn as native_pgn
    except ImportError as error:
        raise RuntimeError("Parser PGN bulletchess jest niedostępny.") from error
    from src.models.data.se_cnn_v9.policy import move_to_index

    rng = random.Random(int(seed))
    selected = []
    with native_pgn.PGNFile.open(str(path)) as pgn:
        game_id = 0
        while len(selected) < count:
            record = pgn.next_game()
            if record is None:
                break
            game_id += 1
            result = str(record.result)
            if result not in {"1-0", "0-1", "1/2-1/2"}:
                continue
            board = game.copy_board(record.starting_board)
            seen = defaultdict(int)
            frames = []
            positions = []
            for played in record.moves:
                legal_moves = game.legal_moves(board)
                if played not in legal_moves:
                    raise ValueError(f"PGN zawiera nielegalny ruch w partii {game_id}.")
                key = game.position_key(board)
                frames.append((game.copy_board(board), min(2, seen[key])))
                seen[key] += 1
                positions.append((len(frames) - 1, played, list(legal_moves)))
                game.apply_move(board, played)
            if not positions:
                continue
            # Keep a small, reproducible spread from each game, then stop at the bound.
            take = min(4, len(positions), count - len(selected))
            for pos, chosen, legal_moves in sorted(rng.sample(positions, take), key=lambda row: row[0]):
                current = frames[pos][0]
                winner = game.WHITE if result == "1-0" else game.BLACK if result == "0-1" else None
                wdl = 1 if winner is None else (0 if winner == current.turn else 2)
                reply_index = -1
                reply_legal = []
                if pos + 1 < len(positions):
                    next_pos, next_move, next_legal = positions[pos + 1]
                    if next_pos == pos + 1:
                        next_board = frames[next_pos][0]
                        reply_index = int(move_to_index(next_move, next_board))
                        reply_legal = [int(move_to_index(move, next_board)) for move in next_legal]
                selected.append(DiagnosticSample(
                    x=np.asarray(_encode(spec, frames[max(0, pos - int(spec["input_spec"].get("history_positions", 0))):pos + 1]), dtype=np.float32),
                    legal=[int(move_to_index(move, current)) for move in legal_moves],
                    move=int(move_to_index(chosen, current)), wdl=wdl,
                    fen=game.board_fen(current), phase=_phase(current),
                    moves_left=float(len(positions) - pos), reply=reply_index,
                    reply_legal=reply_legal, game_id=game_id,
                ))
    if not selected:
        raise ValueError(f"Brak kwalifikujących się partii z wynikiem w pliku PGN: {path}")
    return selected


def load_samples(spec: dict, source: str, count: int, seed: int) -> list[DiagnosticSample]:
    """Load bounded real PGN positions, or explicitly selected unlabeled random positions."""
    if int(count) < 1:
        raise ValueError("Liczba pozycji diagnostycznych musi być dodatnia.")
    if source == "random":
        return _random_samples(spec, int(count), int(seed))
    if source == "auto":
        source = resolve_source(source)
    path = Path(source)
    if not path.is_file():
        raise FileNotFoundError(f"Nie znaleziono źródła danych diagnostycznych: {path}")
    if ".replay." in path.name or path.name.endswith(".replay.pt"):
        return _replay_samples(spec, path, int(count), int(seed))
    return _pgn_samples(spec, path, int(count), int(seed))


def resolve_source(source: str) -> str:
    """Resolve auto to the newest local PGN; keep synthetic source explicit."""
    if source == "random":
        return source
    if source != "auto":
        return str(Path(source).resolve())
    candidates = sorted((Path(__file__).resolve().parents[2] / "data").glob("lichess_elite_*.pgn"))
    if candidates:
        return str(candidates[-1].resolve())
    raise FileNotFoundError("Nie znaleziono plików lichess_elite_*.pgn dla źródła auto.")


def _replay_samples(spec, path, count, seed):
    import torch
    from src.models.data.se_cnn_v9.policy import move_to_index
    from src.models.data.nested_cnn_v10.encoder import resolve_repetition_plane_mode
    from src.training.rl.replay import ReplayBuffer, _COMPACT_BOARD_STORAGE_PACKED_V1

    try:
        payload = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as error:
        raise ValueError(f"Nie można bezpiecznie odczytać sidecara replay: {path}") from error
    state = payload.get("replay") if isinstance(payload, dict) else None
    if not isinstance(state, dict) or state.get("compact_board_codec") != "planes_history_v2":
        raise ValueError(f"Sidecar nie zawiera obsługiwanego replay planes_history_v2: {path}")
    if spec["input_spec"]["encoder_id"] != "planes_history_v2" or state.get("board_storage_format") != _COMPACT_BOARD_STORAGE_PACKED_V1:
        raise ValueError("Ten replay wymaga V10 i formatu packed_v1.")
    from src.models.data.nested_cnn_v10.encoder import input_planes
    expected_shape = (input_planes(int(spec["input_spec"].get("history_positions", 0))), 8, 8)
    shape = tuple(state.get("board_shape") or ())
    if shape != expected_shape:
        raise ValueError(f"Replay ma kształt {shape}, niezgodny z checkpointem {expected_shape}.")
    if resolve_repetition_plane_mode(spec) != "exact":
        raise ValueError("Replay planes_history_v2 wymaga checkpointu z dokładną historią powtórzeń.")
    storage = state.get("storage", {})
    boards = storage.get("_boards")
    fens = state.get("fens")
    histories = state.get("history_fens")
    size = int(state.get("size", 0))
    if not torch.is_tensor(boards) or len(fens or ()) < size or len(histories or ()) < size:
        raise ValueError("Replay nie zachował pełnych FENów i historii; nie można zweryfikować pozycji.")
    rng = random.Random(int(seed))
    # Bounded deterministic audit sample; copy only selected packed rows after loading.
    indices = sorted(rng.sample(range(size), min(int(count), size)))
    if not indices:
        raise ValueError("Sidecar replay jest pusty.")
    helper = ReplayBuffer(1, compact_boards=True, compact_board_codec="planes_history_v2", repetition_plane_mode="exact")
    helper._board_storage_format = _COMPACT_BOARD_STORAGE_PACKED_V1
    helper._configure_compact_board_layout(shape)
    rows = torch.as_tensor(indices, dtype=torch.long)
    packed = boards.index_select(0, rows)
    decoded = torch.empty((len(indices), *shape), dtype=torch.float32)
    helper._decode_boards_from_storage(decoded, packed)
    out = []
    policy_indices = storage["_policy_indices"]
    policy_values = storage["_policy_values"]
    policy_lengths = storage["_policy_lengths"]
    legal_indices = storage["_legal_indices"]
    legal_lengths = storage["_legal_lengths"]
    moves_left = storage["_moves_left"]
    replies = storage["_reply_targets"]
    actions = storage["_reply_action_indices"]
    q_values = storage["_root_q_targets"]
    game_ids = storage["_game_ids"]
    game_plies = storage["_game_ply_indices"]
    next_rows = {
        (int(game_ids[row]), int(game_plies[row])): row
        for row in range(size)
    }
    for batch_idx, row in enumerate(indices):
        fen = fens[row]
        board = game.board_from_fen(fen)
        plen = max(0, int(policy_lengths[row]))
        llen = max(0, int(legal_lengths[row]))
        policy = -1
        if plen:
            valid_values = policy_values[row, :plen].float()
            policy = int(policy_indices[row, int(torch.argmax(valid_values))])
        legal = [int(v) for v in legal_indices[row, :llen].tolist() if int(v) >= 0]
        # Require stored legal target agreement with native chess legality.
        native_legal = [int(move_to_index(move, board)) for move in game.legal_moves(board)]
        if sorted(legal) != sorted(native_legal):
            raise ValueError(f"Replay legal mask disagrees with FEN at row {row}.")
        reply = int(replies[row])
        reply_legal = []
        next_row = next_rows.get((int(game_ids[row]), int(game_plies[row]) + 1))
        if next_row is not None:
            next_fen = fens[next_row]
            next_board = game.board_from_fen(next_fen)
            reply_legal = [int(move_to_index(move, next_board)) for move in game.legal_moves(next_board)]
        action = int(actions[row])
        if reply < 0 or reply not in reply_legal or action not in legal:
            reply, reply_legal = -1, []
        q = float(q_values[row].item())
        weights = dict(zip(policy_indices[row,:plen].tolist(), policy_values[row,:plen].tolist()))
        out.append(DiagnosticSample(
            x=decoded[batch_idx].numpy(), legal=legal, move=policy, wdl=-1,
            fen=fen, phase=_phase(board), moves_left=float(moves_left[row].reshape(-1)[0]),
            reply=reply, reply_legal=reply_legal, game_id=int(game_ids[row]),
            reply_action=action, policy_weights=weights, search_q=q if -1 <= q <= 1 else None,
        ))
    return out
