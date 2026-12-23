"""Required native CPU kernels for MCTS and inference hashing.

The extension deliberately uses a small C ABI instead of the PyTorch C++ ABI:
the hot data already lives in NumPy arrays, and a standalone DLL avoids a
PyTorch/MSVC rebuild check in every Windows ``spawn`` worker.  The source is
hashed into the cache path, built once under a process-safe lock, and never
written into the repository.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import shutil
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
from filelock import FileLock

_API_VERSION = 34
_INSTANCE = None
_INSTANCE_LOCK = threading.Lock()


def _source_path() -> Path:
    return Path(__file__).resolve().parent / "cpp" / "mcts_kernels.cpp"


def _find_compiler() -> str | None:
    override = os.environ.get("CHESS_CXX")
    if override:
        resolved = shutil.which(override)
        if resolved:
            return resolved
        raise RuntimeError(f"CHESS_CXX compiler was not found: {override}")
    for candidate in ("g++", "clang++"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    return None


def _cache_root() -> Path:
    override = os.environ.get("CHESS_NATIVE_CACHE_DIR")
    if override:
        return Path(override).expanduser().resolve()
    # Keep the default next to the chess package. This directory is writable in
    # the normal source checkout, survives Windows worker restarts, and avoids
    # corporate/sandbox policies that deny new directories under LOCALAPPDATA.
    return Path(__file__).resolve().parents[2] / ".cache" / "native_mcts"


def _build_library(source: Path, compiler: str | None) -> Path:
    source_bytes = source.read_bytes()
    digest = hashlib.sha256(
        source_bytes
        + f"abi={_API_VERSION};std=c++17;opt=O3;static-runtime=v1".encode("ascii")
        + sys.platform.encode("ascii")
        + str(ctypes.sizeof(ctypes.c_void_p)).encode("ascii")
    ).hexdigest()[:20]
    build_dir = _cache_root() / digest
    suffix = ".dll" if os.name == "nt" else ".so"
    library = build_dir / f"mcts_kernels{suffix}"
    if library.is_file():
        return library
    if compiler is None:
        raise RuntimeError("native MCTS cache is empty and no g++/clang++ compiler was found")

    build_dir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(build_dir / "build.lock"), timeout=180)
    with lock:
        if library.is_file():
            return library
        temporary = build_dir / f"mcts_kernels.{os.getpid()}.tmp{suffix}"
        command = [
            compiler,
            "-std=c++17",
            "-O3",
            "-DNDEBUG",
            "-fno-math-errno",
            "-shared",
        ]
        if os.name != "nt":
            command.append("-fPIC")
        elif "g++" in Path(compiler).name.lower():
            # MinGW's libstdc++ pulls libwinpthread even when libgcc/libstdc++
            # are static. A fully static runtime keeps spawned workers from
            # depending on the compiler's bin directory being on DLL search
            # paths (Python 3.8+ intentionally no longer searches PATH here).
            command.extend(["-static", "-static-libgcc", "-static-libstdc++"])
        command.extend([str(source), "-o", str(temporary)])
        try:
            completed = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=180,
            )
            if completed.returncode != 0 or not temporary.is_file():
                details = (completed.stderr or completed.stdout or "unknown compiler error").strip()
                raise RuntimeError(f"native MCTS build failed: {details}")
            os.replace(temporary, library)
        finally:
            temporary.unlink(missing_ok=True)
    return library


def _pointer(array: np.ndarray) -> ctypes.c_void_p:
    return ctypes.c_void_p(int(array.ctypes.data))


class NativeMCTSKernels:
    """Thin, allocation-free wrappers around the native MCTS kernels."""

    backend_name = "cpp-dll"

    def __init__(self, library_path: Path):
        # PyDLL keeps the GIL held. These kernels are only a few dozen scalar
        # operations; releasing/reacquiring it would cost more than it helps.
        self.library_path = Path(library_path)
        self._library = ctypes.PyDLL(str(self.library_path))
        self._bind()
        version = int(self._library.mcts_api_version())
        if version != _API_VERSION:
            raise RuntimeError(
                f"native MCTS ABI mismatch: Python={_API_VERSION}, DLL={version}"
            )

    def _bind(self) -> None:
        lib = self._library
        lib.mcts_api_version.argtypes = []
        lib.mcts_api_version.restype = ctypes.c_int32

        board_plane_args = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_void_p,
        ]
        lib.mcts_encode_board_planes_f32.argtypes = board_plane_args
        lib.mcts_encode_board_planes_f32.restype = ctypes.c_int32
        lib.mcts_encode_board_planes_f16.argtypes = board_plane_args
        lib.mcts_encode_board_planes_f16.restype = ctypes.c_int32
        history_pair_args = [ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p]
        lib.mcts_v10_history_pair_f32.argtypes = history_pair_args
        lib.mcts_v10_history_pair_f32.restype = ctypes.c_int32
        lib.mcts_v10_history_pair_f16.argtypes = history_pair_args
        lib.mcts_v10_history_pair_f16.restype = ctypes.c_int32
        history_frame_args = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.mcts_v10_history_frame_f32.argtypes = history_frame_args
        lib.mcts_v10_history_frame_f32.restype = ctypes.c_int32
        lib.mcts_v10_history_frame_f16.argtypes = history_frame_args
        lib.mcts_v10_history_frame_f16.restype = ctypes.c_int32
        compact_frame_args = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        for suffix in ("f32", "f16"):
            for frame_kind in ("history", "current"):
                function = getattr(
                    lib, f"mcts_v10_compact_{frame_kind}_frame_{suffix}"
                )
                function.argtypes = compact_frame_args
                function.restype = ctypes.c_int32
        compact_stack_args = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
        ]
        lib.mcts_v10_compact_stack_f32.argtypes = compact_stack_args
        lib.mcts_v10_compact_stack_f32.restype = ctypes.c_int32
        lib.mcts_v10_compact_stack_f16.argtypes = compact_stack_args
        lib.mcts_v10_compact_stack_f16.restype = ctypes.c_int32
        compact_stack_batch_args = [
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
        ]
        lib.mcts_v10_compact_stack_batch_f32.argtypes = compact_stack_batch_args
        lib.mcts_v10_compact_stack_batch_f32.restype = ctypes.c_int32
        lib.mcts_v10_compact_stack_batch_f16.argtypes = compact_stack_batch_args
        lib.mcts_v10_compact_stack_batch_f16.restype = ctypes.c_int32
        current_frame_args = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.mcts_v10_current_frame_f32.argtypes = current_frame_args
        lib.mcts_v10_current_frame_f32.restype = ctypes.c_int32
        lib.mcts_v10_current_frame_f16.argtypes = current_frame_args
        lib.mcts_v10_current_frame_f16.restype = ctypes.c_int32
        current_pair_args = [
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_int64,
            ctypes.c_float,
            ctypes.c_void_p,
        ]
        lib.mcts_v10_current_frame_pair_f32.argtypes = current_pair_args
        lib.mcts_v10_current_frame_pair_f32.restype = ctypes.c_int32
        lib.mcts_v10_current_frame_pair_f16.argtypes = current_pair_args
        lib.mcts_v10_current_frame_pair_f16.restype = ctypes.c_int32
        current_batch_args = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_int64, ctypes.c_void_p,
        ]
        lib.mcts_v10_current_batch_f32.argtypes = current_batch_args
        lib.mcts_v10_current_batch_f32.restype = ctypes.c_int32
        lib.mcts_v10_current_batch_f16.argtypes = current_batch_args
        lib.mcts_v10_current_batch_f16.restype = ctypes.c_int32
        history_pair_batch_args = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_int64, ctypes.c_void_p,
        ]
        lib.mcts_v10_history_pair_batch_f32.argtypes = history_pair_batch_args
        lib.mcts_v10_history_pair_batch_f32.restype = ctypes.c_int32
        lib.mcts_v10_history_pair_batch_f16.argtypes = history_pair_batch_args
        lib.mcts_v10_history_pair_batch_f16.restype = ctypes.c_int32
        replay_decode_args = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.mcts_decode_replay_planes_f32.argtypes = replay_decode_args
        lib.mcts_decode_replay_planes_f32.restype = ctypes.c_int32
        lib.mcts_decode_replay_planes_f16.argtypes = replay_decode_args
        lib.mcts_decode_replay_planes_f16.restype = ctypes.c_int32
        lib.mcts_encode_move_hash.argtypes = [ctypes.c_int64, ctypes.c_int32]
        lib.mcts_encode_move_hash.restype = ctypes.c_int32
        lib.mcts_encode_move_hashes.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        lib.mcts_encode_move_hashes.restype = ctypes.c_int32

        lib.mcts_hash_positions.argtypes = [
            ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
            ctypes.c_int64, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
        ]
        lib.mcts_hash_positions.restype = ctypes.c_int32

        lib.mcts_completed_q.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_double, ctypes.c_int32, ctypes.c_double, ctypes.c_double,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
        ]
        lib.mcts_completed_q.restype = ctypes.c_int32
        lib.mcts_improved_policy.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_void_p,
        ]
        lib.mcts_improved_policy.restype = ctypes.c_int32
        lib.mcts_select_root.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double,
            ctypes.c_int32, ctypes.c_int32,
        ]
        lib.mcts_select_root.restype = ctypes.c_int32
        lib.mcts_final_action.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_int32,
        ]
        lib.mcts_final_action.restype = ctypes.c_int32
        lib.mcts_final_action_eligible.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_int32,
        ]
        lib.mcts_final_action_eligible.restype = ctypes.c_int32
        lib.mcts_soften_policy.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_double, ctypes.c_void_p,
        ]
        lib.mcts_soften_policy.restype = ctypes.c_int32

        lib.mcts_forest_create.argtypes = [
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.c_double, ctypes.c_double, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32,
        ]
        lib.mcts_forest_create.restype = ctypes.c_void_p
        lib.mcts_forest_destroy.argtypes = [ctypes.c_void_p]
        lib.mcts_forest_destroy.restype = None
        lib.mcts_forest_add_node.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_double, ctypes.c_int32, ctypes.c_double, ctypes.c_int32,
        ]
        lib.mcts_forest_add_node.restype = ctypes.c_int32
        lib.mcts_forest_set_edges.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
        ]
        lib.mcts_forest_set_edges.restype = ctypes.c_int32
        lib.mcts_forest_bind_tree.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint64]
        lib.mcts_forest_bind_tree.restype = ctypes.c_int32
        lib.mcts_forest_release_tree.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        lib.mcts_forest_release_tree.restype = ctypes.c_int32
        lib.mcts_forest_configure_root.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_int32,
        ]
        lib.mcts_forest_configure_root.restype = ctypes.c_int32
        lib.mcts_forest_configure_root_pass.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_int32,
        ]
        lib.mcts_forest_configure_root_pass.restype = ctypes.c_int32
        lib.mcts_forest_reroot.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_double,
            ctypes.c_int32, ctypes.c_double, ctypes.c_int32,
        ]
        lib.mcts_forest_reroot.restype = ctypes.c_int32
        lib.mcts_schedule_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        lib.mcts_schedule_batch.restype = ctypes.c_int32
        lib.mcts_forest_select_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.mcts_forest_select_batch.restype = ctypes.c_int32
        lib.mcts_forest_expand.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
            ctypes.c_int32, ctypes.c_double,
        ]
        lib.mcts_forest_expand.restype = ctypes.c_int32
        lib.mcts_forest_expand_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
        ]
        lib.mcts_forest_expand_batch.restype = ctypes.c_int32
        lib.mcts_forest_backup_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
        ]
        lib.mcts_forest_backup_batch.restype = ctypes.c_int32
        lib.mcts_forest_mark_terminal_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
        ]
        lib.mcts_forest_mark_terminal_batch.restype = ctypes.c_int32
        lib.mcts_forest_export_action_proofs.argtypes = [
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32,
        ]
        lib.mcts_forest_export_action_proofs.restype = ctypes.c_int32
        lib.mcts_forest_export_node.argtypes = [
            ctypes.c_void_p, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int32), ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
        ]
        lib.mcts_forest_export_node.restype = ctypes.c_int32
        lib.mcts_forest_node_count.argtypes = [ctypes.c_void_p]
        lib.mcts_forest_node_count.restype = ctypes.c_int32
        lib.mcts_forest_edge_count.argtypes = [ctypes.c_void_p]
        lib.mcts_forest_edge_count.restype = ctypes.c_int32
        lib.mcts_forest_export_all.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32,
        ]
        lib.mcts_forest_export_all.restype = ctypes.c_int32
        lib.mcts_forest_compact.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_void_p, ctypes.c_int32,
        ]
        lib.mcts_forest_compact.restype = ctypes.c_int32

    def hash_positions(
        self,
        boards: np.ndarray,
        legal_indices: np.ndarray,
        legal_counts: np.ndarray,
        output: np.ndarray,
    ) -> None:
        if boards.ndim < 2 or not boards.flags.c_contiguous:
            raise ValueError("boards must be a contiguous batched array")
        rows = boards.shape[0]
        if (legal_indices.ndim != 2 or legal_indices.shape[0] != rows
                or legal_indices.dtype != np.int16 or not legal_indices.flags.c_contiguous):
            raise ValueError("legal_indices must be a contiguous int16 matrix with one row per board")
        if (legal_counts.dtype != np.int16 or legal_counts.shape != (rows,)
                or not legal_counts.flags.c_contiguous):
            raise ValueError("legal_counts must contain one contiguous int16 count per board")
        if (output.shape != (rows, 2) or output.dtype != np.uint64
                or not output.flags.c_contiguous or not output.flags.writeable):
            raise ValueError("hash output must be writable contiguous uint64 with shape (rows, 2)")
        board_bytes = int(np.prod(boards.shape[1:], dtype=np.int64)) * int(boards.dtype.itemsize)
        status = self._library.mcts_hash_positions(
            _pointer(boards), int(boards.strides[0]), board_bytes,
            _pointer(legal_indices), int(legal_indices.shape[1]), _pointer(legal_counts),
            int(boards.shape[0]), _pointer(output),
        )
        if status != 0:
            raise RuntimeError(f"mcts_hash_positions failed with status {status}")

    def encode_board_planes(
        self,
        piece_masks: np.ndarray,
        black_to_move: np.ndarray,
        castling_masks: np.ndarray,
        en_passant_masks: np.ndarray,
        halfmove_values: np.ndarray,
        fullmove_values: np.ndarray,
        output: np.ndarray,
    ) -> None:
        batch_size = int(piece_masks.shape[0])
        if (
            piece_masks.dtype != np.uint64
            or piece_masks.shape != (batch_size, 12)
            or not piece_masks.flags.c_contiguous
        ):
            raise ValueError("piece_masks must be contiguous uint64 with shape (batch, 12)")
        expected_vectors = (
            (black_to_move, np.uint8, "black_to_move"),
            (castling_masks, np.uint64, "castling_masks"),
            (en_passant_masks, np.uint64, "en_passant_masks"),
            (halfmove_values, np.float32, "halfmove_values"),
            (fullmove_values, np.float32, "fullmove_values"),
        )
        for values, dtype, name in expected_vectors:
            if (
                values.dtype != np.dtype(dtype)
                or values.shape != (batch_size,)
                or not values.flags.c_contiguous
            ):
                raise ValueError(f"{name} must be contiguous {np.dtype(dtype)} with shape (batch,)")
        if (
            output.shape != (batch_size, 16, 8, 8)
            or output.strides[1:] != (
                8 * 8 * output.dtype.itemsize,
                8 * output.dtype.itemsize,
                output.dtype.itemsize,
            )
        ):
            raise ValueError(
                "output must have shape (batch, 16, 8, 8) with contiguous planes"
            )
        if output.dtype == np.float16:
            function = self._library.mcts_encode_board_planes_f16
        elif output.dtype == np.float32:
            function = self._library.mcts_encode_board_planes_f32
        else:
            raise ValueError("output must use float16 or float32")
        status = function(
            _pointer(piece_masks),
            _pointer(black_to_move),
            _pointer(castling_masks),
            _pointer(en_passant_masks),
            _pointer(halfmove_values),
            _pointer(fullmove_values),
            batch_size,
            int(output.strides[0] // output.dtype.itemsize),
            _pointer(output),
        )
        if status != 0:
            raise RuntimeError(f"mcts_encode_board_planes failed with status {status}")

    def write_v10_history_pair_planes(
        self,
        piece_bitboards: np.ndarray,
        repetition_value: float,
        out: np.ndarray,
    ) -> None:
        """Write both 13-plane history POVs from canonical white piece masks.

        Output shape is ``(2, 13, 8, 8)`` in white then black POV order. The
        first twelve planes contain P/N/B/R/Q/K pieces; plane 12 is the shared
        known-count value or -1 unknown sentinel. No current-only metadata or
        attack planes are produced.
        """
        if (
            not isinstance(piece_bitboards, np.ndarray)
            or piece_bitboards.dtype != np.uint64
            or piece_bitboards.shape != (12,)
            or not piece_bitboards.flags.c_contiguous
            or not piece_bitboards.flags.aligned
        ):
            raise ValueError("piece_bitboards must be contiguous uint64 with shape (12,)")
        if (
            not isinstance(out, np.ndarray)
            or out.shape != (2, 13, 8, 8)
            or not out.flags.c_contiguous
            or not out.flags.aligned
            or not out.flags.writeable
        ):
            raise ValueError("out must be a writable C-contiguous array with shape (2, 13, 8, 8)")
        if out.dtype == np.float16:
            function = self._library.mcts_v10_history_pair_f16
        elif out.dtype == np.float32:
            function = self._library.mcts_v10_history_pair_f32
        else:
            raise ValueError("out must use float16 or float32")
        status = function(
            _pointer(piece_bitboards),
            ctypes.c_float(float(repetition_value)),
            _pointer(out),
        )
        if status != 0:
            raise RuntimeError(f"mcts_v10_history_pair failed with status {status}")

    def decode_replay_planes(self, source, offsets, kinds, output):
        if source.ndim != 2 or source.dtype != np.uint8 or not source.flags.c_contiguous:
            raise ValueError("Packed replay input must be a contiguous uint8 matrix.")
        if (
            offsets.ndim != 1
            or kinds.shape != offsets.shape
            or offsets.dtype != np.int32
            or kinds.dtype != np.int32
            or not offsets.flags.c_contiguous
            or not kinds.flags.c_contiguous
            or not offsets.flags.aligned
            or not kinds.flags.aligned
        ):
            raise ValueError("Replay decoder layout must contain contiguous int32 vectors.")
        rows, width = source.shape
        channels = len(offsets)
        if (
            output.shape != (rows, channels, 8, 8)
            or output.dtype not in (np.dtype(np.float16), np.dtype(np.float32))
            or not output.flags.c_contiguous
            or not output.flags.aligned
            or not output.flags.writeable
        ):
            raise ValueError("Replay decoder output must be writable contiguous FP16/FP32 boards.")
        if rows == 0:
            return
        kernel = (
            self._library.mcts_decode_replay_planes_f16
            if output.dtype == np.float16 else self._library.mcts_decode_replay_planes_f32
        )
        result = kernel(
            _pointer(source), rows, width, channels,
            _pointer(offsets), _pointer(kinds), _pointer(output),
        )
        if result == -3:
            raise ValueError("Compact planes_history_v2 replay contains an invalid material-difference code.")
        if result != 0:
            raise RuntimeError(f"Native replay decoder failed with status {result}")

    def encode_v10_current_batch(
        self,
        piece_bitboards: np.ndarray,
        black_to_move: np.ndarray,
        castling_flags: np.ndarray,
        en_passant_squares: np.ndarray,
        halfmove_clocks: np.ndarray,
        repetition_values: np.ndarray,
        output: np.ndarray,
    ) -> None:
        batch_size = int(piece_bitboards.shape[0])
        if (
            piece_bitboards.dtype != np.uint64
            or piece_bitboards.shape != (batch_size, 12)
            or not piece_bitboards.flags.c_contiguous
            or not piece_bitboards.flags.aligned
        ):
            raise ValueError("piece_bitboards must be aligned contiguous uint64 with shape (batch, 12)")
        expected_vectors = (
            (black_to_move, np.uint8, "black_to_move"),
            (castling_flags, np.uint8, "castling_flags"),
            (en_passant_squares, np.int32, "en_passant_squares"),
            (halfmove_clocks, np.int64, "halfmove_clocks"),
            (repetition_values, np.float32, "repetition_values"),
        )
        for values, dtype, name in expected_vectors:
            if (
                values.dtype != np.dtype(dtype)
                or values.shape != (batch_size,)
                or not values.flags.c_contiguous
                or not values.flags.aligned
            ):
                raise ValueError(f"{name} must be aligned contiguous {np.dtype(dtype)} with shape (batch,)")
        if (
            output.shape != (batch_size, 32, 8, 8)
            or output.dtype not in (np.dtype(np.float16), np.dtype(np.float32))
            or not output.flags.aligned
            or not output.flags.writeable
            or output.strides[0] < 32 * 8 * 8 * output.dtype.itemsize
            or output.strides[0] % output.dtype.itemsize != 0
            or output.strides[1:] != (
                8 * 8 * output.dtype.itemsize,
                8 * output.dtype.itemsize,
                output.dtype.itemsize,
            )
        ):
            raise ValueError("output must have shape (batch, 32, 8, 8) with contiguous planes")
        if output.dtype == np.float16:
            function = self._library.mcts_v10_current_batch_f16
        else:
            function = self._library.mcts_v10_current_batch_f32
        status = function(
            _pointer(piece_bitboards), _pointer(black_to_move), _pointer(castling_flags),
            _pointer(en_passant_squares), _pointer(halfmove_clocks), _pointer(repetition_values),
            batch_size, int(output.strides[0] // output.dtype.itemsize), _pointer(output),
        )
        if status != 0:
            raise RuntimeError(f"mcts_v10_current_batch failed with status {status}")

    def encode_v10_history_pair_batch(
        self,
        piece_bitboards: np.ndarray,
        repetition_values: np.ndarray,
        output: np.ndarray,
    ) -> None:
        batch_size = int(piece_bitboards.shape[0])
        if (
            piece_bitboards.dtype != np.uint64
            or piece_bitboards.shape != (batch_size, 12)
            or not piece_bitboards.flags.c_contiguous
            or not piece_bitboards.flags.aligned
        ):
            raise ValueError("piece_bitboards must be aligned contiguous uint64 with shape (batch, 12)")
        if (
            repetition_values.dtype != np.float32
            or repetition_values.shape != (batch_size,)
            or not repetition_values.flags.c_contiguous
            or not repetition_values.flags.aligned
        ):
            raise ValueError("repetition_values must be aligned contiguous float32 with shape (batch,)")
        if (
            output.shape != (batch_size, 2, 13, 8, 8)
            or output.dtype not in (np.dtype(np.float16), np.dtype(np.float32))
            or not output.flags.aligned
            or not output.flags.writeable
            or output.strides[0] < 2 * 13 * 8 * 8 * output.dtype.itemsize
            or output.strides[0] % output.dtype.itemsize != 0
            or output.strides[1:] != (
                13 * 8 * 8 * output.dtype.itemsize,
                8 * 8 * output.dtype.itemsize,
                8 * output.dtype.itemsize,
                output.dtype.itemsize,
            )
        ):
            raise ValueError("output must have shape (batch, 2, 13, 8, 8) with contiguous pairs")
        if output.dtype == np.float16:
            function = self._library.mcts_v10_history_pair_batch_f16
        else:
            function = self._library.mcts_v10_history_pair_batch_f32
        status = function(
            _pointer(piece_bitboards), _pointer(repetition_values), batch_size,
            int(output.strides[0] // output.dtype.itemsize), _pointer(output),
        )
        if status != 0:
            raise RuntimeError(f"mcts_v10_history_pair_batch failed with status {status}")

    def write_v10_history_frame_planes(
        self,
        piece_bitboards: np.ndarray,
        black_pov: bool,
        repetition_value: float,
        out: np.ndarray,
    ) -> None:
        """Write a single 13-plane history frame through the native kernel."""
        if (
            not isinstance(piece_bitboards, np.ndarray)
            or piece_bitboards.dtype != np.uint64
            or piece_bitboards.shape != (12,)
            or not piece_bitboards.flags.c_contiguous
            or not piece_bitboards.flags.aligned
        ):
            raise ValueError("piece_bitboards must be contiguous uint64 with shape (12,)")
        if (
            not isinstance(out, np.ndarray)
            or out.shape != (13, 8, 8)
            or not out.flags.c_contiguous
            or not out.flags.aligned
            or not out.flags.writeable
        ):
            raise ValueError("out must be a writable C-contiguous array with shape (13, 8, 8)")
        if out.dtype == np.float16:
            function = self._library.mcts_v10_history_frame_f16
        elif out.dtype == np.float32:
            function = self._library.mcts_v10_history_frame_f32
        else:
            raise ValueError("out must use float16 or float32")
        status = function(
            _pointer(piece_bitboards),
            int(bool(black_pov)),
            ctypes.c_float(float(repetition_value)),
            _pointer(out),
        )
        if status != 0:
            raise RuntimeError(f"mcts_v10_history_frame failed with status {status}")

    def write_v10_compact_frame(
        self,
        compact_board,
        black_pov: bool,
        repetition_value: float,
        out: np.ndarray,
        *,
        history: bool,
    ) -> None:
        """Encode a v10 frame directly from the dataset's packed board bytes."""
        try:
            compact = np.frombuffer(compact_board, dtype=np.uint8)
        except (TypeError, ValueError) as exc:
            raise TypeError("compact_board must expose a contiguous byte buffer") from exc
        if compact.shape != (38,):
            raise ValueError("compact_board must contain exactly 38 bytes")
        expected_shape = (13, 8, 8) if history else (32, 8, 8)
        if (
            not isinstance(out, np.ndarray)
            or out.shape != expected_shape
            or not out.flags.c_contiguous
            or not out.flags.aligned
            or not out.flags.writeable
        ):
            raise ValueError(
                f"out must be a writable C-contiguous array with shape {expected_shape}"
            )
        if out.dtype == np.float16:
            suffix = "f16"
        elif out.dtype == np.float32:
            suffix = "f32"
        else:
            raise ValueError("out must use float16 or float32")
        frame_kind = "history" if history else "current"
        function = getattr(
            self._library,
            f"mcts_v10_compact_{frame_kind}_frame_{suffix}",
        )
        status = function(
            _pointer(compact),
            int(bool(black_pov)),
            ctypes.c_float(float(repetition_value)),
            _pointer(out),
        )
        if status != 0:
            raise ValueError(
                f"native compact v10 {frame_kind} frame rejected the packed board "
                f"(status {status})"
            )

    def write_v10_compact_stack(
        self,
        records: np.ndarray,
        current_index: int,
        record_stride: int,
        history_count: int,
        history_capacity: int,
        black_pov: bool,
        repetitions: np.ndarray | None,
        out: np.ndarray,
    ) -> None:
        """Encode compact history rows and the current row into one v10 stack."""
        if (
            not isinstance(records, np.ndarray)
            or records.dtype != np.uint8
            or records.ndim != 1
            or not records.flags.c_contiguous
            or not records.flags.aligned
        ):
            raise ValueError("records must be a contiguous uint8 view of packed rows")
        if record_stride < 52 or records.size % int(record_stride):
            raise ValueError("records length must be divisible by a valid record_stride")
        history_count = int(history_count)
        history_capacity = int(history_capacity)
        if history_count < 0 or history_capacity < history_count:
            raise ValueError("history_count must be between zero and history_capacity")
        if repetitions is not None and (
            not isinstance(repetitions, np.ndarray)
            or repetitions.dtype != np.uint8
            or repetitions.ndim != 1
            or not repetitions.flags.c_contiguous
            or not repetitions.flags.aligned
        ):
            raise ValueError("repetitions must be a contiguous uint8 view or None")
        expected_shape = (13 * history_capacity + 32, 8, 8)
        if (
            not isinstance(out, np.ndarray)
            or out.shape != expected_shape
            or not out.flags.c_contiguous
            or not out.flags.aligned
            or not out.flags.writeable
        ):
            raise ValueError(f"out must be a writable contiguous array shaped {expected_shape}")
        if out.dtype == np.float16:
            function = self._library.mcts_v10_compact_stack_f16
        elif out.dtype == np.float32:
            function = self._library.mcts_v10_compact_stack_f32
        else:
            raise ValueError("out must use float16 or float32")
        rep_ptr = _pointer(repetitions) if repetitions is not None else ctypes.c_void_p()
        rep_count = repetitions.size if repetitions is not None else 0
        status = function(
            _pointer(records),
            records.size // int(record_stride),
            int(record_stride),
            int(current_index),
            history_count,
            history_capacity,
            int(bool(black_pov)),
            rep_ptr,
            rep_count,
            _pointer(out),
        )
        if status != 0:
            raise ValueError(f"native compact v10 stack encoder failed with status {status}")

    def write_v10_compact_stack_batch(
        self,
        records: np.ndarray,
        indices: np.ndarray,
        record_stride: int,
        history_capacity: int,
        repetitions: np.ndarray | None,
        out: np.ndarray,
    ) -> None:
        """Encode a batch of selected rows, deriving history from game IDs."""
        if (
            not isinstance(records, np.ndarray)
            or records.dtype != np.uint8
            or records.ndim != 1
            or not records.flags.c_contiguous
            or not records.flags.aligned
        ):
            raise ValueError("records must be a contiguous uint8 view of packed rows")
        record_stride = int(record_stride)
        if record_stride < 52 or records.size % record_stride:
            raise ValueError("records length must be divisible by a valid record_stride")
        if (
            not isinstance(indices, np.ndarray)
            or indices.dtype != np.int64
            or indices.ndim != 1
            or not indices.flags.c_contiguous
            or not indices.flags.aligned
        ):
            raise ValueError("indices must be a contiguous int64 vector of packed-row indices")
        history_capacity = int(history_capacity)
        if history_capacity < 0:
            raise ValueError("history_capacity must be non-negative")
        record_count = records.size // record_stride
        if indices.size and (int(indices.min()) < 0 or int(indices.max()) >= record_count):
            raise ValueError("indices reference a row outside the packed record array")
        if repetitions is not None and (
            not isinstance(repetitions, np.ndarray)
            or repetitions.dtype != np.uint8
            or repetitions.ndim != 1
            or repetitions.size != record_count
            or not repetitions.flags.c_contiguous
            or not repetitions.flags.aligned
        ):
            raise ValueError("repetitions must be an aligned uint8 vector with one value per record")
        expected_shape = (indices.size, 13 * history_capacity + 32, 8, 8)
        if (
            not isinstance(out, np.ndarray)
            or out.shape != expected_shape
            or out.dtype not in (np.dtype(np.float16), np.dtype(np.float32))
            or not out.flags.c_contiguous
            or not out.flags.aligned
            or not out.flags.writeable
        ):
            raise ValueError(f"out must be a writable contiguous array shaped {expected_shape}")
        suffix = "f16" if out.dtype == np.float16 else "f32"
        function = getattr(self._library, f"mcts_v10_compact_stack_batch_{suffix}")
        rep_ptr = _pointer(repetitions) if repetitions is not None else ctypes.c_void_p()
        rep_count = repetitions.size if repetitions is not None else 0
        status = function(
            _pointer(records),
            record_count,
            record_stride,
            _pointer(indices),
            indices.size,
            history_capacity,
            rep_ptr,
            rep_count,
            _pointer(out),
        )
        if status != 0:
            raise ValueError(f"native compact v10 batch encoder failed with status {status}")

    def write_v10_current_frame_planes(
        self,
        piece_bitboards: np.ndarray,
        black_to_move: bool,
        castling_flags: int,
        en_passant_square: int,
        halfmove_clock: int,
        repetition_value: float,
        out: np.ndarray,
    ) -> None:
        """Write current piece and derived feature planes for one POV.

        The canonical input is white-first P/N/B/R/Q/K bitboards. The native
        kernel writes pieces 0:12, attacks 20:24, own/opponent occupancy 24:26,
        opponent checker sources 26, signed material deltas 27:32, and all
        board metadata/repetition planes from scalar arguments.
        """
        if (
            not isinstance(piece_bitboards, np.ndarray)
            or piece_bitboards.dtype != np.uint64
            or piece_bitboards.shape != (12,)
            or not piece_bitboards.flags.c_contiguous
            or not piece_bitboards.flags.aligned
        ):
            raise ValueError("piece_bitboards must be contiguous uint64 with shape (12,)")
        if (
            not isinstance(out, np.ndarray)
            or out.shape != (32, 8, 8)
            or not out.flags.c_contiguous
            or not out.flags.aligned
            or not out.flags.writeable
        ):
            raise ValueError("out must be a writable C-contiguous array with shape (32, 8, 8)")
        if out.dtype == np.float16:
            function = self._library.mcts_v10_current_frame_f16
        elif out.dtype == np.float32:
            function = self._library.mcts_v10_current_frame_f32
        else:
            raise ValueError("out must use float16 or float32")
        status = function(
            _pointer(piece_bitboards),
            int(bool(black_to_move)),
            int(castling_flags),
            int(en_passant_square),
            int(halfmove_clock),
            ctypes.c_float(float(repetition_value)),
            _pointer(out),
        )
        if status != 0:
            raise RuntimeError(f"mcts_v10_current_frame failed with status {status}")

    def write_v10_current_frame_pair_planes(
        self,
        piece_bitboards: np.ndarray,
        castling_flags: int,
        en_passant_square: int,
        halfmove_clock: int,
        repetition_value: float,
        out: np.ndarray,
    ) -> None:
        """Write both current frames from canonical white-first piece masks.

        Output shape is ``(2, 32, 8, 8)`` in white then black POV order. The
        native kernel computes each king's checker sources independently.
        Repetition and metadata planes 12:20 are filled from the scalars.
        """
        if (
            not isinstance(piece_bitboards, np.ndarray)
            or piece_bitboards.dtype != np.uint64
            or piece_bitboards.shape != (12,)
            or not piece_bitboards.flags.c_contiguous
            or not piece_bitboards.flags.aligned
        ):
            raise ValueError("piece_bitboards must be contiguous uint64 with shape (12,)")
        if (
            not isinstance(out, np.ndarray)
            or out.shape != (2, 32, 8, 8)
            or not out.flags.c_contiguous
            or not out.flags.aligned
            or not out.flags.writeable
        ):
            raise ValueError("out must be a writable C-contiguous array with shape (2, 32, 8, 8)")
        if out.dtype == np.float16:
            function = self._library.mcts_v10_current_frame_pair_f16
        elif out.dtype == np.float32:
            function = self._library.mcts_v10_current_frame_pair_f32
        else:
            raise ValueError("out must use float16 or float32")
        status = function(
            _pointer(piece_bitboards),
            int(castling_flags),
            int(en_passant_square),
            int(halfmove_clock),
            ctypes.c_float(float(repetition_value)),
            _pointer(out),
        )
        if status != 0:
            raise RuntimeError(f"mcts_v10_current_frame_pair failed with status {status}")

    def encode_move_hash(self, move_hash: int, black: bool) -> int:
        index = self._library.mcts_encode_move_hash(move_hash, int(black))
        if index < 0:
            raise ValueError(f"Invalid native policy move hash {move_hash}, black={black}")
        return index

    def encode_move_hashes(
        self,
        move_hashes: np.ndarray,
        node_offsets: np.ndarray,
        black_to_move: np.ndarray,
        output: np.ndarray,
    ) -> None:
        move_hashes = np.asarray(move_hashes, dtype=np.int64)
        node_offsets = np.asarray(node_offsets, dtype=np.int32)
        black_to_move = np.asarray(black_to_move, dtype=np.uint8)
        output = np.asarray(output)
        if move_hashes.ndim != 1 or not move_hashes.flags.c_contiguous:
            raise ValueError("move_hashes must be a contiguous int64 vector")
        if node_offsets.ndim != 1 or not node_offsets.flags.c_contiguous:
            raise ValueError("node_offsets must be a contiguous int32 vector")
        if black_to_move.ndim != 1 or not black_to_move.flags.c_contiguous:
            raise ValueError("black_to_move must be a contiguous uint8 vector")
        if output.dtype != np.int32 or output.ndim != 1 or not output.flags.c_contiguous:
            raise ValueError("output must be a contiguous int32 vector")
        node_count = int(black_to_move.shape[0])
        if node_count <= 0 or node_offsets.shape != (node_count + 1,):
            raise ValueError("node_offsets must have one more entry than black_to_move")
        if int(node_offsets[0]) != 0 or int(node_offsets[-1]) != int(move_hashes.size):
            raise ValueError("node_offsets do not cover move_hashes")
        if output.shape != move_hashes.shape:
            raise ValueError("output shape must match move_hashes")
        status = int(
            self._library.mcts_encode_move_hashes(
                _pointer(move_hashes),
                _pointer(node_offsets),
                _pointer(black_to_move),
                node_count,
                _pointer(output),
            )
        )
        if status != 0:
            raise RuntimeError(f"mcts_encode_move_hashes failed with status {status}")

    def completed_q(
        self,
        visits: np.ndarray,
        value_sums: np.ndarray,
        priors: np.ndarray,
        raw_value: float,
        use_mixed_value: bool,
        q_range_floor: float,
        output: np.ndarray,
        q_confidence_visits: float = 0.0,
        evidence: np.ndarray | None = None,
        *,
        normalize: bool = True,
    ) -> None:
        if evidence is not None and (
            evidence.dtype != np.float64 or evidence.shape != (visits.size, 4)
            or not evidence.flags.c_contiguous
        ):
            raise ValueError("completed_q evidence must be a contiguous float64 (edges, 4) array")
        if (output.dtype != np.float64 or output.size < visits.size
                or not output.flags.c_contiguous or not output.flags.writeable):
            raise ValueError("completed_q requires a writable contiguous float64 output per edge")
        status = self._library.mcts_completed_q(
            _pointer(visits), _pointer(value_sums), _pointer(priors), visits.size,
            raw_value, int(use_mixed_value), q_range_floor, q_confidence_visits,
            _pointer(output), None if evidence is None else _pointer(evidence),
            int(normalize),
        )
        if status != 0:
            raise RuntimeError(f"mcts_completed_q failed with status {status}")

    def improved_policy(
        self,
        log_priors: np.ndarray,
        priors: np.ndarray,
        completed_q: np.ndarray,
        max_visit: float,
        c_visit: float,
        c_scale: float,
        q_scale_visit_knee: float,
        q_scale_visit_exponent: float,
        output: np.ndarray,
    ) -> None:
        status = self._library.mcts_improved_policy(
            _pointer(log_priors), _pointer(priors), _pointer(completed_q),
            log_priors.size, max_visit, c_visit, c_scale,
            q_scale_visit_knee, q_scale_visit_exponent, _pointer(output),
        )
        if status != 0:
            raise RuntimeError(f"mcts_improved_policy failed with status {status}")

    def select_root(
        self,
        log_priors: np.ndarray,
        gumbel: np.ndarray,
        completed_q: np.ndarray,
        initial_visits: np.ndarray,
        pass_initial_visits: np.ndarray,
        visits: np.ndarray,
        total_counts: np.ndarray,
        virtual_losses: np.ndarray,
        considered_visit: float,
        c_visit: float,
        c_scale: float,
        q_scale_visit_knee: float,
        q_scale_visit_exponent: float,
        apply_virtual_loss: bool,
        q_scale_total_visits: bool = False,
    ) -> int:
        return int(self._library.mcts_select_root(
            _pointer(log_priors), _pointer(gumbel), _pointer(completed_q),
            _pointer(initial_visits), _pointer(pass_initial_visits),
            _pointer(visits), _pointer(total_counts), _pointer(virtual_losses),
            log_priors.size, considered_visit,
            c_visit, c_scale, q_scale_visit_knee, q_scale_visit_exponent,
            int(apply_virtual_loss), int(q_scale_total_visits),
        ))

    def final_action_eligible(
        self,
        log_priors: np.ndarray,
        gumbel: np.ndarray,
        completed_q: np.ndarray,
        initial_visits: np.ndarray,
        pass_initial_visits: np.ndarray,
        visits: np.ndarray,
        final_visit_threshold: float,
        c_visit: float,
        c_scale: float,
        q_scale_visit_knee: float,
        q_scale_visit_exponent: float,
        q_scale_total_visits: bool = False,
    ) -> int:
        return int(self._library.mcts_final_action_eligible(
            _pointer(log_priors), _pointer(gumbel), _pointer(completed_q),
            _pointer(initial_visits), _pointer(pass_initial_visits),
            _pointer(visits), log_priors.size, float(final_visit_threshold),
            c_visit, c_scale, q_scale_visit_knee, q_scale_visit_exponent,
            int(q_scale_total_visits),
        ))

    def final_action(
        self,
        log_priors: np.ndarray,
        gumbel: np.ndarray,
        completed_q: np.ndarray,
        initial_visits: np.ndarray,
        visits: np.ndarray,
        c_visit: float,
        c_scale: float,
        q_scale_visit_knee: float,
        q_scale_visit_exponent: float,
        q_scale_total_visits: bool = False,
    ) -> int:
        return int(self._library.mcts_final_action(
            _pointer(log_priors), _pointer(gumbel), _pointer(completed_q),
            _pointer(initial_visits), _pointer(visits), log_priors.size,
            c_visit, c_scale, q_scale_visit_knee, q_scale_visit_exponent,
            int(q_scale_total_visits),
        ))

    def soften_policy(
        self,
        probabilities: np.ndarray,
        temperature: float,
        output: np.ndarray,
    ) -> None:
        status = self._library.mcts_soften_policy(
            _pointer(probabilities), probabilities.size, temperature, _pointer(output),
        )
        if status != 0:
            raise RuntimeError(f"mcts_soften_policy failed with status {status}")

    def create_forest(
        self,
        roots,
        *,
        c_visit: float,
        c_scale: float,
        q_scale_visit_knee: float,
        q_scale_visit_exponent: float,
        q_range_floor: float,
        use_mixed_value: bool,
        q_confidence_visits: float = 0.0,
    ):
        return NativeMCTSForest(
            self,
            roots,
            c_visit=c_visit,
            c_scale=c_scale,
            q_scale_visit_knee=q_scale_visit_knee,
            q_scale_visit_exponent=q_scale_visit_exponent,
            q_range_floor=q_range_floor,
            q_confidence_visits=q_confidence_visits,
            use_mixed_value=use_mixed_value,
        )

class NativeMCTSForest:
    """Persistent native tree for traversal, virtual visits and backup."""

    def __init__(
        self,
        kernels: NativeMCTSKernels,
        roots,
        *,
        c_visit: float,
        c_scale: float,
        q_scale_visit_knee: float,
        q_scale_visit_exponent: float,
        q_range_floor: float,
        use_mixed_value: bool,
        q_confidence_visits: float = 0.0,
    ):
        self.kernels = kernels
        self._lib = kernels._library
        self._context = self._lib.mcts_forest_create(
            float(c_visit),
            float(c_scale),
            float(q_scale_visit_knee),
            float(q_scale_visit_exponent),
            float(q_range_floor),
            float(q_confidence_visits),
            int(bool(use_mixed_value)),
            4096,
            65536,
        )
        if not self._context:
            raise RuntimeError("mcts_forest_create failed")
        self._poisoned = False
        self.nodes = []
        self._node_ids = {}
        self._native_expanded = set()
        self.root_ids = []
        self._active_roots = {}
        self._tree_ids = {}
        self._next_tree_id = 1
        self._prepare_calls = 0
        self._released_since_compact = 0
        self._nodes_after_compact = 0
        # Compaction only removes nodes made unreachable by changing or
        # releasing roots. Searches that keep the same roots can grow their
        # reachable trees, but a periodic compaction cannot reclaim anything.
        self._roots_changed_since_compact = False
        try:
            self.root_ids = self._import_roots(list(roots))
        except Exception:
            self.close()
            raise

    @property
    def active(self) -> bool:
        return bool(self._context) and not self._poisoned

    @property
    def node_count(self) -> int:
        return int(self._lib.mcts_forest_node_count(self._context))

    @property
    def edge_count(self) -> int:
        return int(self._lib.mcts_forest_edge_count(self._context))

    def close(self) -> None:
        context = self._context
        if context:
            # Clear the handle first so a failed destroy is never retried by
            # close(), __del__(), or a later SearchSession cleanup.
            self._context = None
            self._lib.mcts_forest_destroy(context)

    def _poison_and_discard(self, cause: BaseException) -> None:
        """Invalidate a forest after a native failure without inspecting it.

        Once a native operation reports corruption (or raises an access
        violation), no release/compaction call may safely traverse its arrays.
        Destroying the opaque context is the only permitted cleanup. Preserve
        the triggering exception if even that cleanup fails.
        """
        self._poisoned = True
        context = self._context
        self._context = None
        if context:
            try:
                self._lib.mcts_forest_destroy(context)
            except Exception as cleanup_error:
                try:
                    cause.add_note(
                        f"native forest destroy also failed after poisoning: {cleanup_error}"
                    )
                except Exception:
                    pass

    def _raise_native_failure(self, message: str, status: int):
        error = RuntimeError(f"{message} failed with status {status}")
        self._poison_and_discard(error)
        raise error

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    @staticmethod
    def _raw_value(node) -> float:
        value = getattr(node, "raw_value", None)
        return float("nan") if value is None else float(value)

    def _tree_id(self, tree_key) -> int:
        tree_id = self._tree_ids.get(tree_key)
        if tree_id is None:
            tree_id = self._next_tree_id
            self._next_tree_id += 1
            if tree_id <= 0 or tree_id >= (1 << 64):
                raise RuntimeError("native MCTS tree scope identifiers were exhausted")
            self._tree_ids[tree_key] = tree_id
        return int(tree_id)

    def _add_python_node(self, node, parent_id: int, parent_edge: int) -> int:
        existing = self._node_ids.get(id(node))
        if existing is not None:
            return int(existing)
        node_id = int(self._lib.mcts_forest_add_node(
            self._context,
            int(parent_id),
            int(parent_edge),
            int(bool(getattr(node, "expanded", False))),
            self._raw_value(node),
            int(getattr(node, "_root_visit_count", 0) or 0),
            float(getattr(node, "_root_value_sum", 0.0) or 0.0),
            int(getattr(node, "_root_virtual_loss", 0) or 0),
        ))
        if node_id < 0:
            raise RuntimeError(f"mcts_forest_add_node failed with status {node_id}")
        if node_id != len(self.nodes):
            raise RuntimeError(
                f"native node id is not dense: expected {len(self.nodes)}, got {node_id}"
            )
        self.nodes.append(node)
        self._node_ids[id(node)] = node_id
        return node_id

    def _import_roots(self, roots):
        pending = []
        queued_ids = set()
        imported_root_ids = []
        for root in roots:
            root_id = self._add_python_node(root, -1, -1)
            imported_root_ids.append(root_id)
            if root_id not in queued_ids:
                pending.append((root_id, root))
                queued_ids.add(root_id)

        cursor = 0
        while cursor < len(pending):
            node_id, node = pending[cursor]
            cursor += 1
            if (
                node_id in self._native_expanded
                or not bool(getattr(node, "expanded", False))
            ):
                continue
            edges = node.edges
            child_ids = np.full(len(edges.moves), -1, dtype=np.int32)
            for edge_index, child in enumerate(edges._nodes or ()):
                if child is None:
                    continue
                child_id = self._add_python_node(child, node_id, edge_index)
                child_ids[edge_index] = child_id
                if child_id not in queued_ids:
                    pending.append((child_id, child))
                    queued_ids.add(child_id)
            status = self._lib.mcts_forest_set_edges(
                self._context,
                node_id,
                _pointer(np.ascontiguousarray(edges.base_priors, dtype=np.float32)),
                _pointer(np.ascontiguousarray(edges.visit_counts, dtype=np.int32)),
                _pointer(np.ascontiguousarray(edges.value_sums, dtype=np.float32)),
                _pointer(np.ascontiguousarray(edges.virtual_losses, dtype=np.int16)),
                _pointer(child_ids),
                len(edges.moves),
            )
            if status != 0:
                raise RuntimeError(f"mcts_forest_set_edges failed with status {status}")
            self._native_expanded.add(node_id)
        return imported_root_ids

    def prepare_roots(self, roots, tree_keys) -> None:
        """Bind current Python roots without rebuilding the persistent forest."""
        if len(roots) != len(tree_keys):
            raise ValueError("native root/key size mismatch")

        prepared_ids = []
        roots_changed = False
        for root, tree_key in zip(roots, tree_keys):
            tree_id = self._tree_id(tree_key)
            previous = self._active_roots.get(tree_key)
            node_id = self._node_ids.get(id(root))
            if node_id is None:
                node_id = self._import_roots([root])[0]
                # Adding a new game does not orphan any previous branches.
                roots_changed = roots_changed or previous is not None
            elif previous is None or int(previous[1]) != int(node_id):
                roots_changed = True
                root_visits = int(getattr(root, "visit_count", 0) or 0)
                root_value_sum = float(getattr(root, "value_sum", 0.0) or 0.0)
                root_virtual_loss = int(getattr(root, "virtual_loss", 0) or 0)
                raw_value = self._raw_value(root)
                # Descendant edge statistics already live in the native tree.
                # Pull only this node's edges before making it the new root.
                self.sync_node(root, sync_root_stats=False)
                status = self._lib.mcts_forest_reroot(
                    self._context,
                    int(node_id),
                    raw_value,
                    root_visits,
                    root_value_sum,
                    root_virtual_loss,
                )
                if status != 0:
                    raise RuntimeError(f"mcts_forest_reroot failed with status {status}")
            else:
                # Refresh the Python root view before dynamic-budget and
                # tree-reuse telemetry read its counters.
                self.sync_node(root)

            status = int(self._lib.mcts_forest_bind_tree(
                self._context,
                int(node_id),
                tree_id,
            ))
            if status != 0:
                raise RuntimeError(f"mcts_forest_bind_tree failed with status {status}")

            self._active_roots[tree_key] = (root, int(node_id))
            prepared_ids.append(int(node_id))

        self.root_ids = prepared_ids
        self._roots_changed_since_compact = (
            self._roots_changed_since_compact or roots_changed
        )
        self._prepare_calls += 1
        # A full self-play batch can create 12k+ nodes per ply. Bound the
        # discarded branches retained between sweeps by growth, not just plies.
        # Amortize rebuilding the mapping if most of a large forest survives.
        growth_limit = max(8192, self._nodes_after_compact // 2)
        if (
            self._roots_changed_since_compact
            and (
                self._released_since_compact >= 8
                or len(self.nodes) - self._nodes_after_compact >= growth_limit
                or self._prepare_calls % 16 == 0
            )
        ):
            self.compact()
            self.root_ids = [
                int(self._active_roots[tree_key][1])
                for tree_key in tree_keys
            ]

    def release_tree(self, tree_key) -> None:
        if not self.active:
            # A poisoned forest has already discarded its opaque context.
            # Python-side cleanup can proceed without touching native arrays.
            self._tree_ids.pop(tree_key, None)
            self._active_roots.pop(tree_key, None)
            return
        tree_id = self._tree_ids.pop(tree_key, None)
        if tree_id is not None:
            try:
                status = int(self._lib.mcts_forest_release_tree(
                    self._context,
                    int(tree_id),
                ))
            except OSError as error:
                self._poison_and_discard(error)
                raise
            if status != 0:
                self._raise_native_failure("mcts_forest_release_tree", status)
        if self._active_roots.pop(tree_key, None) is not None:
            self._released_since_compact += 1
            self._roots_changed_since_compact = True
        if not self._active_roots and self.node_count:
            self.compact()

    def compact(self) -> None:
        """Drop nodes unreachable from registered game roots entirely in C++."""
        if not self.active:
            return
        old_count = self.node_count
        if old_count <= 0:
            self.root_ids = []
            self._nodes_after_compact = 0
            self._released_since_compact = 0
            self._roots_changed_since_compact = False
            return

        active_items = list(self._active_roots.items())
        active_ids = np.ascontiguousarray(
            [entry[1][1] for entry in active_items],
            dtype=np.int32,
        )
        old_to_new = np.empty(old_count, dtype=np.int32)
        try:
            status = self._lib.mcts_forest_compact(
                self._context,
                _pointer(active_ids),
                int(active_ids.size),
                _pointer(old_to_new),
                int(old_to_new.size),
            )
        except OSError as error:
            self._poison_and_discard(error)
            raise
        if status < 0:
            self._raise_native_failure("mcts_forest_compact", status)

        new_count = int(status)
        # Read the native int32 buffer directly so each loop gets a Python int
        # without allocating a NumPy scalar or a second Python list the size of
        # the whole forest.
        old_to_new_ids = memoryview(old_to_new).cast("B").cast("i")
        new_nodes = [None] * new_count
        for old_id, new_id in enumerate(old_to_new_ids):
            if new_id >= 0:
                new_nodes[new_id] = self.nodes[old_id]
        if any(node is None for node in new_nodes):
            error = RuntimeError("native compaction returned a sparse node mapping")
            self._poison_and_discard(error)
            raise error

        self.nodes = new_nodes
        self._nodes_after_compact = new_count
        self._node_ids = {id(node): node_id for node_id, node in enumerate(new_nodes)}
        self._native_expanded = {
            old_to_new_ids[old_id]
            for old_id in self._native_expanded
            if old_to_new_ids[old_id] >= 0
        }
        self._active_roots = {
            tree_key: (root, old_to_new_ids[old_node_id])
            for tree_key, (root, old_node_id) in active_items
            if old_to_new_ids[old_node_id] >= 0
        }
        self.root_ids = [
            old_to_new_ids[root_id]
            for root_id in self.root_ids
            if old_to_new_ids[root_id] >= 0
        ]
        self._released_since_compact = 0
        self._roots_changed_since_compact = False

    def configure_root_states(self, states) -> None:
        for root_id, state in zip(self.root_ids, states):
            if not state:
                continue
            initial = np.ascontiguousarray(state["initial_visits"], dtype=np.int32)
            pass_initial = np.ascontiguousarray(
                state.get("pass_initial_visits", state["initial_visits"]),
                dtype=np.int32,
            )
            gumbel = np.ascontiguousarray(state["gumbel"], dtype=np.float64)
            sequence = np.ascontiguousarray(state.get("sequence", ()), dtype=np.int32)
            if initial.size != gumbel.size or initial.size != pass_initial.size:
                raise ValueError("native root state size mismatch")
            root = self.nodes[root_id]
            if initial.size != len(root.edges.moves):
                raise ValueError(
                    "native root state does not match the current root edges"
                )
            status = self._lib.mcts_forest_configure_root(
                self._context,
                int(root_id),
                _pointer(initial),
                _pointer(pass_initial),
                _pointer(gumbel),
                int(initial.size),
                _pointer(sequence),
                int(sequence.size),
                int(bool(state.get("q_scale_total_visits", False))),
            )
            if status != 0:
                raise RuntimeError(
                    f"mcts_forest_configure_root failed with status {status}"
                )

    def configure_root_pass(self, states) -> None:
        """Update only pass-local data for roots configured earlier in a search."""
        for root_id, state in zip(self.root_ids, states):
            if not state:
                continue
            pass_initial = np.ascontiguousarray(
                state.get("pass_initial_visits", state["initial_visits"]),
                dtype=np.int32,
            )
            sequence = np.ascontiguousarray(state.get("sequence", ()), dtype=np.int32)
            root = self.nodes[root_id]
            if pass_initial.size != len(root.edges.moves):
                raise ValueError(
                    "native root pass state does not match the current root edges"
                )
            status = self._lib.mcts_forest_configure_root_pass(
                self._context,
                int(root_id),
                _pointer(pass_initial),
                int(pass_initial.size),
                _pointer(sequence),
                int(sequence.size),
            )
            if status != 0:
                raise RuntimeError(
                    "mcts_forest_configure_root_pass failed with status "
                    f"{status}"
                )

    def _ensure_python_leaf(
        self,
        leaf_id: int,
        parent_id: int,
        parent_edge: int,
    ):
        if leaf_id < len(self.nodes):
            node = self.nodes[leaf_id]
            if node is None:
                raise RuntimeError(f"native leaf {leaf_id} has an empty Python mapping")
            return node
        if leaf_id != len(self.nodes):
            raise RuntimeError(
                f"native leaf id is not dense: expected {len(self.nodes)}, got {leaf_id}"
            )
        if parent_id < 0 or parent_id >= len(self.nodes):
            raise RuntimeError(f"native leaf {leaf_id} has invalid parent {parent_id}")
        parent = self.nodes[parent_id]
        child = parent.edges.get_or_create_child(parent, int(parent_edge))
        self.nodes.append(child)
        self._node_ids[id(child)] = leaf_id
        return child

    def schedule_batch(self, remaining, windows, roots, capacity, cursor):
        """Schedule one pass, respecting expansion barriers and feedback windows."""
        games = len(remaining)
        if not (games == len(roots) == len(windows) == len(self.root_ids)):
            raise ValueError("MCTS scheduler requires one budget, window and ID per root")
        if not (0 <= cursor < games and 0 < capacity <= 0x7fffffff):
            raise ValueError("Invalid MCTS schedule cursor or capacity")
        for i, root in enumerate(roots):
            if root is not None and not root.expanded:
                windows[i] = 1
        state = np.asarray((remaining, windows, self.root_ids), dtype=np.int32)
        offset = 2 * games
        output = np.empty(offset + 2 * capacity, dtype=np.int32)
        count = self._lib.mcts_schedule_batch(
            _pointer(state), _pointer(output), games, capacity, cursor,
        )
        if count <= 0 or count > capacity:
            raise RuntimeError(f"Native MCTS scheduler made no progress (count={count})")
        remaining[:] = state[0].tolist()
        indices = output[offset:offset + count].tolist()
        ids = output[offset + capacity:offset + capacity + count]
        return indices, ids, output[:games].tolist(), (indices[-1] + 1) % games

    def select_batch(self, game_indices, *, return_proofs=False):
        root_ids = np.asarray([self.root_ids[int(i)] for i in game_indices], dtype=np.int32)
        return self.select_root_ids(root_ids, return_proofs=return_proofs)

    def select_root_ids(self, root_ids, *, return_proofs=False):
        root_ids = np.ascontiguousarray(root_ids, dtype=np.int32)
        count = int(root_ids.size)
        selection_ids = np.empty(count, dtype=np.int32)
        leaf_ids = np.empty(count, dtype=np.int32)
        parent_ids = np.empty(count, dtype=np.int32)
        parent_edges = np.empty(count, dtype=np.int32)
        depths = np.empty(count, dtype=np.int32)
        solved_values = np.empty(count, dtype=np.int8)
        try:
            status = self._lib.mcts_forest_select_batch(
                self._context,
                _pointer(root_ids),
                count,
                _pointer(selection_ids),
                _pointer(leaf_ids),
                _pointer(parent_ids),
                _pointer(parent_edges),
                _pointer(depths),
                _pointer(solved_values),
            )
        except OSError as error:
            self._poison_and_discard(error)
            raise
        if status not in (0, 1):
            self._raise_native_failure("mcts_forest_select_batch", status)
        try:
            leaves = [
                self._ensure_python_leaf(int(leaf), int(parent), int(edge))
                for leaf, parent, edge in zip(leaf_ids, parent_ids, parent_edges)
            ]
        except Exception as error:
            # Native selection has already mutated visit/virtual-loss state.
            # A Python/native mapping mismatch cannot be repaired by traversing
            # or compacting this context.
            self._poison_and_discard(error)
            raise
        if return_proofs:
            known = solved_values if status else None
            return leaves, selection_ids, depths, known
        return leaves, selection_ids, depths

    def sync_expansions(self, nodes) -> None:
        seen = set()
        pending_nodes = []
        node_ids = []
        for node in nodes:
            node_id = self._node_ids[id(node)]
            if node_id in seen or node_id in self._native_expanded or not node.expanded:
                continue
            seen.add(node_id)
            pending_nodes.append(node)
            node_ids.append(node_id)
        if not pending_nodes:
            return

        node_ids_array = np.ascontiguousarray(node_ids, dtype=np.int32)
        offsets = np.empty(len(pending_nodes) + 1, dtype=np.int32)
        offsets[0] = 0
        prior_arrays = []
        raw_values = np.empty(len(pending_nodes), dtype=np.float64)
        for index, node in enumerate(pending_nodes):
            priors = np.ascontiguousarray(node.edges.base_priors, dtype=np.float32)
            prior_arrays.append(priors)
            offsets[index + 1] = offsets[index] + int(priors.size)
            raw_values[index] = self._raw_value(node)
        flat_priors = (
            np.concatenate(prior_arrays)
            if int(offsets[-1]) > 0
            else np.empty(0, dtype=np.float32)
        )
        try:
            status = self._lib.mcts_forest_expand_batch(
                self._context,
                _pointer(node_ids_array),
                _pointer(offsets),
                _pointer(flat_priors),
                _pointer(raw_values),
                int(node_ids_array.size),
            )
        except OSError as error:
            self._poison_and_discard(error)
            raise
        if status < 0:
            self._raise_native_failure("mcts_forest_expand_batch", status)
        self._native_expanded.update(node_ids)

    def backup_batch(self, selection_ids, values) -> None:
        selection_ids = np.ascontiguousarray(selection_ids, dtype=np.int32)
        values = np.ascontiguousarray(values, dtype=np.float64)
        if selection_ids.size != values.size:
            raise ValueError("native backup batch size mismatch")
        try:
            status = self._lib.mcts_forest_backup_batch(
                self._context,
                _pointer(selection_ids),
                _pointer(values),
                int(values.size),
            )
        except OSError as error:
            self._poison_and_discard(error)
            raise
        if status != 0:
            self._raise_native_failure("mcts_forest_backup_batch", status)

    def mark_terminal(self, selection_ids, exact_values) -> None:
        """Record exact leaf WDL values and propagate proofs without backing up.

        Values are from each selected leaf's side-to-move perspective and must
        be -1 (loss), 0 (draw), or +1 (win). The caller still backs up every
        selected path together through :meth:`backup_batch`.
        """
        selection_ids = np.ascontiguousarray(selection_ids, dtype=np.int32)
        raw_values = np.asarray(exact_values)
        try:
            numeric_values = np.asarray(raw_values, dtype=np.float64)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("native terminal values must be numeric WDL values") from error
        if not np.all(np.isfinite(numeric_values)) or np.any(
            (numeric_values != -1.0)
            & (numeric_values != 0.0)
            & (numeric_values != 1.0)
        ):
            raise ValueError("native terminal values must be in {-1, 0, +1}")
        exact_values = np.ascontiguousarray(numeric_values, dtype=np.int8)
        if selection_ids.size != exact_values.size:
            raise ValueError("native terminal proof batch size mismatch")
        if not selection_ids.size:
            return
        try:
            status = self._lib.mcts_forest_mark_terminal_batch(
                self._context,
                _pointer(selection_ids),
                _pointer(exact_values),
                int(selection_ids.size),
            )
        except OSError as error:
            self._poison_and_discard(error)
            raise
        if status != 0:
            self._raise_native_failure("mcts_forest_mark_terminal_batch", status)

    def root_action_proofs(self):
        """Return None for roots without proofs, otherwise WDL with 2 for unknown."""
        proofs = []
        for root_id in self.root_ids:
            count = len(self.nodes[root_id].edges.moves)
            values = np.empty(count, dtype=np.int8)
            try:
                status = int(self._lib.mcts_forest_export_action_proofs(
                    self._context,
                    int(root_id),
                    _pointer(values),
                    int(count),
                ))
            except OSError as error:
                self._poison_and_discard(error)
                raise
            if status == 0:
                proofs.append(None)
                continue
            if status != count:
                self._raise_native_failure("mcts_forest_export_action_proofs", status)
            proofs.append(values)
        return proofs

    def sync_node(self, node, sync_root_stats=True) -> None:
        node_id = self._node_ids[id(node)]
        edges = node.edges
        root_visits = ctypes.c_int32()
        root_value_sum = ctypes.c_double()
        root_virtual_loss = ctypes.c_int32()
        try:
            count = int(self._lib.mcts_forest_export_node(
                self._context,
                int(node_id),
                ctypes.byref(root_visits),
                ctypes.byref(root_value_sum),
                ctypes.byref(root_virtual_loss),
                _pointer(edges.visit_counts),
                _pointer(edges.value_sums),
                _pointer(edges.virtual_losses),
                _pointer(edges.total_counts),
                int(len(edges.moves)),
            ))
        except OSError as error:
            self._poison_and_discard(error)
            raise
        if count < 0:
            self._raise_native_failure("mcts_forest_export_node", count)
        if sync_root_stats:
            node._root_visit_count = int(root_visits.value)
            node._root_value_sum = float(root_value_sum.value)
            node._root_virtual_loss = int(root_virtual_loss.value)
        if count:
            edges.total_count_sum = float(edges.total_counts.sum(dtype=np.float64))
            edges.mark_search_stats_changed()

    def sync_roots(self) -> None:
        for root_id in self.root_ids:
            self.sync_node(self.nodes[root_id])

    def sync_all(self) -> None:
        node_count = int(self._lib.mcts_forest_node_count(self._context))
        edge_count = int(self._lib.mcts_forest_edge_count(self._context))
        if node_count != len(self.nodes):
            raise RuntimeError(
                f"native/Python node mapping mismatch: {node_count} != {len(self.nodes)}"
            )
        node_edge_begins = np.empty(node_count, dtype=np.int32)
        node_edge_counts = np.empty(node_count, dtype=np.int32)
        root_visits = np.empty(node_count, dtype=np.int32)
        root_value_sums = np.empty(node_count, dtype=np.float64)
        root_virtual_losses = np.empty(node_count, dtype=np.int32)
        edge_visits = np.empty(edge_count, dtype=np.int32)
        edge_value_sums = np.empty(edge_count, dtype=np.float32)
        edge_virtual_losses = np.empty(edge_count, dtype=np.int16)
        edge_total_counts = np.empty(edge_count, dtype=np.float32)
        status = self._lib.mcts_forest_export_all(
            self._context,
            _pointer(node_edge_begins),
            _pointer(node_edge_counts),
            _pointer(root_visits),
            _pointer(root_value_sums),
            _pointer(root_virtual_losses),
            _pointer(edge_visits),
            _pointer(edge_value_sums),
            _pointer(edge_virtual_losses),
            _pointer(edge_total_counts),
            node_count,
            edge_count,
        )
        if status != 0:
            raise RuntimeError(f"mcts_forest_export_all failed with status {status}")
        for node_id, node in enumerate(self.nodes):
            node._root_visit_count = int(root_visits[node_id])
            node._root_value_sum = float(root_value_sums[node_id])
            node._root_virtual_loss = int(root_virtual_losses[node_id])
            count = int(node_edge_counts[node_id])
            if count <= 0:
                continue
            begin = int(node_edge_begins[node_id])
            end = begin + count
            edges = node.edges
            if count != len(edges.moves):
                raise RuntimeError(
                    f"native edge count mismatch for node {node_id}: "
                    f"{count} != {len(edges.moves)}"
                )
            np.copyto(edges.visit_counts, edge_visits[begin:end])
            np.copyto(edges.value_sums, edge_value_sums[begin:end])
            np.copyto(edges.virtual_losses, edge_virtual_losses[begin:end])
            np.copyto(edges.total_counts, edge_total_counts[begin:end])
            edges.total_count_sum = float(edges.total_counts.sum(dtype=np.float64))
            edges.mark_search_stats_changed()


def get_native_mcts() -> NativeMCTSKernels:
    """Return the process-local C++ backend or raise a clear setup error."""
    global _INSTANCE
    disabled = str(os.environ.get("CHESS_NATIVE_MCTS", "1")).strip().lower()
    if disabled in {"0", "false", "no", "off"}:
        raise RuntimeError(
            "Native MCTS C++ is required but CHESS_NATIVE_MCTS disables it; "
            "remove that setting to use the required backend."
        )
    if _INSTANCE is not None:
        return _INSTANCE
    with _INSTANCE_LOCK:
        if _INSTANCE is not None:
            return _INSTANCE
        source = _source_path()
        if not source.is_file():
            raise RuntimeError(f"native MCTS C++ source is missing: {source}")
        try:
            _INSTANCE = NativeMCTSKernels(_build_library(source, _find_compiler()))
        except Exception as exc:
            raise RuntimeError(
                "Required native MCTS C++ backend could not be built or loaded. "
                "Check that g++ or clang++ is installed and CHESS_CXX points to "
                "a working compiler, then inspect the build error below."
            ) from exc
        return _INSTANCE
