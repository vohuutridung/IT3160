"""Dataset & encoding utilities for Proposal §4.4 component ablations.

Kept separate from ``canonical.py`` and ``action_encoding.py`` so ``official-v1``
encoder checksums remain completely immutable.

Provides:
1. Non-canonical 18x8x8 board encoding (fixed White perspective + side-to-move plane)
   and matching 4672-action move encoder/decoder for both White and Black.
2. Natural-phase sampling:
   - ``sample_game_natural`` / ``build_natural_from_pgns``: uniform reservoir
     sampling across all plies of each game (ignoring phase), excluding any
     position present in validation/test to guarantee zero leakage.
   - ``export_natural_resampled_h5``: fast controlled natural-phase subset built
     directly from ``official-v1/train.h5`` with empirical phase ratios.
3. ``export_non_canonical_h5``: row-aligned 18-channel HDF5 export from a
   ``*_meta.parquet`` (matching ``official-v1`` row-for-row).
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
from typing import Iterable, Sequence

import chess
import h5py
import numpy as np
import pyarrow.parquet as pq

from .action_encoding import (
    KNIGHT_DIRECTIONS, KNIGHT_DIRECTION_TO_INDEX, KNIGHT_PLANES, NUM_SQUARES,
    QUEEN_DIRECTIONS, QUEEN_DIRECTION_TO_INDEX, QUEEN_PLANES,
    UNDERPROMOTION_PIECES, UNDERPROMOTION_PIECE_TO_INDEX, UNDERPROMOTION_START,
    _sign, _validate_board,
)
from .canonical import PIECE_CHANNELS
from .deduplication import game_content_hash, position_hash
from .pgn_parser import ParsedGame, _parse_elo, iter_valid_games
from .phase import ENDGAME_MATERIAL_MAX, OPENING_MAX_PLY, classify_phase
from .schema import ACTION_SPACE_SIZE, BOARD_SHAPE, CandidateRecord, Phase, Split
from .split import SplitRatios, assign_split

NON_CANONICAL_BOARD_SHAPE = (18, 8, 8)
PHASE_TO_ID = {phase.value: idx for idx, phase in enumerate(Phase)}
UNDERPROMO_FILES = (-1, 0, 1)  # left, straight, right in White file coordinates


# ---------------------------------------------------------------------------
# 1. Non-Canonical 18x8x8 Board & 4672 Action Encoding
# ---------------------------------------------------------------------------


def encode_board_non_canonical(board: chess.Board) -> np.ndarray:
    """Encode board from fixed White perspective into uint8 (18, 8, 8).

    Channels:
      0..5   : White pieces (P, N, B, R, Q, K)
      6..11  : Black pieces (P, N, B, R, Q, K)
      12..15 : Castling rights (White K, White Q, Black K, Black Q)
      16     : En-passant target square (unrotated)
      17     : Side to move (all 1s if White to move, all 0s if Black to move)
    """
    _validate_board(board)
    tensor = np.zeros(NON_CANONICAL_BOARD_SHAPE, dtype=np.uint8)
    for square, piece in board.piece_map().items():
        rank = chess.square_rank(square)
        file = chess.square_file(square)
        ch = PIECE_CHANNELS[piece.piece_type] + (0 if piece.color == chess.WHITE else 6)
        tensor[ch, rank, file] = 1

    castling = (
        board.has_kingside_castling_rights(chess.WHITE),
        board.has_queenside_castling_rights(chess.WHITE),
        board.has_kingside_castling_rights(chess.BLACK),
        board.has_queenside_castling_rights(chess.BLACK),
    )
    for offset, has_right in enumerate(castling):
        tensor[12 + offset, :, :] = int(has_right)

    if board.ep_square is not None:
        tensor[16, chess.square_rank(board.ep_square), chess.square_file(board.ep_square)] = 1

    if board.turn == chess.WHITE:
        tensor[17, :, :] = 1
    return tensor


def _encode_legal_move_non_canonical(board: chess.Board, move: chess.Move) -> int:
    from_sq = move.from_square
    to_sq = move.to_square
    df = chess.square_file(to_sq) - chess.square_file(from_sq)
    dr = chess.square_rank(to_sq) - chess.square_rank(from_sq)

    if move.promotion in UNDERPROMOTION_PIECE_TO_INDEX:
        expected_dr = 1 if board.turn == chess.WHITE else -1
        expected_from_rank = 6 if board.turn == chess.WHITE else 1
        if dr != expected_dr or chess.square_rank(from_sq) != expected_from_rank or df not in UNDERPROMO_FILES:
            raise ValueError(f"Invalid non-canonical underpromotion geometry: {move.uci()}")
        dir_idx = df + 1  # -1 -> 0, 0 -> 1, +1 -> 2
        piece_idx = UNDERPROMOTION_PIECE_TO_INDEX[move.promotion]
        plane = UNDERPROMOTION_START + dir_idx * 3 + piece_idx
        return plane * NUM_SQUARES + from_sq

    if (df, dr) in KNIGHT_DIRECTION_TO_INDEX:
        plane = QUEEN_PLANES + KNIGHT_DIRECTION_TO_INDEX[(df, dr)]
        return plane * NUM_SQUARES + from_sq

    if df == 0 or dr == 0 or abs(df) == abs(dr):
        distance = max(abs(df), abs(dr))
        direction = (_sign(df), _sign(dr))
        if not 1 <= distance <= 7 or direction not in QUEEN_DIRECTION_TO_INDEX:
            raise ValueError(f"Invalid queen-like move: {move.uci()}")
        plane = QUEEN_DIRECTION_TO_INDEX[direction] * 7 + (distance - 1)
        return plane * NUM_SQUARES + from_sq

    raise ValueError(f"Unsupported move geometry: {move.uci()}")


def encode_move_non_canonical(board: chess.Board, move: chess.Move) -> int:
    _validate_board(board)
    if not board.is_legal(move):
        raise ValueError(f"Illegal move {move.uci()} on board {board.fen()}")
    return _encode_legal_move_non_canonical(board, move)


def legal_action_ids_non_canonical(board: chess.Board) -> list[int]:
    _validate_board(board)
    return [_encode_legal_move_non_canonical(board, m) for m in board.legal_moves]


def decode_move_non_canonical(board: chess.Board, action_id: int) -> chess.Move:
    _validate_board(board)
    if not 0 <= int(action_id) < ACTION_SPACE_SIZE:
        raise ValueError(f"action_id out of range: {action_id}")
    plane, from_sq = divmod(int(action_id), NUM_SQUARES)
    from_file = chess.square_file(from_sq)
    from_rank = chess.square_rank(from_sq)

    promotion = None
    if plane < QUEEN_PLANES:
        dir_idx, dist_minus_1 = divmod(plane, 7)
        df, dr = QUEEN_DIRECTIONS[dir_idx]
        dist = dist_minus_1 + 1
        to_file = from_file + df * dist
        to_rank = from_rank + dr * dist
    elif plane < QUEEN_PLANES + KNIGHT_PLANES:
        df, dr = KNIGHT_DIRECTIONS[plane - QUEEN_PLANES]
        to_file = from_file + df
        to_rank = from_rank + dr
    else:
        idx = plane - UNDERPROMOTION_START
        dir_idx, piece_idx = divmod(idx, 3)
        df = dir_idx - 1
        dr = 1 if board.turn == chess.WHITE else -1
        to_file = from_file + df
        to_rank = from_rank + dr
        promotion = UNDERPROMOTION_PIECES[piece_idx]

    if not (0 <= to_file < 8 and 0 <= to_rank < 8):
        raise ValueError(f"Decoded square off-board for action_id={action_id}")
    to_sq = chess.square(to_file, to_rank)

    # Queen promotion uses regular queen-like planes
    if promotion is None:
        piece = board.piece_at(from_sq)
        if piece is not None and piece.piece_type == chess.PAWN:
            promo_rank = 7 if board.turn == chess.WHITE else 0
            if to_rank == promo_rank:
                promotion = chess.QUEEN

    move = chess.Move(from_sq, to_sq, promotion=promotion)
    if not board.is_legal(move):
        raise ValueError(f"Decoded move {move.uci()} is not legal on board {board.fen()}")
    return move


def export_non_canonical_h5(
    meta_parquet: str | Path,
    out_h5: str | Path,
    *,
    split_name: str = "test",
    limit: int | None = None,
    batch_size: int = 2048,
    progress: bool = True,
) -> dict:
    """Build a row-aligned 18-channel non-canonical HDF5 file from a ``*_meta.parquet``."""
    schema_names = set(pq.read_schema(meta_parquet).names)
    read_cols = ["fen", "move_uci"]
    has_phase = "phase" in schema_names
    has_ply = "ply" in schema_names
    if has_phase:
        read_cols.append("phase")
    if has_ply:
        read_cols.append("ply")
    table = pq.read_table(meta_parquet, columns=read_cols)
    fens = table.column("fen").to_numpy()
    moves = table.column("move_uci").to_numpy()
    phases_raw = table.column("phase").to_numpy() if has_phase else None
    plies_raw = table.column("ply").to_numpy() if has_ply else None
    n = len(fens) if limit is None or limit <= 0 else min(len(fens), limit)

    out_path = Path(out_h5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out_path.parent, suffix=".h5.tmp", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    iterator: Iterable[int] = range(0, n, batch_size)
    if progress:
        from tqdm import tqdm
        iterator = tqdm(iterator, total=-(-n // batch_size), desc=f"Export non-canonical {split_name}", leave=False)

    try:
        with h5py.File(tmp_path, "w") as out:
            chunk_rows = min(64, n)
            out.create_dataset("x", shape=(n, *NON_CANONICAL_BOARD_SHAPE), dtype="uint8",
                               chunks=(chunk_rows, *NON_CANONICAL_BOARD_SHAPE),
                               compression="gzip", compression_opts=1, shuffle=True)
            out.create_dataset("y", shape=(n,), dtype="int64", chunks=(chunk_rows,),
                               compression="gzip", compression_opts=1)
            out.create_dataset("legal_mask", shape=(n, ACTION_SPACE_SIZE), dtype="bool",
                               chunks=(chunk_rows, ACTION_SPACE_SIZE),
                               compression="gzip", compression_opts=1, shuffle=True)
            out.create_dataset("phase", shape=(n,), dtype="uint8", chunks=(chunk_rows,),
                               compression="gzip", compression_opts=1)

            for start in iterator:
                stop = min(n, start + batch_size)
                m = stop - start
                bx = np.empty((m, *NON_CANONICAL_BOARD_SHAPE), dtype=np.uint8)
                by = np.empty((m,), dtype=np.int64)
                bmask = np.zeros((m, ACTION_SPACE_SIZE), dtype=np.bool_)
                bphase = np.empty((m,), dtype=np.uint8)
                for i in range(m):
                    board = chess.Board(str(fens[start + i]))
                    move = chess.Move.from_uci(str(moves[start + i]))
                    bx[i] = encode_board_non_canonical(board)
                    aid = encode_move_non_canonical(board, move)
                    by[i] = aid
                    lids = legal_action_ids_non_canonical(board)
                    bmask[i, lids] = True
                    if not bmask[i, aid]:
                        raise ValueError(f"Target action {aid} not in legal mask at row {start + i}")
                    if phases_raw is not None:
                        ph = phases_raw[start + i]
                        bphase[i] = PHASE_TO_ID[str(ph)] if isinstance(ph, str) else int(ph)
                    else:
                        ply_val = int(plies_raw[start + i]) if plies_raw is not None else board.ply()
                        bphase[i] = PHASE_TO_ID[classify_phase(board, ply=ply_val).value]
                out["x"][start:stop] = bx
                out["y"][start:stop] = by
                out["legal_mask"][start:stop] = bmask
                out["phase"][start:stop] = bphase

            out.attrs["complete"] = True
            out.attrs["metadata"] = json.dumps({
                "format_version": "chess-tensors-non-canonical-v1",
                "representation": "non_canonical_18ch",
                "split": split_name,
                "rows": n,
                "board_shape": list(NON_CANONICAL_BOARD_SHAPE),
                "source_meta": str(meta_parquet),
            })
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return {"rows": n, "path": str(out_path), "board_shape": list(NON_CANONICAL_BOARD_SHAPE)}


# ---------------------------------------------------------------------------
# 2. Natural Phase Distribution Dataset Builders
# ---------------------------------------------------------------------------


def _derive_natural_seed(seed: int, game_id: str) -> int:
    digest = hashlib.blake2b(f"natural-sampling-v1|{seed}|{game_id}".encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def sample_game_natural(
    parsed_game: ParsedGame,
    split: Split,
    *,
    seed: int = 42,
    max_samples_per_game: int = 3,
    opening_max_ply: int = OPENING_MAX_PLY,
    endgame_material_max: int = ENDGAME_MATERIAL_MAX,
) -> list[CandidateRecord]:
    """Uniformly sample up to ``max_samples_per_game`` positions across ALL plies (ignoring phase).

    Preserves the natural phase frequency of Lichess Elite games while capping
    per-game contribution to match the balanced pipeline's <=3 positions/game cap.
    """
    content_id = game_content_hash(parsed_game.game)
    rng = random.Random(_derive_natural_seed(seed, content_id))

    game = parsed_game.game
    board = game.board()
    white_elo = _parse_elo(game.headers.get("WhiteElo"))
    black_elo = _parse_elo(game.headers.get("BlackElo"))
    result = game.headers["Result"]

    reservoir: list[tuple[int, str, str, Phase]] = []
    seen = 0
    for move in game.mainline_moves():
        if not board.is_legal(move):
            raise ValueError(f"Illegal move in game {parsed_game.game_id}: {move.uci()}")
        ply = board.ply()
        phase = classify_phase(
            board, ply=ply, opening_max_ply=opening_max_ply,
            endgame_material_max=endgame_material_max,
        )
        seen += 1
        item = (ply, board.fen(), move.uci(), phase)
        if len(reservoir) < max_samples_per_game:
            reservoir.append(item)
        else:
            j = rng.randrange(seen)
            if j < max_samples_per_game:
                reservoir[j] = item
        board.push(move)

    reservoir.sort(key=lambda t: t[0])
    return [
        CandidateRecord(
            game_id=content_id,
            source_month=parsed_game.source_month,
            split=split,
            phase=phase,
            ply=ply,
            fen=fen,
            move_uci=uci,
            white_elo=white_elo,
            black_elo=black_elo,
            result=result,
        )
        for ply, fen, uci, phase in reservoir
    ]


def export_natural_resampled_h5(
    train_h5: str | Path,
    out_h5: str | Path,
    *,
    phase_ratios: Sequence[float] = (0.27, 0.55, 0.18),
    total_rows: int | None = None,
    seed: int = 42,
    batch_size: int = 4096,
    progress: bool = True,
) -> dict:
    """Create a natural-phase-ratio training HDF5 directly from balanced ``train.h5``.

    Guarantees 0% leakage into validation/test because every row is drawn from
    ``official-v1/train.h5``. When ``total_rows`` is None, uses the maximum
    possible total that satisfies ``phase_ratios`` without replacement.
    """
    ratios = np.asarray(phase_ratios, dtype=np.float64)
    if len(ratios) != 3 or (ratios < 0).any() or ratios.sum() <= 0:
        raise ValueError(f"phase_ratios must be 3 non-negative numbers with positive sum, got {phase_ratios}")
    ratios = ratios / ratios.sum()

    with h5py.File(train_h5, "r") as src:
        phases = src["phase"][:]
        in_shape = src["x"].shape[1:]
    pools = [np.flatnonzero(phases == p) for p in range(3)]
    max_total = int(min(len(pools[p]) / ratios[p] for p in range(3) if ratios[p] > 0))
    n = max_total if total_rows is None else min(int(total_rows), max_total)

    counts = [int(round(n * ratios[p])) for p in range(3)]
    counts[1] += n - sum(counts)  # absorb rounding into middlegame
    counts = [min(counts[p], len(pools[p])) for p in range(3)]

    rng = np.random.default_rng(seed)
    chosen_parts = [
        rng.choice(pools[p], size=counts[p], replace=False)
        for p in range(3) if counts[p] > 0
    ]
    selected = np.concatenate(chosen_parts).astype(np.int64)
    rng.shuffle(selected)
    actual_n = len(selected)

    out_path = Path(out_h5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out_path.parent, suffix=".h5.tmp", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    iterator: Iterable[int] = range(0, actual_n, batch_size)
    if progress:
        from tqdm import tqdm
        iterator = tqdm(iterator, total=-(-actual_n // batch_size), desc="Export natural-h5", leave=False)

    try:
        with h5py.File(train_h5, "r") as src, h5py.File(tmp_path, "w") as out:
            chunk_rows = min(64, actual_n)
            out.create_dataset("x", shape=(actual_n, *in_shape), dtype="uint8",
                               chunks=(chunk_rows, *in_shape),
                               compression="gzip", compression_opts=1, shuffle=True)
            out.create_dataset("y", shape=(actual_n,), dtype="int64", chunks=(chunk_rows,),
                               compression="gzip", compression_opts=1)
            out.create_dataset("legal_mask", shape=(actual_n, ACTION_SPACE_SIZE), dtype="bool",
                               chunks=(chunk_rows, ACTION_SPACE_SIZE),
                               compression="gzip", compression_opts=1, shuffle=True)
            out.create_dataset("phase", shape=(actual_n,), dtype="uint8", chunks=(chunk_rows,),
                               compression="gzip", compression_opts=1)

            for start in iterator:
                stop = min(actual_n, start + batch_size)
                idx = selected[start:stop]
                order = np.argsort(idx)
                sorted_idx = idx[order]
                inv = np.empty_like(order)
                inv[order] = np.arange(len(order))
                out["x"][start:stop] = src["x"][sorted_idx][inv]
                out["y"][start:stop] = src["y"][sorted_idx][inv]
                out["legal_mask"][start:stop] = src["legal_mask"][sorted_idx][inv]
                out["phase"][start:stop] = src["phase"][sorted_idx][inv]

            phase_counts = {
                "opening": counts[0], "middlegame": counts[1], "endgame": counts[2],
            }
            out.attrs["complete"] = True
            out.attrs["metadata"] = json.dumps({
                "format_version": "chess-tensors-natural-h5-v1",
                "mode": "natural_resampled_h5",
                "rows": actual_n,
                "phase_ratios": ratios.tolist(),
                "phase_counts": phase_counts,
                "seed": seed,
                "source_train_h5": str(train_h5),
            })
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return {
        "rows": actual_n,
        "phase_counts": {"opening": counts[0], "middlegame": counts[1], "endgame": counts[2]},
        "path": str(out_path),
    }


def build_natural_from_pgns(
    pgn_sources: Sequence[tuple[Path, str]],
    out_h5: str | Path,
    *,
    exclude_position_hashes: set[str] | None = None,
    target_rows: int = 1_350_000,
    seed: int = 42,
    max_samples_per_game: int = 3,
    ratios: SplitRatios = SplitRatios(),
    batch_size: int = 2048,
) -> dict:
    """Build a natural-phase training HDF5 from raw PGN/ZIP files with zero val/test leakage.

    Uses the exact same game-level split function as ``official-v1`` (keeping only
    ``Split.TRAIN`` games), excludes any canonical ``position_hash`` appearing in
    ``exclude_position_hashes`` (loaded from ``official-v1`` val/test), deduplicates
    within train, and writes canonical 17x8x8 HDF5 tensors.
    """
    from .action_encoding import encode_move, legal_action_ids
    from .canonical import encode_board

    forbidden = set(exclude_position_hashes or ())
    seen_train: set[str] = set()
    kept: list[tuple[str, str, int]] = []  # (fen, move_uci, phase_id)
    phase_counts = [0, 0, 0]

    for pgn_path, source_month in pgn_sources:
        for parsed_game in iter_valid_games(pgn_path, source_month=source_month):
            cid = game_content_hash(parsed_game.game)
            if assign_split(cid, seed=seed, ratios=ratios) != Split.TRAIN:
                continue
            candidates = sample_game_natural(
                parsed_game, Split.TRAIN, seed=seed, max_samples_per_game=max_samples_per_game,
            )
            for cand in candidates:
                board = chess.Board(cand.fen)
                phash = position_hash(board)
                if phash in forbidden or phash in seen_train:
                    continue
                seen_train.add(phash)
                pid = PHASE_TO_ID[cand.phase.value]
                kept.append((cand.fen, cand.move_uci, pid))
                phase_counts[pid] += 1
                if len(kept) >= target_rows:
                    break
            if len(kept) >= target_rows:
                break
        if len(kept) >= target_rows:
            break

    rng = random.Random(seed)
    rng.shuffle(kept)
    n = len(kept)
    if n == 0:
        raise ValueError("No natural-phase training records collected from PGN sources")

    out_path = Path(out_h5)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=out_path.parent, suffix=".h5.tmp", delete=False) as tmp:
        tmp_path = Path(tmp.name)

    try:
        with h5py.File(tmp_path, "w") as out:
            chunk_rows = min(64, n)
            out.create_dataset("x", shape=(n, *BOARD_SHAPE), dtype="uint8",
                               chunks=(chunk_rows, *BOARD_SHAPE),
                               compression="gzip", compression_opts=1, shuffle=True)
            out.create_dataset("y", shape=(n,), dtype="int64", chunks=(chunk_rows,),
                               compression="gzip", compression_opts=1)
            out.create_dataset("legal_mask", shape=(n, ACTION_SPACE_SIZE), dtype="bool",
                               chunks=(chunk_rows, ACTION_SPACE_SIZE),
                               compression="gzip", compression_opts=1, shuffle=True)
            out.create_dataset("phase", shape=(n,), dtype="uint8", chunks=(chunk_rows,),
                               compression="gzip", compression_opts=1)

            for start in range(0, n, batch_size):
                stop = min(n, start + batch_size)
                m = stop - start
                bx = np.empty((m, *BOARD_SHAPE), dtype=np.uint8)
                by = np.empty((m,), dtype=np.int64)
                bmask = np.zeros((m, ACTION_SPACE_SIZE), dtype=np.bool_)
                bphase = np.empty((m,), dtype=np.uint8)
                for i in range(m):
                    fen, uci, pid = kept[start + i]
                    board = chess.Board(fen)
                    move = chess.Move.from_uci(uci)
                    bx[i] = encode_board(board)
                    by[i] = encode_move(board, move)
                    bmask[i, legal_action_ids(board)] = True
                    bphase[i] = pid
                out["x"][start:stop] = bx
                out["y"][start:stop] = by
                out["legal_mask"][start:stop] = bmask
                out["phase"][start:stop] = bphase

            out.attrs["complete"] = True
            out.attrs["metadata"] = json.dumps({
                "format_version": "chess-tensors-natural-pgn-v1",
                "mode": "natural_from_pgns",
                "rows": n,
                "seed": seed,
                "max_samples_per_game": max_samples_per_game,
                "phase_counts": {
                    "opening": phase_counts[0],
                    "middlegame": phase_counts[1],
                    "endgame": phase_counts[2],
                },
            })
        os.replace(tmp_path, out_path)
    finally:
        tmp_path.unlink(missing_ok=True)
    return {
        "rows": n,
        "phase_counts": {
            "opening": phase_counts[0],
            "middlegame": phase_counts[1],
            "endgame": phase_counts[2],
        },
        "path": str(out_path),
    }
