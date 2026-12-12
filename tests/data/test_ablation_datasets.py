"""Unit tests for non-canonical 18ch encoding and natural-phase dataset builders."""

from __future__ import annotations

import chess
import h5py
import numpy as np
import pytest
import torch

from IT3160.data.ablations import (
    NON_CANONICAL_BOARD_SHAPE, build_natural_from_pgns, decode_move_non_canonical,
    encode_board_non_canonical, encode_move_non_canonical, export_natural_resampled_h5,
    export_non_canonical_h5, legal_action_ids_non_canonical,
)
from IT3160.data.deduplication import position_hash
from IT3160.evaluation.agent import PolicyAgent
from IT3160.models.resnet import ChessPolicyResNet
import pyarrow as pa
import pyarrow.parquet as pq


@pytest.mark.parametrize("fen", [
    chess.STARTING_FEN,
    # Black to move with castling & en-passant
    "r3k2r/pppp1ppp/8/4pP2/8/8/PPPP2PP/R3K2R b KQkq e6 0 1",
    # White promotion & underpromotion (capture + straight)
    "1n2k3/P7/8/8/8/8/8/4K3 w - - 0 1",
    # Black promotion & underpromotion (capture + straight)
    "4k3/8/8/8/8/8/p7/1N2K3 b - - 0 1",
])
def test_non_canonical_roundtrip_all_legal_moves(fen):
    board = chess.Board(fen)
    tensor = encode_board_non_canonical(board)
    assert tensor.shape == NON_CANONICAL_BOARD_SHAPE
    assert tensor.dtype == np.uint8
    # Channel 17 encodes side to move
    expected_stm = 1 if board.turn == chess.WHITE else 0
    assert (tensor[17] == expected_stm).all()

    seen_ids = set()
    for move in board.legal_moves:
        aid = encode_move_non_canonical(board, move)
        assert 0 <= aid < 4672
        assert aid not in seen_ids, f"Duplicate action_id {aid} for {move.uci()}"
        seen_ids.add(aid)
        decoded = decode_move_non_canonical(board, aid)
        assert decoded == move

    assert set(legal_action_ids_non_canonical(board)) == seen_ids


def test_policy_agent_supports_12_17_18_channels():
    board_b = chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
    for ch in (12, 17, 18):
        torch.manual_seed(0)
        model = ChessPolicyResNet(in_channels=ch, num_blocks=1, channels=8).eval()
        agent = PolicyAgent(model, "cpu")
        pol = agent.policy(board_b)
        assert len(pol) == board_b.legal_moves.count()
        assert abs(sum(p for _, p in pol) - 1.0) < 1e-5
        assert board_b.is_legal(agent.choose(board_b))


def test_export_non_canonical_and_natural_h5(tmp_path):
    meta_path = tmp_path / "test_meta.parquet"
    rows = [
        (chess.STARTING_FEN, "e2e4", "opening"),
        ("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", "e7e5", "opening"),
        ("4k3/8/8/8/8/8/p7/1N2K3 b - - 0 1", "a2b1n", "endgame"),
    ]
    table = pa.table({
        "fen": [r[0] for r in rows],
        "move_uci": [r[1] for r in rows],
        "phase": [r[2] for r in rows],
    })
    pq.write_table(table, meta_path)

    nc_h5 = tmp_path / "non_canonical.h5"
    info = export_non_canonical_h5(meta_path, nc_h5, split_name="test", progress=False)
    assert info["rows"] == len(rows)
    with h5py.File(nc_h5, "r") as f:
        assert f["x"].shape == (len(rows), 18, 8, 8)
        y = f["y"][:]
        mask = f["legal_mask"][:]
        assert mask[np.arange(len(rows)), y].all()

    # Create a balanced toy train.h5 with 30 samples/phase and resample natural ratios
    toy_h5 = tmp_path / "balanced_train.h5"
    n_per = 30
    total = n_per * 3
    with h5py.File(toy_h5, "w") as f:
        f.create_dataset("x", data=np.zeros((total, 17, 8, 8), dtype=np.uint8))
        f.create_dataset("y", data=np.zeros((total,), dtype=np.int64))
        m = np.zeros((total, 4672), dtype=bool)
        m[:, 0] = True
        f.create_dataset("legal_mask", data=m)
        f.create_dataset("phase", data=np.repeat(np.array([0, 1, 2], dtype=np.uint8), n_per))

    nat_h5 = tmp_path / "natural_train.h5"
    nat_info = export_natural_resampled_h5(
        toy_h5, nat_h5, phase_ratios=(0.25, 0.55, 0.20), total_rows=40, seed=0, progress=False,
    )
    assert nat_info["rows"] == 40
    assert nat_info["phase_counts"]["middlegame"] > nat_info["phase_counts"]["opening"]
    assert nat_info["phase_counts"]["opening"] > nat_info["phase_counts"]["endgame"]


def test_build_natural_from_pgns_excludes_forbidden_positions(tmp_path):
    import zipfile

    zip_path = tmp_path / "sample.zip"
    pgn_text = """[Event "Rated Classical game"]
[Site "https://lichess.org/abc12345"]
[White "PlayerA"]
[Black "PlayerB"]
[Result "1-0"]
[WhiteElo "2550"]
[BlackElo "2450"]

1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 6. Re1 b5 7. Bb3 d6 8. c3 O-O 1-0

[Event "Rated Classical game"]
[Site "https://lichess.org/def67890"]
[White "PlayerC"]
[Black "PlayerD"]
[Result "0-1"]
[WhiteElo "2520"]
[BlackElo "2480"]

1. d4 d5 2. c4 e6 3. Nc3 Nf6 4. Bg5 Be7 5. e3 O-O 6. Nf3 h6 7. Bh4 b6 8. cxd5 Nxd5 0-1
"""
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("sample.pgn", pgn_text)
    # Forbid the starting position hash
    forbidden = {position_hash(chess.Board())}
    out_h5 = tmp_path / "natural_pgn.h5"
    info = build_natural_from_pgns(
        [(zip_path, "2021-12")],
        out_h5,
        exclude_position_hashes=forbidden,
        target_rows=10,
        seed=0,
        max_samples_per_game=3,
    )
    assert info["rows"] > 0
    with h5py.File(out_h5, "r") as f:
        assert f["x"].shape == (info["rows"], 17, 8, 8)
        assert f["legal_mask"][:][np.arange(info["rows"]), f["y"][:]].all()
