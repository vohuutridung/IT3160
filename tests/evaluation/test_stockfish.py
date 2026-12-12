"""Unit tests for Stockfish UCI player and offline move-quality evaluation (mocked engine)."""

from __future__ import annotations

import chess
import chess.engine
import numpy as np
import pytest
import torch

from IT3160.data.action_encoding import encode_move
from IT3160.evaluation.arena import TacticalGuardPlayer, play_match, select_move, RandomPlayer
from IT3160.evaluation.inference import Predictions, model_predict_fn, run_inference
from IT3160.evaluation.stockfish import (
    StockfishConfig, StockfishPlayer, annotate_positions, cp_to_win_prob,
    load_annotations, parse_stockfish_spec, save_annotations, score_predictions_with_stockfish,
    score_to_cp, select_stratified_indices, stockfish_metrics_markdown,
)
from IT3160.models.resnet import ChessPolicyResNet


class FakeEngine:
    """Deterministic stub mimicking python-chess SimpleEngine for unit tests."""

    options = {"Threads": None, "Hash": None, "UCI_LimitStrength": None, "UCI_Elo": None, "Skill Level": None}

    def __init__(self):
        self.configured = {}
        self.closed = False

    def configure(self, opts):
        self.configured.update(opts)

    def _ordered_moves(self, board: chess.Board) -> list[chess.Move]:
        return sorted(board.legal_moves, key=lambda m: m.uci())

    def play(self, board: chess.Board, limit):
        moves = self._ordered_moves(board)
        return chess.engine.PlayResult(move=moves[0], ponder=None)

    def analyse(self, board: chess.Board, limit, *, multipv: int = 1, root_moves=None):
        moves = list(root_moves) if root_moves is not None else self._ordered_moves(board)
        infos = []
        for idx, move in enumerate(moves[:multipv]):
            cp = 120 - 80 * idx  # best = +120, 2nd = +40 (sharpness=80), 3rd = -40, ...
            pov = chess.engine.PovScore(chess.engine.Cp(cp), board.turn)
            infos.append({"pv": [move], "score": pov})
        return infos[0] if multipv == 1 and root_moves is not None else infos

    def quit(self):
        self.closed = True


def test_parse_stockfish_spec():
    cfg, name = parse_stockfish_spec("stockfish:elo=1500,time=0.05,threads=2")
    assert cfg.elo == 1500 and cfg.time_limit == pytest.approx(0.05) and cfg.threads == 2
    assert "elo1500" in name
    assert cfg.engine_options()["UCI_LimitStrength"] is True
    assert cfg.engine_options()["UCI_Elo"] == 1500

    cfg2, name2 = parse_stockfish_spec("stockfish:depth=1")
    assert cfg2.depth == 1 and name2 == "sf_d1"

    with pytest.raises(ValueError):
        parse_stockfish_spec("stockfish:unknown=1")


def test_score_to_cp_and_win_prob():
    pov_w = chess.engine.PovScore(chess.engine.Cp(250), chess.WHITE)
    cp, is_mate = score_to_cp(pov_w, chess.WHITE)
    assert cp == 250.0 and not is_mate
    cp_b, _ = score_to_cp(pov_w, chess.BLACK)
    assert cp_b == -250.0

    mate_w = chess.engine.PovScore(chess.engine.Mate(+2), chess.WHITE)
    cp_m, is_mate = score_to_cp(mate_w, chess.WHITE)
    assert cp_m == 1000.0 and is_mate
    assert cp_to_win_prob(cp_m, is_mate=True) == 1.0
    assert cp_to_win_prob(0.0) == pytest.approx(0.5)
    assert cp_to_win_prob(300.0) > 0.7


def test_stockfish_player_arena_and_close():
    fake = FakeEngine()
    player = StockfishPlayer(
        "sf_test",
        config=StockfishConfig(elo=1400, depth=1),
        engine_factory=lambda: fake,
    )
    games = play_match(player, RandomPlayer("rnd"), [chess.STARTING_FEN], seed=0, max_plies=16, progress=False)
    assert len(games) == 2
    assert fake.configured["UCI_Elo"] == 1400
    player.close()
    assert fake.closed is True


def test_tactical_guard_takes_mate_and_avoids_stalemate():
    rng = np.random.default_rng(0)

    class BadFirst:
        name = "bad"

        def ranked_moves(self, board, rng):
            moves = list(board.legal_moves)
            # Deliberately put a non-mate / stalemate move first
            return [(m, 1.0 / len(moves)) for m in moves]

    # Mate in 1 position: a1a8 is checkmate
    mate_board = chess.Board("6k1/5ppp/8/8/8/8/8/R5K1 w - - 0 1")
    guarded = TacticalGuardPlayer(BadFirst())
    assert select_move(guarded, mate_board, rng) == chess.Move.from_uci("a1a8")

    # Stalemate trap: White has Kh6/Qg6 vs Kh8; Qg7# is mate, Qf7 is stalemate
    # Position where White has Kf6, Qg5 vs Kh8: Qg7# is mate; without mate, test pure stalemate avoidance:
    # White: Ka6, Qb6; Black: Ka8. Qb7# is mate, so test White Ka6, Qc7; Black Ka8 -> no, let's build
    # a position where Qa6-b6 is stalemate and Qa6-a5 is not:
    stale_board = chess.Board("7k/5K2/8/6Q1/8/8/8/8 w - - 0 1")
    # In 7k/5K2/8/6Q1/8/8/8/8 w - - 0 1: Qg7# is mate, Qg6 is stalemate!
    # Put Qg6 first, disable mate_in_1 so only avoid_stalemate acts:
    class StalemateFirst:
        name = "sf"

        def ranked_moves(self, board, rng):
            s = chess.Move.from_uci("g5g6")
            return [(s, 0.9)] + [(m, 0.1) for m in board.legal_moves if m != s]

    guard_no_mate = TacticalGuardPlayer(StalemateFirst(), take_mate_in_1=False, avoid_stalemate=True)
    chosen = select_move(guard_no_mate, stale_board, rng)
    assert chosen.uci() != "g5g6"


def test_offline_stockfish_annotate_and_score_roundtrip(tmp_path, exported_split):
    h5_path, _processed_dir, records = exported_split
    fens = np.array([r.fen for r in records], dtype=object)
    moves = np.array([r.move_uci for r in records], dtype=object)
    phases = np.array([0 if r.phase.value == "opening" else (1 if r.phase.value == "middlegame" else 2) for r in records], dtype=np.uint8)

    indices = select_stratified_indices(phases, per_phase=5, seed=0)
    assert len(indices) > 0

    fake = FakeEngine()
    table = annotate_positions(
        indices, fens, moves, phases,
        depth=4, multipv=3, progress=False, engine=fake,
    )
    ann_path = tmp_path / "ann.parquet"
    save_annotations(table, ann_path)
    ann_data, ann_meta = load_annotations(ann_path)
    assert ann_meta["rows"] == len(indices)
    assert len(ann_data["best_move_uci"]) == len(indices)

    # Run a tiny model to obtain real Predictions on the split
    torch.manual_seed(0)
    model = ChessPolicyResNet(num_blocks=1, channels=8).eval()
    preds = run_inference(model_predict_fn(model, torch.device("cpu")), h5_path, progress=False)

    # Score with engine for misses (100% coverage)
    summary, detail_rows = score_predictions_with_stockfish(
        preds, ann_data, evaluate_misses=True, progress=False, engine=fake,
    )
    assert summary["overall"]["samples"] == len(indices)
    assert summary["overall"]["coverage_pct"] == pytest.approx(100.0)
    assert summary["overall"]["acpl"] >= 0.0
    assert len(detail_rows) == len(indices)
    md = stockfish_metrics_markdown(summary)
    assert "ACPL" in md and "overall" in md

    # Also test perfect-SF predictions -> ACPL == 0, sf_top1_agreement == 100%
    perfect_top_ids = preds.top_ids.copy()
    for row_idx, best_uci in zip(ann_data["row_idx"], ann_data["best_move_uci"]):
        board = chess.Board(str(fens[int(row_idx)]))
        perfect_top_ids[int(row_idx), 0] = encode_move(board, chess.Move.from_uci(str(best_uci)))
    perfect_preds = Predictions(
        row_idx=preds.row_idx, y=preds.y, phase=preds.phase, n_legal=preds.n_legal,
        logp_y=preds.logp_y, rank_y=preds.rank_y, top_ids=perfect_top_ids,
        top1_logp=preds.top1_logp, entropy=preds.entropy,
        unmasked_top1_legal=preds.unmasked_top1_legal,
    )
    perf_summary, _ = score_predictions_with_stockfish(
        perfect_preds, ann_data, evaluate_misses=False, progress=False,
    )
    assert perf_summary["overall"]["acpl"] == pytest.approx(0.0)
    assert perf_summary["overall"]["sf_top1_agreement"] == pytest.approx(100.0)


def test_parallel_workers_preserve_order(monkeypatch, exported_split):
    import IT3160.evaluation.stockfish as sf_mod

    h5_path, _processed_dir, records = exported_split
    fens = np.array([r.fen for r in records], dtype=object)
    moves = np.array([r.move_uci for r in records], dtype=object)
    phases = np.array(
        [0 if r.phase.value == "opening" else (1 if r.phase.value == "middlegame" else 2) for r in records],
        dtype=np.uint8,
    )
    indices = np.arange(min(8, len(records)), dtype=np.int64)

    monkeypatch.setattr(sf_mod, "_open_engine", lambda *a, **kw: FakeEngine())
    table_par = annotate_positions(indices, fens, moves, phases, depth=4, multipv=3, workers=2, progress=False)
    table_seq = annotate_positions(indices, fens, moves, phases, depth=4, multipv=3, workers=1, progress=False)
    assert table_par.column("row_idx").to_pylist() == indices.tolist()
    assert table_par.column("best_move_uci").to_pylist() == table_seq.column("best_move_uci").to_pylist()
