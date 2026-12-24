"""Local chess policy viewer. Run from the repository with python demo/app.py."""

import argparse
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import math
from pathlib import Path
import sys

import chess
import chess.pgn
import chess.svg

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from IT3160.data.action_encoding import encode_move  # noqa: E402
from IT3160.data.canonical import encode_board  # noqa: E402

ARENA = ROOT / "results/elo_ladder/e1_sf_50"
DEFAULT = ROOT / "checkpoints/best_model.pt"
REVISION = "f79e3f3051c594e20b5eec42ff5f93dfaf407080"


def load_agent(path, download):
    import torch
    from IT3160.evaluation.agent import PolicyAgent
    from IT3160.evaluation.checkpoint import load_policy_model

    if not path.is_file() and download:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(
            "vohuutridung/IT3160", "best_model.pt", revision=REVISION, local_dir=DEFAULT.parent
        )
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model, info = load_policy_model(path)
    agent = PolicyAgent(model)
    if agent.in_channels != 17:
        raise ValueError("Demo yêu cầu checkpoint 17 kênh")
    analyze(chess.Board(), agent)
    print(info["model_config"], "epoch", info["epoch"])
    return agent


@lru_cache(maxsize=5)
def games(folder):
    result = []
    with (ARENA / folder / "games.pgn").open(encoding="utf8") as stream:
        while game := chess.pgn.read_game(stream):
            if game.errors:
                raise ValueError("PGN không hợp lệ")
            headers = game.headers
            result.append(
                dict(
                    fen=game.board().fen(),
                    moves=[m.uci() for m in game.mainline_moves()],
                    label=f"{headers['White']} – {headers['Black']} · {headers['Result']}",
                )
            )
    return result


def analyze(board, agent=None):
    outcome = board.outcome()
    policy = agent.policy(board) if agent and not outcome else []
    if policy and not math.isclose(sum(p for _, p in policy), 1, abs_tol=1e-5):
        raise ValueError("Phân phối xác suất không hợp lệ")
    moves = (
        {}
        if outcome
        else {m.uci(): [board.san(m), encode_move(board, m)] for m in board.legal_moves}
    )
    return dict(
        white=board.turn,
        pieces={chess.square_name(i): p.symbol() for i, p in board.piece_map().items()},
        legal=moves,
        top=[(m.uci(), p) for m, p in policy[:5]],
        planes=encode_board(board)[:, ::-1, :].tolist(),
        check=board.is_check(),
        result=outcome.result() if outcome else None,
    )


def restore(data):
    board = chess.Board(data.get("fen", chess.STARTING_FEN))
    if not board.is_valid():
        raise ValueError("Thế cờ không hợp lệ")
    history = []
    for uci in data["moves"]:
        move = board.parse_uci(uci)
        if not move or board.is_game_over():
            raise ValueError("Nước đi không hợp lệ")
        history.append(board.san(move))
        board.push(move)
    return board, history


def position(data, agent):
    board, history = restore(data)
    return dict(history=history, **analyze(board, agent))


class Match:
    def __init__(self, agent):
        import numpy as np
        from IT3160.evaluation.arena import RandomPlayer, GreedyMaterialPlayer
        from IT3160.evaluation.stockfish import find_stockfish

        self.agent = agent
        self.rng = np.random.default_rng()
        self.players = {"random": RandomPlayer(), "greedy": GreedyMaterialPlayer()}
        self.engine = None
        try:
            self.path = find_stockfish()
        except FileNotFoundError:
            self.path = None

    def close(self):
        if self.engine:
            self.engine.close()
            self.engine = None

    def advance(self, data):
        from IT3160.evaluation.arena import select_move
        from IT3160.evaluation.stockfish import StockfishPlayer, StockfishConfig

        opponent = data["opponent"]
        if opponent not in (*self.players, "stockfish") or type(data["white"]) is not bool:
            raise ValueError("Cấu hình trận đấu không hợp lệ")
        if len(data["moves"]) >= 300:
            raise ValueError("Ván đấu đã kết thúc")
        board, history = restore({"moves": data["moves"]})
        if board.outcome(claim_draw=True):
            raise ValueError("Ván đấu đã kết thúc")
        model_turn = board.turn == data["white"]
        top = []
        if model_turn:
            ranked = self.agent.policy(board)
            top = [(board.san(m), p) for m, p in ranked[:5]]

            class Ranked:
                def ranked_moves(self, board, rng):
                    return ranked

            player = Ranked()
        elif opponent == "stockfish":
            if not self.path:
                raise ValueError("Chưa tìm thấy Stockfish")
            if not self.engine:
                self.engine = StockfishPlayer(
                    engine_path=self.path, config=StockfishConfig(elo=1500, time_limit=0.05)
                )
            player = self.engine
        else:
            player = self.players[opponent]
        try:
            move = select_move(player, board, self.rng)
        except Exception as exc:
            if player is not self.engine:
                raise
            self.close()
            raise ValueError(f"Stockfish không phản hồi · {exc}") from exc
        history.append(board.san(move))
        board.push(move)
        state = analyze(board)
        outcome = board.outcome(claim_draw=True)
        if outcome:
            state["result"] = outcome.result()
        elif len(history) == 300:
            state["result"] = "1/2-1/2"
        return dict(**state, history=history, uci=move.uci(), modelTurn=model_turn, ranking=top)


class Handler(BaseHTTPRequestHandler):
    def send(self, body, mime="application/json", status=200):
        if not isinstance(body, bytes):
            body = json.dumps(body, allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/", "/style.css", "/app.js"):
            name, mime = {
                "/": ("index.html", "text/html"),
                "/style.css": ("style.css", "text/css"),
                "/app.js": ("app.js", "text/javascript"),
            }[self.path]
            return self.send((HERE / name).read_bytes(), mime)
        if self.path == "/setup":
            return self.send(
                dict(
                    ai=self.server.agent is not None,
                    stockfish=bool(self.server.match and self.server.match.path),
                    icons={s: chess.svg.piece(chess.Piece.from_symbol(s)) for s in "PNBRQKpnbrqk"},
                    folders=sorted(p.parent.name for p in ARENA.glob("vs_*/games.pgn")),
                )
            )
        if self.path.startswith("/games/") and self.path[7:] in {
            p.parent.name for p in ARENA.glob("vs_*/games.pgn")
        }:
            return self.send(games(self.path[7:]))
        self.send_error(404)

    def do_POST(self):
        if (
            self.path not in ("/position", "/match")
            or self.headers.get_content_type() != "application/json"
        ):
            return self.send_error(400)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 16384:
                raise ValueError("Yêu cầu quá dài")
            data = json.loads(self.rfile.read(size))
            if self.path == "/match":
                if not self.server.match:
                    raise ValueError("Chưa nạp AI")
                self.send(self.server.match.advance(data))
            else:
                self.send(position(data, self.server.agent))
        except (ValueError, TypeError, AttributeError, KeyError, IndexError) as exc:
            self.send(dict(error=str(exc)), status=400)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--port", type=int, default=3160)
    args = parser.parse_args()
    agent = None
    try:
        agent = load_agent(args.checkpoint or DEFAULT, args.download and not args.checkpoint)
    except Exception as exc:
        print("Không nạp được AI. Chạy chế độ thủ công và phát lại.", exc, flush=True)
    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.agent = agent
        print(f"http://127.0.0.1:{args.port}", flush=True)
        server.match = Match(agent) if agent else None
        try:
            server.serve_forever()
        finally:
            if server.match:
                server.match.close()
