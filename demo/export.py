"""Bundle a few real games with all encoding frames for offline presentation."""

import json
import chess
import chess.svg
from app import HERE, games, analyze

data = dict(
    ai=False,
    icons={s: chess.svg.piece(chess.Piece.from_symbol(s)) for s in "PNBRQKpnbrqk"},
    games={},
)
for folder, rounds in {
    "vs_greedy": [6, 1, 2],
    "vs_random": [1, 2],
    "vs_sf_elo1320_t0.05": [1, 2],
    "vs_sf_elo1500_t0.05": [1, 2],
    "vs_sf_d1": [1, 2],
}.items():
    data["games"][folder] = []
    for number in rounds:
        game = games(folder)[number - 1]
        board = chess.Board(game["fen"])
        history = []
        frames = [dict(history=[], **analyze(board))]
        for uci in game["moves"]:
            move = board.parse_uci(uci)
            history.append(board.san(move))
            board.push(move)
            frames.append(dict(history=history.copy(), **analyze(board)))
        data["games"][folder].append(dict(**game, round=number, frames=frames))
data["folders"] = list(data["games"])
html = (HERE / "index.html").read_text()
html = html.replace(
    '<link rel="stylesheet" href="style.css">',
    "<style>" + (HERE / "style.css").read_text() + "</style>",
)
bundle = json.dumps(data, separators=(",", ":")).replace("<", r"\u003c")
html = html.replace(
    '<script src="app.js"></script>',
    "<script>window.bundle="
    + bundle
    + "</script><script>"
    + (HERE / "app.js").read_text()
    + "</script>",
)
(HERE / "offline.html").write_text(html, encoding="utf8")
