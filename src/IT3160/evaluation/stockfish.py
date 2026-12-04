"""Stockfish integration for both Arena matches (UCI) and offline move-quality evaluation.

Two complementary uses:
1. Arena opponent (``StockfishPlayer``): plays calibrated games via UCI
   (``UCI_Elo``, ``Skill Level``, ``depth``, or ``nodes``) to anchor a model's
   playing strength on an objective Elo ladder.
2. Offline move-quality benchmark: runs Stockfish MultiPV ONCE on a stratified
   sample of test positions (saved as ``test_sf_annotations.parquet``), then
   scores any model's ``predictions.parquet`` on ACPL, Win-Probability Loss
   (Lichess formula), Blunder Rate, Stockfish Top-k agreement, plausible
   alternatives ("human-wrong but SF-good"), and position-sharpness slices.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import shutil
from typing import Any, Callable, Iterable

import chess
import chess.engine
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from IT3160.data.ablations import decode_move_non_canonical
from IT3160.data.action_encoding import decode_move

from .inference import Predictions
from .metrics import PHASE_NAMES

CP_CAP = 1000.0
LICHESS_WP_K = 0.00368208


def find_stockfish(explicit_path: str | Path | None = None) -> Path:
    """Locate a Stockfish executable from explicit path, env var, PATH, or repo tools/."""
    candidates: list[Path] = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    env_path = os.environ.get("STOCKFISH_PATH")
    if env_path:
        candidates.append(Path(env_path))
    for name in ("stockfish", "stockfish.exe"):
        found = shutil.which(name)
        if found:
            candidates.append(Path(found))
    repo_root = Path(__file__).resolve().parents[3]
    tools_dir = repo_root / "tools"
    if tools_dir.is_dir():
        for pattern in ("*stockfish*.exe", "*stockfish*"):
            for p in sorted(tools_dir.rglob(pattern)):
                if p.is_file() and not p.name.endswith((".zip", ".tar", ".gz", ".md", ".txt")):
                    candidates.append(p)
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        "Stockfish executable not found. Download an official Stockfish binary into "
        f"'{tools_dir}', pass --stockfish-path <path>, or set STOCKFISH_PATH."
    )


def score_to_cp(score: chess.engine.PovScore, turn: bool, cap: float = CP_CAP) -> tuple[float, bool]:
    """Convert a python-chess PovScore to capped centipawns from ``turn``'s perspective."""
    rel = score.pov(turn)
    if rel.is_mate():
        mate = rel.mate()
        if mate is None:
            return 0.0, True
        return (cap if mate > 0 else -cap), True
    cp = rel.score(mate_score=int(cap))
    if cp is None:
        return 0.0, False
    return float(max(-cap, min(cap, cp))), False


def cp_to_win_prob(cp: float, is_mate: bool = False) -> float:
    """Lichess standard centipawn -> win probability in [0, 1]."""
    if is_mate:
        return 1.0 if cp > 0 else 0.0
    z = -LICHESS_WP_K * float(cp)
    z = max(-40.0, min(40.0, z))
    return 1.0 / (1.0 + math.exp(z))


@dataclass(frozen=True)
class StockfishConfig:
    """Configuration for a Stockfish UCI player."""

    elo: int | None = None
    skill_level: int | None = None
    depth: int | None = None
    nodes: int | None = None
    time_limit: float | None = None
    threads: int = 1
    hash_mb: int = 16
    multipv: int = 1

    def engine_options(self) -> dict[str, Any]:
        opts: dict[str, Any] = {"Threads": self.threads, "Hash": self.hash_mb}
        if self.elo is not None:
            opts["UCI_LimitStrength"] = True
            opts["UCI_Elo"] = int(self.elo)
        elif self.skill_level is not None:
            opts["Skill Level"] = int(self.skill_level)
        return opts

    def limit(self) -> chess.engine.Limit:
        if self.depth is not None or self.nodes is not None or self.time_limit is not None:
            return chess.engine.Limit(
                depth=self.depth, nodes=self.nodes, time=self.time_limit,
            )
        return chess.engine.Limit(time=0.05)


def parse_stockfish_spec(spec: str) -> tuple[StockfishConfig, str]:
    """Parse ``stockfish`` or ``stockfish:elo=1500,time=0.05`` into ``(StockfishConfig, default_name)``."""
    if not (spec == "stockfish" or spec.startswith("stockfish:")):
        raise ValueError(f"Not a Stockfish spec: {spec!r}")
    kwargs: dict[str, Any] = {}
    label_parts: list[str] = []
    if ":" in spec:
        _, raw_opts = spec.split(":", 1)
        for token in raw_opts.split(","):
            token = token.strip()
            if not token:
                continue
            if "=" not in token:
                raise ValueError(f"Invalid Stockfish option {token!r}; expected key=value")
            key, val = token.split("=", 1)
            key = key.strip().lower()
            val = val.strip()
            if key == "elo":
                kwargs["elo"] = int(val)
                label_parts.append(f"elo{val}")
            elif key in ("skill", "skill_level"):
                kwargs["skill_level"] = int(val)
                label_parts.append(f"skill{val}")
            elif key == "depth":
                kwargs["depth"] = int(val)
                label_parts.append(f"d{val}")
            elif key == "nodes":
                kwargs["nodes"] = int(val)
                label_parts.append(f"n{val}")
            elif key in ("time", "time_limit"):
                kwargs["time_limit"] = float(val)
                label_parts.append(f"t{val}")
            elif key == "threads":
                kwargs["threads"] = int(val)
            elif key in ("hash", "hash_mb"):
                kwargs["hash_mb"] = int(val)
            elif key == "multipv":
                kwargs["multipv"] = int(val)
            else:
                raise ValueError(f"Unknown Stockfish option: {key!r}")
    name = "sf_" + "_".join(label_parts) if label_parts else "stockfish"
    return StockfishConfig(**kwargs), name


class StockfishPlayer:
    """Arena Player backed by a persistent Stockfish UCI engine process."""

    def __init__(
        self,
        name: str = "stockfish",
        *,
        engine_path: str | Path | None = None,
        config: StockfishConfig | None = None,
        engine_factory: Callable[[], Any] | None = None,
    ):
        self.name = name
        self.config = config or StockfishConfig()
        self._engine_path = None if engine_factory is not None else find_stockfish(engine_path)
        self._engine_factory = engine_factory
        self._engine: Any = None

    def _ensure_engine(self) -> Any:
        if self._engine is None:
            if self._engine_factory is not None:
                self._engine = self._engine_factory()
            else:
                assert self._engine_path is not None
                self._engine = chess.engine.SimpleEngine.popen_uci(str(self._engine_path))
            opts = self.config.engine_options()
            if opts and hasattr(self._engine, "configure"):
                # Filter to options supported by this engine build if options dict is exposed
                supported = getattr(self._engine, "options", None)
                if supported:
                    opts = {k: v for k, v in opts.items() if k in supported}
                if opts:
                    self._engine.configure(opts)
        return self._engine

    def ranked_moves(self, board: chess.Board, rng: np.random.Generator) -> list[tuple[chess.Move, float]]:
        legal = list(board.legal_moves)
        if not legal:
            return []
        engine = self._ensure_engine()
        limit = self.config.limit()
        if self.config.multipv > 1:
            k = min(self.config.multipv, len(legal))
            infos = engine.analyse(board, limit, multipv=k)
            if isinstance(infos, dict):
                infos = [infos]
            ranked: list[tuple[chess.Move, float]] = []
            seen: set[chess.Move] = set()
            for rank_idx, info in enumerate(infos):
                pv = info.get("pv")
                if pv and pv[0] in legal and pv[0] not in seen:
                    seen.add(pv[0])
                    ranked.append((pv[0], 1.0 if rank_idx == 0 else 0.0))
            for move in legal:
                if move not in seen:
                    ranked.append((move, 0.0))
            return ranked

        result = engine.play(board, limit)
        best = result.move
        if best is None or best not in legal:
            best = legal[0]
        return [(best, 1.0)] + [(m, 0.0) for m in legal if m != best]

    def close(self) -> None:
        if self._engine is not None:
            try:
                self._engine.quit()
            except Exception:
                pass
            self._engine = None

    def __enter__(self) -> "StockfishPlayer":
        self._ensure_engine()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def __del__(self) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Offline Stockfish Move-Quality Evaluation
# ---------------------------------------------------------------------------


def select_stratified_indices(
    phase: np.ndarray,
    per_phase: int = 1000,
    seed: int = 0,
) -> np.ndarray:
    """Deterministically pick ``per_phase`` row indices from each chess phase."""
    rng = np.random.default_rng(seed)
    chosen: list[np.ndarray] = []
    for phase_id in range(len(PHASE_NAMES)):
        pool = np.flatnonzero(phase == phase_id)
        if len(pool) == 0:
            continue
        k = min(len(pool), int(per_phase))
        chosen.append(np.sort(rng.choice(pool, size=k, replace=False)))
    if not chosen:
        return np.empty(0, dtype=np.int64)
    return np.sort(np.concatenate(chosen).astype(np.int64))


def _open_engine(engine_path: str | Path | None, threads: int, hash_mb: int) -> Any:
    sf_path = find_stockfish(engine_path)
    engine = chess.engine.SimpleEngine.popen_uci(str(sf_path))
    opts = {"Threads": threads, "Hash": hash_mb}
    supported = getattr(engine, "options", None)
    if supported:
        opts = {k: v for k, v in opts.items() if k in supported}
    if opts:
        engine.configure(opts)
    return engine


def _annotate_one(
    engine: Any,
    limit: chess.engine.Limit,
    idx: int,
    fen: str,
    human_uci: str,
    phase_val: int,
    multipv: int,
) -> dict[str, Any]:
    board = chess.Board(fen)
    turn = board.turn
    n_legal = board.legal_moves.count()
    k = min(multipv, max(1, n_legal))

    infos = engine.analyse(board, limit, multipv=k)
    if isinstance(infos, dict):
        infos = [infos]

    top_moves: list[dict[str, Any]] = []
    move_scores: dict[str, tuple[float, float, bool]] = {}
    for info in infos:
        pv = info.get("pv")
        score = info.get("score")
        if not pv or score is None:
            continue
        uci = pv[0].uci()
        cp, is_mate = score_to_cp(score, turn)
        wp = cp_to_win_prob(cp, is_mate)
        top_moves.append({"uci": uci, "cp": cp, "wp": wp, "is_mate": is_mate})
        if uci not in move_scores:
            move_scores[uci] = (cp, wp, is_mate)

    if not top_moves:
        raise RuntimeError(f"Stockfish returned no PV for row {idx} ({fen})")

    best = top_moves[0]
    best_uci = best["uci"]
    best_cp = float(best["cp"])
    best_wp = float(best["wp"])
    best_is_mate = bool(best["is_mate"])

    if len(top_moves) >= 2:
        second_cp = float(top_moves[1]["cp"])
        sharpness = max(0.0, best_cp - second_cp)
    else:
        second_cp = float("nan")
        sharpness = float("nan")

    if human_uci in move_scores:
        human_cp, human_wp, _ = move_scores[human_uci]
    else:
        h_info = engine.analyse(
            board, limit, root_moves=[chess.Move.from_uci(human_uci)],
        )
        if isinstance(h_info, list):
            h_info = h_info[0]
        human_cp, h_mate = score_to_cp(h_info["score"], turn)
        human_wp = cp_to_win_prob(human_cp, h_mate)

    return {
        "row_idx": int(idx),
        "phase": int(phase_val),
        "fen": fen,
        "human_move_uci": human_uci,
        "best_move_uci": best_uci,
        "best_cp": best_cp,
        "best_win_prob": best_wp,
        "best_is_mate": best_is_mate,
        "second_cp": second_cp,
        "sharpness_cp": sharpness,
        "human_cp": float(human_cp),
        "human_cpl": float(max(0.0, best_cp - human_cp)),
        "human_wpl": float(max(0.0, best_wp - human_wp)),
        "top_moves_json": json.dumps(top_moves),
    }


def annotate_positions(
    row_indices: Iterable[int],
    fens: np.ndarray,
    human_moves: np.ndarray,
    phases: np.ndarray,
    *,
    engine_path: str | Path | None = None,
    depth: int | None = 12,
    nodes: int | None = None,
    time_limit: float | None = None,
    multipv: int = 5,
    threads: int = 1,
    hash_mb: int = 64,
    workers: int = 1,
    progress: bool = True,
    engine: Any | None = None,
) -> pa.Table:
    """Run Stockfish MultiPV once on selected positions and return a PyArrow table.

    Set ``workers > 1`` (with ``threads=1``) to run independent Stockfish
    subprocesses in parallel for near-linear speedup across CPU cores.
    """
    indices = np.asarray(list(row_indices), dtype=np.int64)
    limit = chess.engine.Limit(depth=depth, nodes=nodes, time=time_limit)
    n_workers = 1 if engine is not None else max(1, int(workers))

    tasks = [
        (pos_i, int(idx), str(fens[idx]), str(human_moves[idx]), int(phases[idx]))
        for pos_i, idx in enumerate(indices.tolist())
    ]
    results: list[dict[str, Any] | None] = [None] * len(tasks)

    if n_workers == 1:
        owns_engine = engine is None
        if owns_engine:
            engine = _open_engine(engine_path, threads=threads, hash_mb=hash_mb)
        iterator: Iterable[tuple[int, int, str, str, int]] = tasks
        if progress:
            from tqdm import tqdm
            iterator = tqdm(tasks, desc="Stockfish annotate", leave=False)
        try:
            for pos_i, idx, fen, human_uci, ph in iterator:
                results[pos_i] = _annotate_one(engine, limit, idx, fen, human_uci, ph, multipv)
        finally:
            if owns_engine:
                engine.quit()
    else:
        import queue
        import threading

        pbar = None
        if progress:
            from tqdm import tqdm
            pbar = tqdm(total=len(tasks), desc=f"Stockfish annotate ({n_workers}w)", leave=False)
        lock = threading.Lock()
        work_q: queue.Queue[tuple[int, int, str, str, int] | None] = queue.Queue()
        for t in tasks:
            work_q.put(t)
        for _ in range(n_workers):
            work_q.put(None)

        def _worker() -> None:
            eng = _open_engine(engine_path, threads=threads, hash_mb=hash_mb)
            try:
                while True:
                    item = work_q.get()
                    if item is None:
                        return
                    pos_i, idx, fen, human_uci, ph = item
                    res = _annotate_one(eng, limit, idx, fen, human_uci, ph, multipv)
                    results[pos_i] = res
                    if pbar is not None:
                        with lock:
                            pbar.update(1)
            finally:
                eng.quit()

        try:
            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                futs = [pool.submit(_worker) for _ in range(n_workers)]
                for fut in futs:
                    fut.result()
        finally:
            if pbar is not None:
                pbar.close()

    rows = [r for r in results if r is not None]
    cols = {key: [r[key] for r in rows] for key in (
        "row_idx", "phase", "fen", "human_move_uci", "best_move_uci",
        "best_cp", "best_win_prob", "best_is_mate", "second_cp", "sharpness_cp",
        "human_cp", "human_cpl", "human_wpl", "top_moves_json",
    )}

    table = pa.table({
        "row_idx": pa.array(cols["row_idx"], type=pa.int64()),
        "phase": pa.array(cols["phase"], type=pa.uint8()),
        "fen": pa.array(cols["fen"], type=pa.string()),
        "human_move_uci": pa.array(cols["human_move_uci"], type=pa.string()),
        "best_move_uci": pa.array(cols["best_move_uci"], type=pa.string()),
        "best_cp": pa.array(cols["best_cp"], type=pa.float32()),
        "best_win_prob": pa.array(cols["best_win_prob"], type=pa.float32()),
        "best_is_mate": pa.array(cols["best_is_mate"], type=pa.bool_()),
        "second_cp": pa.array(cols["second_cp"], type=pa.float32()),
        "sharpness_cp": pa.array(cols["sharpness_cp"], type=pa.float32()),
        "human_cp": pa.array(cols["human_cp"], type=pa.float32()),
        "human_cpl": pa.array(cols["human_cpl"], type=pa.float32()),
        "human_wpl": pa.array(cols["human_wpl"], type=pa.float32()),
        "top_moves_json": pa.array(cols["top_moves_json"], type=pa.string()),
    })
    meta = {
        "depth": depth, "nodes": nodes, "time_limit": time_limit,
        "multipv": multipv, "rows": len(indices),
    }
    return table.replace_schema_metadata({b"it3160.sf": json.dumps(meta).encode()})


def save_annotations(table: pa.Table, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table, path, compression="zstd")


def load_annotations(path: str | Path) -> tuple[dict[str, np.ndarray], dict]:
    table = pq.read_table(path)
    data = {name: table.column(name).to_numpy() for name in table.column_names}
    raw_meta = (table.schema.metadata or {}).get(b"it3160.sf")
    meta = json.loads(raw_meta) if raw_meta else {}
    return data, meta


def _summarize_sf_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"samples": 0}
    cpls = np.array([r["pred_cpl"] for r in rows], np.float64)
    wpls = np.array([r["pred_wpl"] for r in rows], np.float64)
    h_cpls = np.array([r["human_cpl"] for r in rows], np.float64)
    h_wpls = np.array([r["human_wpl"] for r in rows], np.float64)
    valid = ~np.isnan(cpls)
    n_valid = int(valid.sum())

    human_hit = np.array([r["pred_uci"] == r["human_uci"] for r in rows], bool)
    sf_top1 = np.array([r["sf_rank"] == 1 for r in rows], bool)
    sf_top3 = np.array([1 <= r["sf_rank"] <= 3 for r in rows], bool)
    sf_top5 = np.array([1 <= r["sf_rank"] <= 5 for r in rows], bool)

    out: dict[str, Any] = {
        "samples": n,
        "scored_samples": n_valid,
        "coverage_pct": float(n_valid / n * 100.0),
        "human_top1": float(human_hit.mean() * 100.0),
        "sf_top1_agreement": float(sf_top1.mean() * 100.0),
        "sf_top3_agreement": float(sf_top3.mean() * 100.0),
        "sf_top5_agreement": float(sf_top5.mean() * 100.0),
        "human_acpl": float(np.nanmean(h_cpls)),
        "human_mean_wpl_pct": float(np.nanmean(h_wpls) * 100.0),
    }
    if n_valid > 0:
        vc = cpls[valid]
        vw = wpls[valid]
        vh = h_cpls[valid]
        vhit = human_hit[valid]
        pred_cp = np.array([r["pred_cp"] for r in rows], np.float64)[valid]
        human_cp = np.array([r["human_cp"] for r in rows], np.float64)[valid]
        wrong = ~vhit
        out.update({
            "acpl": float(vc.mean()),
            "median_cpl": float(np.median(vc)),
            "delta_acpl_vs_human": float(vc.mean() - vh.mean()),
            "mean_wpl_pct": float(vw.mean() * 100.0),
            "inaccuracy_rate_50": float((vc >= 50.0).mean() * 100.0),
            "mistake_rate_100": float((vc >= 100.0).mean() * 100.0),
            "blunder_rate_200": float((vc >= 200.0).mean() * 100.0),
            "blunder_rate_300": float((vc >= 300.0).mean() * 100.0),
            "human_blunder_rate_200": float((vh >= 200.0).mean() * 100.0),
            "equal_or_better_than_human_pct": float((pred_cp >= human_cp - 10.0).mean() * 100.0),
            "human_wrong_but_sf_good_30cp_pct": (
                float((vc[wrong] <= 30.0).mean() * 100.0) if wrong.any() else None
            ),
        })
    return out


def _sharpness_bin(gap_cp: float) -> str:
    if math.isnan(gap_cp):
        return "only_move"
    if gap_cp > 150.0:
        return "forced (>150cp)"
    if gap_cp > 50.0:
        return "tactical (50-150cp)"
    return "quiet (<=50cp)"


def score_predictions_with_stockfish(
    predictions: Predictions,
    annotations: dict[str, np.ndarray],
    *,
    engine_path: str | Path | None = None,
    depth: int | None = 12,
    nodes: int | None = None,
    time_limit: float | None = None,
    threads: int = 1,
    hash_mb: int = 64,
    workers: int = 1,
    evaluate_misses: bool = True,
    progress: bool = True,
    engine: Any | None = None,
    non_canonical: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score a model's Top-1 predictions against cached Stockfish annotations.

    Cache hits (model move in Stockfish MultiPV or equal to human move) need 0
    engine calls. When ``evaluate_misses=True``, remaining moves are evaluated
    with a single-root-move Stockfish search so ACPL and blunder rates have 100%
    coverage.
    """
    decoder = decode_move_non_canonical if non_canonical else decode_move
    pred_map = {int(r): i for i, r in enumerate(predictions.row_idx)}
    ann_rows = annotations["row_idx"]
    n = len(ann_rows)

    # First pass: resolve cache hits and collect cache misses
    records: list[dict[str, Any]] = []
    misses: list[tuple[int, str, str]] = []
    for k in range(n):
        row_idx = int(ann_rows[k])
        if row_idx not in pred_map:
            continue
        pi = pred_map[row_idx]
        fen = str(annotations["fen"][k])
        board = chess.Board(fen)
        action_id = int(predictions.top_ids[pi, 0])
        pred_uci = decoder(board, action_id).uci()
        human_uci = str(annotations["human_move_uci"][k])
        best_cp = float(annotations["best_cp"][k])
        best_wp = float(annotations["best_win_prob"][k])
        human_cp = float(annotations["human_cp"][k])
        human_cpl = float(annotations["human_cpl"][k])
        human_wpl = float(annotations["human_wpl"][k])
        sharpness = float(annotations["sharpness_cp"][k])
        top_moves = json.loads(str(annotations["top_moves_json"][k]))

        sf_rank = 0
        pred_cp = float("nan")
        pred_wp = float("nan")
        for r_idx, item in enumerate(top_moves, start=1):
            if item["uci"] == pred_uci:
                sf_rank = r_idx
                pred_cp = float(item["cp"])
                pred_wp = float(item["wp"])
                break
        if math.isnan(pred_cp) and pred_uci == human_uci:
            pred_cp = human_cp
            pred_wp = max(0.0, best_wp - human_wpl)

        rec = {
            "row_idx": row_idx,
            "phase": int(annotations["phase"][k]),
            "fen": fen,
            "human_uci": human_uci,
            "pred_uci": pred_uci,
            "best_uci": str(annotations["best_move_uci"][k]),
            "sf_rank": sf_rank,
            "best_cp": best_cp,
            "best_wp": best_wp,
            "human_cp": human_cp,
            "human_cpl": human_cpl,
            "human_wpl": human_wpl,
            "pred_cp": pred_cp,
            "pred_cpl": float(max(0.0, best_cp - pred_cp)) if not math.isnan(pred_cp) else float("nan"),
            "pred_wpl": float(max(0.0, best_wp - pred_wp)) if not math.isnan(pred_wp) else float("nan"),
            "sharpness_cp": sharpness,
            "sharpness_bin": _sharpness_bin(sharpness),
        }
        if math.isnan(pred_cp):
            misses.append((len(records), fen, pred_uci))
        records.append(rec)

    if evaluate_misses and misses:
        limit = chess.engine.Limit(depth=depth, nodes=nodes, time=time_limit)
        n_workers = 1 if engine is not None else max(1, int(workers))
        if n_workers == 1:
            owns_engine = engine is None
            if owns_engine:
                engine = _open_engine(engine_path, threads=threads, hash_mb=hash_mb)
            iterator: Iterable[tuple[int, str, str]] = misses
            if progress:
                from tqdm import tqdm
                iterator = tqdm(misses, desc="Stockfish cache misses", leave=False)
            try:
                for rec_i, fen, pred_uci in iterator:
                    board = chess.Board(fen)
                    info = engine.analyse(board, limit, root_moves=[chess.Move.from_uci(pred_uci)])
                    if isinstance(info, list):
                        info = info[0]
                    cp, is_mate = score_to_cp(info["score"], board.turn)
                    wp = cp_to_win_prob(cp, is_mate)
                    rec = records[rec_i]
                    rec["pred_cp"] = cp
                    rec["pred_cpl"] = float(max(0.0, rec["best_cp"] - cp))
                    rec["pred_wpl"] = float(max(0.0, rec["best_wp"] - wp))
            finally:
                if owns_engine:
                    engine.quit()
        else:
            import queue
            import threading

            pbar = None
            if progress:
                from tqdm import tqdm
                pbar = tqdm(total=len(misses), desc=f"Stockfish misses ({n_workers}w)", leave=False)
            lock = threading.Lock()
            work_q: queue.Queue[tuple[int, str, str] | None] = queue.Queue()
            for item in misses:
                work_q.put(item)
            for _ in range(n_workers):
                work_q.put(None)

            def _miss_worker() -> None:
                eng = _open_engine(engine_path, threads=threads, hash_mb=hash_mb)
                try:
                    while True:
                        item = work_q.get()
                        if item is None:
                            return
                        rec_i, fen, pred_uci = item
                        board = chess.Board(fen)
                        info = eng.analyse(board, limit, root_moves=[chess.Move.from_uci(pred_uci)])
                        if isinstance(info, list):
                            info = info[0]
                        cp, is_mate = score_to_cp(info["score"], board.turn)
                        wp = cp_to_win_prob(cp, is_mate)
                        rec = records[rec_i]
                        rec["pred_cp"] = cp
                        rec["pred_cpl"] = float(max(0.0, rec["best_cp"] - cp))
                        rec["pred_wpl"] = float(max(0.0, rec["best_wp"] - wp))
                        if pbar is not None:
                            with lock:
                                pbar.update(1)
                finally:
                    eng.quit()

            try:
                with ThreadPoolExecutor(max_workers=n_workers) as pool:
                    futs = [pool.submit(_miss_worker) for _ in range(n_workers)]
                    for fut in futs:
                        fut.result()
            finally:
                if pbar is not None:
                    pbar.close()

    summary: dict[str, Any] = {"overall": _summarize_sf_rows(records)}
    for phase_id, name in enumerate(PHASE_NAMES):
        summary[name] = _summarize_sf_rows([r for r in records if r["phase"] == phase_id])
    sharp_order = ("quiet (<=50cp)", "tactical (50-150cp)", "forced (>150cp)", "only_move")
    summary["by_sharpness"] = {
        label: _summarize_sf_rows([r for r in records if r["sharpness_bin"] == label])
        for label in sharp_order
        if any(r["sharpness_bin"] == label for r in records)
    }
    return summary, records


def stockfish_metrics_markdown(summary: dict[str, Any], title: str = "Stockfish Move-Quality Evaluation") -> str:
    """Format Stockfish offline evaluation metrics into readable Markdown tables."""
    def _f(v, d=1):
        return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.{d}f}"

    lines = [
        f"# {title}",
        "",
        "| Group | N | ACPL ↓ | Human ACPL | ΔACPL | WPL % ↓ | Blunder ≥200cp % ↓ | SF Top-1 % ↑ | SF Top-3 % ↑ | Human≠ but SF≤30cp % ↑ |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group in ("overall", *PHASE_NAMES):
        row = summary.get(group, {})
        if not row or not row.get("samples"):
            continue
        lines.append(
            f"| {group} | {row['samples']} | {_f(row.get('acpl'))} | {_f(row.get('human_acpl'))}"
            f" | {_f(row.get('delta_acpl_vs_human'))} | {_f(row.get('mean_wpl_pct'), 2)}"
            f" | {_f(row.get('blunder_rate_200'), 2)} | {_f(row.get('sf_top1_agreement'), 2)}"
            f" | {_f(row.get('sf_top3_agreement'), 2)} | {_f(row.get('human_wrong_but_sf_good_30cp_pct'), 2)} |"
        )
    if summary.get("by_sharpness"):
        lines += [
            "",
            "## By position sharpness (SF #1 − #2 gap)",
            "",
            "| Sharpness | N | ACPL ↓ | Human ACPL | Blunder ≥200cp % ↓ | SF Top-1 % ↑ | Human Top-1 % ↑ |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for label, row in summary["by_sharpness"].items():
            lines.append(
                f"| {label} | {row['samples']} | {_f(row.get('acpl'))} | {_f(row.get('human_acpl'))}"
                f" | {_f(row.get('blunder_rate_200'), 2)} | {_f(row.get('sf_top1_agreement'), 2)}"
                f" | {_f(row.get('human_top1'), 2)} |"
            )
    return "\n".join(lines) + "\n"
