"""Run a controlled Elo ladder against baselines and calibrated Stockfish levels.

Plays the same set of test-game openings (colour-swapped) against each opponent
in ``--opponents`` and produces a consolidated table with W/D/L, score + 95% CI,
relative Elo diff, stalemate rate, and anchored Elo estimate (from Stockfish
``elo=...`` opponents where score is strictly between 0 and 1).

Examples:
  python scripts/run_elo_ladder.py --checkpoint runs/e1/best_model.pt --name E1 --openings 50
  python scripts/run_elo_ladder.py --checkpoint runs/smoke/best_model.pt --name Smoke \
      --opponents random greedy --openings 25
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from IT3160.evaluation.agent import PolicyAgent  # noqa: E402
from IT3160.evaluation.arena import (  # noqa: E402
    GreedyMaterialPlayer, ModelPlayer, RandomPlayer, TacticalGuardPlayer,
    close_player, game_to_dict, openings_from_meta, play_match, summarize_match, to_pgn,
)
from IT3160.evaluation.checkpoint import load_policy_model  # noqa: E402
from IT3160.evaluation.meta import load_meta  # noqa: E402
from IT3160.evaluation.stockfish import (  # noqa: E402
    StockfishPlayer, find_stockfish, parse_stockfish_spec,
)

DEFAULT_META = str(REPO_ROOT / "data" / "tensors" / "official-v1" / "test_meta.parquet")
DEFAULT_OPPONENTS = [
    "random",
    "greedy",
    "stockfish:depth=1",
    "stockfish:elo=1320,time=0.05",
    "stockfish:elo=1500,time=0.05",
    "stockfish:elo=1800,time=0.05",
]


def _make_opponent(spec: str, stockfish_path: str | None) -> tuple[object, str, int | None]:
    if spec == "random":
        return RandomPlayer("random"), "random", None
    if spec == "greedy":
        return GreedyMaterialPlayer("greedy"), "greedy", None
    if spec == "stockfish" or spec.startswith("stockfish:"):
        cfg, label = parse_stockfish_spec(spec)
        return StockfishPlayer(label, engine_path=stockfish_path, config=cfg), label, cfg.elo
    raise ValueError(f"Unsupported ladder opponent spec: {spec!r}")


def format_ladder_markdown(model_name: str, rows: list[dict], anchored_elo: float | None) -> str:
    lines = [
        f"# Elo Ladder — {model_name}",
        "",
        "| Opponent | Games | W / D / L | Score [95% CI] | ΔElo [95% CI] | Stalemates | Mean plies |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        s = r["summary"]
        ci = s["a_score_ci95"]
        elo_ci = s["elo_diff_ci95"]
        score_str = f"{s['a_score']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]" if not math.isnan(ci[0]) else f"{s['a_score']:.3f}"
        elo_str = (
            f"{s['elo_diff']:+.0f} [{elo_ci[0]:+.0f}, {elo_ci[1]:+.0f}]"
            if elo_ci else f"{s['elo_diff']:+.0f}"
        )
        stale = s["terminations"].get("stalemate", 0)
        lines.append(
            f"| {r['opponent']} | {s['games']} | +{s['a_wins']} ={s['draws']} -{s['a_losses']}"
            f" | {score_str} | {elo_str} | {stale} | {s['mean_plies']:.0f} |"
        )
    if anchored_elo is not None:
        lines += ["", f"**Estimated Stockfish-anchored Elo:** ~**{anchored_elo:.0f}**"]
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint (.pt)")
    parser.add_argument("--name", default=None, help="Display name for the model")
    parser.add_argument("--opponents", nargs="+", default=None,
                        help="List of opponent specs (default: random, greedy, + Stockfish levels if installed)")
    parser.add_argument("--stockfish-path", default=None, help="Path to Stockfish executable")
    parser.add_argument("--tactical-guard", action="store_true",
                        help="Enable 1-ply mate-in-1 + anti-stalemate guard on the model")
    parser.add_argument("--openings", type=int, default=25, help="Openings per opponent (games = 2x)")
    parser.add_argument("--openings-file", default=None, help="Optional FEN file overriding --meta")
    parser.add_argument("--meta", default=DEFAULT_META, help="Test metadata parquet")
    parser.add_argument("--min-ply", type=int, default=8)
    parser.add_argument("--max-ply", type=int, default=12)
    parser.add_argument("--max-plies", type=int, default=300)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--allow-repetition", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--out", default=None, help="Output directory")
    args = parser.parse_args(argv)

    ckpt_path = Path(args.checkpoint)
    model_name = args.name or f"{ckpt_path.parent.name}-{ckpt_path.stem}"
    device = torch.device(args.device)

    opponents = args.opponents
    if opponents is None:
        try:
            find_stockfish(args.stockfish_path)
            opponents = list(DEFAULT_OPPONENTS)
        except FileNotFoundError:
            print("Note: Stockfish binary not found; running ladder on [random, greedy] only. "
                  "Install Stockfish or pass --stockfish-path to include Stockfish levels.")
            opponents = ["random", "greedy"]

    if args.openings_file:
        lines = Path(args.openings_file).read_text(encoding="utf-8").splitlines()
        openings = [line.strip() for line in lines if line.strip()][: args.openings]
    else:
        meta = load_meta(args.meta)
        openings = openings_from_meta(meta["fen"], meta["ply"], args.openings,
                                      min_ply=args.min_ply, max_ply=args.max_ply, seed=args.seed)

    model, model_info = load_policy_model(ckpt_path, device)
    player_a = ModelPlayer(model_name, PolicyAgent(model, device))
    if args.tactical_guard:
        player_a = TacticalGuardPlayer(player_a, name=model_name)

    out_dir = Path(args.out) if args.out else REPO_ROOT / "results" / "elo_ladder" / model_name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "openings.txt").write_text("\n".join(openings) + "\n", encoding="utf-8")

    rows: list[dict] = []
    anchored_estimates: list[float] = []
    for spec in opponents:
        opp, opp_label, opp_elo = _make_opponent(spec, args.stockfish_path)
        print(f"\n>>> Ladder match: {model_name} vs {opp_label} ({len(openings) * 2} games) <<<")
        try:
            games = play_match(
                player_a, opp, openings, seed=args.seed, max_plies=args.max_plies,
                temperature=args.temperature, avoid_repetition=not args.allow_repetition,
            )
        finally:
            close_player(opp)

        summary = summarize_match(games, model_name, opp_label)
        match_dir = out_dir / f"vs_{opp_label}"
        match_dir.mkdir(parents=True, exist_ok=True)
        (match_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        with (match_dir / "games.jsonl").open("w", encoding="utf-8") as f:
            for g in games:
                f.write(json.dumps(game_to_dict(g)) + "\n")
        (match_dir / "games.pgn").write_text(
            "\n\n".join(to_pgn(g, round_number=i + 1) for i, g in enumerate(games)) + "\n",
            encoding="utf-8",
        )
        rows.append({"spec": spec, "opponent": opp_label, "opponent_elo": opp_elo, "summary": summary})
        if opp_elo is not None and 0.05 <= summary["a_score"] <= 0.95:
            anchored_estimates.append(float(opp_elo + summary["elo_diff"]))

    anchored_elo = float(np.mean(anchored_estimates)) if anchored_estimates else None
    payload = {
        "model": model_name,
        "checkpoint": str(ckpt_path),
        "model_config": model_info["model_config"],
        "tactical_guard": args.tactical_guard,
        "openings": len(openings),
        "anchored_elo_estimate": anchored_elo,
        "matches": rows,
    }
    (out_dir / "ladder_summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    md = format_ladder_markdown(model_name, rows, anchored_elo)
    (out_dir / "ladder_summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"Saved ladder results to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
