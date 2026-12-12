"""Run zero-retraining evaluation & inference ablations on any trained checkpoint.

Includes three ablation suites (select all or a subset via --only):
  1. ``occlusion``   : Zero out castling (ch 12-15), en-passant (ch 16), or all aux planes.
  2. ``calibration`` : Fit post-hoc temperature scaling T* on validation, measure NLL & ECE on test.
  3. ``decoding``    : Arena decoding ablations (T=0 vs T=0.2/0.5, avoid_repetition ON/OFF,
                       and 1-ply mate-in-1 / anti-stalemate tactical guard).

Examples:
  python scripts/run_eval_ablations.py --checkpoint runs/e1/best_model.pt --name E1
  python scripts/run_eval_ablations.py --checkpoint runs/smoke/best_model.pt --name Smoke \
      --limit 2000 --openings 10 --out results/ablations/smoke
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch  # noqa: E402

from IT3160.evaluation.agent import PolicyAgent  # noqa: E402
from IT3160.evaluation.arena import (  # noqa: E402
    GreedyMaterialPlayer, ModelPlayer, RandomPlayer, TacticalGuardPlayer,
    openings_from_meta, play_match, summarize_match,
)
from IT3160.evaluation.calibration import (  # noqa: E402
    fit_temperature_scaling, run_channel_occlusion, scaled_predict_fn,
)
from IT3160.evaluation.checkpoint import load_policy_model  # noqa: E402
from IT3160.evaluation.inference import model_predict_fn, run_inference  # noqa: E402
from IT3160.evaluation.meta import load_meta  # noqa: E402
from IT3160.evaluation.metrics import GROUPS, summarize_by_phase  # noqa: E402

DEFAULT_VAL = str(REPO_ROOT / "data" / "tensors" / "official-v1" / "validation.h5")
DEFAULT_TEST = str(REPO_ROOT / "data" / "tensors" / "official-v1" / "test.h5")
DEFAULT_META = str(REPO_ROOT / "data" / "tensors" / "official-v1" / "test_meta.parquet")


def _format_markdown(name: str, report: dict) -> str:
    lines = [f"# Zero-Retrain Ablations — {name}", ""]
    if "occlusion" in report:
        lines += [
            "## 1. Input Channel Occlusion (test split)",
            "",
            "| Variant | Zeroed channels | NLL | ΔNLL | Top-1 % | ΔTop-1 (pp) | Unmasked illegal % |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
        for variant, data in report["occlusion"].items():
            ov = data["summary"]["overall"]
            d = data.get("delta_vs_full", {}).get("overall", {})
            lines.append(
                f"| {variant} | {data['zero_channels']} | {ov['nll']:.4f} | {d.get('delta_nll', 0.0):+.4f}"
                f" | {ov['top1']:.2f} | {d.get('delta_top1', 0.0):+.2f} | {ov['unmasked_illegal_top1']:.2f} |"
            )
        lines.append("")

    if "calibration" in report:
        cal = report["calibration"]
        t_star = cal["fit"]["best_temperature"]
        lines += [
            f"## 2. Post-hoc Temperature Scaling (T* = {t_star:.3f} fit on validation)",
            "",
            "| Group | Raw NLL (T=1) | Scaled NLL (T*) | ΔNLL | Raw ECE % | Scaled ECE % | Raw Conf % | Scaled Conf % |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for group in GROUPS:
            raw = cal["test_raw"].get(group, {})
            scl = cal["test_scaled"].get(group, {})
            if not raw.get("samples"):
                continue
            lines.append(
                f"| {group} | {raw['nll']:.4f} | {scl['nll']:.4f} | {scl['nll'] - raw['nll']:+.4f}"
                f" | {raw['ece']:.2f} | {scl['ece']:.2f}"
                f" | {raw['mean_confidence']:.2f} | {scl['mean_confidence']:.2f} |"
            )
        lines.append("")

    if "decoding" in report:
        lines += [
            f"## 3. Arena Decoding Ablations (vs {report['decoding']['opponent']}, {report['decoding']['games']} games each)",
            "",
            "| Variant | W / D / L | Score | ΔElo | Stalemates | Repetitions | Mean plies |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for variant, s in report["decoding"]["variants"].items():
            stale = s["terminations"].get("stalemate", 0)
            rep = s["terminations"].get("threefold_repetition", 0)
            lines.append(
                f"| {variant} | +{s['a_wins']} ={s['draws']} -{s['a_losses']}"
                f" | {s['a_score']:.3f} | {s['elo_diff']:+.0f} | {stale} | {rep} | {s['mean_plies']:.0f} |"
            )
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint (.pt)")
    parser.add_argument("--name", default=None, help="Display name")
    parser.add_argument("--only", nargs="+", choices=("occlusion", "calibration", "decoding"),
                        default=("occlusion", "calibration", "decoding"),
                        help="Ablation suites to run (default: all three)")
    parser.add_argument("--val-data", default=DEFAULT_VAL)
    parser.add_argument("--test-data", default=DEFAULT_TEST)
    parser.add_argument("--meta", default=DEFAULT_META)
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit for quick runs")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--openings", type=int, default=25, help="Openings per decoding variant (games=2x)")
    parser.add_argument("--opponent", choices=("random", "greedy"), default="random",
                        help="Opponent for arena decoding ablation (default: random)")
    parser.add_argument("--max-plies", type=int, default=300)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--out", default=None, help="Output folder")
    args = parser.parse_args(argv)

    ckpt_path = Path(args.checkpoint)
    name = args.name or f"{ckpt_path.parent.name}-{ckpt_path.stem}"
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out_dir = Path(args.out) if args.out else REPO_ROOT / "results" / "ablations" / name
    out_dir.mkdir(parents=True, exist_ok=True)

    model, model_info = load_policy_model(ckpt_path, device)
    report: dict = {
        "name": name,
        "checkpoint": str(ckpt_path),
        "model_config": model_info["model_config"],
        "limit": args.limit,
    }

    if "occlusion" in args.only:
        print("\n>>> Running input channel occlusion ablation <<<")
        report["occlusion"] = run_channel_occlusion(
            model, args.test_data, device=device, batch_size=args.batch_size, limit=args.limit,
        )

    if "calibration" in args.only:
        print("\n>>> Running post-hoc temperature scaling calibration <<<")
        fit = fit_temperature_scaling(
            model, args.val_data, device=device, batch_size=args.batch_size, limit=args.limit,
        )
        t_star = fit["best_temperature"]
        raw_preds = run_inference(
            model_predict_fn(model, device), args.test_data,
            device=device, batch_size=args.batch_size, limit=args.limit,
        )
        scaled_preds = run_inference(
            scaled_predict_fn(model, device, t_star), args.test_data,
            device=device, batch_size=args.batch_size, limit=args.limit,
        )
        report["calibration"] = {
            "fit": fit,
            "test_raw": summarize_by_phase(raw_preds),
            "test_scaled": summarize_by_phase(scaled_preds),
        }

    if "decoding" in args.only:
        print(f"\n>>> Running arena decoding ablations vs {args.opponent} <<<")
        meta = load_meta(args.meta)
        openings = openings_from_meta(meta["fen"], meta["ply"], args.openings, seed=args.seed)
        opp = RandomPlayer("random") if args.opponent == "random" else GreedyMaterialPlayer("greedy")
        agent = PolicyAgent(model, device)
        base_player = ModelPlayer(name, agent)

        configs = [
            ("argmax_avoid_rep", base_player, 0.0, True),
            ("argmax_allow_rep", base_player, 0.0, False),
            ("temp_0.2_avoid_rep", base_player, 0.2, True),
            ("temp_0.5_avoid_rep", base_player, 0.5, True),
            ("argmax_tactical_guard", TacticalGuardPlayer(base_player, name=name), 0.0, True),
        ]
        variant_results = {}
        for label, player, temp, avoid_rep in configs:
            games = play_match(
                player, opp, openings, seed=args.seed, max_plies=args.max_plies,
                temperature=temp, avoid_repetition=avoid_rep, progress=False,
            )
            variant_results[label] = summarize_match(games, player.name, opp.name)
        report["decoding"] = {
            "opponent": args.opponent,
            "openings": len(openings),
            "games": len(openings) * 2,
            "variants": variant_results,
        }

    (out_dir / "ablations_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    md = _format_markdown(name, report)
    (out_dir / "ablations_summary.md").write_text(md, encoding="utf-8")
    print("\n" + md)
    print(f"Saved ablation report to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
