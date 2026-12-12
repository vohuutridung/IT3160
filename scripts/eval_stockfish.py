"""Offline Stockfish move-quality benchmark (ACPL, WPL, blunder rate, sharpness slices).

Two-stage workflow matching IT3160's offline evaluation philosophy:
  1) ``annotate``: run Stockfish MultiPV ONCE on a stratified sample of test
     positions (e.g. 1,000 per phase = 3,000 total) and save
     ``test_sf_annotations.parquet``.
  2) ``score``: evaluate ANY model's ``predictions.parquet`` against that cache.
     Moves present in Stockfish MultiPV or matching the human move need 0 engine
     calls; cache misses are optionally evaluated with a fast single-root search.

Examples:
  python scripts/eval_stockfish.py annotate --per-phase 1000 --depth 12
  python scripts/eval_stockfish.py score --eval-dir runs/e1/eval/best_model__test \
      --annotations data/tensors/official-v1/test_sf_annotations.parquet
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import h5py  # noqa: E402

from IT3160.evaluation.inference import load_prediction_metadata, load_predictions  # noqa: E402
from IT3160.evaluation.meta import load_meta  # noqa: E402
from IT3160.evaluation.stockfish import (  # noqa: E402
    annotate_positions, load_annotations, save_annotations,
    score_predictions_with_stockfish, select_stratified_indices,
    stockfish_metrics_markdown,
)

DEFAULT_H5 = str(REPO_ROOT / "data" / "tensors" / "official-v1" / "test.h5")
DEFAULT_META = str(REPO_ROOT / "data" / "tensors" / "official-v1" / "test_meta.parquet")
DEFAULT_ANNOTATIONS = str(REPO_ROOT / "data" / "tensors" / "official-v1" / "test_sf_annotations.parquet")


def cmd_annotate(args) -> int:
    out_path = Path(args.out)
    if out_path.exists() and not args.overwrite:
        print(f"Error: {out_path} already exists; pass --overwrite to replace it.", file=sys.stderr)
        return 2
    with h5py.File(args.data, "r") as f:
        phases = f["phase"][:]
    meta = load_meta(args.meta)
    if len(meta["fen"]) != len(phases):
        raise ValueError(f"Meta rows ({len(meta['fen'])}) != HDF5 rows ({len(phases)})")
    indices = select_stratified_indices(phases, per_phase=args.per_phase, seed=args.seed)
    print(f"Annotating {len(indices):,} stratified positions (per_phase={args.per_phase}, "
          f"depth={args.depth}, multipv={args.multipv}, workers={args.workers}, threads={args.threads})")
    table = annotate_positions(
        indices,
        meta["fen"],
        meta["move_uci"],
        phases,
        engine_path=args.stockfish_path,
        depth=args.depth,
        nodes=args.nodes,
        time_limit=args.time,
        multipv=args.multipv,
        threads=args.threads,
        hash_mb=args.hash_mb,
        workers=args.workers,
    )
    save_annotations(table, out_path)
    print(f"Saved Stockfish annotations to {out_path}")
    return 0


def cmd_score(args) -> int:
    eval_dir = Path(args.eval_dir)
    pred_path = eval_dir / "predictions.parquet"
    if not pred_path.is_file():
        raise FileNotFoundError(f"Missing predictions.parquet in {eval_dir}")
    out_dir = Path(args.out_dir) if args.out_dir else eval_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    predictions = load_predictions(pred_path)
    pred_meta = load_prediction_metadata(pred_path)
    non_canonical = bool(pred_meta.get("non_canonical", False))
    annotations, ann_meta = load_annotations(args.annotations)
    summary, records = score_predictions_with_stockfish(
        predictions,
        annotations,
        engine_path=args.stockfish_path,
        depth=args.depth or ann_meta.get("depth", 12),
        nodes=args.nodes,
        time_limit=args.time,
        threads=args.threads,
        hash_mb=args.hash_mb,
        workers=args.workers,
        evaluate_misses=not args.cache_only,
        non_canonical=non_canonical,
    )
    summary["info"] = {
        "eval_dir": str(eval_dir),
        "annotations": str(args.annotations),
        "annotations_meta": ann_meta,
        "cache_only": args.cache_only,
    }
    (out_dir / "sf_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = stockfish_metrics_markdown(summary, title=f"Stockfish Move Quality — {args.name or eval_dir.name}")
    (out_dir / "sf_metrics.md").write_text(md, encoding="utf-8")
    with (out_dir / "sf_details.jsonl").open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
    print(md)
    print(f"Saved Stockfish evaluation to {out_dir}")
    return 0


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_ann = sub.add_parser("annotate", help="Run Stockfish once on stratified test positions")
    p_ann.add_argument("--data", default=DEFAULT_H5)
    p_ann.add_argument("--meta", default=DEFAULT_META)
    p_ann.add_argument("--out", default=DEFAULT_ANNOTATIONS)
    p_ann.add_argument("--per-phase", type=int, default=1000, help="Positions per phase (total = 3x)")
    p_ann.add_argument("--seed", type=int, default=0)
    p_ann.add_argument("--stockfish-path", default=None)
    p_ann.add_argument("--depth", type=int, default=12)
    p_ann.add_argument("--nodes", type=int, default=None)
    p_ann.add_argument("--time", type=float, default=None)
    p_ann.add_argument("--multipv", type=int, default=5)
    p_ann.add_argument("--workers", type=int, default=1, help="Parallel Stockfish engine processes (use with --threads 1)")
    p_ann.add_argument("--threads", type=int, default=1)
    p_ann.add_argument("--hash-mb", type=int, default=64)
    p_ann.add_argument("--overwrite", action="store_true")

    p_sc = sub.add_parser("score", help="Score a model's predictions.parquet using cached annotations")
    p_sc.add_argument("--eval-dir", required=True, help="Directory containing predictions.parquet")
    p_sc.add_argument("--annotations", default=DEFAULT_ANNOTATIONS)
    p_sc.add_argument("--name", default=None, help="Display name for report")
    p_sc.add_argument("--out-dir", default=None, help="Output folder (default: --eval-dir)")
    p_sc.add_argument("--cache-only", action="store_true",
                      help="Do not invoke Stockfish for cache misses (0 engine calls)")
    p_sc.add_argument("--stockfish-path", default=None)
    p_sc.add_argument("--depth", type=int, default=None)
    p_sc.add_argument("--nodes", type=int, default=None)
    p_sc.add_argument("--time", type=float, default=None)
    p_sc.add_argument("--workers", type=int, default=1, help="Parallel Stockfish engine processes for cache misses")
    p_sc.add_argument("--threads", type=int, default=1)
    p_sc.add_argument("--hash-mb", type=int, default=64)

    args = parser.parse_args(argv)
    if args.command == "annotate":
        return cmd_annotate(args)
    return cmd_score(args)


if __name__ == "__main__":
    raise SystemExit(main())
