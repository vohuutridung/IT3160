"""Build ablation HDF5 datasets for Proposal §4.4 experiments.

Subcommands:
  non-canonical : Export row-aligned 18-channel non-canonical HDF5 from a *_meta.parquet
  natural-h5    : Fast natural-phase training split resampled from official-v1/train.h5
  natural-pgn   : Full 1.35M natural-phase training split from raw Lichess PGN/ZIP files,
                  excluding all official-v1 validation/test position hashes

Examples:
  python scripts/data/export_ablation_datasets.py natural-h5 \
      --train-h5 data/tensors/official-v1/train.h5 \
      --out data/tensors/natural-v1/train.h5 --phase-ratios 0.27 0.55 0.18
  python scripts/data/export_ablation_datasets.py non-canonical \
      --meta data/tensors/official-v1/test_meta.parquet \
      --out data/tensors/non-canonical-v1/test.h5 --split test
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

import chess  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

from IT3160.data.ablations import (  # noqa: E402
    build_natural_from_pgns, export_natural_resampled_h5, export_non_canonical_h5,
)
from IT3160.data.deduplication import position_hash  # noqa: E402


def _load_forbidden_hashes(meta_paths: list[str]) -> set[str]:
    hashes: set[str] = set()
    for p in meta_paths:
        fens = pq.read_table(p, columns=["fen"]).column("fen").to_numpy()
        for fen in fens:
            hashes.add(position_hash(chess.Board(str(fen))))
    return hashes


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_nc = sub.add_parser("non-canonical", help="Export 18-channel non-canonical HDF5 from meta parquet")
    p_nc.add_argument("--meta", required=True, help="Row metadata parquet (from scripts/export_meta.py)")
    p_nc.add_argument("--out", required=True, help="Output HDF5 path")
    p_nc.add_argument("--split", default="test", choices=("train", "validation", "test"))
    p_nc.add_argument("--limit", type=int, default=None)
    p_nc.add_argument("--batch-size", type=int, default=2048)

    p_nh = sub.add_parser("natural-h5", help="Resample natural phase ratios from official-v1 train.h5")
    p_nh.add_argument("--train-h5", default=str(REPO_ROOT / "data/tensors/official-v1/train.h5"))
    p_nh.add_argument("--out", default=str(REPO_ROOT / "data/tensors/natural-v1/train.h5"))
    p_nh.add_argument("--phase-ratios", nargs=3, type=float, default=[0.27, 0.55, 0.18],
                      help="Opening Middlegame Endgame ratios (default: 0.27 0.55 0.18)")
    p_nh.add_argument("--total-rows", type=int, default=None)
    p_nh.add_argument("--seed", type=int, default=42)

    p_np = sub.add_parser("natural-pgn", help="Build full natural-phase train.h5 from raw PGN/ZIP files")
    p_np.add_argument("--pgns", nargs="+", required=True, help="Raw .pgn or .zip files")
    p_np.add_argument("--months", nargs="+", required=True, help="Matching YYYY-MM source months")
    p_np.add_argument("--exclude-meta", nargs="*", default=[],
                      help="Val/test *_meta.parquet files whose position hashes must be excluded")
    p_np.add_argument("--out", default=str(REPO_ROOT / "data/tensors/natural-v1/train.h5"))
    p_np.add_argument("--target-rows", type=int, default=1_350_000)
    p_np.add_argument("--max-samples-per-game", type=int, default=3)
    p_np.add_argument("--seed", type=int, default=42)

    args = parser.parse_args(argv)
    if args.command == "non-canonical":
        info = export_non_canonical_h5(
            args.meta, args.out, split_name=args.split, limit=args.limit, batch_size=args.batch_size,
        )
    elif args.command == "natural-h5":
        info = export_natural_resampled_h5(
            args.train_h5, args.out, phase_ratios=args.phase_ratios,
            total_rows=args.total_rows, seed=args.seed,
        )
    else:
        if len(args.pgns) != len(args.months):
            parser.error("--months must have the same length as --pgns")
        forbidden = _load_forbidden_hashes(args.exclude_meta) if args.exclude_meta else set()
        sources = [(Path(p), m) for p, m in zip(args.pgns, args.months)]
        info = build_natural_from_pgns(
            sources, args.out, exclude_position_hashes=forbidden,
            target_rows=args.target_rows, seed=args.seed,
            max_samples_per_game=args.max_samples_per_game,
        )

    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
