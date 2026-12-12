"""Orchestrate training, evaluation, Stockfish scoring, and comparison across the experiment matrix.

Reads experiment definitions from ``configs/experiments.yaml`` and runs:
  1) ``scripts/train.py`` -> ``runs/<exp_id>/best_model.pt``
  2) ``scripts/evaluate_full.py`` -> ``runs/<exp_id>/eval/best_model__test/``
  3) (Optional) ``scripts/eval_stockfish.py score``
  4) (Optional) ``scripts/run_eval_ablations.py``
  5) (Optional) ``scripts/run_elo_ladder.py``
  6) ``scripts/compare.py`` across all evaluated experiments in the batch

Note: step 1 passes ablation flags (``--num-blocks``, ``--channels``, ``--policy-head``,
``--piece-only``, ``--no-train-mask``, ``--seed``, ...) that the ``scripts/train.py`` on
``main`` does not accept yet; training via this runner needs those flags added to
``train.py`` (see branch ``feature/eval/huan``). ``--skip-train`` with existing
checkpoints works as is.

Examples:
  python scripts/run_experiment_matrix.py --list
  python scripts/run_experiment_matrix.py --group capacity --dry-run
  python scripts/run_experiment_matrix.py --only e1_balanced_16x256 e2_natural_16x256 --with-stockfish
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shlex
import subprocess
import sys

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = str(REPO_ROOT / "configs" / "experiments.yaml")


def load_matrix(config_path: str | Path) -> tuple[dict, dict[str, dict]]:
    raw = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    defaults = raw.get("defaults") or {}
    experiments = raw.get("experiments") or {}
    return defaults, experiments


def resolve_exp(defaults: dict, spec: dict) -> dict:
    merged = {**defaults, **spec}
    return merged


def build_train_cmd(exp_id: str, cfg: dict, args) -> list[str]:
    ckpt_dir = Path(args.runs_dir) / exp_id
    cmd = [
        sys.executable, str(REPO_ROOT / "scripts" / "train.py"),
        "--train-path", str(REPO_ROOT / cfg["train_path"]),
        "--val-path", str(REPO_ROOT / cfg["val_path"]),
        "--num-blocks", str(cfg.get("num_blocks", 16)),
        "--channels", str(cfg.get("channels", 256)),
        "--policy-head", str(cfg.get("policy_head", "linear")),
        "--epochs", str(args.override_epochs or cfg.get("epochs", 8)),
        "--batch-size", str(args.override_batch_size or cfg.get("batch_size", 128)),
        "--grad-accum-steps", str(cfg.get("grad_accum_steps", 4)),
        "--lr", str(cfg.get("lr", 3e-4)),
        "--weight-decay", str(cfg.get("weight_decay", 1e-4)),
        "--seed", str(cfg.get("seed", 42)),
        "--num-workers", str(cfg.get("num_workers", 0)),
        "--checkpoint-dir", str(ckpt_dir),
    ]
    limit_train = args.override_limit_train if args.override_limit_train is not None else cfg.get("limit_train")
    if limit_train is not None:
        cmd += ["--limit-train", str(limit_train)]
    if args.override_limit_val is not None:
        cmd += ["--limit-val", str(args.override_limit_val)]
    if cfg.get("piece_only"):
        cmd.append("--piece-only")
    if cfg.get("no_train_mask"):
        cmd.append("--no-train-mask")
    if args.device:
        cmd += ["--device", args.device]
    return cmd


def build_eval_cmd(exp_id: str, cfg: dict, args) -> list[str]:
    ckpt = Path(args.runs_dir) / exp_id / "best_model.pt"
    cmd = [
        sys.executable, str(REPO_ROOT / "scripts" / "evaluate_full.py"),
        "--checkpoint", str(ckpt),
        "--data", str(REPO_ROOT / cfg["test_path"]),
        "--meta", str(REPO_ROOT / cfg["test_meta"]),
        "--overwrite",
    ]
    if args.eval_limit is not None:
        cmd += ["--limit", str(args.eval_limit)]
    if args.device:
        cmd += ["--device", args.device]
    return cmd


def run_step(cmd: list[str], dry_run: bool) -> None:
    printable = " ".join(shlex.quote(c) for c in cmd)
    print(f"$ {printable}")
    if not dry_run:
        subprocess.run(cmd, check=True)


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--list", action="store_true", help="List all configured experiments and exit")
    parser.add_argument("--only", nargs="+", default=None, help="Run specific experiment IDs")
    parser.add_argument("--group", choices=("core", "capacity", "scaling", "ablations"), default=None,
                        help="Run all experiments belonging to a group")
    parser.add_argument("--runs-dir", default=str(REPO_ROOT / "runs"))
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing")
    parser.add_argument("--skip-train", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--with-stockfish", action="store_true",
                        help="Run eval_stockfish.py score after evaluation")
    parser.add_argument("--sf-annotations",
                        default=str(REPO_ROOT / "data/tensors/official-v1/test_sf_annotations.parquet"))
    parser.add_argument("--with-eval-ablations", action="store_true",
                        help="Run run_eval_ablations.py after evaluation")
    parser.add_argument("--with-ladder", action="store_true",
                        help="Run run_elo_ladder.py after evaluation")
    parser.add_argument("--stockfish-path", default=None)
    parser.add_argument("--override-epochs", type=int, default=None)
    parser.add_argument("--override-batch-size", type=int, default=None)
    parser.add_argument("--override-limit-train", type=int, default=None)
    parser.add_argument("--override-limit-val", type=int, default=None)
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    defaults, experiments = load_matrix(args.config)
    if args.list:
        print(f"{'ID':26s} {'Group':10s} {'Arch':12s} {'Description'}")
        print("-" * 96)
        for exp_id, spec in experiments.items():
            cfg = resolve_exp(defaults, spec)
            arch = f"{cfg.get('num_blocks', 16)}x{cfg.get('channels', 256)}"
            print(f"{exp_id:26s} {cfg.get('group', '-'):10s} {arch:12s} {cfg.get('description', '')}")
        return 0

    selected_ids = list(experiments.keys())
    if args.only:
        unknown = [i for i in args.only if i not in experiments]
        if unknown:
            parser.error(f"Unknown experiment IDs: {unknown}")
        selected_ids = list(args.only)
    elif args.group:
        selected_ids = [i for i, s in experiments.items() if s.get("group") == args.group]

    evaluated_dirs: list[tuple[str, Path]] = []
    for exp_id in selected_ids:
        cfg = resolve_exp(defaults, experiments[exp_id])
        print(f"\n==================== {exp_id} ====================")
        print(cfg.get("description", ""))
        ckpt = Path(args.runs_dir) / exp_id / "best_model.pt"
        test_stem = Path(cfg["test_path"]).stem
        eval_name = f"best_model__{test_stem}" + (f"__limit{args.eval_limit}" if args.eval_limit else "")
        eval_dir = Path(args.runs_dir) / exp_id / "eval" / eval_name

        if not args.skip_train:
            run_step(build_train_cmd(exp_id, cfg, args), args.dry_run)
        if not args.skip_eval:
            run_step(build_eval_cmd(exp_id, cfg, args), args.dry_run)
            evaluated_dirs.append((exp_id, eval_dir))
        if args.with_stockfish:
            cmd = [
                sys.executable, str(REPO_ROOT / "scripts" / "eval_stockfish.py"),
                "score", "--eval-dir", str(eval_dir), "--name", exp_id,
                "--annotations", args.sf_annotations,
            ]
            if args.stockfish_path:
                cmd += ["--stockfish-path", args.stockfish_path]
            run_step(cmd, args.dry_run)
        if args.with_eval_ablations:
            cmd = [
                sys.executable, str(REPO_ROOT / "scripts" / "run_eval_ablations.py"),
                "--checkpoint", str(ckpt), "--name", exp_id,
                "--val-data", str(REPO_ROOT / cfg["val_path"]),
                "--test-data", str(REPO_ROOT / cfg["test_path"]),
                "--meta", str(REPO_ROOT / cfg["test_meta"]),
            ]
            if args.eval_limit is not None:
                cmd += ["--limit", str(args.eval_limit)]
            if args.device:
                cmd += ["--device", args.device]
            run_step(cmd, args.dry_run)
        if args.with_ladder:
            cmd = [
                sys.executable, str(REPO_ROOT / "scripts" / "run_elo_ladder.py"),
                "--checkpoint", str(ckpt), "--name", exp_id,
            ]
            if args.stockfish_path:
                cmd += ["--stockfish-path", args.stockfish_path]
            if args.device:
                cmd += ["--device", args.device]
            run_step(cmd, args.dry_run)

    # Compare all compatible canonical runs evaluated in this batch
    canonical_evals = [
        (eid, ed) for eid, ed in evaluated_dirs
        if "non-canonical" not in resolve_exp(defaults, experiments[eid])["test_path"]
    ]
    if len(canonical_evals) >= 2:
        cmd = [
            sys.executable, str(REPO_ROOT / "scripts" / "compare.py"),
            "--runs", *[str(d) for _, d in canonical_evals],
            "--names", *[eid for eid, _ in canonical_evals],
            "--meta", str(REPO_ROOT / defaults["test_meta"]),
            "--out", str(REPO_ROOT / "results" / "compare_matrix"),
        ]
        print("\n==================== Compare Matrix ====================")
        run_step(cmd, args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
