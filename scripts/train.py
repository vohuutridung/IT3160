"""Training script for Supervised Chess Policy ResNet (configurable for ablations).

Supports:
- ResNet-BxC backbone (--num-blocks, --channels, --policy-head linear|mlp)
- Auto-detected input channels from HDF5 (17 canonical, 18 non-canonical) or 12 (--piece-only)
- Legal move masking in loss (default) or unmasked training (--no-train-mask)
- Fast block-shuffled HDF5 batch loading (default)
- AdamW + CosineAnnealingLR + AMP + gradient accumulation + clip 1.0
- Deterministic seeding (--seed) and exact resume (including best_val_loss & scaler)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torch.optim import AdamW  # noqa: E402
from torch.optim.lr_scheduler import CosineAnnealingLR  # noqa: E402
from tqdm import tqdm  # noqa: E402

from IT3160.models.dataset import create_dataloader  # noqa: E402
from IT3160.models.metrics import MetricTracker, PHASE_NAMES  # noqa: E402
from IT3160.models.resnet import ChessPolicyResNet  # noqa: E402

DEFAULT_TRAIN = str(REPO_ROOT / "data" / "tensors" / "official-v1" / "train.h5")
DEFAULT_VAL = str(REPO_ROOT / "data" / "tensors" / "official-v1" / "validation.h5")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Train Chess Policy ResNet")
    parser.add_argument("--train-path", type=str, default=DEFAULT_TRAIN,
                        help="Path to training HDF5 file")
    parser.add_argument("--val-path", type=str, default=DEFAULT_VAL,
                        help="Path to validation HDF5 file")
    parser.add_argument("--num-blocks", type=int, default=16,
                        help="Number of residual blocks (default: 16)")
    parser.add_argument("--channels", type=int, default=256,
                        help="Channels per residual block (default: 256)")
    parser.add_argument("--policy-head", choices=("linear", "mlp"), default="linear",
                        help="Policy head type: linear (1x1 conv) or mlp (1x1->BN->ReLU->1x1)")
    parser.add_argument("--piece-only", action="store_true",
                        help="Train using only the 12 piece planes (drop castling & en-passant)")
    parser.add_argument("--no-train-mask", action="store_true",
                        help="Compute training CE loss on unmasked 4672 logits (val remains masked)")
    parser.add_argument("--epochs", type=int, default=8,
                        help="Total number of epochs (default: 8)")
    parser.add_argument("--batch-size", type=int, default=256,
                        help="Microbatch size per forward pass (default: 256)")
    parser.add_argument("--grad-accum-steps", type=int, default=2,
                        help="Gradient accumulation steps (256 * 2 = 512 effective batch)")
    parser.add_argument("--lr", type=float, default=3e-4,
                        help="Initial learning rate for AdamW (default: 3e-4)")
    parser.add_argument("--weight-decay", type=float, default=1e-4,
                        help="Weight decay for AdamW (default: 1e-4)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints",
                        help="Directory to save model checkpoints")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume training from")
    parser.add_argument("--limit-train", type=int, default=None,
                        help="Optional limit on training samples (data scaling / smoke tests)")
    parser.add_argument("--limit-val", type=int, default=None,
                        help="Optional limit on validation samples (smoke tests)")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="DataLoader worker count (default: 0)")
    parser.add_argument("--no-block-shuffle", action="store_true",
                        help="Disable chunk-aligned block shuffle and use per-row random shuffle")
    parser.add_argument("--device", type=str, default=None,
                        help="Device to train on ('cuda', 'cpu', or auto-detect)")
    parser.add_argument("--no-amp", action="store_true",
                        help="Disable automatic mixed precision")
    return parser.parse_args(argv)


def train_one_epoch(
    model: ChessPolicyResNet,
    dataloader,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    grad_accum_steps: int,
    use_amp: bool,
    epoch: int,
    *,
    mask_in_train_loss: bool = True,
) -> dict:
    model.train()
    tracker = MetricTracker()
    optimizer.zero_grad(set_to_none=True)

    num_batches = len(dataloader)
    progress_bar = tqdm(dataloader, desc=f"Epoch {epoch} [Train]", leave=False)

    for step, (x, y, legal_mask, phase) in enumerate(progress_bar):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        legal_mask = legal_mask.to(device, non_blocking=True)

        window_start = (step // grad_accum_steps) * grad_accum_steps
        window_size = min(grad_accum_steps, num_batches - window_start)
        train_mask = legal_mask if mask_in_train_loss else None

        if use_amp and device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = model(x, legal_mask=train_mask)
                raw_loss = F.cross_entropy(logits, y)
                loss = raw_loss / window_size
            assert scaler is not None
            scaler.scale(loss).backward()
        else:
            logits = model(x, legal_mask=train_mask)
            raw_loss = F.cross_entropy(logits, y)
            loss = raw_loss / window_size
            loss.backward()

        unscaled_loss = float(raw_loss.item())
        tracker.update(logits, y, phase, unscaled_loss)

        if (step + 1) % grad_accum_steps == 0 or (step + 1) == num_batches:
            if use_amp and scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        if step % 20 == 0:
            progress_bar.set_postfix({
                "loss": f"{unscaled_loss:.4f}",
                "top1": f"{tracker.top1_correct / max(1, tracker.total_samples) * 100:.1f}%",
            })

    return tracker.compute()


@torch.no_grad()
def evaluate(
    model: ChessPolicyResNet,
    dataloader,
    device: torch.device,
    desc: str = "Validation",
) -> dict:
    model.eval()
    tracker = MetricTracker()

    progress_bar = tqdm(dataloader, desc=desc, leave=False)
    for x, y, legal_mask, phase in progress_bar:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        legal_mask = legal_mask.to(device, non_blocking=True)

        logits = model(x, legal_mask=legal_mask)
        loss = float(F.cross_entropy(logits, y).item())
        tracker.update(logits, y, phase, loss)

    return tracker.compute()


def print_metrics_summary(title: str, metrics: dict) -> None:
    print(f"\n--- {title} ---")
    print(f"  Samples: {metrics.get('samples', 0):,}")
    print(f"  Loss (NLL): {metrics['loss']:.4f}")
    print(f"  Top-1 Acc: {metrics['top1']:.2f}%")
    print(f"  Top-3 Acc: {metrics['top3']:.2f}%")
    print(f"  Top-5 Acc: {metrics['top5']:.2f}%")
    print("  Breakdown by phase:")
    for _p, name in PHASE_NAMES.items():
        prefix = name.lower()
        if metrics.get(f"{prefix}_samples", 0) > 0:
            ploss = metrics.get(f"{prefix}_loss", 0.0)
            print(f"    - {name:10s} (N={metrics[f'{prefix}_samples']:,}): "
                  f"NLL: {ploss:.4f} | "
                  f"Top-1: {metrics[f'{prefix}_top1']:.2f}% | "
                  f"Top-3: {metrics[f'{prefix}_top3']:.2f}% | "
                  f"Top-5: {metrics[f'{prefix}_top5']:.2f}%")


def main(argv=None) -> int:
    args = parse_args(argv)
    set_seed(args.seed)

    print("=" * 60)
    print(f"IT3160 Chess Policy Training (ResNet-{args.num_blocks}x{args.channels}, head={args.policy_head})")
    print("=" * 60)

    device = torch.device(args.device) if args.device else torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Using device: {device} | seed: {args.seed}")
    if device.type == "cuda":
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")

    use_amp = (device.type == "cuda") and (not args.no_amp)
    print(f"Automatic Mixed Precision (AMP): {use_amp}")
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    block_shuffle = not args.no_block_shuffle
    print(f"\nLoading training data: {args.train_path} (block_shuffle={block_shuffle}, piece_only={args.piece_only})")
    train_loader = create_dataloader(
        args.train_path,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        limit=args.limit_train,
        block_shuffle=block_shuffle,
        piece_only=args.piece_only,
        seed=args.seed,
    )
    print(f"Loading validation data: {args.val_path}")
    val_loader = create_dataloader(
        args.val_path,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        limit=args.limit_val,
        block_shuffle=True,
        piece_only=args.piece_only,
        seed=args.seed,
    )

    in_channels = train_loader.dataset.in_channels
    if val_loader.dataset.in_channels != in_channels:
        raise ValueError(
            f"Channel mismatch: train has {in_channels} channels, val has {val_loader.dataset.in_channels}"
        )

    print(f"Train samples: {len(train_loader.dataset):,} | Batches: {len(train_loader)} | in_channels={in_channels}")
    print(f"Val samples:   {len(val_loader.dataset):,} | Batches: {len(val_loader)}")

    model = ChessPolicyResNet(
        in_channels=in_channels,
        num_blocks=args.num_blocks,
        channels=args.channels,
        policy_head=args.policy_head,
    )
    model.to(device)
    total_params = model.count_parameters()
    print(f"Total model parameters: {total_params:,} (~{total_params * 4 / 1e6:.1f} MB in FP32)")

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.01)

    start_epoch = 1
    best_val_loss = float("inf")
    history = []

    checkpoint_dir = Path(args.checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        if "scheduler_state_dict" in checkpoint:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        if scaler is not None and checkpoint.get("scaler_state_dict") is not None:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        history = checkpoint.get("history", [])

    effective_batch = args.batch_size * args.grad_accum_steps
    print(f"\nEffective Batch Size: {effective_batch} (microbatch={args.batch_size}, accum={args.grad_accum_steps})")
    print(f"Learning rate: {args.lr} | Weight decay: {args.weight_decay} | train_mask={not args.no_train_mask}")

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.time()
        current_lr = optimizer.param_groups[0]["lr"]
        print(f"\n>>> Epoch {epoch}/{args.epochs} (lr={current_lr:.2e}) <<<")

        train_metrics = train_one_epoch(
            model=model,
            dataloader=train_loader,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            grad_accum_steps=args.grad_accum_steps,
            use_amp=use_amp,
            epoch=epoch,
            mask_in_train_loss=not args.no_train_mask,
        )

        val_metrics = evaluate(model=model, dataloader=val_loader, device=device)
        scheduler.step()
        elapsed = time.time() - t0

        print_metrics_summary(f"Epoch {epoch} Training Results ({elapsed:.1f}s)", train_metrics)
        print_metrics_summary(f"Epoch {epoch} Validation Results", val_metrics)

        epoch_record = {
            "epoch": epoch,
            "lr": current_lr,
            "train": train_metrics,
            "val": val_metrics,
            "elapsed_seconds": elapsed,
        }
        history.append(epoch_record)

        is_best = val_metrics["loss"] < best_val_loss
        if is_best:
            best_val_loss = val_metrics["loss"]

        checkpoint_data = {
            "epoch": epoch,
            "model_config": model.get_config(),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "best_val_loss": best_val_loss,
            "history": history,
            "config": vars(args),
        }
        torch.save(checkpoint_data, checkpoint_dir / "last_checkpoint.pt")

        if is_best:
            torch.save(checkpoint_data, checkpoint_dir / "best_model.pt")
            print(f"[*] New best validation loss: {best_val_loss:.4f} (Saved to best_model.pt)")

        with open(checkpoint_dir / "history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

    print("\n" + "=" * 60)
    print(f"Training completed! Best Validation Loss: {best_val_loss:.4f}")
    print(f"Checkpoints and history saved to: {checkpoint_dir.resolve()}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
