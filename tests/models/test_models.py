"""Unit tests for models, dataset loader, metrics, and training loop."""

from pathlib import Path
import sys

import h5py
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from IT3160.evaluation.checkpoint import load_policy_model
from IT3160.models.dataset import BlockShuffleBatchSampler, ChessTensorDataset, create_dataloader
from IT3160.models.metrics import MetricTracker
from IT3160.models.resnet import ChessPolicyResNet

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data" / "tensors" / "official-v1"
SCRIPTS = REPO_ROOT / "scripts"


def test_resnet_forward():
    model = ChessPolicyResNet(in_channels=17, num_blocks=2, channels=32)
    batch_size = 4
    x = torch.randn(batch_size, 17, 8, 8)
    legal_mask = torch.ones(batch_size, 4672, dtype=torch.bool)
    legal_mask[:, 100:] = False  # Only 0..99 legal

    logits = model(x, legal_mask=legal_mask)
    assert logits.shape == (batch_size, 4672)
    assert (logits[:, 100:] <= -1e8).all()


def test_resnet_mlp_head_and_channel_variants(tmp_path):
    for in_ch, head in [(12, "linear"), (17, "mlp"), (18, "linear")]:
        model = ChessPolicyResNet(in_channels=in_ch, num_blocks=2, channels=16, policy_head=head)
        x = torch.randn(2, in_ch, 8, 8)
        out = model(x)
        assert out.shape == (2, 4672)
        ckpt = tmp_path / f"m_{in_ch}_{head}.pt"
        torch.save({"model_state_dict": model.state_dict()}, ckpt)
        loaded, info = load_policy_model(ckpt, "cpu")
        assert info["model_config"]["in_channels"] == in_ch
        assert loaded.policy_head == head


def test_metrics_tracker_exact_per_phase_loss():
    tracker = MetricTracker()
    logits = torch.zeros(2, 4672)
    logits[0, 10] = 6.0  # confident correct -> low NLL
    logits[1, 20] = 5.0
    logits[1, 21] = 2.0  # rank 2 -> higher NLL than sample 0

    targets = torch.tensor([10, 21], dtype=torch.long)
    phases = torch.tensor([0, 1], dtype=torch.long)

    expected = F.cross_entropy(logits, targets, reduction="none")
    tracker.update(logits, targets, phases)
    res = tracker.compute()

    assert res["samples"] == 2
    assert res["top1"] == 50.0
    assert res["top3"] == 100.0
    assert res["opening_top1"] == 100.0
    assert res["middlegame_top1"] == 0.0
    assert res["opening_loss"] == pytest.approx(float(expected[0].item()), rel=1e-5)
    assert res["middlegame_loss"] == pytest.approx(float(expected[1].item()), rel=1e-5)
    assert res["opening_loss"] < res["middlegame_loss"]


def test_block_shuffle_and_piece_only_dataset(tmp_path):
    h5_path = tmp_path / "toy.h5"
    n = 20
    rng = np.random.default_rng(0)
    x = rng.integers(0, 2, size=(n, 17, 8, 8), dtype=np.uint8)
    y = rng.integers(0, 10, size=(n,), dtype=np.int64)
    mask = np.zeros((n, 4672), dtype=bool)
    mask[:, :10] = True
    phase = np.array([i % 3 for i in range(n)], dtype=np.uint8)
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("x", data=x)
        f.create_dataset("y", data=y)
        f.create_dataset("legal_mask", data=mask)
        f.create_dataset("phase", data=phase)

    sampler = BlockShuffleBatchSampler(n, batch_size=6, shuffle=True, seed=0)
    seen = [idx for batch in sampler for idx in batch]
    assert sorted(seen) == list(range(n))

    loader = create_dataloader(h5_path, batch_size=6, shuffle=True, block_shuffle=True, piece_only=True)
    bx, by, bmask, bphase = next(iter(loader))
    assert bx.shape[1:] == (12, 8, 8)
    assert bmask.shape[1] == 4672
    assert len(by) == len(bphase)


def test_train_script_smoke_and_resume_best_val_loss(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    sys.modules.pop("train", None)
    import train

    h5_path = tmp_path / "tiny.h5"
    n = 16
    rng = np.random.default_rng(1)
    x = rng.integers(0, 2, size=(n, 17, 8, 8), dtype=np.uint8)
    y = rng.integers(0, 8, size=(n,), dtype=np.int64)
    mask = np.zeros((n, 4672), dtype=bool)
    mask[:, :8] = True
    phase = np.array([i % 3 for i in range(n)], dtype=np.uint8)
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("x", data=x)
        f.create_dataset("y", data=y)
        f.create_dataset("legal_mask", data=mask)
        f.create_dataset("phase", data=phase)

    ckpt_dir = tmp_path / "run"
    rc = train.main([
        "--train-path", str(h5_path), "--val-path", str(h5_path),
        "--num-blocks", "1", "--channels", "8", "--policy-head", "mlp",
        "--epochs", "1", "--batch-size", "8", "--grad-accum-steps", "1",
        "--seed", "7", "--device", "cpu", "--checkpoint-dir", str(ckpt_dir),
    ])
    assert rc == 0
    last = torch.load(ckpt_dir / "last_checkpoint.pt", map_location="cpu", weights_only=False)
    best = torch.load(ckpt_dir / "best_model.pt", map_location="cpu", weights_only=False)
    # Regression check: last_checkpoint must record updated best_val_loss (not inf)
    assert last["best_val_loss"] == best["best_val_loss"]
    assert np.isfinite(last["best_val_loss"])
    assert last["model_config"] == {
        "in_channels": 17, "num_blocks": 1, "channels": 8, "policy_planes": 73, "policy_head": "mlp",
    }

    # Resume for epoch 2
    rc2 = train.main([
        "--train-path", str(h5_path), "--val-path", str(h5_path),
        "--num-blocks", "1", "--channels", "8", "--policy-head", "mlp",
        "--epochs", "2", "--batch-size", "8", "--grad-accum-steps", "1",
        "--seed", "7", "--device", "cpu", "--checkpoint-dir", str(ckpt_dir),
        "--resume", str(ckpt_dir / "last_checkpoint.pt"),
    ])
    assert rc2 == 0


def test_dataset_loader():
    val_path = DATA_DIR / "validation.h5"
    if not val_path.is_file():
        pytest.skip("validation.h5 not found locally")

    ds = ChessTensorDataset(val_path, limit=5)
    assert len(ds) == 5
    x, y, mask, phase = ds[0]

    assert x.shape == (17, 8, 8)
    assert x.dtype == torch.float32
    assert y.ndim == 0
    assert mask.shape == (4672,)
    assert mask.dtype == torch.bool
    assert mask[y]  # target must be a legal move!
    assert phase.item() in (0, 1, 2)
