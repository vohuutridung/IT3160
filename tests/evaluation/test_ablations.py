"""Unit tests for zero-retrain ablations (occlusion, calibration, decoding, side_to_move slice)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest
import torch

from IT3160.evaluation.calibration import (
    fit_temperature_scaling, run_channel_occlusion, scaled_predict_fn,
)
from IT3160.evaluation.inference import model_predict_fn, run_inference
from IT3160.evaluation.meta import build_meta, save_meta
from IT3160.evaluation.metrics import summarize_by_phase
from IT3160.evaluation.slices import all_slices
from IT3160.models.resnet import ChessPolicyResNet

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"


def test_side_to_move_and_unmasked_illegal_in_slices(exported_split):
    h5_path, processed_dir, _records = exported_split
    meta_table = build_meta(h5_path, processed_dir=processed_dir)
    meta = {name: meta_table.column(name).to_numpy() for name in meta_table.column_names}

    torch.manual_seed(0)
    model = ChessPolicyResNet(num_blocks=1, channels=8).eval()
    preds = run_inference(model_predict_fn(model, torch.device("cpu")), h5_path, progress=False)
    slices = all_slices(preds, meta)

    assert "side_to_move" in slices
    assert set(slices["side_to_move"].keys()) == {"white", "black"}
    total = sum(v["samples"] for v in slices["side_to_move"].values())
    assert total == len(preds)
    for group in slices["side_to_move"].values():
        assert "unmasked_illegal_top1" in group


def test_channel_occlusion_and_temperature_scaling(exported_split):
    h5_path, _processed_dir, _records = exported_split
    torch.manual_seed(0)
    model = ChessPolicyResNet(num_blocks=1, channels=8).eval()

    occ = run_channel_occlusion(model, h5_path, device="cpu", progress=False)
    assert set(occ.keys()) == {"full", "no_castling", "no_en_passant", "no_aux_planes"}
    assert occ["full"]["delta_vs_full"]["overall"]["delta_nll"] == pytest.approx(0.0)

    fit = fit_temperature_scaling(model, h5_path, device="cpu", num_grid=21, progress=False)
    t_star = fit["best_temperature"]
    assert 0.2 <= t_star <= 3.1
    assert fit["val_nll_at_best_grid"] <= fit["val_nll_at_1"] + 1e-6

    raw = summarize_by_phase(run_inference(model_predict_fn(model, torch.device("cpu")), h5_path, progress=False))
    scaled = summarize_by_phase(
        run_inference(scaled_predict_fn(model, torch.device("cpu"), t_star), h5_path, progress=False)
    )
    # Scaling logits by a positive scalar never changes Top-1 rank, and improves or matches NLL on same data
    assert scaled["overall"]["top1"] == pytest.approx(raw["overall"]["top1"])
    assert scaled["overall"]["nll"] <= raw["overall"]["nll"] + 1e-4


def test_run_eval_ablations_script(tmp_path, exported_split, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    sys.modules.pop("run_eval_ablations", None)
    import run_eval_ablations

    h5_path, processed_dir, _records = exported_split
    meta_path = tmp_path / "test_meta.parquet"
    save_meta(build_meta(h5_path, processed_dir=processed_dir), meta_path)

    torch.manual_seed(0)
    ckpt = tmp_path / "tiny.pt"
    torch.save({"model_state_dict": ChessPolicyResNet(num_blocks=1, channels=8).state_dict()}, ckpt)
    out = tmp_path / "ablations"

    rc = run_eval_ablations.main([
        "--checkpoint", str(ckpt), "--name", "Tiny",
        "--val-data", str(h5_path), "--test-data", str(h5_path),
        "--meta", str(meta_path),
        "--openings", "2", "--max-plies", "20", "--device", "cpu",
        "--out", str(out),
    ])
    assert rc == 0
    summary = json.loads((out / "ablations_summary.json").read_text(encoding="utf-8"))
    assert "occlusion" in summary and "calibration" in summary and "decoding" in summary
    assert len(summary["decoding"]["variants"]) == 5
    assert (out / "ablations_summary.md").is_file()
