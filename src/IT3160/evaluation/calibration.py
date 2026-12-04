"""Zero-retraining evaluation ablations: post-hoc temperature scaling & input channel occlusion."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .inference import (
    Predictions, h5_length, iter_h5_batches, model_predict_fn, run_inference,
)
from .metrics import GROUPS, summarize_by_phase

CHANNEL_OCCLUSION_GROUPS: dict[str, tuple[int, ...]] = {
    "full": (),
    "no_castling": (12, 13, 14, 15),
    "no_en_passant": (16,),
    "no_aux_planes": (12, 13, 14, 15, 16),
}


def scaled_predict_fn(
    model: torch.nn.Module,
    device: torch.device,
    temperature: float,
    *,
    use_amp: bool = False,
):
    """Wrap a policy model with post-hoc logit temperature scaling (logits / T)."""
    if temperature <= 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    base = model_predict_fn(model, device, use_amp=use_amp)
    inv_t = 1.0 / float(temperature)

    def predict(x: torch.Tensor, legal_mask: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        return base(x, legal_mask, phase) * inv_t

    return predict


@torch.no_grad()
def fit_temperature_scaling(
    model: torch.nn.Module,
    val_h5: str | Path,
    *,
    device: torch.device | str = "cpu",
    batch_size: int = 1024,
    limit: int | None = None,
    use_amp: bool = False,
    t_min: float = 0.25,
    t_max: float = 3.0,
    num_grid: int = 56,
    progress: bool = True,
) -> dict[str, Any]:
    """Find the scalar temperature T minimizing masked NLL on validation in ONE forward pass.

    Evaluates a log-spaced grid of temperatures per batch (vectorized, negligible
    cost compared to the network forward pass), then refines with a quadratic
    interpolation around the best grid point.
    """
    device = torch.device(device)
    base_predict = model_predict_fn(model, device, use_amp=use_amp)
    temps = np.geomspace(t_min, t_max, num_grid, dtype=np.float64)
    inv_temps = torch.tensor(1.0 / temps, device=device, dtype=torch.float32)  # [G]
    nll_sums = np.zeros(num_grid, dtype=np.float64)
    total_samples = 0

    n = h5_length(val_h5, limit)
    batches = iter_h5_batches(val_h5, batch_size=batch_size, limit=limit)
    if progress:
        from tqdm import tqdm
        batches = tqdm(batches, total=-(-n // batch_size), desc="Fit temperature", leave=False)

    for _start, x, y, mask, phase in batches:
        x_t = torch.from_numpy(x).to(device, non_blocking=True).float()
        y_t = torch.from_numpy(y.astype(np.int64)).to(device)
        mask_t = torch.from_numpy(mask).to(device).bool()
        phase_t = torch.from_numpy(phase.astype(np.int64)).to(device)

        logits = base_predict(x_t, mask_t, phase_t)  # [B, A]
        neg_inf = torch.tensor(float("-inf"), device=device, dtype=logits.dtype)
        for g_idx in range(num_grid):
            scaled = torch.where(mask_t, logits * inv_temps[g_idx], neg_inf)
            logp = F.log_softmax(scaled, dim=-1)
            nll_sums[g_idx] += float((-logp.gather(1, y_t.unsqueeze(1)).squeeze(1)).sum().item())
        total_samples += len(y)

    mean_nlls = nll_sums / max(1, total_samples)
    best_idx = int(np.argmin(mean_nlls))
    best_t = float(temps[best_idx])

    # Parabolic refinement in log-T space when interior minimum
    if 0 < best_idx < num_grid - 1:
        x0, x1, x2 = np.log(temps[best_idx - 1 : best_idx + 2])
        y0, y1, y2 = mean_nlls[best_idx - 1 : best_idx + 2]
        denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
        if abs(denom) > 1e-12:
            a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
            b = (x2**2 * (y0 - y1) + x1**2 * (y2 - y0) + x0**2 * (y1 - y2)) / denom
            if a > 0:
                log_t_star = float(np.clip(-b / (2.0 * a), x0, x2))
                best_t = float(np.exp(log_t_star))

    idx_one = int(np.argmin(np.abs(temps - 1.0)))
    return {
        "best_temperature": best_t,
        "val_samples": total_samples,
        "val_nll_at_1": float(mean_nlls[idx_one]),
        "val_nll_at_best_grid": float(mean_nlls[best_idx]),
        "grid_temps": temps.tolist(),
        "grid_nlls": mean_nlls.tolist(),
    }


def run_channel_occlusion(
    model: torch.nn.Module,
    h5_path: str | Path,
    *,
    device: torch.device | str = "cpu",
    batch_size: int = 1024,
    limit: int | None = None,
    use_amp: bool = False,
    groups: dict[str, tuple[int, ...]] | None = None,
    progress: bool = True,
) -> dict[str, dict[str, Any]]:
    """Evaluate a checkpoint with selected input channel groups zeroed out."""
    device = torch.device(device)
    in_channels = getattr(model, "in_channels", 17)
    chosen = groups if groups is not None else CHANNEL_OCCLUSION_GROUPS
    results: dict[str, dict[str, Any]] = {}
    for name, chans in chosen.items():
        if any(c >= in_channels for c in chans):
            continue
        predict = model_predict_fn(model, device, use_amp=use_amp, zero_channels=chans)
        preds: Predictions = run_inference(
            predict, h5_path, device=device, batch_size=batch_size, limit=limit, progress=progress,
        )
        results[name] = {
            "zero_channels": list(chans),
            "summary": summarize_by_phase(preds),
        }
    # Compute deltas relative to "full" if present
    if "full" in results:
        base = results["full"]["summary"]
        for name, entry in results.items():
            deltas = {}
            for group in GROUPS:
                cur = entry["summary"].get(group, {})
                ref = base.get(group, {})
                if cur.get("samples") and ref.get("samples"):
                    deltas[group] = {
                        "delta_nll": float(cur["nll"] - ref["nll"]),
                        "delta_top1": float(cur["top1"] - ref["top1"]),
                        "delta_unmasked_illegal": float(
                            cur["unmasked_illegal_top1"] - ref["unmasked_illegal_top1"]
                        ),
                    }
            entry["delta_vs_full"] = deltas
    return results
