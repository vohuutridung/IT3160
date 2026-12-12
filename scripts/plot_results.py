"""Generate publication-quality standalone SVG charts from evaluation & ablation JSONs.

Zero external plotting dependencies (pure Python SVG) so charts render identically
on Windows/Linux, in GitHub Markdown, Jupyter notebooks, and presentation slides.

Supported plots:
  - ``phase``       : Grouped bar chart of Top-1 % (with 95% CI) by phase across models
  - ``occlusion``   : Channel occlusion ΔTop-1 & ΔNLL bar chart (from ablations_summary.json)
  - ``calibration`` : Reliability curve & ECE comparison before/after temperature scaling
  - ``decoding``    : Arena score & stalemate count across decoding ablations
  - ``ladder``      : Elo ladder score & ΔElo across opponents (from ladder_summary.json)
  - ``stockfish``   : ACPL & Blunder rate (Model vs Human ceiling) by phase (from sf_metrics.json)
  - ``history``     : Train vs Val NLL & Top-1 learning curves (from history.json)

Example:
  python scripts/plot_results.py --out docs/images/charts \
      --metrics Random=results/baselines/random__test/metrics.json \
                Prior=results/baselines/prior__test/metrics.json \
                Smoke=runs/smoke/eval/best_model__test/metrics.json \
      --ablations results/ablations/smoke/ablations_summary.json \
      --ladder results/elo_ladder/smoke/ladder_summary.json
"""

from __future__ import annotations

import argparse
from html import escape
import json
import math
from pathlib import Path

PALETTE = ["#2563eb", "#ea580c", "#16a34a", "#9333ea", "#dc2626", "#0891b2", "#ca8a04"]


def _svg_wrap(width: int, height: int, body: str, title: str = "") -> str:
    header = (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" '
        f'width="{width}" height="{height}" style="background:#ffffff;font-family:system-ui,-apple-system,Segoe UI,sans-serif;">\n'
    )
    if title:
        header += f'  <text x="{width / 2:.1f}" y="28" text-anchor="middle" font-size="16" font-weight="600" fill="#111827">{escape(title)}</text>\n'
    return header + body + "</svg>\n"


def plot_phase_comparison(models: list[tuple[str, dict]], out_path: Path) -> None:
    groups = ["overall", "opening", "middlegame", "endgame"]
    labels = ["Overall", "Opening", "Middlegame", "Endgame"]
    w, h = 760, 420
    left, right, top, bottom = 64, 24, 64, 68
    pw, ph = w - left - right, h - top - bottom

    max_val = 10.0
    for _, m in models:
        for g in groups:
            v = m.get(g, {}).get("top1", 0.0) or 0.0
            ci_hi = (m.get("ci", {}).get(g, {}).get("top1") or {}).get("high") or v
            max_val = max(max_val, ci_hi)
    y_max = math.ceil(max_val / 10.0) * 10.0

    parts = []
    # Grid & Y axis
    for tick in range(0, int(y_max) + 1, max(5, int(y_max // 5))):
        y = top + ph * (1 - tick / y_max)
        parts.append(f'  <line x1="{left}" y1="{y:.1f}" x2="{w - right}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'  <text x="{left - 10}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#4b5563">{tick}%</text>')
    parts.append(f'  <line x1="{left}" y1="{top + ph}" x2="{w - right}" y2="{top + ph}" stroke="#374151" stroke-width="1.2"/>')

    # Legend
    lx = left
    for idx, (name, _) in enumerate(models):
        col = PALETTE[idx % len(PALETTE)]
        parts.append(f'  <rect x="{lx}" y="40" width="12" height="12" rx="2" fill="{col}"/>')
        parts.append(f'  <text x="{lx + 17}" y="50" font-size="11.5" fill="#1f2937">{escape(name)}</text>')
        lx += 26 + len(name) * 7.2

    n_m = len(models)
    group_w = pw / len(groups)
    bar_w = min(38.0, (group_w * 0.72) / max(1, n_m))
    for gi, (g, lbl) in enumerate(zip(groups, labels)):
        cx = left + (gi + 0.5) * group_w
        parts.append(f'  <text x="{cx:.1f}" y="{h - 32}" text-anchor="middle" font-size="12" font-weight="500" fill="#1f2937">{lbl}</text>')
        start_x = cx - (n_m * bar_w) / 2
        for mi, (_, m) in enumerate(models):
            val = m.get(g, {}).get("top1", 0.0) or 0.0
            ci = m.get("ci", {}).get(g, {}).get("top1") or {}
            col = PALETTE[mi % len(PALETTE)]
            bx = start_x + mi * bar_w + 1
            bh = ph * (val / y_max)
            by = top + ph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w - 2:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
            parts.append(f'  <text x="{bx + (bar_w - 2) / 2:.1f}" y="{by - 5:.1f}" text-anchor="middle" font-size="9.5" fill="#374151">{val:.1f}</text>')
            if ci.get("low") is not None and ci.get("high") is not None:
                y_lo = top + ph * (1 - ci["low"] / y_max)
                y_hi = top + ph * (1 - ci["high"] / y_max)
                mx = bx + (bar_w - 2) / 2
                parts.append(f'  <line x1="{mx:.1f}" y1="{y_lo:.1f}" x2="{mx:.1f}" y2="{y_hi:.1f}" stroke="#111827" stroke-width="1.3"/>')

    out_path.write_text(_svg_wrap(w, h, "\n".join(parts) + "\n", "Top-1 Move Accuracy by Chess Phase (95% CI)"), encoding="utf-8")


def plot_channel_occlusion(ablations: dict, out_path: Path) -> None:
    occ = ablations.get("occlusion") or {}
    items = [(k, v.get("delta_vs_full", {}).get("overall", {})) for k, v in occ.items() if k != "full"]
    if not items:
        return
    w, h = 680, 140 + 52 * len(items)
    left, right, top, bottom = 150, 70, 56, 40
    pw = w - left - right
    max_abs = max([0.1] + [abs(d.get("delta_top1", 0.0)) for _, d in items])
    scale = (pw * 0.45) / max_abs
    zero_x = left + pw * 0.55

    parts = [f'  <line x1="{zero_x:.1f}" y1="{top}" x2="{zero_x:.1f}" y2="{h - bottom}" stroke="#374151" stroke-width="1.2"/>']
    for i, (label, d) in enumerate(items):
        cy = top + i * 52 + 24
        dt1 = float(d.get("delta_top1", 0.0))
        dnll = float(d.get("delta_nll", 0.0))
        bw = abs(dt1) * scale
        bx = zero_x - bw if dt1 < 0 else zero_x
        col = "#dc2626" if dt1 < 0 else "#16a34a"
        parts.append(f'  <text x="{left - 10}" y="{cy + 4}" text-anchor="end" font-size="12" fill="#1f2937">{escape(label)}</text>')
        parts.append(f'  <rect x="{bx:.1f}" y="{cy - 12}" width="{max(2.0, bw):.1f}" height="24" rx="3" fill="{col}"/>')
        txt = f"{dt1:+.2f} pp (ΔNLL {dnll:+.4f})"
        tx = zero_x + 8 if dt1 <= 0 else bx + bw + 8
        parts.append(f'  <text x="{tx:.1f}" y="{cy + 4}" font-size="11" fill="#374151">{escape(txt)}</text>')

    out_path.write_text(_svg_wrap(w, h, "\n".join(parts) + "\n", f"Input Channel Occlusion — {ablations.get('name', '')}"), encoding="utf-8")


def plot_arena_decoding(ablations: dict, out_path: Path) -> None:
    dec = ablations.get("decoding") or {}
    variants = dec.get("variants") or {}
    if not variants:
        return
    w, h = 760, 380
    left, right, top, bottom = 64, 30, 62, 86
    pw, ph = w - left - right, h - top - bottom
    items = list(variants.items())
    slot_w = pw / len(items)
    bar_w = min(46.0, slot_w * 0.45)

    parts = []
    for tick in (0, 25, 50, 75, 100):
        y = top + ph * (1 - tick / 100.0)
        parts.append(f'  <line x1="{left}" y1="{y:.1f}" x2="{w - right}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'  <text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#4b5563">{tick}%</text>')
    parts.append(f'  <line x1="{left}" y1="{top + ph}" x2="{w - right}" y2="{top + ph}" stroke="#374151" stroke-width="1.2"/>')

    # Legend
    parts.append(f'  <rect x="{left}" y="38" width="12" height="12" rx="2" fill="#2563eb"/>')
    parts.append(f'  <text x="{left + 17}" y="48" font-size="11.5" fill="#1f2937">Arena Score (%)</text>')
    parts.append(f'  <rect x="{left + 145}" y="38" width="12" height="12" rx="2" fill="#ea580c"/>')
    parts.append(f'  <text x="{left + 162}" y="48" font-size="11.5" fill="#1f2937">Stalemate Rate (%)</text>')

    for idx, (label, s) in enumerate(items):
        cx = left + (idx + 0.5) * slot_w
        score_pct = float(s.get("a_score", 0.0)) * 100.0
        games = max(1, int(s.get("games", 1)))
        stale_pct = float(s.get("terminations", {}).get("stalemate", 0)) / games * 100.0

        for offset, val, col in ((-bar_w * 0.52, score_pct, "#2563eb"), (bar_w * 0.52, stale_pct, "#ea580c")):
            bh = ph * (val / 100.0)
            bx = cx + offset - bar_w * 0.45
            by = top + ph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w * 0.9:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
            parts.append(f'  <text x="{bx + bar_w * 0.45:.1f}" y="{by - 5:.1f}" text-anchor="middle" font-size="10" fill="#374151">{val:.1f}%</text>')

        parts.append(f'  <text x="{cx:.1f}" y="{top + ph + 20}" text-anchor="middle" font-size="10.5" fill="#1f2937">{escape(label)}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{top + ph + 36}" text-anchor="middle" font-size="10" fill="#6b7280">+{s["a_wins"]} ={s["draws"]} -{s["a_losses"]}</text>')

    title = f"Arena Decoding Ablations vs {dec.get('opponent', '')} — {ablations.get('name', '')}"
    out_path.write_text(_svg_wrap(w, h, "\n".join(parts) + "\n", title), encoding="utf-8")


def plot_elo_ladder(ladder: dict, out_path: Path) -> None:
    matches = ladder.get("matches") or []
    if not matches:
        return
    w, h = 720, 360
    left, right, top, bottom = 64, 30, 58, 72
    pw, ph = w - left - right, h - top - bottom
    slot_w = pw / len(matches)
    bar_w = min(56.0, slot_w * 0.55)

    parts = []
    for tick in (0, 25, 50, 75, 100):
        y = top + ph * (1 - tick / 100.0)
        parts.append(f'  <line x1="{left}" y1="{y:.1f}" x2="{w - right}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'  <text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#4b5563">{tick}%</text>')
    # 50% dashed reference line
    y50 = top + ph * 0.5
    parts.append(f'  <line x1="{left}" y1="{y50:.1f}" x2="{w - right}" y2="{y50:.1f}" stroke="#6b7280" stroke-dasharray="4 4" stroke-width="1.2"/>')

    for i, m in enumerate(matches):
        s = m["summary"]
        score_pct = float(s["a_score"]) * 100.0
        cx = left + (i + 0.5) * slot_w
        bh = ph * (score_pct / 100.0)
        by = top + ph - bh
        col = "#16a34a" if score_pct >= 50 else "#dc2626"
        parts.append(f'  <rect x="{cx - bar_w / 2:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" rx="3" fill="{col}"/>')
        parts.append(f'  <text x="{cx:.1f}" y="{by - 6:.1f}" text-anchor="middle" font-size="11" fill="#111827">{score_pct:.1f}% ({s["elo_diff"]:+.0f})</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{top + ph + 20}" text-anchor="middle" font-size="11.5" fill="#1f2937">{escape(m["opponent"])}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{top + ph + 36}" text-anchor="middle" font-size="10" fill="#6b7280">+{s["a_wins"]} ={s["draws"]} -{s["a_losses"]}</text>')

    title = f"Elo Ladder — {ladder.get('model', '')}"
    if ladder.get("anchored_elo_estimate") is not None:
        title += f" (Anchored Elo ≈ {ladder['anchored_elo_estimate']:.0f})"
    out_path.write_text(_svg_wrap(w, h, "\n".join(parts) + "\n", title), encoding="utf-8")


def plot_stockfish_acpl(sf_metrics: dict, out_path: Path, name: str = "Model") -> None:
    groups = ["overall", "opening", "middlegame", "endgame"]
    labels = ["Overall", "Opening", "Middlegame", "Endgame"]
    w, h = 700, 360
    left, right, top, bottom = 64, 30, 62, 60
    pw, ph = w - left - right, h - top - bottom

    max_cp = 50.0
    for g in groups:
        row = sf_metrics.get(g, {})
        max_cp = max(max_cp, float(row.get("acpl") or 0.0), float(row.get("human_acpl") or 0.0))
    y_max = math.ceil(max_cp / 25.0) * 25.0

    parts = []
    for tick in range(0, int(y_max) + 1, max(25, int(y_max // 5))):
        y = top + ph * (1 - tick / y_max)
        parts.append(f'  <line x1="{left}" y1="{y:.1f}" x2="{w - right}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'  <text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="11" fill="#4b5563">{tick}</text>')
    parts.append(f'  <rect x="{left}" y="38" width="12" height="12" rx="2" fill="#2563eb"/>')
    parts.append(f'  <text x="{left + 17}" y="48" font-size="11.5" fill="#1f2937">{escape(name)} ACPL (lower is better)</text>')
    parts.append(f'  <rect x="{left + 230}" y="38" width="12" height="12" rx="2" fill="#9ca3af"/>')
    parts.append(f'  <text x="{left + 247}" y="48" font-size="11.5" fill="#1f2937">Human Elite Reference ACPL</text>')

    slot_w = pw / len(groups)
    bar_w = 34.0
    for i, (g, lbl) in enumerate(zip(groups, labels)):
        row = sf_metrics.get(g, {})
        cx = left + (i + 0.5) * slot_w
        for offset, key, col in ((-bar_w * 0.55, "acpl", "#2563eb"), (bar_w * 0.55, "human_acpl", "#9ca3af")):
            val = float(row.get(key) or 0.0)
            bh = ph * (val / y_max)
            bx = cx + offset - bar_w * 0.45
            by = top + ph - bh
            parts.append(f'  <rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w * 0.9:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
            parts.append(f'  <text x="{bx + bar_w * 0.45:.1f}" y="{by - 5:.1f}" text-anchor="middle" font-size="10" fill="#374151">{val:.0f}</text>')
        parts.append(f'  <text x="{cx:.1f}" y="{top + ph + 22}" text-anchor="middle" font-size="12" fill="#1f2937">{lbl}</text>')

    out_path.write_text(_svg_wrap(w, h, "\n".join(parts) + "\n", f"Stockfish Average Centipawn Loss (ACPL) — {name}"), encoding="utf-8")


def plot_calibration(ablations: dict, out_path: Path, reliability: list[dict] | None = None) -> None:
    """Left: reliability diagram (raw model, optional). Right: ECE before/after temperature scaling by phase."""
    cal = ablations.get("calibration") or {}
    raw, scaled = cal.get("test_raw") or {}, cal.get("test_scaled") or {}
    if not raw or not scaled:
        return
    temp = (cal.get("fit") or {}).get("best_temperature")
    w, h = 900, 420
    top, bottom = 70, 62
    ph = h - top - bottom
    parts = []

    # Left panel: reliability diagram
    lx0, lw = 70, 300
    parts.append(f'  <text x="{lx0 + lw / 2:.1f}" y="56" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1f2937">Reliability (raw, T = 1)</text>')
    for tick in (0, 25, 50, 75, 100):
        y = top + ph * (1 - tick / 100.0)
        x = lx0 + lw * tick / 100.0
        parts.append(f'  <line x1="{lx0}" y1="{y:.1f}" x2="{lx0 + lw}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'  <text x="{lx0 - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="10.5" fill="#4b5563">{tick}%</text>')
        parts.append(f'  <text x="{x:.1f}" y="{top + ph + 16:.1f}" text-anchor="middle" font-size="10.5" fill="#4b5563">{tick}%</text>')
    parts.append(f'  <line x1="{lx0}" y1="{top + ph}" x2="{lx0 + lw}" y2="{top}" stroke="#9ca3af" stroke-dasharray="4 4" stroke-width="1.2"/>')
    parts.append(f'  <text x="{lx0 + lw / 2:.1f}" y="{h - 22}" text-anchor="middle" font-size="11" fill="#374151">Confidence</text>')
    parts.append(f'  <text x="18" y="{top + ph / 2:.1f}" text-anchor="middle" font-size="11" fill="#374151" transform="rotate(-90 18 {top + ph / 2:.1f})">Accuracy</text>')
    if reliability:
        pts = [b for b in reliability if b.get("count")]
        total = sum(b["count"] for b in pts) or 1
        coords = []
        for b in pts:
            x = lx0 + lw * b["confidence"]
            y = top + ph * (1 - b["accuracy"])
            r = 2.5 + 7.0 * math.sqrt(b["count"] / total)
            coords.append(f"{x:.1f},{y:.1f}")
            parts.append(f'  <circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="#2563eb" fill-opacity="0.75"/>')
        if len(coords) > 1:
            parts.append(f'  <polyline points="{" ".join(coords)}" fill="none" stroke="#2563eb" stroke-width="1.6"/>')

    # Right panel: ECE before/after by phase
    rx0, rw = 470, 400
    groups = ["overall", "opening", "middlegame", "endgame"]
    labels = ["Overall", "Opening", "Middlegame", "Endgame"]
    ece_max = max([1.0] + [float(raw.get(g, {}).get("ece", 0.0)) for g in groups] + [float(scaled.get(g, {}).get("ece", 0.0)) for g in groups])
    y_max = math.ceil(ece_max / 2.0) * 2.0
    title = "ECE before / after temperature scaling" + (f" (T* = {temp:.3f})" if temp else "")
    parts.append(f'  <text x="{rx0 + rw / 2:.1f}" y="56" text-anchor="middle" font-size="12.5" font-weight="600" fill="#1f2937">{escape(title)}</text>')
    step = max(1, int(y_max // 4))
    for tick in range(0, int(y_max) + 1, step):
        y = top + ph * (1 - tick / y_max)
        parts.append(f'  <line x1="{rx0}" y1="{y:.1f}" x2="{rx0 + rw}" y2="{y:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
        parts.append(f'  <text x="{rx0 - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="10.5" fill="#4b5563">{tick}%</text>')
    parts.append(f'  <line x1="{rx0}" y1="{top + ph}" x2="{rx0 + rw}" y2="{top + ph}" stroke="#374151" stroke-width="1.2"/>')
    gw = rw / len(groups)
    bw = min(34.0, gw * 0.34)
    for gi, (g, lbl) in enumerate(zip(groups, labels)):
        cx = rx0 + (gi + 0.5) * gw
        parts.append(f'  <text x="{cx:.1f}" y="{top + ph + 16:.1f}" text-anchor="middle" font-size="11" fill="#1f2937">{lbl}</text>')
        for k, (src, col) in enumerate(((raw, "#dc2626"), (scaled, "#16a34a"))):
            val = float(src.get(g, {}).get("ece", 0.0))
            bx = cx - bw + k * bw
            bh = ph * val / y_max
            parts.append(f'  <rect x="{bx + 1:.1f}" y="{top + ph - bh:.1f}" width="{bw - 2:.1f}" height="{bh:.1f}" rx="2" fill="{col}"/>')
            parts.append(f'  <text x="{bx + bw / 2:.1f}" y="{top + ph - bh - 4:.1f}" text-anchor="middle" font-size="9.5" fill="#374151">{val:.1f}</text>')
    ly = h - 26
    parts.append(f'  <rect x="{rx0 + 90}" y="{ly - 10}" width="12" height="12" rx="2" fill="#dc2626"/>')
    parts.append(f'  <text x="{rx0 + 107}" y="{ly}" font-size="11" fill="#1f2937">Raw (T = 1)</text>')
    parts.append(f'  <rect x="{rx0 + 200}" y="{ly - 10}" width="12" height="12" rx="2" fill="#16a34a"/>')
    parts.append(f'  <text x="{rx0 + 217}" y="{ly}" font-size="11" fill="#1f2937">Scaled (T*)</text>')

    out_path.write_text(_svg_wrap(w, h, "\n".join(parts) + "\n", f"Calibration — {ablations.get('name', '')}"), encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="Output directory for SVG charts")
    parser.add_argument("--metrics", nargs="*", default=[],
                        help="Label=path/to/metrics.json entries for phase comparison chart")
    parser.add_argument("--ablations", default=None, help="Path to ablations_summary.json")
    parser.add_argument("--reliability", default=None,
                        help="metrics.json whose reliability bins are drawn in the calibration chart")
    parser.add_argument("--ladder", default=None, help="Path to ladder_summary.json")
    parser.add_argument("--stockfish", default=None, help="Path to sf_metrics.json")
    parser.add_argument("--sf-name", default="Model")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []

    if args.metrics:
        loaded = []
        for item in args.metrics:
            if "=" not in item:
                parser.error(f"Expected Label=path for --metrics, got {item!r}")
            label, path = item.split("=", 1)
            loaded.append((label, json.loads(Path(path).read_text(encoding="utf-8"))))
        target = out_dir / "phase_comparison.svg"
        plot_phase_comparison(loaded, target)
        written.append(target)

    if args.ablations:
        abl = json.loads(Path(args.ablations).read_text(encoding="utf-8"))
        if abl.get("occlusion"):
            target = out_dir / "channel_occlusion.svg"
            plot_channel_occlusion(abl, target)
            written.append(target)
        if abl.get("calibration"):
            bins = None
            if args.reliability:
                bins = json.loads(Path(args.reliability).read_text(encoding="utf-8")).get("reliability")
            target = out_dir / "calibration.svg"
            plot_calibration(abl, target, bins)
            if target.exists():
                written.append(target)
        if abl.get("decoding"):
            target = out_dir / "arena_decoding.svg"
            plot_arena_decoding(abl, target)
            written.append(target)

    if args.ladder:
        lad = json.loads(Path(args.ladder).read_text(encoding="utf-8"))
        target = out_dir / "elo_ladder.svg"
        plot_elo_ladder(lad, target)
        written.append(target)

    if args.stockfish:
        sf = json.loads(Path(args.stockfish).read_text(encoding="utf-8"))
        target = out_dir / "stockfish_acpl.svg"
        plot_stockfish_acpl(sf, target, name=args.sf_name)
        written.append(target)

    for p in written:
        print(f"Wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
