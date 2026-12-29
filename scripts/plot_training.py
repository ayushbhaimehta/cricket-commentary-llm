"""Draw the training/validation loss curve from train_metrics.json as a static SVG (no plotting library).

    python scripts/plot_training.py                                # reports/train_metrics.json -> reports/loss_curve.svg
    python scripts/plot_training.py reports/train_metrics_v2.json  # -> reports/loss_curve_v2.svg (iteration 2)

The SVG carries its own white background, so it stays readable in GitHub's light and dark themes.
Colors: slots 1-2 of the dataviz reference palette (validated: CVD dE 26.6; orange is under 3:1 on
white, so both lines are direct-labelled and the text stays in text inks).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

W, H = 760, 400
LEFT, RIGHT, TOP, BOTTOM = 60, 132, 92, 52
Y_MIN, Y_MAX = 0.4, 1.3
SURFACE, BORDER, GRID = "#ffffff", "#e3e3e3", "#ececec"
TEXT, TEXT_2 = "#191919", "#666666"
TRAIN, VAL = "#257de0", "#f47230"
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"


def series(metrics: dict) -> tuple[list[tuple[int, float]], list[tuple[int, float]]]:
    train, val = [], {}
    for h in metrics["log_history"]:
        if "eval_loss" in h:
            val[h["step"]] = h["eval_loss"]
        elif "loss" in h:
            train.append((h["step"], h["loss"]))
    return train, sorted(val.items())


def main() -> None:
    src = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / "reports" / "train_metrics.json"
    out = src.with_name(src.stem.replace("train_metrics", "loss_curve") + ".svg")
    tag = " (iteration 2)" if src.stem.endswith("_v2") else ""
    m = json.loads(src.read_text(encoding="utf-8"))
    train, val = series(m)
    steps = m["global_steps"]
    pw, ph = W - LEFT - RIGHT, H - TOP - BOTTOM

    def x(s: float) -> float:
        return LEFT + pw * s / steps

    def y(v: float) -> float:
        return TOP + ph * (Y_MAX - v) / (Y_MAX - Y_MIN)

    def path(pts) -> str:
        return " ".join(f"{'M' if i == 0 else 'L'}{x(s):.1f},{y(v):.1f}" for i, (s, v) in enumerate(pts))

    e = []
    a = e.append
    a(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" font-family="{FONT}" role="img" aria-labelledby="t d">')
    a(f'<title id="t">QLoRA fine-tuning loss, Qwen3-4B on one T4{tag}</title>')
    a(
        f'<desc id="d">Training loss logged every 10 steps and validation loss every 50 steps over {steps} steps (2 epochs). '
        f"Validation loss falls from {val[0][1]:.3f} at step {val[0][0]} to {val[-1][1]:.3f} at step {val[-1][0]}. "
        f"Training loss starts at {train[0][1]:.2f} at step {train[0][0]} and ends at {train[-1][1]:.3f}.</desc>"
    )
    a(f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" rx="8" fill="{SURFACE}" stroke="{BORDER}"/>')
    # title, subtitle, legend
    a(f'<text x="{LEFT - 36}" y="30" font-size="16" font-weight="600" fill="{TEXT}">QLoRA fine-tuning loss: Qwen3-4B on one T4{tag}</text>')
    a(f'<text x="{LEFT - 36}" y="50" font-size="12" fill="{TEXT_2}">Cross-entropy on commentary tokens only. Validation: 300 held-out rows, every 50 steps.</text>')
    lx = LEFT - 36
    a(f'<line x1="{lx}" y1="70" x2="{lx + 22}" y2="70" stroke="{TRAIN}" stroke-width="2" stroke-linecap="round"/>')
    a(f'<text x="{lx + 30}" y="74" font-size="12" fill="{TEXT}">Training (every 10 steps)</text>')
    lx2 = lx + 190
    a(f'<line x1="{lx2}" y1="70" x2="{lx2 + 22}" y2="70" stroke="{VAL}" stroke-width="2" stroke-linecap="round"/>')
    a(f'<circle cx="{lx2 + 11}" cy="70" r="4" fill="{VAL}" stroke="{SURFACE}" stroke-width="2"/>')
    a(f'<text x="{lx2 + 30}" y="74" font-size="12" fill="{TEXT}">Validation</text>')
    # grid + y axis
    v = Y_MIN
    while v <= Y_MAX + 1e-9:
        a(f'<line x1="{LEFT}" y1="{y(v):.1f}" x2="{LEFT + pw}" y2="{y(v):.1f}" stroke="{GRID}" stroke-width="1"/>')
        a(f'<text x="{LEFT - 8}" y="{y(v) + 4:.1f}" font-size="11" fill="{TEXT_2}" text-anchor="end">{v:.1f}</text>')
        v = round(v + 0.1, 2)
    # x axis
    a(f'<line x1="{LEFT}" y1="{TOP + ph}" x2="{LEFT + pw}" y2="{TOP + ph}" stroke="#bdbdbd" stroke-width="1"/>')
    for s in list(range(0, steps, 100)) + [steps]:
        a(f'<text x="{x(s):.1f}" y="{TOP + ph + 18}" font-size="11" fill="{TEXT_2}" text-anchor="middle">{s}</text>')
    a(f'<text x="{LEFT + pw / 2:.1f}" y="{H - 12}" font-size="12" fill="{TEXT_2}" text-anchor="middle">optimizer step (batch 32)</text>')
    # epoch boundary
    ex = x(steps / 2)
    a(f'<line x1="{ex:.1f}" y1="{TOP}" x2="{ex:.1f}" y2="{TOP + ph}" stroke="#bdbdbd" stroke-width="1" stroke-dasharray="4 4"/>')
    a(f'<text x="{ex + 6:.1f}" y="{TOP + 14}" font-size="11" fill="{TEXT_2}">epoch 2</text>')
    # series, clipped to the plot area (the first training log, far above the y range, is annotated instead)
    a(f'<clipPath id="plot"><rect x="{LEFT}" y="{TOP}" width="{pw}" height="{ph}"/></clipPath>')
    a(f'<g clip-path="url(#plot)" fill="none" stroke-width="2" stroke-linejoin="round" stroke-linecap="round">')
    a(f'<path d="{path(train)}" stroke="{TRAIN}"/>')
    a(f'<path d="{path(val)}" stroke="{VAL}"/>')
    a("</g>")
    for s, lv in val:
        a(f'<circle cx="{x(s):.1f}" cy="{y(lv):.1f}" r="4" fill="{VAL}" stroke="{SURFACE}" stroke-width="2"><title>step {s}: validation loss {lv:.3f}</title></circle>')
    s0, l0 = train[0]
    if l0 > Y_MAX:
        a(f'<text x="{x(s0) + 8:.1f}" y="{TOP + 14}" font-size="11" fill="{TEXT_2}">↑ step {s0}: {l0:.2f}</text>')
    # direct labels at the line ends (text in text ink, colored tick beside it)
    end_x = LEFT + pw + 10
    vy, ty = y(val[-1][1]), y(train[-1][1])
    if abs(vy - ty) < 16:  # keep the two labels apart
        mid = (vy + ty) / 2
        vy, ty = (mid - 8, mid + 8) if vy < ty else (mid + 8, mid - 8)
    a(f'<line x1="{end_x}" y1="{vy:.1f}" x2="{end_x + 10}" y2="{vy:.1f}" stroke="{VAL}" stroke-width="2" stroke-linecap="round"/>')
    a(f'<text x="{end_x + 15}" y="{vy + 4:.1f}" font-size="12" fill="{TEXT}">Val {val[-1][1]:.3f}</text>')
    a(f'<line x1="{end_x}" y1="{ty:.1f}" x2="{end_x + 10}" y2="{ty:.1f}" stroke="{TRAIN}" stroke-width="2" stroke-linecap="round"/>')
    a(f'<text x="{end_x + 15}" y="{ty + 4:.1f}" font-size="12" fill="{TEXT}">Train {train[-1][1]:.3f}</text>')
    a("</svg>")
    out.write_text("\n".join(e) + "\n", encoding="utf-8")
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
