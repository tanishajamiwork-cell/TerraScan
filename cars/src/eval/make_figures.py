"""Report figures from measured result files only (re-run any time; models without results are skipped).

  python src/eval/make_figures.py   -> results/figures/*.png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/figures"
RUNS = ["b0_hbb", "b1_obb", "p2_obb_p2", "e0_n_obb", "m1_m_obb", "p1_obb_giam"]
LABEL = {"b0_hbb": "B0 HBB", "b1_obb": "B1 OBB", "p2_obb_p2": "P2 OBB+P2", "e0_n_obb": "E0 nano OBB",
         "m1_m_obb": "M1 medium OBB", "p1_obb_giam": "P1 OBB+GIAM"}
# categorical slots in fixed order (validated reference palette, light mode); colour follows the model, never rank
COLOR = {"b0_hbb": "#257de0", "b1_obb": "#f47230", "p2_obb_p2": "#f2a600", "e0_n_obb": "#6a4ce2",
         "m1_m_obb": "#ee7fac", "p1_obb_giam": "#00b894"}
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def j(p: Path):
    return json.loads(p.read_text()) if p.exists() else None


def count_scatter() -> None:
    runs = [r for r in RUNS if (ROOT / f"results/eval/{r}/test_per_scene.csv").exists()]
    if not runs:
        return
    ncol = min(3, len(runs)); nrow = -(-len(runs) // ncol)   # 2 x 3 grid: readable at page width
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.6 * ncol, 3.3 * nrow + 0.4), sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax in axes[len(runs):]:
        ax.set_visible(False)
    for ax, r in zip(axes, runs):
        d = pd.read_csv(ROOT / f"results/eval/{r}/test_per_scene.csv")
        m = j(ROOT / f"results/eval/{r}/test_metrics.json")
        lim = [1, d[["gt", "pred"]].max().max() * 1.3]
        ax.plot(lim, lim, color=MUTED, linewidth=1, linestyle="--")
        ax.scatter(d["gt"].clip(lower=0.8), d["pred"].clip(lower=0.8), s=22, color=COLOR[r], edgecolor="white", linewidth=0.8, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{LABEL[r]}  (MAE {m['counting_cars']['MAE']:.2f})", fontsize=10, color=INK)
        style(ax)
    for i, ax in enumerate(axes[:len(runs)]):
        if i >= len(runs) - ncol:
            ax.set_xlabel("true count per scene", fontsize=9, color=MUTED)
        if i % ncol == 0:
            ax.set_ylabel("predicted count", fontsize=9, color=MUTED)
    fig.suptitle(f"Predicted vs true car count, {len(d)} held-out DOTA test scenes (dashed = perfect; 0 drawn at the axis edge)", fontsize=11,
                 color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "count_scatter_test.png", dpi=180)
    plt.close(fig)


def recall_by_size() -> None:
    runs = [r for r in RUNS if (ROOT / f"results/eval/{r}/test_metrics.json").exists()]
    if not runs:
        return
    bins = ["<24 px", "24-40 px", ">=40 px"]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    w = 0.8 / len(runs)
    for k, r in enumerate(runs):
        rs = j(ROOT / f"results/eval/{r}/test_metrics.json")["recall_by_size"]
        vals = [rs[b][0] for b in bins]
        x = np.arange(len(bins)) + (k - (len(runs) - 1) / 2) * w
        ax.bar(x, vals, w * 0.92, color=COLOR[r], label=LABEL[r], zorder=3)
        ax.text(x[0], vals[0] + 0.01, f"{vals[0]:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
    n = j(ROOT / f"results/eval/{runs[0]}/test_metrics.json")["recall_by_size"]
    ax.set_xticks(range(len(bins)), [f"{b}\n(n={n[b][1]})" for b in bins])
    ax.set_ylim(0, 1.28)
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylabel("recall @ IoU 0.5", fontsize=9, color=MUTED)
    ax.set_title("Car recall by car length, held-out DOTA test scenes", fontsize=11, color=INK, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, ncol=min(len(runs), 6), loc="upper center")
    fig.tight_layout()
    fig.savefig(OUT / "recall_by_size_test.png", dpi=180)
    plt.close(fig)


def threshold_sweep() -> None:
    runs = [r for r in RUNS if (ROOT / f"results/eval/{r}/threshold.json").exists()]
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for r in runs:
        t = j(ROOT / f"results/eval/{r}/threshold.json")
        s = pd.DataFrame(t["sweep"])
        ax.plot(s.conf, s.count_MAE, color=COLOR[r], linewidth=2, label=LABEL[r])
        sel = s[s.conf == t["conf"]].iloc[0]
        ax.scatter([sel.conf], [sel.count_MAE], s=50, color=COLOR[r], edgecolor="white", linewidth=2, zorder=4)
    ax.set_ylim(0, None)
    ax.set_xlabel("confidence threshold", fontsize=9, color=MUTED)
    ax.set_ylabel("car count MAE (cars / scene)", fontsize=9, color=MUTED)
    ax.set_title("Car counting error vs threshold on the validation scenes\n(dot = each model's threshold, chosen by max car F1)",
                 fontsize=10.5, color=INK, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "threshold_sweep_val.png", dpi=180)
    plt.close(fig)


def edge_tradeoff() -> None:
    """Core ML only: in Project 1 its timings were stable to about 2% between runs, while PyTorch-MPS and ONNX-CPU
    timings drifted by up to 57% on this fanless laptop, so mixing them would rank models by the time of day they
    were measured. Filled = FP16, ring = 8-bit weights (W8A16); counting error of each exported file
    at its own validation threshold."""
    pts = []
    for r in RUNS:
        b = j(ROOT / f"results/edge/benchmark_{r}.json")
        for v in ("coreml_fp16", "coreml_w8a16"):
            x = (b or {}).get("variants", {}).get(v)
            m = j(ROOT / f"results/eval/{r}/{v}/test_metrics.json")
            if x and "error" not in x and m:
                pts.append((r, v, x["latency_ms_median"], m["counting_cars"]["MAE"], x["size_mb"]))
    if not pts:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for r, v, ms, mae, mb in pts:
        fp16 = v == "coreml_fp16"
        ax.scatter([ms], [mae], s=70, zorder=3, linewidth=2, color=COLOR[r] if fp16 else "white", edgecolor=COLOR[r])
        if fp16:
            ax.annotate(f"{LABEL[r]}  ({mb:.0f} MB)", (ms, mae), fontsize=8, color=INK, xytext=(7, -3),
                        textcoords="offset points")
    ax.set_xlabel("median end-to-end latency per 1024 px tile, Core ML on the M4 (ms)", fontsize=9, color=MUTED)
    ax.set_ylabel("DOTA test car count MAE (cars per scene)", fontsize=9, color=MUTED)
    ax.set_title("Edge trade-off, Core ML: speed vs counting error (lower-left is better)", fontsize=11, color=INK,
                 loc="left")
    ax.text(0.99, 0.97, "filled = FP16, ring = 8-bit weights (W8A16)\nlabel = model (FP16 file size)", fontsize=8,
            color=MUTED, transform=ax.transAxes, va="top", ha="right")
    ax.set_xlim(min(p[2] for p in pts) - 1.5, max(p[2] for p in pts) + 9)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "edge_tradeoff.png", dpi=180)
    plt.close(fig)


def training_curves() -> None:
    """Tile-level validation mAP50-95 per epoch (both classes), as logged by Ultralytics on Kaggle."""
    runs = [r for r in RUNS if (ROOT / f"runs/{r}/results.csv").exists()]
    if not runs:
        return
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    for r in runs:
        d = pd.read_csv(ROOT / f"runs/{r}/results.csv")
        d.columns = [c.strip() for c in d.columns]
        ax.plot(d["epoch"], d["metrics/mAP50-95(B)"], color=COLOR[r], linewidth=1.8, label=LABEL[r])
        b = d.loc[d["metrics/mAP50-95(B)"].idxmax()]
        ax.scatter([b["epoch"]], [b["metrics/mAP50-95(B)"]], s=40, color=COLOR[r], edgecolor="white", linewidth=1.5,
                   zorder=4)
    ax.axvline(90.5, color=MUTED, linewidth=0.8, linestyle=":")
    ax.text(89.5, 0.36, "mosaic off\n(last 10 epochs)", fontsize=8, color=MUTED, ha="right")
    ax.set_ylim(0, None)
    ax.set_xlabel("epoch", fontsize=9, color=MUTED)
    ax.set_ylabel("val mAP50-95 (tiles, both classes)", fontsize=9, color=MUTED)
    ax.set_title("Training: tile-level validation mAP50-95 per epoch (dot = best checkpoint)", fontsize=11,
                 color=INK, loc="left")
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT / "training_curves.png", dpi=180)
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for f in (training_curves, count_scatter, recall_by_size, threshold_sweep, edge_tradeoff):
        f()
    print(sorted(p.name for p in OUT.glob("*.png")))


if __name__ == "__main__":
    main()
