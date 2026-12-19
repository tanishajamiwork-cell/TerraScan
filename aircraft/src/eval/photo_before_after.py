"""Photo detector before vs after fine-tuning, on the held-out Open Images TEST photos (each evaluated once).

Before = COCO YOLO26x as published (results/eval/photo/test_*_coco_x.*, saved before the fine-tuned model was
selected); after = the model now in selection.json (fine-tuned X, chosen on val by the pre-declared rule).
Paired bootstrap over test photos (10,000 resamples, same photos for both models): difference in count MAE and in
recall@0.5 (after minus before), with a 95% percentile interval. Nothing is re-run and no threshold is changed.

  .venv/bin/python src/eval/photo_before_after.py
Output: results/tables/photo_finetune_before_after.md
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "results/eval/photo"
N_BOOT = 10_000


def rows(path: Path) -> dict[str, dict]:
    with open(path) as f:
        return {r["image"]: {k: float(r[k]) for k in ("gt", "pred", "tp50")} for r in csv.DictReader(f)}


def boot(before: dict, after: dict, ids: list[str], rng) -> dict:
    gt = np.array([before[i]["gt"] for i in ids])
    eb = np.abs(np.array([before[i]["pred"] for i in ids]) - gt)
    ea = np.abs(np.array([after[i]["pred"] for i in ids]) - gt)
    tb = np.array([before[i]["tp50"] for i in ids]); ta = np.array([after[i]["tp50"] for i in ids])
    idx = rng.integers(0, len(ids), size=(N_BOOT, len(ids)))
    d_mae = ea[idx].mean(1) - eb[idx].mean(1)
    d_rec = ta[idx].sum(1) / gt[idx].sum(1) - tb[idx].sum(1) / gt[idx].sum(1)
    return {"n": len(ids), "mae_before": eb.mean(), "mae_after": ea.mean(), "d_mae": ea.mean() - eb.mean(),
            "d_mae_ci": np.percentile(d_mae, [2.5, 97.5]), "p_better_mae": (d_mae < 0).mean(),
            "rec_before": tb.sum() / gt.sum(), "rec_after": ta.sum() / gt.sum(), "d_rec": (ta.sum() - tb.sum()) / gt.sum(),
            "d_rec_ci": np.percentile(d_rec, [2.5, 97.5]), "p_better_rec": (d_rec > 0).mean()}


def main() -> None:
    before, after = rows(EV / "test_per_image_coco_x.csv"), rows(EV / "test_per_image.csv")
    sel = json.loads((EV / "selection.json").read_text())
    mb, ma = json.loads((EV / "test_metrics_coco_x.json").read_text()), json.loads((EV / "test_metrics.json").read_text())
    assert set(before) == set(after)
    ids = sorted(before)
    rng = np.random.default_rng(0)
    res = {"All test photos": boot(before, after, ids, rng),
           "Photos with >= 3 aircraft": boot(before, after, [i for i in ids if before[i]["gt"] >= 3], rng)}
    L = ["# Photo detector: before vs after fine-tuning (Open Images test photos, held out)", "",
         f"Before: COCO YOLO26x as published, conf {mb['selection']['conf']}. After: {sel['weights']} "
         f"(fine-tuned on Open Images *train* photos), conf {sel['conf']}. Both at 640 px; settings chosen on val only.", "",
         "| Photos | Model | Precision | Recall | F1 | Count MAE | MAPE % | Exact count % |", "|---|---|---|---|---|---|---|---|"]
    for key, name in (("all", "All (2,063)"), ("ge3", ">= 3 aircraft (89)")):
        for tag, m in (("before", mb), ("after", ma)):
            a = m[key]; c = a["counting"]
            L.append(f"| {name} | {tag} | {a['precision']:.3f} | {a['recall']:.3f} | {a['F1']:.3f} | {c['MAE']:.3f} | "
                     f"{c['MAPE_%']:.1f} | {c['exact_count_acc_%']:.1f} |")
    L += ["", f"Paired bootstrap over photos ({N_BOOT:,} resamples), after minus before:", "",
          "| Photos | n | ΔMAE [95% CI] | P(after better, MAE) | Δrecall [95% CI] | P(after better, recall) |",
          "|---|---|---|---|---|---|"]
    for name, r in res.items():
        L.append(f"| {name} | {r['n']} | {r['d_mae']:+.3f} [{r['d_mae_ci'][0]:+.3f}, {r['d_mae_ci'][1]:+.3f}] | "
                 f"{r['p_better_mae']:.3f} | {r['d_rec']:+.3f} [{r['d_rec_ci'][0]:+.3f}, {r['d_rec_ci'][1]:+.3f}] | "
                 f"{r['p_better_rec']:.3f} |")
    out = ROOT / "results/tables/photo_finetune_before_after.md"
    out.write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
