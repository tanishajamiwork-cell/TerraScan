"""Out-of-domain test: ShipRSImageNet's own held-out TEST split (687 images from xView/WorldView, HRSC2016, FGSC-23
and Airbus; never trained on, never used for any choice).

The Kaggle notebook saves raw detections at the 0.05 confidence floor (runs/<run>/srin_test_raw.json). Here they
are scored at the run's DOTA-validation threshold (results/eval/<run>/threshold.json): ship precision / recall /
F1 at IoU 0.5 (oriented polygons) and per-image ship-count errors. Only class 0 (ship) is counted; docks and the
look-alike classes are ignored, exactly as on the website.

  .venv/bin/python src/eval/score_srin.py --run b2s_mc       -> results/eval/<run>/srin_test_metrics.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/eval"))
from evaluate_scenes import counting, greedy_match, iou_matrix  # noqa: E402


def score(raw: list[dict], conf: float) -> dict:
    tp = n_pred = n_gt = 0
    gt_c, pr_c = [], []
    for r in raw:
        gt = np.array([g[1:] for g in r["gt"] if g[0] == 0], float).reshape(-1, 4, 2)
        det = np.array([d[2:] for d in r["det"] if d[0] == 0 and d[1] >= conf], float).reshape(-1, 4, 2)
        m, _ = greedy_match(iou_matrix(det, gt, "obb"), 0.5)
        tp += int(m.sum())
        n_pred += len(det)
        n_gt += len(gt)
        gt_c.append(len(gt))
        pr_c.append(len(det))
    p = tp / n_pred if n_pred else 0.0
    rc = tp / n_gt if n_gt else 0.0
    return {"conf": conf, "images": len(raw), "gt_ships": n_gt, "pred_ships": n_pred, "TP@0.5": tp,
            "precision": p, "recall": rc, "F1": 2 * p * rc / (p + rc) if p + rc else 0.0,
            "counting_ships": counting(np.array(pr_c), np.array(gt_c))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    raw = json.loads((ROOT / "runs" / a.run / "srin_test_raw.json").read_text())
    conf = json.loads((ROOT / "results/eval" / a.run / "threshold.json").read_text())["conf"]
    m = {"run": a.run, "split": "ShipRSImageNet test (out-of-domain)", **score(raw, conf)}
    out = ROOT / "results/eval" / a.run / "srin_test_metrics.json"
    out.write_text(json.dumps(m, indent=2))
    c = m["counting_ships"]
    print(f"{a.run} ShipRSImageNet test conf={conf}: P={m['precision']:.4f} R={m['recall']:.4f} F1={m['F1']:.4f} | "
          f"count MAE={c['MAE']:.2f} exact={c['exact_count_acc_%']:.1f}% total {c['total_pred']}/{c['total_gt']}")


if __name__ == "__main__":
    main()
