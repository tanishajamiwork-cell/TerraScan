"""Choose (val) and measure (test, once) the cut-off of the second-stage ship verifier (src/inference/verify.py).

Same scenes, same cached raw detections, same two-scale merge and same metrics as evaluate_scenes.py; the only change
is that merged detections with P(ship) < cut-off are not counted.
Rule (fixed before looking at numbers): cut-off = the value in 0.00 ... 0.90 that maximises ship F1@0.5 on the
VAL scenes at the run's own val confidence threshold; ties go to the higher cut-off. --split test only reads it.

  .venv/bin/python src/eval/eval_verifier.py --run f1_landneg --split val
  .venv/bin/python src/eval/eval_verifier.py --run f1_landneg --split test
Outputs: results/eval/<run>/verifier.json (val sweep + chosen cut-off), <split>_twoscale_verified_metrics.json
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/eval"))
import evaluate_scenes as es  # noqa: E402
from inference import verify  # noqa: E402

CUTS = np.round(np.arange(0.0, 0.91, 0.05), 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="f1_landneg")
    ap.add_argument("--split", default="val", choices=["val", "test"])
    a = ap.parse_args()
    out = es.OUT / a.run
    conf = json.loads((out / "threshold.json").read_text())["conf"]
    items = es.load_split(a.split)
    raws = pickle.loads((out / f"{a.split}_raw.pkl").read_bytes())["raws"]
    coarse = pickle.loads((out / f"{a.split}_scale0.5_raw.pkl").read_bytes())["raws"]
    sid_of = {id(raws[s]): s for s in raws}

    # P(ship) for every merged detection at the operating threshold (one image read per scene)
    prob: dict[tuple, float] = {}
    net = verify.load()
    for sid, img_path, *_ in items:
        dets = es.merge_two_scale(raws[sid], coarse[sid], conf)[0]
        if not dets:
            continue
        img = cv2.imread(str(img_path))
        p = verify.ship_prob(img, [d.poly for d in dets], net)
        for d, q in zip(dets, p):
            prob[(sid, d.poly.round(1).tobytes())] = float(q)

    base_merge = es._merge
    state = {"cut": 0.0}

    def verified_merge(raw, craw, c, border_mode):
        dets, restored, n_long = base_merge(raw, craw, c, border_mode)
        sid = sid_of[id(raw)]
        keep = [d for d in dets if prob.get((sid, d.poly.round(1).tobytes()), 1.0) >= state["cut"]]
        return keep, restored, n_long

    es._merge = verified_merge

    def run(cut):
        state["cut"] = float(cut)
        m, rows = es.evaluate(raws, items, conf, "obb", with_ap=False, coarse=coarse)
        return m, rows

    def brief(m, cut):
        return {"cut": float(cut), "P": round(m["precision"], 4), "R": round(m["recall"], 4), "F1": round(m["F1"], 4),
                "count_MAE": round(m["counting_ships"]["MAE"], 3),
                "ge12m_MAE": round(m["counting_ships_ge12m_no_mini_boats"]["MAE"], 3),
                "large_MAE": round(m["counting_large_ships_ge50m"]["MAE"], 3),
                "pred": m["pred_ships"], "TP": m["TP@0.5"]}

    vf = out / "verifier.json"
    if a.split == "val":
        sweep = [brief(run(c)[0], c) for c in CUTS]
        for r in sweep:
            print(r)
        best = max(sweep, key=lambda r: (r["F1"], r["cut"]))
        vf.write_text(json.dumps({"cut": best["cut"], "conf": conf, "criterion":
                                  "max ship F1@0.5 on val scenes (ties -> higher cut-off)", "sweep": sweep}, indent=1))
        print("chosen cut-off", best)
    cut = json.loads(vf.read_text())["cut"]
    m0, _ = run(0.0)
    m, rows = run(cut)
    m["verifier_cut"] = cut
    plain = {r["scene"]: r["pred"] for r in run(0.0)[1]}
    with open(out / f"{a.split}_twoscale_verified_per_scene.csv", "w", newline="") as fh:
        keys = list(rows[0].keys()) + ["pred_plain"]
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({**r, "pred_plain": plain[r["scene"]]})
    (out / f"{a.split}_twoscale_verified_metrics.json").write_text(json.dumps(m, indent=1, default=float))
    print(a.split, "without verifier:", brief(m0, 0.0))
    print(a.split, "with verifier   :", brief(m, cut))


if __name__ == "__main__":
    main()
