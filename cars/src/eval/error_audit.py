"""Visual audit of errors on the DOTA test scenes: how many "false positives" are real cars that DOTA does not label?

Crop colours: red = the false-positive car box, orange = the missed car, green = labelled cars, blue = labelled large
vehicles. A fixed random sample (seed 0) of the model's false-positive car detections and of its missed cars (false negatives)
at the model's validation threshold is cut out of the test scenes and saved as numbered crop sheets. Each crop is then
judged by eye and the judgement is written to results/eval/<run>/error_audit_labels.json (one entry per crop id, made by
the person or assistant doing the audit; the sheets are kept so that anyone can re-check every call).

  .venv/bin/python src/eval/error_audit.py --run e0_n_obb               # make the crop sheets
  .venv/bin/python src/eval/error_audit.py --run e0_n_obb --summarise   # after the labels file is written
Output: results/figures/audit_<run>/{fp_sheet_*.jpg, fn_sheet_*.jpg, crops.csv}, results/eval/<run>/error_audit.json
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/eval"))
from evaluate_scenes import greedy_match, iou_matrix, load_split  # noqa: E402
from inference.tiled import merge  # noqa: E402

N_FP, N_FN, CROP, CELL, PER_SHEET = 60, 30, 96, 160, 30


def sheet(crops: list[np.ndarray], ids: list[str]) -> np.ndarray:
    cols = 6
    rows = -(-len(crops) // cols)
    out = np.full((rows * (CELL + 18), cols * CELL, 3), 255, np.uint8)
    for k, (c, i) in enumerate(zip(crops, ids)):
        y, x = (k // cols) * (CELL + 18), (k % cols) * CELL
        out[y + 18:y + 18 + CELL, x:x + CELL] = cv2.resize(c, (CELL, CELL), interpolation=cv2.INTER_CUBIC)
        cv2.putText(out, i, (x + 4, y + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return out


def crop(img: np.ndarray, poly: np.ndarray, colour, gt_car: np.ndarray, gt_large: np.ndarray) -> np.ndarray:
    """Crop centred on the error. Ground truth is drawn too (car green, large vehicle blue), so a judge can tell an
    unlabelled car from a labelled one that was matched below IoU 0.5."""
    h, w = img.shape[:2]
    cx, cy = poly.mean(0)
    x0, y0 = int(np.clip(cx - CROP / 2, 0, max(w - CROP, 0))), int(np.clip(cy - CROP / 2, 0, max(h - CROP, 0)))
    c = img[y0:y0 + CROP, x0:x0 + CROP].copy()
    for g, col in ((gt_car, (60, 200, 60)), (gt_large, (230, 140, 40))):
        for q in g:
            if np.abs(q.mean(0) - [cx, cy]).max() < CROP:
                cv2.polylines(c, [(q - [x0, y0]).round().astype(np.int32)], True, col, 1, cv2.LINE_AA)
    p = (poly - [x0, y0]).round().astype(np.int32)
    cv2.polylines(c, [p], True, colour, 1, cv2.LINE_AA)
    out = np.full((CROP, CROP, 3), 40, np.uint8)
    out[:c.shape[0], :c.shape[1]] = c
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--summarise", action="store_true")
    a = ap.parse_args()
    ev = ROOT / "results/eval" / a.run
    fig = ROOT / "results/figures" / f"audit_{a.run}"
    if a.summarise:
        labels = json.loads((ev / "error_audit_labels.json").read_text())
        rows = list(csv.DictReader(open(fig / "crops.csv")))
        res = {}
        for kind in ("FP", "FN"):
            ids = [r["id"] for r in rows if r["kind"] == kind]
            res[kind] = {"n": len(ids), "judgements": dict(Counter(labels["labels"][i] for i in ids))}
        out = {"run": a.run, "method": labels["method"], "categories": labels["categories"], **res}
        (ev / "error_audit.json").write_text(json.dumps(out, indent=2))
        print(json.dumps(out, indent=2))
        return

    conf = json.loads((ev / "threshold.json").read_text())["conf"]
    geometry = "hbb" if "hbb" in a.run else "obb"
    raws = pickle.loads((ev / "test_raw.pkl").read_bytes())["raws"]
    full = {sid: (p, g, c) for sid, p, g, c, _ in load_split("test")}
    items = {sid: (p, g[c == 0]) for sid, (p, g, c) in full.items()}
    fps, fns = [], []
    for sid in sorted(raws):
        dets = [d for d in merge(raws[sid], conf)[0] if d.cls == 0]
        polys = np.array([d.poly for d in dets]).reshape(-1, 4, 2)
        gt = items[sid][1]
        tp, gt_of = greedy_match(iou_matrix(polys, gt, geometry), 0.5)
        fps += [(sid, polys[k], dets[k].conf) for k in np.flatnonzero(~tp)]
        fns += [(sid, gt[k], None) for k in np.setdiff1d(np.arange(len(gt)), gt_of[gt_of >= 0])]
    rng = np.random.default_rng(0)
    pick = {"FP": [fps[i] for i in sorted(rng.choice(len(fps), min(N_FP, len(fps)), replace=False))],
            "FN": [fns[i] for i in sorted(rng.choice(len(fns), min(N_FN, len(fns)), replace=False))]}
    fig.mkdir(parents=True, exist_ok=True)
    cache, rows = {}, []
    for kind, lst in pick.items():
        crops, ids = [], []
        for k, (sid, poly, c) in enumerate(lst):
            if sid not in cache:
                cache[sid] = cv2.imread(str(items[sid][0]))
            cid = f"{kind}{k:02d}"
            g, gc = full[sid][1], full[sid][2]
            crops.append(crop(cache[sid], poly, (0, 0, 255) if kind == "FP" else (0, 160, 255), g[gc == 0], g[gc == 1]))
            ids.append(cid)
            rows.append({"id": cid, "kind": kind, "scene": sid, "cx": round(float(poly[:, 0].mean()), 1),
                         "cy": round(float(poly[:, 1].mean()), 1), "conf": "" if c is None else round(float(c), 3)})
        for s in range(0, len(crops), PER_SHEET):
            cv2.imwrite(str(fig / f"{kind.lower()}_sheet_{s // PER_SHEET + 1}.jpg"),
                        sheet(crops[s:s + PER_SHEET], ids[s:s + PER_SHEET]), [cv2.IMWRITE_JPEG_QUALITY, 92])
    with open(fig / "crops.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"{len(fps)} FP and {len(fns)} FN in total; sampled {len(pick['FP'])} / {len(pick['FN'])}; sheets in {fig}")


if __name__ == "__main__":
    main()
