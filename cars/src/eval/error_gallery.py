"""Error gallery: where a model's count goes wrong on the TEST scenes (uses the cached raw detections).

Cars only (class 0), matched class-aware as in evaluate_scenes.py. Colours: green = car ground truth matched (true
positive), red = false-positive car (car prediction with no car label at IoU 0.5), orange = missed car (false
negative, ground-truth polygon), blue = large-vehicle prediction (not counted), white text = confidence.
Works on splits with boxes (val, test, carpk, pucpr); COWC has counts only.
For each selected scene the full scene (downscaled) and zoomed crops centred on errors are saved.

  python src/eval/error_gallery.py --run b1_obb            -> results/figures/gallery_<run>/*.jpg
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/eval"))
from evaluate_scenes import greedy_match, iou_matrix, load_split  # noqa: E402
from inference.tiled import merge  # noqa: E402

GREEN, RED, ORANGE, BLUE = (60, 200, 60), (40, 40, 230), (0, 150, 255), (230, 140, 40)


def draw(img, polys, colour, t=2, confs=None):
    for k, p in enumerate(polys):
        cv2.polylines(img, [p.round().astype(np.int32)], True, colour, t, cv2.LINE_AA)
        if confs is not None:
            x, y = p.min(0).astype(int)
            cv2.putText(img, f"{confs[k]:.2f}", (x, max(y - 3, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1,
                        cv2.LINE_AA)


def crop_around(img, centre, size=512):
    h, w = img.shape[:2]
    x0 = int(np.clip(centre[0] - size // 2, 0, max(w - size, 0)))
    y0 = int(np.clip(centre[1] - size // 2, 0, max(h - size, 0)))
    c = img[y0:y0 + size, x0:x0 + size]
    out = np.full((size, size, 3), 40, np.uint8)
    out[:c.shape[0], :c.shape[1]] = c
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--scenes", type=int, default=6)
    a = ap.parse_args()
    ev = ROOT / "results/eval" / a.run
    conf = json.loads((ev / "threshold.json").read_text())["conf"]
    geometry = "hbb" if ("hbb" in a.run or a.split in ("carpk", "pucpr")) else "obb"
    raws = pickle.loads((ev / f"{a.split}_raw.pkl").read_bytes())["raws"]
    items = {sid: (p, g, c) for sid, p, g, c, _ in load_split(a.split)}
    if next(iter(items.values()))[1] is None:
        sys.exit(f"{a.split} has counts only, no boxes: no gallery")
    out = ROOT / "results/figures" / f"gallery_{a.run}"
    out.mkdir(parents=True, exist_ok=True)

    scored = []
    for sid, raw in raws.items():
        dets, _ = merge(raw, conf)
        large = np.array([d.poly for d in dets if d.cls != 0]).reshape(-1, 4, 2)
        dets = [d for d in dets if d.cls == 0]
        polys = np.array([d.poly for d in dets]).reshape(-1, 4, 2)
        gt = items[sid][1][items[sid][2] == 0]
        if geometry == "hbb":
            gt = np.stack([np.stack([gt[:, :, 0].min(1), gt[:, :, 1].min(1)], 1),
                           np.stack([gt[:, :, 0].max(1), gt[:, :, 1].min(1)], 1),
                           np.stack([gt[:, :, 0].max(1), gt[:, :, 1].max(1)], 1),
                           np.stack([gt[:, :, 0].min(1), gt[:, :, 1].max(1)], 1)], 1)
        tp, gt_of = greedy_match(iou_matrix(polys, gt, geometry), 0.5)
        fn = np.setdiff1d(np.arange(len(gt)), gt_of[gt_of >= 0])
        scored.append((sid, polys, np.array([d.conf for d in dets]), tp, gt, fn, large))

    # the scenes with the most errors (FP + FN), which are the informative ones
    scored.sort(key=lambda s: -((~s[3]).sum() + len(s[5])))
    summary = []
    for sid, polys, confs, tp, gt, fn, large in scored[:a.scenes]:
        img = cv2.imread(str(items[sid][0]))
        draw(img, large, BLUE, 2)
        draw(img, gt[np.setdiff1d(np.arange(len(gt)), fn)], GREEN, 2)
        draw(img, gt[fn], ORANGE, 3)
        draw(img, polys[~tp], RED, 3, confs[~tp])
        h, w = img.shape[:2]
        s = 1600 / max(h, w)
        full = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else img
        cv2.imwrite(str(out / f"{sid}_full.jpg"), full, [cv2.IMWRITE_JPEG_QUALITY, 88])
        centres = [p.mean(0) for p in polys[~tp]] + [g.mean(0) for g in gt[fn]]
        crops = []
        taken = []
        for c in centres:
            if all(np.linalg.norm(c - t) > 400 for t in taken):
                taken.append(c)
                crops.append(crop_around(img, c))
            if len(crops) == 3:
                break
        if crops:
            cv2.imwrite(str(out / f"{sid}_errors.jpg"), np.hstack(crops), [cv2.IMWRITE_JPEG_QUALITY, 90])
        summary.append({"scene": sid, "gt_cars": len(gt), "pred_cars": len(polys), "TP": int(tp.sum()),
                        "FP": int((~tp).sum()), "FN": int(len(fn)), "large_pred": len(large)})
    (out / "summary.json").write_text(json.dumps({"run": a.run, "split": a.split, "conf": conf,
                                                 "legend": "green=matched car, orange=missed car, red=false-positive car, blue=large vehicle",
                                                 "scenes": summary}, indent=2))
    for s in summary:
        print(s)


if __name__ == "__main__":
    main()
