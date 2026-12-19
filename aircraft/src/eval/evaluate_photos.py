"""Camera-photo evaluation on Open Images (see src/data/prepare_openimages.py for how the set is built).

Same metric code as the satellite evaluation (evaluate_scenes.py): horizontal-box IoU, greedy matching at IoU 0.5,
101-point AP, and per-image counting (MAE, MAPE, exact count, within 10%).

Selection, on the VAL photos only:
  1. for every candidate (COCO YOLO26 n/s/m/l/x, and our fine-tuned x "ftx" once trained,  x  input size) and
     extra-NMS option, the threshold that maximises F1;
  2. the candidate with the lowest val counting MAE (ties: higher F1) becomes the website's photo model.
The TEST photos are then evaluated once with those fixed settings (`--split test`).

  .venv/bin/python src/eval/evaluate_photos.py --split val
  .venv/bin/python src/eval/evaluate_photos.py --split test
  .venv/bin/python src/eval/evaluate_photos.py --split val --satellite b1_obb   # cross-domain: satellite model on photos
Outputs: results/eval/photo/{selection.json, <split>_metrics.json, <split>_per_image.csv, candidates_<split>.csv}
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "src/eval"))
from evaluate_scenes import THRESHOLDS, ap_101, counting, greedy_match, iou_matrix  # noqa: E402
from inference.photo import fuse_scales, infer_photo, select  # noqa: E402
from inference.tiled import RawScene  # noqa: E402

OUT = ROOT / "results/eval/photo"
# candidate models: COCO YOLO26 sizes as published, plus our fine-tuned X (src/kaggle/make_photo_notebook.py) once
# its weights exist. "ftx" = YOLO26x fine-tuned on Open Images *train* airplane photos (never on val or test photos).
FINETUNED = {"ftx": "runs/photo_ft_x/weights/best.pt"}
SIZES = ["n", "s", "m", "l", "x"] + [k for k, v in FINETUNED.items() if (ROOT / v).exists()]


def weights_for(size: str) -> str:
    """Path (relative to the project) of a candidate's weights."""
    return FINETUNED.get(size, f"weights/pretrained/yolo26{size}.pt")
IMGSZ = [640, 1024, 1280, 1600]
NMS = [None, 0.7, 0.5]
FUSE_PAIRS = [(640, 1024), (640, 1280), (640, 1600)]   # multi-scale candidates (built from the cached single-size runs)
FUSE_IOU = [0.5, 0.7]
MAX_PX = [128, 192, 256, 384]   # largest aircraft (input px) taken from the upscaled pass
IOUS = np.linspace(0.5, 0.95, 10)


def load(split: str) -> list[dict]:
    """Images with airplane boxes only; images that also contain other aircraft (helicopter, glider...) are left out
    so that the true count is unambiguous."""
    items = json.loads((ROOT / f"data/openimages/{split}.json").read_text())
    out = []
    for it in items:
        if it["ignore_norm"]:
            continue
        p = ROOT / it["path"]
        im = cv2.imread(str(p), cv2.IMREAD_REDUCED_GRAYSCALE_4)
        if im is None:
            continue
        h, w = cv2.imread(str(p)).shape[:2]
        b = np.array(it["boxes_norm"]) * [w, h, w, h]
        gt = np.stack([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], 1)
        out.append({"id": it["id"], "path": p, "gt": gt, "w": w, "h": h})
    return out


def raws_for(name: str, split: str, items: list[dict], fn, refresh=False) -> dict:
    cache = OUT / "raw" / f"{name}_{split}.pkl"
    if cache.exists() and not refresh:
        return pickle.loads(cache.read_bytes())
    raws = {}
    for k, it in enumerate(items):
        raws[it["id"]] = fn(cv2.imread(str(it["path"])))
        print(f"\r{name} {split}: {k + 1}/{len(items)}", end="", flush=True)
    print()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(raws))
    return raws


def cand_raws(size: str, imgsz, split: str, items: list[dict], device: str, fuse_iou: float | None = None,
              max_px: float | None = None) -> dict:
    """Raw detections of one candidate; a tuple `imgsz` = multi-scale fusion of the cached single-size runs."""
    sizes = [imgsz] if isinstance(imgsz, int) else list(imgsz)
    per = [raws_for(f"yolo26{size}_{z}", split, items, _lazy(size, z, device)) for z in sizes]
    if len(per) == 1:
        return per[0]
    out = {}
    for k in per[0]:
        rs = [r[k] for r in per]
        polys, c = fuse_scales([(r.polys, r.confs, z / max(r.width, r.height)) for r, z in zip(rs, sizes)],
                               fuse_iou, max_px)
        ms = sum(r.model_ms for r in rs)
        out[k] = RawScene(polys=polys, confs=c, border=np.zeros(len(c), bool), width=rs[0].width, height=rs[0].height,
                          n_tiles=len(rs), model_ms=ms, total_ms=ms)
    return out


class _lazy:
    """Loads the model only if the cache is missing."""
    def __init__(self, size, imgsz, device):
        self.args, self.fn = (size, imgsz, device), None

    def __call__(self, img):
        if self.fn is None:
            self.fn = photo_fn(*self.args)
        return self.fn(img)


def evaluate(raws: dict, items: list[dict], conf: float, nms, selector, with_ap=False, subset=None) -> tuple[dict, list]:
    tp50 = n_pred = n_gt = 0
    gc, pc, rows = [], [], []
    ap_tp, ap_conf = {t: [] for t in IOUS}, []
    for it in items:
        if subset is not None and not subset(it):
            continue
        raw, gt = raws[it["id"]], it["gt"]
        dets = selector(raw, conf, nms)
        polys = np.array([d.poly for d in dets]).reshape(-1, 4, 2)
        tp, _ = greedy_match(iou_matrix(polys, gt, "hbb"), 0.5)
        tp50 += int(tp.sum()); n_pred += len(dets); n_gt += len(gt)
        gc.append(len(gt)); pc.append(len(dets))
        rows.append({"image": it["id"], "gt": len(gt), "pred": len(dets), "error": len(dets) - len(gt),
                     "tp50": int(tp.sum()), "model_ms": round(raw.model_ms, 1)})
        if with_ap:
            dl = selector(raw, 0.0, nms)
            iou_l = iou_matrix(np.array([d.poly for d in dl]).reshape(-1, 4, 2), gt, "hbb")
            for t in IOUS:
                ap_tp[t].append(greedy_match(iou_l, t)[0])
            ap_conf.append(np.array([d.conf for d in dl]))
    p = tp50 / n_pred if n_pred else 0.0
    r = tp50 / n_gt if n_gt else 0.0
    m = {"conf": conf, "extra_nms": nms, "images": len(gc), "gt_objects": n_gt, "pred_objects": n_pred, "TP@0.5": tp50,
         "precision": p, "recall": r, "F1": 2 * p * r / (p + r) if p + r else 0.0,
         "counting": counting(np.array(pc), np.array(gc)),
         "median_model_ms": float(np.median([x["model_ms"] for x in rows])) if rows else None}
    if with_ap:
        c = np.concatenate(ap_conf)
        aps = [ap_101(np.concatenate(ap_tp[t]), c, n_gt) for t in IOUS]
        m["mAP50"], m["mAP50_95"] = aps[0], float(np.mean(aps))
    return m, rows


def photo_fn(size: str, imgsz: int, device: str):
    from ultralytics import YOLO
    model = YOLO(str(ROOT / weights_for(size)))
    infer_photo(model, np.full((640, 640, 3), 114, np.uint8), imgsz=imgsz, device=device)  # warm-up
    return lambda img: infer_photo(model, img, imgsz=imgsz, device=device)


def satellite_fn(run: str, device: str):
    from evaluate_scenes import load_model
    from inference.tiled import infer_raw
    model = load_model(run)
    return lambda img: infer_raw(model, img, conf=0.01, device=device)


def sat_selector(raw, conf, nms):
    from inference.tiled import merge
    return merge(raw, conf)[0]


def sweep(raws, items, selector, nms):
    best = None
    for t in THRESHOLDS:
        m, _ = evaluate(raws, items, float(t), nms, selector)
        if best is None or m["F1"] > best["F1"]:
            best = m
    return best


def report(m: dict) -> str:
    c = m["counting"]
    return (f"P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['F1']:.3f} | MAE {c['MAE']:.2f} MAPE {c['MAPE_%']:.1f}% "
            f"exact {c['exact_count_acc_%']:.1f}% | {m['images']} img, {m['gt_objects']} aircraft")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--satellite", help="evaluate a trained satellite run on the photos instead (cross-domain)")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--sizes", default=",".join(SIZES))
    ap.add_argument("--imgsz", default=",".join(map(str, IMGSZ)))
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    items = load(a.split)
    many = lambda it: len(it["gt"]) >= 3  # noqa: E731
    print(f"{a.split}: {len(items)} photos, {sum(len(i['gt']) for i in items)} aircraft, "
          f"{sum(many(i) for i in items)} photos with >=3 aircraft")

    if a.satellite:  # cross-domain reference: the satellite model at its own DOTA-val threshold
        thr = json.loads((ROOT / f"results/eval/{a.satellite}/threshold.json").read_text())["conf"]
        raws = raws_for(f"sat_{a.satellite}", a.split, items, satellite_fn(a.satellite, a.device))
        m, _ = evaluate(raws, items, thr, None, sat_selector, with_ap=True)
        m3, _ = evaluate(raws, items, thr, None, sat_selector, subset=many)
        print(a.satellite, report(m), "\n  >=3:", report(m3))
        (OUT / f"sat_{a.satellite}_{a.split}_metrics.json").write_text(json.dumps({"all": m, "ge3": m3}, indent=1))
        return

    if a.split == "val":
        table = []
        for size in a.sizes.split(","):
            for imgsz in map(int, a.imgsz.split(",")):
                name = f"yolo26{size}_{imgsz}"
                raws = cand_raws(size, imgsz, "val", items, a.device)
                for nms in NMS:
                    m = sweep(raws, items, select, nms)
                    table.append({"candidate": name, "size": size, "imgsz": imgsz, "fuse_iou": None, "max_px": None,
                                  "extra_nms": nms, "conf": m["conf"],
                                  "P": m["precision"], "R": m["recall"], "F1": m["F1"], "MAE": m["counting"]["MAE"],
                                  "exact_%": m["counting"]["exact_count_acc_%"], "median_ms": m["median_model_ms"]})
                    print(f"{name:16s} nms={nms} conf={m['conf']:.2f} {report(m)}")
            for pair in FUSE_PAIRS:
                if not set(pair) <= set(map(int, a.imgsz.split(","))):
                    continue
                for fi, mp in [(fi, mp) for fi in FUSE_IOU for mp in MAX_PX]:
                    name = f"yolo26{size}_{pair[0]}+{pair[1]}_f{fi}_m{mp}"
                    m = sweep(cand_raws(size, pair, "val", items, a.device, fi, mp), items, select, None)
                    table.append({"candidate": name, "size": size, "imgsz": list(pair), "fuse_iou": fi, "max_px": mp,
                                  "extra_nms": None,
                                  "conf": m["conf"], "P": m["precision"], "R": m["recall"], "F1": m["F1"],
                                  "MAE": m["counting"]["MAE"], "exact_%": m["counting"]["exact_count_acc_%"],
                                  "median_ms": m["median_model_ms"]})
                    print(f"{name:16s} conf={m['conf']:.2f} {report(m)}")
        with open(OUT / "candidates_val.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader(); w.writerows(table)
        best = min(table, key=lambda r: (round(r["MAE"], 4), -r["F1"]))
        sel = {"rule": "lowest val count MAE (ties: higher F1); threshold = max F1 on val",
               "size": best["size"], "imgsz": best["imgsz"], "fuse_iou": best["fuse_iou"], "max_px": best["max_px"],
               "extra_nms": best["extra_nms"],
               "conf": best["conf"], "val_MAE": best["MAE"], "val_F1": best["F1"],
               "weights": weights_for(best["size"]), "chosen_at": time.strftime("%Y-%m-%d %H:%M")}
        (OUT / "selection.json").write_text(json.dumps(sel, indent=1))
        print("SELECTED", sel)
    sel = json.loads((OUT / "selection.json").read_text())
    name = f"yolo26{sel['size']}_{sel['imgsz']}"
    raws = cand_raws(sel["size"], sel["imgsz"] if isinstance(sel["imgsz"], int) else tuple(sel["imgsz"]), a.split, items,
                     a.device, sel.get("fuse_iou"), sel.get("max_px"))
    m, rows = evaluate(raws, items, sel["conf"], sel["extra_nms"], select, with_ap=True)
    m3, _ = evaluate(raws, items, sel["conf"], sel["extra_nms"], select, subset=many)
    print(a.split, name, report(m), f"mAP50 {m['mAP50']:.3f} mAP50-95 {m['mAP50_95']:.3f}\n  >=3 aircraft:", report(m3))
    (OUT / f"{a.split}_metrics.json").write_text(json.dumps({"selection": sel, "all": m, "ge3": m3}, indent=1))
    with open(OUT / f"{a.split}_per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
