"""Full-scene evaluation: detection (P, R, F1, mAP@0.5, mAP@0.5:0.95) and counting (MAE, RMSE, MAPE, exact-count).

Protocol (fixed before looking at any test number):
  * Whole scenes, not tiles: every scene goes through the same tiled inference + count-aware merge as the website
    (src/inference/tiled.py), so the metrics describe what a user actually gets.
  * Raw tile detections are produced once at conf 0.01 and cached; the merge is re-run for each threshold.
  * AP: all merged detections at conf 0.01, ranked by confidence over the whole split, greedy matching per scene at
    IoU 0.50, 0.55, ..., 0.95, 101-point interpolation (Ultralytics `compute_ap`, the same as during training).
  * Operating threshold for P/R/F1 and counting: the confidence that maximises F1@0.5 on the VAL scenes. It is saved
    by `--split val` and only then read by `--split test`/`hrplanes`; the test split never influences any choice.
  * Ground truth: every DOTA `plane` object, including those flagged `difficult` (81 of 2,531 test objects); no
    object is ignored, which is the stricter choice for counting.
  * Geometry: oriented models are matched with exact polygon IoU against the oriented ground truth ("obb").
    "hbb" matches the axis-aligned enclosing boxes of predictions and ground truth: used for the horizontal model,
    for HRPlanesv2 (horizontal labels only), and to compare oriented and horizontal models on equal terms.

Usage
  python src/eval/evaluate_scenes.py --run b1_obb --split val      # infer, sweep thresholds, save threshold
  python src/eval/evaluate_scenes.py --run b1_obb --split test     # uses the val threshold
  python src/eval/evaluate_scenes.py --run b1_obb --split hrplanes # external dataset, horizontal geometry
Outputs: results/eval/<run>/{<split>_raw.pkl, <split>_metrics.json, <split>_per_scene.csv, threshold.json}
"""
from __future__ import annotations

import argparse
import csv
import json
import pickle
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from inference.tiled import RawScene, infer_raw, merge  # noqa: E402

SCENES = ROOT / "data/processed/aircraft_dota/scenes"
HRPLANES = ROOT / "data/raw/hrplanesv2/test"
OUT = ROOT / "results/eval"
IOUS = np.linspace(0.5, 0.95, 10)
SIZE_BINS = [(0, 32, "<32 px"), (32, 96, "32-96 px"), (96, 1e9, ">96 px")]
THRESHOLDS = np.round(np.arange(0.05, 0.91, 0.05), 2)


# ----------------------------------------------------------------------------- ground truth
def load_split(split: str) -> list[tuple[str, Path, np.ndarray]]:
    """[(scene id, image path, gt polygons N x 4 x 2)]"""
    items = []
    if split == "hrplanes":
        for img in sorted(HRPLANES.glob("*.jpg")):
            h, w = cv2.imread(str(img), cv2.IMREAD_REDUCED_GRAYSCALE_2).shape[:2]
            h, w = h * 2, w * 2
            rows = [r.split() for r in img.with_suffix(".txt").read_text().splitlines() if r.strip()]
            b = np.array([[float(v) for v in r[1:5]] for r in rows]).reshape(-1, 4)
            x1, y1 = (b[:, 0] - b[:, 2] / 2) * w, (b[:, 1] - b[:, 3] / 2) * h
            x2, y2 = (b[:, 0] + b[:, 2] / 2) * w, (b[:, 1] + b[:, 3] / 2) * h
            polys = np.stack([np.stack([x1, y1], 1), np.stack([x2, y1], 1), np.stack([x2, y2], 1),
                              np.stack([x1, y2], 1)], 1)
            items.append((img.stem, img, polys))
        return items
    d = SCENES / split
    for lab in sorted((d / "labels").glob("*.txt")):
        rows = [r.split() for r in lab.read_text().splitlines() if r.strip()]
        rows = [r for r in rows if len(r) >= 9 and r[8] == "plane"]
        polys = np.array([[float(v) for v in r[:8]] for r in rows], np.float64).reshape(-1, 4, 2)
        imgs = list((d / "images").glob(lab.stem + ".*"))
        items.append((lab.stem, imgs[0], polys))
    return items


# ----------------------------------------------------------------------------- matching
def _aabb(p: np.ndarray) -> np.ndarray:
    return np.concatenate([p.min(1), p.max(1)], 1) if len(p) else np.zeros((0, 4))


def iou_matrix(pred: np.ndarray, gt: np.ndarray, geometry: str) -> np.ndarray:
    """IoU between N predicted and M ground-truth quadrilaterals (N x M)."""
    a, b = _aabb(pred), _aabb(gt)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    if geometry == "hbb":
        area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
        area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        return inter / np.maximum(area_a[:, None] + area_b[None] - inter, 1e-9)
    out = np.zeros((len(a), len(b)))
    pp = [Polygon(p).buffer(0) for p in pred]
    gp = [Polygon(g).buffer(0) for g in gt]
    for i, j in zip(*np.nonzero(inter > 0)):  # exact polygon IoU only where the enclosing boxes overlap
        it = pp[i].intersection(gp[j]).area
        if it > 0:
            out[i, j] = it / (pp[i].area + gp[j].area - it)
    return out


def greedy_match(iou: np.ndarray, thr: float) -> tuple[np.ndarray, np.ndarray]:
    """Predictions (rows) are in descending confidence. Returns (tp flag per prediction, matched gt index or -1)."""
    tp = np.zeros(iou.shape[0], bool)
    gt_of = np.full(iou.shape[0], -1)
    used = np.zeros(iou.shape[1], bool)
    for i in range(iou.shape[0]):
        if iou.shape[1] == 0:
            break
        cand = np.where(~used & (iou[i] >= thr))[0]
        if len(cand):
            j = cand[np.argmax(iou[i, cand])]
            used[j] = True
            tp[i] = True
            gt_of[i] = j
    return tp, gt_of


def gt_size(polys: np.ndarray) -> np.ndarray:
    """Aircraft length: longest side of the quadrilateral, px."""
    e = np.linalg.norm(polys - np.roll(polys, -1, axis=1), axis=2)
    return e.max(1) if len(polys) else np.zeros(0)


# ----------------------------------------------------------------------------- metrics
def ap_101(tp: np.ndarray, conf: np.ndarray, n_gt: int) -> float:
    from ultralytics.utils.metrics import compute_ap
    if n_gt == 0 or len(tp) == 0:
        return 0.0
    o = np.argsort(-conf, kind="stable")
    ctp = np.cumsum(tp[o])
    recall = ctp / n_gt
    precision = ctp / np.arange(1, len(tp) + 1)
    return float(compute_ap(recall, precision)[0])


def counting(pred_counts: np.ndarray, gt_counts: np.ndarray) -> dict:
    e = pred_counts - gt_counts
    pos = gt_counts > 0
    return {
        "MAE": float(np.abs(e).mean()),
        "RMSE": float(np.sqrt((e ** 2).mean())),
        "MAPE_%": float((np.abs(e[pos]) / gt_counts[pos]).mean() * 100) if pos.any() else None,
        "exact_count_acc_%": float((e == 0).mean() * 100),
        "within_10pct_acc_%": float((np.abs(e[pos]) <= 0.1 * gt_counts[pos]).mean() * 100) if pos.any() else None,
        "mean_signed_error": float(e.mean()),
        "total_pred": int(pred_counts.sum()), "total_gt": int(gt_counts.sum()),
    }


def evaluate(raws: dict, gts: dict, conf: float, geometry: str, border_mode: str = "fallback",
             with_ap: bool = True) -> tuple[dict, list[dict]]:
    tp50, n_pred, n_gt = 0, 0, 0
    rows, gt_counts, pred_counts = [], [], []
    size_hit = {b[2]: [0, 0] for b in SIZE_BINS}
    ap_tp = {t: [] for t in IOUS}
    ap_conf = []
    for sid, raw in raws.items():
        gt = gts[sid]
        dets, restored = merge(raw, conf, border_mode=border_mode)
        polys = np.array([d.poly for d in dets]).reshape(-1, 4, 2)
        iou = iou_matrix(polys, gt, geometry)
        tp, gt_of = greedy_match(iou, 0.5)
        tp50 += int(tp.sum())
        n_pred += len(dets)
        n_gt += len(gt)
        sizes = gt_size(gt)
        hit = np.zeros(len(gt), bool)
        hit[gt_of[gt_of >= 0]] = True
        for lo, hi, name in SIZE_BINS:
            m = (sizes >= lo) & (sizes < hi)
            size_hit[name][0] += int(hit[m].sum())
            size_hit[name][1] += int(m.sum())
        gt_counts.append(len(gt))
        pred_counts.append(len(dets))
        rows.append({"scene": sid, "width": raw.width, "height": raw.height, "tiles": raw.n_tiles,
                     "gt": len(gt), "pred": len(dets), "error": len(dets) - len(gt), "tp50": int(tp.sum()),
                     "border_restored": restored, "model_ms": round(raw.model_ms, 1),
                     "total_ms": round(raw.total_ms, 1)})
        if with_ap:  # ranking over all detections at the inference floor
            dl, _ = merge(raw, float(raw.confs.min()) if len(raw.confs) else 0.0, border_mode=border_mode)
            pl = np.array([d.poly for d in dl]).reshape(-1, 4, 2)
            iou_l = iou_matrix(pl, gt, geometry)
            for t in IOUS:
                ap_tp[t].append(greedy_match(iou_l, t)[0])
            ap_conf.append(np.array([d.conf for d in dl]))
    p = tp50 / n_pred if n_pred else 0.0
    r = tp50 / n_gt if n_gt else 0.0
    m = {"conf": conf, "geometry": geometry, "border_mode": border_mode, "scenes": len(raws),
         "gt_objects": n_gt, "pred_objects": n_pred, "TP@0.5": tp50,
         "precision": p, "recall": r, "F1": 2 * p * r / (p + r) if p + r else 0.0,
         "recall_by_size": {k: (v[0] / v[1] if v[1] else None, v[1]) for k, v in size_hit.items()},
         "counting": counting(np.array(pred_counts), np.array(gt_counts))}
    if with_ap:
        c = np.concatenate(ap_conf) if ap_conf else np.zeros(0)
        aps = [ap_101(np.concatenate(ap_tp[t]) if ap_tp[t] else np.zeros(0, bool), c, n_gt) for t in IOUS]
        m["mAP50"], m["mAP50_95"] = aps[0], float(np.mean(aps))
    return m, rows


# ----------------------------------------------------------------------------- inference
def load_model(run: str, weights: str | None = None):
    from models.mrc import register
    register()
    from ultralytics import YOLO
    if weights is None:
        return YOLO(str(ROOT / "runs" / run / "weights/best.pt"))
    return YOLO(weights, task="detect" if "hbb" in run else "obb")


def get_raws(run: str, split: str, items, device: str, refresh: bool, out: Path,
             weights: str | None = None, scale: float = 1.0, name: str | None = None,
             tta: bool = False) -> tuple[dict, dict]:
    cache = out / f"{name or split}_raw.pkl"
    if cache.exists() and not refresh:
        blob = pickle.loads(cache.read_bytes())
        return blob["raws"], blob["meta"]
    model = load_model(run, weights)
    batch = 4 if weights is None or weights.endswith(".pt") else 1  # exported models have a fixed batch of 1
    warm = np.full((1024, 1024, 3), 114, np.uint8)
    floor = 0.04 if tta else 0.01  # TTA: per-view floor is floor/4 = 0.01, the same as without TTA
    infer_raw(model, warm, device=device, batch=batch)  # warm-up (graph build), excluded from timings
    raws = {}
    t0 = time.time()
    for k, (sid, img_path, _) in enumerate(items):
        img = cv2.imread(str(img_path))
        if scale != 1.0:  # post-hoc scale-sensitivity analysis: infer on a resized image, map boxes back
            h0, w0 = img.shape[:2]
            img = cv2.resize(img, (round(w0 * scale), round(h0 * scale)), interpolation=cv2.INTER_AREA)
            r = infer_raw(model, img, device=device, batch=batch, conf=floor, tta=tta)
            r.polys = r.polys / scale
            r.width, r.height = w0, h0
            raws[sid] = r
        else:
            raws[sid] = infer_raw(model, img, device=device, batch=batch, conf=floor, tta=tta)
        print(f"\r{split}: {k + 1}/{len(items)} scenes", end="", flush=True)
    print()
    meta = {"device": device, "machine": platform.platform(), "processor": platform.processor(),
            "wall_s": round(time.time() - t0, 1), "inference_conf_floor": floor, "tta": tta, "tile": 1024, "overlap": 256,
            "batch": batch, "weights": weights or f"runs/{run}/weights/best.pt", "input_scale": scale}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps({"raws": raws, "meta": meta}))
    return raws, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", required=True, choices=["val", "test", "hrplanes"])
    ap.add_argument("--geometry", choices=["obb", "hbb"], default=None)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--refresh", action="store_true", help="re-run inference instead of using the cache")
    ap.add_argument("--weights", default=None, help="exported model (Core ML / ONNX) of --run; uses the run's val threshold")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="post-hoc analysis only: resize images by this factor before inference (HRPlanesv2)")
    ap.add_argument("--calibrate", action="store_true",
                    help="with --weights and --split val: choose this exported model's own threshold on val")
    ap.add_argument("--tta", action="store_true",
                    help="flip test-time augmentation with voting; results under <run>/tta/ with their own val threshold")
    ap.add_argument("--tag", default=None, help="sub-folder name for an exported model's results, e.g. coreml_fp16")
    a = ap.parse_args()
    if a.weights and not a.tag:
        sys.exit("--weights needs --tag")
    if a.tta:
        a.tag = a.tag or "tta"

    is_hbb_model = "hbb" in a.run
    geometry = a.geometry or ("hbb" if (is_hbb_model or a.split == "hrplanes") else "obb")
    items = load_split(a.split)
    gts = {sid: g for sid, _, g in items}
    out = OUT / a.run / a.tag if a.tag else OUT / a.run
    name = a.split if a.scale == 1.0 else f"{a.split}_scale{a.scale:g}"
    raws, meta = get_raws(a.run, a.split, items, a.device, a.refresh, out, a.weights, a.scale, name, a.tta)
    # Exported graphs (Core ML / ONNX) score slightly higher than the PyTorch predict path (measured: +0.02-0.03),
    # and TTA averages scores, so each variant gets its OWN threshold chosen on val (`--split val --calibrate`).
    # Without a variant threshold the PyTorch model's threshold is used.
    own = out / "threshold.json"
    thr_file = own if (a.tta or (a.tag and own.exists()) or a.calibrate) else OUT / a.run / "threshold.json"

    if a.split == "val" and (not a.weights or a.calibrate):
        sweep = []
        for t in THRESHOLDS:
            m, _ = evaluate(raws, gts, float(t), geometry, with_ap=False)
            sweep.append({"conf": float(t), "P": m["precision"], "R": m["recall"], "F1": m["F1"],
                          "count_MAE": m["counting"]["MAE"]})
        best = max(sweep, key=lambda s: (s["F1"], -s["conf"]))
        # border handling ablation at the chosen threshold (val only)
        border_ablation = {}
        for bm in ("drop", "keep", "fallback"):
            m, _ = evaluate(raws, gts, best["conf"], geometry, border_mode=bm, with_ap=False)
            border_ablation[bm] = {"F1": m["F1"], "count_MAE": m["counting"]["MAE"],
                                   "MAPE_%": m["counting"]["MAPE_%"], "pred": m["pred_objects"]}
        thr_file.write_text(json.dumps({"conf": best["conf"], "criterion": "max F1@0.5 on val scenes",
                                        "geometry": geometry, "sweep": sweep,
                                        "border_ablation_val": border_ablation}, indent=2))
        conf = best["conf"]
        print(f"val threshold (max F1): {conf}")
        print("border handling on val:", json.dumps(border_ablation, indent=1))
    else:
        if not thr_file.exists():
            sys.exit("No validation threshold yet: run --split val first (the test split never chooses it).")
        conf = json.loads(thr_file.read_text())["conf"]

    m, rows = evaluate(raws, gts, conf, geometry)
    ms_tile = np.array([r["model_ms"] / r["tiles"] for r in rows])
    m["timing"] = {**meta, "mean_scene_total_ms": float(np.mean([r["total_ms"] for r in rows])),
                   "mean_model_ms_per_tile": float(ms_tile.mean()), "tiles": int(sum(r["tiles"] for r in rows))}
    m["run"], m["split"], m["variant"] = a.run, a.split, a.tag or "pytorch_fp32"
    m["tta"] = a.tta
    suffix = "" if a.geometry is None else f"_{geometry}"
    m["input_scale"] = a.scale
    (out / f"{name}{suffix}_metrics.json").write_text(json.dumps(m, indent=2))
    with open(out / f"{name}{suffix}_per_scene.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    c = m["counting"]
    print(f"{a.run} {a.split} [{geometry}] conf={conf}: P={m['precision']:.4f} R={m['recall']:.4f} F1={m['F1']:.4f} "
          f"mAP50={m['mAP50']:.4f} mAP50-95={m['mAP50_95']:.4f} | count MAE={c['MAE']:.2f} RMSE={c['RMSE']:.2f} "
          f"MAPE={c['MAPE_%']:.2f}% exact={c['exact_count_acc_%']:.1f}% | {m['timing']['mean_model_ms_per_tile']:.1f} ms/tile")
    print("recall by size:", m["recall_by_size"])


if __name__ == "__main__":
    main()
