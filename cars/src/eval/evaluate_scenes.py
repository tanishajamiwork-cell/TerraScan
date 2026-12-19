"""Full-scene evaluation for cars: detection (P, R, F1, mAP@0.5, mAP@0.5:0.95) and counting (MAE, RMSE, MAPE, exact).

Adapted from Project 1. Protocol (fixed before looking at any test number):
  * Whole scenes, not tiles: every scene goes through the same tiled inference + count-aware merge as the website
    (src/inference/tiled.py), so the metrics describe what a user actually gets.
  * Raw tile detections are produced once at conf 0.01 and cached; the merge is re-run for each threshold.
  * Headline = class 0 "car" (DOTA small-vehicle). Car predictions are matched to car ground truth (class-aware).
    Secondary = "vehicles": every prediction against every vehicle label (car + large vehicle), class-agnostic.
  * AP: all merged car detections at the inference floor, ranked by confidence over the whole split, greedy
    matching per scene at IoU 0.50 ... 0.95, 101-point interpolation (Ultralytics `compute_ap`).
  * Operating threshold: the confidence that maximises car F1@0.5 on the VAL scenes. It is saved by `--split val`
    and only read by `--split test` / `cowc`; the test split never influences any choice.
  * Ground truth: every DOTA small-vehicle / large-vehicle object, including `difficult` ones (none ignored).
  * Geometry: oriented models use exact polygon IoU against oriented ground truth ("obb"); "hbb" uses the axis-aligned
    enclosing boxes of both (horizontal model; equal-terms comparison of oriented and horizontal models).
  * Dense car-park subset (fixed in Phase 4 before any evaluation): test scenes with >= 50 labelled cars.
  * COWC (external, Utah car parks): counts only, so only counting metrics (cars = class 0) are reported.

Usage
  python src/eval/evaluate_scenes.py --run b1_obb --split val      # infer, sweep thresholds, save threshold
  python src/eval/evaluate_scenes.py --run b1_obb --split test     # uses the val threshold
  python src/eval/evaluate_scenes.py --run b1_obb --split cowc     # external counting test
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

SCENES = ROOT / "data/processed/car_dota/scenes"
COWC = ROOT / "data/raw/cowc"
CARPK = ROOT / "data/raw/carpk"  # CARPK / PUCPR+ devkits (academic use; obtained by the user via the EULA)
OUT = ROOT / "results/eval"
IOUS = np.linspace(0.5, 0.95, 10)
SIZE_BINS = [(0, 24, "<24 px"), (24, 40, "24-40 px"), (40, 1e9, ">=40 px")]
THRESHOLDS = np.round(np.arange(0.05, 0.91, 0.05), 2)
DENSE_MIN_CARS = 50
GT_CLASS = {"small-vehicle": 0, "large-vehicle": 1}


# ----------------------------------------------------------------------------- ground truth
def load_split(split: str) -> list[tuple[str, Path, np.ndarray | None, np.ndarray | None, int]]:
    """[(scene id, image path, gt polygons N x 4 x 2 | None, gt classes N | None, gt car count)]"""
    items = []
    if split in ("carpk", "pucpr", "carpk_trainlots"):
        return load_carpk(split)
    if split == "cowc":
        for line in (COWC / "count_ground_truth.txt").read_text().splitlines():
            if line.strip():
                name, n = line.split()[:2]
                items.append((Path(name).stem, COWC / "testing_scenes" / name, None, None, int(n)))
        return sorted(items)
    d = SCENES / split
    for lab in sorted((d / "labels").glob("*.txt")):
        rows = [r.split() for r in lab.read_text().splitlines() if r.strip() and not r.startswith("gsd")]
        rows = [r for r in rows if len(r) >= 9 and r[8] in GT_CLASS]
        polys = np.array([[float(v) for v in r[:8]] for r in rows], np.float64).reshape(-1, 4, 2)
        cls = np.array([GT_CLASS[r[8]] for r in rows], np.int64)
        imgs = list((d / "images").glob(lab.stem + ".*"))
        items.append((lab.stem, imgs[0], polys, cls, int((cls == 0).sum())))
    return items


def load_carpk(split: str) -> list:
    """Official TEST list (CARPK: the held-out 4th car park, TPZ; PUCPR+: its test list). Never used for training.
    "carpk_trainlots" = CARPK's official TRAIN list (car parks GF1, GF2, NTU): used ONLY to choose an input scale
    factor for drone imagery (src/eval/carpk_scale.py), never to train weights and never mixed with the test car park.
    Devkit layout: <root>/data/{Images,Annotations,ImageSets/test.txt}; one car per annotation line,
    `x1 y1 x2 y2 [class]` in pixels (horizontal boxes). The layout is checked when the archive is unpacked."""
    key = "PUCPR" if split == "pucpr" else "CARPK"
    lst = "train.txt" if split == "carpk_trainlots" else "test.txt"
    sets = [p for p in CARPK.glob(f"*_devkit/data/ImageSets/{lst}") if p.parents[2].name.upper().startswith(key)]
    if not sets:
        sys.exit(f"{key} devkit not found under {CARPK} (needs .../data/ImageSets/test.txt)")
    data = sets[0].parent.parent
    items = []
    for sid in [l.strip() for l in sets[0].read_text().splitlines() if l.strip()]:
        img = next((data / "Images").glob(sid + ".*"))
        rows = [r.split() for r in (data / "Annotations" / f"{sid}.txt").read_text().splitlines() if r.strip()]
        b = np.array([[float(v) for v in r[:4]] for r in rows]).reshape(-1, 4)
        polys = np.stack([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], 1)
        items.append((sid, img, polys, np.zeros(len(b), np.int64), len(b)))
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
    """Vehicle length: longest side of the quadrilateral, px."""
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
        "scenes": int(len(e)),
        "MAE": float(np.abs(e).mean()) if len(e) else None,
        "RMSE": float(np.sqrt((e ** 2).mean())) if len(e) else None,
        "MAPE_%": float((np.abs(e[pos]) / gt_counts[pos]).mean() * 100) if pos.any() else None,
        "exact_count_acc_%": float((e == 0).mean() * 100) if len(e) else None,
        "within_10pct_acc_%": float((np.abs(e[pos]) <= 0.1 * gt_counts[pos]).mean() * 100) if pos.any() else None,
        "mean_signed_error": float(e.mean()) if len(e) else None,
        "total_pred": int(pred_counts.sum()), "total_gt": int(gt_counts.sum()),
        "total_error_%": float((pred_counts.sum() - gt_counts.sum()) / gt_counts.sum() * 100) if gt_counts.sum() else None,
    }


def _polys(dets) -> np.ndarray:
    return np.array([d.poly for d in dets]).reshape(-1, 4, 2)


def evaluate(raws: dict, items: list, conf: float, geometry: str, border_mode: str = "fallback",
             with_ap: bool = True) -> tuple[dict, list[dict]]:
    count_only = items[0][2] is None
    tp_car, tp_veh, n_pred_car, n_pred_veh, n_gt_car, n_gt_veh = 0, 0, 0, 0, 0, 0
    rows, gt_c, pr_c, gt_v, pr_v = [], [], [], [], []
    size_hit = {b[2]: [0, 0] for b in SIZE_BINS}
    ap_tp = {t: [] for t in IOUS}
    ap_conf = []
    for sid, _, gpoly, gcls, gt_cars in items:
        raw = raws[sid]
        dets, restored = merge(raw, conf, border_mode=border_mode)
        cars = [d for d in dets if d.cls == 0]
        row = {"scene": sid, "width": raw.width, "height": raw.height, "tiles": raw.n_tiles,
               "gt": gt_cars, "pred": len(cars), "error": len(cars) - gt_cars}
        gt_c.append(gt_cars)
        pr_c.append(len(cars))
        if not count_only:
            gcar = gpoly[gcls == 0]
            tp, gt_of = greedy_match(iou_matrix(_polys(cars), gcar, geometry), 0.5)
            tpv, _ = greedy_match(iou_matrix(_polys(dets), gpoly, geometry), 0.5)
            tp_car += int(tp.sum())
            tp_veh += int(tpv.sum())
            n_pred_car += len(cars)
            n_pred_veh += len(dets)
            n_gt_car += len(gcar)
            n_gt_veh += len(gpoly)
            gt_v.append(len(gpoly))
            pr_v.append(len(dets))
            sizes = gt_size(gcar)
            hit = np.zeros(len(gcar), bool)
            hit[gt_of[gt_of >= 0]] = True
            for lo, hi, name in SIZE_BINS:
                m = (sizes >= lo) & (sizes < hi)
                size_hit[name][0] += int(hit[m].sum())
                size_hit[name][1] += int(m.sum())
            row.update({"tp50": int(tp.sum()), "gt_vehicles": len(gpoly), "pred_vehicles": len(dets),
                        "tp50_vehicles": int(tpv.sum())})
            if with_ap:  # ranking over all car detections at the inference floor
                dl, _ = merge(raw, float(raw.confs.min()) if len(raw.confs) else 0.0, border_mode=border_mode)
                dl = [d for d in dl if d.cls == 0]
                iou_l = iou_matrix(_polys(dl), gcar, geometry)
                for t in IOUS:
                    ap_tp[t].append(greedy_match(iou_l, t)[0])
                ap_conf.append(np.array([d.conf for d in dl]))
        row.update({"large_pred": len(dets) - len(cars), "border_restored": restored,
                    "model_ms": round(raw.model_ms, 1), "total_ms": round(raw.total_ms, 1)})
        rows.append(row)
    gt_c, pr_c = np.array(gt_c), np.array(pr_c)
    m = {"conf": conf, "geometry": geometry, "border_mode": border_mode, "scenes": len(rows),
         "counting_cars": counting(pr_c, gt_c)}
    dense = gt_c >= DENSE_MIN_CARS
    if not count_only:
        m["counting_cars_dense_ge50"] = counting(pr_c[dense], gt_c[dense])
        m["counting_vehicles"] = counting(np.array(pr_v), np.array(gt_v))
        p = tp_car / n_pred_car if n_pred_car else 0.0
        r = tp_car / n_gt_car if n_gt_car else 0.0
        pv = tp_veh / n_pred_veh if n_pred_veh else 0.0
        rv = tp_veh / n_gt_veh if n_gt_veh else 0.0
        m.update({"gt_cars": n_gt_car, "pred_cars": n_pred_car, "TP@0.5": tp_car,
                  "precision": p, "recall": r, "F1": 2 * p * r / (p + r) if p + r else 0.0,
                  "vehicles_agnostic": {"precision": pv, "recall": rv, "F1": 2 * pv * rv / (pv + rv) if pv + rv else 0.0},
                  "recall_by_size": {k: (v[0] / v[1] if v[1] else None, v[1]) for k, v in size_hit.items()}})
        if with_ap:
            c = np.concatenate(ap_conf) if ap_conf else np.zeros(0)
            aps = [ap_101(np.concatenate(ap_tp[t]) if ap_tp[t] else np.zeros(0, bool), c, n_gt_car) for t in IOUS]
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
             tta: bool = False, predict_fn=None) -> tuple[dict, dict]:
    cache = out / f"{name or split}_raw.pkl"
    if cache.exists() and not refresh:
        blob = pickle.loads(cache.read_bytes())
        return blob["raws"], blob["meta"]
    model = None if predict_fn is not None else load_model(run, weights)
    batch = 4 if (weights is None or weights.endswith(".pt")) and predict_fn is None else 1
    warm = np.full((1024, 1024, 3), 114, np.uint8)
    floor = 0.04 if tta else 0.01  # TTA: per-view floor is floor/4 = 0.01, the same as without TTA
    infer_raw(model, warm, device=device, batch=batch, predict_fn=predict_fn)  # warm-up, excluded from timings
    raws = {}
    t0 = time.time()
    for k, (sid, img_path, *_rest) in enumerate(items):
        img = cv2.imread(str(img_path))  # BGR; COWC's alpha channel (all 255) is dropped
        if scale != 1.0:  # post-hoc scale-sensitivity analysis: infer on a resized image, map boxes back
            h0, w0 = img.shape[:2]
            img = cv2.resize(img, (round(w0 * scale), round(h0 * scale)), interpolation=cv2.INTER_AREA)
            r = infer_raw(model, img, device=device, batch=batch, conf=floor, tta=tta, predict_fn=predict_fn)
            r.polys = r.polys / scale
            r.width, r.height = w0, h0
            raws[sid] = r
        else:
            raws[sid] = infer_raw(model, img, device=device, batch=batch, conf=floor, tta=tta, predict_fn=predict_fn)
        print(f"\r{split}: {k + 1}/{len(items)} scenes", end="", flush=True)
    print()
    meta = {"device": device, "machine": platform.platform(), "processor": platform.processor(),
            "wall_s": round(time.time() - t0, 1), "inference_conf_floor": floor, "tta": tta, "tile": 1024, "overlap": 256,
            "batch": batch, "weights": weights or f"runs/{run}/weights/best.pt", "input_scale": scale,
            "agnostic_topk": True, "max_det": 1000}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps({"raws": raws, "meta": meta}))
    return raws, meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", required=True, choices=["val", "test", "cowc", "carpk", "pucpr", "carpk_trainlots"])
    ap.add_argument("--geometry", choices=["obb", "hbb"], default=None)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--refresh", action="store_true", help="re-run inference instead of using the cache")
    ap.add_argument("--weights", default=None, help="exported model (Core ML / ONNX) of --run")
    ap.add_argument("--scale", type=float, default=1.0, help="post-hoc analysis only: resize images before inference")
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

    # CARPK / PUCPR+ have horizontal boxes only: match in horizontal geometry, as for HRPlanesv2 in Project 1
    geometry = a.geometry or ("hbb" if ("hbb" in a.run or a.split in ("carpk", "pucpr", "carpk_trainlots")) else "obb")
    items = load_split(a.split)
    out = OUT / a.run / a.tag if a.tag else OUT / a.run
    name = a.split if a.scale == 1.0 else f"{a.split}_scale{a.scale:g}"
    raws, meta = get_raws(a.run, a.split, items, a.device, a.refresh, out, a.weights, a.scale, name, a.tta)
    # Exported graphs and TTA change the score scale, so each variant gets its OWN threshold chosen on val.
    own = out / "threshold.json"
    thr_file = own if (a.tta or (a.tag and own.exists()) or a.calibrate) else OUT / a.run / "threshold.json"

    if a.split == "val" and (not a.weights or a.calibrate) and a.scale == 1.0:
        sweep = []
        for t in THRESHOLDS:
            m, _ = evaluate(raws, items, float(t), geometry, with_ap=False)
            sweep.append({"conf": float(t), "P": m["precision"], "R": m["recall"], "F1": m["F1"],
                          "count_MAE": m["counting_cars"]["MAE"]})
        best = max(sweep, key=lambda s: (s["F1"], -s["conf"]))
        border_ablation = {}
        for bm in ("drop", "keep", "fallback"):
            m, _ = evaluate(raws, items, best["conf"], geometry, border_mode=bm, with_ap=False)
            border_ablation[bm] = {"F1": m["F1"], "count_MAE": m["counting_cars"]["MAE"],
                                   "MAPE_%": m["counting_cars"]["MAPE_%"], "pred": m["pred_cars"]}
        thr_file.parent.mkdir(parents=True, exist_ok=True)
        thr_file.write_text(json.dumps({"conf": best["conf"], "criterion": "max car F1@0.5 on val scenes",
                                        "geometry": geometry, "sweep": sweep,
                                        "border_ablation_val": border_ablation}, indent=2))
        conf = best["conf"]
        print(f"val threshold (max car F1): {conf}")
        print("border handling on val:", json.dumps(border_ablation, indent=1))
    else:
        if not thr_file.exists():
            sys.exit("No validation threshold yet: run --split val first (the test split never chooses it).")
        conf = json.loads(thr_file.read_text())["conf"]

    m, rows = evaluate(raws, items, conf, geometry)
    ms_tile = np.array([r["model_ms"] / r["tiles"] for r in rows])
    m["timing"] = {**meta, "mean_scene_total_ms": float(np.mean([r["total_ms"] for r in rows])),
                   "mean_model_ms_per_tile": float(ms_tile.mean()), "tiles": int(sum(r["tiles"] for r in rows))}
    m["run"], m["split"], m["variant"] = a.run, a.split, a.tag or "pytorch_fp32"
    m["tta"], m["input_scale"] = a.tta, a.scale
    suffix = "" if a.geometry is None else f"_{geometry}"
    (out / f"{name}{suffix}_metrics.json").write_text(json.dumps(m, indent=2))
    with open(out / f"{name}{suffix}_per_scene.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    c = m["counting_cars"]
    line = f"{a.run} {a.split} [{geometry}] conf={conf}: "
    if "F1" in m:
        line += (f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['F1']:.4f} mAP50={m['mAP50']:.4f} "
                 f"mAP50-95={m['mAP50_95']:.4f} | ")
    line += (f"car count MAE={c['MAE']:.2f} RMSE={c['RMSE']:.2f} MAPE={c['MAPE_%']:.2f}% "
             f"exact={c['exact_count_acc_%']:.1f}% ±10%={c['within_10pct_acc_%']:.1f}% | "
             f"{m['timing']['mean_model_ms_per_tile']:.1f} ms/tile")
    print(line)
    if "recall_by_size" in m:
        print("recall by size:", m["recall_by_size"])
        print("dense (>=50 cars):", m["counting_cars_dense_ge50"])


if __name__ == "__main__":
    main()
