"""Full-scene evaluation for ships: detection (P, R, F1, mAP@0.5, mAP@0.5:0.95) and counting (MAE, RMSE, MAPE, exact).

Adapted from Projects 1-2. Protocol (fixed in Phase 1/4, before looking at any test number):
  * Whole scenes, not tiles: every scene goes through the same tiled inference + count-aware merge as the website
    (src/inference/tiled.py), so the metrics describe what a user actually gets.
  * Raw tile detections are produced once at conf 0.01 and cached; the merge is re-run for each threshold.
  * One class (ship). Ground truth: every DOTA `ship` object, including `difficult` ones (none ignored).
  * AP: all merged detections at the inference floor, ranked by confidence over the whole split, greedy matching per
    scene at IoU 0.50 ... 0.95, 101-point interpolation (Ultralytics `compute_ap`).
  * Operating threshold: the confidence that maximises F1@0.5 on the VAL scenes. It is saved by `--split val` and only
    read by `--split test`; the test split never influences any choice.
  * Large ship vs small boat (Phase 1 §5, fixed before evaluation): length in metres = longest box side (px) x scene
    GSD from the DOTA label header; >= 50 m = large ship. Reported for both ground truth and predictions, so the
    large-ship count and small-boat count each get their own counting metrics (scenes with a GSD only).
  * Mini boats (added at the user's request after the website was built): boats shorter than 12 m are not counted
    by the website when a GSD is given; counting_ships_ge12m_no_mini_boats measures that count (GSD scenes only).
  * Dense subset: test scenes with >= 50 labelled ships.
  * Geometry: oriented models use exact polygon IoU against oriented ground truth ("obb"); "hbb" = axis-aligned
    enclosing boxes of both.

Usage
  python src/eval/evaluate_scenes.py --run b1_obb --split val      # infer, sweep thresholds, save threshold
  python src/eval/evaluate_scenes.py --run b1_obb --split test     # uses the val threshold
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
from inference.tiled import COARSE_SCALE, RawScene, infer_raw, merge, merge_two_scale  # noqa: E402

SCENES = ROOT / "data/processed/ship_dota/scenes"
OUT = ROOT / "results/eval"
IOUS = np.linspace(0.5, 0.95, 10)
SIZE_BINS = [(0, 24, "<24 px"), (24, 48, "24-48 px"), (48, 96, "48-96 px"), (96, 256, "96-256 px"),
             (256, 1e9, ">=256 px (longer than tile overlap)")]
THRESHOLDS = np.round(np.arange(0.05, 0.91, 0.05), 2)
DENSE_MIN = 50
LARGE_SHIP_M = 50.0
MINI_BOAT_M = 12.0  # boats shorter than this (dinghies, jet skis, small motorboats) are not counted by the website
GT_CLASS = {"ship": 0}


# ----------------------------------------------------------------------------- ground truth
def load_split(split: str) -> list[tuple[str, Path, np.ndarray, np.ndarray, int, float | None]]:
    """[(scene id, image path, gt polygons N x 4 x 2, gt classes N, gt ship count, gsd m/px or None)]"""
    items = []
    d = SCENES / split
    for lab in sorted((d / "labels").glob("*.txt")):
        lines = lab.read_text().splitlines()
        gsd = None
        for r in lines:
            if r.startswith("gsd"):
                try:
                    gsd = float(r.split(":", 1)[1])
                except ValueError:
                    gsd = None
                if gsd is not None and not np.isfinite(gsd):
                    gsd = None
        rows = [r.split() for r in lines if r.strip() and not r.startswith("gsd")]
        rows = [r for r in rows if len(r) >= 9 and r[8] in GT_CLASS]
        polys = np.array([[float(v) for v in r[:8]] for r in rows], np.float64).reshape(-1, 4, 2)
        cls = np.array([GT_CLASS[r[8]] for r in rows], np.int64)
        imgs = list((d / "images").glob(lab.stem + ".*"))
        items.append((lab.stem, imgs[0], polys, cls, len(polys), gsd))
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
    """Ship length: longest side of the quadrilateral, px."""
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
    pred_counts, gt_counts = np.asarray(pred_counts), np.asarray(gt_counts)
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


def _merge(raw, coarse, conf, border_mode):
    """(detections, border_restored, long ships from the half-size pass)."""
    if coarse is None:
        return (*merge(raw, conf, border_mode=border_mode), 0)
    return merge_two_scale(raw, coarse, conf, border_mode=border_mode)


def evaluate(raws: dict, items: list, conf: float, geometry: str, border_mode: str = "fallback",
             with_ap: bool = True, coarse: dict | None = None) -> tuple[dict, list[dict]]:
    tp_all, n_pred, n_gt = 0, 0, 0
    rows, gt_c, pr_c = [], [], []
    size_hit = {b[2]: [0, 0] for b in SIZE_BINS}
    large = {"gt": [], "pred": [], "tp_gt": 0, "n_gt": 0}
    nomini = {"gt": [], "pred": []}
    small = {"gt": [], "pred": []}
    ap_tp = {t: [] for t in IOUS}
    ap_conf = []
    for sid, _, gpoly, _gcls, gt_n, gsd in items:
        raw = raws[sid]
        craw = coarse[sid] if coarse else None
        dets, restored, n_long = _merge(raw, craw, conf, border_mode)
        ships = [d for d in dets if d.cls == 0]
        pp = _polys(ships)
        row = {"scene": sid, "width": raw.width, "height": raw.height, "tiles": raw.n_tiles, "gsd": gsd,
               "gt": gt_n, "pred": len(ships), "error": len(ships) - gt_n}
        gt_c.append(gt_n)
        pr_c.append(len(ships))
        tp, gt_of = greedy_match(iou_matrix(pp, gpoly, geometry), 0.5)
        tp_all += int(tp.sum())
        n_pred += len(ships)
        n_gt += len(gpoly)
        sizes = gt_size(gpoly)
        hit = np.zeros(len(gpoly), bool)
        hit[gt_of[gt_of >= 0]] = True
        for lo, hi, name in SIZE_BINS:
            m = (sizes >= lo) & (sizes < hi)
            size_hit[name][0] += int(hit[m].sum())
            size_hit[name][1] += int(m.sum())
        row["tp50"] = int(tp.sum())
        if gsd is not None:
            g_large = sizes * gsd >= LARGE_SHIP_M
            p_large = gt_size(pp) * gsd >= LARGE_SHIP_M
            large["gt"].append(int(g_large.sum()))
            large["pred"].append(int(p_large.sum()))
            small["gt"].append(int((~g_large).sum()))
            small["pred"].append(int((~p_large).sum()))
            large["tp_gt"] += int(hit[g_large].sum())
            large["n_gt"] += int(g_large.sum())
            g_keep, p_keep = sizes * gsd >= MINI_BOAT_M, gt_size(pp) * gsd >= MINI_BOAT_M
            nomini["gt"].append(int(g_keep.sum()))
            nomini["pred"].append(int(p_keep.sum()))
            row.update({"gt_ge12m": int(g_keep.sum()), "pred_ge12m": int(p_keep.sum()),
                        "gt_large": int(g_large.sum()), "pred_large": int(p_large.sum()),
                        "gt_small": int((~g_large).sum()), "pred_small": int((~p_large).sum())})
        if with_ap:  # ranking over all detections at the inference floor
            floor = min([float(x.confs.min()) for x in (raw, craw) if x is not None and len(x.confs)] or [0.0])
            dl = _merge(raw, craw, floor, border_mode)[0]
            iou_l = iou_matrix(_polys(dl), gpoly, geometry)
            for t in IOUS:
                ap_tp[t].append(greedy_match(iou_l, t)[0])
            ap_conf.append(np.array([d.conf for d in dl]))
        model_ms = raw.model_ms + (craw.model_ms if craw is not None else 0.0)
        total_ms = raw.total_ms + (craw.total_ms if craw is not None else 0.0)
        row.update({"border_restored": restored, "long_from_half_size": n_long, "model_ms": round(model_ms, 1),
                    "total_ms": round(total_ms, 1)})
        rows.append(row)
    gt_c, pr_c = np.array(gt_c), np.array(pr_c)
    p = tp_all / n_pred if n_pred else 0.0
    r = tp_all / n_gt if n_gt else 0.0
    dense = gt_c >= DENSE_MIN
    m = {"conf": conf, "geometry": geometry, "border_mode": border_mode, "two_scale": coarse is not None,
         "scenes": len(rows),
         "counting_ships": counting(pr_c, gt_c),
         "counting_ships_dense_ge50": counting(pr_c[dense], gt_c[dense]),
         "counting_large_ships_ge50m": counting(large["pred"], large["gt"]),
         "counting_small_boats_lt50m": counting(small["pred"], small["gt"]),
         "counting_ships_ge12m_no_mini_boats": counting(nomini["pred"], nomini["gt"]),
         "recall_large_ships_ge50m": (large["tp_gt"] / large["n_gt"] if large["n_gt"] else None, large["n_gt"]),
         "gt_ships": n_gt, "pred_ships": n_pred, "TP@0.5": tp_all,
         "precision": p, "recall": r, "F1": 2 * p * r / (p + r) if p + r else 0.0,
         "recall_by_size": {k: (v[0] / v[1] if v[1] else None, v[1]) for k, v in size_hit.items()}}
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
        img = cv2.imread(str(img_path))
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
    ap.add_argument("--split", required=True, choices=["val", "test"])
    ap.add_argument("--geometry", choices=["obb", "hbb"], default=None)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--refresh", action="store_true", help="re-run inference instead of using the cache")
    ap.add_argument("--weights", default=None, help="exported model (Core ML / ONNX) of --run")
    ap.add_argument("--scale", type=float, default=1.0, help="post-hoc analysis only: resize images before inference")
    ap.add_argument("--calibrate", action="store_true",
                    help="with --weights and --split val: choose this exported model's own threshold on val")
    ap.add_argument("--tta", action="store_true",
                    help="flip test-time augmentation with voting; results under <run>/tta/ with their own val threshold")
    ap.add_argument("--two-scale", action="store_true",
                    help="add the half-size pass for long ships (merge_two_scale); uses the existing val threshold")
    ap.add_argument("--tag", default=None, help="sub-folder name for an exported model's results, e.g. coreml_fp16")
    a = ap.parse_args()
    if a.weights and not a.tag:
        sys.exit("--weights needs --tag")
    if a.tta:
        a.tag = a.tag or "tta"

    geometry = a.geometry or ("hbb" if "hbb" in a.run else "obb")
    items = load_split(a.split)
    out = OUT / a.run / a.tag if a.tag else OUT / a.run
    name = a.split if a.scale == 1.0 else f"{a.split}_scale{a.scale:g}"
    raws, meta = get_raws(a.run, a.split, items, a.device, a.refresh, out, a.weights, a.scale, name, a.tta)
    coarse = None
    if a.two_scale:  # half-size pass (cached like the scale-sensitivity runs); fine raws stay the same cache
        coarse, _ = get_raws(a.run, a.split, items, a.device, a.refresh, out, a.weights, COARSE_SCALE,
                             f"{a.split}_scale{COARSE_SCALE:g}", a.tta)
        name = f"{a.split}_twoscale"
    # Exported graphs and TTA change the score scale, so each variant gets its OWN threshold chosen on val.
    own = out / "threshold.json"
    thr_file = own if (a.tta or (a.tag and own.exists()) or a.calibrate) else OUT / a.run / "threshold.json"

    if a.split == "val" and (not a.weights or a.calibrate) and a.scale == 1.0 and not a.two_scale:
        sweep = []
        for t in THRESHOLDS:
            m, _ = evaluate(raws, items, float(t), geometry, with_ap=False)
            sweep.append({"conf": float(t), "P": m["precision"], "R": m["recall"], "F1": m["F1"],
                          "count_MAE": m["counting_ships"]["MAE"]})
        best = max(sweep, key=lambda s: (s["F1"], -s["conf"]))
        border_ablation = {}
        for bm in ("drop", "keep", "fallback"):
            m, _ = evaluate(raws, items, best["conf"], geometry, border_mode=bm, with_ap=False)
            border_ablation[bm] = {"F1": m["F1"], "count_MAE": m["counting_ships"]["MAE"],
                                   "MAPE_%": m["counting_ships"]["MAPE_%"], "pred": m["pred_ships"]}
        thr_file.parent.mkdir(parents=True, exist_ok=True)
        thr_file.write_text(json.dumps({"conf": best["conf"], "criterion": "max ship F1@0.5 on val scenes",
                                        "geometry": geometry, "sweep": sweep,
                                        "border_ablation_val": border_ablation}, indent=2))
        conf = best["conf"]
        print(f"val threshold (max ship F1): {conf}")
        print("border handling on val:", json.dumps(border_ablation, indent=1))
    else:
        if not thr_file.exists():
            sys.exit("No validation threshold yet: run --split val first (the test split never chooses it).")
        conf = json.loads(thr_file.read_text())["conf"]

    m, rows = evaluate(raws, items, conf, geometry, coarse=coarse)
    ms_tile = np.array([r["model_ms"] / r["tiles"] for r in rows])
    m["timing"] = {**meta, "mean_scene_total_ms": float(np.mean([r["total_ms"] for r in rows])),
                   "mean_model_ms_per_tile": float(ms_tile.mean()), "tiles": int(sum(r["tiles"] for r in rows))}
    m["run"], m["split"], m["variant"] = a.run, a.split, a.tag or "pytorch_fp32"
    m["tta"], m["input_scale"] = a.tta, a.scale
    suffix = "" if a.geometry is None else f"_{geometry}"
    (out / f"{name}{suffix}_metrics.json").write_text(json.dumps(m, indent=2))
    fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(out / f"{name}{suffix}_per_scene.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        wr.writerows(rows)
    c = m["counting_ships"]
    print(f"{a.run} {a.split} [{geometry}] conf={conf}: P={m['precision']:.4f} R={m['recall']:.4f} F1={m['F1']:.4f} "
          f"mAP50={m['mAP50']:.4f} mAP50-95={m['mAP50_95']:.4f} | ship count MAE={c['MAE']:.2f} RMSE={c['RMSE']:.2f} "
          f"MAPE={c['MAPE_%']:.2f}% exact={c['exact_count_acc_%']:.1f}% ±10%={c['within_10pct_acc_%']:.1f}% | "
          f"{m['timing']['mean_model_ms_per_tile']:.1f} ms/tile")
    print("recall by size:", m["recall_by_size"])
    print("ships >= 12 m (no mini boats):", m["counting_ships_ge12m_no_mini_boats"])
    print("large ships (>=50 m):", m["counting_large_ships_ge50m"], "recall", m["recall_large_ships_ge50m"])
    print("dense (>=50 ships):", m["counting_ships_dense_ge50"])


if __name__ == "__main__":
    main()
