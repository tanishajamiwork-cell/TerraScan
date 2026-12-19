"""End-to-end evaluation of the website's "Auto-detect" image type: satellite scenes AND camera photos go through the
same automatic decision, and the count that decision produces is scored.

Candidate rules (chosen on VAL = our 30 DOTA val scenes + Open Images val photos; reported on TEST = 70 DOTA test
scenes + Open Images test photos):
  router            photo path if the router's p_photo > 0.5, else satellite path
  larger            run both paths, keep the one that counts more aircraft (ties: router)
  band_b            router when it is sure (|p_photo - 0.5| >= b), "larger" when it is unsure
  oracle            the correct path for each image (upper bound, not a usable rule)
Selection score = mean of the two domains' count MAPE (scale-free: DOTA scenes hold ~50 aircraft, photos ~1).
Router probabilities on Open Images val are out-of-fold (the router was trained on those photos).

  .venv/bin/python src/eval/evaluate_auto.py [--satellite b0_hbb]
  .venv/bin/python src/eval/evaluate_auto.py --external     # HRPlanesv2 only, with the rule already chosen on val
Outputs: results/eval/auto/{selection.json, val_metrics.json, test_metrics.json, hrplanes_metrics.json}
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
from evaluate_photos import cand_raws, load as load_photos  # noqa: E402
from evaluate_scenes import counting, load_split  # noqa: E402
from inference.photo import infer_photo, select  # noqa: E402
from inference.router import load_router, p_photo  # noqa: E402
from inference.tiled import merge  # noqa: E402

EV = ROOT / "results/eval"
OUT = EV / "auto"
BANDS = [0.1, 0.2, 0.3, 0.4]


def photo_on_scenes(sel: dict, split: str, items, device: str) -> dict:
    """The photo detector run on DOTA scenes exactly as the website would (whole image, selected sizes)."""
    sz = sel["imgsz"] if isinstance(sel["imgsz"], int) else tuple(sel["imgsz"])
    cache = EV / "photo/raw" / f"yolo26{sel['size']}_{sz}_{sel.get('fuse_iou')}_{sel.get('max_px')}_dota_{split}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    from ultralytics import YOLO
    m = YOLO(str(ROOT / sel["weights"]))
    out = {sid: infer_photo(m, cv2.imread(str(p)), imgsz=sz, device=device, fuse_iou=sel.get("fuse_iou") or 0.6,
                            max_px=sel.get("max_px")) for sid, p, _ in items}
    cache.write_bytes(pickle.dumps(out))
    return out


def router_probs(names: list[str], paths: list[Path], csv_sets: list[str], device: str) -> np.ndarray:
    known = {}
    for f in ("test_predictions.csv", "train_oof_predictions.csv"):
        for r in csv.DictReader(open(EV / "router" / f)):
            if r["set"] in csv_sets:
                known[Path(r["image"]).stem] = float(r["p_photo"])
    router = load_router()
    return np.array([known[n] if n in known else p_photo(cv2.imread(str(p)), router, device) for n, p in zip(names, paths)])


def domain(split: str, sat: str, sat_conf: float, sel: dict, device: str) -> dict:
    """Per-image counts from both paths + router probability, for both domains of one split."""
    scenes = load_split(split)
    sat_raws = pickle.loads((EV / sat / f"{split}_raw.pkl").read_bytes())["raws"]
    ph_raws = photo_on_scenes(sel, split, scenes, device)
    sat_sets = ["dota_val_scenes"] if split == "val" else ["dota_test_scenes"]
    d = {"satellite": {
        "gt": np.array([len(g) for _, _, g in scenes]),
        "n_sat": np.array([len(merge(sat_raws[s], sat_conf)[0]) for s, _, _ in scenes]),
        "n_photo": np.array([len(select(ph_raws[s], sel["conf"], sel["extra_nms"])) for s, _, _ in scenes]),
        "p": router_probs([s for s, _, _ in scenes], [p for _, p, _ in scenes], sat_sets, device), "true": 0}}
    photos = load_photos(split)
    sz = sel["imgsz"] if isinstance(sel["imgsz"], int) else tuple(sel["imgsz"])
    praw = cand_raws(sel["size"], sz, split, photos, device, sel.get("fuse_iou"), sel.get("max_px"))
    sraw = pickle.loads((EV / "photo/raw" / f"sat_{sat}_{split}.pkl").read_bytes())
    d["photo"] = {
        "gt": np.array([len(it["gt"]) for it in photos]),
        "n_sat": np.array([len(merge(sraw[it["id"]], sat_conf)[0]) for it in photos]),
        "n_photo": np.array([len(select(praw[it["id"]], sel["conf"], sel["extra_nms"])) for it in photos]),
        "p": router_probs([it["id"] for it in photos], [it["path"] for it in photos],
                          ["openimages_val" if split == "val" else "openimages_test"], device), "true": 1}
    return d


def external_domain(sat: str, sat_conf: float, sel: dict, device: str) -> dict:
    """HRPlanesv2 test (satellite, never used for any choice): both paths' counts + router probability."""
    scenes = load_split("hrplanes")
    sat_raws = pickle.loads((EV / sat / "hrplanes_raw.pkl").read_bytes())["raws"]
    ph_raws = photo_on_scenes(sel, "hrplanes", scenes, device)
    return {"satellite": {
        "gt": np.array([len(g) for _, _, g in scenes]),
        "n_sat": np.array([len(merge(sat_raws[s], sat_conf)[0]) for s, _, _ in scenes]),
        "n_photo": np.array([len(select(ph_raws[s], sel["conf"], sel["extra_nms"])) for s, _, _ in scenes]),
        "p": router_probs([s for s, _, _ in scenes], [p for _, p, _ in scenes], ["hrplanesv2"], device), "true": 0}}


def apply(rule: str, x: dict) -> np.ndarray:
    """Returns the chosen route per image (1 = photo)."""
    router = (x["p"] > 0.5).astype(int)
    if rule == "oracle":
        return np.full(len(x["p"]), x["true"])
    if rule == "router":
        return router
    larger = np.where(x["n_photo"] > x["n_sat"], 1, np.where(x["n_photo"] < x["n_sat"], 0, router))
    if rule == "larger":
        return larger
    b = float(rule.split("_")[1])
    return np.where(np.abs(x["p"] - 0.5) >= b, router, larger)


def score(rule: str, d: dict) -> dict:
    out = {}
    for dom, x in d.items():
        r = apply(rule, x)
        n = np.where(r == 1, x["n_photo"], x["n_sat"])
        c = counting(n, x["gt"])
        out[dom] = {"images": len(n), "route_correct_%": float((r == x["true"]).mean() * 100), **c}
        many = x["gt"] >= 3
        if dom == "photo" and many.any():
            out["photo_ge3"] = {"images": int(many.sum()), "route_correct_%": float((r[many] == 1).mean() * 100),
                                **counting(n[many], x["gt"][many])}
    if "photo" in out:
        out["selection_score_mean_MAPE_%"] = float(np.mean([out["satellite"]["MAPE_%"], out["photo"]["MAPE_%"]]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--satellite", default="b0_hbb", help="satellite model used by the website's default")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--external", action="store_true", help="only HRPlanesv2, with the rule in selection.json")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    sat_conf = json.loads((EV / a.satellite / "threshold.json").read_text())["conf"]
    sel = json.loads((EV / "photo/selection.json").read_text())
    rules = ["router", "larger"] + [f"band_{b}" for b in BANDS] + ["oracle"]
    if a.external:
        chosen = json.loads((OUT / "selection.json").read_text())
        assert chosen["satellite_model"] == a.satellite, "selection.json was made for another satellite model"
        d = external_domain(a.satellite, sat_conf, sel, a.device)
        res = {r: score(r, d)["satellite"] for r in rules}
        res["selected_rule"] = chosen["rule"]
        res["satellite_only"] = {"images": len(d["satellite"]["gt"]), **counting(d["satellite"]["n_sat"], d["satellite"]["gt"])}
        (OUT / "hrplanes_metrics.json").write_text(json.dumps(res, indent=1))
        for r in rules:
            print(f"hrplanes {r:9s} route ok {res[r]['route_correct_%']:.1f}% MAE {res[r]['MAE']:.2f} exact {res[r]['exact_count_acc_%']:.1f}%")
        print("satellite path only: MAE", round(res["satellite_only"]["MAE"], 2), "| selected rule:", chosen["rule"])
        return
    res = {}
    for split in ("val", "test"):
        d = domain(split, a.satellite, sat_conf, sel, a.device)
        res[split] = {r: score(r, d) for r in rules}
        for r in rules:
            s = res[split][r]
            print(f"{split:4s} {r:9s} score {s['selection_score_mean_MAPE_%']:6.2f} | satellite MAE {s['satellite']['MAE']:.2f} "
                  f"route ok {s['satellite']['route_correct_%']:.1f}% | photo MAE {s['photo']['MAE']:.3f} MAPE "
                  f"{s['photo']['MAPE_%']:.1f}% route ok {s['photo']['route_correct_%']:.1f}% | >=3: MAE "
                  f"{s['photo_ge3']['MAE']:.2f} MAPE {s['photo_ge3']['MAPE_%']:.1f}%")
        if split == "val":
            best = min((r for r in rules if r != "oracle"), key=lambda r: res["val"][r]["selection_score_mean_MAPE_%"])
            (OUT / "selection.json").write_text(json.dumps({
                "rule": best, "satellite_model": a.satellite, "satellite_conf": sat_conf, "photo": sel,
                "criterion": "lowest mean of DOTA-val and Open-Images-val count MAPE"}, indent=1))
            print("SELECTED", best)
        (OUT / f"{split}_metrics.json").write_text(json.dumps(res[split], indent=1))


if __name__ == "__main__":
    main()
