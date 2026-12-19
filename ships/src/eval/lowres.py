"""Low-resolution experiment: can the car models count at 0.3 m/px (e.g. USGS aerial imagery used by map services)?

Question from the user (5 Dec 2026): would the model count cars in a 0.3 m/px airport car park? Training cars are about
36 px long (DOTA median GSD 0.134 m/px); at 0.3 m/px the same car is about 15 px long.

Protocol (fixed in this docstring before the first run; nothing is chosen on test or COWC):
  * Target ground resolution 0.30 m/px. Scenes: DOTA val / test scenes whose GSD header is known and < 0.30 m/px
    (80 / 155 scenes), and all 21 COWC scenes (0.15 m/px).
  * Degradation: each scene is resized by d = gsd / 0.30 with area interpolation, i.e. it becomes what a 0.30 m/px
    sensor would record of the same ground (no extra noise or compression is simulated).
  * Remedy: the degraded image is enlarged by an input factor u in UPSCALE = {1, 1.5, 2, 2.5} (bicubic) before the
    usual tiled inference; the boxes are mapped back to the original pixel grid and matched with the original labels.
  * u is chosen per model on DOTA VAL only (lowest car-count MAE), at the model's usual DOTA-val threshold.
    DOTA test and COWC are then evaluated once at u = 1 (no remedy) and once at the chosen u.
  * Reference: the same scene subsets at native resolution, from the cached native evaluations (no new inference).

  .venv/bin/python src/eval/lowres.py --run e0_n_obb
Output: results/eval/<run>/lowres/{<split>_u<u>_raw.pkl, <split>_u<u>_per_scene.csv}, results/eval/<run>/lowres_0.3m.json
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
from evaluate_scenes import SCENES, evaluate, load_model, load_split  # noqa: E402
from inference.tiled import infer_raw  # noqa: E402

TARGET_GSD = 0.30
UPSCALE = [1.0, 1.5, 2.0, 2.5]
COWC_GSD = 0.15


def gsd_of(split: str) -> dict[str, float]:
    out = {}
    for lab in (SCENES / split / "labels").glob("*.txt"):
        for line in lab.read_text().splitlines():
            if line.startswith("gsd"):
                try:
                    out[lab.stem] = float(line.split(":", 1)[1])
                except ValueError:
                    pass
    return out


def subset(split: str) -> tuple[list, dict[str, float]]:
    items = load_split(split)
    if split == "cowc":
        return items, {it[0]: COWC_GSD for it in items}
    g = gsd_of(split)
    keep = [it for it in items if it[0] in g and g[it[0]] < TARGET_GSD]
    return keep, {it[0]: g[it[0]] for it in keep}


def run_raws(model, run: str, split: str, items, gsd: dict, u: float, device: str) -> dict:
    cache = ROOT / "results/eval" / run / "lowres" / f"{split}_u{u:g}_raw.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    raws = {}
    for k, (sid, path, *_r) in enumerate(items):
        img = cv2.imread(str(path))
        h0, w0 = img.shape[:2]
        d = gsd[sid] / TARGET_GSD
        low = cv2.resize(img, (max(1, round(w0 * d)), max(1, round(h0 * d))), interpolation=cv2.INTER_AREA)
        inp = low if u == 1.0 else cv2.resize(low, (round(low.shape[1] * u), round(low.shape[0] * u)),
                                               interpolation=cv2.INTER_CUBIC)
        r = infer_raw(model, inp, device=device, batch=4, conf=0.01)
        sx, sy = inp.shape[1] / w0, inp.shape[0] / h0  # exact per-axis factors back to the original grid
        r.polys = r.polys / np.array([sx, sy])
        r.width, r.height = w0, h0
        raws[sid] = r
        print(f"\r{split} u={u:g}: {k + 1}/{len(items)}", end="", flush=True)
    print()
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(pickle.dumps(raws))
    return raws


def summary(m: dict) -> dict:
    c = m["counting_cars"]
    out = {"scenes": c["scenes"], "count_MAE": c["MAE"], "RMSE": c["RMSE"], "MAPE_%": c["MAPE_%"],
           "within_10pct_%": c["within_10pct_acc_%"], "total_error_%": c["total_error_%"],
           "pred": c["total_pred"], "gt": c["total_gt"]}
    if "F1" in m:
        out.update({"P": m["precision"], "R": m["recall"], "F1": m["F1"]})
    return out


def write_rows(run: str, name: str, rows: list[dict]) -> None:
    with open(ROOT / "results/eval" / run / "lowres" / f"{name}_per_scene.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    ev = ROOT / "results/eval" / a.run
    conf = json.loads((ev / "threshold.json").read_text())["conf"]
    geometry = "hbb" if "hbb" in a.run else "obb"
    model = load_model(a.run)
    t0 = time.time()
    rec = {"run": a.run, "target_gsd_m": TARGET_GSD, "upscale_factors": UPSCALE, "conf_from_dota_val": conf,
           "criterion": "lowest car-count MAE on degraded DOTA val", "native": {}, "degraded": {}}

    def native(split, items):
        raws = pickle.loads((ev / f"{split}_raw.pkl").read_bytes())["raws"]
        return summary(evaluate(raws, items, conf, geometry, with_ap=False)[0])

    # 1. choose u on degraded DOTA val
    items, gsd = subset("val")
    rec["native"]["val"] = native("val", items)
    sel = {}
    for u in UPSCALE:
        m, rows = evaluate(run_raws(model, a.run, "val", items, gsd, u, a.device), items, conf, geometry, with_ap=False)
        sel[f"{u:g}"] = summary(m)
        write_rows(a.run, f"val_u{u:g}", rows)
    chosen = min(UPSCALE, key=lambda u: (sel[f"{u:g}"]["count_MAE"], u))
    rec["degraded"]["val"] = sel
    rec["chosen_upscale"] = chosen

    # 2. test and COWC once at u = 1 and at the chosen u
    for split in ("test", "cowc"):
        items, gsd = subset(split)
        rec["native"][split] = native(split, items)
        rec["degraded"][split] = {}
        for u in sorted({1.0, chosen}):
            m, rows = evaluate(run_raws(model, a.run, split, items, gsd, u, a.device), items, conf, geometry,
                               with_ap=False)
            rec["degraded"][split][f"{u:g}"] = summary(m)
            write_rows(a.run, f"{split}_u{u:g}", rows)
    rec["wall_s"] = round(time.time() - t0, 1)
    (ev / "lowres_0.3m.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps({k: rec[k] for k in ("chosen_upscale",)}, indent=1))
    for split in ("val", "test", "cowc"):
        print(split, "native:", {k: round(v, 3) if isinstance(v, float) else v for k, v in rec["native"][split].items()})
        for u, s in rec["degraded"][split].items():
            print(f"   0.3 m, u={u}:", {k: round(v, 3) if isinstance(v, float) else v for k, v in s.items()})


if __name__ == "__main__":
    main()
