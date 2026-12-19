"""Multi-class DOTA tiles for the "ship vs look-alikes" model (B2, added 13 Dec 2026).

Why: the one-class models only learn "ship" vs "background". On container-port images they counted trucks, a quay
edge, crane arms and container stacks as ships. Here the look-alikes get their OWN classes, so the detector learns
to tell them apart from ships; only class 0 (ship) is ever counted.

Classes (shared with the ShipRSImageNet / xView parts added on Kaggle, see src/kaggle/make_b2.py)
  0 ship  1 harbor (quays, piers, docks)  2 large-vehicle (trucks, trailers)  3 small-vehicle  4 storage-tank
  5 bridge  6 container (xView only)  7 crane (xView only)

Splits: EXACTLY the scenes of data/processed/ship_dota (same val scenes for the threshold, same 108 test scenes,
which are never tiled here). Train = every other official-train DOTA scene (with or without ships) that is not a
near-duplicate of a test scene (pHash <= 6, as before). A tile is kept if it contains at least one labelled
object of the classes above; tiles with none are kept up to `--empty-frac` of the kept tiles.

  .venv/bin/python src/data/prepare_dota_mc.py           -> data/processed/ship_dota_mc/yolo/{images,labels}/{train,val}
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from shapely.geometry import Polygon, box

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/data"))
from prepare_dota import DEFAULT_DOTA, find_label_dirs, phash, read_dota_label, tile_origins  # noqa: E402

MC = {"ship": 0, "harbor": 1, "large-vehicle": 2, "small-vehicle": 3, "storage-tank": 4, "bridge": 5}
NAMES = ["ship", "harbor", "large-vehicle", "small-vehicle", "storage-tank", "bridge", "container", "crane"]


def scene(root: Path, split: str, lab: Path, report: Counter) -> dict | None:
    img = next((root / "images" / split / f"{lab.stem}{e}" for e in (".jpg", ".png", ".tif")
                if (root / "images" / split / f"{lab.stem}{e}").exists()), None)
    if img is None:
        report["missing_image"] += 1
        return None
    with Image.open(img) as im:
        w, h = im.size
    objs, _ = read_dota_label(lab)
    keep = []
    for o in objs:
        if o["cls"] not in MC:
            continue
        p = Polygon(o["poly"])
        if not p.is_valid or p.area < 4:
            report["degenerate"] += 1
            continue
        keep.append((MC[o["cls"]], o["poly"]))
    return {"name": lab.stem, "image": str(img), "w": w, "h": h, "objs": keep}


def tiles(s: dict, tile: int, overlap: int, min_vis: float):
    polys = [Polygon(p).buffer(0) for _, p in s["objs"]]
    for x0, y0 in tile_origins(s["w"], s["h"], tile, overlap):
        win = box(x0, y0, x0 + tile, y0 + tile)
        kept = []
        for (c, _), P in zip(s["objs"], polys):
            if not P.intersects(win):
                continue
            inter = P.intersection(win)
            if inter.is_empty or inter.area / max(P.area, 1e-6) < min_vis:
                continue
            if inter.area / P.area < 0.999:
                inter = inter.minimum_rotated_rectangle
            if inter.geom_type != "Polygon":
                continue
            pts = np.array(inter.exterior.coords)[:4]
            if len(pts) == 4:
                kept.append((c, pts - [x0, y0]))
        yield x0, y0, kept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=256)
    ap.add_argument("--min-vis", type=float, default=0.6)
    ap.add_argument("--empty-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = ROOT / "data/processed/ship_dota_mc"
    assert "shipdetection cargo" in str(out)
    if out.exists():
        shutil.rmtree(out)
    man = json.loads((ROOT / "data/processed/ship_dota/manifest.json").read_text())
    val_names = set(man["splits"]["val"]["names"])
    test_hash = [phash(str(p)) for p in sorted((ROOT / "data/processed/ship_dota/scenes/test/images").iterdir())]
    root = Path(DEFAULT_DOTA)
    lab_dir = find_label_dirs(root)["train"]
    report = Counter()
    splits = {"train": [], "val": []}
    for lab in sorted(lab_dir.glob("*.txt")):
        s = scene(root, "train", lab, report)
        if s is None:
            continue
        if s["name"] in val_names:
            splits["val"].append(s)
            continue
        if min(phash(s["image"]) - t for t in test_hash) <= 6:
            report["near_test_duplicate_removed"] += 1
            continue
        splits["train"].append(s)
    assert len(splits["val"]) == len(val_names), "val scenes must be exactly the one-class val scenes"

    stats = {}
    for sp, scenes in splits.items():
        idir, ldir = out / "yolo/images" / sp, out / "yolo/labels" / sp
        idir.mkdir(parents=True)
        ldir.mkdir(parents=True)
        n_pos, empty, cls_n = 0, [], Counter()
        for s in scenes:
            im = None
            for x0, y0, objs in tiles(s, a.tile, a.overlap, a.min_vis):
                name = f"{s['name']}__{x0}_{y0}"
                if not objs:
                    empty.append((s, x0, y0, name))
                    continue
                if im is None:
                    im = cv2.imread(s["image"])
                crop = im[y0:y0 + a.tile, x0:x0 + a.tile]
                ch, cw = crop.shape[:2]
                if ch < a.tile or cw < a.tile:
                    crop = cv2.copyMakeBorder(crop, 0, a.tile - ch, 0, a.tile - cw, cv2.BORDER_CONSTANT,
                                              value=(114, 114, 114))
                cv2.imwrite(str(idir / f"{name}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
                (ldir / f"{name}.txt").write_text("".join(
                    f"{c} " + " ".join(f"{v / a.tile:.6f}" for v in np.clip(p, 0, a.tile).ravel()) + "\n"
                    for c, p in objs))
                cls_n.update(c for c, _ in objs)
                n_pos += 1
        keep = rng.sample(empty, min(len(empty), int(a.empty_frac * n_pos)))
        cur = None
        for s, x0, y0, name in sorted(keep, key=lambda e: e[3]):
            if cur != s["name"]:
                cur, im = s["name"], cv2.imread(s["image"])
            crop = im[y0:y0 + a.tile, x0:x0 + a.tile]
            ch, cw = crop.shape[:2]
            if ch < a.tile or cw < a.tile:
                crop = cv2.copyMakeBorder(crop, 0, a.tile - ch, 0, a.tile - cw, cv2.BORDER_CONSTANT,
                                          value=(114, 114, 114))
            cv2.imwrite(str(idir / f"{name}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
            (ldir / f"{name}.txt").write_text("")
        stats[sp] = {"scenes": len(scenes), "tiles": n_pos + len(keep), "empty_tiles": len(keep),
                     "objects_per_class": {NAMES[c]: n for c, n in sorted(cls_n.items())}}
        print(sp, json.dumps(stats[sp]), flush=True)
    (out / "manifest.json").write_text(json.dumps({"classes": NAMES, "splits": stats, "report": dict(report),
                                                   "args": vars(a)}, indent=2))
    print("report", dict(report))


if __name__ == "__main__":
    main()
