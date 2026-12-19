"""Extra LAND negatives for a short fine-tune of B1 (added 9 Dec 2026 after the user's website tests).

Why: on a Pleiades Neo image of Jakarta harbour every real ship was found, but trucks on the shore road, a quay edge
and a crane arm were counted as ships. The original training set had only 254 empty tiles (15 % of ship tiles), so
the model saw few land structures next to water without a ship label on them.

What: 1024 px tiles from OFFICIAL-TRAIN DOTA scenes only (the test split is official val, so it is never touched),
never from our validation scenes, that contain NO ship at all (not even a clipped piece of one) but do contain
land objects that look ship-like from above: harbor (quays, piers), large-vehicle (trucks, trailers), bridge,
storage-tank, small-vehicle. Tiles are ranked by how many such objects they contain (harbor and large-vehicle
weighted x3), and at most 6 tiles are taken per scene so no single scene dominates. Half of the tiles (if
available) must contain a harbor object, i.e. quays and piers right next to water. Scenes that are near-duplicates
of a test scene (pHash, same rule as prepare_dota.py) are skipped.

  .venv/bin/python src/data/add_land_negatives.py --n 1000
Output: data/processed/ship_land_neg/images/*.jpg (+ empty label files) and manifest.json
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

LAND = {"harbor": 3, "large-vehicle": 3, "bridge": 1, "storage-tank": 1, "small-vehicle": 1}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--per-scene", type=int, default=6)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    out = ROOT / "data/processed/ship_land_neg"
    assert "shipdetection cargo" in str(out)
    if out.exists():
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    (out / "labels").mkdir(parents=True)

    man = json.loads((ROOT / "data/processed/ship_dota/manifest.json").read_text())
    val_names = set(man["splits"]["val"]["names"])
    test_hash = [phash(str(p)) for p in (ROOT / "data/processed/ship_dota/scenes/test/images").iterdir()]

    root = Path(DEFAULT_DOTA)
    lab_dir = find_label_dirs(root)["train"]
    cands, report = [], Counter()
    for lab in sorted(lab_dir.glob("*.txt")):
        if lab.stem in val_names:
            report["skipped_val_scene"] += 1
            continue
        objs, _ = read_dota_label(lab)
        land = [o for o in objs if o["cls"] in LAND]
        if not land:
            continue
        img = next((root / "images/train" / f"{lab.stem}{e}" for e in (".jpg", ".png", ".tif")
                    if (root / "images/train" / f"{lab.stem}{e}").exists()), None)
        if img is None:
            continue
        with Image.open(img) as im:
            w, h = im.size
        ships = [Polygon(o["poly"]).buffer(0) for o in objs if o["cls"] == "ship"]
        lpoly = [(Polygon(o["poly"]).buffer(0), LAND[o["cls"]], o["cls"]) for o in land]
        tiles = []
        for x0, y0 in tile_origins(w, h, a.tile, a.overlap):
            win = box(x0, y0, x0 + a.tile, y0 + a.tile)
            if any(s.intersects(win) for s in ships):
                continue  # strict: no ship, not even a clipped piece
            hits = [(wt, c) for p, wt, c in lpoly if p.intersects(win)]
            score = sum(wt for wt, _ in hits)
            if score >= 3:  # at least one quay/truck or three smaller land objects
                tiles.append((score, x0, y0, Counter(c for _, c in hits)))
        if tiles:
            tiles.sort(key=lambda t: -t[0])
            cands.append({"scene": lab.stem, "image": img, "has_ship": bool(ships), "tiles": tiles[:a.per_scene],
                          "score": sum(t[0] for t in tiles[:a.per_scene])})

    # pHash check against the test scenes (near-duplicates skipped)
    kept = []
    for c in sorted(cands, key=lambda c: (-c["score"], c["scene"])):
        hs = phash(str(c["image"]))
        if min(hs - t for t in test_hash) <= 6:
            report["skipped_near_test_duplicate"] += 1
            continue
        kept.append(c)
    pool = [(c, t) for c in kept for t in c["tiles"]]
    pool.sort(key=lambda ct: (-ct[1][0], ct[0]["scene"], ct[1][1], ct[1][2]))
    # half quays/piers (tiles with a harbor object: land right next to water), the rest trucks/tanks/industry
    quay = [ct for ct in pool if ct[1][3].get("harbor")]
    other = [ct for ct in pool if not ct[1][3].get("harbor")]
    chosen = quay[:a.n // 2]
    chosen += other[:a.n - len(chosen)]
    report["quay_tiles_available"], report["quay_tiles_used"] = len(quay), min(len(quay), a.n // 2)
    rng.shuffle(chosen)

    objs_total, from_ship_scenes, scenes = Counter(), 0, set()
    for c, (score, x0, y0, cnt) in sorted(chosen, key=lambda ct: ct[0]["scene"]):
        im = cv2.imread(str(c["image"]))
        crop = im[y0:y0 + a.tile, x0:x0 + a.tile]
        ch, cw = crop.shape[:2]
        if ch < a.tile or cw < a.tile:
            crop = cv2.copyMakeBorder(crop, 0, a.tile - ch, 0, a.tile - cw, cv2.BORDER_CONSTANT, value=(114, 114, 114))
        name = f"landneg_{c['scene']}__{x0}_{y0}"
        cv2.imwrite(str(out / "images" / f"{name}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
        (out / "labels" / f"{name}.txt").write_text("")
        objs_total.update(cnt)
        from_ship_scenes += c["has_ship"]
        scenes.add(c["scene"])
    m = {"tiles": len(chosen), "scenes": len(scenes), "tiles_from_scenes_that_also_contain_ships": from_ship_scenes,
         "land_objects_in_tiles": dict(objs_total), "report": dict(report), "args": vars(a),
         "source": "DOTA v1.0 official train only (academic use only); no val or test scene"}
    (out / "manifest.json").write_text(json.dumps(m, indent=2))
    print(json.dumps(m, indent=1))


if __name__ == "__main__":
    main()
