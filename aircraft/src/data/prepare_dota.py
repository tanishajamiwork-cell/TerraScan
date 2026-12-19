"""Build the aircraft-only dataset from DOTA v1.0 (oriented boxes).

Steps
  1. Read original DOTA annotations (x1 y1 ... x4 y4 category difficult) for the official train and val images.
  2. Keep class `plane` only; drop corrupt images and degenerate polygons (area < 4 px^2); report problems.
  3. Scene-level split (never per tile, to avoid leakage through overlapping tiles):
        test  = every official-val scene that contains >= 1 plane         (held out, never used for training/tuning)
        val   = `--val-frac` of official-train plane scenes (seeded)       (model selection / early stopping)
        train = remaining official-train plane scenes
        + `--neg-scenes` official-train scenes with no plane (negatives, reduce false positives)
  4. Near-duplicate check across splits with perceptual hashing; duplicates of test scenes are removed from train/val.
  5. Write full-scene data (images + DOTA-format labels + JSON manifest) to data/processed/aircraft_dota/scenes/{split}
     -- the full-scene test set is what counting metrics are computed on.
  6. Tile train/val scenes into `--tile` x `--tile` crops with `--overlap` px overlap and write Ultralytics YOLO-OBB
     labels (class x1 y1 ... x4 y4, normalised). Objects cut by a tile border are kept if >= `--min-vis` of their
     polygon area lies inside; their polygon is clipped. Empty tiles are kept at most `--empty-frac` of the tile count.

Usage
  python src/data/prepare_dota.py --dota data/raw/dota/DOTAv1 --out data/processed/aircraft_dota
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image
from shapely.geometry import Polygon, box

CLASS = "plane"


def read_dota_label(path: Path) -> list[dict]:
    objs = []
    for line in path.read_text().splitlines():
        p = line.split()
        if len(p) < 9 or p[0].startswith(("imagesource", "gsd")):
            continue
        try:
            pts = np.array(list(map(float, p[:8]))).reshape(4, 2)
        except ValueError:
            continue
        objs.append({"poly": pts, "cls": p[8], "difficult": int(p[9]) if len(p) > 9 else 0})
    return objs


def find_label_dirs(root: Path) -> dict[str, Path]:
    """Ultralytics' DOTAv1 archive keeps the original DOTA labels in labels/{split}_original."""
    out = {}
    for split in ("train", "val"):
        for cand in (root / "labels" / f"{split}_original", root / split / "labelTxt", root / "labelTxt" / split):
            if cand.is_dir():
                out[split] = cand
                break
    return out


def load_scenes(root: Path, split: str, label_dir: Path, report: Counter) -> list[dict]:
    scenes = []
    img_dir = root / "images" / split
    for lab in sorted(label_dir.glob("*.txt")):
        img = next((img_dir / f"{lab.stem}{e}" for e in (".jpg", ".png", ".tif") if (img_dir / f"{lab.stem}{e}").exists()), None)
        if img is None:
            report["missing_image"] += 1
            continue
        im = cv2.imread(str(img))
        if im is None:
            report["corrupt_image"] += 1
            continue
        h, w = im.shape[:2]
        planes = []
        for o in read_dota_label(lab):
            if o["cls"] != CLASS:
                continue
            poly = Polygon(o["poly"])
            if not poly.is_valid or poly.area < 4:
                report["degenerate_polygon"] += 1
                continue
            if (o["poly"][:, 0].max() < 0) or (o["poly"][:, 1].max() < 0) or (o["poly"][:, 0].min() > w) or (o["poly"][:, 1].min() > h):
                report["polygon_outside_image"] += 1
                continue
            planes.append({"poly": o["poly"].round(1).tolist(), "difficult": o["difficult"]})
        scenes.append({"name": lab.stem, "src_split": split, "image": str(img), "w": w, "h": h, "planes": planes})
    return scenes


def phash(path: str) -> imagehash.ImageHash:
    with Image.open(path) as im:
        im.thumbnail((512, 512))
        return imagehash.phash(im.convert("L"))


def tile_scene(scene: dict, tile: int, overlap: int, min_vis: float):
    """Yield (x0, y0, list of clipped polygons in tile coords) for every tile of a scene."""
    w, h, step = scene["w"], scene["h"], tile - overlap
    xs = list(range(0, max(w - tile, 0) + 1, step)) or [0]
    ys = list(range(0, max(h - tile, 0) + 1, step)) or [0]
    if xs[-1] + tile < w:
        xs.append(w - tile)
    if ys[-1] + tile < h:
        ys.append(h - tile)
    polys = [Polygon(p["poly"]) for p in scene["planes"]]
    for y0 in ys:
        for x0 in xs:
            win = box(x0, y0, x0 + tile, y0 + tile)
            kept = []
            for P in polys:
                inter = P.intersection(win)
                if inter.is_empty or inter.area / P.area < min_vis:
                    continue
                if inter.area / P.area < 0.999:  # clipped: use the min-area rectangle of the visible part
                    inter = inter.minimum_rotated_rectangle
                pts = np.array(inter.exterior.coords)[:4] if inter.geom_type == "Polygon" else None
                if pts is None or len(pts) < 4:
                    continue
                kept.append(pts - [x0, y0])
            yield max(x0, 0), max(y0, 0), kept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dota", default="data/raw/dota/DOTAv1")
    ap.add_argument("--out", default="data/processed/aircraft_dota")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--neg-scenes", type=int, default=60)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=256)
    ap.add_argument("--min-vis", type=float, default=0.6)
    ap.add_argument("--empty-frac", type=float, default=0.15)
    ap.add_argument("--phash-thresh", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    root, out = Path(args.dota), Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    report = Counter()
    dirs = find_label_dirs(root)
    assert set(dirs) == {"train", "val"}, f"could not find original DOTA labels under {root}: {dirs}"

    tr = load_scenes(root, "train", dirs["train"], report)
    va = load_scenes(root, "val", dirs["val"], report)
    tr_pos = [s for s in tr if s["planes"]]
    tr_neg = [s for s in tr if not s["planes"]]
    test = [s for s in va if s["planes"]]
    rng.shuffle(tr_pos)
    n_val = round(len(tr_pos) * args.val_frac)
    splits = {"val": tr_pos[:n_val], "train": tr_pos[n_val:] + rng.sample(tr_neg, min(args.neg_scenes, len(tr_neg))), "test": test}

    # near-duplicate removal (test scenes win)
    th = {s["name"]: phash(s["image"]) for s in splits["test"]}
    dups = []
    for sp in ("train", "val"):
        keep = []
        for s in splits[sp]:
            hsh = phash(s["image"])
            near = [n for n, t in th.items() if hsh - t <= args.phash_thresh]
            if near:
                dups.append({"removed": s["name"], "split": sp, "near_test": near})
            else:
                keep.append(s)
        splits[sp] = keep
    report["near_duplicates_removed"] = len(dups)

    manifest = {"source": "DOTA v1.0 (official train + val, original annotations), class 'plane' only",
                "licence": "DOTA: academic use only; imagery from Google Earth and others",
                "args": vars(args), "problems": dict(report), "duplicates": dups, "splits": {}}
    for sp, scenes in splits.items():
        sd = out / "scenes" / sp
        (sd / "images").mkdir(parents=True)
        (sd / "labels").mkdir(parents=True)
        for s in scenes:
            ext = Path(s["image"]).suffix
            shutil.copy2(s["image"], sd / "images" / f"{s['name']}{ext}")
            (sd / "labels" / f"{s['name']}.txt").write_text(
                "".join(" ".join(f"{v:.1f}" for v in np.ravel(p["poly"])) + f" plane {p['difficult']}\n" for p in s["planes"]))
        n_planes = [len(s["planes"]) for s in scenes]
        manifest["splits"][sp] = {"scenes": len(scenes), "planes": int(sum(n_planes)),
                                  "difficult": int(sum(p["difficult"] for s in scenes for p in s["planes"])),
                                  "planes_per_scene_max": int(max(n_planes, default=0)),
                                  "negative_scenes": int(sum(n == 0 for n in n_planes)),
                                  "names": [s["name"] for s in scenes]}

    # tiles for train / val (and test tiles for tile-level mAP; counting uses the full scenes)
    for sp in ("train", "val", "test"):
        img_dir, lab_dir = out / "yolo" / "images" / sp, out / "yolo" / "labels" / sp
        img_dir.mkdir(parents=True)
        lab_dir.mkdir(parents=True)
        pos, empty = [], []
        for s in splits[sp]:
            im = cv2.imread(s["image"])
            for x0, y0, polys in tile_scene(s, args.tile, args.overlap, args.min_vis):
                crop = im[y0:y0 + args.tile, x0:x0 + args.tile]
                ch, cw = crop.shape[:2]
                if ch < args.tile or cw < args.tile:  # pad small scenes / edges to a full tile
                    crop = cv2.copyMakeBorder(crop, 0, args.tile - ch, 0, args.tile - cw, cv2.BORDER_CONSTANT, value=(114, 114, 114))
                name = f"{s['name']}__{x0}_{y0}"
                lines = ["0 " + " ".join(f"{v / args.tile:.6f}" for v in np.clip(p, 0, args.tile).ravel()) for p in polys]
                (pos if lines else empty).append((name, crop, lines))
        keep_empty = rng.sample(empty, min(len(empty), int(args.empty_frac * len(pos))))
        for name, crop, lines in pos + keep_empty:
            cv2.imwrite(str(img_dir / f"{name}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (lab_dir / f"{name}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        manifest["splits"][sp]["tiles"] = len(pos) + len(keep_empty)
        manifest["splits"][sp]["empty_tiles"] = len(keep_empty)
        print(sp, manifest["splits"][sp]["scenes"], "scenes", manifest["splits"][sp]["planes"], "planes",
              manifest["splits"][sp]["tiles"], "tiles")

    (out / "data.yaml").write_text(
        f"path: {out.resolve()}/yolo\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: aircraft\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("problems:", dict(report))


if __name__ == "__main__":
    main()
