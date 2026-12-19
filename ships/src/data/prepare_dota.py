"""Build the ship dataset from DOTA v1.0 (oriented boxes), for counting ships in ports and at sea.

Adapted from the aircraft / car projects' prepare_dota.py (same split rules, cleaning, pHash check and tiling).

Classes
  0 ship = DOTA `ship` (every vessel: cargo ships, tankers, ferries, fishing and small boats).
           Large-vs-small is decided AFTER detection from the box length in metres (scene GSD), not as a trained class.

Hard negatives
  Ports are full of ship-like objects (quays, piers, container stacks, trucks). Negative scenes (no ship) are drawn
  first from official-train scenes that contain a DOTA `harbor` or `large-vehicle` (container yards, docks), then
  from the rest, so the detector sees docks and cargo containers labelled as background.

Steps
  1. Read the ORIGINAL DOTA annotations (x1 y1 ... x4 y4 category difficult) of the official train and val images,
     plus the `gsd:` header line where present.
  2. Keep the ship class; drop corrupt images, degenerate polygons (area < 4 px^2) and labels lying entirely
     outside the image; report every problem.
  3. Scene-level split (never per tile: tiles overlap, so a per-tile split would leak pixels):
        test  = every official-VAL scene with >= 1 ship      (held out; never used for training or any choice)
        val   = `--val-frac` of official-TRAIN ship scenes (seed 0)
        train = the remaining official-train ship scenes + `--neg-scenes` official-train scenes with no ship
     Train/val come only from DOTA's official train set and test only from its official val set, exactly as in the
     aircraft and car projects.
  4. Near-duplicate check (perceptual hash, Hamming distance <= `--phash-thresh`) between train/val and test;
     a train/val scene that is a near-duplicate of a test scene is removed (test wins).
  5. Full scenes (images + DOTA-format labels) -> data/processed/ship_dota/scenes/{split}: counting is evaluated on
     whole scenes, as the website processes them.
  6. 1024 px tiles with 256 px overlap at native resolution, YOLO-OBB labels (class x1 y1 ... x4 y4, normalised).
     A ship cut by a tile edge is kept if >= `--min-vis` of it is visible (its polygon is then clipped).
     Tiles without ships are kept up to `--empty-frac` of the number of tiles with ships (open water, docks).

Usage
  python src/data/prepare_dota.py --dota "/Users/saitanisha/Desktop/aircraft detection/data/raw/dota/DOTAv1"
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

ROOT = Path(__file__).resolve().parents[2]
CLASSES = {"ship": 0}
NAMES = {0: "ship"}
HARD_NEG = {"harbor", "large-vehicle"}  # docks and container/truck yards: preferred negative scenes
DEFAULT_DOTA = "/Users/saitanisha/Desktop/aircraft detection/data/raw/dota/DOTAv1"  # read-only, shared download


def read_dota_label(path: Path) -> tuple[list[dict], float | None]:
    objs, gsd = [], None
    for line in path.read_text().splitlines():
        p = line.split()
        if not p:
            continue
        if line.startswith("gsd"):
            try:
                gsd = float(line.split(":", 1)[1])
            except ValueError:
                gsd = None
            continue
        if len(p) < 9 or p[0].startswith("imagesource"):
            continue
        try:
            pts = np.array(list(map(float, p[:8]))).reshape(4, 2)
        except ValueError:
            continue
        objs.append({"poly": pts, "cls": p[8], "difficult": int(p[9]) if len(p) > 9 else 0})
    return objs, gsd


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
        im = cv2.imread(str(img), cv2.IMREAD_REDUCED_GRAYSCALE_2)  # validity check; size taken from the header below
        if im is None:
            report["corrupt_image"] += 1
            continue
        with Image.open(img) as pim:
            w, h = pim.size
        objs, gsd = read_dota_label(lab)
        hard_neg = any(o["cls"] in HARD_NEG for o in objs)
        vehicles = []
        for o in objs:
            if o["cls"] not in CLASSES:
                continue
            poly = Polygon(o["poly"])
            if not poly.is_valid or poly.area < 4:
                report[f"degenerate_polygon_{o['cls']}"] += 1
                continue
            if (o["poly"][:, 0].max() < 0) or (o["poly"][:, 1].max() < 0) or (o["poly"][:, 0].min() > w) or (o["poly"][:, 1].min() > h):
                report[f"polygon_outside_image_{o['cls']}"] += 1
                continue
            vehicles.append({"poly": o["poly"].round(1).tolist(), "cls": o["cls"], "difficult": o["difficult"]})
        scenes.append({"name": lab.stem, "src_split": split, "image": str(img), "w": w, "h": h, "gsd": gsd,
                       "objs": vehicles, "hard_neg": hard_neg})
    return scenes


def phash(path: str) -> imagehash.ImageHash:
    with Image.open(path) as im:
        im.thumbnail((512, 512))
        return imagehash.phash(im.convert("L"))


def tile_origins(w: int, h: int, tile: int, overlap: int) -> list[tuple[int, int]]:
    step = tile - overlap
    xs = list(range(0, max(w - tile, 0) + 1, step)) or [0]
    ys = list(range(0, max(h - tile, 0) + 1, step)) or [0]
    if xs[-1] + tile < w:
        xs.append(w - tile)
    if ys[-1] + tile < h:
        ys.append(h - tile)
    return [(x, y) for y in ys for x in xs]


def tile_scene(scene: dict, tile: int, overlap: int, min_vis: float):
    """Yield (x0, y0, [(class id, 4x2 polygon in tile coords)]) for every tile of a scene."""
    polys = [Polygon(o["poly"]) for o in scene["objs"]]
    cls = [CLASSES[o["cls"]] for o in scene["objs"]]
    arr = np.array([o["poly"] for o in scene["objs"]]).reshape(-1, 4, 2)
    lo, hi = arr.min(1), arr.max(1)
    for x0, y0 in tile_origins(scene["w"], scene["h"], tile, overlap):
        win = box(x0, y0, x0 + tile, y0 + tile)
        near = np.where((lo[:, 0] < x0 + tile) & (hi[:, 0] > x0) & (lo[:, 1] < y0 + tile) & (hi[:, 1] > y0))[0]
        kept = []
        for i in near:
            P = polys[i]
            inter = P.intersection(win)
            if inter.is_empty or inter.area / P.area < min_vis:
                continue
            if inter.area / P.area < 0.999:  # clipped: min-area rectangle of the visible part
                inter = inter.minimum_rotated_rectangle
            pts = np.array(inter.exterior.coords)[:4] if inter.geom_type == "Polygon" else None
            if pts is None or len(pts) < 4:
                continue
            kept.append((cls[i], pts - [x0, y0]))
        yield x0, y0, kept


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dota", default=DEFAULT_DOTA)
    ap.add_argument("--out", default=str(ROOT / "data/processed/ship_dota"))
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--neg-scenes", type=int, default=80)
    ap.add_argument("--tile", type=int, default=1024)
    ap.add_argument("--overlap", type=int, default=256)
    ap.add_argument("--min-vis", type=float, default=0.6)
    ap.add_argument("--empty-frac", type=float, default=0.15)
    ap.add_argument("--phash-thresh", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    root, out = Path(args.dota), Path(args.out)
    assert "shipdetection cargo" in str(out.resolve()), "ship data must stay in the ship project folder"
    if out.exists():
        shutil.rmtree(out)
    report = Counter()
    dirs = find_label_dirs(root)
    assert set(dirs) == {"train", "val"}, f"could not find original DOTA labels under {root}: {dirs}"

    tr = load_scenes(root, "train", dirs["train"], report)
    va = load_scenes(root, "val", dirs["val"], report)
    tr_pos = [s for s in tr if s["objs"]]
    tr_neg = [s for s in tr if not s["objs"]]
    test = [s for s in va if s["objs"]]
    rng.shuffle(tr_pos)
    n_val = round(len(tr_pos) * args.val_frac)
    hard = [s for s in tr_neg if s["hard_neg"]]
    easy = [s for s in tr_neg if not s["hard_neg"]]
    n_hard = min(len(hard), (2 * args.neg_scenes) // 3)  # 2/3 docks & container yards, 1/3 anything else
    negs = rng.sample(hard, n_hard) + rng.sample(easy, min(len(easy), args.neg_scenes - n_hard))
    report["negative_scenes_hard"], report["negative_scenes_other"] = n_hard, len(negs) - n_hard
    splits = {"val": tr_pos[:n_val], "train": tr_pos[n_val:] + negs, "test": test}

    # near-duplicate removal (test scenes win)
    th = {s["name"]: phash(s["image"]) for s in splits["test"]}
    dups = []
    for sp in ("train", "val"):
        keep = []
        for s in splits[sp]:
            hsh = phash(s["image"])
            near = [n for n, t in th.items() if hsh - t <= args.phash_thresh]
            if near:
                dups.append({"removed": s["name"], "split": sp, "near_test": near, "distance": min(hsh - th[n] for n in near)})
            else:
                keep.append(s)
        splits[sp] = keep
    report["near_duplicates_removed"] = len(dups)

    manifest = {"source": "DOTA v1.0 (official train + val, original annotations), class ship -> ship",
                "licence": "DOTA: academic use only, commercial use prohibited; Google Earth imagery under Google's terms",
                "args": vars(args), "problems": dict(report), "duplicates": dups, "splits": {}}
    for sp, scenes in splits.items():
        sd = out / "scenes" / sp
        (sd / "images").mkdir(parents=True)
        (sd / "labels").mkdir(parents=True)
        for s in scenes:
            ext = Path(s["image"]).suffix
            shutil.copy2(s["image"], sd / "images" / f"{s['name']}{ext}")
            (sd / "labels" / f"{s['name']}.txt").write_text(
                (f"gsd:{s['gsd']}\n" if s["gsd"] is not None else "") +
                "".join(" ".join(f"{v:.1f}" for v in np.ravel(o["poly"])) + f" {o['cls']} {o['difficult']}\n"
                        for o in s["objs"]))
        per = [len(s["objs"]) for s in scenes]
        manifest["splits"][sp] = {
            "scenes": len(scenes),
            "ships": int(sum(per)),
            "difficult": int(sum(o["difficult"] for s in scenes for o in s["objs"])),
            "ships_per_scene_max": int(max(per, default=0)),
            "negative_scenes": int(sum(n == 0 for n in per)),
            "hard_negative_scenes": int(sum(n == 0 and s["hard_neg"] for n, s in zip(per, scenes))),
            "names": [s["name"] for s in scenes]}

    # tiles (test tiles only for tile-level diagnostics; counting uses the full scenes)
    for sp in ("train", "val", "test"):
        img_dir, lab_dir = out / "yolo" / "images" / sp, out / "yolo" / "labels" / sp
        img_dir.mkdir(parents=True)
        lab_dir.mkdir(parents=True)
        n_pos, empty, max_obj = 0, [], 0
        for s in splits[sp]:
            im = None
            for x0, y0, objs in tile_scene(s, args.tile, args.overlap, args.min_vis):
                name = f"{s['name']}__{x0}_{y0}"
                if not objs:
                    empty.append((s, x0, y0, name))
                    continue
                if im is None:
                    im = cv2.imread(s["image"])
                crop = im[y0:y0 + args.tile, x0:x0 + args.tile]
                ch, cw = crop.shape[:2]
                if ch < args.tile or cw < args.tile:  # pad small scenes / edges to a full tile (grey, as at inference)
                    crop = cv2.copyMakeBorder(crop, 0, args.tile - ch, 0, args.tile - cw, cv2.BORDER_CONSTANT, value=(114, 114, 114))
                lines = [f"{c} " + " ".join(f"{v / args.tile:.6f}" for v in np.clip(p, 0, args.tile).ravel()) for c, p in objs]
                cv2.imwrite(str(img_dir / f"{name}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
                (lab_dir / f"{name}.txt").write_text("\n".join(lines) + "\n")
                n_pos += 1
                max_obj = max(max_obj, len(objs))
        keep_empty = rng.sample(empty, min(len(empty), int(args.empty_frac * n_pos)))
        cur, im = None, None
        for s, x0, y0, name in sorted(keep_empty, key=lambda e: e[3]):  # grouped by scene: each image read once
            if cur != s["name"]:
                cur, im = s["name"], cv2.imread(s["image"])
            crop = im[y0:y0 + args.tile, x0:x0 + args.tile]
            ch, cw = crop.shape[:2]
            if ch < args.tile or cw < args.tile:
                crop = cv2.copyMakeBorder(crop, 0, args.tile - ch, 0, args.tile - cw, cv2.BORDER_CONSTANT, value=(114, 114, 114))
            cv2.imwrite(str(img_dir / f"{name}.jpg"), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (lab_dir / f"{name}.txt").write_text("")
        m = manifest["splits"][sp]
        m["tiles"], m["empty_tiles"], m["max_objects_per_tile"] = n_pos + len(keep_empty), len(keep_empty), max_obj
        print(sp, m["scenes"], "scenes", m["ships"], "ships", m["tiles"], "tiles", "max/tile", max_obj, flush=True)

    (out / "data.yaml").write_text(
        f"path: {out.resolve()}/yolo\ntrain: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: ship\n")
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("problems:", dict(report))


if __name__ == "__main__":
    main()
