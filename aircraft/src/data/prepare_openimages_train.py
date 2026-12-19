"""Training set for fine-tuning the camera-photo detector: Open Images V7 *train* airplane photos.

Same rules as the evaluation sets (prepare_openimages.py), so that training labels mean the same thing as test labels:
- ground truth = `Airplane` (/m/0cmf2) boxes, human-verified;
- dropped: photos with a group box (IsGroupOf: true count unknown), depictions (drawings, toys, models), photos that
  need an EXIF rotation, and photos that also hold an `Aircraft` (/m/0k5j) box that is not a duplicate of an
  Airplane box (helicopters, gliders... or an airplane labelled only with the parent class: ambiguous for training).
Only the Open Images TRAIN split is used. Our photo val (OI validation) and test (OI test) sets are never trained on;
a perceptual-hash check against them runs in the Kaggle notebook before training (hashes made here).

Crowded scenes: the website undercounts busy airport photos, so photos with >= 3 aircraft are listed 3 times in the
training list (a fixed factor, decided before training and not tuned).

  .venv/bin/python src/data/prepare_openimages_train.py
Outputs: data/openimages/train.json; kaggle/photo_ft/{photo_train.json, photo_val.json, heldout_phash.json,
         KAGGLE_PHOTO_BUNDLE.txt}  (upload kaggle/photo_ft as a private Kaggle dataset)
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import imagehash
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/openimages"
OUT = ROOT / "kaggle/photo_ft"
AIRPLANE, AIRCRAFT = "/m/0cmf2", "/m/0k5j"
CROWDED, REPEAT = 3, 3


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def build_train() -> tuple[list[dict], dict]:
    boxes = pd.read_csv(RAW / "train-annotations-bbox-aircraft.csv")
    meta = pd.read_csv(RAW / "train-images-rotation-aircraft.csv").set_index("ImageID")
    stats = {"images_with_airplane_or_aircraft_boxes": int(boxes.ImageID.nunique()), "dropped": {}}
    drop = lambda k: stats["dropped"].__setitem__(k, stats["dropped"].get(k, 0) + 1)  # noqa: E731
    items = []
    for iid, g in boxes.groupby("ImageID"):
        planes = g[g.LabelName == AIRPLANE]
        if planes.empty:
            drop("no_airplane_box"); continue
        if g.IsGroupOf.max() == 1:
            drop("group_box"); continue
        if g.IsDepiction.max() == 1:
            drop("depiction"); continue
        if iid not in meta.index:
            drop("no_metadata"); continue
        m = meta.loc[iid]
        if pd.notna(m.Rotation) and float(m.Rotation) != 0:
            drop("exif_rotation"); continue
        pb = planes[["XMin", "YMin", "XMax", "YMax"]].values.tolist()
        other = [r for r in g[g.LabelName == AIRCRAFT][["XMin", "YMin", "XMax", "YMax"]].values.tolist()
                 if max(iou(r, p) for p in pb) <= 0.7]
        if other:
            drop("other_aircraft_box"); continue
        items.append({"id": iid, "split": "train", "boxes_norm": pb, "count": len(pb), "license": m.License,
                      "author": m.Author, "url": m.OriginalLandingURL})
    stats["kept"] = len(items)
    stats["kept_crowded_ge3"] = sum(it["count"] >= CROWDED for it in items)
    stats["kept_aircraft"] = sum(it["count"] for it in items)
    return items, stats


def phash(path: Path) -> str:
    with Image.open(path) as im:
        return str(imagehash.phash(im.convert("L")))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    items, stats = build_train()
    (ROOT / "data/openimages/train.json").write_text(json.dumps(items))
    (OUT / "photo_train.json").write_text(json.dumps({"crowded_min": CROWDED, "crowded_repeat": REPEAT, "items": [
        {"id": it["id"], "boxes_norm": it["boxes_norm"]} for it in items]}))
    # our photo VAL set (OI validation; photos with ignore regions left out, exactly as evaluate_photos.load)
    val = [it for it in json.loads((ROOT / "data/openimages/val.json").read_text()) if not it["ignore_norm"]]
    (OUT / "photo_val.json").write_text(json.dumps([{"id": it["id"], "boxes_norm": it["boxes_norm"]} for it in val]))
    # perceptual hashes of every held-out photo (val + test), for the near-duplicate check on Kaggle
    held = [ROOT / it["path"] for s in ("val", "test") for it in json.loads((ROOT / f"data/openimages/{s}.json").read_text())]
    with ThreadPoolExecutor(8) as ex:
        hashes = list(ex.map(phash, held))
    (OUT / "heldout_phash.json").write_text(json.dumps({"method": "imagehash.phash on greyscale, as Phase 4",
                                                        "max_hamming": 6, "hashes": hashes}))
    (OUT / "KAGGLE_PHOTO_BUNDLE.txt").write_text("Open Images V7 airplane boxes (CC BY 4.0) for photo fine-tuning. "
                                                 "Images are downloaded by the notebook from Open Images (CC BY 2.0).\n")
    stats["val_photos"] = len(val)
    stats["heldout_hashes"] = len(hashes)
    (OUT / "stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
