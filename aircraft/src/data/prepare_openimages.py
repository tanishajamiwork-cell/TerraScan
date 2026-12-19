"""Labelled evaluation set of ordinary *camera photos* of aircraft (ground-level, oblique and aerial), from Open Images V7.

Why: the satellite models were trained only on top-down DOTA imagery. The website also gets ordinary photos, so the
photo path needs its own honest measurement. Open Images is used because its boxes are human-verified and its
licence allows it (annotations CC BY 4.0, images CC BY 2.0 from Flickr; author + licence are kept per image).

Protocol
- Open Images `validation` split -> our photo VAL set (every photo-path setting is chosen here).
- Open Images `test` split       -> our photo TEST set (reported once, with the settings fixed on val).
- Ground truth = `Airplane` (/m/0cmf2) boxes. Images are dropped if they contain a group box (IsGroupOf: "several
  aircraft in one box", so the true count is unknown), a depiction (drawing/toy/model), or need an EXIF rotation.
- Boxes of the parent class `Aircraft` (/m/0k5j, e.g. helicopters, gliders) are kept as IGNORE regions: a detection
  on them is neither a true nor a false positive.

  .venv/bin/python src/data/prepare_openimages.py            # writes data/openimages/{val,test}.json + images
"""
from __future__ import annotations

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw/openimages"
OUT = ROOT / "data/openimages"
AIRPLANE, AIRCRAFT = "/m/0cmf2", "/m/0k5j"
SPLITS = {"val": "validation", "test": "test"}


def build(split: str) -> list[dict]:
    oi = SPLITS[split]
    boxes = pd.read_csv(RAW / f"{oi}-annotations-bbox.csv")
    meta = pd.read_csv(RAW / f"{oi}-images-with-rotation.csv").set_index("ImageID")
    a = boxes[boxes.LabelName.isin([AIRPLANE, AIRCRAFT])]
    items = []
    for iid, g in a.groupby("ImageID"):
        if g.IsGroupOf.max() == 1 or g.IsDepiction.max() == 1:
            continue
        m = meta.loc[iid]
        if pd.notna(m.Rotation) and float(m.Rotation) != 0:
            continue
        planes = g[g.LabelName == AIRPLANE]
        if planes.empty:
            continue
        # drop "Aircraft" boxes that duplicate an "Airplane" box of the same object (same image, IoU > 0.7)
        ign = []
        for _, r in g[g.LabelName == AIRCRAFT].iterrows():
            dup = False
            for _, p in planes.iterrows():
                ix = max(0, min(r.XMax, p.XMax) - max(r.XMin, p.XMin)); iy = max(0, min(r.YMax, p.YMax) - max(r.YMin, p.YMin))
                inter = ix * iy
                u = (r.XMax - r.XMin) * (r.YMax - r.YMin) + (p.XMax - p.XMin) * (p.YMax - p.YMin) - inter
                dup |= inter / u > 0.7
            if not dup:
                ign.append([r.XMin, r.YMin, r.XMax, r.YMax])
        items.append({"id": iid, "split": split, "boxes_norm": planes[["XMin", "YMin", "XMax", "YMax"]].values.tolist(),
                      "ignore_norm": ign, "count": len(planes), "license": m.License, "author": m.Author,
                      "url": m.OriginalLandingURL})
    return items


def download(iid: str, oi: str, dst: Path) -> bool:
    if dst.exists() and dst.stat().st_size > 0:
        return True
    url = f"https://open-images-dataset.s3.amazonaws.com/{oi}/{iid}.jpg"
    r = subprocess.run(["curl", "-sSf", "--retry", "3", "--max-time", "60", "-o", str(dst), url], capture_output=True)
    return r.returncode == 0


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for split, oi in SPLITS.items():
        items = build(split)
        d = RAW / "images" / split
        d.mkdir(parents=True, exist_ok=True)
        with ThreadPoolExecutor(16) as ex:
            ok = list(ex.map(lambda it: download(it["id"], oi, d / f"{it['id']}.jpg"), items))
        items = [dict(it, path=str((d / f"{it['id']}.jpg").relative_to(ROOT))) for it, k in zip(items, ok) if k]
        (OUT / f"{split}.json").write_text(json.dumps(items))
        n = [it["count"] for it in items]
        print(f"{split}: {len(items)} images ({sum(1 for k in ok if not k)} failed downloads), {sum(n)} aircraft, "
              f">=3 aircraft: {sum(c >= 3 for c in n)} images")


if __name__ == "__main__":
    main()
