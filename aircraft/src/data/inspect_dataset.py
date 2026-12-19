"""Dataset statistics and visual label check for the prepared aircraft dataset.

Outputs (in --out):
  stats.json                  per-split counts, aircraft size (px) percentiles, aircraft-per-scene distribution
  size_hist.png               histogram of aircraft length (longer side of the oriented box, px)
  count_hist.png              aircraft per scene, by split
  label_check_*.jpg           random training tiles with their YOLO-OBB labels drawn (verifies the conversion)
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def scene_objects(split_dir: Path):
    for lab in sorted((split_dir / "labels").glob("*.txt")):
        polys = []
        for line in lab.read_text().splitlines():
            p = line.split()
            polys.append(np.array(list(map(float, p[:8]))).reshape(4, 2))
        yield lab.stem, polys


def side_lengths(poly: np.ndarray) -> tuple[float, float]:
    e = np.linalg.norm(np.roll(poly, -1, 0) - poly, axis=1)
    return max(e[0], e[1]), min(e[0], e[1])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/aircraft_dota")
    ap.add_argument("--out", default="results/dataset")
    ap.add_argument("--n-check", type=int, default=6)
    args = ap.parse_args()
    root, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    stats, lengths, counts = {}, {}, {}
    for sp in ("train", "val", "test"):
        L, C = [], []
        for _, polys in scene_objects(root / "scenes" / sp):
            C.append(len(polys))
            L += [side_lengths(p)[0] for p in polys]
        lengths[sp], counts[sp] = np.array(L), np.array(C)
        pos = counts[sp][counts[sp] > 0]
        stats[sp] = {
            "scenes": len(C), "aircraft": int(sum(C)),
            "aircraft_len_px_p5_p50_p95": np.percentile(L, [5, 50, 95]).round(1).tolist() if L else None,
            "share_aircraft_shorter_than_32px": round(float((np.array(L) < 32).mean()), 3) if L else None,
            "aircraft_per_positive_scene_min_median_max": [int(pos.min()), float(np.median(pos)), int(pos.max())],
            "yolo_tiles": len(list((root / "yolo" / "labels" / sp).glob("*.txt"))),
        }
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))

    plt.figure(figsize=(7, 4))
    for sp in lengths:
        plt.hist(lengths[sp], bins=np.arange(0, 260, 8), alpha=0.5, label=sp, density=True)
    plt.xlabel("aircraft length (px, longer side of oriented box)")
    plt.ylabel("density")
    plt.legend()
    plt.title("DOTA-v1.0 aircraft size distribution")
    plt.tight_layout()
    plt.savefig(out / "size_hist.png", dpi=130)

    plt.figure(figsize=(7, 4))
    for sp in counts:
        plt.hist(counts[sp], bins=np.arange(0, counts[sp].max() + 10, 5), alpha=0.5, label=sp)
    plt.xlabel("aircraft per scene")
    plt.ylabel("scenes")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "count_hist.png", dpi=130)

    random.seed(0)
    labs = [p for p in (root / "yolo" / "labels" / "train").glob("*.txt") if p.stat().st_size > 0]
    for k, lab in enumerate(random.sample(labs, min(args.n_check, len(labs)))):
        img = cv2.imread(str(root / "yolo" / "images" / "train" / f"{lab.stem}.jpg"))
        h, w = img.shape[:2]
        for line in lab.read_text().splitlines():
            pts = (np.array(list(map(float, line.split()[1:]))).reshape(4, 2) * [w, h]).astype(np.int32)
            cv2.polylines(img, [pts], True, (0, 255, 0), 2)
        cv2.imwrite(str(out / f"label_check_{k}.jpg"), cv2.resize(img, (640, 640)))


if __name__ == "__main__":
    main()
