"""Dataset statistics and visual label check for the prepared DOTA vehicle dataset (+ COWC external test counts).

Outputs (results/dataset/):
  stats.json            per split and class: counts, vehicle length (px, longer side of the oriented box) percentiles,
                        share < 16 px and < 32 px, cars per scene, GSD (m/px, from the DOTA label header) percentiles
  size_hist.png         car length histogram per split
  count_hist.png        cars per scene per split
  label_check_grid.jpg  random training tiles with their YOLO-OBB labels drawn (car = green, large vehicle = orange)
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

ROOT = Path(__file__).resolve().parents[2]


def scene_objects(split_dir: Path):
    for lab in sorted((split_dir / "labels").glob("*.txt")):
        gsd, objs = None, []
        for line in lab.read_text().splitlines():
            if line.startswith("gsd"):
                v = line.split(":", 1)[1]
                gsd = float(v) if v not in ("None", "null", "") else None
                continue
            p = line.split()
            objs.append((p[8], np.array(list(map(float, p[:8]))).reshape(4, 2)))
        yield lab.stem, gsd, objs


def side_lengths(poly: np.ndarray) -> tuple[float, float]:
    e = np.linalg.norm(np.roll(poly, -1, 0) - poly, axis=1)
    return max(e[0], e[1]), min(e[0], e[1])


def pct(a, qs=(5, 50, 95), nd=1):
    return [round(float(np.percentile(a, q)), nd) for q in qs] if len(a) else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/processed/car_dota"))
    ap.add_argument("--cowc", default=str(ROOT / "data/raw/cowc/count_ground_truth.txt"))
    ap.add_argument("--out", default=str(ROOT / "results/dataset"))
    a = ap.parse_args()
    data, out = Path(a.data), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stats, lengths, counts = {}, {}, {}
    for sp in ("train", "val", "test"):
        L = {"small-vehicle": [], "large-vehicle": []}
        per_scene, gsds = [], []
        for _, gsd, objs in scene_objects(data / "scenes" / sp):
            for c, p in objs:
                L[c].append(side_lengths(p)[0])
            per_scene.append(sum(c == "small-vehicle" for c, _ in objs))
            if gsd:
                gsds.append(gsd)
        car = np.array(L["small-vehicle"])
        stats[sp] = {
            "scenes": len(per_scene),
            "cars": int(len(car)), "large_vehicles": len(L["large-vehicle"]),
            "car_length_px_p5_p50_p95": pct(car),
            "car_share_lt16px": round(float((car < 16).mean()), 3),
            "car_share_lt32px": round(float((car < 32).mean()), 3),
            "large_vehicle_length_px_p5_p50_p95": pct(L["large-vehicle"]),
            "cars_per_scene_median_max": [float(np.median(per_scene)), int(max(per_scene))],
            "scenes_with_50plus_cars": int(sum(n >= 50 for n in per_scene)),
            "gsd_m_per_px_p5_p50_p95": pct(gsds, nd=3), "scenes_with_gsd": len(gsds),
        }
        lengths[sp], counts[sp] = car, per_scene
    cowc = [int(l.split()[1]) for l in Path(a.cowc).read_text().splitlines() if l.strip()]
    stats["cowc_test_external"] = {"scenes": len(cowc), "cars": int(sum(cowc)), "cars_per_scene_min_median_max":
                                   [min(cowc), float(np.median(cowc)), max(cowc)], "gsd_m_per_px": 0.15,
                                   "image_px": "2048 x 2048", "annotation": "count per scene only"}
    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=1))

    plt.figure(figsize=(7, 4))
    for sp, l in lengths.items():
        plt.hist(np.clip(l, 0, 120), bins=60, alpha=0.5, density=True, label=f"{sp} (n={len(l)})")
    plt.xlabel("car length, px (longer side of the oriented box; clipped at 120)")
    plt.ylabel("density")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "size_hist.png", dpi=120)
    plt.figure(figsize=(7, 4))
    for sp, c in counts.items():
        plt.hist(np.clip(c, 0, 400), bins=40, alpha=0.5, label=sp)
    plt.xlabel("cars per scene (clipped at 400)")
    plt.ylabel("scenes")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out / "count_hist.png", dpi=120)

    rng = random.Random(0)
    labs = sorted((data / "yolo/labels/train").glob("*.txt"))
    labs = [l for l in labs if l.stat().st_size > 0]
    tiles = []
    for lab in rng.sample(labs, 6):
        im = cv2.imread(str(data / "yolo/images/train" / f"{lab.stem}.jpg"))
        for line in lab.read_text().splitlines():
            p = line.split()
            pts = (np.array(list(map(float, p[1:]))).reshape(4, 2) * im.shape[1]).astype(np.int32)
            cv2.polylines(im, [pts], True, (0, 255, 0) if p[0] == "0" else (0, 140, 255), 2)
        cv2.putText(im, lab.stem, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 3)
        tiles.append(cv2.resize(im, (768, 768)))
    grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    cv2.imwrite(str(out / "label_check_grid.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 85])


if __name__ == "__main__":
    main()
