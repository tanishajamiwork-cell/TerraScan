"""M4 latency of the website's photo detector (standard and thorough settings), model time per photo.

Run alone (nothing else on the GPU): 5 warm-up photos, then the first 100 Open Images val photos, in order.
  .venv/bin/python src/eval/photo_latency.py
Output: results/eval/photo/latency_m4.json, keys "<size>_<imgsz>" as read by the website (src/web/app.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src/eval"))
from evaluate_photos import OUT, load  # noqa: E402
from inference.photo import infer_photo  # noqa: E402


def main() -> None:
    cfgs = [json.loads((OUT / "selection.json").read_text()),
            json.loads((OUT / "multiscale_variant_metrics.json").read_text())["config"]]
    items = load("val")[:105]
    imgs = [cv2.imread(str(ROOT / it["path"])) for it in items]
    out = json.loads((OUT / "latency_m4.json").read_text()) if (OUT / "latency_m4.json").exists() else {}
    for c in cfgs:
        sz = c["imgsz"] if isinstance(c["imgsz"], int) else tuple(c["imgsz"])
        m = YOLO(str(ROOT / c["weights"]))
        ms = [infer_photo(m, im, sz, 0.01, "mps", c.get("fuse_iou") or 0.6, c.get("max_px")).model_ms for im in imgs]
        ms = ms[5:]
        key = f"{c['size']}_" + (str(sz) if isinstance(sz, int) else "+".join(map(str, sz)))
        out[key] = {"median_ms": float(np.median(ms)), "p90_ms": float(np.percentile(ms, 90)), "photos": len(ms),
                    "weights": c["weights"]}
        print(key, out[key])
    (OUT / "latency_m4.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
