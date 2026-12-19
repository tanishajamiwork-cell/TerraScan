"""Train one detector of the comparison with the shared hyper-parameters.

Examples
  # B1: YOLO26s-OBB baseline, COCO-pretrained backbone (never DOTA-pretrained: avoids test leakage)
  python src/train/train.py --model yolo26s-obb.yaml --weights weights/pretrained/yolo26s.pt --name b1_yolo26s_obb
  # P-giam: MRC/GIAM global context replaces C2PSA self-attention
  python src/train/train.py --model configs/models/yolo26s-obb-giam.yaml --weights weights/pretrained/yolo26s.pt --name p_giam
Any extra `key=value` pairs override configs/train/base_obb.yaml, e.g. `epochs=1 fraction=0.1`.
Outputs: runs/<name>/ with weights/{best,last}.pt, results.csv (per-epoch train/val losses + metrics), args.yaml.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from models.mrc import register  # noqa: E402

register()
from ultralytics import YOLO  # noqa: E402


def parse_val(v: str):
    try:
        return yaml.safe_load(v)
    except Exception:
        return v


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--weights", default=None, help="pretrained checkpoint to transfer matching layers from")
    ap.add_argument("--cfg", default=str(ROOT / "configs/train/base_obb.yaml"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("overrides", nargs="*", help="key=value")
    a = ap.parse_args()

    cfg = yaml.safe_load(Path(a.cfg).read_text())
    cfg.update({k: parse_val(v) for k, v in (o.split("=", 1) for o in a.overrides)})
    cfg["data"] = str((ROOT / cfg["data"]).resolve())
    model = YOLO(a.model)
    if a.weights:
        model.load(a.weights)
    model.train(**cfg, device=a.device, project=str(ROOT / "runs"), name=a.name, exist_ok=True, plots=True)


if __name__ == "__main__":
    main()
