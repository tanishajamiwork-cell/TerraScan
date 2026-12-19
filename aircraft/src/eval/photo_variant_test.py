"""Report-only comparison: the best multi-scale photo candidate on val (not deployed; the deployed photo detector was
fixed by the pre-declared rule in evaluate_photos.py) evaluated on the Open Images TEST photos at its own val threshold.

  .venv/bin/python src/eval/photo_variant_test.py
"""
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "src/eval"))
from evaluate_photos import OUT, cand_raws, evaluate, load, report, select, weights_for  # noqa: E402

rows = [r for r in csv.DictReader(open(OUT / "candidates_val.csv")) if r["fuse_iou"] not in ("", "None")]
best = min(rows, key=lambda r: (round(float(r["MAE"]), 4), -float(r["F1"])))   # same rule, among multi-scale only
imgsz, fi, mp, conf = tuple(json.loads(best["imgsz"])), float(best["fuse_iou"]), float(best["max_px"]), float(best["conf"])
res = {"candidate": best["candidate"], "val": {"MAE": float(best["MAE"]), "F1": float(best["F1"]), "conf": conf},
       "config": {"size": best["size"], "weights": weights_for(best["size"]), "imgsz": list(imgsz),
                  "fuse_iou": fi, "max_px": mp, "conf": conf, "extra_nms": None}}
for split in ("val", "test"):
    items = load(split)
    raws = cand_raws(best["size"], imgsz, split, items, "mps", fi, mp)
    m, _ = evaluate(raws, items, conf, None, select, with_ap=True)
    m3, _ = evaluate(raws, items, conf, None, select, subset=lambda it: len(it["gt"]) >= 3)
    res[split + "_all"], res[split + "_ge3"] = m, m3
    print(split, best["candidate"], report(m), "\n  >=3:", report(m3))
(OUT / "multiscale_variant_metrics.json").write_text(json.dumps(res, indent=1))
