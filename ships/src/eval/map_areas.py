"""Ports-map check: count the same fixed satellite areas with every trained model, side by side.

There is no ground truth for these areas, so this is a visual comparison: one annotated image per model per area,
to be judged by eye (missed ships, land objects counted). The areas are fixed BEFORE looking at any result: a
1.2 x 0.9 km rectangle centred on the ports.json coordinate of each port below, at the map's own zoom rule. The imagery
is fetched once per area (same code as the website's /api/count_area) and every model sees the identical image.

  .venv/bin/python src/eval/map_areas.py                 -> results/map_check/<area>__<model>.jpg, summary.json/.md
  .venv/bin/python src/eval/map_areas.py --models f1_landneg b2s_mc
Imagery: Esri World Imagery (Esri, Vantor, Earthstar Geographics, GIS User Community).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.web import app as web  # noqa: E402

PORTS = ["Singapore (Pasir Panjang)", "Singapore Strait anchorage", "Mumbai (Jawaharlal Nehru Port)",
         "Rotterdam (Maasvlakte)"]
W_KM, H_KM = 1.2, 0.9
OUT = ROOT / "results/map_check"


def box(lat: float, lon: float) -> tuple[float, float, float, float]:
    dlat = H_KM / 2 / 111.32
    dlon = W_KM / 2 / (111.32 * math.cos(math.radians(lat)))
    return lat - dlat, lon - dlon, lat + dlat, lon + dlon


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", help="default: every model the website lists")
    a = ap.parse_args()
    models = a.models or [m["name"] for m in web.available_models()]
    ports = {p["name"]: p for p in json.loads((ROOT / "src/web/static/ports.json").read_text())}
    OUT.mkdir(parents=True, exist_ok=True)
    summary = json.loads((OUT / "summary.json").read_text()) if (OUT / "summary.json").exists() else {}
    for name in PORTS:
        p = ports[name]
        s, w, n, e = box(p["lat"], p["lon"])
        z = web.pick_zoom(s, w, n, e)
        t = time.perf_counter()
        img, origin, _ = web.fetch_area(s, w, n, e, z)
        fetch_s = time.perf_counter() - t
        gsd = web.gsd_at((s + n) / 2, z)
        tag = name.split(" (")[0].replace(" ", "_") + ("_" + name.split("(")[1].rstrip(")").replace(" ", "_")
                                                      if "(" in name else "")
        for m in models:
            j = web._detect_image(img, f"{tag}.jpg", fetch_s * 1e3, m, None, gsd, web.MINI_BOAT_M, True, None)
            r = web.annotated(j["session"])
            (OUT / f"{tag}__{m}.jpg").write_bytes(r.body)
            summary.setdefault(tag, {"port": name, "bounds": [s, w, n, e], "zoom": z, "gsd_m": round(gsd, 3),
                                     "size_px": list(img.shape[1::-1])})
            summary[tag][m] = {"count": j["count"], "large": j["count_large"], "medium": j["count_medium"],
                               "mini_not_counted": j["count_mini_not_counted"], "all": j["count_all_detections"]}
            print(f"{tag:28s} {m:12s} count={j['count']:3d} large={j['count_large']:2d} "
                  f"mini={j['count_mini_not_counted']:3d}")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    allm = sorted({k for v in summary.values() for k in v if isinstance(v[k], dict)})
    md = ["# Ports-map check (no ground truth: judge the images by eye)\n",
          f"Fixed {W_KM} x {H_KM} km areas centred on the ports.json coordinates; counted = ships >= 12 m. "
          "Imagery: Esri World Imagery (Esri, Vantor, Earthstar Geographics, GIS User Community).\n",
          "| Area | zoom / GSD | " + " | ".join(f"{m} counted (large)" for m in allm) + " |",
          "|---|---|" + "---|" * len(allm)]
    for tag, v in summary.items():
        md.append(f"| {v['port']} | {v['zoom']} / {v['gsd_m']} m | " + " | ".join(
            f"{v[m]['count']} ({v[m]['large']})" if m in v else "—" for m in allm) + " |")
    (OUT / "summary.md").write_text("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
