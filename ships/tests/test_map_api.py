"""Tests of the ports map (/map, /ports.json, /api/count_area).

The geometry is checked exactly (Web-Mercator pixel <-> lat/lon, ground resolution). The area endpoint is checked
offline: the satellite tile download is replaced by tiles cut from a real DOTA validation scene, so the test needs no
internet and the count can be compared with the same image uploaded through /api/detect.
  .venv/bin/python -m pytest -q tests/test_map_api.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
VAL = ROOT / "data/processed/ship_dota/scenes/val/images"
have_models = any((ROOT / "runs").glob("*/weights/best.pt"))


def test_mercator_round_trip_and_ground_resolution():
    from src.web import app as web
    for lon, lat, z in [(103.77, 1.27, 19), (72.94, 18.95, 18), (-118.23, 33.75, 19), (4.05, 51.95, 18)]:
        x, y = web.lonlat_to_px(lon, lat, z)
        lon2, lat2 = web.px_to_lonlat(x, y, z)
        assert abs(lon2 - lon) < 1e-9 and abs(lat2 - lat) < 1e-9
    assert abs(web.gsd_at(0, 19) - 0.2986) < 1e-3          # standard Web-Mercator table value
    assert abs(web.gsd_at(60, 18) - 0.5972 / 2) < 1e-3      # halves at 60 degrees latitude


def test_zoom_choice_and_size_limit():
    from src.web import app as web
    s, w = 1.26, 103.76
    assert web.pick_zoom(s, w, s + 0.008, w + 0.012) == 19   # ~1.3 x 0.9 km fits at 0.3 m/px
    assert web.pick_zoom(s, w, s + 0.016, w + 0.024) == 18   # ~2.7 x 1.8 km needs 0.6 m/px
    assert web.pick_zoom(s, w, s + 0.2, w + 0.2) is None     # far too large: refused, never down-sampled


def test_ports_file_is_valid():
    ports = json.loads((ROOT / "src/web/static/ports.json").read_text())
    assert len(ports) >= 40
    for p in ports:
        assert p["name"] and -85 < p["lat"] < 85 and -180 <= p["lon"] <= 180


@pytest.mark.skipif(not have_models or not VAL.exists(), reason="trained weights / data missing")
def test_area_count_equals_upload_count(monkeypatch):
    """Tiles are served from a real val scene; the area count must equal the upload count of the same pixels."""
    from fastapi.testclient import TestClient
    from src.web import app as web
    client = TestClient(web.app)
    model = next(m["name"] for m in client.get("/api/models").json()["models"] if m["recommended"])
    scene = cv2.imread(str(sorted(VAL.glob("*.jpg"))[0]))
    z, lat0, lon0 = 19, 1.27, 103.77
    gx0, gy0 = (int(v) // 256 * 256 for v in web.lonlat_to_px(lon0, lat0, z))   # tile-aligned origin

    def fake_tile(zz, x, y):
        tile = np.zeros((256, 256, 3), np.uint8)
        px, py = x * 256 - gx0, y * 256 - gy0
        part = scene[max(py, 0):py + 256, max(px, 0):px + 256]
        if px >= 0 and py >= 0:
            tile[:part.shape[0], :part.shape[1]] = part
        return tile
    monkeypatch.setattr(web, "_tile", fake_tile)
    w = h = 1024
    west, north = web.px_to_lonlat(gx0, gy0, z)
    east, south = web.px_to_lonlat(gx0 + w, gy0 + h, z)
    r = client.post("/api/count_area", data={"south": south, "west": west, "north": north, "east": east,
                                             "model": model})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["area"]["zoom"] == z and abs(j["area"]["gsd_m"] - web.gsd_at((south + north) / 2, z)) < 1e-3
    assert len(j["area"]["polygons_latlon"]) == len(j["detections"])
    crop = np.zeros((h, w, 3), np.uint8)
    part = scene[:h, :w]
    crop[:part.shape[0], :part.shape[1]] = part
    ok, buf = cv2.imencode(".png", crop)
    up = client.post("/api/detect", files={"file": ("crop.png", buf.tobytes(), "image/png")},
                     data={"model": model, "gsd": str(j["area"]["gsd_m"])}).json()
    assert up["count"] == j["count"]
    # every ship polygon lies inside the selected area
    for poly in j["area"]["polygons_latlon"]:
        for lat, lon in poly:
            assert south - 1e-6 <= lat <= north + 1e-6 and west - 1e-6 <= lon <= east + 1e-6


@pytest.mark.skipif(not have_models, reason="trained weights missing")
def test_area_too_large_or_invalid_is_refused():
    from fastapi.testclient import TestClient
    from src.web import app as web
    client = TestClient(web.app)
    model = client.get("/api/models").json()["models"][0]["name"]
    big = client.post("/api/count_area", data={"south": 1.0, "west": 103.5, "north": 1.4, "east": 104.0, "model": model})
    assert big.status_code == 413 and "too large" in big.json()["detail"]
    bad = client.post("/api/count_area", data={"south": 2.0, "west": 103.5, "north": 1.0, "east": 104.0, "model": model})
    assert bad.status_code == 400
    assert client.get("/map").status_code == 200 and client.get("/ports.json").status_code == 200
    assert math.isfinite(web.gsd_at(84.9, 18))
