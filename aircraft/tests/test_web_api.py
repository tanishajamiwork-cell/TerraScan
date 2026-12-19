"""End-to-end tests of the website API with the real trained models (no mocks).

The key check: the count the website returns for an image equals the count the offline evaluation recorded for the
same image, model and threshold (results/eval/.../*_per_scene.csv, *_per_image.csv). This shows the website runs the
evaluated pipeline itself, and not a separate or simulated one.

Skipped automatically when the weights or evaluation files are missing (e.g. a fresh clone without runs/).
  .venv/bin/python -m pytest -q tests/test_web_api.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
SCENES = ROOT / "data/processed/aircraft_dota/scenes/val/images"
PHOTO_SEL = ROOT / "results/eval/photo/selection.json"
need = [ROOT / "runs/b0_hbb/weights/best.pt", ROOT / "results/eval/b0_hbb/val_per_scene.csv", PHOTO_SEL,
        ROOT / "results/eval/photo/test_per_image.csv", ROOT / "data/openimages/test.json"]
pytestmark = pytest.mark.skipif(not all(p.exists() for p in need), reason="trained weights / evaluation files missing")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from src.web.app import app
    return TestClient(app)


def _post(client, path: Path, **form):
    with open(path, "rb") as f:
        r = client.post("/api/detect", files={"file": (path.name, f, "image/jpeg")},
                        data={"model": "b0_hbb", **{k: str(v) for k, v in form.items()}})
    assert r.status_code == 200, r.text
    return r.json()


def _csv(path: Path, key: str) -> dict[str, dict]:
    return {r[key]: r for r in csv.DictReader(open(path))}


@pytest.mark.parametrize("scene", ["P2219", "P0207"])
def test_satellite_count_equals_offline_evaluation(client, scene):
    offline = _csv(ROOT / "results/eval/b0_hbb/val_per_scene.csv", "scene")[scene]
    j = _post(client, SCENES / f"{scene}.jpg", image_type="satellite")
    assert j["route"]["type"] == "satellite"
    assert j["is_default_threshold"] and j["conf"] == json.loads((ROOT / "results/eval/b0_hbb/threshold.json").read_text())["conf"]
    assert j["tiles"] == int(offline["tiles"])
    assert j["count"] == int(offline["pred"])
    assert len(j["detections"]) == j["count"]


def test_photo_count_equals_offline_evaluation(client):
    sel = json.loads(PHOTO_SEL.read_text())
    offline = _csv(ROOT / "results/eval/photo/test_per_image.csv", "image")
    items = {it["id"]: it for it in json.loads((ROOT / "data/openimages/test.json").read_text())}
    picked = [i for i, r in offline.items() if int(r["gt"]) >= 3 and i in items][:3]
    assert picked
    for iid in picked:
        j = _post(client, ROOT / items[iid]["path"], image_type="photo")
        assert j["route"]["type"] == "photo" and j["tiles"] == 1
        assert abs(j["conf"] - sel["conf"]) < 1e-9
        assert j["count"] == int(offline[iid]["pred"]), iid


def test_auto_routes_a_satellite_scene_to_the_satellite_path(client):
    j = _post(client, SCENES / "P0207.jpg", image_type="auto")
    assert j["route"]["auto"] and j["route"]["p_photo"] is not None
    assert j["route"]["type"] == "satellite"


def test_rethreshold_and_downloads_are_consistent(client):
    j = _post(client, SCENES / "P0207.jpg", image_type="satellite")
    sid = j["session"]
    hi = client.post("/api/threshold", data={"session": sid, "conf": "0.95"}).json()
    lo = client.post("/api/threshold", data={"session": sid, "conf": "0.10"}).json()
    assert hi["count"] <= j["count"] <= lo["count"]
    assert not hi["is_default_threshold"]
    back = client.post("/api/threshold", data={"session": sid, "conf": str(j["conf"])}).json()
    assert back["count"] == j["count"] and back["is_default_threshold"]
    rows = client.get(f"/api/detections/{sid}.csv").text.strip().splitlines()
    assert len(rows) - 1 == back["count"]
    img = client.get(f"/api/annotated/{sid}.jpg")
    assert img.status_code == 200 and img.content[:2] == b"\xff\xd8"


def test_bad_inputs_are_rejected(client):
    r = client.post("/api/detect", files={"file": ("x.jpg", b"not an image", "image/jpeg")}, data={"model": "b0_hbb"})
    assert r.status_code == 400
    with open(SCENES / "P0207.jpg", "rb") as f:
        r = client.post("/api/detect", files={"file": ("a.jpg", f, "image/jpeg")}, data={"model": "no_such_model"})
    assert r.status_code == 404
    assert client.post("/api/threshold", data={"session": "expired", "conf": "0.5"}).status_code == 404


def test_photo_model_is_not_offered_as_a_satellite_model(client):
    names = [m["name"] for m in client.get("/api/models").json()["models"]]
    assert names and not any(n.startswith("photo_") for n in names)


def test_map_geometry_round_trips():
    from src.web import map_tiles as mt
    s, w, n, e = 33.9395, -118.4215, 33.9460, -118.4085
    W, H = mt.box_size_m(s, w, n, e)
    x0, y0 = mt.to_merc(w, s)
    x1, y1 = mt.to_merc(e, n)
    px_w, px_h = round(W / 0.3), round(H / 0.3)
    f = {"merc": (x0, y1, (x1 - x0) / px_w, (y1 - y0) / px_h)}
    assert mt.pixel_to_latlon(f, 0, 0) == pytest.approx((n, w), abs=1e-7)
    assert mt.pixel_to_latlon(f, px_w, px_h) == pytest.approx((s, e), abs=1e-7)
    assert mt.from_merc(*mt.to_merc(-118.4, 33.94)) == pytest.approx((-118.4, 33.94), abs=1e-9)


def test_map_count_runs_the_same_pipeline_as_an_upload(client, monkeypatch):
    """The map endpoint must give the same count as uploading the same picture (no network: the imagery fetch is
    replaced by a local validation scene) and must return a latitude/longitude for every detection."""
    import cv2
    from src.web import app as webapp
    img = cv2.imread(str(SCENES / "P0207.jpg"))
    box = {"south": 33.9395, "west": -118.4215, "north": 33.9460, "east": -118.4085}
    x0, y0 = webapp.map_tiles.to_merc(box["west"], box["south"])
    x1, y1 = webapp.map_tiles.to_merc(box["east"], box["north"])
    fake = {"image": img, "m_per_px": 0.3, "parts": 1, "parts_missing": 0, "fetch_ms": 0.0, "box": box,
            "merc": (x0, y1, (x1 - x0) / img.shape[1], (y1 - y0) / img.shape[0]), "size_m": (1201, 719)}
    monkeypatch.setattr(webapp.map_tiles, "fetch_box", lambda *a, **k: dict(fake))
    m = client.post("/api/map_count", data={k: str(v) for k, v in box.items()})
    assert m.status_code == 200, m.text
    m = m.json()
    up = _post(client, SCENES / "P0207.jpg", image_type="satellite")
    assert m["count"] == up["count"] and m["model"] == up["model"] == "b0_hbb"
    assert len(m["map"]["detections"]) == m["count"]
    for d in m["map"]["detections"]:
        lat, lon = d["center"]
        assert box["south"] <= lat <= box["north"] and box["west"] <= lon <= box["east"]
    rows = client.get(f"/api/detections/{m['session']}.csv").text.strip().splitlines()
    assert rows[0].endswith("latitude,longitude") and len(rows) - 1 == m["count"]
    assert client.get(m["map"]["image_url"]).content[:2] == b"\xff\xd8"


def test_map_count_rejects_bad_boxes(client):
    bad = {"south": 34.0, "west": -118.4, "north": 33.9, "east": -118.3}          # south > north
    assert client.post("/api/map_count", data={k: str(v) for k, v in bad.items()}).status_code == 400
    big = {"south": 33.90, "west": -118.45, "north": 33.95, "east": -118.38}       # 6.5 x 5.5 km: refused before fetching
    r = client.post("/api/map_count", data={k: str(v) for k, v in big.items()})
    assert r.status_code == 400 and "too large" in r.json()["detail"]
