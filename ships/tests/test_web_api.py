"""End-to-end tests of the ship-counting website API with the real trained models (no mocks).

The key check: the ship count (and, with the scene's GSD, the large-ship / small-boat split) the website returns for an image equals the count the offline evaluation recorded for
the same image, model and threshold (results/eval/<model>/val_twoscale_per_scene.csv: full-size + half-size pass). This shows the website runs the
evaluated pipeline itself, and not a separate or simulated one.

The model under test is the website's recommended (lowest validation count error) model. Skipped automatically when
weights or evaluation files are missing.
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
VAL = ROOT / "data/processed/ship_dota/scenes/val/images"
have_eval = any((ROOT / "results/eval").glob("*/val_twoscale_per_scene.csv")) if (ROOT / "results/eval").exists() else False
pytestmark = pytest.mark.skipif(not have_eval, reason="trained weights / evaluation files missing")


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient
    from src.web.app import app
    return TestClient(app)


@pytest.fixture(scope="module")
def model(client):
    ms = client.get("/api/models").json()["models"]
    rec = [m["name"] for m in ms if m["recommended"]]
    assert rec, "no recommended model"
    return rec[0]


def _post(client, path: Path, model: str, **form):
    form.setdefault("verify_ships", "false")  # the offline per-scene files are without the double-check (own test)
    with open(path, "rb") as f:
        r = client.post("/api/detect", files={"file": (path.name, f, "image/png" if path.suffix == ".png" else "image/jpeg")},
                        data={"model": model, **{k: str(v) for k, v in form.items()}})
    assert r.status_code == 200, r.text
    return r.json()


def _csv(path: Path) -> list[dict]:
    return sorted(csv.DictReader(open(path)), key=lambda r: r["scene"])


def _image(folder: Path, scene: str) -> Path:
    return next(folder.glob(scene + ".*"))


def test_count_equals_offline_evaluation_on_val_scenes(client, model):
    rows = _csv(ROOT / "results/eval" / model / "val_twoscale_per_scene.csv")
    # fixed rule: the densest val scene, the first scene with 10-30 ships, the first scene with no ship, and the first
    # scene where the half-size pass contributed a long ship (so the two-scale merge itself is checked)
    dense = max(rows, key=lambda r: (int(r["gt"]), r["scene"]))
    mid = next(r for r in rows if 10 <= int(r["gt"]) <= 30)
    none = next((r for r in rows if int(r["gt"]) == 0), None)
    long = next((r for r in rows if int(r["long_from_half_size"]) > 0), None)
    thr = json.loads((ROOT / "results/eval" / model / "threshold.json").read_text())["conf"]
    for r in [dense, mid] + [x for x in (none, long) if x]:
        gsd = {"gsd": r["gsd"]} if r.get("gsd") else {}
        j = _post(client, _image(VAL, r["scene"]), model, **gsd)
        assert j["is_default_threshold"] and abs(j["conf"] - thr) < 1e-9
        assert j["tiles"] == int(r["tiles"]), r["scene"]
        assert j["count_all_detections"] == int(r["pred"]), r["scene"]
        assert j["long_from_half_size"] == int(r["long_from_half_size"]), r["scene"]
        assert len(j["detections"]) == j["count_all_detections"]
        if gsd:  # default 12 m limit: the headline equals the offline count of ships >= 12 m
            assert j["mini_boat_filter"] and j["min_length_m"] == 12.0
            assert j["count"] == int(r["pred_ge12m"]), r["scene"]
            assert j["count"] + j["count_mini_not_counted"] == int(r["pred"]), r["scene"]
            assert j["count_large"] == int(r["pred_large"]), r["scene"]
            assert j["count_medium"] + j["count_mini_not_counted"] == int(r["pred_small"]), r["scene"]
            assert sum(d["counted"] for d in j["detections"]) == j["count"]
        else:  # no resolution: lengths unknown, so nothing is left out
            assert j["count"] == int(r["pred"]) and not j["mini_boat_filter"], r["scene"]


def test_mini_boat_limit_can_be_changed(client, model):
    rows = _csv(ROOT / "results/eval" / model / "val_twoscale_per_scene.csv")
    r = next(x for x in rows if x["gsd"] and int(x["pred_ge12m"]) < int(x["pred"]))  # a scene with mini boats
    j = _post(client, _image(VAL, r["scene"]), model, gsd=r["gsd"])
    assert j["count"] == int(r["pred_ge12m"]) < int(r["pred"])
    sid, c = j["session"], str(j["conf"])
    all_ = client.post("/api/threshold", data={"session": sid, "conf": c, "min_length_m": "0"}).json()
    assert all_["count"] == int(r["pred"]) and all_["count_mini_not_counted"] == 0
    strict = client.post("/api/threshold", data={"session": sid, "conf": c, "min_length_m": "30"}).json()
    assert strict["count"] <= j["count"] and strict["expected_error_no_mini"] is None
    rows_csv = client.get(f"/api/detections/{sid}.csv").text.strip().splitlines()
    assert len(rows_csv) - 1 == strict["count_all_detections"]
    assert sum(x.split(",")[3] == "yes" for x in rows_csv[1:]) == strict["count"]


def test_rethreshold_and_downloads_are_consistent(client, model):
    rows = _csv(ROOT / "results/eval" / model / "val_twoscale_per_scene.csv")
    scene = next(r for r in rows if 10 <= int(r["gt"]) <= 30)["scene"]
    j = _post(client, _image(VAL, scene), model)
    sid = j["session"]
    hi = client.post("/api/threshold", data={"session": sid, "conf": "0.95"}).json()
    lo = client.post("/api/threshold", data={"session": sid, "conf": "0.10"}).json()
    assert hi["count"] <= j["count"] <= lo["count"]
    assert not hi["is_default_threshold"]
    back = client.post("/api/threshold", data={"session": sid, "conf": str(j["conf"])}).json()
    assert back["count"] == j["count"] and back["is_default_threshold"]
    rows = client.get(f"/api/detections/{sid}.csv").text.strip().splitlines()
    assert len(rows) - 1 == back["count_all_detections"] == back["count"]  # no resolution: nothing left out
    assert all(r.split(",")[1] == "ship" for r in rows[1:])
    img = client.get(f"/api/annotated/{sid}.jpg")
    assert img.status_code == 200 and img.content[:2] == b"\xff\xd8"


def test_bad_inputs_are_rejected(client, model):
    r = client.post("/api/detect", files={"file": ("x.jpg", b"not an image", "image/jpeg")}, data={"model": model})
    assert r.status_code == 400
    any_img = next(VAL.iterdir())
    with open(any_img, "rb") as f:
        r = client.post("/api/detect", files={"file": ("a.jpg", f, "image/jpeg")}, data={"model": "no_such_model"})
    assert r.status_code == 404
    assert client.post("/api/threshold", data={"session": "expired", "conf": "0.5"}).status_code == 404
    with open(any_img, "rb") as f:
        r = client.post("/api/detect", files={"file": ("a.jpg", f, "image/jpeg")}, data={"model": model, "gsd": "-1"})
    assert r.status_code == 400
    with open(any_img, "rb") as f:
        r = client.post("/api/detect", files={"file": ("a.jpg", f, "image/jpeg")},
                        data={"model": model, "min_length_m": "-5"})
    assert r.status_code == 400


def test_long_ship_switch(client, model):
    rows = _csv(ROOT / "results/eval" / model / "val_twoscale_per_scene.csv")
    r = next((x for x in rows if int(x["long_from_half_size"]) > 0), None)
    if r is None:
        pytest.skip("no val scene with a long ship from the half-size pass")
    on = _post(client, _image(VAL, r["scene"]), model)
    assert on["long_ship_pass"] and on["long_from_half_size"] == int(r["long_from_half_size"])
    sid, c = on["session"], str(on["conf"])
    off = client.post("/api/threshold", data={"session": sid, "conf": c, "long_ships": "false"}).json()
    one = _csv(ROOT / "results/eval" / model / "val_per_scene.csv")   # offline one-scale evaluation
    assert not off["long_ship_pass"] and off["long_from_half_size"] == 0
    assert off["count_all_detections"] == int(next(x for x in one if x["scene"] == r["scene"])["pred"])
    back = client.post("/api/threshold", data={"session": sid, "conf": c, "long_ships": "true"}).json()
    assert back["count_all_detections"] == on["count_all_detections"]
    off2 = _post(client, _image(VAL, r["scene"]), model, long_ships="false")
    assert off2["count_all_detections"] == off["count_all_detections"]


def test_port_activity_index(client, model):
    """Ships per km² = counted ships / (width x height x GSD²); without a resolution only ships per megapixel."""
    from src.web.app import activity_index
    rows = _csv(ROOT / "results/eval" / model / "val_twoscale_per_scene.csv")
    r = next(x for x in rows if x["gsd"] and int(x["pred_ge12m"]) > 0)
    j = _post(client, _image(VAL, r["scene"]), model, gsd=r["gsd"])
    a, w, h, g = j["activity"], j["image"]["width"], j["image"]["height"], float(r["gsd"])
    km2 = w * h * g * g / 1e6
    assert a["basis"] == "whole image" and abs(a["area_km2"] - km2) < 1e-3
    assert abs(a["ships_per_km2"] - j["count"] / km2) < 0.01
    assert abs(a["large_ships_per_km2"] - j["count_large"] / km2) < 0.01
    no = _post(client, _image(VAL, r["scene"]), model)["activity"]
    assert no["ships_per_km2"] is None and no["area_km2"] is None
    assert abs(no["ships_per_megapixel"] - j["count_all_detections"] / (w * h / 1e6)) < 0.01
    # ports map: the selected rectangle is the area, not the stitched image
    geo = activity_index(10, 2, 4000, 3000, 0.3, {"width_km": 1.0, "height_km": 0.5})
    assert geo["basis"] == "selected map area" and geo["ships_per_km2"] == 20.0 and geo["large_ships_per_km2"] == 4.0


def test_double_check_matches_offline_evaluation(client, model):
    """With the second-stage ship check on, the website count equals the offline verified evaluation
    (src/eval/eval_verifier.py, val cut-off), and switching it off restores the plain count."""
    f = ROOT / "results/eval" / model / "val_twoscale_verified_per_scene.csv"
    if not f.exists():
        pytest.skip("no verifier evaluation for this model")
    rows = _csv(f)
    removed = [r for r in rows if int(r["pred"]) < int(r["pred_plain"])]
    picks = ([max(removed, key=lambda r: int(r["pred_plain"]) - int(r["pred"]))] if removed else []) + \
            [max(rows, key=lambda r: (int(r["gt"]), r["scene"]))]
    for r in picks:
        on = _post(client, _image(VAL, r["scene"]), model, verify_ships="true", min_length_m=0)
        assert on["ship_check"] and on["ship_check_available"], r["scene"]
        assert on["count"] == int(r["pred"]), r["scene"]
        assert on["count"] + on["count_not_ships"] == int(r["pred_plain"]) == on["count_all_detections"], r["scene"]
        assert sum(d["counted"] for d in on["detections"]) == on["count"]
        assert all(d["ship_prob"] is not None for d in on["detections"])
        off = client.post("/api/threshold", data={"session": on["session"], "conf": str(on["conf"]),
                                                  "verify_ships": "false"}).json()
        assert off["count"] == int(r["pred_plain"]) and off["count_not_ships"] == 0 and not off["ship_check"]
