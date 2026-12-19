"""End-to-end tests of the car-counting website API with the real trained models (no mocks).

The key check: the car count the website returns for an image equals the count the offline evaluation recorded for
the same image, model and threshold (results/eval/<model>/{val,cowc}_per_scene.csv). This shows the website runs the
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
VAL = ROOT / "data/processed/car_dota/scenes/val/images"
COWC = ROOT / "data/raw/cowc/testing_scenes"
have_eval = any((ROOT / "results/eval").glob("*/val_per_scene.csv")) if (ROOT / "results/eval").exists() else False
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
    rows = _csv(ROOT / "results/eval" / model / "val_per_scene.csv")
    # fixed rule: the densest val scene, the first scene with 10-30 cars, and the first scene with no car
    dense = max(rows, key=lambda r: (int(r["gt"]), r["scene"]))
    mid = next(r for r in rows if 10 <= int(r["gt"]) <= 30)
    none = next((r for r in rows if int(r["gt"]) == 0), None)
    thr = json.loads((ROOT / "results/eval" / model / "threshold.json").read_text())["conf"]
    for r in [dense, mid] + ([none] if none else []):
        j = _post(client, _image(VAL, r["scene"]), model)
        assert j["is_default_threshold"] and abs(j["conf"] - thr) < 1e-9
        assert j["tiles"] == int(r["tiles"]), r["scene"]
        assert j["count"] == int(r["pred"]), r["scene"]
        assert j["count_large_vehicles"] == int(r["large_pred"]), r["scene"]
        assert len(j["detections"]) == j["count_all_vehicles"]


def test_count_equals_offline_evaluation_on_external_cowc(client, model):
    f = ROOT / "results/eval" / model / "cowc_per_scene.csv"
    if not f.exists():
        pytest.skip("COWC not evaluated yet")
    r = max(_csv(f), key=lambda r: (int(r["gt"]), r["scene"]))  # the busiest COWC car park
    j = _post(client, _image(COWC, r["scene"]), model)
    assert j["count"] == int(r["pred"])


def test_drone_image_type_equals_offline_carpk_scale(client, model):
    """Image type "drone" (x0.4) must give the count the offline CARPK evaluation recorded at x0.4."""
    f = ROOT / "results/eval" / model / "carpk_scale0.4_per_scene.csv"
    if not f.exists():
        pytest.skip("CARPK x0.4 not evaluated for this model")
    r = _csv(f)[0]  # fixed rule: the first frame of the CARPK test list
    img = next((ROOT / "data/raw/carpk/CARPK_devkit/data/Images").glob(r["scene"] + ".*"))
    j = _post(client, img, model, image_kind="drone")
    thr = json.loads((ROOT / "results/eval" / model / "threshold.json").read_text())["conf"]
    assert j["input_scale"] == 0.4 and j["image"]["width"] == int(r["width"])
    assert not j["tta"] and abs(j["conf"] - thr) < 1e-9  # evaluated offline without TTA at the plain val threshold
    assert j["expected_error_kind"] and j["expected_error_kind"]["scenes"] == 459
    assert j["count"] == int(r["pred"])


def test_coarse_image_type_equals_offline_lowres(client, model):
    """Image type "coarse" (x2) on a DOTA val scene degraded to 0.3 m/px must give the offline low-res count."""
    f = ROOT / "results/eval" / model / "lowres/val_u2_per_scene.csv"
    if not f.exists():
        pytest.skip("low-resolution experiment not run for this model")
    import cv2
    sys.path.insert(0, str(ROOT / "src/eval"))
    from lowres import TARGET_GSD, gsd_of
    r = next(r for r in _csv(f) if 10 <= int(r["gt"]) <= 30)  # fixed rule: first val scene with 10-30 cars
    img = cv2.imread(str(_image(VAL, r["scene"])))
    d = gsd_of("val")[r["scene"]] / TARGET_GSD
    low = cv2.resize(img, (max(1, round(img.shape[1] * d)), max(1, round(img.shape[0] * d))), interpolation=cv2.INTER_AREA)
    ok, png = cv2.imencode(".png", low)
    tmp = ROOT / "results/eval" / model / "lowres" / f"_test_{r['scene']}_0.3m.png"
    tmp.write_bytes(png.tobytes())
    try:
        j = _post(client, tmp, model, image_kind="coarse")
    finally:
        tmp.unlink()
    assert j["input_scale"] == 2.0 and not j["tta"]
    assert j["expected_error_kind"] and j["expected_error_kind"]["scenes"] == 21
    assert j["count"] == int(r["pred"]), (r["scene"], j["count"], r["pred"])


def test_rethreshold_and_downloads_are_consistent(client, model):
    rows = _csv(ROOT / "results/eval" / model / "val_per_scene.csv")
    scene = next(r for r in rows if 10 <= int(r["gt"]) <= 30)["scene"]
    j = _post(client, _image(VAL, scene), model)
    sid = j["session"]
    hi = client.post("/api/threshold", data={"session": sid, "conf": "0.95"}).json()
    lo = client.post("/api/threshold", data={"session": sid, "conf": "0.10"}).json()
    assert hi["count_all_vehicles"] <= j["count_all_vehicles"] <= lo["count_all_vehicles"]
    assert not hi["is_default_threshold"]
    back = client.post("/api/threshold", data={"session": sid, "conf": str(j["conf"])}).json()
    assert back["count"] == j["count"] and back["is_default_threshold"]
    rows = client.get(f"/api/detections/{sid}.csv").text.strip().splitlines()
    assert len(rows) - 1 == back["count_all_vehicles"]
    assert sum(r.split(",")[1] == "car" for r in rows[1:]) == back["count"]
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
        r = client.post("/api/detect", files={"file": ("a.jpg", f, "image/jpeg")},
                        data={"model": model, "image_kind": "fisheye"})
    assert r.status_code == 400


def test_coreml_engine_equals_offline_coreml_evaluation(client, model):
    """Engine "coreml" (Core ML FP16 on the Neural Engine) must give the count of the offline evaluation of the same
    exported file (results/eval/<model>/coreml_fp16/val_per_scene.csv), at that file's own val threshold."""
    f = ROOT / "results/eval" / model / "coreml_fp16/val_per_scene.csv"
    if not f.exists():
        pytest.skip("Core ML export not evaluated for this model")
    thr = json.loads((ROOT / "results/eval" / model / "coreml_fp16/threshold.json").read_text())["conf"]
    r = next(r for r in _csv(f) if 10 <= int(r["gt"]) <= 30)  # fixed rule: first val scene with 10-30 cars
    j = _post(client, _image(VAL, r["scene"]), model, engine="coreml")
    assert j["engine"] == "coreml" and not j["tta"] and abs(j["conf"] - thr) < 1e-9
    assert j["count"] == int(r["pred"]) and j["tiles"] == int(r["tiles"])
    assert j["expected_error"]["on"].endswith("(Core ML FP16 file)")


def test_examples_are_served_with_ground_truth(client):
    ex = client.get("/api/examples").json()["examples"]
    assert ex and all(e["ground_truth_car_count"] is not None for e in ex)
    img = client.get(f"/api/example/{ex[0]['id']}")
    assert img.status_code == 200 and len(img.content) > 1000
    assert client.get("/api/example/nope").status_code == 404


def test_bad_engine_is_rejected(client, model):
    any_img = next(VAL.iterdir())
    with open(any_img, "rb") as f:
        r = client.post("/api/detect", files={"file": ("a.jpg", f, "image/jpeg")},
                        data={"model": model, "engine": "tensorrt"})
    assert r.status_code == 400
