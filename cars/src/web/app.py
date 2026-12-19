"""Parking-lot car counting website (FastAPI), backed by the trained models in runs/<name>/weights/best.pt.

  .venv/bin/python -m uvicorn src.web.app:app --port 8010      (from the project root)  ->  http://127.0.0.1:8010

Adapted from Project 1 (aircraft). Every number the page shows comes from the model: an upload is tiled and run through
the detector once (tile detections are kept at a low confidence floor), and moving the threshold under Advanced
re-runs only the count-aware merge on those real detections (src/inference/tiled.py). Nothing is precomputed, cached
across images, or simulated. The headline is the number of cars (class 0); large vehicles (buses, trucks, trailers)
are counted separately.
"""
from __future__ import annotations

import io
import json
import sys
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from inference.tiled import CAR, CLASS_NAMES, infer_raw, merge  # noqa: E402
from models.mrc import register  # noqa: E402

register()
from ultralytics import YOLO  # noqa: E402

import torch  # noqa: E402

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
CONF_FLOOR = 0.05          # tile detections kept for re-thresholding; the threshold cannot go below this
MAX_UPLOAD_MB = 60
MAX_PIXELS = 12000 * 12000
DESCRIPTIONS = {
    "b1_obb": "YOLO26s, oriented boxes (baseline)",
    "b0_hbb": "YOLO26s, horizontal boxes",
    "p2_obb_p2": "YOLO26s-OBB + P2 small-object level",
    "e0_n_obb": "YOLO26n, oriented boxes (edge)",
    "m1_m_obb": "YOLO26m, oriented boxes",
    "p1_obb_giam": "YOLO26s-OBB + MRC/GIAM",
}
COLOURS = {0: (0, 255, 255), 1: (255, 160, 0)}  # BGR: car yellow, large vehicle blue
# Image type -> input scale applied before the tiled inference, each measured OFFLINE on data the test sets never touch:
#   drone  : x0.4, chosen on CARPK's three training car parks (src/eval/carpk_scale.py; cars ~75 px -> ~30 px)
#   coarse : x2, chosen on DOTA val degraded to 0.3 m/px (src/eval/lowres.py; cars ~15 px -> ~30 px)
# Down-scaling uses area interpolation and up-scaling bicubic, exactly as in those evaluations.
IMAGE_KINDS = {"satellite": (1.0, "Satellite / aerial photo, about 0.1-0.2 m per pixel (as trained)"),
               "drone": (0.4, "Low-altitude drone photo, cars about 60-90 px long (shrunk x0.4)"),
               "coarse": (2.0, "Coarse satellite / map imagery, about 0.3 m per pixel (enlarged x2)")}

# Inference engine. "pytorch" is the evaluated reference (all report tables). "coreml" runs the Core ML FP16 export on
# the M4 Neural Engine (Phase 7), with ITS OWN threshold chosen on val (results/eval/<model>/coreml_fp16/threshold.json)
# and its own measured test error; no TTA (not evaluated for exported files).
ENGINES = {"pytorch": "PyTorch, M4 GPU (the evaluated reference)",
           "coreml": "Core ML FP16, M4 Neural Engine (faster edge deployment)"}
COREML_VARIANT = "coreml_fp16"
# One-click examples for demonstrations: the images of src/web/make_demo.py (fixed rule, chosen before any output was
# seen). Ground truth comes from the stored demo replies and is shown for comparison only; the model never sees it.
EXAMPLES = [
    ("cowc_busy", "COWC Utah car park (external, 881 cars)", "data/raw/cowc/testing_scenes/12TVK440540_CROP_05.png",
     "satellite", "cowc_12TVK440540_CROP_05"),
    ("dota_dense", "DOTA densest test scene", "data/processed/car_dota/scenes/test/images/P1478.jpg", "satellite",
     "test_P1478"),
    ("dota_small", "DOTA small scene", "data/processed/car_dota/scenes/test/images/P0003.jpg", "satellite",
     "test_P0003"),
    ("dota_airport", "DOTA airport (no car labels in DOTA)", "data/processed/car_dota/scenes/test/images/P1854.jpg",
     "satellite", "test_P1854"),
    ("carpk_drone", "CARPK drone frame (use type: drone)", "data/raw/carpk/CARPK_devkit/data/Images/20161225_TPZ_00001.png",
     "drone", "carpk_20161225_TPZ_00001_drone"),
    ("pucpr_oblique", "PUCPR+ oblique camera (out of scope)", "data/raw/carpk/PUCPR+_devkit/data/Images/670_Rainy.jpg",
     "satellite", "pucpr_670_Rainy"),
]

@asynccontextmanager
async def _lifespan(_app):
    _warm_up()  # background thread; the server answers immediately
    yield


app = FastAPI(title="Parking-lot car counting", lifespan=_lifespan)
_models: dict[str, YOLO] = {}
_lock = threading.Lock()                         # one inference at a time on the GPU
_sessions: "OrderedDict[str, dict]" = OrderedDict()  # last uploads only (raw detections + image), in memory


def _j(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _err(m: dict | None, on: str, key: str = "counting_cars") -> dict | None:
    if not m:
        return None
    c = m[key]
    out = {"on": on, "scenes": c["scenes"], "mae": round(c["MAE"], 2), "mape_pct": round(c["MAPE_%"], 1),
           "exact_pct": round(c["exact_count_acc_%"], 1), "within10_pct": round(c["within_10pct_acc_%"], 1)}
    if "recall" in m and key == "counting_cars":
        out.update({"recall": round(m["recall"], 3), "precision": round(m["precision"], 3)})
    return out


def _kind_errors(ev: Path) -> dict:
    """Measured error for the drone and coarse image types (no TTA, non-TTA val threshold, as evaluated offline)."""
    out = {}
    cs = _j(ev / "carpk_scale.json")
    if cs:
        f = cs["chosen_factor"]
        m = cs["carpk_test"].get(f"x{f:g}")
        if m:
            c = m["counting_cars"]
            out["drone"] = {"on": f"CARPK drone test frames (one car park, never trained on), shrunk x{f:g}",
                            "scenes": c["scenes"], "mae": round(c["MAE"], 2), "mape_pct": round(c["MAPE_%"], 1),
                            "total_error_pct": round(c["total_error_%"], 1)}
    lr = _j(ev / "lowres_0.3m.json")
    if lr:
        u = f"{lr['chosen_upscale']:g}"
        c = lr["degraded"]["cowc"].get(u)
        if c:
            out["coarse"] = {"on": f"COWC car parks degraded to 0.3 m per pixel, enlarged x{u}",
                             "scenes": c["scenes"], "mae": round(c["count_MAE"], 2), "mape_pct": round(c["MAPE_%"], 1),
                             "total_error_pct": round(c["total_error_%"], 1)}
    return out


def _coreml_info(name: str, ev: Path) -> dict | None:
    """The Core ML FP16 export of a model, if it exists and was calibrated on val and tested (Phase 7)."""
    w = ROOT / "weights/export" / name / f"{COREML_VARIANT}.mlpackage"
    d = ev / COREML_VARIANT
    thr, test = _j(d / "threshold.json"), _j(d / "test_metrics.json")
    if not (w.exists() and thr and test):
        return None
    return {"conf": thr["conf"],
            "expected_error": _err(test, "held-out DOTA test scenes (Core ML FP16 file)"),
            "expected_error_dense": _err(test, "dense test car parks (50+ cars)", "counting_cars_dense_ge50"),
            "scene_ms": round(test["timing"]["mean_scene_total_ms"], 1)}


def available_models() -> list[dict]:
    """Every trained model, with its deployment setting chosen on VALIDATION scenes only:
    the confidence threshold (max car F1 on val) and whether flip-TTA is used (only if it lowers the val car count MAE).
    The expected-error notes show the measured car-counting error on the held-out DOTA test scenes (val if not yet
    tested), on the dense test car parks (>= 50 cars) and on the external COWC car parks."""
    out = []
    for w in sorted((ROOT / "runs").glob("*/weights/best.pt")):
        name = w.parent.parent.name
        if name.startswith("_"):
            continue
        ev = ROOT / "results/eval" / name
        thr, val = _j(ev / "threshold.json"), _j(ev / "val_metrics.json")
        thr_t, val_t = _j(ev / "tta/threshold.json"), _j(ev / "tta/val_metrics.json")
        use_tta = bool(val and val_t and val_t["counting_cars"]["MAE"] < val["counting_cars"]["MAE"])
        sub = ev / "tta" if use_tta else ev
        cal = thr_t if use_tta else thr
        v = val_t if use_tta else val
        test, cowc = _j(sub / "test_metrics.json"), _j(sub / "cowc_metrics.json")
        out.append({
            "name": name, "description": DESCRIPTIONS.get(name, name),
            "default_conf": cal["conf"] if cal else 0.5, "calibrated": cal is not None, "tta": use_tta,
            "plain_conf": thr["conf"] if thr else 0.5, "kind_errors": _kind_errors(ev),
            "coreml": _coreml_info(name, ev),
            "pytorch_scene_ms": round(test["timing"]["mean_scene_total_ms"], 1) if test and not use_tta else None,
            "val_count_mae": v["counting_cars"]["MAE"] if v else None,
            "val_exact_pct": v["counting_cars"]["exact_count_acc_%"] if v else None,
            "expected_error": _err(test, "held-out DOTA test scenes") if test else _err(v, "validation scenes"),
            "expected_error_dense": _err(test, "dense test car parks (50+ cars)", "counting_cars_dense_ge50") if test else None,
            "expected_error_cowc": _err(cowc, "external COWC car parks (Utah, never trained on)") if cowc else None,
        })
    # recommended = lowest validation car-count MAE (ties: higher exact-count rate); never chosen on test
    ranked = [m for m in out if m["val_count_mae"] is not None]
    best = min(ranked, key=lambda m: (m["val_count_mae"], -m["val_exact_pct"]))["name"] if ranked else None
    for m in out:
        m["recommended"] = m["name"] == best
    return out


def get_model(name: str, engine: str = "pytorch") -> YOLO:
    if name not in {m["name"] for m in available_models()}:
        raise HTTPException(404, f"unknown model {name}")
    key = (name, engine)
    if key not in _models:
        if engine == "coreml":
            _models[key] = YOLO(str(ROOT / "weights/export" / name / f"{COREML_VARIANT}.mlpackage"),
                                task="detect" if "hbb" in name else "obb")
        else:
            _models[key] = YOLO(str(ROOT / "runs" / name / "weights/best.pt"))
    return _models[key]


def annotate(img: np.ndarray, dets) -> np.ndarray:
    out = img.copy()
    s = max(1.0, max(img.shape[:2]) / 2500)   # thicker lines / larger text on large scenes
    n_car = 0
    for i, d in enumerate(dets, 1):
        p = d.poly.round().astype(np.int32)
        col = COLOURS.get(d.cls, (0, 255, 255))
        cv2.polylines(out, [p], True, col, max(1, int(1.5 * s)), cv2.LINE_AA)
        n_car += d.cls == CAR
        if len(dets) <= 400:  # labels on crowded car parks would hide the cars; ids are in the CSV
            label = f"{i}"
            x, y = int(p[:, 0].min()), int(p[:, 1].min()) - 2
            fs = 0.35 * s
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            y = max(y, th + 2)
            cv2.rectangle(out, (x, y - th - 2), (x + tw + 2, y + 1), (0, 0, 0), -1)
            cv2.putText(out, label, (x + 1, y), cv2.FONT_HERSHEY_SIMPLEX, fs, col, 1, cv2.LINE_AA)
    banner = f"Cars: {n_car}   Large vehicles: {len(dets) - n_car}"
    fs = 0.9 * s
    (tw, th), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
    cv2.rectangle(out, (0, 0), (tw + 20, th + 20), (0, 0, 0), -1)
    cv2.putText(out, banner, (10, th + 10), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def result_payload(sid: str, conf: float) -> dict:
    s = _sessions[sid]
    t = time.perf_counter()
    dets, restored = merge(s["raw"], conf)
    merge_ms = (time.perf_counter() - t) * 1e3
    t = time.perf_counter()
    ann = annotate(s["image"], dets)
    ok, jpg = cv2.imencode(".jpg", ann, [cv2.IMWRITE_JPEG_QUALITY, 90])
    draw_ms = (time.perf_counter() - t) * 1e3
    s["annotated"], s["conf"], s["dets"] = jpg.tobytes(), conf, dets
    raw = s["raw"]
    n_car = sum(d.cls == CAR for d in dets)
    return {
        "session": sid, "model": s["model"], "filename": s["filename"], "conf": conf,
        "count": n_car, "count_large_vehicles": len(dets) - n_car, "count_all_vehicles": len(dets),
        "image": {"width": raw.width, "height": raw.height}, "tiles": raw.n_tiles, "oriented": s["oriented"],
        "image_kind": s["image_kind"], "input_scale": s["input_scale"], "engine": s["engine"],
        "engine_device": s["engine_device"],
        "timing_ms": {"decode": round(s["decode_ms"], 1), "model": round(raw.model_ms, 1),
                      "tiling_and_model_total": round(raw.total_ms, 1), "merge": round(merge_ms, 1),
                      "draw": round(draw_ms, 1),
                      "end_to_end_first_run": round(s["decode_ms"] + raw.total_ms + merge_ms + draw_ms, 1)},
        "device": s["engine_device"], "border_restored": restored, "tta": s["tta"], "default_conf": s["default_conf"],
        "is_default_threshold": abs(conf - s["default_conf"]) < 1e-9,
        "expected_error": s["expected_error"], "expected_error_dense": s["expected_error_dense"],
        "expected_error_cowc": s["expected_error_cowc"], "expected_error_kind": s["expected_error_kind"],
        "model_description": s["model_description"],
        "detections": [d.to_dict(i) for i, d in enumerate(dets, 1)],
        "annotated_url": f"/api/annotated/{sid}.jpg?c={conf}",
    }


def _warm_up() -> None:
    """Load and run the recommended model once in the background (both engines), so the first upload in a live
    demonstration is not slowed by model loading, GPU warm-up or Core ML compilation."""
    def work():
        try:
            rec = next((m for m in available_models() if m["recommended"]), None)
            if rec is None:
                return
            img = np.full((1024, 1024, 3), 114, np.uint8)
            for engine in ("pytorch", "coreml"):
                if engine == "coreml" and not rec["coreml"]:
                    continue
                with _lock:
                    infer_raw(get_model(rec["name"], engine), img, conf=CONF_FLOOR,
                              device="cpu" if engine == "coreml" else DEVICE, batch=1 if engine == "coreml" else 4)
        except Exception as e:  # warm-up is a convenience only; a failure must not stop the server
            print("warm-up skipped:", e)
    threading.Thread(target=work, daemon=True).start()


@app.get("/")
def index():
    # no-store: an old cached copy of the page would keep running an outdated frontend
    return FileResponse(Path(__file__).parent / "static/index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/models")
def models():
    return {"models": available_models(), "device": DEVICE, "conf_floor": CONF_FLOOR,
            "classes": CLASS_NAMES, "image_kinds": {k: {"scale": v[0], "label": v[1]} for k, v in IMAGE_KINDS.items()},
            "engines": ENGINES}


@app.get("/api/examples")
def examples():
    out = []
    for eid, label, path, kind, demo in EXAMPLES:
        if (ROOT / path).exists():
            d = _j(ROOT / "results/demo" / f"{demo}.json")
            out.append({"id": eid, "label": label, "image_kind": kind, "filename": Path(path).name,
                        "ground_truth_car_count": d["ground_truth_car_count"] if d else None})
    return {"examples": out}


@app.get("/api/example/{eid}")
def example_image(eid: str):
    hit = next((e for e in EXAMPLES if e[0] == eid), None)
    if hit is None or not (ROOT / hit[2]).exists():
        raise HTTPException(404, "unknown example")
    return FileResponse(ROOT / hit[2], filename=Path(hit[2]).name)


@app.post("/api/detect")
async def detect(file: UploadFile = File(...), model: str = Form(...), conf: float | None = Form(None),
                 image_kind: str = Form("satellite"), engine: str = Form("pytorch")):
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1e6:
        raise HTTPException(413, f"image larger than {MAX_UPLOAD_MB} MB")
    t = time.perf_counter()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    decode_ms = (time.perf_counter() - t) * 1e3
    if img is None:
        raise HTTPException(400, "could not read the file as an image (use JPG, PNG or TIFF)")
    if img.shape[0] * img.shape[1] > MAX_PIXELS:
        raise HTTPException(413, "image too large (max 144 megapixels)")
    info = next((x for x in available_models() if x["name"] == model), None)
    if info is None:
        raise HTTPException(404, f"unknown model {model}")
    if image_kind not in IMAGE_KINDS:
        raise HTTPException(400, f"image_kind must be one of {list(IMAGE_KINDS)}")
    if engine not in ENGINES:
        raise HTTPException(400, f"engine must be one of {list(ENGINES)}")
    if engine == "coreml" and not info["coreml"]:
        raise HTTPException(400, f"no calibrated Core ML export for {model}")
    scale = IMAGE_KINDS[image_kind][0]
    # drone / coarse were measured offline without TTA at the non-TTA val threshold, so they run exactly that way here
    tta = info["tta"] and image_kind == "satellite" and engine == "pytorch"
    default_conf = info["default_conf"] if image_kind == "satellite" else info["plain_conf"]
    exp, exp_dense = info["expected_error"], info["expected_error_dense"]
    if engine == "coreml":  # the exported file's own val threshold and measured test error (Phase 7)
        default_conf, exp, exp_dense = info["coreml"]["conf"], info["coreml"]["expected_error"], \
            info["coreml"]["expected_error_dense"]
    dev = "cpu" if engine == "coreml" else DEVICE  # Core ML picks its own compute units (Neural Engine)
    h0, w0 = img.shape[:2]
    inp = img if scale == 1.0 else cv2.resize(img, (round(w0 * scale), round(h0 * scale)),
                                              interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    with _lock:
        m = get_model(model, engine)
        raw = infer_raw(m, inp, conf=CONF_FLOOR, device=dev, tta=tta, batch=1 if engine == "coreml" else 4)
    if scale != 1.0:  # boxes back to the uploaded image's pixel grid
        raw.polys = raw.polys / np.array([inp.shape[1] / w0, inp.shape[0] / h0])
        raw.width, raw.height = w0, h0
    conf = float(np.clip(default_conf if conf is None else conf, CONF_FLOOR, 0.99))
    sid = uuid.uuid4().hex[:12]
    _sessions[sid] = {"raw": raw, "image": img, "filename": file.filename, "decode_ms": decode_ms,
                      "model": model, "model_description": info["description"], "oriented": m.task == "obb",
                      "image_kind": image_kind, "input_scale": scale,
                      "tta": tta, "default_conf": default_conf, "engine": engine,
                      "engine_device": "neural engine (Core ML)" if engine == "coreml" else DEVICE,
                      "expected_error": exp, "expected_error_dense": exp_dense,
                      "expected_error_cowc": info["expected_error_cowc"],
                      "expected_error_kind": info["kind_errors"].get(image_kind)}
    while len(_sessions) > 8:
        _sessions.popitem(last=False)
    return result_payload(sid, conf)


@app.post("/api/threshold")
def rethreshold(session: str = Form(...), conf: float = Form(...)):
    if session not in _sessions:
        raise HTTPException(404, "session expired: upload the image again")
    return result_payload(session, float(np.clip(conf, CONF_FLOOR, 0.99)))


@app.get("/api/annotated/{sid}.jpg")
def annotated(sid: str):
    if sid not in _sessions:
        raise HTTPException(404, "session expired")
    s = _sessions[sid]
    n_car = sum(d.cls == CAR for d in s["dets"])
    name = Path(s["filename"] or "image").stem + f"_cars_{n_car}.jpg"
    return Response(s["annotated"], media_type="image/jpeg",
                    headers={"Content-Disposition": f'inline; filename="{name}"'})


@app.get("/api/detections/{sid}.csv")
def detections_csv(sid: str):
    if sid not in _sessions:
        raise HTTPException(404, "session expired")
    s = _sessions[sid]
    buf = io.StringIO()
    buf.write("id,class,confidence,center_x,center_y,x1,y1,x2,y2,x3,y3,x4,y4\n")
    for i, d in enumerate(s["dets"], 1):
        c = d.poly.mean(0)
        buf.write(f"{i},{CLASS_NAMES.get(d.cls, d.cls)},{d.conf:.4f},{c[0]:.1f},{c[1]:.1f}," +
                  ",".join(f"{v:.1f}" for v in d.poly.ravel()) + "\n")
    name = Path(s["filename"] or "image").stem + "_detections.csv"
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})
