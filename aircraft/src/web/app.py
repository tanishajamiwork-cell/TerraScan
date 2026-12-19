"""Aircraft detection and counting website (FastAPI), backed by the trained models in runs/<name>/weights/best.pt.

  .venv/bin/python -m uvicorn src.web.app:app --port 8000      (from the project root)  ->  http://127.0.0.1:8000

Every number the page shows comes from the model: an upload is tiled and run through the detector once (tile
detections are kept at a low confidence floor), and moving the threshold slider re-runs only the count-aware merge on
those real detections (src/inference/tiled.py). Nothing is precomputed, cached across images, or simulated.
"""
from __future__ import annotations

import io
import json
import sys
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from inference.photo import infer_photo, select  # noqa: E402
from inference.router import load_router, p_photo  # noqa: E402
from inference.tiled import infer_raw, merge  # noqa: E402
from models.mrc import register  # noqa: E402
from web import map_tiles  # noqa: E402

register()
from ultralytics import YOLO  # noqa: E402

import torch  # noqa: E402

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
CONF_FLOOR = 0.05          # tile detections kept for re-thresholding; the slider cannot go below this
MAX_UPLOAD_MB = 60
MAX_PIXELS = 12000 * 12000
MAP_M_PER_PX = 0.3         # map section: imagery requested at 0.3 m/pixel, the finest the USGS service offers
MAP_MAX_BLANK = 0.5        # more than half the box without imagery -> refuse (outside USGS coverage)
DESCRIPTIONS = {
    "b1_obb": "YOLO26s, oriented boxes (baseline)",
    "b0_hbb": "YOLO26s, horizontal boxes",
    "p1_obb_giam": "YOLO26s-OBB + MRC/GIAM",
    "p2_obb_p2": "YOLO26s-OBB + P2 small-object level",
    "p3_obb_p2_giam": "YOLO26s-OBB + P2 + MRC/GIAM",
    "e0_n_obb": "YOLO26n, oriented boxes (edge)",
}

app = FastAPI(title="Aircraft detection and counting")
_models: dict[str, YOLO] = {}
_lock = threading.Lock()                         # one inference at a time on the GPU
_sessions: "OrderedDict[str, dict]" = OrderedDict()  # last uploads only (raw detections + image), in memory


def _j(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def available_models() -> list[dict]:
    """Every trained model, with its deployment setting chosen on VALIDATION scenes only:
    the confidence threshold (max F1 on val) and whether flip-TTA is used (only if it lowers the val count MAE).
    The expected-error note shows the measured counting error on the held-out test scenes (val if not yet tested)."""
    out = []
    for w in sorted((ROOT / "runs").glob("*/weights/best.pt")):
        name = w.parent.parent.name
        if name.startswith("photo_"):   # camera-photo detector (photo_info), not a satellite model
            continue
        ev = ROOT / "results/eval" / name
        thr, val = _j(ev / "threshold.json"), _j(ev / "val_metrics.json")
        thr_t, val_t = _j(ev / "tta/threshold.json"), _j(ev / "tta/val_metrics.json")
        use_tta = bool(val and val_t and val_t["counting"]["MAE"] < val["counting"]["MAE"])
        sub = ev / "tta" if use_tta else ev
        cal = thr_t if use_tta else thr
        v = val_t if use_tta else val
        test = _j(sub / "test_metrics.json")
        ref, ref_name = (test, "held-out test scenes") if test else (v, "validation scenes") if v else (None, None)
        out.append({
            "name": name, "description": DESCRIPTIONS.get(name, name),
            "default_conf": cal["conf"] if cal else 0.5, "calibrated": cal is not None, "tta": use_tta,
            "val_count_mae": v["counting"]["MAE"] if v else None,
            "val_exact_pct": v["counting"]["exact_count_acc_%"] if v else None,
            "expected_error": None if ref is None else {
                "on": ref_name, "scenes": ref["scenes"], "mae": round(ref["counting"]["MAE"], 2),
                "mape_pct": round(ref["counting"]["MAPE_%"], 1), "exact_pct": round(ref["counting"]["exact_count_acc_%"], 1),
                "within10_pct": round(ref["counting"]["within_10pct_acc_%"], 1),
                "recall": round(ref["recall"], 3), "precision": round(ref["precision"], 3)},
        })
    # recommended = lowest validation count MAE (ties: higher exact-count rate); never chosen on test
    ranked = [m for m in out if m["val_count_mae"] is not None]
    best = min(ranked, key=lambda m: (m["val_count_mae"], -m["val_exact_pct"]))["name"] if ranked else None
    for m in out:
        m["recommended"] = m["name"] == best
    return out


PHOTO_EVAL = ROOT / "results/eval/photo"
IMAGE_TYPES = ("auto", "satellite", "photo")


def _photo_expected(all_m: dict, ge3: dict, on: str) -> dict:
    c = all_m["counting"]
    return {"on": on, "scenes": all_m["images"], "mae": round(c["MAE"], 2), "mape_pct": round(c["MAPE_%"], 1),
            "exact_pct": round(c["exact_count_acc_%"], 1), "within10_pct": round(c["within_10pct_acc_%"], 1),
            "recall": round(all_m["recall"], 3), "precision": round(all_m["precision"], 3),
            "ge3": {"scenes": ge3["images"], "mae": round(ge3["counting"]["MAE"], 2),
                    "mape_pct": round(ge3["counting"]["MAPE_%"], 1), "recall": round(ge3["recall"], 3)}}


def photo_info(thorough: bool = False) -> dict | None:
    """The camera-photo path: a YOLO26 detector, COCO-pretrained, used through its "airplane" class (size "ftx" = YOLO26x
    fine-tuned on Open Images train airplane photos, src/kaggle/make_photo_notebook.py).
    Standard: model size, input size and threshold chosen on Open Images validation photos by the pre-declared rule
    (src/eval/evaluate_photos.py). Thorough (optional, Advanced): the best multi-scale candidate on validation
    (src/eval/photo_variant_test.py); measured slightly worse on all test photos, better on busy (>=3 aircraft) ones.
    None until the selection exists."""
    if thorough:
        v = _j(PHOTO_EVAL / "multiscale_variant_metrics.json")
        if v is None or "config" not in v:
            return None
        sel = v["config"]
        exp = _photo_expected(v["test_all"], v["test_ge3"], "held-out Open Images test photos") if "test_all" in v else None
    else:
        sel = _j(PHOTO_EVAL / "selection.json")
        if sel is None:
            return None
        test, val = _j(PHOTO_EVAL / "test_metrics.json"), _j(PHOTO_EVAL / "val_metrics.json")
        ref, on = (test, "held-out Open Images test photos") if test else (val, "Open Images validation photos") if val else (None, None)
        exp = _photo_expected(ref["all"], ref["ge3"], on) if ref else None
    sz = sel["imgsz"] if isinstance(sel["imgsz"], int) else tuple(sel["imgsz"])
    sz_txt = f"{sz} px" if isinstance(sz, int) else "+".join(map(str, sz)) + " px (multi-scale)"
    ft = sel["size"] == "ftx"
    base = "yolo26x_ft_openimages" if ft else f"coco_yolo26{sel['size']}"
    return {"name": base + ("_multiscale" if thorough else ""), "weights": sel["weights"],
            "imgsz": sz, "fuse_iou": sel.get("fuse_iou"), "max_px": sel.get("max_px"),
            "default_conf": sel["conf"], "extra_nms": sel["extra_nms"], "expected_error": exp, "thorough": thorough,
            "median_ms_m4": (_j(PHOTO_EVAL / "latency_m4.json") or {}).get(
                f"{sel['size']}_" + (str(sz) if isinstance(sz, int) else "+".join(map(str, sz))), {}).get("median_ms"),
            "description": ("YOLO26x (COCO-pretrained, fine-tuned on Open Images airplane photos)" if ft else
                            f"YOLO26{sel['size']} (COCO-pretrained, airplane class)") + f" at {sz_txt}"}


def get_photo_model(info: dict) -> YOLO:
    key = "photo:" + info["weights"]
    if key not in _models:
        _models[key] = YOLO(str(ROOT / info["weights"]))
    return _models[key]


def get_model(name: str) -> YOLO:
    if name not in {m["name"] for m in available_models()}:
        raise HTTPException(404, f"unknown model {name}")
    if name not in _models:
        _models[name] = YOLO(str(ROOT / "runs" / name / "weights/best.pt"))
    return _models[name]


def annotate(img: np.ndarray, dets) -> np.ndarray:
    out = img.copy()
    s = max(1.0, max(img.shape[:2]) / 2500)   # thicker lines / larger text on large scenes
    for i, d in enumerate(dets, 1):
        p = d.poly.round().astype(np.int32)
        cv2.polylines(out, [p], True, (0, 255, 255), max(2, int(2 * s)), cv2.LINE_AA)
        label = f"{i}:{d.conf:.2f}"
        x, y = int(p[:, 0].min()), int(p[:, 1].min()) - 4
        fs = 0.45 * s
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        y = max(y, th + 2)
        cv2.rectangle(out, (x, y - th - 3), (x + tw + 2, y + 2), (0, 0, 0), -1)
        cv2.putText(out, label, (x + 1, y), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 255, 255), max(1, int(s)), cv2.LINE_AA)
    banner = f"Aircraft count: {len(dets)}"
    fs = 0.9 * s
    (tw, th), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
    cv2.rectangle(out, (0, 0), (tw + 20, th + 20), (0, 0, 0), -1)
    cv2.putText(out, banner, (10, th + 10), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def result_payload(sid: str, conf: float) -> dict:
    s = _sessions[sid]
    t = time.perf_counter()
    if s["route"]["type"] == "photo":
        dets, restored = select(s["raw"], conf, s["extra_nms"]), 0
    else:
        dets, restored = merge(s["raw"], conf)
    merge_ms = (time.perf_counter() - t) * 1e3
    t = time.perf_counter()
    ann = annotate(s["image"], dets)
    ok, jpg = cv2.imencode(".jpg", ann, [cv2.IMWRITE_JPEG_QUALITY, 90])
    draw_ms = (time.perf_counter() - t) * 1e3
    s["annotated"], s["conf"], s["dets"] = jpg.tobytes(), conf, dets
    raw = s["raw"]
    return {
        "session": sid, "model": s["model"], "filename": s["filename"], "conf": conf,
        "count": len(dets), "image": {"width": raw.width, "height": raw.height}, "tiles": raw.n_tiles,
        "oriented": s["oriented"],
        "timing_ms": {"decode": round(s["decode_ms"], 1), "routing": s["route"]["ms"], "model": round(raw.model_ms, 1),
                      "tiling_and_model_total": round(raw.total_ms, 1), "merge": round(merge_ms, 1),
                      "draw": round(draw_ms, 1),
                      "end_to_end_first_run": round(s["decode_ms"] + s["route"]["ms"] + raw.total_ms + merge_ms + draw_ms, 1)},
        "device": DEVICE, "border_restored": restored, "tta": s["tta"], "default_conf": s["default_conf"],
        "is_default_threshold": abs(conf - s["default_conf"]) < 1e-9, "route": s["route"],
        "expected_error": s["expected_error"], "model_description": s["model_description"],
        "detections": [d.to_dict(i) for i, d in enumerate(dets, 1)],
        "annotated_url": f"/api/annotated/{sid}.jpg?c={conf}",
        **({"map": _map_payload(s, dets)} if "map" in s else {}),
    }


def _map_payload(s: dict, dets) -> dict:
    """Map section: where the box was, the imagery used, and every detection in latitude/longitude."""
    f = s["map"]
    return {"box": f["box"], "size_m": f["size_m"], "m_per_px": f["m_per_px"], "fetch_ms": round(f["fetch_ms"], 1),
            "parts_missing": f["parts_missing"], "blank_pct": round(100 * f["blank"], 1),
            "attribution": map_tiles.ATTRIBUTION, "image_url": f"/api/map_image/{s['sid']}.jpg",
            "detections": [{"id": i, "conf": round(float(d.conf), 4),
                            "polygon": [list(map_tiles.pixel_to_latlon(f, float(x), float(y))) for x, y in d.poly],
                            "center": list(map_tiles.pixel_to_latlon(f, *map(float, d.poly.mean(0))))}
                           for i, d in enumerate(dets, 1)]}


@app.get("/")
def index():
    # no-store: an old cached copy of the page would keep running an outdated frontend
    return FileResponse(Path(__file__).parent / "static/index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/models")
def models():
    return {"models": available_models(), "photo": photo_info(), "photo_thorough": photo_info(True),
            "router": load_router() is not None,
            "device": DEVICE, "conf_floor": CONF_FLOOR}


@app.post("/api/detect")
async def detect(file: UploadFile = File(...), model: str = Form(...), conf: float | None = Form(None),
                 image_type: str = Form("auto"), photo_thorough: bool = Form(False)):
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
    if image_type not in IMAGE_TYPES:
        raise HTTPException(400, f"image_type must be one of {IMAGE_TYPES}")
    info = next(x for x in available_models() if x["name"] == model) if model in {x["name"] for x in available_models()} else None
    if info is None:
        raise HTTPException(404, f"unknown model {model}")
    photo, router = photo_info(photo_thorough) or photo_info(), load_router()
    with _lock:
        t = time.perf_counter()
        route = {"type": image_type, "auto": image_type == "auto", "p_photo": None, "ms": 0.0, "rule": None,
                 "counts": None}

        def run_photo():
            if photo is None:
                raise HTTPException(409, "the camera-photo model has not been evaluated yet")
            raw = infer_photo(get_photo_model(photo), img, imgsz=photo["imgsz"], conf=CONF_FLOOR, device=DEVICE,
                              fuse_iou=photo["fuse_iou"] or 0.6, max_px=photo["max_px"])
            return raw, {"model": photo["name"], "model_description": photo["description"], "oriented": False,
                         "tta": False, "default_conf": photo["default_conf"], "expected_error": photo["expected_error"],
                         "extra_nms": photo["extra_nms"]}

        def run_satellite():
            m = get_model(model)
            raw = infer_raw(m, img, conf=CONF_FLOOR, device=DEVICE, tta=info["tta"])
            return raw, {"model": model, "model_description": info["description"], "oriented": m.task == "obb",
                         "tta": info["tta"], "default_conf": info["default_conf"],
                         "expected_error": info["expected_error"], "extra_nms": None}

        if image_type == "auto" and (photo is None or router is None):
            image_type, route["type"] = "satellite", "satellite"
        if image_type == "auto":
            # rule chosen on validation scenes + photos (src/eval/evaluate_auto.py)
            rule = (_j(ROOT / "results/eval/auto/selection.json") or {}).get("rule", "router")
            route["rule"] = rule
            route["p_photo"] = round(p_photo(img, router, DEVICE), 4)
            by_router = "photo" if route["p_photo"] > 0.5 else "satellite"
            sure = rule == "router" or (rule.startswith("band_") and abs(route["p_photo"] - 0.5) >= float(rule[5:]))
            route["ms"] = round((time.perf_counter() - t) * 1e3, 1)
            if sure:
                route["type"] = by_router
                raw, cfg = run_photo() if by_router == "photo" else run_satellite()
            else:  # router unsure (or rule "larger"): run both, keep the path that counts more aircraft
                rp, cp = run_photo()
                rs, cs = run_satellite()
                n_p = len(select(rp, cp["default_conf"], cp["extra_nms"]))
                n_s = len(merge(rs, cs["default_conf"])[0])
                route["counts"] = {"photo": n_p, "satellite": n_s}
                route["type"] = "photo" if n_p > n_s else "satellite" if n_s > n_p else by_router
                raw, cfg = (rp, cp) if route["type"] == "photo" else (rs, cs)
        else:
            raw, cfg = run_photo() if image_type == "photo" else run_satellite()
    conf = float(np.clip(cfg["default_conf"] if conf is None else conf, CONF_FLOOR, 0.99))
    sid = uuid.uuid4().hex[:12]
    _sessions[sid] = {"raw": raw, "image": img, "filename": file.filename, "decode_ms": decode_ms,
                      "route": route, **cfg}
    while len(_sessions) > 8:
        _sessions.popitem(last=False)
    return result_payload(sid, conf)


@app.get("/airports_us.json")
def airports():
    return FileResponse(Path(__file__).parent / "static/airports_us.json")


@app.post("/api/map_count")
def map_count(south: float = Form(...), west: float = Form(...), north: float = Form(...), east: float = Form(...),
              model: str | None = Form(None)):
    """Count aircraft in a box drawn on the map: fetch USGS orthoimagery for the box (src/web/map_tiles.py) at
    MAP_M_PER_PX and run the chosen satellite model on it exactly as for an uploaded image (tiling + merge)."""
    if not (-90 <= south < north <= 90 and -180 <= west < east <= 180):
        raise HTTPException(400, "invalid box: need south < north and west < east")
    models_ = available_models()
    info = next((m for m in models_ if m["name"] == model), None) if model else \
        next((m for m in models_ if m["recommended"]), models_[0] if models_ else None)
    if info is None:
        raise HTTPException(404, f"unknown model {model}")
    try:
        f = map_tiles.fetch_box(south, west, north, east, MAP_M_PER_PX)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except RuntimeError as e:
        raise HTTPException(502, str(e))
    img = f["image"]
    f["blank"] = map_tiles.blank_fraction(img)
    if f["blank"] > MAP_MAX_BLANK:
        raise HTTPException(422, "no high-resolution aerial imagery here: the USGS imagery covers the United States "
                                 "only (and not every part of it)")
    with _lock:
        m = get_model(info["name"])
        raw = infer_raw(m, img, conf=CONF_FLOOR, device=DEVICE, tta=info["tta"])
    sid = uuid.uuid4().hex[:12]
    lat, lon = (south + north) / 2, (west + east) / 2
    _sessions[sid] = {"raw": raw, "image": img, "filename": f"usgs_{lat:.4f}_{lon:.4f}", "decode_ms": 0.0,
                      "route": {"type": "satellite", "auto": False, "p_photo": None, "ms": 0.0, "rule": None,
                                "counts": None},
                      "model": info["name"], "model_description": info["description"], "oriented": m.task == "obb",
                      "tta": info["tta"], "default_conf": info["default_conf"], "expected_error": info["expected_error"],
                      "extra_nms": None, "map": f, "sid": sid}
    while len(_sessions) > 8:
        _sessions.popitem(last=False)
    return result_payload(sid, info["default_conf"])


@app.get("/api/map_image/{sid}.jpg")
def map_image(sid: str):
    """The plain imagery of a map count (no boxes), for laying under the boxes on the map."""
    if sid not in _sessions or "map" not in _sessions[sid]:
        raise HTTPException(404, "session expired")
    ok, jpg = cv2.imencode(".jpg", _sessions[sid]["image"], [cv2.IMWRITE_JPEG_QUALITY, 88])
    return Response(jpg.tobytes(), media_type="image/jpeg")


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
    name = Path(s["filename"] or "image").stem + f"_aircraft_{len(s['dets'])}.jpg"
    return Response(s["annotated"], media_type="image/jpeg",
                    headers={"Content-Disposition": f'inline; filename="{name}"'})


@app.get("/api/detections/{sid}.csv")
def detections_csv(sid: str):
    if sid not in _sessions:
        raise HTTPException(404, "session expired")
    s = _sessions[sid]
    buf = io.StringIO()
    geo = "map" in s           # map counts also give each aircraft's latitude/longitude
    buf.write("id,confidence,center_x,center_y,x1,y1,x2,y2,x3,y3,x4,y4" + (",latitude,longitude" if geo else "") + "\n")
    for i, d in enumerate(s["dets"], 1):
        c = d.poly.mean(0)
        ll = ",%.6f,%.6f" % map_tiles.pixel_to_latlon(s["map"], float(c[0]), float(c[1])) if geo else ""
        buf.write(f"{i},{d.conf:.4f},{c[0]:.1f},{c[1]:.1f}," + ",".join(f"{v:.1f}" for v in d.poly.ravel()) + ll + "\n")
    name = Path(s["filename"] or "image").stem + "_detections.csv"
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})
