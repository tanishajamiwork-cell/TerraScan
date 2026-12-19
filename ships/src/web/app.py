"""Ship counting website (FastAPI), backed by the trained models in runs/<name>/weights/best.pt.

  .venv/bin/python -m uvicorn src.web.app:app --port 8000      (from the project root)  ->  http://127.0.0.1:8000

Adapted from Projects 1-2. Every number the page shows comes from the model: an upload is tiled and run through the
detector once (tile detections are kept at a low confidence floor), and moving the threshold under Advanced re-runs
only the count-aware merge on those real detections (src/inference/tiled.py). Nothing is precomputed, cached across
images, or simulated.

The headline is the number of ships. If the user gives the image resolution (metres per pixel, GSD), each ship's
length in metres is its box's long side x GSD, and ships >= 50 m are counted as large ships, the rest as small boats
(the rule fixed in Phase 1 and used in the evaluation). Mini boats (dinghies, jet skis, small motorboats), shorter than
min_length_m (default 12 m, user-adjustable, 0 = count everything), are drawn in grey and NOT counted: the headline
is medium-to-large boats and ships. Without a GSD lengths in metres are unknown, so nothing is filtered and the page
says so, rather than guessing.

Ships longer than the 256 px tile overlap are never seen whole by the full-resolution tiles, so a second pass runs on
the image at half size and contributes only those long ships (src/inference/tiled.py, merge_two_scale). It is on by
default (on DOTA test 55 of 59 long ships it adds are real); the user can switch it off, e.g. for container terminals
where long container stacks on the quay can be mistaken for ships. Both passes always run, so the switch is instant.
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
from inference.tiled import CLASS_NAMES, infer_raw, infer_raw_coarse, merge_two_scale  # noqa: E402
from inference import verify  # noqa: E402
from models.mrc import register  # noqa: E402

register()
from ultralytics import YOLO  # noqa: E402

import torch  # noqa: E402

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
CONF_FLOOR = 0.05          # tile detections kept for re-thresholding; the threshold cannot go below this
MAX_UPLOAD_MB = 60
MAX_PIXELS = 12000 * 12000
LARGE_SHIP_M = 50.0
MINI_BOAT_M = 12.0         # default: boats shorter than this are not counted (needs a GSD); same as the evaluation
TWO_SCALE = True           # half-size second pass for ships longer than the tile overlap (tiled.merge_two_scale)
DESCRIPTIONS = {
    "b1_obb": "YOLO26s, oriented boxes (main model)",
    "e0_n_obb": "YOLO26n, oriented boxes (fast edge model)",
    "f1_landneg": "YOLO26s, B1 fine-tuned with extra land negatives (quays, trucks)",
    "b2s_mc": "YOLO26s, ships vs look-alikes (containers, cranes, trucks, quays), 3 data sources",
    "b2m_mc": "YOLO26m, ships vs look-alikes (containers, cranes, trucks, quays), 3 data sources",
}
COL_SHIP, COL_LARGE, COL_MINI = (0, 255, 255), (60, 60, 255), (170, 170, 170)  # BGR: counted yellow, large red, mini grey
COL_NOT_SHIP = (255, 110, 200)  # violet: box the second-stage check judged not a ship (pier, quay, containers)

app = FastAPI(title="Ship counting")
_models: dict[str, YOLO] = {}
_lock = threading.Lock()                         # one inference at a time on the GPU
_sessions: "OrderedDict[str, dict]" = OrderedDict()  # last uploads only (raw detections + image), in memory


def _j(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _err(m: dict | None, on: str, key: str = "counting_ships") -> dict | None:
    if not m or not m.get(key) or m[key]["scenes"] == 0:
        return None
    c = m[key]
    out = {"on": on, "scenes": c["scenes"], "mae": round(c["MAE"], 2),
           "mape_pct": round(c["MAPE_%"], 1) if c["MAPE_%"] is not None else None,
           "exact_pct": round(c["exact_count_acc_%"], 1),
           "within10_pct": round(c["within_10pct_acc_%"], 1) if c["within_10pct_acc_%"] is not None else None}
    if "recall" in m and key == "counting_ships":
        out.update({"recall": round(m["recall"], 3), "precision": round(m["precision"], 3)})
    return out


def available_models() -> list[dict]:
    """Every trained model, with its deployment setting chosen on VALIDATION scenes only (threshold = max ship F1 on
    val; flip-TTA only if it lowers the val count MAE). Expected-error notes show the measured counting error on the
    held-out DOTA test scenes (val if not yet tested)."""
    out = []
    for w in sorted((ROOT / "runs").glob("*/weights/best.pt")):
        name = w.parent.parent.name
        if name.startswith("_"):
            continue
        ev = ROOT / "results/eval" / name
        thr, val = _j(ev / "threshold.json"), _j(ev / "val_metrics.json")
        thr_t, val_t = _j(ev / "tta/threshold.json"), _j(ev / "tta/val_metrics.json")
        use_tta = bool(val and val_t and val_t["counting_ships"]["MAE"] < val["counting_ships"]["MAE"])
        sub = ev / "tta" if use_tta else ev
        cal = thr_t if use_tta else thr
        v = val_t if use_tta else val
        two = TWO_SCALE and (sub / "test_twoscale_metrics.json").exists()
        test = _j(sub / ("test_twoscale_metrics.json" if two else "test_metrics.json"))
        src = test or v
        out.append({
            "name": name, "description": DESCRIPTIONS.get(name, name),
            "default_conf": cal["conf"] if cal else 0.5, "calibrated": cal is not None, "tta": use_tta,
            "val_count_mae": v["counting_ships"]["MAE"] if v else None,
            # second-stage ship check (src/inference/verify.py): cut-off chosen on val, None = not available
            "verifier_cut": (_j(ev / "verifier.json") or {}).get("cut") if verify.available() else None,
            "val_exact_pct": v["counting_ships"]["exact_count_acc_%"] if v else None,
            "expected_error": _err(test, "held-out DOTA test scenes") if test else _err(v, "validation scenes"),
            "expected_error_dense": _err(test, "busy test harbours (50+ ships)", "counting_ships_dense_ge50") if test else None,
            "expected_error_large": _err(src, "large ships (≥ 50 m)", "counting_large_ships_ge50m"),
            "expected_error_no_mini": _err(src, "held-out test scenes, counting only ships ≥ 12 m (mini boats left out)",
                                           "counting_ships_ge12m_no_mini_boats"),
        })
    # recommended = lowest validation count MAE (ties: higher exact-count rate); never chosen on test
    ranked = [m for m in out if m["val_count_mae"] is not None]
    best = min(ranked, key=lambda m: (m["val_count_mae"], -m["val_exact_pct"]))["name"] if ranked else None
    for m in out:
        m["recommended"] = m["name"] == best
    return out


def get_model(name: str) -> YOLO:
    if name not in {m["name"] for m in available_models()}:
        raise HTTPException(404, f"unknown model {name}")
    if name not in _models:
        _models[name] = YOLO(str(ROOT / "runs" / name / "weights/best.pt"))
    return _models[name]


def ship_length_px(poly: np.ndarray) -> float:
    return float(np.linalg.norm(poly - np.roll(poly, -1, axis=0), axis=1).max())


def is_large(d, gsd: float | None) -> bool | None:
    return None if gsd is None else ship_length_px(d.poly) * gsd >= LARGE_SHIP_M


def is_mini(d, gsd: float | None, min_len: float) -> bool:
    """A mini boat is not counted. Without a GSD nothing can be measured in metres, so nothing is excluded."""
    return gsd is not None and ship_length_px(d.poly) * gsd < min_len


def split_counted(dets, gsd: float | None, min_len: float) -> tuple[list, list]:
    keep = [d for d in dets if not is_mini(d, gsd, min_len)]
    return keep, [d for d in dets if is_mini(d, gsd, min_len)]


def annotate(img: np.ndarray, dets, gsd: float | None, mini=(), not_ship=()) -> np.ndarray:
    out = img.copy()
    s = max(1.0, max(img.shape[:2]) / 2500)   # thicker lines / larger text on large scenes
    for d in mini:   # shown so the user sees what was left out, but thin, grey and unnumbered
        cv2.polylines(out, [d.poly.round().astype(np.int32)], True, COL_MINI, 1, cv2.LINE_AA)
    for d in not_ship:  # judged "not a ship" by the second check: thin violet, unnumbered, not counted
        cv2.polylines(out, [d.poly.round().astype(np.int32)], True, COL_NOT_SHIP, max(1, int(s)), cv2.LINE_AA)
    n_large = 0
    for i, d in enumerate(dets, 1):
        p = d.poly.round().astype(np.int32)
        big = is_large(d, gsd)
        n_large += bool(big)
        col = COL_LARGE if big else COL_SHIP
        cv2.polylines(out, [p], True, col, max(1, int(1.5 * s)), cv2.LINE_AA)
        if len(dets) <= 400:  # labels on crowded harbours would hide the ships; ids are in the CSV
            label = f"{i}"
            x, y = int(p[:, 0].min()), int(p[:, 1].min()) - 2
            fs = 0.35 * s
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
            y = max(y, th + 2)
            cv2.rectangle(out, (x, y - th - 2), (x + tw + 2, y + 1), (0, 0, 0), -1)
            cv2.putText(out, label, (x + 1, y), cv2.FONT_HERSHEY_SIMPLEX, fs, col, 1, cv2.LINE_AA)
    banner = f"Ships: {len(dets)}"
    if gsd is not None:
        banner += f"   Large (>=50 m): {n_large}   Medium: {len(dets) - n_large}"
        if mini:
            banner += f"   (mini boats not counted: {len(mini)})"
    if not_ship:
        banner += f"   (not ships: {len(not_ship)})"
    fs = 0.9 * s
    (tw, th), _ = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
    cv2.rectangle(out, (0, 0), (tw + 20, th + 20), (0, 0, 0), -1)
    cv2.putText(out, banner, (10, th + 10), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def det_dict(d, i: int | None, gsd: float | None, min_len: float = MINI_BOAT_M, pship: float | None = None,
             not_ship: bool = False) -> dict:
    out = d.to_dict(i)
    out["ship_prob"] = None if pship is None else round(float(pship), 3)
    L = ship_length_px(d.poly)
    out["length_px"] = round(L, 1)
    out["length_m"] = round(L * gsd, 1) if gsd is not None else None
    if gsd is None:
        out["size"] = None
    elif L * gsd < min_len:
        out["size"] = "mini boat"
    else:
        out["size"] = "large ship" if L * gsd >= LARGE_SHIP_M else "medium boat/ship"
    out["counted"] = not is_mini(d, gsd, min_len) and not not_ship
    if not_ship:
        out["size"] = "not a ship (second check)"
    return out


def activity_index(n_counted: int, n_large: int | None, width: int, height: int, gsd: float | None,
                   geo: dict | None = None) -> dict:
    """Port Activity Index: counted ships per km² of the analysed area (and large ships per km²).

    The area is the selected map rectangle (ports map) or the whole image (upload), so for an upload that also shows
    land or open sea the density is per km² of the picture, not of the water. Without a resolution the area is
    unknown: only ships per megapixel of image is given, which depends on the zoom and is not comparable across images.
    """
    mp = width * height / 1e6
    out = {"ships_per_megapixel": round(n_counted / mp, 2) if mp else None, "area_km2": None,
           "ships_per_km2": None, "large_ships_per_km2": None,
           "basis": "selected map area" if geo else "whole image"}
    if geo:
        area = geo["width_km"] * geo["height_km"]
    elif gsd:
        area = width * height * gsd * gsd / 1e6
    else:
        return out
    if area > 0:
        out.update(area_km2=round(area, 4), ships_per_km2=round(n_counted / area, 2),
                   large_ships_per_km2=round(n_large / area, 2) if n_large is not None else None)
    return out


def _key(d) -> bytes:
    return d.poly.round(1).tobytes()


def _p(pship: dict, d) -> float | None:
    return pship.get(_key(d))


def _is_not_ship(d, pship: dict, cut: float | None) -> bool:
    return cut is not None and pship.get(_key(d), 1.0) < cut


def ship_check(s: dict, dets) -> tuple[dict, list, float | None]:
    """Second-stage check (src/inference/verify.py): P(ship) for each merged box, cached per session; boxes below
    the model's val-chosen cut-off are not counted. Returns (P(ship) by box, not-ship boxes, cut-off or None)."""
    cut = s.get("verifier_cut")
    if cut is None or not s.get("verify"):
        return {}, [], cut   # switched off: nothing is filtered, but the check is still reported as available
    cache = s.setdefault("pship", {})
    todo = [d for d in dets if _key(d) not in cache]
    if todo:
        with _lock:
            for d, q in zip(todo, verify.ship_prob(s["image"], [d.poly for d in todo])):
                cache[_key(d)] = float(q)
    return cache, [d for d in dets if cache[_key(d)] < cut], cut


def result_payload(sid: str, conf: float) -> dict:
    s = _sessions[sid]
    gsd = s["gsd"]
    t = time.perf_counter()
    use_long = s["long_ships"] and s["coarse"] is not None
    all_dets, restored, n_long = merge_two_scale(s["raw"], s["coarse"] if use_long else None, conf)
    min_len = s["min_length_m"]
    pship, not_ship, cut = ship_check(s, all_dets)
    dets, mini = split_counted([d for d in all_dets if not _is_not_ship(d, pship, cut)], gsd, min_len)
    merge_ms = (time.perf_counter() - t) * 1e3
    t = time.perf_counter()
    ann = annotate(s["image"], dets, gsd, mini, not_ship)
    ok, jpg = cv2.imencode(".jpg", ann, [cv2.IMWRITE_JPEG_QUALITY, 90])
    draw_ms = (time.perf_counter() - t) * 1e3
    s["annotated"], s["conf"], s["dets"], s["mini"], s["not_ship"] = jpg.tobytes(), conf, dets, mini, not_ship
    raw, coarse = s["raw"], s["coarse"]
    model_ms = raw.model_ms + (coarse.model_ms if coarse else 0.0)
    infer_ms = raw.total_ms + (coarse.total_ms if coarse else 0.0)
    n_large = sum(bool(is_large(d, gsd)) for d in dets) if gsd is not None else None
    return {
        "session": sid, "model": s["model"], "filename": s["filename"], "conf": conf, "gsd": gsd,
        "count": len(dets), "count_large": n_large,
        "activity": activity_index(len(dets), n_large, raw.width, raw.height, gsd, s.get("geo")),
        "count_medium": (len(dets) - n_large) if n_large is not None else None,
        "count_mini_not_counted": len(mini) if gsd is not None else None, "count_all_detections": len(all_dets),
        "min_length_m": min_len, "mini_boat_filter": gsd is not None and min_len > 0,
        "ship_check": bool(s["verify"] and cut is not None), "ship_check_available": cut is not None,
        "ship_check_cut": cut, "count_not_ships": len(not_ship),
        "image": {"width": raw.width, "height": raw.height}, "tiles": raw.n_tiles,
        "tiles_half_size": coarse.n_tiles if coarse else 0, "long_from_half_size": n_long,
        "long_ship_pass": bool(use_long), "long_ship_pass_available": coarse is not None, "oriented": s["oriented"],
        "timing_ms": {"decode": round(s["decode_ms"], 1), "model": round(model_ms, 1),
                      "tiling_and_model_total": round(infer_ms, 1), "merge": round(merge_ms, 1),
                      "draw": round(draw_ms, 1),
                      "end_to_end_first_run": round(s["decode_ms"] + infer_ms + merge_ms + draw_ms, 1)},
        "device": DEVICE, "border_restored": restored, "tta": s["tta"], "default_conf": s["default_conf"],
        "is_default_threshold": abs(conf - s["default_conf"]) < 1e-9,
        "expected_error": s["expected_error"], "expected_error_dense": s["expected_error_dense"],
        "expected_error_large": s["expected_error_large"],
        "expected_error_no_mini": s["expected_error_no_mini"] if abs(min_len - MINI_BOAT_M) < 1e-9 else None,
        "model_description": s["model_description"],
        "detections": [det_dict(d, i, gsd, min_len, _p(pship, d)) for i, d in enumerate(dets, 1)]
                      + [det_dict(d, None, gsd, min_len, _p(pship, d)) for d in mini]
                      + [det_dict(d, None, gsd, min_len, _p(pship, d), True) for d in not_ship],
        "annotated_url": f"/api/annotated/{sid}.jpg?c={conf}",
        **({"area": _area_payload(s["geo"], dets, list(mini) + list(not_ship))} if s.get("geo") else {}),
    }


@app.get("/")
def index():
    # no-store: an old cached copy of the page would keep running an outdated frontend
    return FileResponse(Path(__file__).parent / "static/index.html", headers={"Cache-Control": "no-store"})


@app.get("/api/models")
def models():
    return {"models": available_models(), "device": DEVICE, "conf_floor": CONF_FLOOR,
            "classes": CLASS_NAMES, "large_ship_m": LARGE_SHIP_M, "mini_boat_m": MINI_BOAT_M}


@app.post("/api/detect")
async def detect(file: UploadFile = File(...), model: str = Form(...), conf: float | None = Form(None),
                 gsd: float | None = Form(None), min_length_m: float = Form(MINI_BOAT_M),
                 long_ships: bool = Form(True), verify_ships: bool = Form(False)):
    data = await file.read()
    if len(data) > MAX_UPLOAD_MB * 1e6:
        raise HTTPException(413, f"image larger than {MAX_UPLOAD_MB} MB")
    if gsd is not None and not (0.01 <= gsd <= 30):
        raise HTTPException(400, "resolution must be between 0.01 and 30 metres per pixel")
    if not (0 <= min_length_m <= 400):
        raise HTTPException(400, "minimum length must be between 0 and 400 metres")
    t = time.perf_counter()
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    decode_ms = (time.perf_counter() - t) * 1e3
    if img is None:
        raise HTTPException(400, "could not read the file as an image (use JPG, PNG or TIFF)")
    if img.shape[0] * img.shape[1] > MAX_PIXELS:
        raise HTTPException(413, "image too large (max 144 megapixels)")
    return _detect_image(img, file.filename, decode_ms, model, conf, gsd, min_length_m, long_ships, None, verify_ships)


def _detect_image(img: np.ndarray, filename: str | None, decode_ms: float, model: str, conf: float | None,
                  gsd: float | None, min_length_m: float, long_ships: bool, geo: dict | None = None,
                  verify_ships: bool = True) -> dict:
    """Shared by uploads and the ports map: tiled detection + half-size pass, stored as a session."""
    info = next((x for x in available_models() if x["name"] == model), None)
    if info is None:
        raise HTTPException(404, f"unknown model {model}")
    with _lock:
        m = get_model(model)
        raw = infer_raw(m, img, conf=CONF_FLOOR, device=DEVICE, tta=info["tta"])
        coarse = (infer_raw_coarse(m, img, conf=CONF_FLOOR, device=DEVICE, tta=info["tta"])
                  if TWO_SCALE and raw.n_tiles > 1 else None)
    conf = float(np.clip(info["default_conf"] if conf is None else conf, CONF_FLOOR, 0.99))
    sid = uuid.uuid4().hex[:12]
    _sessions[sid] = {"raw": raw, "coarse": coarse, "image": img, "filename": filename, "geo": geo, "decode_ms": decode_ms, "gsd": gsd,
                      "min_length_m": float(min_length_m), "long_ships": bool(long_ships),
                      "verify": bool(verify_ships), "verifier_cut": info.get("verifier_cut"),
                      "model": model, "model_description": info["description"], "oriented": m.task == "obb",
                      "tta": info["tta"], "default_conf": info["default_conf"],
                      "expected_error": info["expected_error"], "expected_error_dense": info["expected_error_dense"],
                      "expected_error_large": info["expected_error_large"],
                      "expected_error_no_mini": info["expected_error_no_mini"]}
    while len(_sessions) > 8:
        _sessions.popitem(last=False)
    return result_payload(sid, conf)


@app.post("/api/threshold")
def rethreshold(session: str = Form(...), conf: float = Form(...), min_length_m: float | None = Form(None),
                long_ships: bool | None = Form(None), verify_ships: bool | None = Form(None)):
    if session not in _sessions:
        raise HTTPException(404, "session expired: upload the image again")
    if long_ships is not None:   # instant: the half-size detections are already stored, only the merge changes
        _sessions[session]["long_ships"] = bool(long_ships)
    if verify_ships is not None:  # instant after the first time: P(ship) is cached per box
        _sessions[session]["verify"] = bool(verify_ships)
    if min_length_m is not None:
        if not (0 <= min_length_m <= 400):
            raise HTTPException(400, "minimum length must be between 0 and 400 metres")
        _sessions[session]["min_length_m"] = float(min_length_m)
    return result_payload(session, float(np.clip(conf, CONF_FLOOR, 0.99)))


@app.get("/api/annotated/{sid}.jpg")
def annotated(sid: str):
    if sid not in _sessions:
        raise HTTPException(404, "session expired")
    s = _sessions[sid]
    name = Path(s["filename"] or "image").stem + f"_ships_{len(s['dets'])}.jpg"
    return Response(s["annotated"], media_type="image/jpeg",
                    headers={"Content-Disposition": f'inline; filename="{name}"'})


@app.get("/api/detections/{sid}.csv")
def detections_csv(sid: str):
    if sid not in _sessions:
        raise HTTPException(404, "session expired")
    s = _sessions[sid]
    buf = io.StringIO()
    buf.write("id,class,size,counted,length_m,length_px,confidence,center_x,center_y,x1,y1,x2,y2,x3,y3,x4,y4\n")
    rows = ([(i, d, False) for i, d in enumerate(s["dets"], 1)] + [("", d, False) for d in s["mini"]]
            + [("", d, True) for d in s.get("not_ship", [])])
    for i, d, ns in rows:
        r = det_dict(d, i or None, s["gsd"], s["min_length_m"], _p(s.get("pship", {}), d), ns)
        c = d.poly.mean(0)
        buf.write(f"{i},ship,{r['size'] or ''},{'yes' if r['counted'] else 'no'},{'' if r['length_m'] is None else r['length_m']},{r['length_px']},"
                  f"{d.conf:.4f},{c[0]:.1f},{c[1]:.1f}," + ",".join(f"{v:.1f}" for v in d.poly.ravel()) + "\n")
    name = Path(s["filename"] or "image").stem + "_detections.csv"
    return Response(buf.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{name}"'})


# ----------------------------------------------------------------------------- ports map: count ships in an area
# The map page (/map) shows ports as ship emojis on Esri World Imagery. The user drags a rectangle; the server fetches
# the same satellite tiles for that rectangle, stitches them into one image at a fixed zoom, and runs exactly the
# pipeline used for uploads (tiles + half-size pass + merge). The GSD comes from the Web-Mercator zoom and latitude,
# so lengths in metres, the large-ship split and the mini-boat filter all work without the user typing a resolution.
import math  # noqa: E402
import socket  # noqa: E402
from concurrent.futures import ThreadPoolExecutor  # noqa: E402

import requests  # noqa: E402
import urllib3.util.connection as _urllib3_conn  # noqa: E402

_urllib3_conn.allowed_gai_family = lambda: socket.AF_INET  # IPv6 routes time out on this network (kaggle_ipv4.py)
TILE_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
TILE_ATTRIBUTION = "Imagery: Esri World Imagery (Esri, Vantor, Earthstar Geographics, GIS User Community)"
AREA_ZOOMS = (19, 18)            # ~0.3 m and ~0.6 m per pixel at the equator; the sharpest one that fits is used
AREA_MAX_PIXELS = 16_000_000     # ~4000 x 4000 px: a few seconds of fetching and counting on the M4
_http = requests.Session()
_http.headers["User-Agent"] = "ship-counter-student-project/1.0"


def lonlat_to_px(lon: float, lat: float, z: int) -> tuple[float, float]:
    n = 256 * 2 ** z
    s = math.sin(math.radians(lat))
    return (lon + 180.0) / 360.0 * n, (0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * n


def px_to_lonlat(x: float, y: float, z: int) -> tuple[float, float]:
    n = 256 * 2 ** z
    return x / n * 360.0 - 180.0, math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / n))))


def gsd_at(lat: float, z: int) -> float:
    """Ground metres per pixel of a Web-Mercator tile pyramid at zoom z and latitude lat."""
    return 156543.03392 * math.cos(math.radians(lat)) / 2 ** z


def area_size(south: float, west: float, north: float, east: float, z: int) -> tuple[int, int]:
    x0, y0 = lonlat_to_px(west, north, z)
    x1, y1 = lonlat_to_px(east, south, z)
    return round(x1 - x0), round(y1 - y0)


def pick_zoom(south: float, west: float, north: float, east: float) -> int | None:
    for z in AREA_ZOOMS:
        w, h = area_size(south, west, north, east, z)
        if w * h <= AREA_MAX_PIXELS:
            return z
    return None


def _tile(z: int, x: int, y: int) -> np.ndarray:
    r = _http.get(TILE_URL.format(z=z, x=x, y=y), timeout=20)
    r.raise_for_status()
    im = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
    if im is None:
        raise ValueError(f"tile {z}/{x}/{y} is not an image")
    return cv2.resize(im, (256, 256)) if im.shape[:2] != (256, 256) else im


def fetch_area(south: float, west: float, north: float, east: float, z: int) -> tuple[np.ndarray, tuple[float, float], int]:
    """Stitch the satellite tiles covering the box; returns (BGR image, its top-left global pixel, tiles fetched)."""
    x0, y0 = lonlat_to_px(west, north, z)
    x1, y1 = lonlat_to_px(east, south, z)
    tx0, ty0, tx1, ty1 = int(x0 // 256), int(y0 // 256), int((x1 - 1e-9) // 256), int((y1 - 1e-9) // 256)
    keys = [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]
    with ThreadPoolExecutor(12) as ex:
        tiles = list(ex.map(lambda k: _tile(z, *k), keys))
    canvas = np.zeros(((ty1 - ty0 + 1) * 256, (tx1 - tx0 + 1) * 256, 3), np.uint8)
    for (tx, ty), im in zip(keys, tiles):
        canvas[(ty - ty0) * 256:(ty - ty0 + 1) * 256, (tx - tx0) * 256:(tx - tx0 + 1) * 256] = im
    ox, oy = round(x0) - tx0 * 256, round(y0) - ty0 * 256
    w, h = round(x1 - x0), round(y1 - y0)
    return np.ascontiguousarray(canvas[oy:oy + h, ox:ox + w]), (float(round(x0)), float(round(y0))), len(keys)


def _area_payload(geo: dict, dets, mini) -> dict:
    """Ship polygons in latitude/longitude, in the same order as `detections` (counted ships, then mini boats)."""
    ox, oy, z = geo["origin_px"][0], geo["origin_px"][1], geo["zoom"]

    def ll(poly):
        return [[round(float(lat), 7), round(float(lon), 7)] for lon, lat in (px_to_lonlat(ox + float(x), oy + float(y), z) for x, y in poly)]
    return {**{k: v for k, v in geo.items() if k != "origin_px"},
            "polygons_latlon": [ll(d.poly) for d in dets] + [ll(d.poly) for d in mini]}


@app.get("/map")
def map_page():
    return FileResponse(Path(__file__).parent / "static/map.html", headers={"Cache-Control": "no-store"})


@app.get("/ports.json")
def ports():
    return FileResponse(Path(__file__).parent / "static/ports.json", headers={"Cache-Control": "no-store"})


@app.post("/api/count_area")
def count_area(south: float = Form(...), west: float = Form(...), north: float = Form(...), east: float = Form(...),
               model: str = Form(...), min_length_m: float = Form(MINI_BOAT_M), long_ships: bool = Form(True),
               verify_ships: bool = Form(False)):
    if not (-85 < south < north < 85) or not (-180 <= west < east <= 180):
        raise HTTPException(400, "invalid area: draw a rectangle from one corner to the opposite corner")
    if not (0 <= min_length_m <= 400):
        raise HTTPException(400, "minimum length must be between 0 and 400 metres")
    z = pick_zoom(south, west, north, east)
    if z is None:
        w, h = area_size(south, west, north, east, AREA_ZOOMS[-1])
        km = gsd_at((south + north) / 2, AREA_ZOOMS[-1]) / 1000
        raise HTTPException(413, f"area too large ({w * km:.1f} x {h * km:.1f} km): select at most about "
                                 f"{math.sqrt(AREA_MAX_PIXELS) * km:.1f} x {math.sqrt(AREA_MAX_PIXELS) * km:.1f} km "
                                 "(zoom in further), so small boats stay at full resolution")
    w, h = area_size(south, west, north, east, z)
    if min(w, h) < 64:
        raise HTTPException(400, "area too small: drag a larger rectangle")
    t = time.perf_counter()
    try:
        img, origin, n_tiles = fetch_area(south, west, north, east, z)
    except Exception as e:  # network / imagery service problem: say so, never count a blank image
        raise HTTPException(502, f"could not download the satellite imagery ({type(e).__name__}); check the "
                                 "internet connection and try again")
    fetch_ms = (time.perf_counter() - t) * 1e3
    gsd = gsd_at((south + north) / 2, z)
    geo = {"bounds": {"south": south, "west": west, "north": north, "east": east}, "zoom": z,
           "gsd_m": round(gsd, 4), "origin_px": origin, "imagery_tiles": n_tiles, "fetch_ms": round(fetch_ms, 1),
           "width_km": round(w * gsd / 1000, 3), "height_km": round(h * gsd / 1000, 3),
           "attribution": TILE_ATTRIBUTION}
    name = f"area_{(south + north) / 2:.4f}_{(west + east) / 2:.4f}_z{z}.jpg"
    return _detect_image(img, name, fetch_ms, model, None, gsd, min_length_m, long_ships, geo, verify_ships)
