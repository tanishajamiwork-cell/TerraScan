"""Imagery for the website's map section: fetch USGS orthoimagery for a box the user drew on the map, as one image
for the satellite detector.

Source: USGS The National Map "USGSNAIPPlus" image service
(https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer): USDA NAIP aerial imagery (0.6-1 m)
plus state/city high-resolution orthoimagery (down to 15-30 cm) for the United States. US federal data: public domain,
and the service lists no access or use constraints; the page still shows the attribution
"USGS, USDA, The National Map: Orthoimagery". Outside the US there is no high-resolution coverage.
Esri/Google imagery is NOT used: their terms forbid downloading tiles. Imagery is fetched on demand for one box
and kept in memory only (last 8 counts); it is never used for training, selection or evaluation.
"""
from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor

import socket

import cv2
import numpy as np
import requests
import urllib3.util.connection as _urllib3_conn

# Use IPv4 only. On networks with broken IPv6, requests tries the service's IPv6 address first and hangs until the
# timeout, so the map count never finishes (IPv4 answers in about 1.5 s). The Kaggle wrapper does the same.
_urllib3_conn.allowed_gai_family = lambda: socket.AF_INET

SERVICE = "https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPPlus/ImageServer"
ATTRIBUTION = "USGS, USDA, The National Map: Orthoimagery (public domain)"
MAX_SIDE_M = 2000          # largest box side the server will fetch (2 km)
MAX_REQ = 4000             # the service's largest export, pixels per side
R = 6378137.0
_session = requests.Session()
_session.headers["User-Agent"] = "aircraft-counting-student-demo"


def to_merc(lon: float, lat: float) -> tuple[float, float]:
    lat = max(min(lat, 85.0511), -85.0511)
    return R * math.radians(lon), R * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def from_merc(x: float, y: float) -> tuple[float, float]:
    return math.degrees(x / R), math.degrees(2 * math.atan(math.exp(y / R)) - math.pi / 2)


def box_size_m(south: float, west: float, north: float, east: float) -> tuple[float, float]:
    """Ground width and height of the box in metres."""
    lat = (south + north) / 2
    return (east - west) * 111320 * math.cos(math.radians(lat)), (north - south) * 110540


def _export(xmin: float, ymin: float, xmax: float, ymax: float, w: int, h: int) -> np.ndarray | None:
    params = {"bbox": f"{xmin},{ymin},{xmax},{ymax}", "bboxSR": 3857, "imageSR": 3857, "size": f"{w},{h}",
              "format": "jpg", "compressionQuality": 92, "interpolation": "RSP_BilinearInterpolation", "f": "json"}
    for attempt in range(3):
        try:
            r = _session.get(SERVICE + "/exportImage", params=params, timeout=60)
            r.raise_for_status()
            href = r.json()["href"]
            im = cv2.imdecode(np.frombuffer(_session.get(href, timeout=60).content, np.uint8), cv2.IMREAD_COLOR)
            if im is not None:
                return cv2.resize(im, (w, h)) if im.shape[:2] != (h, w) else im
        except (requests.RequestException, KeyError, ValueError):
            pass
        time.sleep(0.7 * (attempt + 1))
    return None


def fetch_box(south: float, west: float, north: float, east: float, m_per_px: float) -> dict:
    """The box as one BGR image at about m_per_px ground metres per pixel (Web Mercator, north up).
    Large boxes are fetched in parts of at most 4000 px and stitched. Raises ValueError if the box is too big,
    RuntimeError if the service does not answer."""
    w_m, h_m = box_size_m(south, west, north, east)
    if max(w_m, h_m) > MAX_SIDE_M:
        raise ValueError(f"area too large ({w_m / 1000:.1f} x {h_m / 1000:.1f} km): zoom in and select at most "
                         f"{MAX_SIDE_M / 1000:.0f} km per side")
    t = time.perf_counter()
    x0, y0 = to_merc(west, south)
    x1, y1 = to_merc(east, north)
    W, H = max(1, round(w_m / m_per_px)), max(1, round(h_m / m_per_px))
    upx, upy = (x1 - x0) / W, (y1 - y0) / H                 # Mercator units per output pixel
    parts = [(c, r) for r in range(0, H, MAX_REQ) for c in range(0, W, MAX_REQ)]

    def get(p):
        c, r = p
        w, h = min(MAX_REQ, W - c), min(MAX_REQ, H - r)
        return _export(x0 + c * upx, y1 - (r + h) * upy, x0 + (c + w) * upx, y1 - r * upy, w, h)

    with ThreadPoolExecutor(4) as ex:
        ims = list(ex.map(get, parts))
    if all(im is None for im in ims):
        raise RuntimeError("the USGS imagery service did not answer; try again in a minute")
    img = np.zeros((H, W, 3), np.uint8)
    for (c, r), im in zip(parts, ims):
        if im is not None:
            img[r:r + im.shape[0], c:c + im.shape[1]] = im
    return {"image": img, "m_per_px": m_per_px, "parts": len(parts), "parts_missing": sum(im is None for im in ims),
            "fetch_ms": (time.perf_counter() - t) * 1e3, "merc": (x0, y1, upx, upy),
            "box": {"south": south, "west": west, "north": north, "east": east},
            "size_m": (round(w_m), round(h_m))}


def blank_fraction(img: np.ndarray) -> float:
    """Share of near-black or near-white pixels: no imagery there (outside coverage)."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return float(((g < 4) | (g > 251)).mean())


def pixel_to_latlon(fetch: dict, px: float, py: float) -> tuple[float, float]:
    x0, y1, upx, upy = fetch["merc"]
    lon, lat = from_merc(x0 + px * upx, y1 - py * upy)
    return lat, lon
