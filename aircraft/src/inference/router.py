"""Automatic image-type routing: top-down satellite/aerial image -> satellite models, ordinary camera photo -> photo path.

A logistic-regression classifier on a 256-d image embedding from the COCO-pretrained YOLO26n backbone
(`YOLO.embed`, ~8 ms on the M4). Trained by src/eval/train_router.py on
  satellite: DOTA *train* images (all categories, so airports and non-airports)   label 0
  photo:     Open Images *validation* airplane photos                              label 1
and tested on images it never saw: our DOTA test scenes, HRPlanesv2 (satellite) and Open Images test (photo).
The website shows which route was taken and lets the user override it.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ROUTER = ROOT / "results/eval/router/router.json"
EMBED_SIZE = 320
_backbone = None


def thumbnail(img: np.ndarray, side: int = 640) -> np.ndarray:
    """Large satellite scenes are shrunk before embedding (INTER_AREA), so the classifier sees the whole image."""
    h, w = img.shape[:2]
    s = side / max(h, w)
    return cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else img


def embed(img: np.ndarray, device=None) -> np.ndarray:
    global _backbone
    if _backbone is None:
        from ultralytics import YOLO
        _backbone = YOLO(str(ROOT / "weights/pretrained/yolo26n.pt"))
    e = _backbone.embed(thumbnail(img), imgsz=EMBED_SIZE, device=device, verbose=False)[0]
    e = e.float().cpu().numpy()
    return e / (np.linalg.norm(e) + 1e-9)


def load_router(path: Path = ROUTER) -> dict | None:
    return json.loads(path.read_text()) if path.exists() else None


def p_photo(img: np.ndarray, router: dict, device=None) -> float:
    z = embed(img, device) @ np.array(router["coef"]) + router["intercept"]
    return float(1 / (1 + np.exp(-z)))
