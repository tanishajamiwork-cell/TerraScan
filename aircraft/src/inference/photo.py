"""Camera-photo path: ground-level, oblique and low-altitude aerial photos of aircraft.

The satellite models (src/inference/tiled.py) were trained only on top-down DOTA imagery and fail on photos taken
from the side or at an angle. Ordinary photos are what COCO was collected from, so this path uses an official
COCO-pretrained YOLO26 detector and keeps only its `airplane` class (COCO id 4). No training on our side.

The whole photo is letterboxed to `imgsz` (small photos are upscaled, which helps distant aircraft). The model size,
`imgsz` and the confidence threshold are chosen on the Open Images *validation* photos (src/eval/evaluate_photos.py).
The output is a RawScene, so the website re-thresholds photos exactly like satellite scenes.
"""
from __future__ import annotations

import time

import numpy as np

from inference.tiled import Detection, RawScene, poly_nms

COCO_AIRPLANE = 4


def _predict(model, image, imgsz, conf, device):
    r = model.predict(image, imgsz=imgsz, conf=conf, classes=[COCO_AIRPLANE], device=device, verbose=False,
                      max_det=300)[0]
    b = r.boxes.xyxy.cpu().numpy().astype(np.float64)
    c = r.boxes.conf.cpu().numpy().astype(np.float64)
    polys = np.stack([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], 1) if len(b) else np.zeros((0, 4, 2))
    return polys, c


def fuse_scales(per_scale: list[tuple[np.ndarray, np.ndarray, float]], iou: float, max_px: float | None = None
                ) -> tuple[np.ndarray, np.ndarray]:
    """Scale-aware union of detections made at several input sizes (as in SNIP, Singh & Davis 2018).

    per_scale = [(polys in image px, confs, input-px per image-px), ...], base (smallest) size first. Every base
    detection is kept. From the larger sizes only detections shorter than `max_px` *input* pixels are added: a large
    nearby aircraft upscaled beyond what the network was trained on is split into fragments (measured on val), while
    distant small aircraft are exactly what upscaling is for. The same aircraft found twice is kept once (IoU NMS,
    highest confidence; no containment rule, see `select`)."""
    P, C = [per_scale[0][0]], [per_scale[0][1]]
    for polys, confs, f in per_scale[1:]:
        if max_px is not None and len(polys):
            side = (polys.max(1) - polys.min(1)).max(1) * f
            polys, confs = polys[side < max_px], confs[side < max_px]
        P.append(polys); C.append(confs)
    polys, confs = np.concatenate(P).reshape(-1, 4, 2), np.concatenate(C)
    kept = poly_nms([Detection(p, float(c)) for p, c in zip(polys, confs)], iou, contain_thr=1.01)
    return (np.array([d.poly for d in kept]).reshape(-1, 4, 2), np.array([d.conf for d in kept], np.float64))


def infer_photo(model, image: np.ndarray, imgsz: int | tuple = 1280, conf: float = 0.01, device=None,
                fuse_iou: float = 0.6, max_px: float | None = None) -> RawScene:
    """`imgsz` may be a tuple of sizes (smallest first): the photo is then run at each size and fused with
    `fuse_scales`, so large nearby aircraft and distant small ones are both found."""
    h, w = image.shape[:2]
    t0 = time.perf_counter()
    sizes = (imgsz,) if isinstance(imgsz, int) else tuple(imgsz)
    per = [(*_predict(model, image, s, conf, device), s / max(h, w)) for s in sizes]
    polys, c = per[0][:2] if len(per) == 1 else fuse_scales(per, fuse_iou, max_px)
    model_ms = (time.perf_counter() - t0) * 1e3
    return RawScene(polys=polys, confs=c, border=np.zeros(len(c), bool), width=w, height=h, n_tiles=len(sizes),
                    model_ms=model_ms, total_ms=(time.perf_counter() - t0) * 1e3)


def select(raw: RawScene, conf: float, nms_iou: float | None = None) -> list[Detection]:
    """Detections above `conf`. The YOLO26 head is NMS-free (one box per object); an optional extra NMS is only
    used if it lowers the validation counting error. Containment suppression is off: in oblique photos a nearer
    aircraft often covers most of a farther one, and both must be counted."""
    keep = raw.confs >= conf
    dets = [Detection(p, float(s)) for p, s in zip(raw.polys[keep], raw.confs[keep])]
    dets.sort(key=lambda d: -d.conf)
    return poly_nms(dets, nms_iou, contain_thr=1.01) if nms_iou is not None else dets
