"""Full-scene ship detection by overlapping tiles, with count-aware merging.

Copied from the car project (Project 2), which extended Project 1 (aircraft) to classes. The ship model has one
class (0 ship); the class machinery is kept so the code stays shared. Project 1's notes on the merge follow (they
apply unchanged; "aircraft" = "ship"). Ships are more elongated than aircraft (DOTA train: median length 42 px,
p90 81 px, max ~1760 px for large cargo ships and tankers), so step 3 (border fallback) matters more here: a ship
longer than the 256 px overlap is truncated in every tile and is recovered, once, by that step.

Why: satellite scenes (DOTA: up to ~4000-12000 px) are far larger than the network input. Down-scaling the whole
scene would shrink small aircraft below detectability, so the scene is cut into overlapping tiles at native
resolution. Overlap creates duplicates (the same aircraft seen in 2-4 tiles) and truncated partial detections at tile
borders -- both inflate the count. They are removed in three steps:
  1. border flag: a detection that touches an *internal* tile edge (not an image edge) may be a truncated part of an
     aircraft. Any aircraft no longer than the overlap (256 px; test p95 length is 305 px) lies complete inside a
     neighbouring tile, so the complete copy is preferred.
  2. rotated NMS (exact polygon IoU, plus containment) over the complete (non-border) detections of all tiles.
  3. border fallback: a border detection is added back only if it does not overlap any detection already kept.
     This recovers aircraft longer than the overlap, which are truncated in every tile, counting each once.
The final count is the number of detections that survive these steps and the confidence threshold.

Greedy steps run in descending confidence, so merging at a low threshold and then thresholding is NOT exactly the same
as thresholding first; `merge()` is therefore re-run for every threshold during evaluation (it is cheap).

Works for oriented (YOLO-OBB) and horizontal (YOLO detect) models; horizontal boxes become 4-point polygons.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import Polygon

CLASS_NAMES = {0: "ship"}
SHIP = 0


@dataclass
class Detection:
    poly: np.ndarray  # 4 x 2, image pixel coordinates
    conf: float
    border: bool = False
    cls: int = 0

    def to_dict(self, i: int) -> dict:
        p = self.poly.astype(np.float64)
        return {"id": i, "cls": int(self.cls), "class": CLASS_NAMES.get(int(self.cls), str(self.cls)),
                "conf": round(float(self.conf), 4), "polygon": p.round(1).tolist(),
                "center": p.mean(0).round(1).tolist()}


@dataclass
class RawScene:
    """Every tile detection above the inference threshold, before merging (cacheable)."""
    polys: np.ndarray  # N x 4 x 2
    confs: np.ndarray  # N
    border: np.ndarray  # N bool
    width: int
    height: int
    n_tiles: int
    model_ms: float
    total_ms: float
    cls: np.ndarray | None = None  # N int (None for caches without classes: all treated as ships)

    def classes(self) -> np.ndarray:
        return self.cls if self.cls is not None else np.zeros(len(self.confs), np.int64)


@dataclass
class SceneResult:
    detections: list[Detection]
    timings_ms: dict = field(default_factory=dict)
    n_tiles: int = 0
    n_raw: int = 0
    n_border: int = 0
    n_border_restored: int = 0

    @property
    def count(self) -> int:
        """Number of ships (class 0)."""
        return sum(d.cls == SHIP for d in self.detections)

    @property
    def count_by_class(self) -> dict:
        return {name: sum(d.cls == c for d in self.detections) for c, name in CLASS_NAMES.items()}


def tile_origins(w: int, h: int, tile: int, overlap: int) -> list[tuple[int, int]]:
    step = tile - overlap
    xs = list(range(0, max(w - tile, 0) + 1, step)) or [0]
    ys = list(range(0, max(h - tile, 0) + 1, step)) or [0]
    if xs[-1] + tile < w:
        xs.append(w - tile)
    if ys[-1] + tile < h:
        ys.append(h - tile)
    return [(x, y) for y in ys for x in xs]


def _overlap(pa: Polygon, pb: Polygon) -> tuple[float, float]:
    """(IoU, intersection / smaller area)."""
    inter = pa.intersection(pb).area
    if inter <= 0:
        return 0.0, 0.0
    union = pa.area + pb.area - inter
    return inter / union, inter / max(min(pa.area, pb.area), 1e-6)


def disable_nms_time_limit() -> None:
    """Ultralytics' NMS gives up after 2 s + 0.05 s per image and returns NO boxes for the remaining images of the
    batch (ultralytics/utils/nms.py, "NMS time limit exceeded"). On the M4 the clock also includes waiting for the
    asynchronous MPS forward pass, so dense or slow batches could silently lose whole tiles. We lift the limit so that
    every tile is always fully post-processed; the NMS itself (IoU, max_det, class-agnostic) is unchanged.
    Note: in Ultralytics 8.4.226 `nms=None` (the default) runs YOLO26's one-to-many head followed by this NMS; the
    NMS-free one-to-one head is used only with `nms=False`. Training validation (checkpoint choice), evaluation, the
    website and the exported models all use the same default path."""
    from ultralytics.utils import nms
    if getattr(nms.non_max_suppression, "_no_time_limit", False):
        return
    orig = nms.non_max_suppression

    def non_max_suppression(*args, **kwargs):
        kwargs["max_time_img"] = 1e6
        return orig(*args, **kwargs)

    non_max_suppression._no_time_limit = True
    nms.non_max_suppression = non_max_suppression


def poly_nms(dets: list[Detection], iou_thr: float, contain_thr: float = 0.8) -> list[Detection]:
    """Greedy NMS on exact polygon IoU (descending confidence); also removes a box mostly inside a kept one."""
    dets = sorted(dets, key=lambda d: -d.conf)
    polys = [Polygon(d.poly).buffer(0) for d in dets]
    bbs = np.array([[*d.poly.min(0), *d.poly.max(0)] for d in dets]) if dets else np.zeros((0, 4))
    keep, removed = [], np.zeros(len(dets), bool)
    for i in range(len(dets)):
        if removed[i]:
            continue
        keep.append(i)
        cand = np.where(~removed[i + 1:] & (bbs[i + 1:, 0] < bbs[i, 2]) & (bbs[i + 1:, 2] > bbs[i, 0])
                        & (bbs[i + 1:, 1] < bbs[i, 3]) & (bbs[i + 1:, 3] > bbs[i, 1]))[0] + i + 1
        for j in cand:
            iou, cont = _overlap(polys[i], polys[j])
            if iou > iou_thr or cont > contain_thr:
                removed[j] = True
    return [dets[i] for i in keep]


def merge(raw: RawScene, conf: float, nms_iou: float = 0.3, border_mode: str = "fallback") -> tuple[list[Detection], int]:
    """Turn raw tile detections into the final scene detections. Returns (detections, n_border_restored).

    border_mode: "fallback" (default, see module doc), "drop" (discard all border detections) or
    "keep" (treat border detections like any other; ablation only).
    """
    # Multi-class models (B2) also detect look-alikes (harbor, trucks, containers, cranes ...). Those classes have
    # already competed with "ship" for the same object inside each tile (class-agnostic NMS in Ultralytics); only
    # ships are merged and counted from here on. For one-class models this changes nothing.
    sel = (raw.confs >= conf) & (raw.classes() == SHIP)
    dets = [Detection(p, float(c), bool(b), int(k)) for p, c, b, k in
            zip(raw.polys[sel], raw.confs[sel], raw.border[sel], raw.classes()[sel])]
    if raw.n_tiles <= 1:
        return sorted(dets, key=lambda d: -d.conf), 0
    if border_mode == "keep":
        return poly_nms(dets, nms_iou), 0
    kept = poly_nms([d for d in dets if not d.border], nms_iou)
    if border_mode == "drop":
        return kept, 0
    border = poly_nms([d for d in dets if d.border], nms_iou, contain_thr=0.5)
    kp = [Polygon(d.poly).buffer(0) for d in kept]
    kb = np.array([[*d.poly.min(0), *d.poly.max(0)] for d in kept]) if kept else np.zeros((0, 4))
    restored = 0
    for d in border:
        p = Polygon(d.poly).buffer(0)
        lo, hi = d.poly.min(0), d.poly.max(0)
        near = np.where((kb[:, 0] < hi[0]) & (kb[:, 2] > lo[0]) & (kb[:, 1] < hi[1]) & (kb[:, 3] > lo[1]))[0]
        if all(max(_overlap(p, kp[j])) < 0.3 for j in near):
            kept.append(d)
            kp.append(p)
            kb = np.vstack([kb, [*lo, *hi]])
            restored += 1
    return sorted(kept, key=lambda d: -d.conf), restored


COARSE_SCALE = 0.5  # second pass: the scene at half size, so a 1024 px tile covers 2048 px of the original
LONG_PX = 256       # = tile overlap: ships longer than this may never lie whole inside one full-resolution tile
PIECE_THR = 0.5     # a full-resolution box with >= this share of its area inside a long ship is a piece of it


def box_length(poly: np.ndarray) -> float:
    """Long side of a 4-point box (px)."""
    e = np.linalg.norm(np.roll(poly, -1, 0) - poly, axis=1)
    return float(max(e[0], e[1]))


def merge_two_scale(fine: RawScene, coarse: RawScene | None, conf: float, nms_iou: float = 0.3,
                    border_mode: str = "fallback", long_px: float = LONG_PX, piece_thr: float = PIECE_THR
                    ) -> tuple[list[Detection], int, int]:
    """Combine the full-resolution pass with a half-size pass for long ships. Returns (dets, restored, n_long).

    Why: a ship longer than the 256 px tile overlap (large warships, tankers: up to ~1700 px at DOTA resolutions) is
    never seen whole by the full-resolution tiles. The model then boxes pieces of it (one ship counted twice) or
    nothing at all. At half size the same ship fits inside one tile and is detected whole.
    Rule (fixed from the tile geometry, not tuned on any split):
      * from the half-size pass keep only LONG ships (long side > long_px in original pixels, i.e. longer than the
        overlap) -- small boats shrink below detectability at half size, so they stay with the full-size pass;
      * drop a full-size detection when >= piece_thr of its area lies inside a kept long ship (it is a piece or a
        duplicate of that ship); every other full-size detection is kept.
    Scenes that fit in one tile are seen whole already: the half-size pass is not used there.
    `coarse` polygons must already be in original-image pixels.
    """
    dets, restored = merge(fine, conf, nms_iou, border_mode)
    if coarse is None or fine.n_tiles <= 1:
        return dets, restored, 0
    cd, _ = merge(coarse, conf, nms_iou, border_mode)
    long = [d for d in cd if box_length(d.poly) > long_px]
    if not long:
        return dets, restored, 0
    lp = [Polygon(d.poly).buffer(0) for d in long]
    lb = np.array([[*d.poly.min(0), *d.poly.max(0)] for d in long])
    out = list(long)
    for d in dets:
        lo, hi = d.poly.min(0), d.poly.max(0)
        near = np.where((lb[:, 0] < hi[0]) & (lb[:, 2] > lo[0]) & (lb[:, 1] < hi[1]) & (lb[:, 3] > lo[1]))[0]
        if near.size:
            p = Polygon(d.poly).buffer(0)
            if any(p.intersection(lp[j]).area / max(p.area, 1e-6) >= piece_thr for j in near):
                continue
        out.append(d)
    return sorted(out, key=lambda d: -d.conf), restored, len(long)


def infer_raw_coarse(model, image: np.ndarray, scale: float = COARSE_SCALE, **kw) -> RawScene:
    """The half-size pass: infer on the resized scene and map boxes back to original pixels."""
    import cv2
    h0, w0 = image.shape[:2]
    small = cv2.resize(image, (round(w0 * scale), round(h0 * scale)), interpolation=cv2.INTER_AREA)
    r = infer_raw(model, small, **kw)
    r.polys = r.polys / scale
    r.width, r.height = w0, h0
    return r


def _results_to_polys(r) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if getattr(r, "obb", None) is not None:
        return (r.obb.xyxyxyxy.cpu().numpy().reshape(-1, 4, 2), r.obb.conf.cpu().numpy(),
                r.obb.cls.cpu().numpy().astype(np.int64))
    b = r.boxes.xyxy.cpu().numpy()
    polys = np.stack([b[:, [0, 1]], b[:, [2, 1]], b[:, [2, 3]], b[:, [0, 3]]], 1) if len(b) else np.zeros((0, 4, 2))
    return polys, r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy().astype(np.int64)


TTA_VIEWS = ("id", "hflip", "vflip", "rot180")


def _view(img: np.ndarray, v: str) -> np.ndarray:
    return {"id": img, "hflip": img[:, ::-1], "vflip": img[::-1], "rot180": img[::-1, ::-1]}[v].copy()


def _unview(polys: np.ndarray, v: str, tile: int) -> np.ndarray:
    p = polys.copy()
    if v in ("hflip", "rot180"):
        p[..., 0] = tile - p[..., 0]
    if v in ("vflip", "rot180"):
        p[..., 1] = tile - p[..., 1]
    return p


def _tta_vote(views: list[tuple[np.ndarray, np.ndarray, np.ndarray]], iou_thr: float = 0.5
              ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fuse the detections of one tile seen in several flipped views.

    Greedy, by descending confidence: a detection gathers at most one matching detection (IoU > iou_thr) from every
    other view. The fused box is the most confident member; the fused confidence is the SUM of member confidences
    divided by the number of views, so an object found in only one view keeps 1/4 of its score. A spurious detection
    that appears in a single view therefore falls below the operating threshold, while a real aircraft found in all
    views keeps its full score.
    """
    n = len(views)
    P = [v[0] for v in views]
    C = [v[1] for v in views]
    allp = np.concatenate(P) if sum(len(p) for p in P) else np.zeros((0, 4, 2))
    if len(allp) == 0:
        return np.zeros((0, 4, 2), np.float32), np.zeros(0, np.float32), np.zeros(0, np.int64)
    allc = np.concatenate(C)
    allk = np.concatenate([v[2] for v in views])
    vid = np.concatenate([np.full(len(p), i) for i, p in enumerate(P)])
    order = np.argsort(-allc)
    polys = [Polygon(q).buffer(0) for q in allp]
    bb = np.concatenate([allp.min(1), allp.max(1)], 1)
    used = np.zeros(len(allp), bool)
    out_p, out_c, out_k = [], [], []
    for i in order:
        if used[i]:
            continue
        used[i] = True
        total = allc[i]
        cand = np.where(~used & (vid != vid[i]) & (bb[:, 0] < bb[i, 2]) & (bb[:, 2] > bb[i, 0])
                        & (bb[:, 1] < bb[i, 3]) & (bb[:, 3] > bb[i, 1]))[0]
        best = {}
        for j in cand:
            iou = _overlap(polys[i], polys[j])[0]
            if iou > iou_thr and iou > best.get(vid[j], (0, -1))[0]:
                best[vid[j]] = (iou, j)
        for _, j in best.values():
            used[j] = True
            total += allc[j]
        out_p.append(allp[i])
        out_c.append(total / n)
        out_k.append(allk[i])  # class of the most confident member
    return np.array(out_p, np.float32), np.array(out_c, np.float32), np.array(out_k, np.int64)


def infer_raw(model, image: np.ndarray, tile: int = 1024, overlap: int = 256, conf: float = 0.01,
              border_margin: int = 3, batch: int = 4, device: str | None = None, predict_fn=None,
              tta: bool = False) -> RawScene:
    """Run the detector on every tile of a full scene (BGR uint8) and collect detections in scene coordinates.

    predict_fn(list_of_tiles) -> list of (polys Nx4x2, confs N, classes N) may replace the Ultralytics model
    (e.g. Core ML). The Ultralytics path uses a class-agnostic top-k: one class per predicted box.
    tta: run every tile in 4 flipped views and fuse them by voting (`_tta_vote`); about 4x the model time.
    """
    views = TTA_VIEWS if tta else ("id",)
    if tta:
        batch = max(1, batch // 2)
    t0 = time.perf_counter()
    h, w = image.shape[:2]
    origins = tile_origins(w, h, tile, overlap)
    polys, confs, border, classes = [], [], [], []
    t_model = 0.0
    for k in range(0, len(origins), batch):
        chunk = origins[k:k + batch]
        crops = []
        for x0, y0 in chunk:
            crop = image[y0:y0 + tile, x0:x0 + tile]
            ch, cw = crop.shape[:2]
            if ch < tile or cw < tile:  # pad scenes smaller than a tile (grey, as in training)
                pad = np.full((tile, tile, 3), 114, np.uint8)
                pad[:ch, :cw] = crop
                crop = pad
            crops.append(crop)
        t1 = time.perf_counter()
        inputs = [_view(c, v) for c in crops for v in views]
        if predict_fn is not None:
            flat = predict_fn(inputs)
        else:
            # per-view floor: a fused score is the mean over views, so keep everything that could still reach `conf`
            floor = conf / len(views) if tta else conf
            disable_nms_time_limit()
            res = model.predict(inputs, imgsz=tile, conf=floor, max_det=1000, agnostic_nms=True, verbose=False,
                                device=device)
            flat = [_results_to_polys(r) for r in res]
        outs = []
        for i in range(len(crops)):
            per = [(_unview(flat[i * len(views) + k][0], v, tile), flat[i * len(views) + k][1],
                    flat[i * len(views) + k][2] if len(flat[i * len(views) + k]) > 2
                    else np.zeros(len(flat[i * len(views) + k][1]), np.int64))
                   for k, v in enumerate(views)]
            outs.append(_tta_vote(per) if tta else per[0])
        t_model += time.perf_counter() - t1
        for (x0, y0), (tp, tc, tk) in zip(chunk, outs):
            internal = (x0 > 0, y0 > 0, x0 + tile < w, y0 + tile < h)  # left, top, right, bottom
            for poly, c, k in zip(tp, tc, tk):
                if c < conf:
                    continue
                lx, ty = poly.min(0)
                rx, by = poly.max(0)
                on_border = ((internal[0] and lx <= border_margin) or (internal[1] and ty <= border_margin)
                             or (internal[2] and rx >= tile - border_margin) or (internal[3] and by >= tile - border_margin))
                p = poly + [x0, y0]
                p[:, 0] = p[:, 0].clip(0, w)
                p[:, 1] = p[:, 1].clip(0, h)
                polys.append(p)
                confs.append(float(c))
                border.append(on_border)
                classes.append(int(k))
    return RawScene(np.array(polys, np.float32).reshape(-1, 4, 2), np.array(confs, np.float32),
                    np.array(border, bool), w, h, len(origins), t_model * 1e3, (time.perf_counter() - t0) * 1e3,
                    np.array(classes, np.int64))


def detect_scene(model, image: np.ndarray, tile: int = 1024, overlap: int = 256, conf: float = 0.25,
                 nms_iou: float = 0.3, border_mode: str = "fallback", device: str | None = None,
                 predict_fn=None, two_scale: bool = True) -> SceneResult:
    """Detect and count ships in a full scene (BGR uint8 array); `.count` is the number of ships.
    two_scale: add the half-size pass for ships longer than the tile overlap (`merge_two_scale`)."""
    raw = infer_raw(model, image, tile, overlap, conf=conf, device=device, predict_fn=predict_fn)
    coarse = None
    if two_scale and raw.n_tiles > 1:
        coarse = infer_raw_coarse(model, image, tile=tile, overlap=overlap, conf=conf, device=device,
                                  predict_fn=predict_fn)
    t = time.perf_counter()
    dets, restored, n_long = merge_two_scale(raw, coarse, conf, nms_iou, border_mode)
    merge_ms = (time.perf_counter() - t) * 1e3
    model_ms = raw.model_ms + (coarse.model_ms if coarse else 0.0)
    total_ms = raw.total_ms + (coarse.total_ms if coarse else 0.0) + merge_ms
    res = SceneResult(dets, {"model_ms": model_ms, "merge_ms": merge_ms, "total_ms": total_ms},
                      n_tiles=raw.n_tiles + (coarse.n_tiles if coarse else 0), n_raw=len(raw.confs),
                      n_border=int(raw.border.sum()), n_border_restored=restored)
    res.n_long_from_half_size = n_long
    return res
