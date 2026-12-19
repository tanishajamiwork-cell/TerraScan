"""Build the crop set and train the second-stage ship verifier (src/inference/verify.py).

Only DOTA official-train material is used: the multi-class train tiles (data/processed/ship_dota_mc, built from
exactly the train scenes of the ship split) and the land-negative tiles (data/processed/ship_land_neg, train only).
10% of the train SCENES are held out to stop training; the DOTA val scenes choose the cut-off later
(src/eval/eval_verifier.py) and the test scenes are never touched here.

  .venv/bin/python src/eval/train_verifier.py mine     # detector boxes on train tiles -> crops (cached)
  .venv/bin/python src/eval/train_verifier.py train    # -> weights/verifier/verifier.pt
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from shapely.geometry import Polygon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from inference.verify import WEIGHTS, VerifierNet, crop, device, to_tensor  # noqa: E402

MC = ROOT / "data/processed/ship_dota_mc/yolo"
LN = ROOT / "data/processed/ship_land_neg"
CACHE = ROOT / "data/processed/verifier"
# labelled negatives kept per class (0 ship is the positive class)
NEG_CAP = {1: 12000, 2: 12000, 3: 4000, 4: 5000, 5: 3200}
POS_CAP = 30000
SEED = 0


def read_labels(p: Path, w: int, h: int) -> list[tuple[int, np.ndarray]]:
    out = []
    if p.exists():
        for r in p.read_text().split("\n"):
            v = r.split()
            if len(v) >= 9:
                out.append((int(v[0]), np.array(v[1:9], float).reshape(4, 2) * [w, h]))
    return out


def iou(a: np.ndarray, b: np.ndarray) -> float:
    pa, pb = Polygon(a).buffer(0), Polygon(b).buffer(0)
    i = pa.intersection(pb).area
    return i / max(pa.union(pb).area, 1e-6)


def scene_of(name: str) -> str:
    return name.removeprefix("landneg_").split("__")[0]


def mine():
    from ultralytics import YOLO
    random.seed(SEED)
    CACHE.mkdir(parents=True, exist_ok=True)
    jobs = [("f1_landneg", sorted((MC / "images/train").glob("*.jpg")), MC / "labels/train"),
            ("b1_obb", sorted((LN / "images").glob("*.jpg")), LN / "labels")]
    crops, ys, kinds, scenes = [], [], [], []
    cnt = {}

    def add(img, poly, y, kind, sc):
        crops.append(crop(img, poly)); ys.append(y); kinds.append(kind); scenes.append(sc)
        cnt[kind] = cnt.get(kind, 0) + 1

    # labelled objects (one pass over the mc tiles, capped per class, random order)
    tiles = sorted((MC / "images/train").glob("*.jpg"))
    random.shuffle(tiles)
    t0 = time.time()
    for k, t in enumerate(tiles):
        img = cv2.imread(str(t))
        h, w = img.shape[:2]
        labs = read_labels(MC / "labels/train" / (t.stem + ".txt"), w, h)
        for c, poly in labs:
            if c == 0 and cnt.get("gt_ship", 0) < POS_CAP and random.random() < 0.6:
                add(img, poly, 1, "gt_ship", scene_of(t.stem))
            elif c in NEG_CAP and cnt.get(f"gt_neg{c}", 0) < NEG_CAP[c] and random.random() < 0.5:
                add(img, poly, 0, f"gt_neg{c}", scene_of(t.stem))
        ships = [p for c, p in labs if c == 0]
        for _ in range(1):  # random background patch
            L = float(np.exp(random.uniform(np.log(25), np.log(400))))
            Wd = L * random.uniform(0.15, 0.4)
            cx, cy, a = random.uniform(0, w), random.uniform(0, h), random.uniform(0, np.pi)
            u, v = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
            c0 = np.array([cx, cy])
            poly = np.array([c0 - u * L / 2 - v * Wd / 2, c0 + u * L / 2 - v * Wd / 2,
                             c0 + u * L / 2 + v * Wd / 2, c0 - u * L / 2 + v * Wd / 2])
            if all(iou(poly, s) < 0.05 for s in ships):
                add(img, poly, 0, "background", scene_of(t.stem))
        if k % 1000 == 0:
            print(f"labelled {k}/{len(tiles)} {time.time() - t0:.0f}s {cnt}", flush=True)

    # detector boxes (what the verifier will actually see at run time)
    for run, ims, labdir in jobs:
        m = YOLO(str(ROOT / f"runs/{run}/weights/best.pt"))
        t0 = time.time()
        for k in range(0, len(ims), 16):
            batch = ims[k:k + 16]
            for t, r in zip(batch, m.predict([str(x) for x in batch], conf=0.25, imgsz=1024, device="mps",
                                             verbose=False)):
                img = r.orig_img
                h, w = img.shape[:2]
                ships = [p for c, p in read_labels(labdir / (t.stem + ".txt"), w, h) if c == 0]
                if r.obb is None:
                    continue
                for poly in r.obb.xyxyxyxy.cpu().numpy():
                    best = max((iou(poly, s) for s in ships), default=0.0)
                    if best >= 0.5:
                        if random.random() < 0.3:
                            add(img, poly, 1, "det_ship", scene_of(t.stem))
                    elif best < 0.1:
                        add(img, poly, 0, f"det_fp_{run}", scene_of(t.stem))
            if k % 800 == 0:
                print(f"{run} {k}/{len(ims)} {time.time() - t0:.0f}s {cnt}", flush=True)
    np.savez_compressed(CACHE / "crops.npz", x=np.stack(crops), y=np.array(ys, np.int8),
                        kind=np.array(kinds), scene=np.array(scenes))
    (CACHE / "counts.json").write_text(json.dumps(cnt, indent=1))
    print("saved", cnt)


def augment(x: torch.Tensor) -> torch.Tensor:
    if random.random() < 0.5:
        x = torch.flip(x, (3,))
    if random.random() < 0.5:
        x = torch.flip(x, (2,))
    return x


def train(epochs: int = 8, bs: int = 256):
    torch.manual_seed(SEED); random.seed(SEED); np.random.seed(SEED)
    d = np.load(CACHE / "crops.npz")
    x, y, kind, scene = d["x"], d["y"].astype(np.float32), d["kind"], d["scene"]
    us = sorted(set(scene))
    rng = np.random.default_rng(SEED)
    hold = set(rng.choice(us, max(1, len(us) // 10), replace=False))
    hm = np.array([s in hold for s in scene])
    tr, ho = np.where(~hm)[0], np.where(hm)[0]
    print(f"train {len(tr)} crops / hold-out {len(ho)} (scenes {len(us) - len(hold)}/{len(hold)}), pos {y.mean():.2f}")
    dev = device()
    net = VerifierNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    steps = epochs * (len(tr) // bs)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    pw = torch.tensor((1 - y[tr].mean()) / y[tr].mean(), device=dev)
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    best, log = -1, []
    WEIGHTS.parent.mkdir(parents=True, exist_ok=True)
    for ep in range(epochs):
        net.train()
        rng.shuffle(tr)
        t0 = time.time()
        for i in range(0, len(tr) - bs + 1, bs):
            idx = np.sort(tr[i:i + bs])
            xb = augment(to_tensor(x[idx]).to(dev))
            xb = xb * (1 + 0.15 * (torch.rand(len(idx), 1, 1, 1, device=dev) - 0.5))
            loss = lossf(net(xb), torch.from_numpy(y[idx]).to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        net.eval()
        with torch.no_grad():
            p = np.concatenate([torch.sigmoid(net(to_tensor(x[ho[i:i + 512]]).to(dev))).cpu().numpy()
                                for i in range(0, len(ho), 512)])
        acc = float(((p >= 0.5) == (y[ho] == 1)).mean())
        per = {k: round(float(((p[kind[ho] == k] >= 0.5) == (y[ho][kind[ho] == k] == 1)).mean()), 3)
               for k in sorted(set(kind[ho]))}
        log.append({"epoch": ep + 1, "loss": round(float(loss.detach()), 4), "holdout_acc": round(acc, 4), "per_kind": per})
        print(log[-1], f"{time.time() - t0:.0f}s", flush=True)
        if acc > best:
            best = acc
            torch.save(net.state_dict(), WEIGHTS)
    (WEIGHTS.parent / "train_log.json").write_text(json.dumps(log, indent=1))
    print("best hold-out acc", best)


if __name__ == "__main__":
    {"mine": mine, "train": train}[sys.argv[1]]()
