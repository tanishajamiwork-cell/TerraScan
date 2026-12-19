"""Kaggle bundle + notebooks for the B2 models: ships vs look-alikes, trained on three sources (13 Dec 2026).

Why: the one-class models (B1, E0, F1) confused trucks, quay edges, crane arms and container stacks with ships on
images from other satellites (Pleiades Neo, Jakarta). B2 learns the look-alikes as their own classes and sees ships
and ports from several sensors:

  source              use                                                             classes written
  DOTA v1.0 (ours)    official-train tiles, multi-class (src/data/prepare_dota_mc.py)   0-5
  ShipRSImageNet      train split -> train, val split -> val, test split -> held out     0 ship, 1 dock->harbor
                      (xView/WorldView, HRSC, FGSC-23, Airbus; rotated boxes, level 0)
  xView (640 px chips, WorldView-3 0.3 m)   ONLY chips with no vessel of any kind, but   2, 3, 4, 6, 7
                      with trucks / containers / cranes: domain-matched "not a ship" examples (horizontal boxes)

Only class 0 is ever counted. Our DOTA val scenes still choose the threshold and the 108 DOTA test scenes are still
the held-out test; ShipRSImageNet's own test split is a second, out-of-domain held-out test (raw detections are
saved in the notebook and scored locally at the DOTA-val threshold).

Licences: DOTA and ShipRSImageNet academic use only; xView CC BY-NC-SA 4.0. All Kaggle datasets we upload are
PRIVATE; the public ones are only attached to our private notebooks.

  .venv/bin/python src/kaggle/make_b2.py --user <kaggle user> [--dry-run]
"""
from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "kaggle"
DATA_SLUG, CODE_SLUG = "ship-dota-mc", "ship-b2-code"
PUBLIC = ["pramod107/shiprsimagenet", "ollypowell/xview-yolo-dataset"]
NAMES = ["ship", "harbor", "large-vehicle", "small-vehicle", "storage-tank", "bridge", "container", "crane"]
RUNS = {  # run: (kernel, model yaml, start weights, epochs, max_hours)
    "b2s_mc": ("ship-training", "yolo26s-obb-mc.yaml", "b1_best.pt", 48, 11.0),
    "b2m_mc": ("ship-training-2", "yolo26m-obb-mc.yaml", "yolo26m.pt", 26, 11.0),
}
N_XVIEW = 4000


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": t.strip("\n").splitlines(True)}


PREP = r'''
!pip -q install ultralytics==8.4.226
import glob, json, os, platform, random, shutil, sys, time, zipfile
from collections import Counter, defaultdict
import numpy as np, yaml
T_START = time.time()
NAMES = %(names)s
BUNDLE = os.path.dirname(glob.glob("/kaggle/input/**/KAGGLE_B2_BUNDLE.txt", recursive=True)[0])
DATA = "/tmp/b2"
for s in ("train", "val", "val_srin"):
    os.makedirs(f"{DATA}/images/{s}", exist_ok=True); os.makedirs(f"{DATA}/labels/{s}", exist_ok=True)
stats = {}

# 1. our multi-class DOTA tiles
dm = sorted(os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/yolo/images/train", recursive=True)
            if "dota-mc" in p)
if not dm:
    zipfile.ZipFile(glob.glob("/kaggle/input/**/ship_dota_mc*.zip", recursive=True)[0]).extractall("/tmp/dmzip")
    dm = sorted(os.path.dirname(os.path.dirname(p)) for p in glob.glob("/tmp/dmzip/**/yolo/images/train", recursive=True))
DM = dm[0]
for s in ("train", "val"):
    for f in os.listdir(f"{DM}/images/{s}"):
        os.symlink(f"{DM}/images/{s}/{f}", f"{DATA}/images/{s}/{f}")
        shutil.copy(f"{DM}/labels/{s}/{f[:-4]}.txt", f"{DATA}/labels/{s}/{f[:-4]}.txt")
    stats[f"dota_{s}"] = len(os.listdir(f"{DATA}/images/{s}"))

# 2. ShipRSImageNet (rotated boxes, level 0)
SR_JSON = glob.glob("/kaggle/input/**/ShipRSImageNet_train_rotatedbox_level_0.json", recursive=True)[0]
SR_ROOT = SR_JSON.split("/COCO_Format")[0]
files = {}
for dp, _, fs in os.walk(SR_ROOT):
    for f in fs:
        if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif")):
            files.setdefault(f, os.path.join(dp, f))
def srin(split, out_split):
    d = json.load(open(SR_JSON.replace("_train_", f"_{split}_")))
    cats = {c["id"]: c["name"] for c in d["categories"]}
    print(split, "categories:", cats)
    anns = defaultdict(list)
    for a in d["annotations"]:
        anns[a["image_id"]].append(a)
    n_img, cls_n, raw = 0, Counter(), []
    for im in d["images"]:
        p = files.get(os.path.basename(im["file_name"]))
        if p is None:
            continue
        w, h = im["width"], im["height"]
        lines, gt = [], []
        for a in anns[im["id"]]:
            c = 1 if "dock" in cats[a["category_id"]].lower() else 0
            seg = a.get("segmentation")
            pts = None
            if isinstance(seg, list) and seg and len(seg[0]) >= 8:
                pts = np.array(seg[0][:8], float).reshape(4, 2)
            if pts is None:
                x, y, bw, bh = a["bbox"]
                pts = np.array([[x, y], [x + bw, y], [x + bw, y + bh], [x, y + bh]], float)
            gt.append([c] + pts.ravel().round(1).tolist())
            q = (pts / [w, h]).clip(0, 1)
            lines.append(f"{c} " + " ".join(f"{v:.6f}" for v in q.ravel()))
            cls_n[c] += 1
        name = "srin_" + os.path.splitext(os.path.basename(p))[0]
        if out_split is None:
            raw.append({"name": name, "path": p, "w": w, "h": h, "gt": gt})
            continue
        os.symlink(p, f"{DATA}/images/{out_split}/{name}{os.path.splitext(p)[1]}")
        open(f"{DATA}/labels/{out_split}/{name}.txt", "w").write("\n".join(lines) + ("\n" if lines else ""))
        n_img += 1
    stats[f"srin_{split}"] = {"images": n_img or len(raw), "objects": {NAMES[k]: v for k, v in cls_n.items()}}
    return raw
srin("train", "train")
srin("val", "val_srin")
SRIN_TEST = srin("test", None)   # held out: predicted after training only

# 3. xView chips WITHOUT any vessel, with trucks / containers / cranes
XY = glob.glob("/kaggle/input/**/xview_yolo.yaml", recursive=True)[0]
xn = yaml.safe_load(open(XY))["names"]
xn = xn if isinstance(xn, dict) else dict(enumerate(xn))
VESSEL = ("vessel", "boat", "tug", "barge", "ferry", "yacht", "container ship", "tanker", "fishing")
def xmap(n):
    n = n.lower()
    if any(v in n for v in VESSEL): return "V"
    if "container crane" in n or "tower crane" in n or "mobile crane" in n or "straddle" in n or "reach stacker" in n: return 7
    if "shipping container" in n: return 6
    if "storage tank" in n: return 4
    if n in ("passenger vehicle", "small car", "pickup truck"): return 3
    if any(k in n for k in ("truck", "trailer", "bus", "cement mixer", "haul", "railway", "cargo car", "flat car",
                             "tank car", "locomotive", "passenger car")): return 2
    return None
XMAP = {int(k): xmap(v) for k, v in xn.items()}
print("xView mapping:", {xn[k]: v for k, v in XMAP.items() if v is not None})
xroot = os.path.dirname(os.path.dirname(XY))
cands = []
for t in glob.glob(f"{xroot}/**/*.txt", recursive=True):
    if "YOLO_cfg" in t: continue
    rows = [l.split() for l in open(t) if l.strip()]
    if not rows: continue
    mapped = [XMAP.get(int(float(r[0]))) for r in rows]
    if "V" in mapped: continue
    cnt = Counter(m for m in mapped if m is not None)
    score = 3 * cnt[6] + 3 * cnt[7] + cnt[2] + 0.2 * cnt[3] + cnt[4]
    if cnt[6] + cnt[7] + cnt[2] == 0: continue
    img = t[:-4] + ".jpg"
    if os.path.exists(img):
        cands.append((score, t, img, rows, mapped))
cands.sort(key=lambda c: -c[0])
per_src, chosen = Counter(), []
for c in cands:
    src = os.path.basename(c[1]).rsplit("_", 2)[0]
    if per_src[src] >= 8: continue
    per_src[src] += 1; chosen.append(c)
    if len(chosen) >= %(n_xview)d: break
xcls = Counter()
for score, t, img, rows, mapped in chosen:
    lines = []
    for r, m in zip(rows, mapped):
        if m is None: continue
        cx, cy, bw, bh = map(float, r[1:5])
        x1, y1, x2, y2 = max(cx - bw / 2, 0), max(cy - bh / 2, 0), min(cx + bw / 2, 1), min(cy + bh / 2, 1)
        lines.append(f"{m} {x1:.6f} {y1:.6f} {x2:.6f} {y1:.6f} {x2:.6f} {y2:.6f} {x1:.6f} {y2:.6f}")
        xcls[m] += 1
    name = "xv_" + os.path.basename(img)[:-4]
    os.symlink(img, f"{DATA}/images/train/{name}.jpg")
    open(f"{DATA}/labels/train/{name}.txt", "w").write("\n".join(lines) + "\n")
stats["xview_train_chips"] = {"chips": len(chosen), "candidates": len(cands), "objects": {NAMES[k]: v for k, v in xcls.items()}}
yaml.safe_dump({"path": DATA, "train": "images/train", "val": ["images/val", "images/val_srin"],
                "names": dict(enumerate(NAMES))}, open(f"{DATA}/data.yaml", "w"))
stats["train_images_total"] = len(os.listdir(f"{DATA}/images/train"))
stats["prep_minutes"] = round((time.time() - T_START) / 60, 1)
print(json.dumps(stats, indent=1))
'''

TRAIN = r'''
import torch
if not DRY_RUN:
    assert torch.cuda.is_available()
    sys.path.insert(0, f"{BUNDLE}/src")
    from models.mrc import register
    register()
    import ultralytics
    from ultralytics import YOLO
    cfg = yaml.safe_load(open(f"{BUNDLE}/configs/train/base_obb.yaml"))
    cfg.update(data=f"{DATA}/data.yaml", epochs=EPOCHS)
    model = YOLO(f"{BUNDLE}/configs/models/{MODEL_YAML}").load(f"{BUNDLE}/weights/{WEIGHTS}")
    T0, guard = time.time(), {"stopped_by_time_guard": False, "epochs_completed": 0}
    def time_guard(trainer):
        guard["epochs_completed"] = trainer.epoch + 1
        mean_epoch = (time.time() - T0) / guard["epochs_completed"]
        if (time.time() - T_START) + 1.5 * mean_epoch + 900 > MAX_HOURS * 3600 and not trainer.stop:
            trainer.stop = True
            guard["stopped_by_time_guard"] = True
            print("Time guard: stopping after epoch", guard["epochs_completed"])
    model.add_callback("on_train_epoch_end", time_guard)
    model.train(**cfg, device=0, project="/kaggle/working/runs", name=RUN_NAME, exist_ok=True, plots=True)
'''

AFTER = r'''
if not DRY_RUN:
    run_dir = f"/kaggle/working/runs/{RUN_NAME}"
    best = YOLO(f"{run_dir}/weights/best.pt")
    m = best.val(data=f"{DATA}/data.yaml", split="val", imgsz=1024, batch=8, device=0, max_det=1000,
                 project="/kaggle/working/runs", name=f"{RUN_NAME}_bestval", exist_ok=True)
    info = {"run": RUN_NAME, "model_yaml": MODEL_YAML, "pretrained": WEIGHTS, "classes": NAMES,
            "val_best": {k: float(v) for k, v in m.results_dict.items()},
            "val_best_per_class_map50_95": {best.names[i]: float(v) for i, v in enumerate(m.box.maps)},
            "train_hours": round((time.time() - T0) / 3600, 3), "epochs_completed": guard["epochs_completed"],
            "stopped_by_time_guard": guard["stopped_by_time_guard"], "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__, "ultralytics": ultralytics.__version__, "python": platform.python_version(),
            "config": cfg, "data_stats": stats}
    json.dump(info, open(f"{run_dir}/run_info.json", "w"), indent=2)
    # held-out ShipRSImageNet test: raw detections at the conf floor (scored locally at the DOTA-val threshold)
    out = []
    for r in SRIN_TEST:
        p = best.predict(r["path"], imgsz=1024, conf=0.05, max_det=1000, agnostic_nms=True, device=0, verbose=False)[0]
        det = []
        if p.obb is not None and len(p.obb):
            for c, s, q in zip(p.obb.cls.tolist(), p.obb.conf.tolist(), p.obb.xyxyxyxy.cpu().numpy().reshape(-1, 8)):
                det.append([int(c), round(float(s), 4)] + q.round(1).tolist())
        out.append({**{k: r[k] for k in ("name", "w", "h", "gt")}, "det": det})
    json.dump(out, open(f"{run_dir}/srin_test_raw.json", "w"))
    print(json.dumps(info["val_best"], indent=1), info["val_best_per_class_map50_95"], info["train_hours"], "h")
    shutil.make_archive(f"/kaggle/working/{RUN_NAME}", "zip", "/kaggle/working/runs")
    shutil.rmtree("/kaggle/working/runs")
else:
    json.dump(stats, open("/kaggle/working/dry_run_stats.json", "w"), indent=1)
print(os.listdir("/kaggle/working"))
'''


def notebook(run: str, dry: bool) -> dict:
    _, yaml_, w, ep, mh = RUNS[run]
    head = (f'RUN_NAME = "{run}"\nMODEL_YAML = "{yaml_}"\nWEIGHTS = "{w}"\nEPOCHS = {ep}\nMAX_HOURS = {mh}\n'
            f'DRY_RUN = {dry}\n')
    return {"cells": [md(f"# Ship detection B2 ({run}): ships vs look-alikes, DOTA + ShipRSImageNet + xView"),
                      code(head + PREP % {"names": NAMES, "n_xview": N_XVIEW}), code(TRAIN), code(AFTER)],
            "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                         "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--dry-run", action="store_true", help="CPU notebook that only builds the data and prints stats")
    ap.add_argument("--skip-data", action="store_true")
    a = ap.parse_args()
    if not a.skip_data:
        du = OUT / "dota_mc_upload"
        if du.exists():
            shutil.rmtree(du)
        du.mkdir(parents=True)
        src = ROOT / "data/processed/ship_dota_mc/yolo"
        with zipfile.ZipFile(du / "ship_dota_mc.zip", "w", zipfile.ZIP_STORED) as z:
            for f in sorted(src.rglob("*")):
                if f.is_file() and not f.name.endswith(".cache"):
                    z.write(f, "yolo/" + str(f.relative_to(src)))
        (du / "dataset-metadata.json").write_text(json.dumps({
            "title": DATA_SLUG, "id": f"{a.user}/{DATA_SLUG}", "licenses": [{"name": "other"}],
            "description": "DOTA v1.0 multi-class tiles (ship + look-alikes) for a university project. "
                           "Academic use only. PRIVATE."}, indent=1))
    cd = OUT / "b2_code"
    if cd.exists():
        shutil.rmtree(cd)
    for d in ("src/models", "configs/train", "configs/models", "weights"):
        (cd / d).mkdir(parents=True)
    (cd / "KAGGLE_B2_BUNDLE.txt").write_text("B2 bundle: configs, MRC module, start weights.\n")
    (cd / "src/models/__init__.py").write_text("")
    shutil.copy2(ROOT / "src/models/mrc.py", cd / "src/models/mrc.py")
    shutil.copy2(ROOT / "configs/train/base_obb.yaml", cd / "configs/train/base_obb.yaml")
    for _, y, w, _, _ in RUNS.values():
        shutil.copy2(ROOT / "configs/models" / y, cd / "configs/models" / y)
    shutil.copy2(ROOT / "runs/b1_obb/weights/best.pt", cd / "weights/b1_best.pt")
    shutil.copy2(ROOT / "weights/pretrained/yolo26m.pt", cd / "weights/yolo26m.pt")
    (cd / "dataset-metadata.json").write_text(json.dumps({
        "title": CODE_SLUG, "id": f"{a.user}/{CODE_SLUG}", "licenses": [{"name": "other"}],
        "description": "B2 training bundle for the ship detection project (AGPL-3.0 Ultralytics weights). Private."},
        indent=1))
    for run, (kernel, *_r) in RUNS.items():
        tag = "dry" if a.dry_run else run
        pd = OUT / "push" / f"{tag}__{kernel}"
        pd.mkdir(parents=True, exist_ok=True)
        (pd / f"{kernel}.ipynb").write_text(json.dumps(notebook(run, a.dry_run), indent=1))
        (pd / "kernel-metadata.json").write_text(json.dumps({
            "id": f"{a.user}/{kernel}", "title": kernel.replace("-", " "), "code_file": f"{kernel}.ipynb",
            "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": not a.dry_run,
            "enable_tpu": False, "enable_internet": True, "keywords": [],
            "dataset_sources": [f"{a.user}/{DATA_SLUG}", f"{a.user}/{CODE_SLUG}", *PUBLIC], "kernel_sources": [],
            "competition_sources": [], "model_sources": [],
            **({} if a.dry_run else {"machine_shape": "NvidiaTeslaT4"})}, indent=1))
        if a.dry_run:
            break
    print("bundle written")


if __name__ == "__main__":
    main()
