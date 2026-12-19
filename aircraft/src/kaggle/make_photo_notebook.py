"""Kaggle notebook that fine-tunes the camera-photo detector (COCO YOLO26x) on Open Images *train* airplane photos.

  .venv/bin/python src/kaggle/make_photo_notebook.py      -> kaggle/push/photo_ft_x/{photo-finetune.ipynb, kernel-metadata.json}

What the notebook does (attached dataset: kaggle/photo_ft, made by src/data/prepare_openimages_train.py):
1. downloads the listed Open Images train and validation photos from Open Images' public storage (CC BY 2.0);
2. drops every train photo within Hamming distance 6 (pHash) of any held-out val/test photo;
3. writes YOLO labels with the COCO class id of `airplane` (4) and all 80 COCO names, so the pretrained airplane
   classifier is kept rather than re-initialised (the website only reads class 4);
4. lists photos with >= 3 aircraft 3 times (crowded weighting, fixed in advance);
5. fine-tunes yolo26x.pt at 640 px (the deployed input size) under a fixed wall-clock budget; the checkpoint with the
   best fitness on the OI-validation photos (= our photo val set) is kept. Test photos are never used here.
Settings are fixed before training (one run, no tuning on val or test).
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = "photo_ft_x"
ULTRALYTICS_VERSION = "8.4.226"
HOURS = 3.5          # wall-clock training budget (Ultralytics `time`, which also schedules the LR to fit)
X_SHA256 = "9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92"


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)}


def notebook() -> dict:
    cells = [
        md(f"""
# Camera-photo detector: fine-tuning COCO YOLO26x on Open Images airplane photos
Run `{RUN}`. Attached dataset: the private photo bundle (labels only + yolo26x.pt). Internet must be on (photos are
downloaded from Open Images). Our photo test set (Open Images *test*) is never used here.
"""),
        code(f"""
!pip -q install ultralytics=={ULTRALYTICS_VERSION} imagehash
import glob, hashlib, json, os, platform, random, shutil, subprocess, time
from concurrent.futures import ThreadPoolExecutor
import imagehash, torch
from PIL import Image
RUN, HOURS = "{RUN}", {HOURS}
B = os.path.dirname(glob.glob("/kaggle/input/**/KAGGLE_PHOTO_BUNDLE.txt", recursive=True)[0])
W = glob.glob("/kaggle/input/**/yolo26x.pt", recursive=True)[0]
assert hashlib.sha256(open(W, "rb").read()).hexdigest() == "{X_SHA256}", "not the evaluated yolo26x.pt"
assert torch.cuda.is_available()
print(B, W, torch.cuda.get_device_name(0))
"""),
        code("""
D = "/tmp/photo"
tr = json.load(open(f"{B}/photo_train.json")); va = json.load(open(f"{B}/photo_val.json"))
def fetch(job):
    iid, oi, dst = job
    if os.path.exists(dst) and os.path.getsize(dst) > 0:
        return True
    r = subprocess.run(["curl", "-sSf", "--retry", "3", "--max-time", "60", "-o", dst,
                        f"https://open-images-dataset.s3.amazonaws.com/{oi}/{iid}.jpg"], capture_output=True)
    return r.returncode == 0
for s in ("train", "val"):
    os.makedirs(f"{D}/images/{s}", exist_ok=True); os.makedirs(f"{D}/labels/{s}", exist_ok=True)
jobs = [(it["id"], "train", f"{D}/images/train/{it['id']}.jpg") for it in tr["items"]] + \\
       [(it["id"], "validation", f"{D}/images/val/{it['id']}.jpg") for it in va]
t = time.time()
with ThreadPoolExecutor(32) as ex:
    ok = list(ex.map(fetch, jobs))
print(sum(ok), "/", len(jobs), "downloaded in", round(time.time() - t), "s")
"""),
        code("""
# near-duplicate check against every held-out (val + test) photo, as for DOTA in Phase 4
held = [imagehash.hex_to_hash(h) for h in json.load(open(f"{B}/heldout_phash.json"))["hashes"]]
def ph(p):
    try:
        with Image.open(p) as im:
            im.verify()
        with Image.open(p) as im:
            return imagehash.phash(im.convert("L"))
    except Exception:
        return None
train_items, report = [], {"missing_or_corrupt": 0, "near_duplicate_of_heldout": 0}
paths = [f"{D}/images/train/{it['id']}.jpg" for it in tr["items"]]
with ThreadPoolExecutor(8) as ex:
    hs = list(ex.map(lambda p: ph(p) if os.path.exists(p) else None, paths))
for it, h in zip(tr["items"], hs):
    if h is None:
        report["missing_or_corrupt"] += 1; continue
    if min(h - x for x in held) <= 6:
        report["near_duplicate_of_heldout"] += 1; os.remove(f"{D}/images/train/{it['id']}.jpg"); continue
    train_items.append(it)
val_items = [it for it in va if os.path.exists(f"{D}/images/val/{it['id']}.jpg")]
report.update(train_used=len(train_items), val_used=len(val_items), val_listed=len(va))
print(report)
"""),
        code("""
from ultralytics import YOLO
model = YOLO(W)
NAMES = model.names                      # the 80 COCO names; airplane = 4
assert NAMES[4] == "airplane"
def write_labels(items, s):
    for it in items:
        with open(f"{D}/labels/{s}/{it['id']}.txt", "w") as f:
            for x1, y1, x2, y2 in it["boxes_norm"]:
                f.write(f"4 {(x1 + x2) / 2:.6f} {(y1 + y2) / 2:.6f} {x2 - x1:.6f} {y2 - y1:.6f}\\n")
write_labels(train_items, "train"); write_labels(val_items, "val")
lines = []
for it in train_items:   # crowded weighting, fixed before training
    lines += [f"{D}/images/train/{it['id']}.jpg"] * (tr["crowded_repeat"] if len(it["boxes_norm"]) >= tr["crowded_min"] else 1)
random.Random(0).shuffle(lines)
open(f"{D}/train.txt", "w").write("\\n".join(lines) + "\\n")
with open(f"{D}/data.yaml", "w") as f:
    f.write(f"path: {D}\\ntrain: train.txt\\nval: images/val\\nnames:\\n" + "".join(f"  {k}: {v}\\n" for k, v in NAMES.items()))
report.update(train_list_entries=len(lines), crowded_photos=sum(len(i["boxes_norm"]) >= tr["crowded_min"] for i in train_items))
print(report)
"""),
        code("""
cfg = dict(data=f"{D}/data.yaml", imgsz=640, time=HOURS, epochs=100, patience=100, batch=8, optimizer="AdamW",
           lr0=0.0002, lrf=0.1, cos_lr=True, warmup_epochs=1, weight_decay=0.0005, seed=0, deterministic=True,
           workers=4, mosaic=1.0, close_mosaic=2, degrees=0.0, fliplr=0.5, scale=0.5, translate=0.1)
T0 = time.time()
model.train(**cfg, device=0, project="/kaggle/working/runs", name=RUN, exist_ok=True, plots=True)
best = YOLO(f"/kaggle/working/runs/{RUN}/weights/best.pt")
m = best.val(data=f"{D}/data.yaml", split="val", imgsz=640, batch=8, device=0, classes=[4],
             project="/kaggle/working/runs", name=f"{RUN}_bestval", exist_ok=True)
import ultralytics
info = {"run": RUN, "base": "yolo26x.pt (COCO, sha256 checked)", "data_report": report, "config": cfg,
        "val_best_airplane": {k: float(v) for k, v in m.results_dict.items()},
        "train_hours": round((time.time() - T0) / 3600, 3), "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "ultralytics": ultralytics.__version__, "python": platform.python_version()}
json.dump(info, open(f"/kaggle/working/runs/{RUN}/run_info.json", "w"), indent=2)
print(json.dumps(info, indent=1))
"""),
        code("""
shutil.make_archive(f"/kaggle/working/{RUN}", "zip", "/kaggle/working/runs")
shutil.rmtree("/kaggle/working/runs")
print(os.listdir("/kaggle/working"))
"""),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                          "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    d = ROOT / "kaggle/push" / RUN
    d.mkdir(parents=True, exist_ok=True)
    (d / "photo-finetune.ipynb").write_text(json.dumps(notebook(), indent=1))
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": "tanishajami/aircraft-photo-finetune", "title": "aircraft photo finetune", "code_file": "photo-finetune.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": True, "keywords": [], "dataset_sources": ["tanishajami/aircraft-photo-ft"],
        "kernel_sources": [], "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}, indent=1))
    print(d)


if __name__ == "__main__":
    main()
