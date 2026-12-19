"""Kaggle upload + notebook for ONE short fine-tune: F1 = B1 fine-tuned with extra land negatives (9 Dec 2026).

Only ~0.88 GPU-hours were left before the review, so this run starts from B1's best.pt (not from COCO), trains for at
most 12 epochs at a 5x lower learning rate, and stops early through the same time guard as the main runs.
  * ship-dota-obb      (existing private dataset): the unchanged B1 training tiles, val tiles
  * ship-land-neg      (new private dataset):      1000 empty land tiles from src/data/add_land_negatives.py
  * ship-ft-code       (new private dataset):      B1 best.pt, base_obb.yaml, MRC module
Validation (tile-level, inside the notebook) uses the unchanged val tiles; the threshold and every reported number
come from the same local scene-level evaluation as B1 (val first, test once).

  .venv/bin/python src/kaggle/make_finetune.py --user <kaggle user>
"""
from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "kaggle"
RUN = "f1_landneg"
KERNEL = "ship-training"
DATA_SLUG, NEG_SLUG, CODE_SLUG = "ship-dota-obb", "ship-land-neg", "ship-ft-code"
EPOCHS, MAX_HOURS = 12, 0.55
OVERRIDES = {"lr0": 0.0002, "warmup_epochs": 1, "close_mosaic": 3, "patience": 12}


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)}


def code(t):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": t.strip("\n").splitlines(True)}


def notebook() -> dict:
    cells = [
        md(f"""
# Ship detection: fine-tune B1 with extra land negatives (run `{RUN}`)
Starts from B1's best checkpoint; adds 1000 empty land tiles (quays, truck yards, tanks) to the unchanged training
tiles. The test split is never evaluated here.
"""),
        code(f"""
RUN_NAME = "{RUN}"
EPOCHS = {EPOCHS}
MAX_HOURS = {MAX_HOURS}
OVERRIDES = {json.dumps(OVERRIDES)}
!pip -q install ultralytics==8.4.226
import glob, json, os, platform, shutil, sys, time, zipfile
import torch, yaml
BUNDLE = os.path.dirname(glob.glob("/kaggle/input/**/KAGGLE_FT_BUNDLE.txt", recursive=True)[0])
yolo = sorted(os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/yolo/images/train", recursive=True))
if not yolo:
    zipfile.ZipFile(glob.glob("/kaggle/input/**/ship_dota_yolo*.zip", recursive=True)[0]).extractall("/tmp/shipzip")
    yolo = sorted(os.path.dirname(os.path.dirname(p)) for p in glob.glob("/tmp/shipzip/**/yolo/images/train", recursive=True))
neg = glob.glob("/kaggle/input/**/landneg/images", recursive=True)
if not neg:
    zipfile.ZipFile(glob.glob("/kaggle/input/**/ship_land_neg*.zip", recursive=True)[0]).extractall("/tmp/negzip")
    neg = glob.glob("/tmp/negzip/**/landneg/images", recursive=True)
NEG = os.path.dirname(neg[0])
DATA = "/tmp/ships"
shutil.copytree(yolo[0], DATA, ignore=shutil.ignore_patterns("*.cache"))
n0 = len(os.listdir(f"{{DATA}}/images/train"))
for f in os.listdir(f"{{NEG}}/images"):
    shutil.copy(f"{{NEG}}/images/{{f}}", f"{{DATA}}/images/train/{{f}}")
    open(f"{{DATA}}/labels/train/{{f[:-4]}}.txt", "w").close()
with open(f"{{DATA}}/data.yaml", "w") as f:
    f.write(f"path: {{DATA}}\\ntrain: images/train\\nval: images/val\\ntest: images/test\\nnames:\\n  0: ship\\n")
print("train tiles", n0, "->", len(os.listdir(f"{{DATA}}/images/train")), "| val", len(os.listdir(f"{{DATA}}/images/val")))
assert torch.cuda.is_available()
"""),
        code("""
sys.path.insert(0, f"{BUNDLE}/src")
from models.mrc import register
register()
import ultralytics
from ultralytics import YOLO
cfg = yaml.safe_load(open(f"{BUNDLE}/configs/train/base_obb.yaml"))
cfg.update(OVERRIDES, data=f"{DATA}/data.yaml", epochs=EPOCHS)
model = YOLO(f"{BUNDLE}/weights/b1_best.pt")
T0, guard = time.time(), {"stopped_by_time_guard": False, "epochs_completed": 0}
def time_guard(trainer):
    guard["epochs_completed"] = trainer.epoch + 1
    mean_epoch = (time.time() - T0) / guard["epochs_completed"]
    if (time.time() - T0) + 1.5 * mean_epoch > MAX_HOURS * 3600 and not trainer.stop:
        trainer.stop = True
        guard["stopped_by_time_guard"] = True
        print("Time guard: stopping after epoch", guard["epochs_completed"])
model.add_callback("on_train_epoch_end", time_guard)
model.train(**cfg, device=0, project="/kaggle/working/runs", name=RUN_NAME, exist_ok=True, plots=True)
"""),
        code("""
run_dir = f"/kaggle/working/runs/{RUN_NAME}"
best = YOLO(f"{run_dir}/weights/best.pt")
m = best.val(data=f"{DATA}/data.yaml", split="val", imgsz=cfg["imgsz"], batch=cfg["batch"], device=0,
             max_det=cfg["max_det"], project="/kaggle/working/runs", name=f"{RUN_NAME}_bestval", exist_ok=True)
info = {"run": RUN_NAME, "model_yaml": "yolo26s-obb.yaml", "pretrained": "b1_obb best.pt (fine-tune)",
        "val_best": {k: float(v) for k, v in m.results_dict.items()},
        "val_best_per_class_map50_95": {best.names[i]: float(v) for i, v in enumerate(m.box.maps)},
        "train_hours": round((time.time() - T0) / 3600, 3), "epochs_completed": guard["epochs_completed"],
        "stopped_by_time_guard": guard["stopped_by_time_guard"], "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "ultralytics": ultralytics.__version__, "python": platform.python_version(),
        "config": cfg, "extra_negative_tiles": len(os.listdir(f"{NEG}/images"))}
json.dump(info, open(f"{run_dir}/run_info.json", "w"), indent=2)
print(json.dumps(info["val_best"], indent=2), info["train_hours"], "h")
shutil.make_archive(f"/kaggle/working/{RUN_NAME}", "zip", "/kaggle/working/runs")
shutil.rmtree("/kaggle/working/runs")
print(os.listdir("/kaggle/working"))
"""),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                          "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    a = ap.parse_args()
    # 1. negatives dataset
    nd = OUT / "landneg_upload"
    if nd.exists():
        shutil.rmtree(nd)
    nd.mkdir(parents=True)
    src = ROOT / "data/processed/ship_land_neg"
    with zipfile.ZipFile(nd / "ship_land_neg.zip", "w", zipfile.ZIP_STORED) as z:
        for f in sorted(src.rglob("*")):
            if f.is_file():
                z.write(f, "landneg/" + str(f.relative_to(src)))
    (nd / "dataset-metadata.json").write_text(json.dumps({
        "title": NEG_SLUG, "id": f"{a.user}/{NEG_SLUG}", "licenses": [{"name": "other"}],
        "description": "Empty land tiles from DOTA v1.0 official train (academic use only). PRIVATE."}, indent=1))
    # 2. code bundle with B1's checkpoint
    cd = OUT / "ft_code"
    if cd.exists():
        shutil.rmtree(cd)
    (cd / "src/models").mkdir(parents=True)
    (cd / "configs/train").mkdir(parents=True)
    (cd / "weights").mkdir()
    (cd / "KAGGLE_FT_BUNDLE.txt").write_text("Fine-tune bundle: B1 best.pt, base config, MRC module.\n")
    (cd / "src/models/__init__.py").write_text("")
    shutil.copy2(ROOT / "src/models/mrc.py", cd / "src/models/mrc.py")
    shutil.copy2(ROOT / "configs/train/base_obb.yaml", cd / "configs/train/base_obb.yaml")
    shutil.copy2(ROOT / "runs/b1_obb/weights/best.pt", cd / "weights/b1_best.pt")
    (cd / "dataset-metadata.json").write_text(json.dumps({
        "title": CODE_SLUG, "id": f"{a.user}/{CODE_SLUG}", "licenses": [{"name": "other"}],
        "description": "Fine-tune bundle for the ship detection project (AGPL-3.0 Ultralytics weights). Private."}, indent=1))
    # 3. kernel
    pd = OUT / "push" / f"{RUN}__{KERNEL}"
    pd.mkdir(parents=True, exist_ok=True)
    (pd / f"{KERNEL}.ipynb").write_text(json.dumps(notebook(), indent=1))
    (pd / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{a.user}/{KERNEL}", "title": KERNEL.replace("-", " "), "code_file": f"{KERNEL}.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": True, "keywords": [],
        "dataset_sources": [f"{a.user}/{DATA_SLUG}", f"{a.user}/{NEG_SLUG}", f"{a.user}/{CODE_SLUG}"],
        "kernel_sources": [], "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}, indent=1))
    print("written:", nd, cd, pd, round((nd / "ship_land_neg.zip").stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
