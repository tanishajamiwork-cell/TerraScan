"""Build the Kaggle upload bundle and the training notebook.

  python src/kaggle/make_bundle.py
produces
  kaggle/aircraft_dota_kaggle.zip   upload as a PRIVATE Kaggle dataset (DOTA licence: academic use only)
  kaggle/train_kaggle.ipynb         import into a Kaggle notebook (GPU + Internet on, dataset attached)

The bundle holds only what training needs: the tiled train/val/test YOLO-OBB data, the model and training configs,
the MRC/GIAM module and the COCO-pretrained YOLO26 weights. Full scenes stay on the Mac (counting evaluation is local).
The notebook never evaluates on the test split: model selection uses val only; test is evaluated once, locally, at
the end of the project for all models with the same protocol.
"""
from __future__ import annotations

import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "kaggle"
ULTRALYTICS_VERSION = "8.4.226"

RUNS = {
    # name: (model yaml, pretrained COCO checkpoint, purpose)
    "b0_hbb": ("yolo26s-hbb.yaml", "yolo26s.pt", "Baseline B0: horizontal boxes"),
    "b1_obb": ("yolo26s-obb.yaml", "yolo26s.pt", "Baseline B1: oriented boxes"),
    "p1_obb_giam": ("yolo26s-obb-giam.yaml", "yolo26s.pt", "Ablation: MRC/GIAM replaces C2PSA self-attention"),
    "p2_obb_p2": ("yolo26s-obb-p2.yaml", "yolo26s.pt", "Ablation: extra stride-4 (P2) level for small aircraft"),
    "p3_obb_p2_giam": ("yolo26s-obb-p2-giam.yaml", "yolo26s.pt", "Proposed candidate: P2 + MRC/GIAM"),
    "e0_n_obb": ("yolo26n-obb.yaml", "yolo26n.pt", "Edge reference: nano oriented model"),
}


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def notebook() -> dict:
    runs_txt = "\n".join(f'    "{k}": ("{m}", "{w}"),  # {d}' for k, (m, w, d) in RUNS.items())
    cells = [
        md(f"""
# Aircraft detection: training on Kaggle

One commit trains one model. **Edit `RUN_NAME` in the next cell, then Save Version → Save & Run All (Commit).**

Before running:
* Settings → Accelerator: **GPU T4 x2** or **GPU P100** (only one GPU is used, so every model trains identically)
* Settings → Internet: **On**
* Add Input → your private dataset made from `aircraft_dota_kaggle.zip`

Output: `/kaggle/working/<RUN_NAME>.zip` with `weights/best.pt`, `weights/last.pt`, `results.csv` (per-epoch train
and val losses and metrics), `args.yaml`, plots and `run_info.json`.
Recommended order: `b1_obb`, `b0_hbb`, `p2_obb_p2`, `p1_obb_giam`, `p3_obb_p2_giam`, `e0_n_obb`.
"""),
        code(f"""
RUN_NAME = "b1_obb"   # <-- change this for each commit

RUNS = {{
{runs_txt}
}}
MAX_HOURS = 11.0      # stop cleanly before Kaggle's 12 h session limit (recorded in run_info.json if it triggers)
assert RUN_NAME in RUNS, f"RUN_NAME must be one of {{list(RUNS)}}"
"""),
        code(f"""
!pip -q install ultralytics=={ULTRALYTICS_VERSION}
import glob, json, os, platform, shutil, sys, time, zipfile
import torch, yaml

# locate the attached bundle (Kaggle normally unpacks uploaded zips; handle the packed case too)
markers = glob.glob("/kaggle/input/**/KAGGLE_BUNDLE.txt", recursive=True)
if not markers:
    zips = glob.glob("/kaggle/input/**/aircraft_dota_kaggle*.zip", recursive=True)
    assert zips, "Dataset not attached: Add Input -> your private aircraft dataset"
    zipfile.ZipFile(zips[0]).extractall("/tmp/bundle")
    markers = glob.glob("/tmp/bundle/**/KAGGLE_BUNDLE.txt", recursive=True)
assert markers, "Code bundle not attached: Add Input -> your private aircraft code/bundle dataset"
BUNDLE = os.path.dirname(markers[0])
print("bundle:", BUNDLE)

# locate the tiled YOLO data in any attached dataset (full bundle: data/yolo; processed upload: aircraft_dota/yolo)
yolo_dirs = sorted(os.path.dirname(os.path.dirname(p)) for p in
                   glob.glob("/kaggle/input/**/yolo/images/train", recursive=True) + glob.glob("/tmp/bundle/**/yolo/images/train", recursive=True))
assert yolo_dirs, "Tiled data not found: attach the dataset that contains yolo/images/train"
print("tiles from:", yolo_dirs[0])

# copy tiles to a writable disk (Ultralytics writes label caches next to the labels); drop stale caches
DATA = "/tmp/aircraft"
if not os.path.exists(DATA):
    shutil.copytree(yolo_dirs[0], DATA, ignore=shutil.ignore_patterns("*.cache"))
with open(f"{{DATA}}/data.yaml", "w") as f:
    f.write(f"path: {{DATA}}\\ntrain: images/train\\nval: images/val\\ntest: images/test\\nnames:\\n  0: aircraft\\n")
for s in ("train", "val"):
    print(s, len(os.listdir(f"{{DATA}}/images/{{s}}")), "tiles")
assert torch.cuda.is_available(), "No GPU: Settings -> Accelerator -> GPU"
print(torch.__version__, torch.cuda.get_device_name(0), platform.python_version())
"""),
        code("""
sys.path.insert(0, f"{BUNDLE}/src")
from models.mrc import register
register()                      # makes GIAM available to the model YAMLs
import ultralytics
from ultralytics import YOLO

cfg = yaml.safe_load(open(f"{BUNDLE}/configs/train/base_obb.yaml"))
cfg["data"] = f"{DATA}/data.yaml"
model_yaml, weights = RUNS[RUN_NAME]
model = YOLO(f"{BUNDLE}/configs/models/{model_yaml}").load(f"{BUNDLE}/weights/pretrained/{weights}")

T0, guard = time.time(), {"stopped_by_time_guard": False, "epochs_completed": 0}
def time_guard(trainer):  # on_train_epoch_end fires once per training epoch, before that epoch's validation
    guard["epochs_completed"] = trainer.epoch + 1
    mean_epoch = (time.time() - T0) / guard["epochs_completed"]
    if (time.time() - T0) + 1.5 * mean_epoch > MAX_HOURS * 3600 and not trainer.stop:
        trainer.stop = True   # this epoch is still validated and saved, then training ends
        guard["stopped_by_time_guard"] = True
        print(f"Time guard: stopping after epoch {guard['epochs_completed']} to stay inside the Kaggle session limit")
model.add_callback("on_train_epoch_end", time_guard)

model.train(**cfg, device=0, project="/kaggle/working/runs", name=RUN_NAME, exist_ok=True, plots=True)
"""),
        code("""
# validation metrics of the selected (best) checkpoint. The test split is NOT evaluated here (done once, locally).
run_dir = f"/kaggle/working/runs/{RUN_NAME}"
best = YOLO(f"{run_dir}/weights/best.pt")
m = best.val(data=f"{DATA}/data.yaml", split="val", imgsz=cfg["imgsz"], batch=cfg["batch"], device=0,
             project="/kaggle/working/runs", name=f"{RUN_NAME}_bestval", exist_ok=True)
info = {
    "run": RUN_NAME, "model_yaml": model_yaml, "pretrained": weights,
    "val_best": {k: float(v) for k, v in m.results_dict.items()},
    "train_hours": round((time.time() - T0) / 3600, 3),
    "epochs_completed": guard["epochs_completed"], "stopped_by_time_guard": guard["stopped_by_time_guard"],
    "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "ultralytics": ultralytics.__version__,
    "python": platform.python_version(), "config": cfg,
}
json.dump(info, open(f"{run_dir}/run_info.json", "w"), indent=2)
print(json.dumps(info["val_best"], indent=2), info["train_hours"], "h")
"""),
        code("""
# package everything for download: Output tab -> <RUN_NAME>.zip
shutil.make_archive(f"/kaggle/working/{RUN_NAME}", "zip", "/kaggle/working/runs")
shutil.rmtree("/kaggle/working/runs")
print(os.listdir("/kaggle/working"), round(os.path.getsize(f"/kaggle/working/{RUN_NAME}.zip") / 1e6, 1), "MB")
"""),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                          "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / "train_kaggle.ipynb").write_text(json.dumps(notebook(), indent=1))
    files = {
        "KAGGLE_BUNDLE.txt": None,
        "configs/train/base_obb.yaml": ROOT / "configs/train/base_obb.yaml",
        "src/models/__init__.py": None,
        "src/models/mrc.py": ROOT / "src/models/mrc.py",
        "weights/pretrained/yolo26s.pt": ROOT / "weights/pretrained/yolo26s.pt",
        "weights/pretrained/yolo26n.pt": ROOT / "weights/pretrained/yolo26n.pt",
    }
    for m, _, _ in RUNS.values():
        files[f"configs/models/{m}"] = ROOT / "configs/models" / m
    data = ROOT / "data/processed/aircraft_dota/yolo"
    zpath = OUT / "aircraft_dota_kaggle.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:  # JPEGs do not compress; store = fast
        z.writestr("KAGGLE_BUNDLE.txt", "Aircraft detection training bundle (DOTA v1.0 'plane'; academic use only). "
                                        "Keep this Kaggle dataset PRIVATE.\n")
        z.writestr("src/models/__init__.py", "")
        for arc, src in files.items():
            if src is not None:
                z.write(src, arc)
        for f in sorted(data.rglob("*")):
            if f.is_file() and not f.name.endswith(".cache"):
                z.write(f, "data/yolo/" + str(f.relative_to(data)))
    print(zpath, round(zpath.stat().st_size / 1e6, 1), "MB")

    # code-only bundle (configs + MRC module + COCO weights, no data) for use with an already-uploaded tile dataset
    cdir = OUT / "code_bundle"
    if cdir.exists():
        shutil.rmtree(cdir)
    (cdir / "src/models").mkdir(parents=True)
    (cdir / "KAGGLE_BUNDLE.txt").write_text("Aircraft detection code bundle: configs, MRC/GIAM module, COCO weights.\n")
    (cdir / "src/models/__init__.py").write_text("")
    for arc, src in files.items():
        if src is not None:
            (cdir / arc).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, cdir / arc)
    print(cdir, "code-only bundle written")


if __name__ == "__main__":
    main()
