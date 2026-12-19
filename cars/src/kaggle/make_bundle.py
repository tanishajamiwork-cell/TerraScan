"""Build the Kaggle upload folders and one training notebook per run (car / vehicle project).

  python src/kaggle/make_bundle.py
produces
  kaggle/data_upload/            car_dota_yolo.zip (tiled train/val/test YOLO-OBB data) + dataset-metadata.json
                                 -> PRIVATE Kaggle dataset <user>/car-dota-obb (DOTA licence: academic use only)
  kaggle/code_bundle/            configs, MRC/GIAM module, COCO-pretrained YOLO26 n/s/m weights + dataset-metadata.json
                                 -> PRIVATE Kaggle dataset <user>/car-train-code
  kaggle/push/<run>/             notebook + kernel-metadata.json, pushed with
                                 python src/kaggle/kaggle_ipv4.py kernels push -p kaggle/push/<run>
  kaggle/train_kaggle.ipynb      the same notebook for manual import

The notebook never evaluates on the test split: model selection uses val only; the test scenes are evaluated once,
locally on the Mac, for all models with the same protocol.
"""
from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "kaggle"
ULTRALYTICS_VERSION = "8.4.226"
DATA_SLUG, CODE_SLUG = "car-dota-obb", "car-train-code"
KERNELS = ("car-training", "car-training-2")  # two private notebooks so two runs can train at the same time

RUNS = {
    # name: (model yaml, pretrained COCO checkpoint, purpose)
    "b1_obb": ("yolo26s-obb.yaml", "yolo26s.pt", "Baseline B1: YOLO26s, oriented boxes"),
    "b0_hbb": ("yolo26s-hbb.yaml", "yolo26s.pt", "Baseline B0: YOLO26s, horizontal boxes"),
    "p2_obb_p2": ("yolo26s-obb-p2.yaml", "yolo26s.pt", "Small-object level: extra stride-4 (P2) head"),
    "e0_n_obb": ("yolo26n-obb.yaml", "yolo26n.pt", "Edge model: YOLO26n, oriented boxes"),
    "m1_m_obb": ("yolo26m-obb.yaml", "yolo26m.pt", "Capacity: YOLO26m, oriented boxes (only if quota allows)"),
    "p1_obb_giam": ("yolo26s-obb-giam.yaml", "yolo26s.pt", "Reference-paper module: MRC/GIAM replaces C2PSA (optional)"),
}


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.strip("\n").splitlines(True)}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": text.strip("\n").splitlines(True)}


def notebook(run_name: str) -> dict:
    runs_txt = "\n".join(f'    "{k}": ("{m}", "{w}"),  # {d}' for k, (m, w, d) in RUNS.items())
    cells = [
        md(f"""
# Car (vehicle) detection for parking-lot counting: training on Kaggle

One commit trains one model (`RUN_NAME`). Inputs: private datasets `{DATA_SLUG}` (DOTA v1.0 vehicle tiles; academic
use only) and `{CODE_SLUG}` (configs, MRC/GIAM module, COCO-pretrained YOLO26 weights). GPU T4, Internet on.

Output: `/kaggle/working/<RUN_NAME>.zip` with `weights/best.pt`, `weights/last.pt`, `results.csv` (per-epoch train
and val losses and metrics), `args.yaml`, plots and `run_info.json`. The test split is never evaluated here.
"""),
        code(f"""
RUN_NAME = "{run_name}"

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

markers = glob.glob("/kaggle/input/**/KAGGLE_BUNDLE.txt", recursive=True)
assert markers, "Code bundle not attached: add the private {CODE_SLUG} dataset"
BUNDLE = os.path.dirname(markers[0])
print("bundle:", BUNDLE)

# tiled YOLO data: Kaggle normally unpacks the uploaded zip; handle the packed case too
yolo_dirs = sorted(os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/yolo/images/train", recursive=True))
if not yolo_dirs:
    zips = glob.glob("/kaggle/input/**/car_dota_yolo*.zip", recursive=True)
    assert zips, "Tiled data not found: add the private {DATA_SLUG} dataset"
    zipfile.ZipFile(zips[0]).extractall("/tmp/carzip")
    yolo_dirs = sorted(os.path.dirname(os.path.dirname(p)) for p in glob.glob("/tmp/carzip/**/yolo/images/train", recursive=True))
print("tiles from:", yolo_dirs[0])

# copy tiles to a writable disk (Ultralytics writes label caches next to the labels); drop stale caches
DATA = "/tmp/cars"
if not os.path.exists(DATA):
    shutil.copytree(yolo_dirs[0], DATA, ignore=shutil.ignore_patterns("*.cache"))
with open(f"{{DATA}}/data.yaml", "w") as f:
    f.write(f"path: {{DATA}}\\ntrain: images/train\\nval: images/val\\ntest: images/test\\nnames:\\n  0: car\\n  1: large_vehicle\\n")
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
             max_det=cfg.get("max_det", 300), project="/kaggle/working/runs", name=f"{RUN_NAME}_bestval", exist_ok=True)
info = {
    "run": RUN_NAME, "model_yaml": model_yaml, "pretrained": weights,
    "val_best": {k: float(v) for k, v in m.results_dict.items()},
    "val_best_per_class_map50_95": {best.names[i]: float(v) for i, v in enumerate(m.box.maps)},
    "train_hours": round((time.time() - T0) / 3600, 3),
    "epochs_completed": guard["epochs_completed"], "stopped_by_time_guard": guard["stopped_by_time_guard"],
    "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "ultralytics": ultralytics.__version__,
    "python": platform.python_version(), "config": cfg,
}
json.dump(info, open(f"{run_dir}/run_info.json", "w"), indent=2)
print(json.dumps(info["val_best"], indent=2), info["train_hours"], "h")
"""),
        code("""
# package everything for download
shutil.make_archive(f"/kaggle/working/{RUN_NAME}", "zip", "/kaggle/working/runs")
shutil.rmtree("/kaggle/working/runs")
print(os.listdir("/kaggle/working"), round(os.path.getsize(f"/kaggle/working/{RUN_NAME}.zip") / 1e6, 1), "MB")
"""),
    ]
    return {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                          "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True, help="Kaggle username (read from ~/.kaggle/kaggle.json by the caller)")
    ap.add_argument("--skip-data", action="store_true", help="do not rebuild the (large) data zip")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    (OUT / "train_kaggle.ipynb").write_text(json.dumps(notebook("b1_obb"), indent=1))

    # 1. data upload folder
    dup = OUT / "data_upload"
    dup.mkdir(exist_ok=True)
    (dup / "dataset-metadata.json").write_text(json.dumps({
        "title": DATA_SLUG, "id": f"{a.user}/{DATA_SLUG}", "licenses": [{"name": "other"}],
        "description": "DOTA v1.0 small-vehicle / large-vehicle tiles (1024 px, YOLO-OBB) for a university project. "
                       "DOTA licence: academic use only, commercial use prohibited. PRIVATE: do not share."}, indent=1))
    data = ROOT / "data/processed/car_dota/yolo"
    zpath = dup / "car_dota_yolo.zip"
    if not a.skip_data:
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_STORED) as z:  # JPEGs do not compress
            for f in sorted(data.rglob("*")):
                if f.is_file() and not f.name.endswith(".cache"):
                    z.write(f, "yolo/" + str(f.relative_to(data)))
    print(zpath, round(zpath.stat().st_size / 1e6, 1), "MB")

    # 2. code bundle
    files = {
        "configs/train/base_obb.yaml": ROOT / "configs/train/base_obb.yaml",
        "src/models/mrc.py": ROOT / "src/models/mrc.py",
        **{f"weights/pretrained/{w}": ROOT / "weights/pretrained" / w for w in ("yolo26n.pt", "yolo26s.pt", "yolo26m.pt")},
        **{f"configs/models/{m}": ROOT / "configs/models" / m for m, _, _ in RUNS.values()},
    }
    cdir = OUT / "code_bundle"
    if cdir.exists():
        shutil.rmtree(cdir)
    (cdir / "src/models").mkdir(parents=True)
    (cdir / "KAGGLE_BUNDLE.txt").write_text("Car detection code bundle: configs, MRC/GIAM module, COCO-pretrained YOLO26 weights.\n")
    (cdir / "src/models/__init__.py").write_text("")
    for arc, src in files.items():
        (cdir / arc).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, cdir / arc)
    (cdir / "dataset-metadata.json").write_text(json.dumps({
        "title": CODE_SLUG, "id": f"{a.user}/{CODE_SLUG}", "licenses": [{"name": "other"}],
        "description": "Training code bundle for the car detection project: model configs, MRC/GIAM module, "
                       "COCO-pretrained YOLO26 weights (AGPL-3.0). Private."}, indent=1))
    print(cdir, "code bundle written")

    # 3. one push folder per run (kernel chosen when pushing: --kernel 0/1)
    for i, run in enumerate(RUNS):
        for k, slug in enumerate(KERNELS):
            pdir = OUT / "push" / f"{run}__{slug}"
            pdir.mkdir(parents=True, exist_ok=True)
            (pdir / f"{slug}.ipynb").write_text(json.dumps(notebook(run), indent=1))
            (pdir / "kernel-metadata.json").write_text(json.dumps({
                "id": f"{a.user}/{slug}", "title": slug.replace("-", " "), "code_file": f"{slug}.ipynb",
                "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True,
                "enable_tpu": False, "enable_internet": True, "keywords": [],
                "dataset_sources": [f"{a.user}/{DATA_SLUG}", f"{a.user}/{CODE_SLUG}"], "kernel_sources": [],
                "competition_sources": [], "model_sources": [], "machine_shape": "NvidiaTeslaT4"}, indent=1))
    print("push folders:", len(list((OUT / "push").iterdir())))


if __name__ == "__main__":
    main()
