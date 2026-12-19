# Edge-AI Parking-Lot Car Detection and Counting (Project 2)

A deep-learning system that finds and counts **cars in top-down images of car parks** (supermarkets, cinemas, malls), from satellite, aerial or high-altitude drone imagery. It runs on an Apple M4 MacBook Air (the "edge" device) and is served through a website.

This is Project 2 of the series. Project 1 (aircraft) is in `/Users/saitanisha/Desktop/aircraft detection`; its pipeline was copied here and adapted. Nothing of Project 2 is written into the aircraft folder.

**Status (8 Dec 2026): all 10 phases complete.**
- Five YOLO26 models trained on a Kaggle T4.
- Evaluated on 165 held-out DOTA scenes (once), on COWC, CARPK and PUCPR+, and at 0.3 m per pixel.
- Benchmarked in Core ML and ONNX on the M4.
- Served by the website (PyTorch or Core ML engine, one-click examples, model comparison, occupancy), with 33 passing tests.
- Reports: `docs/01_…` to `docs/10_…`, and the final report `docs/FINAL_REPORT.md` (also `.docx` and `.pdf`).

**Headline results** (details and sources in the final report):

| Model | DOTA test car F1 | Count MAE (165 scenes) | COWC MAE | CARPK MAE (drone ×0.4) | Core ML FP16 per tile |
|---|---|---|---|---|---|
| E0 YOLO26n OBB (website default; lowest val MAE) | 0.706 | 18.86 | 49.3 | 8.12 | 19.2 ms |
| M1 YOLO26m OBB (best on DOTA test) | 0.726 | 17.10 | 32.0 | 7.64 | 40.3 ms |
| B0 YOLO26s HBB (best on COWC) | 0.654 | 25.45 | 27.4 | 7.41 | 21.8 ms |

A visual audit finds that about 88% of DOTA test "false positives" are real cars that DOTA does not label (Phase 6 §4.1).

All numbers in this repository come from runs that were actually executed; the script that produced each number is named next to it.

## Design in one paragraph
- **Detector:** YOLO26 with two classes: *car* (DOTA `small-vehicle`) and *large vehicle* (buses, trucks, trailers).
- **Training:** a leak-free, scene-level split of DOTA v1.0, starting from COCO-pretrained weights.
- **Whole scenes:** overlapping 1024 px tiles are merged by Project 1's count-aware procedure, made class-agnostic so that each vehicle is counted once.
- **Evaluation:**
  - 165 held-out DOTA scenes (all, and the 27 dense car parks with 50 or more cars);
  - the external **COWC** testing scenes (21 Utah car parks, 4,084 cars, never trained on);
  - the external **CARPK** drone test car park (459 frames, 47,500 cars) and **PUCPR+** test images (25, 3,920 cars).
- **Edge:** Core ML (FP16 / 8-bit) and ONNX Runtime on the M4; no CUDA or TensorRT.

## Repository layout
```
configs/models/        2-class YOLO26 configs (s HBB/OBB, +P2, n, m, +MRC/GIAM)
configs/train/         shared training hyper-parameters (Project 1 recipe + max_det 1000)
src/data/              DOTA vehicle preparation (scene split, pHash, tiling) and statistics
src/kaggle/            Kaggle bundles + notebooks (make_bundle.py), IPv4 CLI wrapper
src/inference/tiled.py whole-scene tiled inference with class-agnostic count-aware merging
src/eval/              scene-level evaluation (DOTA val/test, COWC), tables, figures, significance
src/edge/              M4 Roofline, Core ML / ONNX export + benchmark
src/web/               FastAPI website (backend + single-page frontend)
tests/                 unit tests (pipeline logic) and end-to-end website tests (real models)
data/processed/car_dota/  scenes + tiles (DOTA licence: academic use only; private)
data/raw/cowc/         COWC testing scenes + LICENSE.txt / DISCLAIMER.txt / readme.txt
docs/                  phase reports 1-10 and the final report
```

## Setup (macOS, Apple Silicon)
```bash
/opt/homebrew/bin/python3.12 -m venv .venv
```
```bash
.venv/bin/pip install -r requirements.lock.txt
```

## Reproducing the pipeline
1. **Data.**
   - DOTA v1.0 is read in place from the Project 1 download (read-only).
   - The COWC testing scenes go in `data/raw/cowc/` (from https://gdo152.llnl.gov/cowc/download/cowc/datasets/testing_scenes/).
   - Then run:
   ```bash
   .venv/bin/python src/data/prepare_dota.py
   ```
   ```bash
   .venv/bin/python src/data/inspect_dataset.py
   ```
2. **Training (Kaggle T4).**
   - Build the bundles (`<user>` is the Kaggle username):
     ```bash
     .venv/bin/python src/kaggle/make_bundle.py --user <user>
     ```
   - Upload `kaggle/code_bundle` and `kaggle/data_upload` as **private** datasets, then push a run:
     ```bash
     .venv/bin/python src/kaggle/kaggle_ipv4.py kernels push -p kaggle/push/b1_obb__car-training
     ```
   - Download the output and unzip it into `runs/`.
3. **Evaluation.** Run val first: it chooses the threshold, and test and COWC refuse to run without it.
   ```bash
   .venv/bin/python src/eval/evaluate_scenes.py --run b1_obb --split val
   ```
   ```bash
   .venv/bin/python src/eval/evaluate_scenes.py --run b1_obb --split test
   ```
   ```bash
   .venv/bin/python src/eval/evaluate_scenes.py --run b1_obb --split cowc
   ```
   ```bash
   .venv/bin/python src/eval/evaluate_scenes.py --run b1_obb --split pucpr
   ```
   CARPK (×1, scale chosen on CARPK's train list only, then the test car park once at that scale):
   ```bash
   .venv/bin/python src/eval/carpk_scale.py --run b1_obb
   ```
   Tables, significance test and figures:
   ```bash
   .venv/bin/python src/eval/compare.py
   ```
   ```bash
   .venv/bin/python src/eval/significance.py
   ```
   ```bash
   .venv/bin/python src/eval/make_figures.py
   ```
   Error audit (the sample sheets are judged by eye; the labels are in `results/eval/<run>/error_audit_labels.json`), the 0.3 m experiment and flip TTA (val first; test only if TTA lowered the val MAE):
   ```bash
   .venv/bin/python src/eval/error_audit.py --run e0_n_obb
   ```
   ```bash
   .venv/bin/python src/eval/lowres.py --run e0_n_obb
   ```
   ```bash
   .venv/bin/python src/eval/evaluate_scenes.py --run b1_obb --split val --tta
   ```
   Or run the whole chain for one model:
   ```bash
   bash src/eval/eval_all.sh b1_obb
   ```
4. **Edge (M4).** Export, benchmark, then re-evaluate the exported files:
   ```bash
   .venv/bin/python src/edge/export_benchmark.py --run e0_n_obb
   ```
   ```bash
   bash src/edge/eval_exports.sh e0_n_obb
   ```
5. **Website.**
   ```bash
   .venv/bin/python -m uvicorn src.web.app:app --port 8010
   ```
   Then open http://127.0.0.1:8010.
   Demonstration examples through the website API (`results/demo/`):
   ```bash
   .venv/bin/python src/web/make_demo.py
   ```
6. **Tests.**
   ```bash
   .venv/bin/python -m pytest -q tests
   ```
7. **Report** (Word via python-docx; PDF via headless Chrome):
   ```bash
   .venv/bin/python src/docs/make_report_docx.py --no-pdf
   ```
   ```bash
   .venv/bin/python src/docs/make_report_pdf.py
   ```

## Licences
- **DOTA v1.0:** academic use only, commercial use prohibited. The processed copy is a private Kaggle dataset and is never published.
- **COWC:** distributed by LLNL with an AGPL-3.0 `LICENSE.txt` and a disclaimer (kept in `data/raw/cowc/`). The testing-scene imagery comes from the Utah AGRC. Used for evaluation only.
- **CARPK / PUCPR+:** academic research only, behind an EULA that the user completed. Kept in `data/raw/carpk/`, used for external testing only, never redistributed or uploaded.
- **Ultralytics YOLO:** AGPL-3.0.
