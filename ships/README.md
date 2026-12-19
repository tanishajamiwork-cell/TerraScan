# Edge-AI Ship Detection and Counting in Satellite Images (Project 3)

A deep-learning system that finds and counts **ships and boats in top-down satellite and aerial images** of ports, harbours, anchorages and coastlines. It runs on an Apple M4 MacBook Air (the "edge" device) and is served through a website. With the image resolution (metres per pixel), each ship gets a length in metres. That splits ships into **large ships (50 m or longer)** and **medium boats/ships**, and leaves **mini boats (under 12 m by default)** out of the count.

This is Project 3 of the series. Projects 1 (aircraft) and 2 (cars) are in `Desktop/aircraft detection` and `Desktop/car detection`; their pipeline was copied here and adapted. Nothing of Project 3 is written into those folders.

**Status (13 Dec 2026)**
- Three YOLO26 models are trained on a Kaggle T4 (B1, E0, F1).
- They are evaluated once on 108 held-out DOTA test scenes (8,960 ships), benchmarked in Core ML and ONNX on the M4, and served by the website, which also has a **ports map** (`/map`): 60 ports and harbours shown as 🚢 markers on satellite imagery; click one to fly there, drag a rectangle, and the ships inside are counted with their lengths measured automatically. 38 tests pass.
- Two further multi-class models (B2s, B2m) were set up and started on Kaggle as follow-on work. Their results were not available at submission, so all reported numbers are for B1, E0 and F1.
- Reports: `docs/01_…` to `docs/10_…`, plus the final report `docs/FINAL_REPORT.md` (also `.docx` and `.pdf`).

**Headline results** on the 108 held-out DOTA test scenes, with the website's settings (half-size pass for long ships on). Sources: `results/tables/`.

| Model | Ship F1 @0.5 | Count MAE (ships/scene) | Busy harbours (≥50 ships) within ±10% | Ships ≥ 12 m only: count MAE | Large ships ≥ 50 m: total error | Core ML FP16 per 1024 px tile |
|---|---|---|---|---|---|---|
| **B1** YOLO26s OBB (main model) | **0.934** | 6.75 | 72% | **3.58** | +4.1% | 23.9 ms |
| E0 YOLO26n OBB (edge model) | 0.924 | 8.31 | 72% | 4.38 | −0.4% | **21.1 ms** |
| F1 = B1 fine-tuned with land negatives (website default: lowest val MAE) | 0.933 | **6.63** | 76% | 4.05 | 0.0% | (same network as B1) |

- **B1 vs E0:** B1 is significantly better on both count MAE and F1 (paired bootstrap, 95% intervals exclude 0).
- **F1 vs B1:** the two cannot be told apart on the test set.
- **Mislabelled "false positives":** many "false positives" in the worst test scenes are real boats that DOTA does not label (`results/figures/gallery_b1_obb`).
- **Known weakness:** on images from other satellites (a Pléiades Neo image of Jakarta harbour), all 8 ships were found. But trucks, a quay edge and crane arms were also counted (Final report §21). The B2 models are being trained to address this.

All numbers in this repository come from runs that were actually executed; the script that produced each number is named next to it.

## Design in one paragraph
- **Detector.** YOLO26 with oriented boxes, one class, `ship` (every DOTA vessel), trained from COCO-pretrained weights on a leak-free, scene-level split of DOTA v1.0:
  - test = the official DOTA val scenes that contain ships;
  - val = 15% of the official-train ship scenes;
  - harbours and truck yards without ships serve as hard negatives.
- **Whole scenes.**
  - Overlapping 1024 px tiles are merged by the count-aware procedure of Projects 1–2: polygon NMS plus border fallback.
  - A **half-size second pass** catches ships longer than the 256 px tile overlap (tankers, warships). Without it they are split in two or missed.
- **Threshold.** One threshold per model, chosen once on the validation scenes (max F1). The test scenes are evaluated once.
- **Sizes.** Length (m) = long side of the box × GSD.
  - ≥ 50 m = large ship;
  - < 12 m = mini boat, not counted when a GSD is given.
- **Edge.** Core ML (FP32 / FP16 / 8-bit weights) and ONNX Runtime (FP32 / INT8) on the M4; no CUDA or TensorRT.

## Repository layout
```
configs/models/        YOLO26 configs (1 class: n/s/m OBB; 8 classes for B2: *-obb-mc.yaml)
configs/train/         shared training hyper-parameters (Projects 1-2 recipe, max_det 1000, close_mosaic 5)
src/data/              DOTA ship preparation (scene split, pHash, tiling), land negatives (F1), multi-class tiles (B2)
src/kaggle/            Kaggle bundles + notebooks (make_bundle.py, make_finetune.py, make_b2.py), IPv4 CLI wrapper
src/inference/tiled.py whole-scene tiled inference: count-aware merge + half-size pass for long ships
src/eval/              scene-level evaluation, tables, figures, significance, error gallery, ShipRSImageNet scorer
src/edge/              M4 Roofline, Core ML / ONNX export + benchmark, accuracy of exported files
src/web/               FastAPI website (backend + single-page frontend), demo-image generator
src/docs/              Word / PDF builders for the final report
tests/                 unit tests (pipeline logic) and end-to-end website tests (real models)
data/processed/        ship_dota (scenes + tiles), ship_land_neg, ship_dota_mc (DOTA licence: academic use only; private)
runs/                  trained models (weights, training curves, run_info.json)
results/               eval/ (metrics, per-scene CSVs), tables/, figures/, edge/, demo/
docs/                  phase reports 1-10 and the final report
```

## Setup (macOS, Apple Silicon)
```bash
/opt/homebrew/bin/python3.12 -m venv .venv
```
```bash
.venv/bin/pip install -r requirements.lock.txt
```

## Running the website
```bash
.venv/bin/python -m uvicorn src.web.app:app --port 8000
```
Then open http://127.0.0.1:8000.
1. Drop an image of a port or coastline. The model that counts best on the validation images is pre-selected.
2. To leave out mini boats and split large from medium ships, enter the image resolution in metres per pixel (e.g. 0.3 for Pléiades Neo / WorldView, 0.1–0.6 for DOTA's Google Earth images).
3. Keep **Look for very long ships** on for harbours with tankers or warships. Switch it off for container terminals.
4. **Advanced → detection threshold** changes the count. The calibrated value is the most accurate.
5. **Port Activity Index (PAI)**: counted ships (≥ 12 m) per km² of the analysed area, plus large ships per km². The area is the selected rectangle on the map, or the whole image for an upload, so an upload that also shows land counts per km² of picture, not of water. Without a resolution the area is unknown, and only ships per megapixel is shown, which is not comparable between images.

**Ports map** (http://127.0.0.1:8000/map, or the link at the top of the page):
1. Click a 🚢 marker (or search the list of 60 ports, 12 of them in India) to fly to that port in satellite view.
2. Press **Select area to count** and drag a rectangle over the water, quays or anchorage.
3. The server downloads that area from Esri World Imagery at about 0.3 m/pixel (zoom 19; zoom 18, about 0.6 m, for larger areas), runs the same counting pipeline as for uploads, and draws the ships on the map: red = large (≥ 50 m), yellow = counted, grey = mini boat not counted. The resolution comes from the zoom level, so no number has to be typed.
4. Areas larger than about 16 megapixels at zoom 18 (about 2.4 × 2.4 km at the equator, less further from it) are refused ("zoom in") rather than down-sampled, so small boats stay visible. The map needs an internet connection.

To generate the demonstration examples through the website API (`results/demo/`):
```bash
.venv/bin/python src/web/make_demo.py
```

## Reproducing the pipeline
1. **Data.** DOTA v1.0 is read in place from the Project 1 download (read-only).
   ```bash
   .venv/bin/python src/data/prepare_dota.py
   ```
   ```bash
   .venv/bin/python src/data/inspect_dataset.py
   ```
2. **Training (Kaggle T4).** Build the bundles (`<user>` = Kaggle username), upload `kaggle/code_bundle` and `kaggle/data_upload` as **private** datasets, push a run, then unzip its output into `runs/`.
   ```bash
   .venv/bin/python src/kaggle/make_bundle.py --user <user>
   ```
   ```bash
   .venv/bin/python src/kaggle/kaggle_ipv4.py kernels push -p kaggle/push/b1_obb__ship-training
   ```
3. **Evaluation.** Val first: it chooses the threshold, and test refuses to run without it. The script runs val, then test, then test in horizontal-box geometry.
   ```bash
   bash src/eval/eval_all.sh b1_obb
   ```
   With the website's half-size pass for long ships:
   ```bash
   .venv/bin/python src/eval/evaluate_scenes.py --run b1_obb --split val --two-scale
   ```
   ```bash
   .venv/bin/python src/eval/evaluate_scenes.py --run b1_obb --split test --two-scale
   ```
   Tables, significance test, figures and error gallery:
   ```bash
   .venv/bin/python src/eval/compare.py
   ```
   ```bash
   .venv/bin/python src/eval/significance.py
   ```
   ```bash
   .venv/bin/python src/eval/make_figures.py
   ```
   ```bash
   .venv/bin/python src/eval/error_gallery.py --run b1_obb --include P1219
   ```
4. **Edge (M4).** Export and benchmark, then re-evaluate the exported files (each at its own val threshold):
   ```bash
   .venv/bin/python src/edge/export_benchmark.py --run b1_obb
   ```
   ```bash
   bash src/edge/eval_exports.sh b1_obb coreml_fp16 coreml_w8a16 coreml_fp32 onnx_int8_cpu onnx_fp32_cpu
   ```
   ```bash
   .venv/bin/python src/edge/roofline_m4.py
   ```
   ```bash
   .venv/bin/python src/edge/roofline_models.py --runs b1_obb e0_n_obb
   ```
5. **Tests.**
   ```bash
   .venv/bin/python -m pytest -q tests
   ```
6. **Report** (Word via python-docx; PDF via headless Chrome):
   ```bash
   .venv/bin/python src/docs/make_report_docx.py --no-pdf
   ```
   ```bash
   .venv/bin/python src/docs/make_report_pdf.py
   ```

## Licences
- **DOTA v1.0:** academic use only, commercial use prohibited. Processed copies are private Kaggle datasets and are never published.
- **ShipRSImageNet:** academic research only. **xView:** CC BY-NC-SA 4.0. Both are used for B2 only, as public Kaggle datasets attached to private notebooks, and are never redistributed.
- **Esri World Imagery** (ports map): shown and analysed live with its attribution; no imagery is stored in the repository beyond a screenshot in `results/figures/`.
- **Ultralytics YOLO:** AGPL-3.0.
