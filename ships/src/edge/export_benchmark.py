"""Edge optimisation on Apple Silicon: export trained models and measure size, latency, FPS and memory.

Variants (all at 1024x1024, batch 1, the tile size used by the tiled inference):
  pytorch_fp32_mps   PyTorch eager on the M4 GPU (Metal / MPS), FP32           -- reference
  pytorch_fp16_mps   same, half precision
  pytorch_fp32_cpu   PyTorch eager on the CPU
  coreml_fp32        Core ML ML Program, FP32 compute (runs on GPU/CPU; the Neural Engine needs FP16)
  coreml_fp16        Core ML, FP16 weights + activations (eligible for the Apple Neural Engine)
  coreml_w8a16       Core ML, 8-bit k-means palettized weights, FP16 activations ("INT8" weights only)
  onnx_fp32_cpu      ONNX Runtime, CPU execution provider
  onnx_int8_cpu      ONNX Runtime, static INT8 (weights + activations), calibrated on VAL tiles

Core ML runs with compute units = ALL, so Core ML itself decides between CPU, GPU and Neural Engine per layer.
Nothing here uses CUDA or TensorRT: neither exists on Apple Silicon.

Each variant is timed in a fresh subprocess (clean memory numbers) on 60 real validation tiles: 10 warm-up calls,
then 50 timed single-tile calls through the full Ultralytics predict path (pre-process + model + post-process), which
is exactly what the tiled scene inference calls. FPS = 1000 / median end-to-end tile latency.

  python src/edge/export_benchmark.py --run b1_obb                # export + benchmark all variants
  python src/edge/export_benchmark.py --run b1_obb --only coreml_fp16
Output: weights/export/<run>/..., results/edge/benchmark_<run>.json
"""
from __future__ import annotations

import argparse
import json
import platform
import resource
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
VARIANTS = ["pytorch_fp32_mps", "pytorch_fp16_mps", "pytorch_fp32_cpu", "coreml_fp32", "coreml_fp16",
            "coreml_w8a16", "onnx_fp32_cpu", "onnx_int8_cpu"]
TILES = ROOT / "data/processed/ship_dota/yolo/images/val"
DATA_YAML = ROOT / "data/processed/ship_dota/data.yaml"


def size_mb(p: Path) -> float:
    if p.is_dir():
        return sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1e6
    return p.stat().st_size / 1e6


def export_variant(run: str, variant: str) -> Path:
    """Export (once) and return the path of the model file for this variant."""
    from models.mrc import register
    register()
    from ultralytics import YOLO

    best = ROOT / "runs" / run / "weights/best.pt"
    if variant.startswith("pytorch"):
        return best
    out_dir = ROOT / "weights/export" / run
    out_dir.mkdir(parents=True, exist_ok=True)
    ext = ".mlpackage" if variant.startswith("coreml") else ".onnx"
    target = out_dir / f"{variant}{ext}"
    if target.exists():
        return target
    tmp = out_dir / "_tmp"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir()
    shutil.copy2(best, tmp / "best.pt")  # Ultralytics writes the export next to the .pt
    model = YOLO(str(tmp / "best.pt"))
    # nms left at None (Ultralytics default): the exported graph is the same one-to-many head that training validation,
    # evaluation and the website use; class-agnostic NMS with max_det=1000 then runs in Ultralytics' post-processing,
    # exactly as in the PyTorch path (dense harbours: hundreds of moored boats per tile). nms=False would export the other,
    # NMS-free one-to-one head, i.e. a different model output from the one that was evaluated.
    kw = {"imgsz": 1024, "batch": 1, "device": "cpu"}
    if variant == "coreml_fp32":
        f = model.export(format="coreml", **kw)
    elif variant == "coreml_fp16":
        f = model.export(format="coreml", quantize=16, **kw)
    elif variant == "coreml_w8a16":
        f = model.export(format="coreml", quantize=8, **kw)
    elif variant == "onnx_fp32_cpu":
        f = model.export(format="onnx", simplify=True, **kw)
    elif variant == "onnx_int8_cpu":
        # static INT8 calibration on the validation split (never test); Ultralytics uses the `val` images of data
        f = model.export(format="onnx", quantize=8, data=str(DATA_YAML), simplify=True, **kw)
    else:
        raise ValueError(variant)
    shutil.move(str(f), str(target))
    shutil.rmtree(tmp)
    return target


def worker(run: str, variant: str, path: str, n_warm: int, n_time: int) -> dict:
    """Runs in a fresh process: load the model, time single-tile predictions, report memory."""
    import cv2
    import numpy as np
    import torch
    from models.mrc import register
    register()
    from ultralytics import YOLO

    task = "detect" if "hbb" in run else "obb"
    tiles = sorted(TILES.glob("*.jpg"))
    rng = np.random.default_rng(0)
    pick = [tiles[i] for i in rng.choice(len(tiles), n_warm + n_time, replace=False)]
    imgs = [cv2.imread(str(p)) for p in pick]
    device = "mps" if variant.endswith("_mps") else "cpu"
    half = "fp16" in variant and variant.startswith("pytorch")
    t = time.perf_counter()
    model = YOLO(path, task=task)
    from inference.tiled import disable_nms_time_limit
    disable_nms_time_limit()  # same post-processing as the scene inference (no silently dropped tiles)
    kw = {"imgsz": 1024, "conf": 0.01, "max_det": 1000, "agnostic_nms": True, "verbose": False}
    if variant.startswith("pytorch"):
        kw.update(device=device, half=half)
    load_s = time.perf_counter() - t
    for im in imgs[:n_warm]:
        model.predict(im, **kw)
    lat, pre, inf, post, ndet = [], [], [], [], []
    for im in imgs[n_warm:]:
        t = time.perf_counter()
        r = model.predict(im, **kw)[0]
        if device == "mps":
            torch.mps.synchronize()
        lat.append((time.perf_counter() - t) * 1e3)
        pre.append(r.speed["preprocess"])
        inf.append(r.speed["inference"])
        post.append(r.speed["postprocess"])
        ndet.append(len(r.obb) if r.obb is not None else len(r.boxes))
    lat = np.array(lat)
    res = {
        "variant": variant, "model_file": str(Path(path).relative_to(ROOT)), "size_mb": round(size_mb(Path(path)), 2),
        "load_s": round(load_s, 2), "n_timed_tiles": n_time,
        "latency_ms_median": round(float(np.median(lat)), 2), "latency_ms_p90": round(float(np.percentile(lat, 90)), 2),
        "latency_ms_mean": round(float(lat.mean()), 2),
        "fps": round(1000 / float(np.median(lat)), 2),
        "breakdown_ms_median": {"preprocess": round(float(np.median(pre)), 2),
                                "inference": round(float(np.median(inf)), 2),
                                "postprocess": round(float(np.median(post)), 2)},
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1),  # macOS: bytes
        "mean_detections_per_tile_at_conf_0.01": round(float(np.mean(ndet)), 1),
    }
    if device == "mps":
        res["mps_driver_allocated_mb"] = round(torch.mps.driver_allocated_memory() / 1e6, 1)
    return res


def flops_params(run: str) -> dict:
    from models.mrc import register
    register()
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops
    m = YOLO(str(ROOT / "runs" / run / "weights/best.pt")).model
    params = sum(p.numel() for p in m.parameters())
    return {"params_M": round(params / 1e6, 3), "gflops_at_1024": round(get_flops(m, imgsz=1024), 2)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--worker", nargs=2, metavar=("VARIANT", "PATH"))
    ap.add_argument("--n-warm", type=int, default=10)
    ap.add_argument("--n-time", type=int, default=50)
    a = ap.parse_args()
    if a.worker:
        print("RESULT " + json.dumps(worker(a.run, a.worker[0], a.worker[1], a.n_warm, a.n_time)))
        return

    out = ROOT / "results/edge" / f"benchmark_{a.run}.json"
    report = json.loads(out.read_text()) if out.exists() else {"run": a.run, "variants": {}}
    report.update({"machine": platform.platform(), "python": platform.python_version(), **flops_params(a.run)})
    for v in a.only or VARIANTS:
        try:
            path = export_variant(a.run, v)
        except Exception as e:  # report, never hide, a failed export
            report["variants"][v] = {"variant": v, "error": f"export failed: {type(e).__name__}: {e}"}
            print(v, "EXPORT FAILED", e)
            continue
        p = subprocess.run([sys.executable, __file__, "--run", a.run, "--worker", v, str(path),
                            "--n-warm", str(a.n_warm), "--n-time", str(a.n_time)], capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        if p.returncode or not line:
            report["variants"][v] = {"variant": v, "error": "benchmark failed: " + p.stderr[-800:]}
            print(v, "BENCHMARK FAILED\n", p.stderr[-800:])
            continue
        r = json.loads(line[0][7:])
        report["variants"][v] = r
        print(f"{v:18s} {r['size_mb']:7.1f} MB  median {r['latency_ms_median']:7.1f} ms  {r['fps']:6.1f} FPS  "
              f"RSS {r['peak_rss_mb']:6.0f} MB")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
