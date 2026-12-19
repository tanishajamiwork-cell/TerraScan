"""Roofline analysis of our models on the M4, following Zhao et al. (2024) Sec. III-A, plus a Core ML compute-unit test.

1. Per model at 1024x1024:
     FLOPs (thop, x2 MACs), weight bytes, activation bytes (every leaf-module output written once and read once),
     arithmetic intensity AI = FLOPs / (weight + activation bytes)  [FLOP/byte]
   compared with the measured M4 ridge point (results/edge/roofline_m4.json). AI below the ridge => memory-bound.
   Achieved throughput = FLOPs / measured latency (results/edge/benchmark_<run>.json).
2. Core ML FP16 model pinned to CPU_ONLY, CPU_AND_GPU, CPU_AND_NE and ALL: which unit gives the speed.
   Timing is the raw Core ML predict call (no Ultralytics pre/post), median of 30 after 5 warm-ups.

  python src/edge/roofline_models.py --runs b1_obb e0_n_obb ...
Output: results/edge/roofline_models.json
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def model_intensity(run: str, bytes_per_el: int = 2) -> dict:
    import thop
    from models.mrc import register
    register()
    from ultralytics import YOLO
    from models.mrc import MRC
    m = YOLO(str(ROOT / "runs" / run / "weights/best.pt")).model.float().eval()
    x = torch.zeros(1, 3, 1024, 1024)

    def count_mrc(mod, inp, out):
        # thop does not see the functional F.conv2d inside MRC: per output element, one MAC per kernel tap
        # (kernel length = feature-map length along the MRC axis).
        length = inp[0].shape[-2] if mod.axis == "h" else inp[0].shape[-1]
        mod.total_ops += torch.DoubleTensor([out.numel() * length])
    flops = thop.profile(copy.deepcopy(m), inputs=[x], custom_ops={MRC: count_mrc}, verbose=False)[0] * 2
    act = [0]

    def hook(_, __, out):
        for t in (out if isinstance(out, (list, tuple)) else [out]):
            if torch.is_tensor(t):
                act[0] += t.numel()
    hs = [mod.register_forward_hook(hook) for mod in m.modules() if len(list(mod.children())) == 0]
    with torch.no_grad():
        m(x)
    for h in hs:
        h.remove()
    params = sum(p.numel() for p in m.parameters())
    w_bytes = params * bytes_per_el
    a_bytes = act[0] * bytes_per_el * 2  # written once, read once
    return {"gflops": flops / 1e9, "params_M": params / 1e6, "weight_MB": w_bytes / 1e6,
            "activation_MB": a_bytes / 1e6, "AI_flop_per_byte": flops / (w_bytes + a_bytes),
            "AI_weights_only": flops / w_bytes, "bytes_per_element": bytes_per_el}


def coreml_units(path: Path, n_warm: int = 5, n: int = 30) -> dict:
    import coremltools as ct
    from PIL import Image
    out = {}
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (1024, 1024, 3), dtype=np.uint8))
    for name in ("CPU_ONLY", "CPU_AND_GPU", "CPU_AND_NE", "ALL"):
        try:
            m = ct.models.MLModel(str(path), compute_units=getattr(ct.ComputeUnit, name))
            key = m.get_spec().description.input[0].name
            for _ in range(n_warm):
                m.predict({key: img})
            ts = []
            for _ in range(n):
                t = time.perf_counter()
                m.predict({key: img})
                ts.append((time.perf_counter() - t) * 1e3)
            out[name] = round(float(np.median(ts)), 2)
        except Exception as e:  # report, never hide
            out[name] = f"failed: {type(e).__name__}: {e}"[:200]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    roof = json.loads((ROOT / "results/edge/roofline_m4.json").read_text())["devices"]["mps"]
    out_f = ROOT / "results/edge/roofline_models.json"
    report = json.loads(out_f.read_text()) if out_f.exists() else {}
    report["m4_gpu"] = {"fp16_peak_gflops": roof["fp16_gflops"], "bandwidth_gbs": roof["bandwidth_gbs"],
                        "ridge_fp16_flop_per_byte": roof["fp16_gflops"] / roof["bandwidth_gbs"]}
    for run in a.runs:
        r = model_intensity(run)
        r["attainable_gflops_gpu_fp16"] = min(roof["fp16_gflops"], r["AI_flop_per_byte"] * roof["bandwidth_gbs"])
        r["bound_on_gpu"] = "memory" if r["AI_flop_per_byte"] < report["m4_gpu"]["ridge_fp16_flop_per_byte"] else "compute"
        bench = ROOT / f"results/edge/benchmark_{run}.json"
        if bench.exists():
            b = json.loads(bench.read_text())["variants"]
            r["achieved_gflops"] = {v: round(r["gflops"] / (x["breakdown_ms_median"]["inference"] / 1e3), 1)
                                    for v, x in b.items() if "error" not in x and not v.endswith("_mps")}
            r["achieved_gflops_note"] = ("FLOPs / median Core ML or ONNX inference time; PyTorch-MPS excluded because "
                                         "its 'inference' time is measured before the asynchronous GPU work finishes")
        p = ROOT / "weights/export" / run / "coreml_fp16.mlpackage"
        if p.exists():
            r["coreml_fp16_raw_predict_ms_by_compute_unit"] = coreml_units(p)
        report[run] = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}
        print(run, json.dumps(report[run], indent=1))
    out_f.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
