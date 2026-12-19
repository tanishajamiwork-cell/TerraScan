"""Measure the Roofline of this machine (Apple Silicon GPU via PyTorch MPS, and CPU).

Repeats the hardware characterisation of Zhao et al. (2024), Sec. III-A / Algorithm 1, on our own device:
  * peak compute  CE  [GFLOP/s]  : repeated large matrix multiplications (Algorithm 1 of the paper)
  * peak bandwidth B  [GB/s]     : large device-to-device tensor copies (read + write bytes counted)
  * operational intensity OI = CE / B  [FLOP/byte]   (paper Eq. 2) -- the Roofline "ridge point"

Usage:
    python src/edge/roofline_m4.py --out results/edge/roofline_m4.json
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import torch


def _sync(device: str) -> None:
    if device == "mps":
        torch.mps.synchronize()


def peak_flops(device: str, n: int, dtype: torch.dtype, iters: int) -> float:
    a = torch.randn(n, n, device=device, dtype=dtype)
    b = torch.randn(n, n, device=device, dtype=dtype)
    for _ in range(3):  # warm-up
        a @ b
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        a @ b
    _sync(device)
    dt = time.perf_counter() - t0
    return 2 * n**3 * iters / dt / 1e9  # GFLOP/s


def peak_bandwidth(device: str, mbytes: int, iters: int) -> float:
    numel = mbytes * 1024 * 1024 // 4
    src = torch.randn(numel, device=device, dtype=torch.float32)
    dst = torch.empty_like(src)
    for _ in range(3):
        dst.copy_(src)
    _sync(device)
    t0 = time.perf_counter()
    for _ in range(iters):
        dst.copy_(src)
    _sync(device)
    dt = time.perf_counter() - t0
    return 2 * src.numel() * 4 * iters / dt / 1e9  # read + write, GB/s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/edge/roofline_m4.json")
    ap.add_argument("--repeats", type=int, default=5, help="report the best of N repeats (peak)")
    args = ap.parse_args()

    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    res = {"machine": platform.machine(), "processor": platform.processor(), "torch": torch.__version__, "devices": {}}
    for dev in devices:
        r = {}
        r["fp32_gflops"] = max(peak_flops(dev, 4096, torch.float32, 10) for _ in range(args.repeats))
        if dev == "mps":
            r["fp16_gflops"] = max(peak_flops(dev, 4096, torch.float16, 10) for _ in range(args.repeats))
        r["bandwidth_gbs"] = max(peak_bandwidth(dev, 512, 20) for _ in range(args.repeats))
        r["ridge_point_flop_per_byte_fp32"] = r["fp32_gflops"] / r["bandwidth_gbs"]
        res["devices"][dev] = r
        print(dev, json.dumps(r, indent=2))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))
    print("saved", args.out)


if __name__ == "__main__":
    main()
