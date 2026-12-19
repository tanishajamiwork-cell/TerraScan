"""Is GIAM (MRC) really faster than the C2PSA self-attention it replaces? Back-to-back speed check.

The main benchmarks (export_benchmark.py) of B1/P2 and of P1/P3 were run hours apart on a fanless laptop, so their
difference could be thermal. Here the four models are timed in alternating order, two rounds, with the same worker as
export_benchmark.py (fresh process per measurement, 10 warm-up + 50 timed real validation tiles, end-to-end predict).
The stored benchmark files are not changed.

  .venv/bin/python src/edge/giam_speed_check.py
Output: results/edge/giam_speed_check.json
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/edge"))
from export_benchmark import export_variant  # noqa: E402

PAIRS = [("b1_obb", "p1_obb_giam"), ("p2_obb_p2", "p3_obb_p2_giam")]  # (with C2PSA attention, with GIAM)
VARIANTS = ["pytorch_fp32_mps", "pytorch_fp16_mps", "coreml_fp16", "onnx_fp32_cpu"]
ROUNDS = 2


def time_once(run: str, variant: str) -> float:
    path = export_variant(run, variant)  # already exported: returns the existing file
    p = subprocess.run([sys.executable, str(ROOT / "src/edge/export_benchmark.py"), "--run", run, "--worker", variant,
                        str(path)], capture_output=True, text=True)
    line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
    if p.returncode or not line:
        raise RuntimeError(p.stderr[-500:])
    return json.loads(line[0][7:])["latency_ms_median"]


def main() -> None:
    res: dict = {}
    for rnd in range(ROUNDS):
        for v in VARIANTS:
            for pair in PAIRS:
                order = pair if rnd % 2 == 0 else pair[::-1]  # alternate which model goes first
                for run in order:
                    ms = time_once(run, v)
                    res.setdefault(v, {}).setdefault(run, []).append(ms)
                    print(f"round {rnd + 1} {v:17s} {run:16s} {ms:7.1f} ms", flush=True)
    summary = {v: {f"{a} vs {b}": {"attention_ms": [round(x, 2) for x in res[v][a]],
                                   "giam_ms": [round(x, 2) for x in res[v][b]],
                                   "giam_over_attention": round(float(np.mean(res[v][b]) / np.mean(res[v][a])), 3)}
                   for a, b in PAIRS} for v in VARIANTS}
    out = ROOT / "results/edge/giam_speed_check.json"
    out.write_text(json.dumps({"method": __doc__.strip().splitlines()[0], "rounds": ROUNDS, "results": summary}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
