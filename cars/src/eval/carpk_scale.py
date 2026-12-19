"""CARPK drone-scale protocol (fixed in Phase 2 §1.1 before any car model was evaluated).

CARPK cars are ~75 px long, about twice DOTA's median (36 px). Protocol, per model:
  1. Main result: CARPK test at native resolution (x1) at the model's DOTA-val threshold.
  2. Choose an input scale factor from FACTORS by the lowest car-count MAE on CARPK's TRAIN list
     (car parks GF1, GF2, NTU; split "carpk_trainlots"). These frames are used only for this one choice,
     never to train weights. Ties go to the factor closest to 1.0.
  3. Evaluate CARPK test ONCE at the chosen factor (if it is not 1.0) and report it next to the x1 result.
  PUCPR+ is evaluated at x1 only (separately, with evaluate_scenes.py --split pucpr).

Every evaluation is run by src/eval/evaluate_scenes.py, so the numbers come from the same pipeline as all others.
Usage:   python src/eval/carpk_scale.py --run b1_obb
Output:  results/eval/<run>/carpk_scale.json (+ the usual *_metrics.json / *_per_scene.csv files)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/eval"
FACTORS = [1.0, 0.75, 0.5, 0.4]


def run_eval(run: str, split: str, scale: float, device: str) -> dict:
    subprocess.run([sys.executable, str(ROOT / "src/eval/evaluate_scenes.py"), "--run", run, "--split", split,
                    "--scale", str(scale), "--device", device], check=True)
    name = split if scale == 1.0 else f"{split}_scale{scale:g}"
    return json.loads((OUT / run / f"{name}_metrics.json").read_text())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    if not (OUT / a.run / "threshold.json").exists():
        sys.exit("Run evaluate_scenes.py --split val first: the threshold comes from DOTA val.")

    selection = {}
    for f in FACTORS:  # step 2: selection on the three CARPK training car parks only
        c = run_eval(a.run, "carpk_trainlots", f, a.device)["counting_cars"]
        selection[f"{f:g}"] = {"MAE": c["MAE"], "RMSE": c["RMSE"], "MAPE_%": c["MAPE_%"]}
    chosen = min(FACTORS, key=lambda f: (selection[f"{f:g}"]["MAE"], abs(1.0 - f)))

    test = {"x1": run_eval(a.run, "carpk", 1.0, a.device)}  # step 1: main result
    if chosen != 1.0:  # step 3: one evaluation at the chosen factor
        test[f"x{chosen:g}"] = run_eval(a.run, "carpk", chosen, a.device)

    keep = ("precision", "recall", "F1", "mAP50", "mAP50_95", "counting_cars")
    rec = {"run": a.run, "factors": FACTORS, "criterion": "lowest car-count MAE on CARPK train list (GF1, GF2, NTU)",
           "selection_on_carpk_trainlots": selection, "chosen_factor": chosen,
           "carpk_test": {k: {kk: v[kk] for kk in keep if kk in v} for k, v in test.items()}}
    (OUT / a.run / "carpk_scale.json").write_text(json.dumps(rec, indent=2))
    print(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
