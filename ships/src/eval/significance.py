"""Are the differences between models larger than scene-to-scene chance? Paired bootstrap over the test scenes.

For every pair (model, reference) the same resampled set of test scenes is used for both models (paired), 10,000
times. Reported per pair: the observed difference in ship-count MAE and in ship F1@0.5 (model minus reference), its
95% percentile interval, and the share of resamples in which the model is better. An interval that contains 0 means
the 108 test scenes cannot tell the two models apart. Inputs are the per-scene CSVs written by evaluate_scenes.py, so
nothing is re-run and no threshold is changed.

  .venv/bin/python src/eval/significance.py
Output: results/tables/significance_test.{md,csv}
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EV = ROOT / "results/eval"
RUNS = {"b1_obb": "B1 YOLO26s OBB", "e0_n_obb": "E0 YOLO26n OBB", "b1_obb/tta": "B1 + flip TTA",
        "e0_n_obb/tta": "E0 + flip TTA", "f1_landneg": "F1 = B1 + land negatives"}
PAIRS = [("e0_n_obb", "b1_obb"), ("f1_landneg", "b1_obb"), ("b1_obb/tta", "b1_obb"), ("e0_n_obb/tta", "e0_n_obb")]
N_BOOT = 10_000


def load(run: str, hbb: bool = False) -> dict[str, np.ndarray] | None:
    """hbb=True: the horizontal-geometry evaluation of an oriented model (for comparisons with B0)."""
    f = EV / run / "test_per_scene.csv"
    if hbb and "hbb" not in run:
        f = EV / run / "test_hbb_per_scene.csv"
    if not f.exists():
        return None
    rows = sorted(csv.DictReader(open(f)), key=lambda r: r["scene"])
    return {"scene": np.array([r["scene"] for r in rows]),
            **{k: np.array([float(r[k]) for r in rows]) for k in ("gt", "pred", "tp50")}}


def stats(d: dict, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """count MAE and micro F1 for every bootstrap resample (rows of idx)."""
    mae = np.abs(d["pred"] - d["gt"])[idx].mean(1)
    tp, pr, gt = d["tp50"][idx].sum(1), d["pred"][idx].sum(1), d["gt"][idx].sum(1)
    return mae, 2 * tp / (pr + gt)


def main() -> None:
    data = {r: load(r) for r in RUNS}
    data_hbb = {r: load(r, hbb=True) for r in RUNS}
    present = [d for d in data.values() if d is not None]
    if not present:
        raise SystemExit("no test_per_scene.csv yet")
    n = len(present[0]["scene"])
    rng = np.random.default_rng(0)
    idx = np.vstack([np.arange(n)[None], rng.integers(0, n, (N_BOOT, n))])  # row 0 = the observed test set
    out = []
    for a, b in PAIRS:
        geo = "hbb" if "b0_hbb" in (a, b) else "own"  # F1 only comparable in the same box geometry
        da, db = (data_hbb[a], data_hbb[b]) if geo == "hbb" else (data[a], data[b])
        if da is None or db is None:
            continue
        assert (da["scene"] == db["scene"]).all(), "different scene lists"
        (ma, fa), (mb, fb) = stats(da, idx), stats(db, idx)
        dm, df = ma - mb, fa - fb
        out.append({"model": RUNS[a], "reference": RUNS[b], "F1_geometry": "horizontal" if geo == "hbb" else "oriented",
                    "d_count_MAE": round(dm[0], 3), "MAE_CI95_low": round(np.percentile(dm[1:], 2.5), 3),
                    "MAE_CI95_high": round(np.percentile(dm[1:], 97.5), 3), "P(lower MAE)_%": round((dm[1:] < 0).mean() * 100, 1),
                    "d_F1": round(df[0], 4), "F1_CI95_low": round(np.percentile(df[1:], 2.5), 4),
                    "F1_CI95_high": round(np.percentile(df[1:], 97.5), 4), "P(higher F1)_%": round((df[1:] > 0).mean() * 100, 1)})
    if not out:
        raise SystemExit("no model pair evaluated on test yet")
    tdir = ROOT / "results/tables"
    tdir.mkdir(parents=True, exist_ok=True)
    with open(tdir / "significance_test.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader(); w.writerows(out)
    lines = [f"Paired bootstrap over the {n} test scenes ({N_BOOT:,} resamples). Differences are model minus "
             "reference; negative ship-count-MAE and positive ship-F1 differences favour the model. **Bold**: the 95% interval "
             "excludes 0.", "",
             "| Model | Reference | Δ ship count MAE [95% CI] | P(lower MAE) | Δ ship F1 [95% CI] | P(higher F1) | F1 matched with |", "|---|---|---|---|---|---|---|"]
    for r in out:
        sm = r["MAE_CI95_low"] > 0 or r["MAE_CI95_high"] < 0
        sf = r["F1_CI95_low"] > 0 or r["F1_CI95_high"] < 0
        m = f"{r['d_count_MAE']:+.2f} [{r['MAE_CI95_low']:+.2f}, {r['MAE_CI95_high']:+.2f}]"
        fs = f"{r['d_F1']:+.4f} [{r['F1_CI95_low']:+.4f}, {r['F1_CI95_high']:+.4f}]"
        lines.append(f"| {r['model']} | {r['reference']} | {'**' + m + '**' if sm else m} | {r['P(lower MAE)_%']}% | "
                     f"{'**' + fs + '**' if sf else fs} | {r['P(higher F1)_%']}% | {r['F1_geometry']} boxes |")
    (tdir / "significance_test.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
