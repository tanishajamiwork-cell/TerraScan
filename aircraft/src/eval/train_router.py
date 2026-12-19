"""Train and test the satellite-vs-photo router (src/inference/router.py).

Train (C chosen by 5-fold cross-validation on the training images only):
  satellite = 500 random DOTA *train* images (any category; none of our DOTA val scenes),
  photo = Open Images val airplane photos + 105 Open Images train images labelled "Airport" (oblique/window views).
Test (never seen): our DOTA val scenes (used only to choose the routing rule), our DOTA test scenes + 200 other DOTA-val images + HRPlanesv2 test (satellite), Open Images test (photo).

  .venv/bin/python src/eval/train_router.py
Outputs: results/eval/router/{router.json, test_metrics.json, test_predictions.csv}
"""
from __future__ import annotations

import csv
import json
import random
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_predict

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from inference.router import EMBED_SIZE, embed  # noqa: E402

OUT = ROOT / "results/eval/router"
DOTA = ROOT / "data/raw/dota/DOTAv1/images"
SCENES = ROOT / "data/processed/aircraft_dota/scenes"


def feats(paths: list[Path], tag: str) -> np.ndarray:
    X = []
    for k, p in enumerate(paths):
        X.append(embed(cv2.imread(str(p)), device="mps"))
        print(f"\r{tag}: {k + 1}/{len(paths)}", end="", flush=True)
    print()
    return np.array(X)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(0)
    our_val = {p.stem for p in (SCENES / "val/images").iterdir()}
    our_test = sorted((SCENES / "test/images").iterdir())
    tr_sat = sorted(p for p in (DOTA / "train").iterdir() if p.stem not in our_val)
    tr_sat = rng.sample(tr_sat, 500)
    oi = lambda s: [ROOT / it["path"] for it in json.loads((ROOT / f"data/openimages/{s}.json").read_text())]  # noqa: E731
    tr_photo = oi("val")
    # + Open Images TRAIN images with the human-verified image-level label "Airport" (/m/09cjl): window views,
    # aprons and oblique airport scenes, which the airplane photos above under-represent. Image labels only, no boxes.
    airport = sorted((ROOT / "data/raw/openimages/images/router_airport").glob("*.jpg"))
    n_val_photo = len(tr_photo)
    tr_photo = tr_photo + airport
    other_dota_val = sorted(p for p in (DOTA / "val").iterdir() if p.stem not in {q.stem for q in our_test})
    te = {"dota_val_scenes": (sorted((SCENES / "val/images").iterdir()), 0), "dota_test_scenes": (our_test, 0), "dota_val_other": (rng.sample(other_dota_val, 200), 0),
          "hrplanesv2": (sorted((ROOT / "data/raw/hrplanesv2/test").glob("*.jpg")), 0),
          "openimages_test": (oi("test"), 1)}

    X = np.vstack([feats(tr_sat, "train satellite"), feats(tr_photo, "train photo")])
    y = np.r_[np.zeros(len(tr_sat)), np.ones(len(tr_photo))]
    gs = GridSearchCV(LogisticRegression(max_iter=5000, class_weight="balanced"),
                      {"C": [0.1, 0.3, 1, 3, 10, 30]}, cv=5, scoring="balanced_accuracy").fit(X, y)
    clf = gs.best_estimator_
    # out-of-fold probabilities for the training images (used to choose the auto-routing rule on val without bias)
    oof = cross_val_predict(LogisticRegression(max_iter=5000, class_weight="balanced", C=gs.best_params_["C"]), X, y,
                            cv=5, method="predict_proba")[:, 1]
    with open(OUT / "train_oof_predictions.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["set", "image", "p_photo"])
        w.writerows([("dota_train", q.name, round(float(v), 4)) for q, v in zip(tr_sat, oof[:len(tr_sat)])] +
                    [("openimages_val" if k < n_val_photo else "openimages_train_airport", q.name, round(float(v), 4))
                     for k, (q, v) in enumerate(zip(tr_photo, oof[len(tr_sat):]))])
    router = {"coef": clf.coef_[0].tolist(), "intercept": float(clf.intercept_[0]), "C": gs.best_params_["C"],
              "cv_balanced_accuracy": float(gs.best_score_), "embed": f"yolo26n.pt backbone, imgsz {EMBED_SIZE}",
              "train": {"satellite_dota_train": len(tr_sat), "photo_openimages_val": n_val_photo,
                        "photo_openimages_train_airport": len(airport)}}
    (OUT / "router.json").write_text(json.dumps(router))

    res, rows = {}, []
    for name, (paths, label) in te.items():
        p = clf.predict_proba(feats(paths, name))[:, 1]
        pred = (p > 0.5).astype(int)
        res[name] = {"images": len(paths), "true_route": "photo" if label else "satellite",
                     "accuracy_%": float((pred == label).mean() * 100), "misrouted": int((pred != label).sum())}
        rows += [{"set": name, "image": q.name, "p_photo": round(float(v), 4), "route": "photo" if v > 0.5 else "satellite"}
                 for q, v in zip(paths, p)]
    (OUT / "test_metrics.json").write_text(json.dumps({"router": {k: router[k] for k in ("C", "cv_balanced_accuracy", "train")},
                                                       "test": res}, indent=1))
    with open(OUT / "test_predictions.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(json.dumps(res, indent=1), "C", router["C"], "cv", round(router["cv_balanced_accuracy"], 4))


if __name__ == "__main__":
    main()
