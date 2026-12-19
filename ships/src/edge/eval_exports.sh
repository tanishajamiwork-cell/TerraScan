#!/usr/bin/env bash
# Accuracy of exported models: each exported file gets its OWN threshold chosen on DOTA val (--calibrate), then the
# DOTA test split is evaluated once with it. Same tiled pipeline and merge as the PyTorch evaluation.
#   bash src/edge/eval_exports.sh e0_n_obb coreml_fp16 coreml_w8a16
set -euo pipefail
cd "$(dirname "$0")/../.."
RUN="$1"; shift
PY=.venv/bin/python
for V in "$@"; do
  case "$V" in coreml_*) EXT=mlpackage ;; *) EXT=onnx ;; esac
  W="weights/export/$RUN/$V.$EXT"
  [ -e "$W" ] || { echo "missing $W"; continue; }
  mkdir -p "results/eval/$RUN/$V"
  { $PY src/eval/evaluate_scenes.py --run "$RUN" --weights "$W" --tag "$V" --split val --calibrate --device cpu
    $PY src/eval/evaluate_scenes.py --run "$RUN" --weights "$W" --tag "$V" --split test --device cpu
  } 2>&1 | tr '\r' '\n' | grep -Ev "^[a-z_]+: [0-9]+/[0-9]+ scenes$" | tee "results/eval/$RUN/$V/eval_log.txt"
done
