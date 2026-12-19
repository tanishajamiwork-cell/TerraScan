#!/usr/bin/env bash
# Evaluate one trained run in the fixed order: val (chooses the threshold) first, then each test set once.
#   bash src/eval/eval_all.sh b1_obb      -> results/eval/<run>/*  and  results/eval/<run>/eval_log.txt
set -euo pipefail
cd "$(dirname "$0")/../.."
RUN="$1"
PY=.venv/bin/python
mkdir -p "results/eval/$RUN"
{
  $PY src/eval/evaluate_scenes.py --run "$RUN" --split val
  $PY src/eval/evaluate_scenes.py --run "$RUN" --split test
  if [[ "$RUN" != *hbb* ]]; then $PY src/eval/evaluate_scenes.py --run "$RUN" --split test --geometry hbb; fi
  $PY src/eval/evaluate_scenes.py --run "$RUN" --split cowc
  $PY src/eval/evaluate_scenes.py --run "$RUN" --split pucpr
  $PY src/eval/carpk_scale.py --run "$RUN"
} 2>&1 | tr '\r' '\n' | grep -Ev "^[a-z_]+: [0-9]+/[0-9]+ scenes$" | tee "results/eval/$RUN/eval_log.txt"
