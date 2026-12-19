#!/usr/bin/env bash
# One-time setup: create a Python environment for each of the three apps and install its requirements.
set -e
cd "$(dirname "$0")"
command -v git-lfs >/dev/null && git lfs pull || echo "Note: install Git LFS (https://git-lfs.com) and run 'git lfs pull' to download the model files."
for p in aircraft cars ships; do
  echo "== $p"
  python3 -m venv "$p/.venv"
  "$p/.venv/bin/pip" install --upgrade pip -q
  if [ -f "$p/requirements.lock.txt" ]; then "$p/.venv/bin/pip" install -q -r "$p/requirements.lock.txt"
  else "$p/.venv/bin/pip" install -q -r "$p/requirements.txt"; fi
done
"aircraft/.venv/bin/pip" install -q fastapi uvicorn httpx
echo "Done. Start TerraScan with:  ./start.sh"
