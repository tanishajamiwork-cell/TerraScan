#!/usr/bin/env bash
# Start TerraScan: the three original websites (unchanged) and the hub with the category picker.
# Then open http://127.0.0.1:8100
#
# Project folders (default: the aircraft/, cars/ and ships/ folders of this repo):
REPO="$(cd "$(dirname "$0")/.." && pwd)"
AIRCRAFT_DIR="${AIRCRAFT_DIR:-$REPO/aircraft}"
CARS_DIR="${CARS_DIR:-$REPO/cars}"
SHIPS_DIR="${SHIPS_DIR:-$REPO/ships}"
HUB_PORT="${HUB_PORT:-8100}"
export AIRCRAFT_PORT="${AIRCRAFT_PORT:-8101}" CARS_PORT="${CARS_PORT:-8102}" SHIPS_PORT="${SHIPS_PORT:-8103}"

HERE="$(cd "$(dirname "$0")" && pwd)"
LOGS="$HERE/logs"; mkdir -p "$LOGS"
pids=()
cleanup() { echo; echo "Stopping TerraScan…"; kill "${pids[@]}" 2>/dev/null; wait 2>/dev/null; }
trap cleanup EXIT INT TERM

start_app() {  # name, folder, port
  if [ ! -x "$2/.venv/bin/python" ]; then echo "!! $1: no .venv in $2 - run ./setup.sh first"; return; fi
  ( cd "$2" && exec .venv/bin/python -m uvicorn src.web.app:app --host 127.0.0.1 --port "$3" ) > "$LOGS/$1.log" 2>&1 &
  pids+=($!); echo "   $1 website  -> starting on port $3 (log: logs/$1.log)"
}

echo "TerraScan"
start_app aircraft "$AIRCRAFT_DIR" "$AIRCRAFT_PORT"
start_app cars "$CARS_DIR" "$CARS_PORT"
start_app ships "$SHIPS_DIR" "$SHIPS_PORT"
( cd "$HERE" && exec "$AIRCRAFT_DIR/.venv/bin/python" -m uvicorn hub:app --host 127.0.0.1 --port "$HUB_PORT" ) > "$LOGS/hub.log" 2>&1 &
pids+=($!)
echo
echo "   Open  http://127.0.0.1:$HUB_PORT   (the models load in the background; the home page shows when each is ready)"
echo "   Press Ctrl+C to stop everything."
wait
