"""Airport markers for the website's map section, from OurAirports (https://ourairports.com/data/, public domain).

  curl -o <dir>/airports.csv https://davidmegginson.github.io/ourairports-data/airports.csv
  .venv/bin/python -I src/web/make_airports.py <dir>/airports.csv      -> src/web/static/airports_us.json

Keeps US large and medium airports only: the high-resolution imagery the map counts on (USGS NAIP + orthoimagery,
src/web/map_tiles.py) covers the United States only. The markers are only for finding places; they are not used in
any count or metric.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent / "static/airports_us.json"


def main(src: str) -> None:
    rows = []
    with open(src, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["iso_country"] != "US" or r["type"] not in ("large_airport", "medium_airport"):
                continue
            rows.append({"n": r["name"][:80], "c": r["iata_code"] or r["icao_code"] or r["ident"],
                         "t": "L" if r["type"] == "large_airport" else "M", "m": r["municipality"][:40],
                         "r": r["iso_region"][3:],
                         "lat": round(float(r["latitude_deg"]), 5), "lon": round(float(r["longitude_deg"]), 5)})
    rows.sort(key=lambda r: (r["t"], r["n"]))
    OUT.write_text(json.dumps({"source": "OurAirports (public domain), US large and medium airports",
                               "airports": rows}, separators=(",", ":")))
    print("wrote", OUT, len(rows), "airports,", sum(r["t"] == "L" for r in rows), "large")


if __name__ == "__main__":
    main(sys.argv[1])
