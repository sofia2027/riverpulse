"""Render the acceptance still: riverpulse, against the same inputs the hand-built
South Africa project used, for the same day.

    python tools/acceptance_still.py

Compare the output with south_africa_river_pulse/docs/south_africa_2025-06-11.png. This
is the gate: the package's look has to stand next to the hand-built film before any
animation machinery is worth building.
"""
from __future__ import annotations

import pathlib
import sys
import time

import riverpulse as rp
from riverpulse import sources
from riverpulse.prepare import prepare as do_prepare

REF = pathlib.Path.home() / "mnt" / "Programming_projects" / "south_africa_river_pulse"
OUT = pathlib.Path(__file__).resolve().parents[1] / "docs" / "acceptance"
DATE = "2025-06-11"


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    # the same boundary the hand-built project draws: South Africa, Lesotho, Eswatini
    area = rp.area(file=REF / "data" / "geo" / "countries.gpkg", name="South Africa")
    # fill=1.01 reproduces the hand-tuned framing (KM_PER_PX 1.62) so this is a fair look test
    frame = rp.frame(area, size=(1080, 1350), ss=2, fill=1.01)
    print(f"frame: km/px {frame.km_per_px:.3f} (hand-tuned 1.62), "
          f"cx {frame.cx:.0f} cy {frame.cy:.0f} (hand-tuned 548 742)", flush=True)

    sources.import_legacy_terrain(frame, REF / "data" / "za_terrain_z8.bin", zoom=8)
    sources._hydrorivers_zip = lambda code, progress=None: REF / "data" / "HydroRIVERS_v10_af_shp.zip"

    reaches = sources.hydrorivers(area, min_upland=30.0)
    print(f"reaches: {len(reaches):,}", flush=True)
    q, lat, lon, dates = sources.read_glofas(REF / "data" / "glofas_v4_za_2025_daily.nc")
    bundle = sources.Bundle(area, frame, reaches, q, lat, lon, dates,
                            sources._terrain_target(frame, 8), "4_0")

    p = do_prepare(bundle, reference="median", eps=0.2)
    print(p.report.summary(), flush=True)

    ev = rp.event("2025-06-08", "2025-06-24", at=(28.78, -31.59),
                  text="Eastern Cape floods - 9-11 June")
    out = OUT / f"za_{DATE}.png"
    rp.still(p, date=DATE, out=out,
             panel=rp.panel(title="South Africa's River Pulse",
                            credit="(c) 2026 Sofia Lazar"),
             events=[ev])
    print(f"wrote {out}  in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
