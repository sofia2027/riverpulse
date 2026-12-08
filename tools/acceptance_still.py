"""Render the acceptance still: riverpulse, against the same inputs the hand-built
South Africa project used, for the same day.

    python tools/acceptance_still.py

Compare the output with south_africa_river_pulse/docs/south_africa_2025-06-11.png. This
is the gate: the package's look has to stand next to the hand-built film before any
animation machinery is worth building.
"""
from __future__ import annotations

import os
import pathlib
import sys
import time

import riverpulse as rp
from riverpulse import sources
from riverpulse.prepare import prepare as do_prepare

def _reference_project(name: str) -> pathlib.Path:
    """Find a sibling project, wherever this repo happens to be checked out.

    Walk up from this file looking for a directory that contains one called `name`,
    rather than counting levels: counting is how the previous version pointed at
    <projects>/github/ instead of <projects>/ and only worked by falling through to a
    hardcoded path. RIVERPULSE_PROJECTS overrides the search.
    """
    env = os.environ.get("RIVERPULSE_PROJECTS")
    if env:
        candidate = pathlib.Path(env) / name
        if candidate.is_dir():
            return candidate
        raise SystemExit(f"RIVERPULSE_PROJECTS is set, but {candidate} is not there")
    here = pathlib.Path(__file__).resolve()
    tried = []
    for parent in here.parents:
        candidate = parent / name
        tried.append(candidate)
        if candidate.is_dir():
            return candidate
    listed = "\n  ".join(str(t) for t in tried[:6])
    raise SystemExit(
        f"cannot find the {name} project. Looked in:\n  {listed}\n"
        "Set RIVERPULSE_PROJECTS to the folder that holds it.")


REF = _reference_project("south_africa_river_pulse")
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
    # Sofia's own choices, written the way a user of the package would write them.
    labels = rp.labels(
        cities=["Johannesburg", "Cape Town", "Durban", ("Port Elizabeth", "Gqeberha"),
                "Bloemfontein",
                # not in the bundled Natural Earth layer, so give it a position
                rp.Label("Polokwane", 29.45, -23.90)],
        rivers=["Orange", "Vaal", "Limpopo", "Tugela", "Olifants",
                # not in the bundled layer, so give it a position
                rp.Label("Breede", 20.4, -34.2)],
    )
    summer = "Summer rains: the interior and the east fill up"
    winter = "Winter rains: the Western Cape's turn"
    dry = "Dry season: most rivers shrink"
    caption = {1: summer, 2: summer, 3: summer, 4: summer, 11: summer, 12: summer,
               5: winter, 6: winter, 7: winter, 8: winter, 9: dry, 10: dry}
    out = OUT / f"za_{DATE}.png"
    rp.still(p, date=DATE, out=out, labels=labels,
             panel=rp.panel(title="South Africa's River Pulse", caption=caption,
                            credit="(c) 2026 Sofia Lazar"),
             events=[ev])
    print(f"wrote {out}  in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
