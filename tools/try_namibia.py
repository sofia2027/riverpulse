"""Run the package end to end on Namibia, using the data already in namibia_river_pulse.

    python tools/try_namibia.py

No credentials and no network: the GloFAS file, the river network and the terrain are the
ones already on disk. This is the arid case the matching fix exists for.
"""
from __future__ import annotations

import os
import pathlib
import time

import riverpulse as rp
from riverpulse import check, sources
from riverpulse.prepare import prepare as do_prepare

def _reference_project(name: str) -> pathlib.Path:
    """Find a sibling project, wherever this repo happens to be checked out.

    The repo lives at <projects>/github/riverpulse, so the hand-built projects are two
    levels up. Resolving it this way rather than from the home directory is what makes
    these scripts run on Windows and on Linux without editing. RIVERPULSE_PROJECTS
    overrides it.
    """
    env = os.environ.get("RIVERPULSE_PROJECTS")
    roots = [pathlib.Path(env)] if env else []
    roots.append(pathlib.Path(__file__).resolve().parents[2])
    roots.append(pathlib.Path.home() / "mnt" / "Programming_projects")
    for root in roots:
        candidate = root / name
        if candidate.is_dir():
            return candidate
    tried = "\n  ".join(str(r / name) for r in roots)
    raise SystemExit(
        f"cannot find the {name} project. Looked in:\n  {tried}\n"
        "Set RIVERPULSE_PROJECTS to the folder that holds it.")


REF = _reference_project("namibia_river_pulse")
OUT = pathlib.Path(__file__).resolve().parents[1] / "docs" / "acceptance"


def main() -> None:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)

    area = rp.area(country="Namibia")
    frame = rp.frame(area, size=(1080, 1350), ss=2)
    print(f"area   : {area}")
    print(f"frame  : {frame.proj.split('+lat_1=')[1][:28]}  km/px {frame.km_per_px:.2f}")

    sources.import_legacy_terrain(frame, REF / "data" / "na_terrain_z8.bin", zoom=8)
    sources._hydrorivers_zip = lambda code, progress=None: REF / "data" / "HydroRIVERS_v10_af_shp.zip"

    reaches = sources.hydrorivers(area, min_upland=30.0)
    q, lat, lon, dates = sources.read_glofas(REF / "data" / "glofas_v4_na_2025_daily.nc")
    print(f"reaches: {len(reaches):,}   days: {len(dates)}  {dates[0]} to {dates[-1]}")

    bundle = sources.Bundle(area, frame, reaches, q, lat, lon, dates,
                            sources._terrain_target(frame, 8), "4_0")
    bundle.year = 2025
    p = do_prepare(bundle)
    print()
    print(p.report.summary())

    out = OUT / "na_2025-03-22.png"
    rp.still(p, date="2025-03-22", out=out,
             panel=rp.panel(credit="(c) 2026 Sofia Lazar"))
    print(f"\nwrote {out.name} in {time.time() - t0:.0f}s\n")

    print(check.report(p, zones=6, basins=3))


if __name__ == "__main__":
    main()
