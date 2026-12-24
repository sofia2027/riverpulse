"""Render the full South African year as an MP4, from the data already on disk.

    python tools/make_south_africa_film.py                 # run to completion
    python tools/make_south_africa_film.py --deadline 150  # work for 150s, then stop; rerun to continue

Nothing is downloaded. Frames are cached, so an interrupted run picks up where it left off.
The pictures of South Africa in the README are frames of this film.
"""
from __future__ import annotations

import argparse
import os
import pathlib
import sys
import time

import riverpulse as rp
from riverpulse import sources
from riverpulse.prepare import prepare as do_prepare


def _reference_project(name: str) -> pathlib.Path:
    env = os.environ.get("RIVERPULSE_PROJECTS")
    if env:
        return pathlib.Path(env) / name
    for parent in pathlib.Path(__file__).resolve().parents:
        if (parent / name).is_dir():
            return parent / name
    raise SystemExit(f"cannot find {name}; set RIVERPULSE_PROJECTS")


REF = _reference_project("south_africa_river_pulse")
OUT = pathlib.Path(__file__).resolve().parents[1] / "output"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deadline", type=float, default=None,
                    help="seconds to work for before stopping cleanly")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--per-day", type=int, default=2)
    a = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    area = rp.area(country="South Africa")
    frame = rp.frame(area, size=(1080, 1350), ss=2)
    sources.import_legacy_terrain(frame, REF / "data" / "za_terrain_z8.bin", zoom=8)
    sources._hydrorivers_zip = lambda code, progress=None: REF / "data" / "HydroRIVERS_v10_af_shp.zip"

    reaches = sources.hydrorivers(area, min_upland=30.0)
    q, lat, lon, dates = sources.read_glofas(REF / "data" / "glofas_v4_za_2025_daily.nc")
    bundle = sources.Bundle(area, frame, reaches, q, lat, lon, dates,
                            sources._terrain_target(frame, 8), "4_0")
    bundle.year = 2025
    p = do_prepare(bundle)

    summer = "Summer rains: the interior and the east fill up"
    winter = "Winter rains: the Western Cape's turn"
    dry = "Dry season: most rivers shrink"
    caption = {m: summer for m in (1, 2, 3, 4, 11, 12)}
    caption |= {m: winter for m in (5, 6, 7, 8)} | {m: dry for m in (9, 10)}
    out = OUT / "south_africa_river_pulse.mp4"
    try:
        rp.animate(
            p, out, fps=a.fps, per_day=a.per_day, deadline=a.deadline,
            labels=rp.labels(
                cities=["Johannesburg", "Cape Town", "Durban", "Bloemfontein", "East London",
                        ("Port Elizabeth", "Gqeberha"), rp.Label("Polokwane", 29.45, -23.90)],
                rivers=["Orange", "Vaal", "Tugela", rp.Label("Limpopo", 28.9, -22.75),
                        rp.Label("Olifants", 30.6, -24.35), rp.Label("Umzimvubu", 29.0, -30.95),
                        rp.Label("Breede", 20.9, -34.15)]),
            events=[rp.event("2025-06-08", "2025-06-24", at=(28.9, -31.3),
                             text="Eastern Cape floods - 9-11 June")],
            panel=rp.panel(caption=caption, credit="(c) 2026 Sofia Lazar"))
    except TimeoutError as e:
        print(f"  {e}")
        return 2
    print(f"\nwrote {out}  ({out.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
