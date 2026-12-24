"""Render the full Namibia year as an MP4, from the data already on disk.

    python tools/make_namibia_film.py                 # run to completion
    python tools/make_namibia_film.py --deadline 150  # work for 150s, then stop; rerun to continue

Nothing is downloaded. Frames are cached, so an interrupted run picks up where it left off.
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


REF = _reference_project("namibia_river_pulse")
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
    area = rp.area(country="Namibia")
    frame = rp.frame(area, size=(1080, 1350), ss=2)
    sources.import_legacy_terrain(frame, REF / "data" / "na_terrain_z8.bin", zoom=8)
    sources._hydrorivers_zip = lambda code, progress=None: REF / "data" / "HydroRIVERS_v10_af_shp.zip"

    reaches = sources.hydrorivers(area, min_upland=30.0)
    q, lat, lon, dates = sources.read_glofas(REF / "data" / "glofas_v4_na_2025_daily.nc")
    bundle = sources.Bundle(area, frame, reaches, q, lat, lon, dates,
                            sources._terrain_target(frame, 8), "4_0")
    bundle.year = 2025
    p = do_prepare(bundle)

    summer = "Summer rains: the interior and the north fill up"
    winter = "Winter dry season: the ephemeral rivers stop"
    out = OUT / "namibia_river_pulse.mp4"
    try:
        rp.animate(
            p, out, fps=a.fps, per_day=a.per_day, deadline=a.deadline,
            labels=rp.labels(
                cities=["Windhoek", "Walvis Bay", "Swakopmund", "Lüderitz", "Keetmanshoop",
                        "Otjiwarongo", "Grootfontein"],
                rivers=[("Cunene", "Kunene"), "Okavango", "Orange", rp.Label("Kuiseb", 15.6, -23.3),
                        rp.Label("Swakop", 16.3, -22.55), rp.Label("Ugab", 14.0, -21.1)]),
            panel=rp.panel(caption={m: (summer if m in (1, 2, 3, 4, 11, 12) else winter)
                                    for m in range(1, 13)},
                           credit="(c) 2026 Sofia Lazar"))
    except TimeoutError as e:
        print(f"  {e}")
        return 2
    print(f"\nwrote {out}  ({out.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
