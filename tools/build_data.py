"""Build the small reference layers bundled with riverpulse.

    python tools/build_data.py

Sources are Natural Earth (public domain), taken from the nvkelso/natural-earth-vector
mirror so the build is reproducible. Only the columns the package actually uses are kept,
which is what holds the bundled data inside its size budget.
"""
from __future__ import annotations

import pathlib
import sys

import geopandas as gpd

OUT = pathlib.Path(__file__).resolve().parents[1] / "src" / "riverpulse" / "data"
BASE = "https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson"

LAYERS = {
    "ne_countries.gpkg": ("ne_50m_admin_0_countries.geojson",
                          ["NAME", "NAME_LONG", "ISO_A2", "CONTINENT"]),
    "ne_places.gpkg": ("ne_50m_populated_places.geojson", ["NAME", "POP_MAX"]),
    # 10m, not 50m: the 50m layer has three named rivers in all of South Africa.
    "ne_rivers.gpkg": ("ne_10m_rivers_lake_centerlines.geojson", ["name"]),
}


def build(only: str | None = None) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for target, (src, cols) in LAYERS.items():
        if only and only not in target:
            continue
        g = gpd.read_file(f"{BASE}/{src}")
        keep = [c for c in cols if c in g.columns] + ["geometry"]
        g = g[keep].to_crs(4326)
        if "rivers" in target:
            # These lines are only used to place a label and to test intersection, never
            # drawn, so about a kilometre of tolerance costs nothing and the 10m layer
            # drops from 5.2 MB to something that belongs inside a wheel.
            g = g.set_geometry(g.geometry.simplify(0.02))
        # GPKG appends by default, so a rebuild on top of an existing file keeps the old
        # layer and the result is several times larger than it should be.
        (OUT / target).unlink(missing_ok=True)
        g.to_file(OUT / target, driver="GPKG", layer=target.split(".")[0])
        size = (OUT / target).stat().st_size / 1e6
        print(f"  {target}: {len(g):,} features, {size:.2f} MB")


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else None)
