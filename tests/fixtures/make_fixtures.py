"""Build the test fixtures. No downloaded data: every geometry is constructed here.

    python tests/fixtures/make_fixtures.py
"""
from __future__ import annotations

import pathlib

import geopandas as gpd
from shapely.geometry import Polygon

HERE = pathlib.Path(__file__).resolve().parent


def box(w, s, e, n):
    return Polygon([(w, s), (e, s), (e, n), (w, n)])


def main() -> None:
    gpd.GeoDataFrame({"id": [1, 2]},
                     geometry=[box(18.0, -29.0, 19.0, -28.0), box(20.5, -29.0, 21.5, -28.0)],
                     crs=4326).to_file(HERE / "two_basins.geojson", driver="GeoJSON")

    gpd.GeoDataFrame({"id": [1]}, geometry=[box(18.0, -29.0, 19.0, -28.0)], crs=4326) \
        .to_crs(32733).to_file(HERE / "basin_utm33s.gpkg", driver="GPKG")

    # A GeoJSON is defined to be EPSG:4326 even with no `crs` member, so geopandas always
    # reports a CRS for one. A shapefile with its .prj removed is genuinely CRS-less, which
    # is the case the package has to refuse rather than silently misplace.
    gpd.GeoDataFrame({"id": [1]}, geometry=[box(18.0, -29.0, 19.0, -28.0)], crs=4326) \
        .to_file(HERE / "basin_nocrs.shp", driver="ESRI Shapefile")
    (HERE / "basin_nocrs.prj").unlink(missing_ok=True)

    gpd.GeoDataFrame({"id": [1]}, geometry=[box(27.95, -26.25, 28.05, -26.15)], crs=4326) \
        .to_file(HERE / "tiny_catchment.geojson", driver="GeoJSON")
    print("  fixtures written to", HERE)


if __name__ == "__main__":
    main()
