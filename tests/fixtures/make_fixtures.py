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
    hydrorivers_zip()
    print("  fixtures written to", HERE)



def hydrorivers_zip() -> None:
    """A tiny stand-in for HydroRIVERS_v10_af_shp.zip, with the real column names.

    One main stem running west to the coast plus two tributaries. DIS_AV_CMS is zeroed on
    the lower main stem, which is what HydroRIVERS really does for the lower Ugab and the
    Kuiseb's outlet and is the case the matching fix exists for.
    """
    import shutil
    import zipfile

    import numpy as np
    from shapely.geometry import LineString

    rows, rid = [], 1
    n_main = 20
    lons = np.linspace(18.5, 12.5, n_main + 1)
    lats = np.linspace(-22.0, -22.5, n_main + 1)
    main_ids = list(range(1, n_main + 1))
    for i in range(n_main):
        upland = float(100 * (1.9 ** (i / 2.2)))
        # the lower half of the stem has no usable long-term mean, as in the real data
        dis = 0.0 if upland > 10_000 else round(upland / 900.0, 3)
        rows.append(dict(HYRIV_ID=rid, NEXT_DOWN=(rid + 1) if i < n_main - 1 else 0,
                         MAIN_RIV=1, UPLAND_SKM=round(upland, 1), DIS_AV_CMS=dis,
                         LENGTH_KM=32.0, ENDORHEIC=0,
                         geometry=LineString([(lons[i], lats[i]), (lons[i + 1], lats[i + 1])])))
        rid += 1
    for t, (lon0, lat0, join) in enumerate([(17.8, -21.2, 6), (15.6, -23.4, 12)]):
        for k in range(5):
            f = k / 5.0
            nxt = rid + 1 if k < 4 else main_ids[join]
            rows.append(dict(HYRIV_ID=rid, NEXT_DOWN=nxt, MAIN_RIV=1,
                             UPLAND_SKM=round(120 * (1.6 ** k), 1),
                             DIS_AV_CMS=round(0.12 * (1.6 ** k), 3), LENGTH_KM=28.0, ENDORHEIC=0,
                             geometry=LineString([
                                 (lon0 + f * 0.6, lat0 - f * 0.5),
                                 (lon0 + (f + 0.2) * 0.6, lat0 - (f + 0.2) * 0.5)])))
            rid += 1

    stage = HERE / "_hr"
    stage.mkdir(exist_ok=True)
    inner = stage / "HydroRIVERS_v10_af_shp"
    inner.mkdir(exist_ok=True)
    gpd.GeoDataFrame(rows, crs=4326).to_file(inner / "HydroRIVERS_v10_af.shp",
                                             driver="ESRI Shapefile")
    with zipfile.ZipFile(HERE / "HydroRIVERS_v10_af_shp.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(inner.iterdir()):
            z.write(f, f"HydroRIVERS_v10_af_shp/{f.name}")
    shutil.rmtree(stage)
    print(f"  hydrorivers fixture: {len(rows)} reaches")

if __name__ == "__main__":
    main()
