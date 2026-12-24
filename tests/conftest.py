"""Shared test helpers. No downloaded data and no GloFAS data anywhere in here."""
from __future__ import annotations

import math
import pathlib
import zipfile

import numpy as np
import pytest
from shapely.geometry import Polygon

import riverpulse

FIX = pathlib.Path(__file__).resolve().parent / "fixtures"


def area_from_bbox(bbox, name="test"):
    """An Area covering a lon/lat box, without touching the bundled country layer."""
    w, s, e, n = bbox
    return riverpulse.Area(name=name, geometry=Polygon([(w, s), (e, s), (e, n), (w, n)]),
                           continent_code="af")


def parse_proj(proj: str) -> dict:
    out = {}
    for tok in proj.split():
        if tok.startswith("+") and "=" in tok:
            k, v = tok[1:].split("=", 1)
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def densified_outline(bbox, n=200):
    """Points around a lon/lat box, dense enough to capture curved parallels."""
    w, s, e, n_ = bbox
    lons = np.linspace(w, e, n)
    lats = np.linspace(s, n_, n)
    x = np.concatenate([lons, np.full(n, e), lons[::-1], np.full(n, w)])
    y = np.concatenate([np.full(n, s), lats, np.full(n, n_), lats[::-1]])
    return x, y


def corners_in_px(frame, bbox):
    """The box outline in final-size pixel coordinates."""
    lon, lat = densified_outline(bbox)
    x, y = frame.transformer().transform(lon, lat)
    px, py = frame.to_px(x, y, ss=1)
    return np.asarray(px), np.asarray(py)


def frame_of(size):
    return riverpulse.frame(area_from_bbox((15.5, -35.2, 33.5, -21.5)), size=size)


@pytest.fixture
def fixtures():
    return FIX


def write_synthetic_glofas(path, start="2025-01-02", n_days=3, with_nan=False,
                           var_name="avg_dis", bbox=(11.4, -29.3, 25.9, -16.4), step=0.05,
                           name="synthetic.nc"):
    """A small netCDF shaped like a GloFAS file. Contains no GloFAS data.

    GloFAS dates its 24-hour means by the end of the window, so `valid_time` here starts a
    day after the day the values describe, exactly as the real files do.
    """
    import xarray as xr

    w, s, e, n = bbox
    lat = np.arange(n, s, -step)
    lon = np.arange(w, e, step)
    rng = np.random.default_rng(0)
    q = rng.gamma(1.5, 2.0, (n_days, lat.size, lon.size)).astype("float32")
    if with_nan:
        q[0, 0, 0] = np.nan
    times = np.datetime64(start) + np.arange(n_days).astype("timedelta64[D]")
    ds = xr.Dataset({var_name: (("valid_time", "latitude", "longitude"), q)},
                    coords={"valid_time": times, "latitude": lat, "longitude": lon})
    # Decide by suffix, not by is_dir(): the directory often does not exist yet, and an
    # is_dir() check on a missing directory silently turns it into a file path.
    out = pathlib.Path(path)
    if out.suffix != ".nc":
        out = out / name
    out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out)
    return out


def write_synthetic_glofas_at(path, **kw):
    return write_synthetic_glofas(pathlib.Path(path), **kw)


HR_ZIP = FIX / "HydroRIVERS_v10_af_shp.zip"


def river_file(tmp_path, reaches):
    """A HydroRIVERS archive holding only these reaches: (id, next id, lon0, lat0, lon1, lat1)."""
    import geopandas as gpd
    from shapely.geometry import LineString
    folder = tmp_path / "HydroRIVERS_v10_af_shp"
    folder.mkdir()
    gpd.GeoDataFrame(
        [dict(HYRIV_ID=i, NEXT_DOWN=nxt, MAIN_RIV=reaches[-1][0], UPLAND_SKM=5000.0 + i,
              DIS_AV_CMS=9.0, LENGTH_KM=30.0, ENDORHEIC=0,
              geometry=LineString([(x0, y0), (x1, y1)]))
         for i, nxt, x0, y0, x1, y1 in reaches],
        crs=4326).to_file(folder / "HydroRIVERS_v10_af.shp", driver="ESRI Shapefile")
    out = tmp_path / "HydroRIVERS_v10_af_shp.zip"
    with zipfile.ZipFile(out, "w") as z:
        for f in folder.iterdir():
            z.write(f, f"HydroRIVERS_v10_af_shp/{f.name}")
    return out


def fake_terrarium_tile(z, x, y, value=1000.0):
    """A 256x256 terrarium RGB tile encoding a constant elevation."""
    v = value + 32768.0
    r = int(v // 256) % 256
    g = int(v - r * 256) % 256
    b = int(round((v - int(v)) * 256)) % 256
    t = np.zeros((256, 256, 3), dtype=np.uint8)
    t[..., 0], t[..., 1], t[..., 2] = r, g, b
    return t


def small_frame(size=(120, 150)):
    """A tiny frame over the fixture river network, cheap enough to rasterise in tests."""
    return riverpulse.frame(area_from_bbox((12.4, -23.6, 18.6, -21.0)), size=size, ss=1)


def write_legacy_terrain_bin(path, nx=1, ny=1, z=4, x0=8, y0=9):
    """The custom .bin the eighteen hand-built projects wrote: JSON header, then int16."""
    import json
    head = json.dumps(dict(z=z, x0=x0, y0=y0, nx=nx, ny=ny)).encode().ljust(256, b" ")
    dem = np.full((ny * 256, nx * 256), 1000, dtype=np.int16)
    out = pathlib.Path(path)
    if out.suffix != ".bin":
        out = out / "legacy_terrain.bin"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(head + dem.tobytes())
    return out


# ---------------------------------------------------------------- matching helpers
#
# A synthetic grid with one wet channel column and dry cells either side, plus reaches
# placed on it. No GloFAS data is needed.

GRID_LAT0, GRID_LON0, GRID_STEP, GRID_N = -22.0, 15.0, 0.05, 11
CHANNEL_COL = 5


class Grid:
    def __init__(self, q):
        self.q = q
        self.lat = GRID_LAT0 - np.arange(GRID_N) * GRID_STEP
        self.lon = GRID_LON0 + np.arange(GRID_N) * GRID_STEP

    def mean_at(self, flat_index):
        return float(self.q.mean(0).ravel()[flat_index])


def grid_with_channel(mean=10.0, dry=0.002, days=120, col=CHANNEL_COL):
    q = np.full((days, GRID_N, GRID_N), dry, dtype=np.float32)
    q[:, :, col] = mean
    return Grid(q)


def grid_with_distant_channel(offset_cells=5, mean=10.0, dry=0.002):
    return grid_with_channel(mean=mean, dry=dry, col=CHANNEL_COL + offset_cells)


def empty_grid(days=120):
    return Grid(np.zeros((days, GRID_N, GRID_N), dtype=np.float32))


def reach(dis_av=1.0, upland=1000.0, row=5, col=CHANNEL_COL, rid=1):
    """One reach whose midpoint sits on a given grid cell."""
    import geopandas as gpd
    from shapely.geometry import LineString

    lon = GRID_LON0 + col * GRID_STEP
    lat = GRID_LAT0 - row * GRID_STEP
    geom = LineString([(lon - 0.01, lat), (lon + 0.01, lat)])
    return gpd.GeoDataFrame(
        [dict(HYRIV_ID=rid, NEXT_DOWN=0, MAIN_RIV=1, UPLAND_SKM=float(upland),
              DIS_AV_CMS=float(dis_av), LENGTH_KM=10.0, ENDORHEIC=0, geometry=geom)],
        crs=4326)


def reaches(n=3, **kw):
    import pandas as pd
    import geopandas as gpd
    parts = [reach(row=2 + i, rid=i + 1, **kw) for i in range(n)]
    return gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs=4326)


def match_on(grid, rs, **kw):
    from riverpulse.prepare import match_cells
    return match_cells(rs, grid.q, grid.lat, grid.lon, **kw)


def series_for(rs, grid, **kw):
    from riverpulse.prepare import match_cells, series_from_cells
    cells, rep = match_cells(rs, grid.q, grid.lat, grid.lon, **kw)
    return series_from_cells(rs, grid.q, cells, rep, **kw), rep


def grid_custom(cells, days=120, dry=0.002, n=GRID_N, dlat=GRID_STEP, dlon=GRID_STEP,
                ascending=False):
    """A grid with specific (row, col) -> mean values, everything else `dry`."""
    q = np.full((days, n, n), dry, dtype=np.float32)
    for (r, c), v in cells.items():
        q[:, r, c] = v
    g = Grid.__new__(Grid)
    g.q = q
    g.lat = (GRID_LAT0 - n * dlat + np.arange(n) * dlat) if ascending \
        else (GRID_LAT0 - np.arange(n) * dlat)
    g.lon = GRID_LON0 + np.arange(n) * dlon
    return g


def reach_at(lon, lat, dis_av=0.0, upland=1000.0, rid=1):
    import geopandas as gpd
    from shapely.geometry import LineString
    return gpd.GeoDataFrame(
        [dict(HYRIV_ID=rid, NEXT_DOWN=0, MAIN_RIV=1, UPLAND_SKM=float(upland),
              DIS_AV_CMS=float(dis_av), LENGTH_KM=10.0, ENDORHEIC=0,
              geometry=LineString([(lon - 0.005, lat), (lon + 0.005, lat)]))], crs=4326)


def fixture_reaches():
    import geopandas as gpd
    return gpd.read_file(f"zip://{HR_ZIP}!HydroRIVERS_v10_af_shp/HydroRIVERS_v10_af.shp")


def prepared(q=None, reference="median", eps=0.2, n_days=365, size=(120, 150),
             bbox=(12.4, -23.6, 18.6, -21.0)):
    """A Prepared built straight from synthetic parts, without fetching anything."""
    from riverpulse.prepare import Prepared, build_segments
    from riverpulse.prepare import MatchReport

    rs = fixture_reaches()
    f = riverpulse.frame(area_from_bbox(bbox), size=size, ss=1)
    if q is None:
        rng = np.random.default_rng(1)
        q = rng.gamma(1.4, 3.0, (len(rs), n_days)).astype(np.float32)
    q = np.asarray(q, dtype=np.float32)
    rs = rs.iloc[:q.shape[0]].reset_index(drop=True)
    dates = [str(d) for d in (np.datetime64("2025-01-01") +
                              np.arange(q.shape[1]).astype("timedelta64[D]"))]
    rep = MatchReport(n_reaches=len(rs), n_no_target=0, n_snapped=0, n_rescaled=0, n_dead=0)
    seg = build_segments(rs, f)
    return Prepared(q=q, dates=dates, reaches=rs, frame=f, report=rep,
                    reference=reference, eps=eps, **seg)


def prepared_with_one_flood_day(day=10, size=(120, 150)):
    rs = fixture_reaches()
    q = np.full((len(rs), 30), 0.5, dtype=np.float32)
    q[:, day] = 400.0
    return prepared(q=q, size=size)


def stub_all_downloads(monkeypatch, tmp_path, bbox=(11.4, -29.3, 25.9, -16.4)):
    """Point every network call at local fixtures. No GloFAS data, no HTTP."""
    from riverpulse import sources
    monkeypatch.setenv("RIVERPULSE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(sources, "_hydrorivers_zip", lambda code, progress=None: HR_ZIP)
    monkeypatch.setattr(sources, "_tile", fake_terrarium_tile)
    nc = write_synthetic_glofas(tmp_path, n_days=6, bbox=bbox, name="stub.nc")
    monkeypatch.setattr(sources, "glofas", lambda *a, **k: nc)


MERC_R = 6378137.0


def merc_y(lat):
    return MERC_R * np.log(np.tan(np.pi / 4 + np.radians(lat) / 2))


def gradient_tile(z, x, y):
    """A tile whose elevation encodes its own global pixel row.

    Terrarium rows are uniform in web-Mercator y, not in latitude. A constant-valued tile
    cannot tell the two apart; this one can, so a georeferencing mistake shows up as an
    elevation read at the wrong row.
    """
    rows = (y * 256 + np.arange(256)).astype(np.float64)
    v = rows + 32768.0
    t = np.zeros((256, 256, 3), dtype=np.uint8)
    t[..., 0] = (v // 256).astype(np.uint8)[:, None]
    t[..., 1] = (v % 256).astype(np.uint8)[:, None]
    return t
