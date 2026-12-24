"""Fetching the three inputs: GloFAS discharge, the river network, and terrain.

Only `riverpulse.fetch()` is public; everything here is the machinery behind it.

Two details of the GloFAS product bite everyone who uses it, and both are handled here.
The request keys are not the obvious ones -- the variable is
`average_river_discharge_in_the_last_24_hours` and the window is `[north, west, south,
east]`. And `valid_time` labels each 24-hour mean with the end of its window, so the
values dated 2 January describe 1 January; reading shifts them back a day.
"""
from __future__ import annotations

import functools
import pathlib
import re
import time

import numpy as np

from . import cache
from .area import Area
from .progress import report

FIRST_YEAR = 1979           # GloFAS-ERA5 reanalysis starts here
REQUEST_PAD_DEG = 0.15      # ~3 cells, so reaches on the edge still have a cell to match
VARIABLE = "average_river_discharge_in_the_last_24_hours"
DATASET = "cems-glofas-historical"


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_") or "area"


def glofas_request(area: Area, year: int, months=None, system_version: str = "4_0") -> dict:
    """The CDS request for one year over one area.

    Every constant here is pinned deliberately. `system_version` defaults to 4_0 so results
    stay comparable with work already done; GloFAS v5.0 exists and is untested here.
    """
    year = int(year)
    if year < FIRST_YEAR:
        raise ValueError(
            f"GloFAS reanalysis starts in {FIRST_YEAR}, so {year} is not available. "
            "Earlier floods can only be compared against gauge records."
        )
    months = list(range(1, 13)) if months is None else [int(m) for m in months]
    # Pad the window: CDS returns the cells whose centres fall inside it, so an unpadded
    # request leaves reaches within a couple of kilometres of the edge with no cell, and
    # match_cells then refuses the very grid fetch() just chose.
    w, s, e, n = area.bbox
    w, s, e, n = w - REQUEST_PAD_DEG, s - REQUEST_PAD_DEG, e + REQUEST_PAD_DEG, n + REQUEST_PAD_DEG
    return {
        "system_version": [f"version_{system_version}"],
        "hydrological_model": ["lisflood"],
        "product_type": ["consolidated"],
        "timespan": ["time_mean"],
        "variable": [VARIABLE],
        "year": [str(year)],
        "month": [f"{m:02d}" for m in months],
        "day": [f"{d:02d}" for d in range(1, 32)],
        "data_format": "netcdf",
        "download_format": "unarchived",
        "area": [n, w, s, e],
    }


def _glofas_target(area: Area, year: int, months, system_version: str) -> pathlib.Path:
    """Cache path for one request.

    Keyed on the window and the months, not just the area's name. Two different areas can
    share a name -- a country and a basin file both called "namibia" -- and a cheap
    two-month trial run must not be served back as if it were the whole year.
    """
    import hashlib
    w, s, e, n = (round(v, 3) for v in area.bbox)
    ms = "all" if months is None else ",".join(str(int(m)) for m in sorted(months))
    sig = f"{w}|{s}|{e}|{n}|{int(year)}|{ms}|{system_version}|{VARIABLE}"
    digest = hashlib.sha1(sig.encode()).hexdigest()[:12]
    return cache.subdir("glofas") / f"{_slug(area.name)}_{int(year)}_{digest}.nc"


def _sent_before(url: str, key: str, request: dict) -> str | None:
    """The id of this same request, if the account sent it earlier and it is of use still."""
    from ecmwf.datastores import Client
    from requests import HTTPError, RequestException

    store = Client(url=url, key=key, maximum_tries=1)
    try:
        jobs = store.get_jobs(limit=20, sortby="-created",
                              status=["accepted", "running", "successful"]).json["jobs"]
        for job in jobs:
            if job["processID"] != DATASET:
                continue
            found = store.get_remote(job["jobID"])
            if found.request != request:
                continue
            try:
                if job["status"] == "successful":
                    found.get_results()
            except HTTPError:           # results are kept for some days only
                continue
            return job["jobID"]
    except RequestException:            # then ask for it afresh, which says what is wrong
        pass
    return None


def _was_deleted(problem: Exception) -> bool:
    """Whether Copernicus stopped knowing the request while riverpulse waited for it."""
    answer = getattr(problem, "response", None)
    if answer is None:
        return str(problem) in ("API state 'deleted'", "API state 'dismissed'")
    return answer.status_code == 404 and "/jobs/" in answer.url


def _retrieve(request: dict, target: pathlib.Path) -> None:
    """Get one file from the data store. Replaced in tests; the only call to Copernicus.

    The queue there can take more than an hour. A request that was sent by a session that
    has ended since is picked up where it is, instead of waiting at the back of the queue.
    One that is stuck has to be deleted on the website, and is then sent afresh.
    """
    import cdsapi
    from requests import HTTPError

    from .auth import credentials

    url, key = credentials()
    store = cdsapi.Client(url=url, key=key).client
    earlier = _sent_before(url, key, request)
    part = target.with_suffix(".part")
    try:
        job = store.get_remote(earlier) if earlier else store.submit(DATASET, request)
        job.download(str(part))
    except (HTTPError, RuntimeError) as problem:
        if _was_deleted(problem):
            raise RuntimeError("The request was deleted at Copernicus before its data was ready. "
                               "Run this again to send a new one.") from problem
        raise
    part.replace(target)


def glofas(area: Area, year: int, months=None, system_version: str = "4_0",
           progress=None) -> pathlib.Path:
    """The GloFAS file for this area and year, downloading it only if it is not cached."""
    request = glofas_request(area, year, months=months, system_version=system_version)
    target = _glofas_target(area, year, months, system_version)
    if target.exists():
        return target
    with report(f"GloFAS {year} (the queue can be slow)", total=1, progress=progress) as r:
        _retrieve(request, target)
        r.update()
    return target


def read_glofas(path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """(discharge, latitudes, longitudes, dates) with the 24-hour window shifted back."""
    import xarray as xr

    with xr.open_dataset(path) as ds:
        if VARIABLE in ds:
            name = VARIABLE
        elif "avg_dis" in ds:
            name = "avg_dis"
        else:
            cand = [v for v in ds.data_vars if ds[v].ndim == 3]
            if not cand:
                raise ValueError(f"no 3-D variable in {path}; it holds {list(ds.data_vars)}")
            name = cand[0]
        q = np.nan_to_num(ds[name].values.astype(np.float32), nan=0.0)
        lat = ds["latitude"].values
        lon = ds["longitude"].values
        tname = "valid_time" if "valid_time" in ds.coords else "time"
        shifted = (ds[tname].values - np.timedelta64(1, "D")).astype("datetime64[D]")
    # A partial or gappy download silently compresses time in the animation, because
    # frames are mapped onto the index rather than onto the calendar.
    if len(shifted) > 1:
        step = np.diff(shifted).astype("timedelta64[D]").astype(int)
        bad = np.nonzero(step != 1)[0]
        if len(bad):
            where = ", ".join(f"{shifted[i]} -> {shifted[i + 1]}" for i in bad[:4])
            raise ValueError(
                f"{pathlib.Path(path).name} has a gap in its dates ({where}). The download "
                "is incomplete, or the year is not fully in the consolidated product yet.")
    return q, lat, lon, [str(d) for d in shifted]


# ---------------------------------------------------------------- river network

HYDRORIVERS_URL = "https://data.hydrosheds.org/file/HydroRIVERS/HydroRIVERS_v10_{code}_shp.zip"
REACH_CEILING = 80_000      # above this a frame is unreadable and the renderer crawls
_UPLAND_COLS = ("HYRIV_ID", "NEXT_DOWN", "MAIN_RIV", "UPLAND_SKM",
                "DIS_AV_CMS", "LENGTH_KM", "ENDORHEIC")


def default_min_upland(area: Area) -> float:
    """A sensible smallest catchment to draw, scaled to how much ground the map covers.

    The hand-built projects vary this by a factor of 33 -- 30 km2 for South Africa, 1,000
    for the USA -- because a continental map drawn down to 30 km2 is a grey smear. This
    interpolates on the log of the area and clips to the range those projects used.
    """
    w, s, e, n = area.bbox
    km2 = max(abs(e - w) * abs(n - s) * 111.32 * 110.6, 1.0)
    lo_km2, hi_km2 = 1e3, 1e7
    lo_up, hi_up = 10.0, 1000.0
    t = (np.log10(km2) - np.log10(lo_km2)) / (np.log10(hi_km2) - np.log10(lo_km2))
    return float(np.clip(lo_up * (hi_up / lo_up) ** np.clip(t, 0.0, 1.0), lo_up, 2000.0))


def _tls_help(host: str, what: str, extra: str = "") -> RuntimeError:
    """The message to raise when TLS verification fails, which on a corporate network
    usually means an inspecting proxy rather than anything wrong with the server."""
    return RuntimeError(
        f"could not verify the TLS certificate for {host}.\n"
        "On a corporate network this normally means traffic is inspected by a proxy that "
        "re-signs it with an internal certificate authority Python does not know about. "
        "Two ways through, neither of which weakens verification:\n"
        "  1. Point Python at your organisation's CA bundle:\n"
        "       setx REQUESTS_CA_BUNDLE C:\\path\\to\\corporate-ca.pem   (Windows)\n"
        "       export REQUESTS_CA_BUNDLE=/path/to/corporate-ca.pem       (macOS, Linux)\n"
        "     Your IT team can export it; `pip install pip-system-certs` often fixes it "
        "too, by making Python trust the system certificate store.\n"
        f"  2. {extra}" if extra else
        f"could not verify the TLS certificate for {host} while fetching {what}.")


PAUSES = (0, 1, 3, 9)       # seconds before each try of a download


def _insist(download, what: str, host: str, other_way: str):
    """The result of `download()`, which is tried again when the connection fails on the way."""
    from requests import exceptions as no

    for pause in PAUSES:
        time.sleep(pause)
        try:
            return download()
        except no.SSLError:
            raise _tls_help(host, what, other_way) from None
        except (no.ConnectionError, no.Timeout, no.ChunkedEncodingError) as e:
            why = type(e).__name__
        except no.HTTPError as e:
            if e.response.status_code < 500:
                raise
            why = f"error {e.response.status_code}"
    raise RuntimeError(f"{what} did not arrive from {host} ({why}), after {len(PAUSES)} tries. "
                       "Check your internet connection and run this again.")


def _hydrorivers_search_dirs() -> list[pathlib.Path]:
    """Folders to look in for an already-downloaded HydroRIVERS archive."""
    import os
    raw = os.environ.get("RIVERPULSE_HYDRORIVERS", "")
    return [pathlib.Path(x).expanduser() for x in raw.split(os.pathsep) if x.strip()]


def _hydrorivers_zip(code: str, progress=None) -> pathlib.Path:
    """The HydroRIVERS archive for one region, downloaded once (about 108 MB).

    Looked for in the cache first, then in any folder named by RIVERPULSE_HYDRORIVERS,
    then downloaded. The second step matters on a locked-down network, and for anyone who
    already has the file from other work -- it is 108 MB and it never changes.
    """
    import requests

    name = f"HydroRIVERS_v10_{code}_shp.zip"
    target = cache.subdir("hydrorivers") / name
    if target.exists():
        return target
    for d in _hydrorivers_search_dirs():
        candidate = d / name
        if candidate.is_file():
            return candidate
    url = HYDRORIVERS_URL.format(code=code)

    def download() -> pathlib.Path:
        with requests.get(url, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            total = int(resp.headers.get("content-length", 0)) // (1 << 20) or None
            with report(f"HydroRIVERS {code} (~108 MB, once)", total=total, progress=progress) as r:
                tmp = target.with_suffix(".part")
                with open(tmp, "wb") as fh:
                    for chunk in resp.iter_content(1 << 20):
                        fh.write(chunk)
                        r.update()
                tmp.replace(target)
        return target

    return _insist(
        download, "the river network", "data.hydrosheds.org",
        "Or download it yourself and point riverpulse at it, which avoids the "
        f"transfer entirely if you already have it:\n"
        f"       {url}\n"
        "       setx RIVERPULSE_HYDRORIVERS C:\\folder\\holding\\the\\zip\n"
        "     Several folders can be listed, separated the way PATH is.")


def _next_on_the_map(r, near) -> list[int]:
    """The next reach downstream, looking across the border until the river comes back.

    A border river crosses the drawn border again and again, because the two never agree
    exactly. Without this every crossing counts as water leaving the area: 25 times for the
    Orange in Namibia, which made the country's total four times too high.
    """
    here = set(r.HYRIV_ID.astype(int))
    onward = dict(zip(near.HYRIV_ID.astype(int), near.NEXT_DOWN.astype(int)))

    def follow(first: int) -> int:
        k = first
        while k and k not in here:
            k = onward.get(k, 0)
        return k or first

    return [follow(k) for k in r.NEXT_DOWN.astype(int)]


def _lines(geom):
    """The lines of a shape. A river that touches a border without crossing it is a point there."""
    from shapely.geometry import MultiLineString

    if geom.geom_type != "GeometryCollection":
        return geom
    return MultiLineString([g for g in geom.geoms if g.geom_type == "LineString"])


def hydrorivers(area: Area, min_upland: float | None = None, progress=None):
    """The reaches inside an area, as a GeoDataFrame in EPSG:4326.

    NEXT_DOWN is the next reach inside the area: a river that crosses the border and comes
    back carries on where it re-enters.
    """
    import geopandas as gpd

    code = area.continent_code
    min_upland = default_min_upland(area) if min_upland is None else float(min_upland)
    zip_path = _hydrorivers_zip(code, progress=progress)
    inner = f"HydroRIVERS_v10_{code}_shp/HydroRIVERS_v10_{code}.shp"
    w, s, e, n = area.bbox
    pad = 0.5           # degrees, to follow a border river that strays outside the box
    near = gpd.read_file(f"zip://{zip_path}!{inner}", bbox=(w - pad, s - pad, e + pad, n + pad))
    r = near[near.UPLAND_SKM >= min_upland]
    if len(r):
        r = r[r.intersects(area.geometry)].copy()
        r["geometry"] = [_lines(g) for g in r.geometry.intersection(area.geometry)]
        r = r[[g.length > 0 for g in r.geometry]]
    if not len(r):
        raise ValueError(
            f"no river reaches of at least {min_upland:g} km2 in {area.name!r}, looking in "
            f"the HydroRIVERS file {code!r}. "
            "Lower min_upland, or check the area covers a drainage network."
        )
    if len(r) > REACH_CEILING:
        raise ValueError(
            f"{len(r):,} reaches in {area.name!r} is above riverpulse's ceiling of "
            f"{REACH_CEILING:,}; the frame would be unreadable and the render very slow. "
            f"Raise min_upland (currently {min_upland:g} km2) or use a smaller area."
        )
    missing = [c for c in _UPLAND_COLS if c not in r.columns]
    if missing:
        raise ValueError(f"HydroRIVERS file is missing columns {missing}")
    r["NEXT_DOWN"] = _next_on_the_map(r, near)
    return r.reset_index(drop=True)


# ---------------------------------------------------------------- terrain

TILE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"


def _padded_bbox(frame_obj):
    """The frame's area, with a margin so the hillshade does not stop at the frame edge."""
    w, s, e, n = frame_obj.area.bbox
    pad = 0.15 * max(e - w, n - s)
    return w - pad, s - pad, e + pad, n + pad


def terrain_zoom(frame_obj) -> int:
    """The level of detail the terrain needs: 8 for a country, more for a small study area.

    Each level halves the size of a terrain pixel. One of them may cover three pixels of the
    map; beyond that the relief breaks up into visible squares.
    """
    w, s, e, n = frame_obj.area.bbox
    km = 40_075.0 * np.cos(np.radians((s + n) / 2)) / 256 / 2 ** 8      # one pixel at level 8
    return 8 + int(np.clip(np.ceil(np.log2(km / (3 * frame_obj.km_per_px))), 0, 4))


def _terrain_target(frame_obj, zoom: int) -> pathlib.Path:
    w, s, e, n = _padded_bbox(frame_obj)
    key = f"{w:.3f}_{s:.3f}_{e:.3f}_{n:.3f}_z{zoom}".replace("-", "m")
    return cache.subdir("terrain") / f"terrain_{key}.tif"


@functools.lru_cache(maxsize=1)
def _session():
    """One connection for all the tiles. A new one for each takes four times as long."""
    import requests

    return requests.Session()


def _tile(z: int, x: int, y: int) -> np.ndarray:
    """One terrarium tile as an RGB array. Replaced in tests; a network call."""
    import io

    from PIL import Image

    def download() -> bytes:
        resp = _session().get(TILE_URL.format(z=z, x=x, y=y), timeout=20)
        resp.raise_for_status()
        return resp.content

    png = _insist(download, "the terrain tiles", "s3.amazonaws.com",
                  "Or reuse a terrain file you already have with "
                  "riverpulse.sources.import_legacy_terrain(frame, path).")
    return np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))


def _tile_xy(lon: float, lat: float, z: int) -> tuple[int, int]:
    n = 2 ** z
    la = np.radians(lat)
    x = int((lon + 180.0) / 360.0 * n)
    y = int((1.0 - np.log(np.tan(la) + 1.0 / np.cos(la)) / np.pi) / 2.0 * n)
    return min(max(x, 0), n - 1), min(max(y, 0), n - 1)


def terrain(frame_obj, zoom: int | None = None, progress=None) -> pathlib.Path:
    """Elevation over the frame's area, as a cached GeoTIFF in WGS84.

    `zoom` is the level of detail; left out, it suits the size of the area.

    The hand-built projects stitched terrarium tiles into a custom .bin with a 256-byte
    JSON header. A GeoTIFF carries its own CRS and bounds and opens in QGIS, which is
    worth more than the handful of bytes it costs; read_terrain still accepts the old form.
    """
    import rasterio
    from rasterio.transform import from_bounds

    w, s, e, n = _padded_bbox(frame_obj)
    zoom = terrain_zoom(frame_obj) if zoom is None else zoom
    target = _terrain_target(frame_obj, zoom)
    if target.exists():
        return target

    x0, y0 = _tile_xy(w, n, zoom)
    x1, y1 = _tile_xy(e, s, zoom)
    nx, ny = x1 - x0 + 1, y1 - y0 + 1
    dem = np.zeros((ny * 256, nx * 256), np.int16)
    with report(f"terrain z{zoom} ({nx * ny} tiles)", total=nx * ny, progress=progress) as r:
        for j in range(ny):
            for i in range(nx):
                t = _tile(zoom, x0 + i, y0 + j).astype(np.float64)
                dem[j * 256:(j + 1) * 256, i * 256:(i + 1) * 256] = np.round(
                    t[..., 0] * 256.0 + t[..., 1] + t[..., 2] / 256.0 - 32768.0)
                r.update()

    bounds = _tile_bounds(zoom, x0, y0, nx, ny)
    tr = from_bounds(*bounds, dem.shape[1], dem.shape[0])
    with rasterio.open(target, "w", driver="GTiff", height=dem.shape[0], width=dem.shape[1],
                       count=1, dtype="int16", crs="EPSG:3857", transform=tr,
                       compress="deflate") as dst:
        dst.write(dem, 1)
    return target


MERC_R = 6378137.0          # web-Mercator sphere radius
MERC_HALF = np.pi * MERC_R


def _tile_bounds(z: int, x0: int, y0: int, nx: int, ny: int):
    """Bounds of a block of tiles, in web-Mercator metres (EPSG:3857).

    Tile rows are uniform in Mercator y, not in latitude, so the stitched raster has to be
    written in 3857. Declaring it 4326 and handing from_bounds the geographic corners
    stretches the relief: 49 km of misplacement across South Africa, 232 km across the
    lower 48, with no error raised.
    """
    n = 2 ** z
    west = x0 / n * 2 * MERC_HALF - MERC_HALF
    east = (x0 + nx) / n * 2 * MERC_HALF - MERC_HALF
    north = MERC_HALF - y0 / n * 2 * MERC_HALF
    south = MERC_HALF - (y0 + ny) / n * 2 * MERC_HALF
    return west, south, east, north


def import_legacy_terrain(frame_obj, bin_path, zoom: int | None = None) -> pathlib.Path:
    """Convert one of the hand-built projects' .bin terrain files into the cache.

    The eighteen existing projects each stitched terrarium tiles into a custom file with a
    256-byte JSON header. Those files are large and already downloaded, so this reuses one
    rather than re-fetching every tile, and writes it where `terrain()` will find it.
    """
    import json

    import rasterio
    from rasterio.transform import from_bounds

    raw = pathlib.Path(bin_path).read_bytes()
    head = json.loads(raw[:256].decode().strip())
    dem = np.frombuffer(raw[256:], np.int16).reshape(head["ny"] * 256, head["nx"] * 256)
    bounds = _tile_bounds(head["z"], head["x0"], head["y0"], head["nx"], head["ny"])
    zoom = terrain_zoom(frame_obj) if zoom is None else zoom
    target = _terrain_target(frame_obj, zoom)
    tr = from_bounds(*bounds, dem.shape[1], dem.shape[0])
    with rasterio.open(target, "w", driver="GTiff", height=dem.shape[0], width=dem.shape[1],
                       count=1, dtype="int16", crs="EPSG:3857", transform=tr,
                       compress="deflate") as dst:
        dst.write(dem, 1)
    return target


def read_terrain(path) -> np.ndarray:
    """A terrain raster, from a GeoTIFF or from the legacy .bin the old projects wrote."""
    import json

    p = pathlib.Path(path)
    if p.suffix == ".bin":
        raw = p.read_bytes()
        head = json.loads(raw[:256].decode().strip())
        return np.frombuffer(raw[256:], np.int16).reshape(head["ny"] * 256, head["nx"] * 256)
    import rasterio
    with rasterio.open(p) as src:
        return src.read(1)


def terrain_px(frame_obj, zoom: int | None = None, progress=None) -> np.ndarray:
    """Elevation sampled onto the frame's own raster, at supersample resolution."""
    import rasterio
    from scipy.ndimage import map_coordinates

    path = terrain(frame_obj, zoom=zoom, progress=progress)
    with rasterio.open(path) as src:
        dem = src.read(1).astype(np.float32)
        tr = src.transform
        crs = src.crs
    from pyproj import Transformer

    hh, ww = frame_obj.h * frame_obj.ss, frame_obj.w * frame_obj.ss
    out = np.zeros((hh, ww), np.float32)
    # straight from the frame's own projection into the raster's, so no latitude/Mercator
    # confusion can creep back in between the two
    to_raster = Transformer.from_crs(frame_obj.proj, crs, always_xy=True)
    for r0 in range(0, hh, 400):
        r1 = min(r0 + 400, hh)
        py, px = np.mgrid[r0:r1, 0:ww].astype(np.float64) + 0.5
        x, y = frame_obj.from_px(px, py)
        mx, my = to_raster.transform(x, y)
        col = (mx - tr.c) / tr.a
        row = (my - tr.f) / tr.e
        out[r0:r1] = map_coordinates(dem, [row - 0.5, col - 0.5], order=1, mode="nearest")
    return out


# ---------------------------------------------------------------- the public entry point


class Bundle:
    """Everything `prepare()` needs: the area, its frame, the network and the discharge."""

    def __init__(self, area, frame, reaches, q, lat, lon, dates, terrain_path, system_version):
        self.area = area
        self.frame = frame
        self.reaches = reaches
        self.q = q
        self.lat = lat
        self.lon = lon
        self.dates = dates
        self.terrain_path = terrain_path
        self.system_version = system_version
        # the calendar year asked for. GloFAS labels each 24-hour mean with the end of its
        # window, so dates[0] is 31 December of the year before and cannot caption the film.
        self.year = None

    def __repr__(self) -> str:
        return (f"Bundle({self.area.name!r}, {len(self.reaches)} reaches, "
                f"{len(self.dates)} days {self.dates[0]} to {self.dates[-1]})")


def _check_glofas_file(path, area: Area, year: int, lat, lon, dates) -> None:
    """Refuse a file of another place or year, which would draw a wrong map without a word."""
    name = pathlib.Path(path).name
    in_year = sum(d.startswith(f"{int(year)}-") for d in dates)
    if not in_year or in_year < len(dates) - 1:     # a file may start on 31 December
        raise ValueError(f"{name} holds {dates[0]} to {dates[-1]}, not the year {year}")
    w, s, e, n = area.bbox
    cell = 0.05         # a file gives the centres of its squares, so allow for one at the edge
    if (w < lon.min() - cell or e > lon.max() + cell
            or s < lat.min() - cell or n > lat.max() + cell):
        raise ValueError(
            f"{name} covers {lon.min():.1f} to {lon.max():.1f} E and {lat.min():.1f} to "
            f"{lat.max():.1f} N, which does not hold all of {area.name}")


def fetch(area: Area, year: int, size: tuple[int, int] | None = None, ss: int = 2,
          margin: float = 0.08, fill: float | None = None, min_upland: float | None = None,
          months=None, system_version: str = "4_0", zoom: int | None = None, progress=None,
          glofas_file=None) -> Bundle:
    """Everything needed to draw an area: discharge, river network and terrain.

    >>> b = riverpulse.fetch(riverpulse.area(country="South Africa"), 2025)

    `size` defaults to a canvas chosen from the area's shape; pass one to override.
    Each input is cached, so a second call for the same area and year costs nothing.

    `glofas_file` takes a GloFAS file you already have for this area and year. Nothing is
    asked of Copernicus then, so it works without an account.
    """
    from .frame import frame as make_frame

    f = make_frame(area, size=size, ss=ss, margin=margin, fill=fill)
    reaches = hydrorivers(area, min_upland=min_upland, progress=progress)
    nc = glofas_file or glofas(area, year, months=months, system_version=system_version,
                               progress=progress)
    q, lat, lon, dates = read_glofas(nc)
    if glofas_file:
        _check_glofas_file(glofas_file, area, year, lat, lon, dates)
    tif = terrain(f, zoom=zoom, progress=progress)
    b = Bundle(area, f, reaches, q, lat, lon, dates, tif, system_version)
    b.year = int(year)
    return b
