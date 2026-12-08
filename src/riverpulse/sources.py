"""Fetching the three inputs: GloFAS discharge, the river network, and terrain.

Only `riverpulse.fetch()` is public; everything here is the machinery behind it.

Two details of the GloFAS product bite everyone who uses it, and both are handled here.
The request keys are not the obvious ones -- the variable is
`average_river_discharge_in_the_last_24_hours` and the window is `[north, west, south,
east]`. And `valid_time` labels each 24-hour mean with the end of its window, so the
values dated 2 January describe 1 January; reading shifts them back a day.
"""
from __future__ import annotations

import pathlib
import re

import numpy as np

from . import cache
from .area import Area
from .progress import report

FIRST_YEAR = 1979           # GloFAS-ERA5 reanalysis starts here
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
    w, s, e, n = area.bbox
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


def _retrieve(request: dict, target: pathlib.Path) -> None:
    """Submit to the data store and download. Replaced in tests; the only network call."""
    import cdsapi

    from .auth import credentials

    url, key = credentials()
    cdsapi.Client(url=url, key=key).retrieve(DATASET, request).download(str(target))


def glofas(area: Area, year: int, months=None, system_version: str = "4_0",
           progress=None) -> pathlib.Path:
    """The GloFAS file for this area and year, downloading it only if it is not cached."""
    request = glofas_request(area, year, months=months, system_version=system_version)
    target = cache.subdir("glofas") / f"{_slug(area.name)}_{int(year)}_{system_version}.nc"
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
    return q, lat, lon, [str(d) for d in shifted]
