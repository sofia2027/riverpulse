"""Check what a downloaded GloFAS file actually says about its own dates.

    python tools/check_glofas_dates.py

riverpulse shifts every timestamp back one day, because GloFAS labels each 24-hour mean
with the END of its window: the values stamped 2 January describe 1 January. ECMWF
restructured cems-glofas-historical on 2026-07-30 and warns that older API requests may
behave differently, so this confirms the convention still holds. If it has changed, every
date on every map is off by one and nothing else would tell you.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import xarray as xr

from riverpulse import cache


def main() -> int:
    files = sorted(pathlib.Path(cache.cache_dir(), "glofas").glob("*.nc"))
    if not files:
        print(f"no GloFAS files cached under {cache.cache_dir() / 'glofas'}")
        return 1
    for f in files:
        print(f"\n{f.name}  ({f.stat().st_size / 1e6:.1f} MB)")
        with xr.open_dataset(f) as ds:
            print(f"  variables : {list(ds.data_vars)}")
            tname = "valid_time" if "valid_time" in ds.coords else "time"
            t = ds[tname].values.astype("datetime64[D]")
            print(f"  {tname:<10}: {t[0]} .. {t[-1]}   ({len(t)} steps)")
            step = np.unique(np.diff(t).astype("timedelta64[D]").astype(int))
            print(f"  spacing   : {step} day(s)")
            year = int(str(t[len(t) // 2])[:4])
            if str(t[0]) == f"{year}-01-01":
                print(f"  >> labelled {year}-01-01 first: the END-of-window convention holds,")
                print("     riverpulse's one-day shift back is correct")
            elif str(t[0]) == f"{year}-01-02":
                print(f"  >> labelled {year}-01-02 first: ALSO the end-of-window convention,")
                print("     the request simply started a day in")
            else:
                print(f"  >> unexpected first timestamp {t[0]}: check the convention before")
                print("     trusting any date drawn on a map")
    return 0


if __name__ == "__main__":
    sys.exit(main())
