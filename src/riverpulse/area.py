"""The area a river pulse covers: a country, or the user's own shapefile.

Everything downstream is derived from an Area — the projection, the frame, which
HydroRIVERS continent to download, which GloFAS window to request. The two ways in are
a country name and a file, and they are mutually exclusive.
"""
from __future__ import annotations

import difflib
import functools
import pathlib
from dataclasses import dataclass
from typing import Any

import geopandas as gpd

_DATA = pathlib.Path(__file__).resolve().parent / "data"

# HydroRIVERS ships one file per region. Natural Earth's CONTINENT maps onto those codes,
# except that Asia is split: everything west of 60 E is in the Asia file, everything east
# of it is in the Siberia file.
_CONTINENT_CODES = {
    "Africa": "af", "Europe": "eu", "North America": "na", "South America": "sa",
    "Oceania": "au", "Seven seas (open ocean)": "au", "Antarctica": "ar",
}
_ASIA_SPLIT_LON = 60.0


@functools.lru_cache(maxsize=1)
def _countries() -> gpd.GeoDataFrame:
    return gpd.read_file(_DATA / "ne_countries.gpkg")


@dataclass(frozen=True)
class Area:
    """A named region in EPSG:4326."""

    name: str
    geometry: Any
    continent_code: str

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """(west, south, east, north) in degrees."""
        w, s, e, n = self.geometry.bounds
        return float(w), float(s), float(e), float(n)

    @property
    def span(self) -> tuple[float, float]:
        """(longitude span, latitude span) in degrees."""
        w, s, e, n = self.bbox
        return e - w, n - s

    def __repr__(self) -> str:
        w, s, e, n = self.bbox
        return (f"Area({self.name!r}, {w:.2f} to {e:.2f} E, {s:.2f} to {n:.2f} N, "
                f"HydroRIVERS region {self.continent_code!r})")


def _continent_code(continent: str | None, lon: float) -> str:
    if continent == "Asia":
        return "si" if lon >= _ASIA_SPLIT_LON else "as"
    return _CONTINENT_CODES.get(continent or "", "af")


def _from_country(country: str) -> Area:
    g = _countries()
    want = country.strip().casefold()
    for col in ("NAME", "NAME_LONG"):
        hit = g[g[col].str.casefold() == want]
        if len(hit):
            row = hit.iloc[0]
            geom = row.geometry
            return Area(name=str(row["NAME"]), geometry=geom,
                        continent_code=_continent_code(row.get("CONTINENT"), geom.centroid.x))
    names = sorted(set(g["NAME"]) | set(g["NAME_LONG"]))
    close = difflib.get_close_matches(country, names, n=4, cutoff=0.5)
    hint = f" Did you mean: {', '.join(close)}?" if close else ""
    raise ValueError(f"no country called {country!r}.{hint}")


def _from_file(path: pathlib.Path, name: str | None) -> Area:
    if not path.exists():
        raise FileNotFoundError(f"no such file: {path}")
    g = gpd.read_file(path)
    if g.crs is None:
        raise ValueError(
            f"{path.name} has no coordinate reference system, so riverpulse cannot place it. "
            "Set one on the file (for a shapefile that is the .prj) and try again."
        )
    g = g.to_crs(4326)
    geom = g.geometry.union_all()
    if geom.is_empty:
        raise ValueError(f"{path.name} contains no geometry")
    return Area(name=name or path.stem, geometry=geom,
                continent_code=_continent_code(None, geom.centroid.x))


def area(country: str | None = None, file: str | pathlib.Path | None = None,
         name: str | None = None) -> Area:
    """The region to animate, from a country name or from a file.

    >>> area(country="Namibia")
    >>> area(file="my_basin.geojson", name="Kuiseb")

    A file may be anything geopandas reads — shapefile, GeoPackage, GeoJSON. All of its
    features are merged into one area. It must carry a CRS; a file without one is refused
    rather than guessed at.
    """
    if (country is None) == (file is None):
        raise ValueError("pass exactly one of country= or file=")
    if country is not None:
        a = _from_country(country)
        return Area(name=name or a.name, geometry=a.geometry, continent_code=a.continent_code)
    return _from_file(pathlib.Path(file), name)
