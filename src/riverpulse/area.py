"""The area a river pulse covers: a country, or the user's own shapefile.

Everything downstream is derived from an Area — the projection, the frame, which
HydroRIVERS file to download, which GloFAS window to request. The two ways in are
a country name and a file, and they are mutually exclusive.
"""
from __future__ import annotations

import difflib
import functools
import pathlib
import warnings
import zipfile
from dataclasses import dataclass
from typing import Any

import geopandas as gpd
import numpy as np
import shapely
from pyogrio.errors import DataSourceError

_DATA = pathlib.Path(__file__).resolve().parent / "data"

SPLIT_SHARE = 0.10      # an area with more of its ground than this in a second file is warned about


@functools.lru_cache(maxsize=1)
def _countries() -> gpd.GeoDataFrame:
    return gpd.read_file(_DATA / "ne_countries.gpkg")


@functools.lru_cache(maxsize=1)
def _river_files() -> gpd.GeoDataFrame:
    """The part of the world each HydroRIVERS file covers; see tools/build_regions.py."""
    return gpd.read_file(_DATA / "hydrorivers_regions.geojson").set_index("region")


@dataclass(frozen=True)
class Area:
    """A named region in EPSG:4326."""

    name: str
    geometry: Any
    continent_code: str     # the HydroRIVERS file: af, ar, as, au, eu, gr, na, sa or si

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


def _ground(geoms) -> np.ndarray:
    """Relative ground area of lon/lat shapes, without counting 70 N three times over."""
    def equal_area(xy):
        return np.c_[xy[:, 0], np.degrees(np.sin(np.radians(xy[:, 1])))]
    return shapely.area(shapely.transform(geoms, equal_area))


def _river_file(geom, name: str) -> str:
    """Code of the HydroRIVERS file that holds the largest part of an area.

    HydroRIVERS divides the world by river basin, so this cannot be read off a continent or
    a country: Arabia and Iran are in the Europe file, Sumatra is in the Australia file, and
    Russia is shared by three. The shape itself is laid over the outline of the files.
    """
    files = _river_files()
    parts = shapely.get_parts(shapely.make_valid(geom))     # an outline may cross itself
    regions = files.geometry.to_numpy()[:, None]
    ground = _ground(shapely.intersection(regions, parts)).sum(axis=1)
    if not ground.any():        # points and lines cover no ground, so give them a sliver
        ground = _ground(shapely.intersection(regions, shapely.buffer(parts, 1e-6))).sum(axis=1)
    if not ground.any():
        raise ValueError(f"{name}: these coordinates are not on the globe. Longitude has to "
                         "run from -180 to 180 and latitude from -90 to 90.")
    share = ground / ground.sum()
    order = np.argsort(-share)
    code, rest = str(files.index[order[0]]), 1.0 - share[order[0]]
    if rest > SPLIT_SHARE:
        others = ", ".join(repr(files.index[i]) for i in order[1:] if share[i] > 0.01)
        warnings.warn(
            f"{name}: the rivers are read from one HydroRIVERS file, {code!r}. About {rest:.0%} "
            f"of the area is in {others} instead, so rivers will be missing there. Pass that "
            "part as an area of its own if you need them.", UserWarning, stacklevel=4)
    return code


def _mainland(geom, reach_deg: float = 5.0):
    """Drop distant minor territories from a country outline.

    Natural Earth gives France its overseas departments, Spain the Canaries, the USA
    Alaska and Hawaii. Keeping them makes a frame spanning an ocean, or -- for the USA --
    a bogus antimeridian error on a request that never mentioned the dateline.

    The test is proximity, grown outwards from the largest part, not size: Guyane is 15%
    of France and Alaska 21% of the lower 48, so a size threshold keeps exactly the things
    that need dropping. Growing by neighbours keeps an archipelago whole, because each
    island is close to the next even when the chain spans forty degrees.
    """
    from shapely.geometry import MultiPolygon

    if geom.geom_type != "MultiPolygon":
        return geom, []
    parts = sorted(geom.geoms, key=lambda g: g.area, reverse=True)
    kept, rest = [parts[0]], list(parts[1:])
    grew = True
    while grew and rest:
        grew = False
        for part in list(rest):
            if any(part.distance(k) <= reach_deg for k in kept):
                kept.append(part)
                rest.remove(part)
                grew = True
    return (MultiPolygon(kept) if len(kept) > 1 else kept[0]), rest


def _from_country(country: str) -> Area:
    g = _countries()
    want = country.strip().casefold()
    for col in ("NAME", "NAME_LONG"):
        hit = g[g[col].str.casefold() == want]
        if len(hit):
            row = hit.iloc[0]
            geom, dropped = _mainland(row.geometry)
            if dropped:
                warnings.warn(
                    f"{row['NAME']}: {len(dropped)} distant territor"
                    f"{'y' if len(dropped) == 1 else 'ies'} left out of the frame. "
                    "Pass the area as a file if you need them.", UserWarning, stacklevel=3)
            return Area(name=str(row["NAME"]), geometry=geom,
                        continent_code=_river_file(geom, str(row["NAME"])))
    names = sorted(set(g["NAME"]) | set(g["NAME_LONG"]))
    close = difflib.get_close_matches(country, names, n=4, cutoff=0.5)
    hint = f" Did you mean: {', '.join(close)}?" if close else ""
    raise ValueError(f"no country called {country!r}.{hint}")


_OUTLINES = {".shp", ".gpkg", ".geojson", ".json", ".kml", ".kmz", ".gml", ".fgb"}


def _outline_in(path: pathlib.Path) -> tuple[str, str]:
    """(what to open, its file name) for a file, or for the one outline in a zip or folder.

    A shapefile is several files, so people send it as a zip, and zipping a folder puts that
    folder inside. GDAL only looks at the top of a zip, so the file is looked up here.
    """
    if path.suffix.lower() == ".zip" and zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            root, names, kinds = f"/vsizip/{path.resolve().as_posix()}", z.namelist(), _OUTLINES
    elif path.is_dir():
        root, kinds = path.as_posix(), _OUTLINES | {".zip"}
        names = [p.relative_to(path).as_posix() for p in path.rglob("*")]
    else:
        root, names, kinds = path.parent.as_posix(), [p.name for p in path.parent.iterdir()], None

    def is_outline(n):
        p = pathlib.PurePosixPath(n)        # macOS adds a "._" file for each real one
        return p.suffix.lower() in kinds and not p.name.startswith(".")

    found = sorted(filter(is_outline, names)) if kinds else [path.name]
    if not found:
        return str(path), path.name         # GDAL may know it, a zipped .gdb for example
    if len(found) > 1:
        raise ValueError(f"{path.name} holds {len(found)} outlines: {', '.join(found)}. "
                         "Leave only the one you want.")
    if path.is_dir() and found[0].lower().endswith(".zip"):
        return _outline_in(path / found[0])
    stem, suffix = pathlib.PurePosixPath(found[0]).stem, found[0][-4:].lower()
    if suffix == ".shp" and f"{found[0][:-4]}.shx".lower() not in {n.lower() for n in names}:
        raise ValueError(
            f"{stem}.shp is only one part of a shapefile, and {stem}.shx is missing. Keep all "
            "its parts together (.shp, .shx, .dbf and .prj), or put them in one .zip.")
    return f"{root}/{found[0]}", pathlib.PurePosixPath(found[0]).name


def _from_file(path: pathlib.Path, name: str | None) -> Area:
    if not path.exists():
        raise FileNotFoundError(f"no such file: {path}")
    source, file_name = _outline_in(path)
    try:
        g = gpd.read_file(source)
    except DataSourceError:
        g = None
    if not isinstance(g, gpd.GeoDataFrame):     # a table without shapes is a plain DataFrame
        raise ValueError(f"{file_name}: there is no outline in it that riverpulse can read. It "
                         "takes a shapefile, GeoPackage, GeoJSON or KML, also inside a .zip.")
    if g.crs is None:
        raise ValueError(
            f"{file_name} has no coordinate reference system, so riverpulse cannot place it. "
            "Set one on the file (for a shapefile that is the .prj) and try again."
        )
    g = g.to_crs(4326)
    geom = g.geometry.union_all()
    if geom.is_empty:
        raise ValueError(f"{file_name} contains no geometry")
    name = name or pathlib.PurePath(file_name).stem
    return Area(name=name, geometry=geom, continent_code=_river_file(geom, name))


def area(country: str | None = None, file: str | pathlib.Path | None = None,
         name: str | None = None) -> Area:
    """The region to animate, from a country name or from a file.

    >>> area(country="South Africa")
    >>> area(file="my_basin.geojson", name="Kuiseb")

    A file may be anything geopandas reads — shapefile, GeoPackage, GeoJSON, KML — or a zip
    or folder with one such file in it. All of its features are merged into one area. It must
    carry a CRS; a file without one is refused rather than guessed at.
    """
    if (country is None) == (file is None):
        raise ValueError("pass exactly one of country= or file=")
    if country is not None:
        a = _from_country(country)
        return Area(name=name or a.name, geometry=a.geometry, continent_code=a.continent_code)
    return _from_file(pathlib.Path(file), name)
