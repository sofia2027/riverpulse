"""The four things a caller composes: a theme, labels, events and the panel.

These are functions rather than forty keyword arguments on animate() because a caller has
to be able to discover them. Each returns an object that validates on construction, so a
bad date or a point in the wrong country fails at the call and not three hundred frames
into a render.

cities() and rivers() are the ones that matter most. Every hand-built project typed its
city and river labels by hand with coordinates; nobody trying this package is going to
look up the longitude of eight Namibian towns, so the labels are found from the area and
the caller edits the list instead of building one.
"""
from __future__ import annotations

import datetime as _dt
import difflib
import functools
import pathlib
from dataclasses import dataclass, field

import numpy as np

_DATA = pathlib.Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class Label:
    name: str
    lon: float
    lat: float


@functools.lru_cache(maxsize=2)
def _layer(name: str):
    import geopandas as gpd
    return gpd.read_file(_DATA / name)


def _pick(entries, layer, name_col, area, what: str) -> list[Label]:
    """Resolve a caller's list of names into Labels, keeping their order.

    An entry may be a name, a (name, display) pair when the layer's spelling is not the
    one you want -- Natural Earth still says "Port Elizabeth", not "Gqeberha" -- or a
    Label you built yourself.
    """
    g = layer[layer[name_col].notna()]
    out = []
    for entry in entries:
        if isinstance(entry, Label):
            out.append(entry)
            continue
        if isinstance(entry, (tuple, list)) and len(entry) == 2:
            lookup, display = str(entry[0]), str(entry[1])
        else:
            lookup = display = str(entry)
        hit = g[g[name_col].str.casefold() == lookup.casefold()]
        if not len(hit):
            close = difflib.get_close_matches(lookup, sorted(set(g[name_col])), n=4, cutoff=0.4)
            hint = f" Did you mean: {', '.join(close)}?" if close else ""
            raise ValueError(
                f"no {what} called {lookup!r} in the bundled Natural Earth layer.{hint} "
                f"It holds the larger places only, so for anything it misses give the "
                f"position yourself: riverpulse.Label({lookup!r}, lon, lat)")
        pt = _spot(list(hit.geometry), area)
        out.append(Label(display, float(pt.x), float(pt.y)))
    return out


def _spot(shapes, area):
    """Where to write a name, given everything that carries it.

    Names occur more than once (Valencia is in Spain and in Venezuela), and the middle of a long
    river is often in another country. So take the place in the area, or the middle of the
    longest stretch of river there. A name that stays outside the area goes where it is nearest.
    """
    a = area.geometry
    nearest = min(shapes, key=a.distance)
    if nearest.geom_type == "Point":
        return nearest
    x0, y0, x1, y1 = a.bounds
    reach = a.buffer(0.02 * max(x1 - x0, y1 - y0))      # a river along the border is on the map too
    here = max((s.intersection(reach) for s in shapes), key=lambda s: s.length)
    return (here if here.length else nearest).interpolate(0.5, normalized=True)


def cities(area, top: int = 8, names=None) -> list[Label]:
    """Populated places to label.

    By default the largest inside the area, biggest first, so nobody has to look up
    coordinates. Pass `names` to choose your own:

    >>> cities(area, names=["Johannesburg", "Cape Town", ("Port Elizabeth", "Gqeberha")])
    """
    g = _layer("ne_places.gpkg")
    if names is not None:
        return _pick(names, g, "NAME", area, "place")
    inside = g[g.geometry.within(area.geometry)]
    if not len(inside):
        return []
    inside = inside.sort_values("POP_MAX", ascending=False).head(int(top))
    return [Label(str(r["NAME"]), float(r.geometry.x), float(r.geometry.y))
            for _, r in inside.iterrows()]


def rivers(area, top: int = 6, names=None) -> list[Label]:
    """Rivers to label: the longest crossing the area, or the ones you name."""
    g = _layer("ne_rivers.gpkg")
    if names is not None:
        return _pick(names, g, "name", area, "river")
    hit = g[g.intersects(area.geometry)].copy()
    hit = hit[hit["name"].notna()]
    if not len(hit):
        return []
    hit["geometry"] = hit.geometry.intersection(area.geometry)
    hit = hit[~hit.geometry.is_empty]
    if not len(hit):
        return []
    # Rank in an equal-area projection rather than in degrees: at 60 N a degree of
    # longitude is half what it is at the equator, so degree-length would rank a northern
    # river below a tropical one of the same size.
    hit["_len"] = hit.geometry.to_crs(
        "+proj=cea +lat_ts=30 +datum=WGS84 +units=m +no_defs").length
    hit = hit.sort_values("_len", ascending=False).drop_duplicates("name").head(int(top))
    out = []
    for _, r in hit.iterrows():
        p = r.geometry.interpolate(0.5, normalized=True)
        out.append(Label(str(r["name"]), float(p.x), float(p.y)))
    return out


@dataclass
class Labels:
    cities: object = None
    rivers: object = None

    def resolve(self, area, top_cities: int = 8, top_rivers: int = 6) -> "Labels":
        """Fill in whatever was left to the package. `False` means 'none, deliberately'."""
        for field_name, value in (("cities", self.cities), ("rivers", self.rivers)):
            if isinstance(value, str):
                raise TypeError(
                    f"labels({field_name}=...) takes a list, not a single string; "
                    f"use [{value!r}]")
        c = [] if self.cities is False else (
            cities(area, top_cities) if self.cities is None
            else cities(area, names=list(self.cities)))
        r = [] if self.rivers is False else (
            rivers(area, top_rivers) if self.rivers is None
            else rivers(area, names=list(self.rivers)))
        return Labels(cities=c, rivers=r)


def labels(cities=None, rivers=None) -> Labels:
    """City and river labels. Leave either out and the package finds them."""
    return Labels(cities=cities, rivers=rivers)


@dataclass
class Event:
    """A dated annotation with a leader line, bound to a dataset before it is drawn."""

    start: str
    end: str
    at: tuple
    text: str
    _bound: bool = field(default=False, repr=False)

    def __post_init__(self):
        if str(self.end) < str(self.start):
            raise ValueError(f"event end {self.end!r} is before its start {self.start!r}")
        if len(self.at) != 2:
            raise ValueError("at= must be (lon, lat)")

    def bind(self, prepared) -> "Event":
        """Check the event against a dataset: its dates must exist, its point must be in frame."""
        lo, hi = prepared.dates[0], prepared.dates[-1]
        if str(self.end) < lo or str(self.start) > hi:
            raise ValueError(
                f"event {self.start}..{self.end} falls outside this dataset, which runs "
                f"{lo} to {hi}")
        area = getattr(prepared.frame, "area", None)
        if area is not None:
            from shapely.geometry import Point
            if not area.geometry.buffer(0.5).contains(Point(*self.at)):
                raise ValueError(
                    f"event point {self.at} is outside {area.name!r}")
        self._bound = True
        return self

    def active(self, date: str) -> bool:
        return str(self.start) <= str(date) <= str(self.end)


def event(start: str, end: str, at: tuple, text: str) -> Event:
    """A dated annotation. `at` is (lon, lat)."""
    return Event(start=str(start), end=str(end), at=tuple(at), text=str(text))


@dataclass
class ResolvedPanel:
    title: str
    subtitle: str
    caption: object
    metric_kind: str
    metric_label: str
    series: np.ndarray
    curve: bool
    credit: str
    footer: str

    def caption_for(self, date: str) -> str:
        """The caption for one day. Empty when there is none."""
        c = self.caption
        if c is None:
            return ""
        if callable(c):
            return str(c(date))
        if isinstance(c, dict):
            month = _dt.date.fromisoformat(str(date)).month
            return str(c.get(month, ""))
        return str(c)


@dataclass
class Panel:
    title: str | None = None
    subtitle: str | None = None
    caption: object = None
    metric: str = "auto"
    curve: bool = True
    credit: str | None = None
    footer: str | None = None

    def resolve(self, prepared) -> ResolvedPanel:
        """Settle the title and the headline metric against a dataset."""
        area = getattr(prepared.frame, "area", None)
        name = area.name if area is not None else "River"
        outlet = prepared.outlet
        kind = self.metric
        if kind == "auto":
            kind = "outlets" if outlet.any() else "reach"
        if kind == "outlets":
            if not outlet.any():
                raise ValueError(
                    f"{name!r} has no reach that ends at the sea, so metric='outlets' has "
                    "nothing to total. Use metric='reach' or 'auto'.")
            series = prepared.q[outlet].sum(0)
            # Only claim "to the sea" when every outlet really is one. South Africa's
            # Limpopo, Komati and Pongola leave by land and reach the sea in Mozambique;
            # they belong in the total, but the total is then not a coastal discharge.
            all_at_sea = bool(np.array_equal(outlet, prepared.sea_outlet))
            label = "DISCHARGE TO THE SEA" if all_at_sea else "DISCHARGE LEAVING THE AREA"
        elif kind == "reach":
            k = int(np.argmax(prepared.upland))
            series = prepared.q[k]
            label = "THE LARGEST RIVER IN FRAME"
        else:
            raise ValueError(f"metric must be 'auto', 'outlets' or 'reach', not {self.metric!r}")
        major = str(prepared.system_version).split("_")[0]
        footer = self.footer or (
            f"Discharge: GloFAS v{major} reanalysis, system version "
            f"{prepared.system_version} (Copernicus EMS, ECMWF) - "
            "Rivers: HydroRIVERS (HydroSHEDS) - Terrain: Mapzen / AWS Terrain Tiles")
        return ResolvedPanel(
            caption=self.caption,
            title=self.title or f"{name}'s River Pulse",
            # the year asked for, not dates[0]: GloFAS labels each 24-hour mean with the
            # end of its window, so the first date is 31 December of the year before
            subtitle=self.subtitle or (
                f"EVERY RIVER, EVERY DAY OF "
                f"{getattr(prepared, 'year', None) or prepared.dates[-1][:4]}"),
            metric_kind=kind, metric_label=label, series=np.asarray(series),
            curve=self.curve, credit=self.credit or "", footer=footer)


def panel(title: str | None = None, subtitle: str | None = None, caption=None,
          metric: str = "auto", curve: bool = True, credit: str | None = None,
          footer: str | None = None) -> Panel:
    """Title, subtitle, caption, the headline number, the year curve and the credits.

    `caption` is the line under the title. It can be fixed text, a {month: text} mapping
    for something that changes with the season, or a callable taking the date:

    >>> panel(caption={6: "Winter rains: the Western Cape's turn",
    ...                1: "Summer rains: the interior and the east fill up"})
    """
    return Panel(title=title, subtitle=subtitle, caption=caption, metric=metric,
                 curve=curve, credit=credit, footer=footer)
