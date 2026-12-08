"""Projection, frame layout and ribbon scale, derived from an Area.

Every one of the eighteen hand-built projects hardcoded six constants: a PROJ string,
KM_PER_PX, MAP_CX, MAP_CY, H_K and H_MAX. This module derives all six, which is what lets
someone point the package at their own shapefile instead of tuning numbers by hand.

The projection reproduces the hand-tuned values closely — within half a degree on all six
reference projects. The frame fit and the ribbon scale do not, and cannot: across those
same projects the area fills anywhere from 70% to 104% of the frame and the ribbon cap
ranges from 2.8% to 7.0% of frame height. Those were aesthetic decisions rather than
consequences of the geography, so here they are derived to sensible defaults and left
overridable, through `fill=` and through explicit `h_k` / `h_max`.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .area import Area

SMALL_AREA_DEG = 3.0        # below this span a UTM zone beats a continental Albers

# Canvases to choose from when the caller does not say. All even-sided, because H.264
# cannot encode an odd dimension.
CANVASES = ((1080, 1350), (1080, 1080), (1620, 1080), (1920, 1080),
            (1080, 1620), (1080, 1920))
DEFAULT_CANVAS = (1080, 1350)
# Share of the canvas height the panel occupies, top and bottom. The map is fitted into
# what is left, which is why a portrait frame is right for a squarish country rather than
# wasteful: the empty band is where the title, legend, date and curve live. Keep in step
# with layout.py's regions.
PANEL_TOP, PANEL_BOTTOM = 0.16, 0.18
# Another canvas has to beat the default by this much before it is worth departing from
# the established look.
CANVAS_MARGIN = 0.08
RIBBON_FRACTION = 0.05      # the ribbon cap, as a fraction of frame height
RIBBON_QUANTILE = 0.999     # quantile OF PER-REACH MAXIMA that just reaches the cap
_MIN_Q = 1e-3


def _albers(bbox: tuple[float, float, float, float]) -> str:
    w, s, e, n = bbox
    span = n - s
    lat_1, lat_2 = s + span / 6.0, s + 5.0 * span / 6.0
    # An Albers whose parallels are symmetric about the equator degenerates to a cylinder.
    # The DRC (-13.6 to 5.5) lands close to that, so nudge both parallels off the symmetry.
    if abs(lat_1 + lat_2) < 0.5:
        lat_1 += 0.5
        lat_2 += 0.5
    return (f"+proj=aea +lat_1={lat_1:.4f} +lat_2={lat_2:.4f} "
            f"+lat_0={(s + n) / 2:.4f} +lon_0={(w + e) / 2:.4f} "
            "+datum=WGS84 +units=m +no_defs")


def _utm(bbox: tuple[float, float, float, float]) -> str:
    w, s, e, n = bbox
    lon, lat = (w + e) / 2, (s + n) / 2
    zone = int((lon + 180) // 6) + 1
    south = " +south" if lat < 0 else ""
    return f"+proj=utm +zone={zone}{south} +datum=WGS84 +units=m +no_defs"


def _extent_km(area: Area, proj: str) -> tuple[float, float]:
    """The area's width and height in kilometres, in a given projection."""
    from pyproj import Transformer
    fwd = Transformer.from_crs(4326, proj, always_xy=True)
    ox, oy = fwd.transform(*_outline(area.bbox))
    ox, oy = np.asarray(ox), np.asarray(oy)
    return (ox.max() - ox.min()) / 1000.0, (oy.max() - oy.min()) / 1000.0


def _map_fill(w_km: float, h_km: float, canvas: tuple[int, int], want: float) -> float:
    """How much of the map box the area fills in its lesser direction, 0 to 1.

    The larger direction always reaches `want` by construction, so the smaller one is
    what distinguishes a well-matched canvas from a badly matched one.
    """
    cw, ch = canvas
    map_h = ch * (1.0 - PANEL_TOP - PANEL_BOTTOM)
    scale = min(cw * want / max(w_km, 1e-9), map_h * want / max(h_km, 1e-9))
    return min(w_km * scale / cw, h_km * scale / map_h)


def choose_canvas(area: Area, margin: float = 0.08) -> tuple[int, int]:
    """Pick an output size that suits the area's own shape.

    Switzerland is 348 by 219 km. In a 4:5 portrait canvas it fills 84% of the width and
    42% of the height, so the country sits as a band across the middle. In a square one it
    fills 80% of both. Every country the package was built from happened to be squarish or
    taller than wide, which is why the portrait default went unquestioned.

    The default is kept unless another canvas is clearly better, so the look of work
    already done does not shift underneath it. Extreme shapes -- Chile is four times
    taller than it is wide -- waste space in any sane video frame; pass `size` yourself.
    """
    want = 1.0 - 2.0 * margin
    proj = _projection_for(area)
    w_km, h_km = _extent_km(area, proj)
    scored = sorted(((_map_fill(w_km, h_km, c, want), c) for c in CANVASES), reverse=True)
    best_fill, best = scored[0]
    default_fill = _map_fill(w_km, h_km, DEFAULT_CANVAS, want)
    return best if best_fill - default_fill > CANVAS_MARGIN else DEFAULT_CANVAS


def fill_fraction(area: Area, frame_obj) -> float:
    """How much of the map box the area actually fills, for checking a canvas choice."""
    w_km, h_km = _extent_km(area, frame_obj.proj)
    map_h = frame_obj.h * (1.0 - PANEL_TOP - PANEL_BOTTOM)
    return min(w_km / frame_obj.km_per_px / frame_obj.w,
               h_km / frame_obj.km_per_px / map_h)


def _outline(bbox: tuple[float, float, float, float], n: int = 200):
    """Points around the bbox, dense enough that curved parallels are captured."""
    w, s, e, nn = bbox
    lons, lats = np.linspace(w, e, n), np.linspace(s, nn, n)
    x = np.concatenate([lons, np.full(n, e), lons[::-1], np.full(n, w)])
    y = np.concatenate([np.full(n, s), lats, np.full(n, nn), lats[::-1]])
    return x, y


@dataclass(frozen=True)
class Frame:
    """Where the map sits on the canvas, and how tall its ribbons stand."""

    proj: str
    w: int
    h: int
    ss: int
    km_per_px: float
    cx: float
    cy: float
    area: Area | None = field(default=None, repr=False, compare=False)

    @functools.cached_property
    def _fwd(self):
        from pyproj import Transformer
        return Transformer.from_crs(4326, self.proj, always_xy=True)

    @functools.cached_property
    def _inv(self):
        from pyproj import Transformer
        return Transformer.from_crs(self.proj, 4326, always_xy=True)

    def transformer(self, inverse: bool = False):
        """lon/lat to projected metres, or the reverse."""
        return self._inv if inverse else self._fwd

    def to_px(self, x, y, ss: int | None = None):
        """Projected metres to pixels, at `ss` times the final size."""
        s = self.ss if ss is None else ss
        return ((self.cx + np.asarray(x) / 1000.0 / self.km_per_px) * s,
                (self.cy - np.asarray(y) / 1000.0 / self.km_per_px) * s)

    def from_px(self, px, py, ss: int | None = None):
        """Pixels back to projected metres."""
        s = self.ss if ss is None else ss
        return ((np.asarray(px) / s - self.cx) * self.km_per_px * 1000.0,
                (self.cy - np.asarray(py) / s) * self.km_per_px * 1000.0)

    def ribbon_scale(self, q, h_k: float | None = None,
                     h_max: float | None = None) -> tuple[float, float]:
        """(h_k, h_max) in final-size pixels, so that `min(h_k*sqrt(q), h_max)` reads well.

        The cap is a fixed share of frame height and the 99.5th percentile of discharge is
        what just reaches it, so one very large river cannot flatten everything else.
        """
        cap = float(h_max) if h_max is not None else max(round(RIBBON_FRACTION * self.h), 1.0)
        if h_k is not None:
            return float(h_k), cap
        arr = np.asarray(q)
        if arr.size == 0:
            return cap / math.sqrt(_MIN_Q), cap
        # Take the quantile over each reach's own maximum, not over every reach-day. A
        # network is mostly small streams sitting near zero, so a quantile over all
        # reach-days lands far below the big rivers and makes every ribbon far too tall.
        # On South Africa this gives h_k 1.04 against the hand-tuned 1.0.
        # reduce first, then upcast: np.asarray(q, dtype=float) on the full
        # (reaches x days) series is a third full-size copy of the discharge cube
        per_reach_max = arr.max(axis=1) if arr.ndim == 2 else arr
        hi = float(np.quantile(np.asarray(per_reach_max, dtype=float), RIBBON_QUANTILE))
        return cap / math.sqrt(max(hi, _MIN_Q)), cap


def _projection_for(area: Area) -> str:
    w, s, e, n = area.bbox
    if e <= w or (e - w) > 180.0:
        raise NotImplementedError(
            f"{area.name!r} appears to cross the antimeridian (longitude {w:.1f} to "
            f"{e:.1f}), which riverpulse cannot frame yet; split it into two areas either "
            "side of 180 degrees")
    span_lon, span_lat = e - w, n - s
    return _utm((w, s, e, n)) if max(span_lon, span_lat) < SMALL_AREA_DEG \
        else _albers((w, s, e, n))


def frame(area: Area, size: tuple[int, int] | None = None, ss: int = 2,
          margin: float = 0.08, fill: float | None = None) -> Frame:
    """Derive the projection and canvas placement for an area.

    `size` defaults to a canvas chosen from the area's own shape, so a landscape country
    does not sit as a band in a portrait frame. Pass one to override. `margin` leaves that
    fraction clear on each side; `fill` overrides it directly — the share of the
    constraining dimension the area should occupy — which is how you reproduce the
    framing of an existing film.
    """
    if size is None:
        size = choose_canvas(area, margin=margin)
    w, s, e, n = area.bbox
    if not 0.0 <= margin < 0.5:
        raise ValueError(f"margin must be in [0, 0.5), not {margin}")
    # A geometry crossing the antimeridian has its bounds normalised by shapely, so it
    # comes back spanning most of the globe rather than with east < west.
    proj = _projection_for(area)

    from pyproj import Transformer
    fwd = Transformer.from_crs(4326, proj, always_xy=True)
    ox, oy = fwd.transform(*_outline((w, s, e, n)))
    ox, oy = np.asarray(ox), np.asarray(oy)
    width_km = (ox.max() - ox.min()) / 1000.0
    height_km = (oy.max() - oy.min()) / 1000.0

    want = fill if fill is not None else 1.0 - 2.0 * margin
    W, H = int(size[0]), int(size[1])
    # Fit into the map box -- the canvas minus the bands the panel occupies -- and centre
    # the area there. Fitting the whole canvas instead lets the map run under the title
    # on a wide frame, and makes the canvas chooser and the fit disagree about how much
    # of a frame an area really uses.
    map_h = H * (1.0 - PANEL_TOP - PANEL_BOTTOM)
    km_per_px = max(width_km / W, height_km / map_h) / want

    mid_x, mid_y = (ox.max() + ox.min()) / 2.0, (oy.max() + oy.min()) / 2.0
    map_centre_y = PANEL_TOP * H + map_h / 2.0
    cx = W / 2.0 - mid_x / 1000.0 / km_per_px
    cy = map_centre_y + mid_y / 1000.0 / km_per_px
    return Frame(proj=proj, w=W, h=H, ss=int(ss), km_per_px=km_per_px, cx=cx, cy=cy, area=area)
