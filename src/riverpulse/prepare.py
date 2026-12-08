"""Linking river reaches to GloFAS cells, and the colour reference each reach is read against.

THE MATCHING RULE

Every reach takes its daily discharge from one GloFAS cell near its midpoint. Choosing
that cell is the whole problem. The rule used in eighteen hand-built projects was:

    cost = |log10(cell annual mean) - log10(max(DIS_AV_CMS, 1e-3))| + 0.08 * distance

which works wherever HydroRIVERS has a real long-term mean for the reach. In arid regions
it does not. HydroRIVERS reports DIS_AV_CMS = 0.000 for the entire lower Ugab -- 14,723,
24,488 and 29,440 km2 of catchment -- and for the Kuiseb's outlet reach. The 1e-3 floor
turns the target into log10(0.001) = -3, so the matcher goes looking for the emptiest cell
within range, and finds one. Measured over Namibia: 1,277 reaches with more than 1,000 km2
upstream had no usable target, and the lower Ugab and the Kuiseb's mouth came out drawn as
dead channels.

The fix has three cases, not two. A reach with tens of thousands of square kilometres
upstream is a main channel whatever HydroRIVERS says, so it snaps to the model's own
channel; a reach with a small catchment genuinely carries almost nothing, so it is left
alone. Snapping every weak reach -- the first attempt at this -- put 333 m3/s in a 118 km2
Hoarusib headwater by grabbing a main stem's hydrograph from 15 km away.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

WEAK_FLOW = 0.05        # m3/s: below this, HydroRIVERS' mean is not a usable target
MAIN_UPLAND = 1000.0    # km2: at or above this, a reach is a main channel
SEARCH = 2              # cells either side of the midpoint
DIST_PENALTY = 0.08     # cost per cell of distance, as in the reference projects
RESCALE_LO, RESCALE_HI = 0.5, 2.0
_FLOOR = 1e-3


@dataclass
class MatchReport:
    """What the matching actually did. Printed, not hidden: it is how you catch bad input."""

    n_reaches: int
    n_no_target: int
    n_snapped: int
    n_rescaled: int
    n_dead: int

    def summary(self) -> str:
        def pct(n):
            return f"{n / self.n_reaches:.0%}" if self.n_reaches else "0%"
        return (
            f"{self.n_reaches:,} reaches matched to GloFAS cells\n"
            f"  {self.n_no_target:,} ({pct(self.n_no_target)}) had no usable mean flow in "
            f"HydroRIVERS\n"
            f"  {self.n_snapped:,} ({pct(self.n_snapped)}) were main channels and snapped to the "
            f"model's own channel\n"
            f"  {self.n_rescaled:,} ({pct(self.n_rescaled)}) were rescaled to the reach's own "
            f"mean flow\n"
            f"  {self.n_dead:,} ({pct(self.n_dead)}) landed on dead cells -- ones the model "
            f"keeps at zero all year, which is a matching failure, not a dry river"
        )

    def __str__(self) -> str:
        return self.summary()


def _midpoints(reaches, proj: str | None = None):
    """Reach midpoints in lon/lat, measured along the line rather than as a centroid."""
    g = reaches.geometry
    if proj is not None:
        mid = g.to_crs(proj).interpolate(0.5, normalized=True).to_crs(4326)
        return np.asarray(mid.x.values, float), np.asarray(mid.y.values, float)
    # Without a projection, interpolate through shapely rather than the GeoSeries: the
    # GeoSeries method warns about measuring length in degrees, and over a single reach on
    # a 0.05 degree grid that inaccuracy cannot move the answer by a whole cell.
    import shapely
    pts = shapely.line_interpolate_point(np.asarray(g.values, dtype=object), 0.5, normalized=True)
    return (np.asarray([p.x for p in pts], float), np.asarray([p.y for p in pts], float))


def match_cells(reaches, q, lat, lon, search: int = SEARCH, weak_flow: float = WEAK_FLOW,
                main_upland: float = MAIN_UPLAND, proj: str | None = None, **_ignored):
    """Pick a GloFAS cell for every reach. Returns (flat cell indices, MatchReport).

    Three cases:
      DIS_AV_CMS >= weak_flow                        match on closeness of annual mean
      DIS_AV_CMS <  weak_flow and upland >= main     snap to the largest mean nearby
      otherwise                                      leave it on a quiet cell
    """
    q = np.asarray(q)
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    n_lat, n_lon = len(lat), len(lon)
    step = abs(float(lat[1] - lat[0])) if n_lat > 1 else abs(float(lon[1] - lon[0]))
    qmean = q.mean(0)

    mlon, mlat = _midpoints(reaches, proj)
    iy0 = np.clip(np.round((lat[0] - mlat) / step).astype(int), 0, n_lat - 1)
    ix0 = np.clip(np.round((mlon - lon[0]) / step).astype(int), 0, n_lon - 1)

    dis = np.asarray(reaches["DIS_AV_CMS"].values, float)
    upland = np.asarray(reaches["UPLAND_SKM"].values, float)
    no_target = dis < weak_flow
    snap = no_target & (upland >= main_upland)
    target = np.log10(np.maximum(dis, _FLOOR))

    best = np.full(len(reaches), -1, dtype=np.int64)
    best_cost = np.full(len(reaches), np.inf)
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            yy = np.clip(iy0 + dy, 0, n_lat - 1)
            xx = np.clip(ix0 + dx, 0, n_lon - 1)
            cm = qmean[yy, xx]
            penalty = DIST_PENALTY * float(np.hypot(dy, dx))
            match_cost = np.abs(np.log10(np.maximum(cm, _FLOOR)) - target) + penalty
            snap_cost = -np.log10(np.maximum(cm, 1e-6)) + penalty
            cost = np.where(snap, snap_cost, match_cost)
            hit = cost < best_cost
            best[hit] = (yy * n_lon + xx)[hit]
            best_cost[hit] = cost[hit]

    flat_mean = qmean.ravel()
    dead = q.reshape(len(q), -1)[:, best].max(0) <= 0
    report = MatchReport(n_reaches=len(reaches), n_no_target=int(no_target.sum()),
                         n_snapped=int(snap.sum()), n_rescaled=0, n_dead=int(dead.sum()))
    report._snap = snap            # carried so series_from_cells does not re-derive it
    report._cell_mean = flat_mean[best]
    return best, report


def series_from_cells(reaches, q, cells, report: MatchReport, weak_flow: float = WEAK_FLOW,
                      **_ignored) -> np.ndarray:
    """Daily discharge per reach, rescaled where the chosen cell is the wrong size.

    A cell more than a factor of two away from the reach's own long-term mean is the 5 km
    grid failing to resolve a small stream, so its daily shape is kept and its magnitude
    corrected. Reaches that were snapped are never rescaled: a zero mean is not a target.
    """
    q = np.asarray(q)
    series = q.reshape(len(q), -1)[:, cells].T.astype(np.float32).copy()
    dis = np.asarray(reaches["DIS_AV_CMS"].values, float)
    cell_mean = np.maximum(series.mean(1), 1e-4)
    ratio = dis / cell_mean
    rescale = ((ratio < RESCALE_LO) | (ratio > RESCALE_HI)) & (dis >= weak_flow)
    series[rescale] *= ratio[rescale, None].astype(np.float32)
    report.n_rescaled = int(rescale.sum())
    return series
