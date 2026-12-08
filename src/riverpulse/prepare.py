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
RESCALE_CAP = 20.0      # beyond this the cell is not undersized, the match has failed
SNAP_CAP = 10.0         # a snapped cell may not exceed this times the reach's expected flow
SNAP_MIN_FRAC = 0.25    # ... and must carry at least this share of the window's best cell
_FLOOR = 1e-3


@dataclass
class MatchReport:
    """What the matching actually did. Printed, not hidden: it is how you catch bad input."""

    n_reaches: int
    n_no_target: int
    n_snapped: int
    n_rescaled: int
    n_dead: int
    n_snap_rejected: int = 0
    n_rescale_refused: int = 0
    specific_q: float | None = None
    snapped: "np.ndarray | None" = None
    cell_mean: "np.ndarray | None" = None

    def summary(self) -> str:
        def pct(n):
            return f"{n / self.n_reaches:.0%}" if self.n_reaches else "0%"
        return (
            f"{self.n_reaches:,} reaches matched to GloFAS cells\n"
            f"  {self.n_no_target:,} ({pct(self.n_no_target)}) had no usable mean flow in "
            f"HydroRIVERS\n"
            f"    of those, {self.n_snapped:,} were main channels and snapped to the model's own "
            f"channel\n"
            f"    and {self.n_snap_rejected:,} snaps were rejected as implausibly large for the "
            f"reach's catchment\n"
            f"  {self.n_rescaled:,} ({pct(self.n_rescaled)}) were rescaled to the reach's own "
            f"mean flow, and {self.n_rescale_refused:,} were too far off to rescale\n"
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
                main_upland: float = MAIN_UPLAND, proj: str | None = None,
                snap_cap: float = SNAP_CAP):
    """Pick a GloFAS cell for every reach. Returns (flat cell indices, MatchReport).

    Three cases:
      DIS_AV_CMS >= weak_flow                        match on closeness of annual mean
      DIS_AV_CMS <  weak_flow and upland >= main     snap to the nearest plausible channel
      otherwise                                      keep the cell under the midpoint

    The snap takes the NEAREST qualifying cell rather than the largest, and refuses any
    cell carrying more than `snap_cap` times what the reach's own catchment could plausibly
    produce. Taking the largest is how a 1,200 km2 reach ends up with a 300 m3/s trunk from
    two cells away; the plausibility cap is scale-free because it is calibrated from the
    reaches in this very dataset that do have a usable mean.
    """
    q = np.nan_to_num(np.asarray(q, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    lat = np.asarray(lat, float)
    lon = np.asarray(lon, float)
    n_lat, n_lon = len(lat), len(lon)
    if n_lat < 2 or n_lon < 2:
        raise ValueError(f"the grid must have at least 2x2 cells, got {n_lat}x{n_lon}")
    dlat = float(lat[1] - lat[0])
    dlon = float(lon[1] - lon[0])
    for name, axis, d in (("latitude", lat, dlat), ("longitude", lon, dlon)):
        if not np.allclose(np.diff(axis), d, rtol=1e-3, atol=1e-9):
            raise ValueError(f"the {name} axis is not regularly spaced")
    qmean = q.mean(0)

    mlon, mlat = _midpoints(reaches, proj)
    # signed steps, so a south-to-north axis indexes correctly instead of collapsing to row 0
    fy = (mlat - lat[0]) / dlat
    fx = (mlon - lon[0]) / dlon
    iy0 = np.round(fy).astype(int)
    ix0 = np.round(fx).astype(int)
    outside = (iy0 < 0) | (iy0 >= n_lat) | (ix0 < 0) | (ix0 >= n_lon)
    if outside.any():
        k = int(np.argmax(outside))
        raise ValueError(
            f"{int(outside.sum())} reach(es) have midpoints outside the discharge grid, "
            f"the first at {mlat[k]:.3f} N {mlon[k]:.3f} E. Clipping them to the edge would "
            "assign a cell from the wrong river; fetch a grid that covers the area instead."
        )

    dis = np.asarray(reaches["DIS_AV_CMS"].values, float)
    upland = np.asarray(reaches["UPLAND_SKM"].values, float)
    if not np.isfinite(upland).all():
        raise ValueError("UPLAND_SKM contains non-finite values")
    # a NaN mean is an absent mean, not a large one
    no_target = ~(dis >= weak_flow)
    dis = np.where(np.isfinite(dis), dis, 0.0)
    snap = no_target & (upland >= main_upland)
    target = np.log10(np.maximum(dis, _FLOOR))

    # Specific discharge from the reaches that do have a usable mean, used only to judge
    # whether a candidate cell is plausible for a given catchment.
    usable = (~no_target) & (upland > 0)
    specific_q = float(np.median(dis[usable] / upland[usable])) if usable.any() else None
    ceiling = (snap_cap * specific_q * upland) if specific_q else np.full(len(dis), np.inf)

    # First pass: how wet is the best cell anywhere in each reach's window? A snap candidate
    # has to be a real channel, not merely non-zero -- in an arid grid every cell carries a
    # trickle, and a threshold near zero would make the reach's own dry cell "qualify" and
    # the snap would never move at all.
    window_max = np.zeros(len(reaches))
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            yy = np.clip(iy0 + dy, 0, n_lat - 1)
            xx = np.clip(ix0 + dx, 0, n_lon - 1)
            window_max = np.maximum(window_max, qmean[yy, xx])
    snap_floor = SNAP_MIN_FRAC * window_max

    best = np.full(len(reaches), -1, dtype=np.int64)
    best_cost = np.full(len(reaches), np.inf)
    snap_blocked = np.zeros(len(reaches), bool)
    for dy in range(-search, search + 1):
        for dx in range(-search, search + 1):
            yy = np.clip(iy0 + dy, 0, n_lat - 1)
            xx = np.clip(ix0 + dx, 0, n_lon - 1)
            cm = qmean[yy, xx]
            dist = float(np.hypot(dy, dx))
            penalty = DIST_PENALTY * dist
            match_cost = np.abs(np.log10(np.maximum(cm, _FLOOR)) - target) + penalty
            # snapping: nearest wet-enough cell wins, and an implausible one cannot win at all
            wet = (cm > _FLOOR) & (cm >= snap_floor)
            plausible = cm <= ceiling
            snap_cost = np.where(wet & plausible, dist - 1e-6 * np.log10(np.maximum(cm, 1e-6)),
                                 np.inf)
            snap_blocked |= snap & wet & ~plausible
            # case 3 keeps the cell under its own midpoint: distance alone, no magnitude term
            keep_cost = np.full(len(dis), dist)
            cost = np.where(snap, snap_cost, np.where(no_target, keep_cost, match_cost))
            hit = cost < best_cost
            best[hit] = (yy * n_lon + xx)[hit]
            best_cost[hit] = cost[hit]

    # a snap that found nothing plausible falls back to its own midpoint cell
    stranded = snap & ~np.isfinite(best_cost)
    if stranded.any():
        best[stranded] = (iy0 * n_lon + ix0)[stranded]
    if (best < 0).any():
        raise AssertionError("internal error: a reach was left without a cell")

    flat_mean = qmean.ravel()
    dead = q.reshape(len(q), -1)[:, best].max(0) <= 0
    snapped_ok = snap & ~stranded
    report = MatchReport(
        n_reaches=len(reaches), n_no_target=int(no_target.sum()),
        n_snapped=int(snapped_ok.sum()), n_rescaled=0, n_dead=int(dead.sum()),
        n_snap_rejected=int(snap_blocked.sum()), specific_q=specific_q,
        snapped=snapped_ok, cell_mean=flat_mean[best],
    )
    return best, report


def series_from_cells(reaches, q, cells, report: MatchReport,
                      weak_flow: float = WEAK_FLOW, cap: float = RESCALE_CAP) -> np.ndarray:
    """Daily discharge per reach, rescaled where the chosen cell is the wrong size.

    A cell within a factor of `cap` but outside [0.5, 2] of the reach's own long-term mean
    is the 5 km grid failing to resolve a small stream: keep its shape, correct its
    magnitude. Beyond `cap` the match itself has failed, and multiplying a dry cell's
    numerical noise by 50,000 would produce a series with the right mean and no meaning,
    so it is left alone and counted. Snapped reaches are never rescaled, which is read from
    the report rather than re-derived, so the two calls cannot disagree about weak_flow.
    """
    q = np.nan_to_num(np.asarray(q, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    series = q.reshape(len(q), -1)[:, cells].T.astype(np.float32).copy()
    dis = np.asarray(reaches["DIS_AV_CMS"].values, float)
    dis = np.where(np.isfinite(dis), dis, 0.0)
    snapped = report.snapped if report.snapped is not None else np.zeros(len(dis), bool)
    cell_mean = series.mean(1)
    alive = cell_mean > 0
    ratio = np.divide(dis, np.maximum(cell_mean, 1e-12), out=np.zeros_like(dis), where=alive)
    off = ((ratio < RESCALE_LO) | (ratio > RESCALE_HI)) & alive & (dis >= weak_flow) & ~snapped
    refused = off & ((ratio > cap) | (ratio < 1.0 / cap))
    rescale = off & ~refused
    series[rescale] *= ratio[rescale, None].astype(np.float32)
    report.n_rescaled = int(rescale.sum())
    report.n_rescale_refused = int(refused.sum())
    return series
