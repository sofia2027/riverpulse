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

THE SIZE OF THE FLOW

A 5 km cell holds more than one small stream, so a reach below MAIN_UPLAND takes the shape of
its cell's year and the size of its own HydroRIVERS mean. A main channel keeps the model's
flow as it is. HydroRIVERS gives natural flow averaged over 1971-2000, and scaling main
channels to that put 603 m3/s in the Miami River, where GloFAS peaks at 71, and made every
wet or dry year an average one.

The exception, at any size, is a cell with more than NEIGHBOUR times the reach's own mean.
That is a bigger river passing by: the Chobe drew the Zambezi's 604 m3/s and Kanab Creek the
Colorado's 293. GloFAS's own catchment map agrees. Up to five times too large, four cells in
five are on the right river; beyond that, one in five. Such a cell is always scaled down.

Checked against US river gauges for 2019 and 2025, at the 490 gauged main channels that
scaling would have changed: the model's own flow is nearer to the gauge in 76% of cases, and
typically misses the year's mean by a factor of 1.6, against 2.9 when scaled. Below 1,000 km2
the two come out even.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _clean(q) -> np.ndarray:
    """float32 with no NaNs, copying only when something actually needs changing.

    read_glofas already cleans, and for a continental window each extra nan_to_num is
    another ~850 MB copy of the same array.
    """
    a = np.asarray(q)
    if a.dtype == np.float32 and not np.isnan(a).any():
        return a
    return np.nan_to_num(a.astype(np.float32, copy=False), nan=0.0, posinf=0.0, neginf=0.0)

WEAK_FLOW = 0.05        # m3/s: below this, HydroRIVERS' mean is not a usable target
MAIN_UPLAND = 1000.0    # km2: at or above this, a reach is a main channel
SEARCH = 2              # cells either side of the midpoint
DIST_PENALTY = 0.08     # cost per cell of distance, as in the reference projects
RESCALE_LO, RESCALE_HI = 0.5, 2.0
RESCALE_CAP = 20.0      # beyond this the cell is not undersized, the match has failed
NEIGHBOUR = 5.0         # a cell this many times too large is on a bigger river next door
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
    n_main_kept: int = 0
    main_upland: float = MAIN_UPLAND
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
            f"    {self.n_main_kept:,} main channels were off as well, and keep the model's own flow\n"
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
    q = _clean(q)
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
    # a floor so the ceiling never falls below what a single small cell plausibly carries
    ceiling = (np.maximum(snap_cap * specific_q * upland, weak_flow)
               if specific_q else np.full(len(dis), np.inf))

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
            # Case 3 prefers the cell under its own midpoint, but the same plausibility
            # ceiling applies. A 0.05 degree cell is about 5 km across and can hold a
            # trunk and a tributary at once: without this, a 40 km2 headwater next to the
            # Orange inherits the Orange's flood, which is what Namibia showed at 3,827
            # m3/s in a zone of 30-45 km2 catchments. Where nothing nearby is plausible,
            # prefer the quietest cell rather than the nearest.
            keep_cost = np.where(plausible, dist,
                                 1e3 + np.log10(np.maximum(cm, 1e-6)) + 1e-3 * dist)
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
        n_snap_rejected=int(snap_blocked.sum()), main_upland=float(main_upland),
        specific_q=specific_q,
        snapped=snapped_ok, cell_mean=flat_mean[best],
    )
    return best, report


def series_from_cells(reaches, q, cells, report: MatchReport,
                      weak_flow: float = WEAK_FLOW, cap: float = RESCALE_CAP) -> np.ndarray:
    """Daily discharge per reach, rescaled where the chosen cell is the wrong size.

    A cell outside [0.5, 2] of a small stream's own long-term mean is the 5 km grid failing
    to resolve it: keep its shape, correct its magnitude. The grid does resolve a main
    channel, so there the model's flow stands, unless the cell is more than NEIGHBOUR times
    too large and so belongs to a bigger river, which no reach should carry.

    A cell more than `cap` times too small means the match itself has failed, and multiplying
    a dry cell's numerical noise by 50,000 would produce a series with the right mean and no
    meaning, so it is left alone and counted. Snapped reaches are never rescaled. That, and
    main_upland, are read from the report rather than re-derived, so the two calls cannot
    disagree about either.
    """
    q = _clean(q)
    series = q.reshape(len(q), -1)[:, cells].T.astype(np.float32).copy()
    dis = np.asarray(reaches["DIS_AV_CMS"].values, float)
    dis = np.where(np.isfinite(dis), dis, 0.0)
    snapped = report.snapped if report.snapped is not None else np.zeros(len(dis), bool)
    main = np.asarray(reaches["UPLAND_SKM"].values, float) >= report.main_upland
    cell_mean = series.mean(1)
    alive = cell_mean > 0
    ratio = np.divide(dis, np.maximum(cell_mean, 1e-12), out=np.zeros_like(dis), where=alive)
    off = ((ratio < RESCALE_LO) | (ratio > RESCALE_HI)) & alive & (dis >= weak_flow) & ~snapped
    refused = off & (ratio > cap)
    kept = off & ~refused & main & (ratio >= 1.0 / NEIGHBOUR)
    rescale = off & ~refused & ~kept
    series[rescale] *= ratio[rescale, None].astype(np.float32)
    report.n_rescaled = int(rescale.sum())
    report.n_rescale_refused = int(refused.sum())
    report.n_main_kept = int(kept.sum())
    return series


# ---------------------------------------------------------------- the prepared dataset

import json as _json          # noqa: E402
import pathlib as _pathlib    # noqa: E402
from dataclasses import field as _field   # noqa: E402

EPS = 0.2       # m3/s added to both sides of the colour ratio


def build_segments(reaches, frame_obj) -> dict:
    """Reach geometry as 2-point pixel segments, ordered north to south.

    Drawing back to front is what makes nearer ribbons overlap farther ones, and sorting
    by the southernmost endpoint is how the reference projects get it.
    """
    rp = reaches.to_crs(frame_obj.proj)
    tol = frame_obj.km_per_px * 1000.0 / frame_obj.ss * 0.8
    a_list, b_list, owner = [], [], []
    for k, geom in enumerate(rp.geometry.simplify(tol)):
        if geom.is_empty:
            continue
        parts = list(geom.geoms) if geom.geom_type.startswith("Multi") else [geom]
        for part in parts:
            if part.geom_type != "LineString" or len(part.coords) < 2:
                continue
            xy = np.asarray(part.coords)[:, :2]
            px, py = frame_obj.to_px(xy[:, 0], xy[:, 1])
            pts = np.c_[px, py].astype(np.float32)
            a_list.append(pts[:-1])
            b_list.append(pts[1:])
            owner.append(np.full(len(pts) - 1, k, dtype=np.int32))
    if not a_list:
        raise ValueError("no drawable river geometry after simplification")
    seg_a = np.concatenate(a_list)
    seg_b = np.concatenate(b_list)
    seg_owner = np.concatenate(owner)
    order = np.argsort(np.maximum(seg_a[:, 1], seg_b[:, 1]), kind="stable")
    return {"seg_a": seg_a[order], "seg_b": seg_b[order], "seg_owner": seg_owner[order]}


def _reference(q: np.ndarray, how) -> tuple[np.ndarray, str]:
    """Per-reach value that today's flow is read against, and a label for the legend."""
    # No floor here: a genuine zero is the whole point of an ephemeral river, and eps in
    # colour_ratio is what keeps the ratio finite. Flooring the reference instead would
    # make a dry bed read as slightly below normal rather than exactly normal.
    if callable(how):
        return np.maximum(np.asarray(how(q), float), 0.0), "a custom reference"
    if how == "median":
        return np.maximum(np.median(q, axis=1), 0.0), "the reach's own median for the year"
    if how == "q95":
        # In hydrology Q95 is a LOW-flow index: the discharge exceeded 95% of the time.
        # What this computes is the opposite, a high-flow value, so the name is a trap.
        import warnings
        warnings.warn(
            "reference='q95' computes the 95th percentile of daily flow, a HIGH-flow "
            "value. In hydrology Q95 is the flow exceeded 95% of the time, which is a "
            "low-flow index. Use reference='p95' to say what you mean.",
            UserWarning, stacklevel=3)
        how = "p95"
    if how == "p95":
        return (np.maximum(np.quantile(q, 0.95, axis=1), 0.0),
                "the reach's own 95th percentile of daily flow")
    raise ValueError(f"reference must be 'median', 'p95' or a callable, not {how!r}")


@dataclass
class Prepared:
    """A river network with a discharge series per reach, ready to draw."""

    q: np.ndarray
    dates: list
    reaches: object
    frame: object
    report: MatchReport
    seg_a: np.ndarray
    seg_b: np.ndarray
    seg_owner: np.ndarray
    reference: object = "median"
    eps: float = EPS
    system_version: str = "4_0"
    year: int | None = None
    ref: np.ndarray = _field(default=None, repr=False)
    reference_label: str = _field(default="", repr=False)

    def __post_init__(self):
        if self.ref is None:
            self.ref, self.reference_label = _reference(self.q, self.reference)

    @property
    def upland(self) -> np.ndarray:
        return np.asarray(self.reaches["UPLAND_SKM"].values, float)

    @property
    def outlet(self) -> np.ndarray:
        """Reaches by which water leaves the area.

        NEXT_DOWN == 0 is a true sea outlet, but the network is clipped to the area while
        NEXT_DOWN is global, so a river flowing on into a neighbouring country has a
        downstream id that is simply not present. Counting only the first kind would omit
        the Rhine from Germany and part of the Orange from South Africa. That holds for a
        river on its way to an inland sea too: the Okavango leaves Namibia for its delta in
        Botswana. A river that ends in a pan inside the area does not leave it.
        """
        nd = np.asarray(self.reaches["NEXT_DOWN"].values)
        here = set(np.asarray(self.reaches["HYRIV_ID"].values).tolist())
        crosses = np.array([x != 0 and x not in here for x in nd])
        return crosses | self.sea_outlet

    @property
    def sea_outlet(self) -> np.ndarray:
        """The subset of outlets that end at the sea inside this area."""
        return ((np.asarray(self.reaches["NEXT_DOWN"].values) == 0)
                & (np.asarray(self.reaches["ENDORHEIC"].values) == 0))

    def colour_ratio(self, day: int) -> np.ndarray:
        """log10 of today's flow against the reach's own reference, with eps on both sides.

        The epsilon is what lets an ephemeral river work on the same scale as a permanent
        one: a bed whose median is zero reads as 'usual' when dry and lights up when it runs.
        """
        q = np.maximum(self.q[:, int(day)], 0.0)
        num = np.maximum(q + self.eps, _FLOOR)
        den = np.maximum(self.ref + self.eps, _FLOOR)
        return np.log10(num / den)

    def day_index(self, date: str) -> int:
        try:
            return self.dates.index(str(date))
        except ValueError:
            raise ValueError(
                f"{date!r} is not in this dataset, which runs "
                f"{self.dates[0]} to {self.dates[-1]}") from None

    def save(self, path) -> _pathlib.Path:
        p = _pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            p, q=self.q, dates=np.array(self.dates), ref=self.ref,
            seg_a=self.seg_a, seg_b=self.seg_b, seg_owner=self.seg_owner)
        area = getattr(self.frame, "area", None)
        meta = {
            "frame": {"proj": self.frame.proj, "w": self.frame.w, "h": self.frame.h,
                      "ss": self.frame.ss, "km_per_px": self.frame.km_per_px,
                      "cx": self.frame.cx, "cy": self.frame.cy},
            "area": None if area is None else {
                "name": area.name, "continent_code": area.continent_code,
                "wkt": area.geometry.wkt},
            "reference_label": self.reference_label, "eps": self.eps,
            "system_version": self.system_version, "year": self.year,
            "report": {k: int(v) for k, v in vars(self.report).items()
                       if isinstance(v, (int, np.integer, bool))},
        }
        p.with_suffix(".json").write_text(_json.dumps(meta, indent=1), encoding="utf-8")
        self.reaches.to_file(p.with_suffix(".gpkg"), driver="GPKG")
        return p


def load(path) -> Prepared:
    """A Prepared saved earlier, with its frame and reference intact."""
    import geopandas as gpd

    from .frame import Frame

    p = _pathlib.Path(path)
    z = np.load(p, allow_pickle=False)
    meta = _json.loads(p.with_suffix(".json").read_text(encoding="utf-8"))
    from .area import Area

    fm = meta["frame"]
    area_obj = None
    if meta.get("area"):
        from shapely import wkt as _wkt
        area_obj = Area(name=meta["area"]["name"], geometry=_wkt.loads(meta["area"]["wkt"]),
                        continent_code=meta["area"]["continent_code"])
    frame_obj = Frame(proj=fm["proj"], w=fm["w"], h=fm["h"], ss=fm["ss"],
                      km_per_px=fm["km_per_px"], cx=fm["cx"], cy=fm["cy"], area=area_obj)
    r = dict(meta["report"])
    rep = MatchReport(**{k: r.get(k, 0) for k in
                         ("n_reaches", "n_no_target", "n_snapped", "n_rescaled", "n_dead",
                          "n_snap_rejected", "n_rescale_refused", "n_main_kept")})
    out = Prepared(q=z["q"], dates=[str(d) for d in z["dates"]],
                   reaches=gpd.read_file(p.with_suffix(".gpkg")), frame=frame_obj, report=rep,
                   seg_a=z["seg_a"], seg_b=z["seg_b"], seg_owner=z["seg_owner"],
                   eps=meta["eps"], ref=z["ref"], system_version=meta.get("system_version", "4_0"),
                   year=meta.get("year"))
    out.reference_label = meta["reference_label"]
    return out


def prepare(bundle, min_upland: float | None = None, reference="median", eps: float = EPS,
            search: int = SEARCH, weak_flow: float = WEAK_FLOW,
            main_upland: float = MAIN_UPLAND, progress=None) -> Prepared:
    """Attach GloFAS discharge to every reach and lay the network out on the frame.

    `min_upland` drops reaches below that catchment size. It is a second, tighter filter
    on top of whatever `fetch()` already applied, so the same downloaded network can be
    drawn at several densities without fetching again.

    `main_upland` is the catchment, in km2, from which a reach counts as a main channel. Main
    channels show the flow GloFAS gives them, unless their cell is on a bigger river next
    door. Smaller streams are scaled to their own mean flow in HydroRIVERS where the 5 km
    grid is off by more than two.
    """
    # Never filter the caller's bundle in place: prepare(b, min_upland=1000) followed by
    # prepare(b, min_upland=100) would then draw from the already-thinned network and
    # quietly return the denser request at the sparser density.
    reaches = bundle.reaches
    if min_upland is not None:
        keep = np.asarray(reaches["UPLAND_SKM"].values, float) >= float(min_upland)
        if not keep.any():
            raise ValueError(
                f"no reach has at least {min_upland:g} km2 upstream; the largest here is "
                f"{float(reaches['UPLAND_SKM'].max()):,.0f} km2")
        reaches = reaches[keep].reset_index(drop=True)
    cells, report = match_cells(reaches, bundle.q, bundle.lat, bundle.lon,
                                search=search, weak_flow=weak_flow, main_upland=main_upland,
                                proj=bundle.frame.proj)
    series = series_from_cells(reaches, bundle.q, cells, report, weak_flow=weak_flow)
    seg = build_segments(reaches, bundle.frame)
    return Prepared(q=series, dates=list(bundle.dates), reaches=reaches,
                    frame=bundle.frame, report=report, reference=reference, eps=eps,
                    system_version=getattr(bundle, "system_version", "4_0"),
                    year=getattr(bundle, "year", None), **seg)
