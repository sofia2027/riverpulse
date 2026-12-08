"""Is the model worth trusting here? Three diagnostics, ported from the Namibia work.

GloFAS is a global model. Anyone using it for real work validates it against their own
catchment, and nothing here substitutes for that. What these do is surface the things
that are invisible in a finished picture: reaches matched to cells that carry no water,
flood peaks that grow or shrink on the way downstream, and basins the model's own network
drains far less than their neighbours.

The peak profile is the one worth knowing about. Transmission loss has an unambiguous
signature -- peak discharge falling while catchment area grows -- and a global routing
model without channel-bed infiltration cannot produce it. Measured on Namibia's seven
ephemeral coastal basins, none showed a declining peak.
"""
from __future__ import annotations

import numpy as np

DECLINE_THRESHOLD = 0.20    # a fall smaller than this is noise, not transmission loss
SUSPECT_FACTOR = 0.2        # a basin this far below the median of its neighbours is odd
FLOW_THRESHOLD = 1.0        # m3/s above which a reach counts as flowing


def match_quality(prepared) -> str:
    """What the reach-to-cell matching did, in words."""
    return prepared.report.summary()


def peak_profile(prepared, zones: int = 6, basin=None) -> list[dict]:
    """Biggest flow and days flowing, in equal-count zones from headwaters to mouth.

    Zones are ordered by upstream catchment area rather than by distance, so the profile
    does not depend on the river network being drawn as one connected chain -- which in
    HydroRIVERS it often is not.
    """
    upland = prepared.upland
    q = prepared.q
    keep = np.arange(len(upland))
    if basin is not None:
        keep = np.where(np.asarray(prepared.reaches["MAIN_RIV"].values) == basin)[0]
    if len(keep) < zones:
        zones = max(len(keep), 1)
    order = keep[np.argsort(upland[keep])]
    out = []
    for i, chunk in enumerate(np.array_split(order, zones), start=1):
        if not len(chunk):
            continue
        sub = q[chunk]
        out.append({
            "zone": i,
            "upland_min": float(upland[chunk].min()),
            "upland_max": float(upland[chunk].max()),
            "peak": float(sub.max()),
            "peak_date": prepared.dates[int(np.unravel_index(sub.argmax(), sub.shape)[1])],
            "days_flowing": float(np.median((sub > FLOW_THRESHOLD).sum(axis=1))),
        })
    return out


def loses_peak(profile: list[dict], threshold: float = DECLINE_THRESHOLD) -> bool:
    """True when the flood peak tops out before the mouth and falls meaningfully after.

    Both halves matter. Requiring only "the top zone is not the last" calls a tie a
    decline, which is how a flat profile of four identical values once got reported as
    41% transmission loss.
    """
    if len(profile) < 2:
        return False
    peaks = [p["peak"] for p in profile]
    top = int(np.argmax(peaks))
    if top == len(peaks) - 1 or peaks[top] <= 0:
        return False
    return (1.0 - peaks[-1] / peaks[top]) >= threshold


def drainage_comparison(prepared, min_upland: float = 1000.0, keep: int = 12) -> list[dict]:
    """Flow per unit catchment for each basin, with outliers flagged.

    Neighbouring basins should be broadly comparable. One an order of magnitude below the
    others is not a rainfall gradient, it is the model's network sending that catchment's
    water somewhere else -- which is a question for the model's authors, not something a
    reanalysis can settle on its own.
    """
    main = np.asarray(prepared.reaches["MAIN_RIV"].values)
    upland = prepared.upland
    mean_flow = prepared.q.mean(axis=1)
    rows = []
    areas = {b: float(upland[main == b].max()) for b in np.unique(main)}
    # Comparing a 42 km2 basin's flow per unit catchment against the Orange's says
    # nothing. Keep the basins big enough to be neighbours of each other; if none clear
    # the floor, keep the largest few so the table is never empty.
    big = [b for b, a in areas.items() if a >= min_upland]
    if not big:
        big = sorted(areas, key=areas.get, reverse=True)[:keep]
    for b in sorted(big, key=areas.get, reverse=True)[:keep]:
        sel = np.where(main == b)[0]
        area = areas[b]
        if area <= 0:
            continue
        best = float(mean_flow[sel].max())
        rows.append({"basin": b, "upland": area, "best_mean": best,
                     "per_10k_km2": best / area * 1e4, "n_reaches": int(len(sel)),
                     "suspect": False})
    if not rows:
        return rows
    rows.sort(key=lambda r: -r["per_10k_km2"])
    med = float(np.median([r["per_10k_km2"] for r in rows]))
    for r in rows:
        r["suspect"] = bool(med > 0 and r["per_10k_km2"] < SUSPECT_FACTOR * med)
    return rows


def verdict(profile: list[dict], threshold: float = DECLINE_THRESHOLD) -> str:
    """One sentence about what the profile shows, read off the profile rather than a flag."""
    if len(profile) < 2:
        return "too few reaches here to read a profile"
    peaks = [p["peak"] for p in profile]
    top = int(np.argmax(peaks))
    if peaks[top] <= 0:
        return "the model puts no flow in this basin at all"
    fall = 1.0 - peaks[-1] / peaks[top]
    if top == len(peaks) - 1:
        return ("the peak is highest in the lowest zone: the model carries the flood all "
                "the way down, which a sand-bed river does not")
    if fall >= threshold:
        return (f"the peak tops out in zone {top + 1} and is {fall:.0%} lower by the mouth: "
                "the model does take water out of the channel here")
    return (f"the peak tops out in zone {top + 1} but is only {fall:.0%} lower by the mouth, "
            "which is too little to call transmission loss")


def report(prepared, zones: int = 6, basins: int = 4) -> str:
    """Every diagnostic, as one block of text to read or paste into a note.

    The peak profile is reported per basin as well as for the area as a whole: pooling a
    multi-basin country into one set of zones lets the largest basin speak for all of
    them, which is how a careful reader gets a confident answer about the wrong river.
    """
    lines = ["=" * 78, "MATCH QUALITY", "=" * 78, match_quality(prepared), ""]

    def _profile_block(title, prof):
        block = ["=" * 78, title, "=" * 78,
                 "Zones hold equal numbers of reaches, ordered by upstream catchment area.",
                 ""]
        for z in prof:
            block.append(
                f"  zone {z['zone']}  catchment {z['upland_min']:9,.0f} to "
                f"{z['upland_max']:9,.0f} km2   peak {z['peak']:9,.1f} m3/s on "
                f"{z['peak_date']}   typical reach flows {z['days_flowing']:4.0f}/"
                f"{prepared.q.shape[1]} days")
        block += ["", f"  >> {verdict(prof)}", ""]
        return block

    lines += _profile_block("PEAK FLOW FROM HEADWATERS TO MOUTH, WHOLE AREA",
                            peak_profile(prepared, zones=zones))

    rows = drainage_comparison(prepared)
    # profile the biggest basins, not the ones that happen to top the per-area ranking
    for r in sorted(rows, key=lambda x: -x["upland"])[:basins]:
        prof = peak_profile(prepared, zones=zones, basin=r["basin"])
        if len(prof) >= 2:
            lines += _profile_block(
                f"BASIN {r['basin']}  ({r['upland']:,.0f} km2, {r['n_reaches']} reaches)", prof)

    if len(rows) > 1:
        lines += ["=" * 78, "FLOW PER UNIT CATCHMENT, BY BASIN", "=" * 78,
                  "  Neighbouring basins should be broadly comparable. One an order of "
                  "magnitude below", "  the others is a question for the model's authors.",
                  "", "  basin            catchment km2    best mean   per 10,000 km2", ""]
        for r in rows[:12]:
            flag = "  <-- far below its neighbours" if r["suspect"] else ""
            lines.append(f"  {str(r['basin'])[:14]:<14} {r['upland']:14,.0f} "
                         f"{r['best_mean']:12.3f} {r['per_10k_km2']:14.2f}{flag}")

    lines += ["", "GloFAS is a global model, not a measurement. Validate it against gauge "
              "records for your", "own catchment before you rely on it, and compare these "
              "with the daily-mean column of", "that record, never with an instantaneous peak."]
    return "\n".join(lines)
