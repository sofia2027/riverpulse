"""Task 14: the diagnostics that say whether GloFAS is worth trusting here."""
import numpy as np
import pytest

from riverpulse import check
from conftest import fixture_reaches, prepared


def _with_profile(peaks):
    """A Prepared whose reaches peak at given values, ordered by catchment."""
    rs = fixture_reaches()
    n = len(rs)
    q = np.zeros((n, 20), dtype=np.float32)
    order = np.argsort(rs.UPLAND_SKM.values)
    for rank, idx in enumerate(order):
        q[idx, 5] = peaks[int(rank * len(peaks) / n)]
    return prepared(q=q)


def test_match_quality_reports_the_counts():
    out = check.match_quality(prepared())
    for word in ("reaches", "snapped", "dead"):
        assert word in out


def test_peak_profile_zones_are_ordered_by_catchment():
    z = check.peak_profile(prepared(), zones=4)
    assert len(z) == 4
    assert [x["upland_max"] for x in z] == sorted(x["upland_max"] for x in z)


def test_peak_profile_reports_peak_and_days_flowing_per_zone():
    z = check.peak_profile(prepared(), zones=3)
    assert {"zone", "upland_min", "upland_max", "peak", "days_flowing"} <= set(z[0])


def test_a_declining_peak_is_detected():
    z = check.peak_profile(_with_profile([1, 10, 100, 40, 12]), zones=5)
    assert check.loses_peak(z)
    assert z[-1]["peak"] < max(x["peak"] for x in z)


def test_a_rising_peak_is_not_a_decline():
    assert not check.loses_peak(check.peak_profile(_with_profile([1, 5, 20, 60, 200]), zones=5))


def test_a_tie_across_zones_is_not_called_a_decline():
    assert not check.loses_peak(check.peak_profile(_with_profile([25, 25, 25, 25, 25]), zones=5))


def test_a_decline_under_the_threshold_is_not_called_a_decline():
    # tops out in zone 3 but only 10% down by the mouth: noise, not transmission loss
    assert not check.loses_peak(check.peak_profile(_with_profile([1, 5, 100, 95, 90]), zones=5))


def test_drainage_comparison_gives_flow_per_unit_catchment():
    rows = check.drainage_comparison(prepared())
    assert {"basin", "upland", "best_mean", "per_10k_km2", "suspect"} <= set(rows[0])
    assert rows[0]["per_10k_km2"] >= rows[-1]["per_10k_km2"]


def test_an_implausibly_low_basin_is_flagged():
    p = prepared()
    main = np.asarray(p.reaches["MAIN_RIV"].values).copy()
    main[: len(main) // 2] = 999            # a second basin
    p.reaches.loc[:, "MAIN_RIV"] = main
    p.q[: len(main) // 2] *= 0.001          # starve it
    rows = check.drainage_comparison(p)
    assert any(r["suspect"] for r in rows)


def test_report_runs_every_diagnostic():
    out = check.report(prepared())
    assert "MATCH QUALITY" in out and "PEAK" in out


def test_the_verdict_describes_what_the_profile_actually_shows():
    """The old wording said "highest in the lowest zone" whenever loses_peak was false,
    including when the peak topped out in zone 4 and fell 10% -- false about the user's
    own data, in the diagnostic whose whole point is honesty."""
    out = check.report(_with_profile([1, 5, 100, 95, 90]), zones=5)
    assert "highest in the lowest zone" not in out
    assert "zone 3" in out or "zone 4" in out


def test_the_report_covers_each_basin_separately():
    p = prepared()
    main = np.asarray(p.reaches["MAIN_RIV"].values).copy()
    main[: len(main) // 2] = 777
    p.reaches.loc[:, "MAIN_RIV"] = main
    out = check.report(p)
    assert out.count("PEAK FLOW") >= 1
    assert "777" in out


def test_the_basin_table_leaves_out_basins_too_small_to_compare():
    """Found by running Namibia: the table was ranking 42 km2 basins against the Orange."""
    rows = check.drainage_comparison(prepared(), min_upland=1000.0)
    assert all(r["upland"] >= 1000.0 for r in rows)


def test_the_basin_table_keeps_the_largest_when_none_clear_the_floor():
    rows = check.drainage_comparison(prepared(), min_upland=1e9)
    assert rows and len(rows) <= 12
