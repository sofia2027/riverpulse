"""Task 8: how a reach's flow is read against its own normal, and how it reaches the canvas."""
import numpy as np
import pytest

import riverpulse
from conftest import fixture_reaches, prepared


def test_median_plus_epsilon_reads_a_dry_bed_as_usual():
    p = prepared(q=np.zeros((1, 365)), reference="median", eps=0.2)
    assert p.colour_ratio(0)[0] == pytest.approx(0.0, abs=1e-9)


def test_a_dry_bed_that_runs_lights_up():
    q = np.zeros((1, 365), dtype=np.float32)
    q[0, 100] = 50.0
    p = prepared(q=q, reference="median", eps=0.2)
    assert p.colour_ratio(100)[0] > 2.0


def test_eps_zero_reproduces_the_plain_median_scale():
    q = np.full((1, 365), 10.0, dtype=np.float32)
    q[0, 5] = 100.0
    p = prepared(q=q, reference="median", eps=0.0)
    assert p.colour_ratio(5)[0] == pytest.approx(1.0, abs=1e-6)


def test_the_high_percentile_reference_is_available():
    vals = np.arange(365.0, dtype=np.float32)[None, :]
    p = prepared(q=vals, reference="p95")
    assert p.ref[0] == pytest.approx(float(np.quantile(vals, 0.95)), rel=1e-5)


def test_a_callable_reference_is_accepted():
    p = prepared(q=np.ones((1, 365), dtype=np.float32),
                 reference=lambda a: np.full(a.shape[0], 7.0))
    assert p.ref[0] == pytest.approx(7.0)


def test_an_unknown_reference_name_is_refused():
    with pytest.raises(ValueError, match="p95"):
        prepared(reference="mean")


def test_an_all_dry_network_still_produces_finite_ratios():
    p = prepared(q=np.zeros((20, 365)), reference="p95")
    assert np.isfinite(p.colour_ratio(0)).all()


def test_segments_are_ordered_north_to_south():
    p = prepared()
    y = np.maximum(p.seg_a[:, 1], p.seg_b[:, 1])
    assert (np.diff(y) >= -1e-6).all()


def test_every_segment_belongs_to_a_reach():
    p = prepared()
    assert p.seg_owner.max() < len(p.q)
    assert len(p.seg_owner) == len(p.seg_a) == len(p.seg_b)


def test_segments_land_inside_the_frame():
    p = prepared()
    assert p.seg_a[:, 0].min() > -p.frame.w and p.seg_a[:, 0].max() < 2 * p.frame.w


def test_outlet_flags_reaches_with_no_downstream():
    p = prepared()
    assert p.outlet.dtype == bool
    assert p.outlet.sum() == int(((fixture_reaches().NEXT_DOWN == 0)
                                  & (fixture_reaches().ENDORHEIC == 0)).sum())


def test_save_and_load_round_trip(tmp_path):
    p = prepared()
    p.save(tmp_path / "r.npz")
    q = riverpulse.prepare.load(tmp_path / "r.npz")
    assert np.array_equal(p.q, q.q) and q.dates == p.dates
    assert q.frame.proj == p.frame.proj
    assert q.frame.km_per_px == pytest.approx(p.frame.km_per_px)
    assert np.allclose(q.ref, p.ref)


def test_the_reference_basis_is_reported_for_the_legend():
    assert "median" in prepared(reference="median").reference_label.lower()
    assert "95" in prepared(reference="p95").reference_label
