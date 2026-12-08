"""Task 3: every constant the eighteen hand-built projects hardcoded, derived.

The projection is tested for equality against the hand-tuned values, because the rule
reproduces them. The frame fit and the ribbon scale are tested as properties, because
measurement showed they cannot be reproduced: across the six reference projects the area
fills 70% to 104% of the frame and H_MAX/H ranges 2.8% to 7.0%. Those were aesthetic
choices, not consequences. See the revised acceptance test in the design document.
"""
import math

import numpy as np
import pytest

import riverpulse
from conftest import area_from_bbox, corners_in_px, frame_of, parse_proj

# bbox (w, s, e, n) -> hand-tuned (lat_1, lat_2, lat_0, lon_0) from the reference projects
REF = {
    "za": ((15.5, -35.2, 33.5, -21.5), (-33.0, -24.0, -28.5, 24.5)),
    "na": ((11.4, -29.3, 25.9, -16.4), (-27.0, -19.0, -22.5, 18.5)),
    "de": ((5.6, 47.1, 15.3, 55.2), (48.0, 54.0, 51.2, 10.4)),
    "us": ((-125, 24.5, -66.5, 49.5), (29.5, 45.5, 37.5, -96.0)),
    "sa": ((34.4, 16.2, 55.8, 32.3), (19.0, 29.0, 24.0, 45.0)),
    "cd": ((12.0, -13.6, 31.4, 5.5), (-10.0, 2.0, -4.0, 21.8)),
}


@pytest.mark.parametrize("key", list(REF))
def test_derived_projection_matches_the_hand_tuned_one(key):
    bbox, (p1, p2, lat0, lon0) = REF[key]
    got = parse_proj(riverpulse.frame(area_from_bbox(bbox)).proj)
    assert abs(min(got["lat_1"], got["lat_2"]) - p1) < 1.0
    assert abs(max(got["lat_1"], got["lat_2"]) - p2) < 1.0
    assert abs(got["lat_0"] - lat0) < 1.0
    assert abs(got["lon_0"] - lon0) < 1.0


@pytest.mark.parametrize("key", list(REF))
def test_the_whole_area_fits_inside_the_map_box_with_the_margin(key):
    """The map box is the canvas minus the bands the panel occupies, so the area is
    fitted and centred there rather than across the whole frame."""
    from riverpulse.frame import PANEL_BOTTOM, PANEL_TOP
    f = riverpulse.frame(area_from_bbox(REF[key][0]), size=(1080, 1350), margin=0.08)
    px, py = corners_in_px(f, REF[key][0])
    map_h = f.h * (1.0 - PANEL_TOP - PANEL_BOTTOM)
    top = PANEL_TOP * f.h
    assert px.min() >= -0.5 and px.max() <= f.w + 0.5
    assert py.min() >= top - 0.5 and py.max() <= top + map_h + 0.5
    used = max((px.max() - px.min()) / f.w, (py.max() - py.min()) / map_h)
    assert 0.80 <= used <= 0.92


def test_fill_override_reproduces_a_tighter_frame():
    f = riverpulse.frame(area_from_bbox(REF["za"][0]), fill=1.01)
    assert abs(f.km_per_px - 1.62) < 0.15


def test_to_px_and_from_px_round_trip():
    f = riverpulse.frame(area_from_bbox(REF["na"][0]))
    x, y = f.from_px(300.0, 400.0)
    assert pytest.approx((300.0, 400.0), abs=1e-6) == f.to_px(x, y)


def test_the_projection_centre_lands_on_the_centre_pixel():
    f = riverpulse.frame(area_from_bbox(REF["de"][0]))
    px, py = f.to_px(0.0, 0.0)
    assert pytest.approx((f.cx * f.ss, f.cy * f.ss), abs=1e-6) == (px, py)


def test_equator_straddling_area_gives_a_usable_projection():
    f = riverpulse.frame(area_from_bbox(REF["cd"][0]))
    got = parse_proj(f.proj)
    assert abs(got["lat_1"] + got["lat_2"]) > 0.5
    x, y = f.from_px(100.0, 100.0)
    assert math.isfinite(x) and math.isfinite(y)


def test_a_small_area_uses_utm_not_albers():
    f = riverpulse.frame(area_from_bbox((27.9, -26.3, 28.2, -26.1)))
    assert "utm" in f.proj
    assert f.km_per_px < 0.2


def test_antimeridian_area_is_refused_with_a_clear_message():
    with pytest.raises(NotImplementedError, match="antimeridian"):
        riverpulse.frame(area_from_bbox((177.0, -18.5, -178.0, -16.0)))


def test_ribbon_scale_puts_the_biggest_rivers_at_the_cap():
    """Anchored on per-reach maxima, not on all reach-days.

    A network is mostly small streams near zero, so a quantile over every reach-day lands
    far below the real rivers and every ribbon comes out several times too tall. Measured
    on South Africa, this anchor reproduces the hand-tuned H_K of 1.0 to within 4%.
    """
    f = riverpulse.frame(area_from_bbox(REF["za"][0]))
    q = np.abs(np.random.default_rng(0).normal(0, 300, (5000, 365)))
    h_k, h_max = f.ribbon_scale(q)
    assert 0.025 <= h_max / f.h <= 0.07
    assert pytest.approx(h_max, rel=0.02) == h_k * math.sqrt(np.quantile(q.max(axis=1), 0.999))


def test_a_network_of_mostly_small_streams_does_not_inflate_the_ribbons():
    f = riverpulse.frame(area_from_bbox(REF["za"][0]))
    q = np.full((2000, 365), 0.05)
    q[:5] = 4000.0                      # five real rivers among two thousand trickles
    h_k, h_max = f.ribbon_scale(q)
    assert h_k * math.sqrt(4000.0) <= h_max * 1.05


def test_ribbon_scale_survives_an_all_dry_network():
    f = riverpulse.frame(area_from_bbox(REF["na"][0]))
    h_k, h_max = f.ribbon_scale(np.zeros((100, 365)))
    assert h_max > 0 and math.isfinite(h_k) and h_k > 0


def test_frame_carries_the_output_size_and_supersample():
    f = riverpulse.frame(area_from_bbox(REF["sa"][0]), size=(1080, 1080), ss=2)
    assert (f.w, f.h, f.ss) == (1080, 1080, 2)
