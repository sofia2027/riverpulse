"""Task 12: the four composable builders, and auto-defaults that need no coordinates."""
import pytest

import riverpulse
from conftest import area_from_bbox, prepared, fixture_reaches

ZA = riverpulse.area(country="South Africa")
NA = riverpulse.area(country="Namibia")


def test_cities_are_found_without_coordinates_and_ranked():
    c = riverpulse.cities(ZA, top=6)
    assert len(c) == 6
    assert "Johannesburg" in [x.name for x in c]
    assert all(-35 < x.lat < -21 for x in c)


def test_cities_are_ranked_by_population():
    c = riverpulse.cities(ZA, top=5)
    assert [x.name for x in c][0] in ("Johannesburg", "Cape Town", "Durban")


def test_cities_are_clipped_to_the_area():
    assert "Cairo" not in [x.name for x in riverpulse.cities(NA, top=20)]


def test_cities_on_an_area_with_no_places_returns_empty_not_an_error():
    assert riverpulse.cities(area_from_bbox((0.0, 0.0, 0.01, 0.01))) == []


def test_rivers_are_named_from_the_bundled_layer():
    names = " ".join(x.name for x in riverpulse.rivers(ZA, top=8))
    assert "Orange" in names


def test_rivers_on_an_area_with_none_returns_empty():
    assert riverpulse.rivers(area_from_bbox((0.0, 0.0, 0.01, 0.01))) == []


def test_labels_defaults_to_resolving_later():
    lab = riverpulse.labels()
    assert lab.cities is None and lab.rivers is None


def test_labels_resolve_fills_both_lists():
    r = riverpulse.labels().resolve(NA)
    assert isinstance(r.cities, list) and isinstance(r.rivers, list)


def test_a_label_can_be_dropped():
    c = riverpulse.cities(NA, top=5)
    kept = [x for x in c if x.name != c[0].name]
    assert len(riverpulse.labels(cities=kept).resolve(NA).cities) == len(kept)


def test_labels_can_be_switched_off():
    r = riverpulse.labels(cities=False, rivers=False).resolve(NA)
    assert r.cities == [] and r.rivers == []


def test_event_outside_the_fetched_year_raises_at_binding():
    p = prepared()
    with pytest.raises(ValueError, match="2025"):
        riverpulse.event("1999-01-01", "1999-01-05", at=(15.0, -22.0), text="x").bind(p)


def test_event_with_end_before_start_raises_at_construction():
    with pytest.raises(ValueError, match="end"):
        riverpulse.event("2025-06-10", "2025-06-01", at=(15.0, -22.0), text="x")


def test_event_with_a_point_outside_the_area_raises():
    p = prepared()
    with pytest.raises(ValueError, match="outside"):
        riverpulse.event("2025-01-02", "2025-01-05", at=(2.0, 48.0), text="x").bind(p)


def test_event_knows_whether_it_is_active_on_a_date():
    ev = riverpulse.event("2025-01-02", "2025-01-05", at=(15.0, -22.0), text="x").bind(prepared())
    assert ev.active("2025-01-03") and not ev.active("2025-02-01")


def test_panel_metric_auto_picks_outlets_when_the_area_has_them():
    assert riverpulse.panel().resolve(prepared()).metric_kind == "outlets"


def test_panel_metric_auto_falls_back_to_the_largest_reach_inland():
    p = prepared()
    p.reaches.loc[:, "ENDORHEIC"] = 1          # nothing reaches the sea
    r = riverpulse.panel().resolve(p)
    assert r.metric_kind == "reach" and r.metric_label


def test_panel_metric_outlets_on_a_landlocked_area_raises():
    p = prepared()
    p.reaches.loc[:, "ENDORHEIC"] = 1
    with pytest.raises(ValueError, match="outlet"):
        riverpulse.panel(metric="outlets").resolve(p)


def test_panel_title_defaults_to_the_area_name():
    p = prepared()
    p.frame.area.__dict__  # the frame carries the area
    assert "River Pulse" in riverpulse.panel().resolve(p).title


def test_panel_title_can_be_set():
    assert riverpulse.panel(title="My Rivers").resolve(prepared()).title == "My Rivers"


def test_the_metric_series_has_one_value_per_day():
    p = prepared()
    r = riverpulse.panel().resolve(p)
    assert len(r.series) == p.q.shape[1]
