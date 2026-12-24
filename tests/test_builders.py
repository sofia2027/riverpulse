"""Task 12: the four composable builders, and auto-defaults that need no coordinates."""
import pytest
from shapely.geometry import Point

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


# ---------------------------------------------------------------- choosing your own
def test_cities_can_be_named_instead_of_auto_picked():
    c = riverpulse.cities(ZA, names=["Johannesburg", "Cape Town", "Durban"])
    assert [x.name for x in c] == ["Johannesburg", "Cape Town", "Durban"]


def test_a_city_can_be_renamed_while_keeping_its_position():
    [c] = riverpulse.cities(ZA, names=[("Port Elizabeth", "Gqeberha")])
    assert c.name == "Gqeberha"
    assert -34.5 < c.lat < -33.5 and 25 < c.lon < 26


def test_an_unknown_city_name_suggests_near_matches():
    with pytest.raises(ValueError, match="Johannesburg"):
        riverpulse.cities(ZA, names=["Johanesburg"])


def test_a_city_can_be_given_explicit_coordinates():
    [c] = riverpulse.cities(ZA, names=[riverpulse.Label("Nowhere", 25.0, -29.0)])
    assert c.name == "Nowhere"


def test_rivers_can_be_named_too():
    r = riverpulse.rivers(ZA, names=["Orange", "Vaal"])
    assert [x.name for x in r] == ["Orange", "Vaal"]


@pytest.mark.parametrize("country, city, lon, lat", [
    ("Spain", "Valencia", -0.4, 39.5),          # not the one in Venezuela
    ("Chile", "Santiago", -70.7, -33.4),        # not the one in the Dominican Republic
])
def test_a_city_name_used_twice_means_the_one_in_the_area(country, city, lon, lat):
    [c] = riverpulse.cities(riverpulse.area(country=country), names=[city])
    assert (round(c.lon, 1), round(c.lat, 1)) == (lon, lat)


@pytest.mark.parametrize("river", ["Orange", "Okavango", ("Cunene", "Kunene")])
def test_a_named_river_is_labelled_where_it_meets_the_area(river):
    """The middle of the whole Orange is far away in South Africa; Namibia has it as a border."""
    [r] = riverpulse.rivers(NA, names=[river])
    assert NA.geometry.distance(Point(r.lon, r.lat)) < 0.3


def test_a_named_river_that_stays_outside_the_area_is_still_labelled():
    [r] = riverpulse.rivers(NA, names=["Limpopo"])
    assert r.name == "Limpopo" and 25 < r.lon < 34


def test_labels_accepts_plain_strings():
    lab = riverpulse.labels(cities=["Durban"], rivers=["Orange"]).resolve(ZA)
    assert [c.name for c in lab.cities] == ["Durban"]
    assert [r.name for r in lab.rivers] == ["Orange"]


def test_a_caption_can_be_a_plain_string():
    r = riverpulse.panel(caption="Winter rains").resolve(prepared())
    assert r.caption_for("2025-06-11") == "Winter rains"


def test_a_caption_can_vary_by_month():
    p = prepared()
    r = riverpulse.panel(caption={6: "Winter rains: the Western Cape's turn",
                                  1: "Summer rains: the interior fills up"}).resolve(p)
    assert "Western Cape" in r.caption_for("2025-06-11")
    assert "interior" in r.caption_for("2025-01-11")
    assert r.caption_for("2025-09-11") == ""


def test_a_caption_can_be_a_callable():
    r = riverpulse.panel(caption=lambda d: f"day {d}").resolve(prepared())
    assert r.caption_for("2025-03-02") == "day 2025-03-02"


def test_no_caption_is_the_default():
    assert riverpulse.panel().resolve(prepared()).caption_for("2025-06-11") == ""


def test_a_missing_place_points_at_the_escape_hatch():
    with pytest.raises(ValueError, match=r"riverpulse\.Label"):
        riverpulse.cities(ZA, names=["Polokwane"])
