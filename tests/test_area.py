"""Task 2: an Area comes from a country name or from the user's own file."""
import pathlib

import pytest

import riverpulse

FIX = pathlib.Path(__file__).resolve().parent / "fixtures"


def test_country_by_name():
    a = riverpulse.area(country="Namibia")
    assert a.name == "Namibia"
    w, s, e, n = a.bbox
    assert 11 < w < 12 and -29.5 < s < -28.5 and 25 < e < 26.5 and -17.5 < n < -16


def test_unknown_country_lists_near_matches():
    with pytest.raises(ValueError, match="Namibia"):
        riverpulse.area(country="Nambia")


def test_country_lookup_ignores_case():
    assert riverpulse.area(country="namibia").name == "Namibia"


def test_file_input_takes_the_union_of_all_features():
    a = riverpulse.area(file=FIX / "two_basins.geojson", name="Two basins")
    assert a.name == "Two basins"
    assert a.geometry.area > 0
    w, s, e, n = a.bbox
    assert e - w > 1.5


def test_file_in_a_projected_crs_is_reprojected():
    a = riverpulse.area(file=FIX / "basin_utm33s.gpkg")
    w, s, e, n = a.bbox
    assert -180 <= w < e <= 180 and -90 <= s < n <= 90


def test_file_with_no_crs_raises_and_names_the_file():
    with pytest.raises(ValueError, match="basin_nocrs"):
        riverpulse.area(file=FIX / "basin_nocrs.shp")


def test_country_and_file_together_is_an_error():
    with pytest.raises(ValueError):
        riverpulse.area(country="Namibia", file="x.shp")


def test_neither_country_nor_file_is_an_error():
    with pytest.raises(ValueError):
        riverpulse.area()


def test_a_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        riverpulse.area(file=FIX / "nope.geojson")


@pytest.mark.parametrize("country,code", [("Namibia", "af"), ("Germany", "eu"),
                                          ("Saudi Arabia", "as"), ("United States of America", "na")])
def test_continent_code_for_each_reference_area(country, code):
    assert riverpulse.area(country=country).continent_code == code


def test_a_very_small_area_is_allowed():
    a = riverpulse.area(file=FIX / "tiny_catchment.geojson")
    assert a.geometry.area > 0
    w, s, e, n = a.bbox
    assert (e - w) < 0.5


def test_the_file_name_is_the_default_area_name():
    a = riverpulse.area(file=FIX / "tiny_catchment.geojson")
    assert a.name == "tiny_catchment"
