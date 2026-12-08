"""Auto aspect: the canvas should suit the area, not the other way round."""
import pytest

import riverpulse


def test_a_landscape_country_gets_a_wider_canvas_than_a_tall_one():
    ch = riverpulse.frame(riverpulse.area(country="Switzerland"))
    za = riverpulse.frame(riverpulse.area(country="South Africa"))
    assert ch.w / ch.h > za.w / za.h


def test_the_benchmark_countries_keep_their_portrait_frame():
    """South Africa and Namibia are what the look was built on; auto must not move them."""
    for name in ("South Africa", "Namibia"):
        f = riverpulse.frame(riverpulse.area(country=name))
        assert (f.w, f.h) == (1080, 1350), name


def test_switzerland_fills_much_more_of_its_frame_than_a_portrait_one_would():
    a = riverpulse.area(country="Switzerland")
    auto = riverpulse.fill_fraction(a, riverpulse.frame(a))
    port = riverpulse.fill_fraction(a, riverpulse.frame(a, size=(1080, 1350)))
    assert auto > port + 0.10


def test_an_explicit_size_is_always_obeyed():
    f = riverpulse.frame(riverpulse.area(country="Switzerland"), size=(1080, 1350))
    assert (f.w, f.h) == (1080, 1350)


def test_every_candidate_canvas_has_even_sides():
    for w, h in riverpulse.CANVASES:
        assert w % 2 == 0 and h % 2 == 0, (w, h)


def test_the_chosen_canvas_is_one_of_the_candidates():
    for name in ("Switzerland", "Botswana", "Germany", "Egypt", "Namibia"):
        f = riverpulse.frame(riverpulse.area(country=name))
        assert (f.w, f.h) in riverpulse.CANVASES, name


def test_fetch_passes_the_choice_through(monkeypatch, tmp_path):
    import sys
    sys.path.insert(0, "tests")
    from conftest import area_from_bbox, fake_terrarium_tile, write_synthetic_glofas, HR_ZIP
    from riverpulse import sources
    monkeypatch.setenv("RIVERPULSE_CACHE", str(tmp_path))
    monkeypatch.setattr(sources, "_tile", fake_terrarium_tile)
    monkeypatch.setattr(sources, "_hydrorivers_zip", lambda c, progress=None: HR_ZIP)
    nc = write_synthetic_glofas(tmp_path, n_days=4, bbox=(12.4, -23.6, 18.6, -21.0))
    monkeypatch.setattr(sources, "glofas", lambda *a, **k: nc)
    b = riverpulse.fetch(area_from_bbox((12.4, -23.6, 18.6, -21.0), name="wide"), 2025,
                         ss=1, zoom=4)
    assert (b.frame.w, b.frame.h) in riverpulse.CANVASES
