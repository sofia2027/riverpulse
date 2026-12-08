"""Task 11: the base map and one frame. The still this produces is the acceptance gate."""
import numpy as np
import pytest
from PIL import Image

import riverpulse
from riverpulse import render, sources
from conftest import fake_terrarium_tile, prepared, prepared_with_one_flood_day


@pytest.fixture
def tiles(monkeypatch, tmp_path):
    monkeypatch.setattr(sources, "_tile", fake_terrarium_tile)
    monkeypatch.setenv("RIVERPULSE_CACHE", str(tmp_path))


def test_base_map_is_the_frame_size_at_supersample(tiles):
    p = prepared()
    im = render.base_map(p, riverpulse.theme("paper"), zoom=4)
    assert im.size == (p.frame.w * p.frame.ss, p.frame.h * p.frame.ss)


def test_base_map_is_cached_between_calls(tiles, monkeypatch):
    calls = []
    real = sources.terrain_px
    monkeypatch.setattr(sources, "terrain_px",
                        lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    p = prepared()
    render.base_map(p, riverpulse.theme("paper"), zoom=4)
    render.base_map(p, riverpulse.theme("paper"), zoom=4)
    assert len(calls) == 1


def test_still_returns_an_image_of_the_final_size(tiles):
    p = prepared()
    im = riverpulse.still(p, date=p.dates[0], zoom=4)
    assert im.size == (p.frame.w, p.frame.h)


def test_still_writes_a_png_when_out_is_given(tiles, tmp_path):
    p = prepared()
    riverpulse.still(p, date=p.dates[0], out=tmp_path / "s.png", zoom=4)
    assert (tmp_path / "s.png").stat().st_size > 1000


def test_an_unknown_date_raises_and_shows_the_range(tiles):
    p = prepared()
    with pytest.raises(ValueError, match=p.dates[0]):
        riverpulse.still(p, date="1999-01-01", zoom=4)


def test_a_flood_day_differs_from_a_dry_day(tiles):
    p = prepared_with_one_flood_day(day=10)
    a = np.asarray(riverpulse.still(p, date=p.dates[0], zoom=4))
    b = np.asarray(riverpulse.still(p, date=p.dates[10], zoom=4))
    assert not np.array_equal(a, b)


def test_the_theme_hook_is_applied(tiles):
    from PIL import Image as I
    p = prepared()
    marked = riverpulse.theme("paper", post_frame=lambda im: I.new(im.mode, im.size, (255, 0, 0)))
    assert riverpulse.still(p, date=p.dates[0], theme=marked, zoom=4).getpixel((5, 5))[0] > 200


def test_the_footer_names_every_data_source(tiles):
    txt = render.footer_text(prepared())
    for s in ("GloFAS", "HydroRIVERS", "4_0"):
        assert s in txt


def test_dates_render_without_posix_only_format_codes():
    assert render.format_date("2025-03-22") == "22 Mar 2025"
    assert render.format_date("2025-03-02") == "2 Mar 2025"


def test_a_dry_network_renders_without_error(tiles):
    p = prepared(q=np.zeros((30, 40), dtype=np.float32))
    assert riverpulse.still(p, date=p.dates[0], zoom=4) is not None


def test_labels_and_events_can_be_passed_through(tiles):
    p = prepared()
    ev = riverpulse.event(p.dates[1], p.dates[4], at=(15.0, -22.3), text="a flood")
    im = riverpulse.still(p, date=p.dates[2], zoom=4,
                          labels=riverpulse.labels(cities=False, rivers=False), events=[ev])
    assert im.size == (p.frame.w, p.frame.h)
