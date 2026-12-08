"""Task 9: a Theme is a palette and, where the look needs it, render passes too."""
import numpy as np
import pytest

import riverpulse


def test_themes_lists_the_built_ins():
    assert {"paper", "ember"} <= set(riverpulse.themes())


def test_paper_matches_the_reference_project_palette():
    t = riverpulse.theme("paper")
    assert t.paper == pytest.approx((222 / 255, 205 / 255, 176 / 255), abs=1e-6)
    assert list(t.flow_stops) == [-1.3, -0.6, -0.15, 0.25, 0.7, 1.2]


def test_flow_colour_interpolates_and_clamps():
    t = riverpulse.theme("paper")
    assert t.flow_colour(np.array([0.0])).shape == (1, 3)
    assert np.allclose(t.flow_colour(np.array([-99.0])), t.flow_colour(np.array([-1.3])))
    assert np.allclose(t.flow_colour(np.array([99.0])), t.flow_colour(np.array([1.2])))


def test_flow_colour_returns_values_in_zero_to_one():
    c = riverpulse.theme("paper").flow_colour(np.linspace(-2, 2, 50))
    assert c.min() >= 0.0 and c.max() <= 1.0


def test_overrides_accept_hex_and_tuples():
    assert riverpulse.theme("paper", paper="#E8D9BC").paper[0] == pytest.approx(232 / 255, abs=1e-3)
    assert riverpulse.theme("paper", ink=(10, 20, 30)).ink[0] == pytest.approx(10 / 255, abs=1e-3)
    assert riverpulse.theme("paper", ink=(0.1, 0.2, 0.3)).ink[0] == pytest.approx(0.1, abs=1e-6)


def test_an_unparseable_colour_raises_at_construction():
    with pytest.raises(ValueError, match="paper"):
        riverpulse.theme("paper", paper="nonsense")


def test_an_unknown_override_is_an_error_not_silently_ignored():
    with pytest.raises(TypeError):
        riverpulse.theme("paper", papr="#E8D9BC")


def test_an_unknown_theme_name_lists_the_known_ones():
    with pytest.raises(ValueError, match="ember"):
        riverpulse.theme("oceanic")


def test_ember_carries_a_render_hook():
    assert callable(riverpulse.theme("ember").post_ribbons)


def test_paper_carries_no_hooks():
    t = riverpulse.theme("paper")
    assert t.post_base is None and t.post_ribbons is None and t.post_frame is None


def test_a_custom_hook_can_be_supplied():
    t = riverpulse.theme("paper", post_frame=lambda im: im)
    assert callable(t.post_frame)


def test_the_ember_hook_actually_changes_an_image():
    from PIL import Image
    t = riverpulse.theme("ember")
    im = Image.new("RGB", (32, 32), (10, 10, 10))
    im.putpixel((16, 16), (255, 200, 120))
    assert list(t.post_ribbons(im).getdata()) != list(im.getdata())


def test_fonts_load_and_cover_non_ascii():
    f = riverpulse.theme("paper").font(14, "serif")
    assert f.getlength("Gqeberha Düsseldorf") > 0


@pytest.mark.parametrize("kind", ["sans", "cond", "serif"])
def test_every_font_kind_resolves(kind):
    assert riverpulse.theme("paper").font(12, kind) is not None


def test_the_ofl_licences_ship_with_the_fonts():
    import pathlib
    import riverpulse as rp
    d = pathlib.Path(rp.__file__).parent / "data" / "fonts"
    assert len(list(d.glob("OFL-*.txt"))) == 3
