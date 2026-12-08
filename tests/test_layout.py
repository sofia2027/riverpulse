"""Task 10: panel regions that survive a change of frame size."""
import pytest

import riverpulse
from riverpulse import layout as L
from conftest import frame_of

REGIONS = ("title", "legend", "date", "metric", "curve", "footer", "credit")


@pytest.mark.parametrize("size", [(1080, 1350), (1920, 1350), (1080, 1080)])
def test_every_region_stays_inside_the_frame(size):
    lay = L.Layout(frame_of(size))
    for name in REGIONS:
        b = lay.region(name)
        assert 0 <= b.x and b.x + b.w <= size[0], name
        assert 0 <= b.y and b.y + b.h <= size[1], name


@pytest.mark.parametrize("size", [(1080, 1350), (1920, 1350), (1080, 1080)])
def test_regions_do_not_overlap(size):
    lay = L.Layout(frame_of(size))
    boxes = [(n, lay.region(n)) for n in ("title", "legend", "date", "metric", "curve", "footer")]
    for i, (na, a) in enumerate(boxes):
        for nb, b in boxes[i + 1:]:
            apart = (a.x + a.w <= b.x or b.x + b.w <= a.x
                     or a.y + a.h <= b.y or b.y + b.h <= a.y)
            assert apart, f"{na} overlaps {nb}"


def test_the_portrait_layout_matches_the_reference_positions():
    lay = L.Layout(frame_of((1080, 1350)))
    assert lay.region("title").x == pytest.approx(48, abs=8)
    assert lay.region("legend").x == pytest.approx(690, abs=40)
    assert lay.type_size("title") == pytest.approx(52, abs=6)


def test_the_legend_moves_right_on_a_wide_frame():
    assert L.Layout(frame_of((1920, 1350))).region("legend").x > \
           L.Layout(frame_of((1080, 1350))).region("legend").x


def test_type_sizes_scale_with_frame_height():
    assert L.Layout(frame_of((1080, 1080))).type_size("title") < \
           L.Layout(frame_of((1080, 1350))).type_size("title")


def test_type_sizes_never_go_below_a_readable_floor():
    lay = L.Layout(frame_of((240, 300)))
    assert all(lay.type_size(r) >= 9 for r in
               ("title", "subtitle", "caption", "date", "metric", "label", "small"))


def test_an_unknown_region_name_raises():
    with pytest.raises(KeyError, match="legend"):
        L.Layout(frame_of((1080, 1350))).region("sidebar")


def test_an_unknown_type_role_raises():
    with pytest.raises(KeyError):
        L.Layout(frame_of((1080, 1350))).type_size("headline")
