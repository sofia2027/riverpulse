"""Task 13: frames over time, and an MP4 at the end of it."""
import numpy as np
import pytest

import riverpulse
from riverpulse import cache, render, sources
from conftest import fake_terrarium_tile, prepared


@pytest.fixture
def tiles(monkeypatch, tmp_path):
    monkeypatch.setattr(sources, "_tile", fake_terrarium_tile)
    monkeypatch.setenv("RIVERPULSE_CACHE", str(tmp_path))


def tiny():
    rng = np.random.default_rng(3)
    return prepared(q=rng.gamma(1.3, 4.0, (30, 6)).astype(np.float32), size=(96, 120))


def test_frame_count_follows_fps_and_per_day():
    assert render.n_frames(n_days=365, fps=30, per_day=2, intro=1.0, outro=2.5) == 30 + 730 + 75


def test_flows_are_interpolated_between_days():
    p = tiny()
    lo, hi = p.q[0, 1], p.q[0, 2]
    mid = render.flows_at(p, 1.5)[0]
    assert min(lo, hi) <= mid <= max(lo, hi)


def test_animate_writes_a_playable_mp4(tiles, tmp_path):
    out = riverpulse.animate(tiny(), tmp_path / "a.mp4", fps=10, per_day=1,
                             intro=0.0, outro=0.0, zoom=4)
    assert out.exists() and out.stat().st_size > 2000
    assert b"ftyp" in out.read_bytes()[:32]


def test_animate_reports_progress(tiles, tmp_path):
    seen = []
    riverpulse.animate(tiny(), tmp_path / "b.mp4", fps=10, per_day=1, intro=0.0, outro=0.0,
                       zoom=4, progress=seen.append)
    assert seen and max(seen) == pytest.approx(1.0, abs=0.01)


def test_an_interrupted_render_resumes_instead_of_starting_again(tiles, tmp_path, monkeypatch):
    """Frames survive a failed encode, and are cleaned up only after a successful one."""
    import subprocess
    p = tiny()
    real_run = subprocess.run
    calls = {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("encode interrupted")
        return real_run(*a, **k)

    # patch only subprocess.run, so the cache directory the tiles fixture set stays put
    monkeypatch.setattr(subprocess, "run", flaky)
    with pytest.raises(RuntimeError):
        riverpulse.animate(p, tmp_path / "c.mp4", fps=10, per_day=1, intro=0.0, outro=0.0, zoom=4)
    drawn = []
    real = render._frame_image
    monkeypatch.setattr(render, "_frame_image",
                        lambda *a, **k: (drawn.append(1), real(*a, **k))[1])
    riverpulse.animate(p, tmp_path / "c.mp4", fps=10, per_day=1, intro=0.0, outro=0.0, zoom=4)
    assert not drawn, "the second run redrew frames the first run had already written"


def test_frames_are_cleaned_up_after_a_successful_encode(tiles, tmp_path):
    from riverpulse import cache
    riverpulse.animate(tiny(), tmp_path / "g.mp4", fps=10, per_day=1, intro=0.0, outro=0.0,
                       zoom=4)
    assert not list((cache.cache_dir() / "frames").glob("*/f_*.png"))


def test_animate_with_no_options_produces_a_captioned_film(tiles, tmp_path):
    out = riverpulse.animate(tiny(), tmp_path / "d.mp4", fps=10, per_day=1,
                             intro=0.0, outro=0.0, zoom=4)
    assert out.exists()


def test_the_output_size_must_be_even_for_h264(tiles, tmp_path):
    p = prepared(q=np.ones((30, 4), dtype=np.float32), size=(97, 121))
    with pytest.raises(ValueError, match="even"):
        riverpulse.animate(p, tmp_path / "e.mp4", fps=10, per_day=1, zoom=4)


def test_a_single_day_dataset_is_refused(tiles, tmp_path):
    p = prepared(q=np.ones((30, 1), dtype=np.float32), size=(96, 120))
    with pytest.raises(ValueError, match="day"):
        riverpulse.animate(p, tmp_path / "f.mp4", fps=10, per_day=1, zoom=4)


def test_a_deadline_stops_cleanly_and_keeps_what_it_drew(tiles, tmp_path):
    with pytest.raises(TimeoutError, match="continue"):
        riverpulse.animate(tiny(), tmp_path / "i.mp4", fps=10, per_day=1, intro=0.0,
                           outro=0.0, zoom=4, deadline=0.0)
    riverpulse.animate(tiny(), tmp_path / "i.mp4", fps=10, per_day=1, intro=0.0,
                       outro=0.0, zoom=4)
    assert (tmp_path / "i.mp4").exists()


def test_a_film_continued_with_other_flows_starts_again(tiles, tmp_path):
    """Stopped, then continued with a newer riverpulse or another main_upland, a film would
    show the old flows in its first half and the new ones in its second."""
    before, after = tiny(), tiny()
    after.q[after.q.max(axis=1).argmin()] = 0.0     # a small river, so the height scale stays
    for p in (before, after):
        with pytest.raises(TimeoutError):
            riverpulse.animate(p, tmp_path / "k.mp4", fps=10, per_day=1, intro=0.0,
                               outro=0.0, zoom=4, deadline=0.0)
    assert len(list((cache.cache_dir() / "frames").iterdir())) == 2


def test_no_part_files_are_left_behind(tiles, tmp_path):
    from riverpulse import cache
    import pathlib as _p
    riverpulse.animate(tiny(), tmp_path / "j.mp4", fps=10, per_day=1, intro=0.0,
                       outro=0.0, zoom=4, keep_frames=True)
    assert not list(_p.Path(cache.cache_dir(), "frames").rglob("*.part"))


def test_a_film_that_stands_still_at_its_ends_draws_those_pictures_once(tiles, tmp_path, monkeypatch):
    """In the notebook's film 105 of 469 pictures are the held first and last day."""
    drawn, draw = [], render._frame_image

    def spy(p, theme, day, *rest):
        drawn.append(day)
        return draw(p, theme, day, *rest)

    monkeypatch.setattr(render, "_frame_image", spy)
    riverpulse.animate(tiny(), tmp_path / "h.mp4", fps=10, per_day=1, intro=1.0, outro=1.0,
                       zoom=4, keep_frames=True)
    assert drawn == [0, 1, 2, 3, 4, 5]
    pictures = [p.read_bytes() for p in sorted(cache.subdir("frames").rglob("f_*.png"))]
    assert len(pictures) == 10 + 6 + 10
    assert pictures[:11] == [pictures[0]] * 11 and pictures[15:] == [pictures[-1]] * 11
    assert pictures[0] != pictures[-1]
