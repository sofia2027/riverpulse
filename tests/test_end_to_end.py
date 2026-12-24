"""Task 15: the README example, start to finish, without touching the network."""
import pathlib
import re

import numpy as np
import pytest

import riverpulse
from conftest import area_from_bbox, prepared, stub_all_downloads

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_the_readme_example_runs_against_synthetic_data(tmp_path, monkeypatch):
    stub_all_downloads(monkeypatch, tmp_path)
    area = area_from_bbox((12.4, -23.6, 18.6, -21.0), name="Namibia")
    d = riverpulse.fetch(area, 2025, size=(96, 120), ss=1, zoom=4, min_upland=100)
    p = riverpulse.prepare(d, min_upland=100)
    riverpulse.still(p, date=p.dates[2], out=tmp_path / "s.png", zoom=4)
    out = riverpulse.animate(p, tmp_path / "na.mp4", fps=10, per_day=1,
                             intro=0.0, outro=0.0, zoom=4)
    assert out.exists() and (tmp_path / "s.png").exists()
    assert "reaches" in riverpulse.check.report(p)


def test_the_public_surface_stays_small():
    import types
    names = [n for n in riverpulse.__all__
             if callable(getattr(riverpulse, n))
             and not isinstance(getattr(riverpulse, n), (type, types.ModuleType))]
    assert len(names) <= 20, sorted(names)


def test_everything_in_all_actually_exists():
    for n in riverpulse.__all__:
        assert hasattr(riverpulse, n), n


def test_the_only_glofas_data_here_is_the_notebook_sample_and_it_names_its_source():
    """The CEMS-FLOODS licence lets an extract be passed on if readers are told whose it is."""
    import xarray as xr
    found = [p for d in ("docs", "notebooks", "src", "tests", "tools")
             for p in (ROOT / d).rglob("*.nc")]
    assert [p.name for p in found] == ["south_africa_2025.nc"]
    with xr.open_dataset(found[0]) as d:
        assert ("Contains modified Copernicus Emergency Management Service information 2025"
                in d.attrs["notice"])


def test_the_readme_shows_the_example_the_tests_run():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    for call in ("import riverpulse as rp", "rp.area(", "rp.fetch(", "rp.prepare(",
                 "rp.still(", "rp.animate("):
        assert call in readme, call


def test_the_readme_example_of_labels_and_events_runs_as_printed(tmp_path, monkeypatch):
    """People copy this block, so every place in it has to be one the package can find."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    [block] = [b for b in re.findall(r"```python\n(.*?)```", readme, re.S) if "rp.labels(" in b]
    stub_all_downloads(monkeypatch, tmp_path)
    picture = tmp_path / "one.png"
    monkeypatch.setattr(riverpulse, "animate", lambda p, out, **options: riverpulse.still(
        p, date="2025-06-11", out=picture, zoom=4, **options))      # one frame, same options
    south_africa = prepared(q=np.ones((8, 200)), bbox=(16.4, -34.9, 33.0, -22.1))
    exec(block, {"rp": riverpulse, "p": south_africa})
    assert picture.exists()


def test_the_readme_states_the_limitations():
    readme = (ROOT / "README.md").read_text(encoding="utf-8").lower()
    for phrase in ("24-hour mean", "transmission loss", "cems-floods", "1979"):
        assert phrase in readme, phrase
