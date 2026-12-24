"""The Colab notebook, run from top to bottom. No network, small pictures, a short film."""
import pathlib
import re
import shutil

import nbformat
import pytest
from nbclient import NotebookClient

from conftest import river_file

NOTEBOOK = pathlib.Path(__file__).resolve().parents[1] / "notebooks" / "riverpulse.ipynb"

STAND_INS = """
import dataclasses, sys
sys.path.insert(0, {tests!r})
import riverpulse
from conftest import fake_terrarium_tile
from riverpulse import sources
sources._hydrorivers_zip = lambda code, progress=None: {rivers!r}
sources._tile = fake_terrarium_tile
fetch, animate = riverpulse.fetch, riverpulse.animate
riverpulse.fetch = lambda *a, **k: fetch(*a, **{{**k, "size": (96, 120), "ss": 1}})
riverpulse.animate = lambda p, out, **k: animate(
    dataclasses.replace(p, q=p.q[:, :20], dates=p.dates[:20]), out, intro=0, outro=0, **k)
"""


@pytest.fixture
def notebook():
    return nbformat.read(NOTEBOOK, as_version=4)


def rivers_on_the_list(notebook):
    """The names in the drop-down list, and the place the code knows for each name."""
    cell = next(c.source for c in notebook.cells if "places = {" in c.source)
    names = re.findall(r'"([^"]+)"', re.search(r"#@param \[(.*)\]", cell)[1])
    places = {name: (float(lon), float(lat)) for name, lon, lat in
              re.findall(r'"([^"]+)": \((-?[\d.]+), (-?[\d.]+)\)', cell)}
    return names, places


def test_every_river_on_the_list_has_a_place(notebook):
    names, places = rivers_on_the_list(notebook)
    assert len(names) > 1 and names == list(places)


def test_every_cell_runs(notebook, tmp_path, monkeypatch):
    monkeypatch.setenv("RIVERPULSE_CACHE", str(tmp_path / "cache"))
    _, places = rivers_on_the_list(notebook)
    rivers = river_file(tmp_path, [(i, 0, lon - 0.09, lat - 0.09, lon + 0.09, lat + 0.09)
                                   for i, (lon, lat) in enumerate(places.values(), start=1)])
    shutil.copy(NOTEBOOK.with_name("namibia_2025.nc"), tmp_path)
    notebook.cells.insert(0, nbformat.v4.new_code_cell(
        STAND_INS.format(tests=str(NOTEBOOK.parents[1] / "tests"), rivers=str(rivers))))
    NotebookClient(notebook, timeout=300,
                   resources={"metadata": {"path": str(tmp_path)}}).execute()
    assert (tmp_path / "namibia_2025.mp4").stat().st_size > 0
