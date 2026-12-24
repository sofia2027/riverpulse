"""The Colab notebook, run as a visitor would. No network, small pictures, a short film."""
import pathlib
import re
import shutil
import types
import zipfile

import nbformat
import pytest
from nbclient import NotebookClient

from conftest import FIX, river_file

NOTEBOOK = pathlib.Path(__file__).resolve().parents[1] / "notebooks" / "riverpulse.ipynb"

STAND_INS = """
import dataclasses, sys
sys.path.insert(0, {tests!r})
get_ipython().kernel.getpass = lambda prompt: ""        # Enter, without a token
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

IN_COLAB = """
import shutil, types
from conftest import write_synthetic_glofas

typed = ["a wrong token", "the right token"]
get_ipython().kernel.getpass = lambda prompt: typed.pop(0)

def auth(key, check):
    if key != "the right token":
        raise RuntimeError("Copernicus does not know this token.")
riverpulse.auth = auth

def retrieve(request, target):
    n, w, s, e = request["area"]
    write_synthetic_glofas(target, start=request["year"][0] + "-01-02", bbox=(w, s, e, n))
sources._retrieve = retrieve

class SecretNotFoundError(Exception): pass
class NotebookAccessError(Exception): pass
class TimeoutException(Exception): pass

def no_secret(name):
    raise SecretNotFoundError(name)

def upload(folder):
    shutil.copy({upload!r}, folder)
    return [folder]

colab = types.ModuleType("google.colab")
colab.userdata = types.SimpleNamespace(
    get=no_secret, SecretNotFoundError=SecretNotFoundError,
    NotebookAccessError=NotebookAccessError, TimeoutException=TimeoutException)
colab.files = types.SimpleNamespace(upload=upload, download=lambda name: print("saved", name))
sys.modules.setdefault("google", types.ModuleType("google"))
sys.modules["google.colab"] = colab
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
    shutil.copy(NOTEBOOK.with_name("south_africa_2025.nc"), tmp_path)
    notebook.cells.insert(0, nbformat.v4.new_code_cell(
        STAND_INS.format(tests=str(NOTEBOOK.parents[1] / "tests"), rivers=str(rivers))))
    NotebookClient(notebook, timeout=300,
                   resources={"metadata": {"path": str(tmp_path)}}).execute()
    assert (tmp_path / "south_africa_2025.mp4").stat().st_size > 0


def test_your_own_place_works_without_running_the_demo_first(notebook, tmp_path, monkeypatch):
    """Sign in (one typing mistake), draw a country, draw an uploaded area, make its film."""
    monkeypatch.setenv("RIVERPULSE_CACHE", str(tmp_path / "cache"))
    rivers = river_file(tmp_path, [(1, 2, 38.5, 0.1, 39.6, -0.5), (2, 0, 39.6, -0.5, 40.1, -1.5),
                                   (3, 4, 18.9, -28.3, 18.5, -28.5), (4, 0, 18.5, -28.5, 18.1, -28.6)])
    upload = tmp_path / "my study area.zip"
    with zipfile.ZipFile(upload, "w") as z:
        z.write(FIX / "two_basins.geojson", "GIS export/two_basins.geojson")

    cell = {c.id: c for c in notebook.cells}
    uploaded = nbformat.from_dict({**cell["yours"], "id": "uploaded"})
    uploaded.source = uploaded.source.replace("upload_my_study_area = False", "upload_my_study_area = True")
    assert uploaded.source != cell["yours"].source
    stand_ins = STAND_INS.format(tests=str(NOTEBOOK.parents[1] / "tests"), rivers=str(rivers))
    notebook.cells = [nbformat.v4.new_code_cell(stand_ins + IN_COLAB.format(upload=str(upload))),
                      cell["install"], cell["sign-in"], cell["yours"], uploaded, cell["yours-film"]]
    NotebookClient(notebook, timeout=300,
                   resources={"metadata": {"path": str(tmp_path)}}).execute()

    def printed(c):
        return "".join(o.get("text", "") for o in c.outputs)

    assert "does not know this token" in printed(cell["sign-in"])
    assert "signed in" in printed(cell["sign-in"])
    for c in (cell["yours"], uploaded):
        assert any("image/png" in o.get("data", {}) for o in c.outputs), printed(c)
    assert "saved two_basins_2024.mp4" in printed(cell["yours-film"])
    assert (tmp_path / "two_basins_2024.mp4").stat().st_size > 0
    assert "the right token" not in nbformat.writes(nbformat.v4.new_notebook(cells=notebook.cells[1:]))


@pytest.mark.parametrize("problem", [RuntimeError("The request was deleted."), OSError("No connection.")])
def test_a_download_that_fails_is_told_in_one_sentence(notebook, capsys, problem):
    """These readers do not program. A page of error text would not tell them what to do."""
    def fetch(*args, **kwargs):
        raise problem

    cell = next(c.source for c in notebook.cells if c.id == "yours")
    rp = types.SimpleNamespace(area=lambda **k: "a place", fetch=fetch, prepare=None)
    exec(cell, {"signed_in": True, "rp": rp})
    assert capsys.readouterr().out == f"{problem}\n"
