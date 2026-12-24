"""Task 6: the river network, the terrain, and the public fetch()."""
import numpy as np
import pytest
import rasterio
from shapely.geometry import MultiPolygon, Polygon

import riverpulse
from riverpulse import sources
from conftest import (HR_ZIP, area_from_bbox, fake_terrarium_tile, river_file, small_frame,
                      write_legacy_terrain_bin, write_synthetic_glofas)

NA = area_from_bbox((12.4, -23.6, 18.6, -21.0), name="Namibia")


@pytest.fixture
def local_rivers(monkeypatch):
    monkeypatch.setattr(sources, "_hydrorivers_zip", lambda code, progress=None: HR_ZIP)


def test_default_min_upland_scales_with_area():
    small = sources.default_min_upland(area_from_bbox((27.9, -26.3, 28.2, -26.1)))
    big = sources.default_min_upland(area_from_bbox((-125, 24.5, -66.5, 49.5)))
    assert small < big
    assert 10 <= small and big <= 2000


def test_hydrorivers_reads_a_bbox_out_of_a_zip(local_rivers):
    r = sources.hydrorivers(NA, min_upland=100)
    assert {"HYRIV_ID", "NEXT_DOWN", "UPLAND_SKM", "DIS_AV_CMS",
            "LENGTH_KM", "MAIN_RIV", "ENDORHEIC"} <= set(r.columns)
    assert (r.UPLAND_SKM >= 100).all()
    assert len(r) > 10


def test_hydrorivers_applies_the_min_upland_filter(local_rivers):
    assert len(sources.hydrorivers(NA, min_upland=5000)) < len(sources.hydrorivers(NA, min_upland=100))


def test_hydrorivers_on_an_area_with_no_reaches_raises_helpfully(local_rivers):
    with pytest.raises(ValueError, match="min_upland"):
        sources.hydrorivers(area_from_bbox((0.0, 0.0, 0.01, 0.01)), min_upland=100)


def test_the_no_reaches_error_says_which_river_file_was_read(local_rivers):
    """Next to a border between two files, "lower min_upland" alone is the wrong advice."""
    with pytest.raises(ValueError, match="'af'"):
        sources.hydrorivers(area_from_bbox((0.0, 0.0, 0.01, 0.01)), min_upland=100)


def test_hydrorivers_refuses_an_area_above_the_reach_ceiling(local_rivers, monkeypatch):
    monkeypatch.setattr(sources, "REACH_CEILING", 5)
    with pytest.raises(ValueError, match="min_upland"):
        sources.hydrorivers(NA, min_upland=1)


def test_a_river_that_only_touches_the_border_is_left_out(tmp_path, monkeypatch):
    """Inside the area it is a point: nothing to draw, and prepare() crashed on it.

    HydroRIVERS runs diagonally through the corners of its grid cells, and a catchment
    outline made on the same grid has its corners there.
    """
    path = river_file(tmp_path, [
        (1, 2, 16.0, -22.0, 17.0, -22.0),
        (2, 3, 17.0, -22.0, 18.0, -22.0),       # ends on the border...
        (3, 0, 18.0, -22.0, 19.0, -22.0)])      # ...where this one starts, outside
    monkeypatch.setattr(sources, "_hydrorivers_zip", lambda code, progress=None: path)
    r = sources.hydrorivers(area_from_bbox((15.0, -23.0, 18.0, -21.0)), min_upland=10)
    assert list(r.HYRIV_ID) == [1, 2]
    assert r.NEXT_DOWN.iloc[-1] == 0 or r.NEXT_DOWN.iloc[-1] not in set(r.HYRIV_ID)


def test_a_river_that_touches_one_part_and_crosses_another_keeps_its_course(tmp_path, monkeypatch):
    crossed = [(15.0, -23.0), (16.0, -23.0), (16.0, -21.0), (15.0, -21.0)]
    touched = [(14.5, -22.0), (14.0, -21.0), (15.0, -21.0)]     # one corner lies on the river
    area = riverpulse.Area(name="Two parts", continent_code="af",
                           geometry=MultiPolygon([Polygon(crossed), Polygon(touched)]))
    path = river_file(tmp_path, [(1, 0, 14.2, -22.0, 17.0, -22.0)])
    monkeypatch.setattr(sources, "_hydrorivers_zip", lambda code, progress=None: path)
    r = sources.hydrorivers(area, min_upland=10)
    assert r.geom_type.iloc[0] in ("LineString", "MultiLineString")
    assert r.geometry.iloc[0].bounds == pytest.approx((15.0, -22.0, 16.0, -22.0))


def test_a_border_river_that_comes_back_leaves_the_area_once(tmp_path, monkeypatch):
    """The Orange crosses Namibia's drawn border 25 times. Its water was counted 25 times."""
    area = area_from_bbox((15.0, -23.0, 18.0, -21.0), name="Border")
    path = river_file(tmp_path, [
        (1, 2, 15.2, -22.9, 15.6, -22.9),       # inside
        (2, 3, 15.6, -23.1, 16.2, -23.1),       # just across the border...
        (3, 4, 16.2, -22.9, 16.8, -22.9),       # ...and back
        (4, 5, 16.8, -23.1, 17.2, -23.1),
        (5, 6, 17.2, -22.9, 17.8, -22.9),
        (6, 0, 17.8, -23.2, 18.4, -23.6)])      # gone for good
    monkeypatch.setattr(sources, "_hydrorivers_zip", lambda code, progress=None: path)
    r = sources.hydrorivers(area, min_upland=100)
    assert list(r.HYRIV_ID) == [1, 3, 5]
    leaves = ~r.NEXT_DOWN.isin(r.HYRIV_ID)
    assert list(r.HYRIV_ID[leaves]) == [5]


def test_terrain_writes_a_georeferenced_geotiff(monkeypatch, tmp_path):
    monkeypatch.setattr(sources, "_tile", fake_terrarium_tile)
    monkeypatch.setenv("RIVERPULSE_CACHE", str(tmp_path))
    p = sources.terrain(small_frame(), zoom=4)
    with rasterio.open(p) as src:
        assert src.crs is not None and src.count == 1 and src.dtypes[0] == "int16"


def test_terrain_decodes_the_terrarium_encoding(monkeypatch, tmp_path):
    monkeypatch.setattr(sources, "_tile", lambda z, x, y: fake_terrarium_tile(z, x, y, 1234.0))
    monkeypatch.setenv("RIVERPULSE_CACHE", str(tmp_path))
    z = sources.terrain_px(small_frame(), zoom=4)
    assert pytest.approx(1234.0, abs=2.0) == float(np.median(z))


def test_terrain_px_matches_the_frame_raster_shape(monkeypatch, tmp_path):
    monkeypatch.setattr(sources, "_tile", fake_terrarium_tile)
    monkeypatch.setenv("RIVERPULSE_CACHE", str(tmp_path))
    f = small_frame()
    assert sources.terrain_px(f, zoom=4).shape == (f.h * f.ss, f.w * f.ss)


def test_terrain_is_cached_and_not_refetched(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(sources, "_tile", lambda z, x, y: (calls.append(1), fake_terrarium_tile(z, x, y))[1])
    monkeypatch.setenv("RIVERPULSE_CACHE", str(tmp_path))
    f = small_frame()
    sources.terrain(f, zoom=4)
    first = len(calls)
    sources.terrain(f, zoom=4)
    assert len(calls) == first


def test_an_existing_legacy_bin_is_still_readable(tmp_path):
    p = write_legacy_terrain_bin(tmp_path)
    dem = sources.read_terrain(p)
    assert dem.ndim == 2
    assert pytest.approx(1000.0, abs=1.0) == float(np.median(dem))


def test_fetch_is_the_single_public_entry_point(local_rivers, monkeypatch, tmp_path):
    monkeypatch.setattr(sources, "_tile", fake_terrarium_tile)
    monkeypatch.setenv("RIVERPULSE_CACHE", str(tmp_path))
    nc = write_synthetic_glofas(tmp_path, n_days=4, bbox=(12.4, -23.6, 18.6, -21.0))
    monkeypatch.setattr(sources, "glofas", lambda *a, **k: nc)
    b = riverpulse.fetch(NA, 2025, size=(120, 150), ss=1, zoom=4)
    assert b.frame.proj and len(b.reaches) > 0 and b.q.ndim == 3
    assert len(b.dates) == b.q.shape[0]
    assert b.area.name == "Namibia"


def test_a_legacy_bin_can_be_imported_into_the_cache(tmp_path, monkeypatch):
    from conftest import write_legacy_terrain_bin
    monkeypatch.setenv("RIVERPULSE_CACHE", str(tmp_path))
    f = small_frame()
    b = write_legacy_terrain_bin(tmp_path / "old.bin")
    out = sources.import_legacy_terrain(f, b, zoom=4)
    assert out.exists()
    calls = []
    monkeypatch.setattr(sources, "_tile", lambda *a: calls.append(1))
    assert sources.terrain(f, zoom=4) == out and not calls


def test_terrain_is_georeferenced_in_mercator_not_in_latitude(monkeypatch, tmp_path):
    """Regression: terrarium rows are uniform in Mercator y, not in latitude.

    Writing the stitched DEM as EPSG:4326 with from_bounds declares the rows uniform in
    latitude and stretches the relief: measured 49 km of misplacement over South Africa
    and 232 km over the lower 48.
    """
    from conftest import gradient_tile, merc_y
    monkeypatch.setattr(sources, "_tile", gradient_tile)
    monkeypatch.setenv("RIVERPULSE_CACHE", str(tmp_path))
    zoom = 5
    f = riverpulse.frame(area_from_bbox((12.0, -30.0, 26.0, -17.0)), size=(120, 150), ss=1)
    z = sources.terrain_px(f, zoom=zoom)

    n = 2 ** zoom * 256
    inv = f.transformer(inverse=True)
    for py in (20, 75, 130):
        x, y = f.from_px(60.0, float(py))
        lon, lat = inv.transform(x, y)
        expected = (0.5 - merc_y(lat) / (2 * np.pi * 6378137.0)) * n
        assert abs(float(z[py, 60]) - expected) < 2.0, (py, lat, z[py, 60], expected)


KM40 = (15.7, -22.5, 16.1, -22.2)       # a catchment of about 40 km


@pytest.mark.parametrize("bbox, zoom", [
    ((11.7, -29.0, 25.3, -17.0), 8),    # Namibia
    ((5.9, 45.8, 10.5, 47.8), 8),       # Switzerland
    ((14.6, -23.4, 17.4, -21.2), 8),    # 300 km
    (KM40, 11)])
def test_a_small_study_area_gets_finer_terrain_than_a_country(bbox, zoom):
    """At one fixed level, a 40 km catchment was drawn in squares of 13 by 13 pixels."""
    f = riverpulse.frame(area_from_bbox(bbox))
    assert sources.terrain_zoom(f) == zoom


def test_fetch_and_still_use_the_same_terrain_without_being_told(monkeypatch, tmp_path):
    asked = []
    monkeypatch.setattr(sources, "_tile",
                        lambda z, x, y: (asked.append(z), fake_terrarium_tile(z, x, y))[1])
    monkeypatch.setattr(sources, "_hydrorivers_zip", lambda code, progress=None: rivers)
    monkeypatch.setenv("RIVERPULSE_CACHE", str(tmp_path / "cache"))
    rivers = river_file(tmp_path, [(1, 2, 16.0, -22.3, 15.9, -22.35), (2, 0, 15.9, -22.35, 15.8, -22.4)])
    nc = write_synthetic_glofas(tmp_path, bbox=(15.5, -22.7, 16.3, -22.0))
    b = riverpulse.fetch(area_from_bbox(KM40), 2025, ss=1, glofas_file=nc)
    first = len(asked)
    p = riverpulse.prepare(b)
    riverpulse.still(p, date=p.dates[0], labels=False)
    assert set(asked) == {11} and len(asked) == first


def test_imported_terrain_is_used_for_a_small_area_too(monkeypatch, tmp_path):
    monkeypatch.setenv("RIVERPULSE_CACHE", str(tmp_path))
    monkeypatch.setattr(sources, "_tile", None)         # nothing may be downloaded
    f = riverpulse.frame(area_from_bbox(KM40), ss=1)
    out = sources.import_legacy_terrain(f, write_legacy_terrain_bin(tmp_path / "old.bin"))
    assert sources.terrain(f) == out
