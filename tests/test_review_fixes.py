"""Findings from the whole-branch review. Each test is a scenario that produced a wrong
picture, a wrong number or a confusing failure before the fix."""
import numpy as np
import pytest

import riverpulse
from riverpulse import builders, cache, render, sources
from conftest import (area_from_bbox, fake_terrarium_tile, fixture_reaches, prepared,
                      write_synthetic_glofas)

NA = area_from_bbox((11.4, -29.3, 25.9, -16.4), name="Namibia")


@pytest.fixture
def tiles(monkeypatch, tmp_path):
    monkeypatch.setattr(sources, "_tile", fake_terrarium_tile)
    monkeypatch.setenv("RIVERPULSE_CACHE", str(tmp_path))


# C3 -------------------------------------------------------------------------
def test_the_glofas_cache_key_separates_different_windows_and_months(tmp_path, monkeypatch):
    monkeypatch.setenv("RIVERPULSE_CACHE", str(tmp_path))
    a = sources._glofas_target(NA, 2025, None, "4_0")
    b = sources._glofas_target(NA, 2025, [1, 2], "4_0")
    c = sources._glofas_target(area_from_bbox((11.4, -29.3, 20.0, -16.4), name="Namibia"),
                               2025, None, "4_0")
    assert len({a, b, c}) == 3


# I9 -------------------------------------------------------------------------
def test_the_glofas_request_is_padded_beyond_the_area():
    n, w, s, e = sources.glofas_request(NA, 2025)["area"]
    aw, as_, ae, an = NA.bbox
    assert n > an and e > ae and s < as_ and w < aw


# I12 ------------------------------------------------------------------------
def test_a_gap_in_the_dates_is_refused(tmp_path):
    import xarray as xr
    p = write_synthetic_glofas(tmp_path, n_days=6)
    with xr.open_dataset(p) as ds:
        ds2 = ds.isel(valid_time=[0, 1, 4, 5]).load()
    p2 = tmp_path / "gappy.nc"
    ds2.to_netcdf(p2)
    with pytest.raises(ValueError, match="gap"):
        sources.read_glofas(p2)


# C5 -------------------------------------------------------------------------
def test_prepare_min_upland_actually_filters(tiles, tmp_path, monkeypatch):
    from conftest import HR_ZIP
    monkeypatch.setattr(sources, "_hydrorivers_zip", lambda code, progress=None: HR_ZIP)
    nc = write_synthetic_glofas(tmp_path, n_days=5, bbox=(12.4, -23.6, 18.6, -21.0))
    monkeypatch.setattr(sources, "glofas", lambda *a, **k: nc)
    area = area_from_bbox((12.4, -23.6, 18.6, -21.0), name="NA")
    b = riverpulse.fetch(area, 2025, size=(96, 120), ss=1, zoom=4, min_upland=100)
    before = len(b.reaches)
    big = riverpulse.prepare(b, min_upland=5000)
    assert len(big.q) < before
    assert big.upland.min() >= 5000
    assert big.seg_owner.max() < len(big.q)
    # and the bundle is untouched, so a second, looser call still sees the whole network
    assert len(b.reaches) == before
    assert len(riverpulse.prepare(b, min_upland=100).q) == before


# C7 -------------------------------------------------------------------------
def test_a_river_leaving_by_land_counts_as_an_outlet():
    p = prepared()
    nd = np.asarray(p.reaches["NEXT_DOWN"].values).copy()
    nd[0] = 999_999                      # flows on into a reach outside the clipped area
    p.reaches.loc[:, "NEXT_DOWN"] = nd
    assert bool(p.outlet[0])


def test_a_river_that_leaves_for_an_inland_sea_counts_but_one_that_ends_inside_does_not():
    """The Okavango leaves Namibia for its delta in Botswana; the Ekuma ends in Etosha Pan."""
    p = prepared()
    nd = np.asarray(p.reaches["NEXT_DOWN"].values).copy()
    nd[0], nd[1] = 999_999, 0
    p.reaches.loc[:, "NEXT_DOWN"] = nd
    p.reaches.loc[:, "ENDORHEIC"] = 1
    assert list(np.flatnonzero(p.outlet)) == [0]


# C6 -------------------------------------------------------------------------
def test_the_legend_states_the_actual_reference_and_the_damping():
    head, sub = render.legend_text(prepared(reference="median", eps=0.2))
    assert "median" in head.lower()
    assert "0.2" in sub


def test_the_legend_follows_a_custom_reference():
    head, _ = render.legend_text(prepared(reference=lambda a: np.full(a.shape[0], 7.0)))
    assert "custom" in head.lower()


# I19 ------------------------------------------------------------------------
def test_the_footer_version_follows_the_system_version():
    p = prepared()
    p.system_version = "5_0"
    assert "v5" in builders.panel().resolve(p).footer
    assert "v4" not in builders.panel().resolve(p).footer


# C2 -------------------------------------------------------------------------
def test_the_subtitle_year_is_the_year_asked_for():
    p = prepared()
    p.dates = ["2024-12-31"] + p.dates[1:]
    p.year = 2025
    assert "2025" in builders.panel().resolve(p).subtitle


# I22 ------------------------------------------------------------------------
def test_the_day_shown_advances_one_frame_at_a_time():
    seen = [render.day_shown(render.day_at(i, 10, fps=30, per_day=2, intro=0.0))
            for i in range(20)]
    assert seen == sorted(seen)
    assert max(seen.count(d) for d in set(seen)) == 2


# C4 -------------------------------------------------------------------------
def test_the_frame_cache_key_changes_with_the_title_and_the_labels(tiles):
    p = prepared()
    a = render.content_key(p, riverpulse.theme("paper"),
                           builders.labels(cities=False, rivers=False).resolve(None)
                           if False else builders.Labels([], []),
                           builders.panel(title="One").resolve(p), [])
    b = render.content_key(p, riverpulse.theme("paper"), builders.Labels([], []),
                           builders.panel(title="Two").resolve(p), [])
    assert a != b


def test_the_base_cache_key_changes_with_a_theme_override():
    p = prepared()
    a = render._base_key(p, riverpulse.theme("paper"), 8)
    b = render._base_key(p, riverpulse.theme("paper", paper="#E8D9BC"), 8)
    assert a != b


# I18 ------------------------------------------------------------------------
def test_the_high_percentile_reference_is_not_called_q95():
    p = prepared(reference="p95")
    assert "95" in p.reference_label


def test_q95_still_works_but_warns_about_the_hydrology_meaning():
    with pytest.warns(UserWarning, match="Q95"):
        prepared(reference="q95")


# I8 -------------------------------------------------------------------------
def test_a_country_with_distant_territories_uses_its_mainland():
    fr = riverpulse.area(country="France")
    w, s, e, n = fr.bbox
    assert e - w < 20 and 40 < s < 45        # not Guyane, not Reunion


def test_the_united_states_resolves_to_the_lower_48():
    us = riverpulse.area(country="United States of America")
    w, s, e, n = us.bbox
    assert -130 < w < -120 and -70 < e < -60


# I11 ------------------------------------------------------------------------
def test_save_and_load_keeps_the_area(tmp_path):
    p = prepared()
    p.save(tmp_path / "r.npz")
    q = riverpulse.prepare.load(tmp_path / "r.npz")
    assert q.frame.area is not None
    assert q.frame.area.name == p.frame.area.name


def test_save_and_load_keeps_every_match_counter(tmp_path):
    p = prepared()
    p.report.n_snap_rejected = 7
    p.report.n_rescale_refused = 3
    p.report.n_main_kept = 5
    p.save(tmp_path / "r.npz")
    q = riverpulse.prepare.load(tmp_path / "r.npz")
    assert q.report.n_snap_rejected == 7 and q.report.n_rescale_refused == 3
    assert q.report.n_main_kept == 5


# I14 ------------------------------------------------------------------------
def test_a_bare_string_to_labels_is_a_clear_error():
    with pytest.raises(TypeError, match="list"):
        riverpulse.labels(cities="Windhoek").resolve(NA)


def test_the_metric_label_says_leaving_the_area_when_rivers_leave_by_land():
    p = prepared()
    nd = np.asarray(p.reaches["NEXT_DOWN"].values).copy()
    nd[0] = 999_999
    p.reaches.loc[:, "NEXT_DOWN"] = nd
    assert "LEAVING" in builders.panel().resolve(p).metric_label


def test_the_metric_label_says_to_the_sea_when_every_outlet_is_a_sea_outlet():
    p = prepared()
    nd = np.asarray(p.reaches["NEXT_DOWN"].values).copy()
    ids = set(np.asarray(p.reaches["HYRIV_ID"].values).tolist())
    nd = np.array([0 if x not in ids else x for x in nd])
    p.reaches.loc[:, "NEXT_DOWN"] = nd
    assert "SEA" in builders.panel().resolve(p).metric_label


@pytest.mark.parametrize("size", [(1080, 1350), (1920, 1350), (1080, 1080)])
def test_panel_text_is_shrunk_to_fit_its_box(size):
    """Panel strings vary with the area, the reference and the theme, so any fixed size
    eventually overflows. The renderer shrinks instead."""
    import riverpulse as rp
    from riverpulse.layout import Layout
    th = rp.theme("paper")
    p = prepared()
    lay = Layout(rp.frame(p.frame.area, size=size))
    head, sub = render.legend_text(p)
    box = lay.region("legend").w
    for text, role in ((head, "caption"), (sub, "label")):
        fitted = render.fit_size(th, text, lay.type_size(role), box)
        assert th.font(fitted).getlength(text) <= box
    footer = builders.panel().resolve(p).footer
    fbox = lay.region("footer").w
    assert th.font(render.fit_size(th, footer, lay.type_size("small"), fbox)).getlength(footer) <= fbox


# corporate TLS interception -------------------------------------------------
def test_an_intercepted_tls_connection_explains_itself(monkeypatch, tmp_path):
    import requests
    monkeypatch.setenv("RIVERPULSE_CACHE", str(tmp_path))
    monkeypatch.delenv("RIVERPULSE_HYDRORIVERS", raising=False)

    def boom(*a, **k):
        raise requests.exceptions.SSLError("self-signed certificate in certificate chain")

    monkeypatch.setattr(requests, "get", boom)
    with pytest.raises(RuntimeError) as e:
        sources._hydrorivers_zip("af")
    msg = str(e.value)
    assert "REQUESTS_CA_BUNDLE" in msg
    assert "RIVERPULSE_HYDRORIVERS" in msg
    assert "verify=False" not in msg          # never suggest turning verification off


def test_an_existing_hydrorivers_download_can_be_reused(monkeypatch, tmp_path):
    from conftest import HR_ZIP
    import shutil
    store = tmp_path / "elsewhere"
    store.mkdir()
    shutil.copy(HR_ZIP, store / "HydroRIVERS_v10_af_shp.zip")
    monkeypatch.setenv("RIVERPULSE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("RIVERPULSE_HYDRORIVERS", str(store))
    import requests
    monkeypatch.setattr(requests, "get", lambda *a, **k: pytest.fail("should not download"))
    assert sources._hydrorivers_zip("af").exists()


def test_several_folders_can_be_listed_for_existing_downloads(monkeypatch, tmp_path):
    from conftest import HR_ZIP
    import os
    import shutil
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    shutil.copy(HR_ZIP, b / "HydroRIVERS_v10_af_shp.zip")
    monkeypatch.setenv("RIVERPULSE_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("RIVERPULSE_HYDRORIVERS", os.pathsep.join([str(a), str(b)]))
    assert sources._hydrorivers_zip("af").exists()


@pytest.mark.parametrize("size", [(1080, 1350), (1920, 1350), (1080, 1080)])
def test_the_metric_label_fits_its_box(size):
    """Found on Botswana: DISCHARGE LEAVING THE AREA is longer than DISCHARGE TO THE SEA
    and ran under the curve caption."""
    import riverpulse as rp
    from riverpulse.layout import Layout
    th = rp.theme("paper")
    p = prepared()
    lay = Layout(rp.frame(p.frame.area, size=size))
    box = lay.region("metric").w
    for label in ("DISCHARGE TO THE SEA", "DISCHARGE LEAVING THE AREA",
                  "THE LARGEST RIVER IN FRAME"):
        spaced = " ".join(label)
        fitted = render.fit_size(th, spaced, lay.type_size("label"), box)
        assert th.font(fitted).getlength(spaced) <= box, (label, size)
