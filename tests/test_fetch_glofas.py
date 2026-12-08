"""Task 5: the GloFAS request, the cache, and the one-day date shift."""
import pytest

import riverpulse
from riverpulse import cache, sources
from conftest import area_from_bbox, write_synthetic_glofas, write_synthetic_glofas_at

NA = area_from_bbox((11.4, -29.3, 25.9, -16.4), name="Namibia")


def test_request_pins_every_constant_the_spec_fixes():
    r = sources.glofas_request(NA, 2025)
    assert r["system_version"] == ["version_4_0"]
    assert r["hydrological_model"] == ["lisflood"]
    assert r["product_type"] == ["consolidated"]
    assert r["timespan"] == ["time_mean"]
    assert r["variable"] == ["average_river_discharge_in_the_last_24_hours"]
    assert r["data_format"] == "netcdf" and r["download_format"] == "unarchived"


def test_request_area_is_north_west_south_east():
    n, w, s, e = sources.glofas_request(NA, 2025)["area"]
    assert n > s and e > w and n < 0


def test_request_months_default_to_all_twelve_and_can_be_narrowed():
    assert sources.glofas_request(NA, 2025)["month"] == [f"{m:02d}" for m in range(1, 13)]
    assert sources.glofas_request(NA, 1986, months=[1, 2, 3])["month"] == ["01", "02", "03"]


def test_request_days_cover_a_full_month():
    assert sources.glofas_request(NA, 2025)["day"] == [f"{d:02d}" for d in range(1, 32)]


def test_a_year_before_the_record_is_refused():
    with pytest.raises(ValueError, match="1979"):
        sources.glofas_request(NA, 1963)


def test_the_system_version_can_be_changed_and_is_reported():
    r = sources.glofas_request(NA, 2025, system_version="5_0")
    assert r["system_version"] == ["version_5_0"]


def test_read_shifts_valid_time_back_one_day(tmp_path):
    p = write_synthetic_glofas(tmp_path, start="2025-01-02", n_days=3)
    q, lat, lon, dates = sources.read_glofas(p)
    assert dates[0] == "2025-01-01"
    assert q.shape == (3, len(lat), len(lon))


def test_read_turns_nan_into_zero(tmp_path):
    import numpy as np
    p = write_synthetic_glofas(tmp_path, with_nan=True)
    q, *_ = sources.read_glofas(p)
    assert not np.isnan(q).any()


def test_read_falls_back_to_the_only_three_d_variable(tmp_path):
    p = write_synthetic_glofas(tmp_path, var_name="dis24")
    assert sources.read_glofas(p)[0].ndim == 3


def test_fetch_skips_a_file_already_in_the_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "cache_dir", lambda: tmp_path)
    # the name is hashed on the window and the months, so ask the package where it would put it
    target = sources._glofas_target(NA, 2025, None, "4_0")
    write_synthetic_glofas_at(target)
    called = []
    monkeypatch.setattr(sources, "_retrieve", lambda *a, **k: called.append(1))
    got = sources.glofas(NA, 2025)
    assert not called and got == target


def test_cache_dir_can_be_overridden_by_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("RIVERPULSE_CACHE", str(tmp_path / "somewhere"))
    assert cache.cache_dir() == tmp_path / "somewhere"


def test_a_year_of_data_reads_back_as_that_calendar_year(tmp_path):
    """Verified against a real Botswana 2024 download: the server returns valid_time
    2024-01-02 .. 2024-12-31, so after the one-day shift the series is
    2024-01-01 .. 2024-12-30. Only the last day of the year is missing, and no day of
    the previous year appears."""
    p = write_synthetic_glofas(tmp_path, start="2024-01-02", n_days=365)
    _, _, _, dates = sources.read_glofas(p)
    assert dates[0] == "2024-01-01"
    assert dates[-1] == "2024-12-30"
    assert len(dates) == 365
