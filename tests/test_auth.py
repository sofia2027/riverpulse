"""Task 4: credentials are checked, never stored by us."""
import pytest

import riverpulse

EWDS = "https://ewds.climate.copernicus.eu/api"


def test_auth_accepts_an_explicit_url_and_key_without_writing_to_disk(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    out = riverpulse.auth(url=EWDS, key="tok")
    assert out["source"] == "argument" and out["ok"]
    assert out["url"] == EWDS
    assert not (tmp_path / ".cdsapirc").exists()


def test_auth_reads_cdsapirc_when_nothing_is_passed(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    (tmp_path / ".cdsapirc").write_text(f"url: {EWDS}\nkey: tok\n")
    out = riverpulse.auth()
    assert out["source"] == "cdsapirc" and out["ok"] and out["url"] == EWDS


def test_auth_with_no_credentials_explains_how_to_get_them(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    with pytest.raises(RuntimeError) as e:
        riverpulse.auth()
    assert "ewds.climate.copernicus.eu" in str(e.value)
    assert "CEMS-FLOODS" in str(e.value)


def test_auth_warns_when_the_url_is_not_ewds(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    with pytest.warns(UserWarning, match="ewds"):
        riverpulse.auth(url="https://cds.climate.copernicus.eu/api", key="tok")


def test_auth_never_puts_the_key_in_what_it_returns(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    out = riverpulse.auth(url=EWDS, key="super-secret-token")
    assert "super-secret-token" not in repr(out)


def test_a_cdsapirc_missing_its_key_is_refused(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    (tmp_path / ".cdsapirc").write_text(f"url: {EWDS}\n")
    with pytest.raises(RuntimeError):
        riverpulse.auth()
