"""Task 4: credentials are checked, never stored by us."""
import http.server
import json
import sys
import threading

import pytest

import riverpulse
from riverpulse.auth import credentials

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


def test_a_key_alone_goes_to_the_early_warning_store(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    (tmp_path / ".cdsapirc").write_text("url: https://cds.climate.copernicus.eu/api\nkey: era5\n")
    assert riverpulse.auth(key=" tok\n") == {"url": EWDS, "source": "argument", "ok": True}
    assert credentials() == (EWDS, "tok")


@pytest.fixture
def store(monkeypatch):
    """A stand-in for the Early Warning Data Store that knows one token, "good"."""
    class Store(http.server.BaseHTTPRequestHandler):
        licences = ["terms-of-use-cems", "cems-floods"]

        def do_GET(self):
            known = self.headers["PRIVATE-TOKEN"] == "good" or "/account/" not in self.path
            body = json.dumps({"licences": [{"id": i, "revision": 1} for i in self.licences],
                               "messages": []} if known else {"title": "Authentication failed"})
            self.send_response(200 if known else 401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body.encode())

        do_POST = do_GET

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Store)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    module = sys.modules["riverpulse.auth"]
    monkeypatch.setattr(module, "EWDS_HOST", "127.0.0.1")
    monkeypatch.setattr(module, "EWDS_URL", f"http://127.0.0.1:{server.server_port}/api")
    monkeypatch.setitem(module._SESSION, "url", None)
    monkeypatch.setitem(module._SESSION, "key", None)
    yield Store
    server.shutdown()
    server.server_close()


def test_check_accepts_a_token_that_copernicus_knows(store):
    assert riverpulse.auth(key="good", check=True)["ok"]
    assert credentials()[1] == "good"


def test_check_refuses_a_wrong_token_and_keeps_the_one_that_works(store):
    riverpulse.auth(key="good")
    with pytest.raises(RuntimeError, match="does not know this token") as e:
        riverpulse.auth(key="wrong-token", check=True)
    assert "wrong-token" not in str(e.value)
    assert credentials()[1] == "good"


def test_check_says_that_the_licence_is_not_accepted_yet(store):
    store.licences = ["terms-of-use-cems"]
    with pytest.raises(RuntimeError, match="CEMS-FLOODS datasets licence"):
        riverpulse.auth(key="good", check=True)
