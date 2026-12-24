"""Downloads over a connection that is not steady, against a small server on this computer."""
from __future__ import annotations

import http.server
import io
import threading

import numpy as np
import pytest
import requests
from PIL import Image

from conftest import HR_ZIP
from riverpulse import sources


@pytest.fixture
def server(monkeypatch, tmp_path):
    """Stands in for both download servers. `trouble` says how the next requests go wrong."""
    png = io.BytesIO()
    Image.fromarray(np.full((256, 256, 3), 128, np.uint8)).save(png, "PNG")
    files = {".png": png.getvalue(), ".zip": HR_ZIP.read_bytes()}

    class Server(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        trouble, asked, connections = [], [], set()

        def do_GET(self):
            self.asked.append(self.path)
            self.connections.add(self.client_address)
            now = self.trouble.pop(0) if self.trouble else "fine"
            self.close_connection = now != "fine"
            if now == "hangs up":
                return
            body = files[self.path[-4:]]
            self.send_response(now if isinstance(now, int) else 200)
            self.send_header("Content-Length", str(len(body)))
            if self.close_connection:
                self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body[:len(body) // 2] if now == "breaks off" else body)

        def log_message(self, *args):
            pass

    s = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Server)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    here = f"http://127.0.0.1:{s.server_port}"
    monkeypatch.setattr(sources, "TILE_URL", here + "/{z}/{x}/{y}.png")
    monkeypatch.setattr(sources, "HYDRORIVERS_URL", here + "/{code}.zip")
    monkeypatch.setattr(sources, "PAUSES", (0, 0, 0, 0))
    monkeypatch.setenv("RIVERPULSE_CACHE", str(tmp_path))
    monkeypatch.delenv("RIVERPULSE_HYDRORIVERS", raising=False)
    yield Server
    s.shutdown()
    s.server_close()


def test_a_tile_that_does_not_arrive_is_asked_for_again(server):
    """One tile out of a hundred that timed out used to end the whole run."""
    server.trouble = ["hangs up", 503, "breaks off"]
    assert sources._tile(8, 140, 142).shape == (256, 256, 3)
    assert len(server.asked) == 4


def test_a_river_file_that_breaks_off_is_fetched_again(server):
    server.trouble = ["breaks off"]
    assert sources._hydrorivers_zip("af").read_bytes() == HR_ZIP.read_bytes()
    assert len(server.asked) == 2


def test_a_download_that_keeps_failing_says_so_in_words(server):
    server.trouble = [503, "hangs up"] * 9
    with pytest.raises(RuntimeError, match="the terrain tiles did not arrive.*again"):
        sources._tile(8, 140, 142)
    with pytest.raises(RuntimeError, match="the river network did not arrive.*again"):
        sources._hydrorivers_zip("af")
    assert len(server.asked) == 8


def test_a_file_that_is_not_there_is_asked_for_once(server):
    server.trouble = [404] * 9
    with pytest.raises(requests.HTTPError):
        sources._tile(8, 140, 142)
    assert len(server.asked) == 1


def test_the_tiles_come_over_one_connection(server):
    """A new connection for each of them took four times as long."""
    for x in range(5):
        sources._tile(8, x, 142)
    assert len(server.asked) == 5 and len(server.connections) == 1
