"""Getting a file from Copernicus, against a small stand-in of its data store on this computer."""
from __future__ import annotations

import http.server
import json
import sys
import threading

import pytest

import riverpulse
from conftest import area_from_bbox
from riverpulse import sources

WINDHOEK = area_from_bbox((16.6, -23.0, 17.5, -22.0), name="Windhoek")
REQUEST = sources.glofas_request(WINDHOEK, 2024)


@pytest.fixture
def store(monkeypatch):
    """`jobs` are the requests the account sent before, `sent` the ones it sends now."""
    class Store(http.server.BaseHTTPRequestHandler):
        jobs, sent, size = {}, [], 0
        file = b"a year of water"

        def reply(self, body, status=200):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def job(self, name):
            job = self.jobs[name]
            me = f"http://{self.headers['Host']}/api/retrieve/v1/jobs/{name}"
            status = job["status"].pop(0) if len(job["status"]) > 1 else job["status"][0]
            return {"jobID": name, "processID": job["dataset"], "status": status,
                    "links": [{"rel": "monitor", "href": me}, {"rel": "self", "href": me}],
                    "metadata": {"request": {"ids": job["request"]}}}

        def do_GET(self):
            path = self.path.partition("?")[0].split("/")
            if path[-1] == "messages":
                self.reply({"messages": []})
            elif path[-1] == "jobs":
                self.reply({"jobs": [{"jobID": k, "processID": j["dataset"], "status": j["status"][0]}
                                     for k, j in self.jobs.items()]})
            elif path[-1] == "results" and self.jobs[path[-2]].get("expired"):
                self.reply({"title": "results expired"}, 404)
            elif path[-1] == "results":
                href = f"http://{self.headers['Host']}/file"
                self.reply({"asset": {"value": {"href": href, "type": "application/netcdf",
                                                "file:size": self.size or len(self.file)}}})
            elif path[-2] == "jobs":
                job = self.job(path[-1])
                gone = job["status"] == "deleted"
                self.reply({"title": "job not found"} if gone else job, 404 if gone else 200)
            elif path[-2] == "processes":
                self.reply({"id": path[-1]})
            else:
                self.reply(self.file)

        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))["inputs"]
            self.sent.append(request)
            self.jobs["new"] = {"dataset": self.path.split("/")[-2], "request": request,
                                "status": ["successful"]}
            self.reply(self.job("new"), 201)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Store)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with pytest.warns(UserWarning, match="credentials point at"):
        riverpulse.auth(url=f"http://127.0.0.1:{server.server_port}/api", key="tok")
    yield Store
    server.shutdown()
    server.server_close()
    sys.modules["riverpulse.auth"]._SESSION.update(url=None, key=None)


def earlier(status, request=REQUEST, dataset=sources.DATASET, **more):
    return {"status": status, "request": request, "dataset": dataset, **more}


def test_a_request_is_sent_and_its_file_arrives(store, tmp_path):
    sources._retrieve(REQUEST, tmp_path / "water.nc")
    assert (tmp_path / "water.nc").read_bytes() == store.file
    assert store.sent == [REQUEST]


@pytest.mark.parametrize("status", [["accepted", "running", "successful"], ["successful"]])
def test_a_request_from_an_earlier_session_is_picked_up(store, tmp_path, status):
    """The queue can take over an hour. Whoever lost the page must not have to start over."""
    store.jobs["earlier"] = earlier(status)
    sources._retrieve(REQUEST, tmp_path / "water.nc")
    assert (tmp_path / "water.nc").read_bytes() == store.file
    assert store.sent == []


def test_only_the_very_same_request_is_picked_up(store, tmp_path):
    other_year = sources.glofas_request(WINDHOEK, 2023)
    store.jobs["another year"] = earlier(["successful"], other_year)
    store.jobs["another dataset"] = earlier(["successful"], dataset="cems-glofas-forecast")
    sources._retrieve(REQUEST, tmp_path / "water.nc")
    assert store.sent == [REQUEST]


def test_a_result_that_has_expired_is_asked_for_again(store, tmp_path):
    store.jobs["last month"] = earlier(["successful"], expired=True)
    sources._retrieve(REQUEST, tmp_path / "water.nc")
    assert (tmp_path / "water.nc").read_bytes() == store.file
    assert store.sent == [REQUEST]


def test_half_a_file_is_not_taken_for_the_whole_year(store, tmp_path):
    """The next run would have found it in the cache and used it."""
    store.size = 10 * len(store.file)
    with pytest.raises(RuntimeError):
        sources._retrieve(REQUEST, tmp_path / "water.nc")
    assert not (tmp_path / "water.nc").exists()


@pytest.mark.parametrize("status", [["running", "running", "deleted"], 6 * ["running"] + ["deleted"],
                                    ["running", "running", "dismissed"]])
def test_a_request_that_was_deleted_ends_with_a_plain_sentence(store, tmp_path, status):
    """A stuck request can only be deleted on the website. Whoever does it has the page still open."""
    store.jobs["stuck"] = earlier(status)
    with pytest.raises(RuntimeError, match="deleted.*[Rr]un this again") as told:
        sources._retrieve(REQUEST, tmp_path / "water.nc")
    assert "404" not in str(told.value) and "\n" not in str(told.value)
    assert store.sent == []
