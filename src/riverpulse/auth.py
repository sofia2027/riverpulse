"""Credential checks for the Copernicus Early Warning Data Store.

This package never stores a token. `cdsapi` owns ~/.cdsapirc, and all this does is
confirm that usable credentials exist and say how to get them when they do not. An
explicit url and key may be passed through for the session, because ~/.cdsapirc holds
only one url/key pair and EWDS issues a different token from the CDS one many people
already have for ERA5.
"""
from __future__ import annotations

import os
import pathlib
import warnings

EWDS_HOST = "ewds.climate.copernicus.eu"
EWDS_URL = f"https://{EWDS_HOST}/api"
DATASET_URL = f"https://{EWDS_HOST}/datasets/cems-glofas-historical"


def _rc_path() -> pathlib.Path:
    home = os.environ.get("USERPROFILE") or os.environ.get("HOME") or "~"
    return pathlib.Path(home).expanduser() / ".cdsapirc"


def _read_rc() -> tuple[str | None, str | None]:
    p = _rc_path()
    if not p.is_file():
        return None, None
    url = key = None
    for line in p.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        name, _, value = line.partition(":")
        name, value = name.strip().lower(), value.strip()
        if name == "url":
            url = value
        elif name == "key":
            key = value
    return url, key


def _no_credentials() -> RuntimeError:
    return RuntimeError(
        "riverpulse found no Copernicus credentials.\n"
        f"  1. Make an ECMWF account and accept the CEMS-FLOODS datasets licence at\n"
        f"     {DATASET_URL}\n"
        f"  2. Put your personal access token in {_rc_path()}:\n"
        f"       url: {EWDS_URL}\n"
        "       key: <your-token>\n"
        "  or call riverpulse.auth(url=..., key=...) to use them for this session only."
    )


def auth(url: str | None = None, key: str | None = None) -> dict:
    """Check that GloFAS credentials exist. Returns where they came from, never the key.

    Nothing is written to disk. Passing `url` and `key` keeps them in memory for this
    session, which is the way to reach EWDS when ~/.cdsapirc already points at CDS.
    """
    source = "argument"
    if url is None or key is None:
        rc_url, rc_key = _read_rc()
        url, key, source = url or rc_url, key or rc_key, "cdsapirc"
    if not url or not key:
        raise _no_credentials()
    if EWDS_HOST not in url:
        warnings.warn(
            f"credentials point at {url!r}, but GloFAS historical data lives on "
            f"{EWDS_HOST}. If downloads fail with a 404, that is why: pass "
            f"riverpulse.auth(url={EWDS_URL!r}, key=...) with your EWDS token.",
            UserWarning, stacklevel=2,
        )
    _SESSION["url"], _SESSION["key"] = url, key
    return {"url": url, "source": source, "ok": True}


_SESSION: dict[str, str | None] = {"url": None, "key": None}


def credentials() -> tuple[str, str]:
    """The url and key to hand to cdsapi, checking them first if auth() has not run."""
    if not _SESSION["url"] or not _SESSION["key"]:
        auth()
    return str(_SESSION["url"]), str(_SESSION["key"])
