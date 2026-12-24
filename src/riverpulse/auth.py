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
PROFILE_URL = f"https://{EWDS_HOST}/profile"
LICENCE = "cems-floods"         # what the store calls the CEMS-FLOODS datasets licence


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
        "  or call riverpulse.auth(key=...) to use it for this session only."
    )


def _ask_copernicus(url: str, key: str) -> None:
    """Refuse a token the store does not know, and an account without the licence."""
    from ecmwf.datastores import Client
    from requests import HTTPError

    store = Client(url=url, key=key, maximum_tries=1)
    try:
        store.check_authentication()
    except HTTPError as e:
        if e.response is None or e.response.status_code != 401:
            raise
        raise RuntimeError(
            "Copernicus does not know this token. Copy the personal access token again from\n"
            f"{PROFILE_URL}\n"
            "Take only the code itself, not the word in front of it.") from None
    if LICENCE not in {x["id"] for x in store.get_accepted_licences()}:
        raise RuntimeError(
            "The token works, but one step is missing: your account has to accept the\n"
            "CEMS-FLOODS datasets licence. It is at the bottom of this page:\n"
            f"{DATASET_URL}?tab=download#manage-licences")


def auth(url: str | None = None, key: str | None = None, check: bool = False) -> dict:
    """Check that GloFAS credentials exist. Returns where they came from, never the key.

    Nothing is written to disk. Passing a `key` keeps it in memory for this session, and
    sends it to EWDS even when ~/.cdsapirc points at CDS.

    `check` also asks Copernicus whether it knows the token and whether the licence of the
    data is accepted, so a mistake shows now and not in the middle of `fetch`.
    """
    source = "argument"
    if key is not None:
        url, key = url or EWDS_URL, key.strip()
    else:
        rc_url, key = _read_rc()
        url, source = url or rc_url, "cdsapirc"
    if not url or not key:
        raise _no_credentials()
    if EWDS_HOST not in url:
        warnings.warn(
            f"credentials point at {url!r}, but GloFAS historical data lives on "
            f"{EWDS_HOST}. If downloads fail with a 404, that is why: pass "
            "riverpulse.auth(key=...) with your EWDS token.",
            UserWarning, stacklevel=2,
        )
    if check:
        _ask_copernicus(url, key)
    _SESSION["url"], _SESSION["key"] = url, key
    return {"url": url, "source": source, "ok": True}


_SESSION: dict[str, str | None] = {"url": None, "key": None}


def credentials() -> tuple[str, str]:
    """The url and key to hand to cdsapi, checking them first if auth() has not run."""
    if not _SESSION["url"] or not _SESSION["key"]:
        auth()
    return str(_SESSION["url"]), str(_SESSION["key"])
