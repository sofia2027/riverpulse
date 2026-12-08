"""Shared test helpers. No downloaded data and no GloFAS data anywhere in here."""
from __future__ import annotations

import math
import pathlib

import numpy as np
import pytest
from shapely.geometry import Polygon

import riverpulse

FIX = pathlib.Path(__file__).resolve().parent / "fixtures"


def area_from_bbox(bbox, name="test"):
    """An Area covering a lon/lat box, without touching the bundled country layer."""
    w, s, e, n = bbox
    return riverpulse.Area(name=name, geometry=Polygon([(w, s), (e, s), (e, n), (w, n)]),
                           continent_code="af")


def parse_proj(proj: str) -> dict:
    out = {}
    for tok in proj.split():
        if tok.startswith("+") and "=" in tok:
            k, v = tok[1:].split("=", 1)
            try:
                out[k] = float(v)
            except ValueError:
                out[k] = v
    return out


def densified_outline(bbox, n=200):
    """Points around a lon/lat box, dense enough to capture curved parallels."""
    w, s, e, n_ = bbox
    lons = np.linspace(w, e, n)
    lats = np.linspace(s, n_, n)
    x = np.concatenate([lons, np.full(n, e), lons[::-1], np.full(n, w)])
    y = np.concatenate([np.full(n, s), lats, np.full(n, n_), lats[::-1]])
    return x, y


def corners_in_px(frame, bbox):
    """The box outline in final-size pixel coordinates."""
    lon, lat = densified_outline(bbox)
    x, y = frame.transformer().transform(lon, lat)
    px, py = frame.to_px(x, y, ss=1)
    return np.asarray(px), np.asarray(py)


def frame_of(size):
    return riverpulse.frame(area_from_bbox((15.5, -35.2, 33.5, -21.5)), size=size)


@pytest.fixture
def fixtures():
    return FIX
