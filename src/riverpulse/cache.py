"""Where downloaded inputs live between runs.

GloFAS queues are slow and HydroRIVERS is about 108 MB per continent, so nothing is
fetched twice. The location follows the platform's convention and can be pointed
elsewhere with RIVERPULSE_CACHE.
"""
from __future__ import annotations

import os
import pathlib


def cache_dir() -> pathlib.Path:
    """The riverpulse cache directory, created on first use."""
    override = os.environ.get("RIVERPULSE_CACHE")
    if override:
        return pathlib.Path(override).expanduser()
    try:
        from platformdirs import user_cache_dir
        return pathlib.Path(user_cache_dir("riverpulse"))
    except ImportError:
        return pathlib.Path.home() / ".cache" / "riverpulse"


def subdir(name: str) -> pathlib.Path:
    d = cache_dir() / name
    d.mkdir(parents=True, exist_ok=True)
    return d
