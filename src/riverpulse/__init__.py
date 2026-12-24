"""riverpulse — GloFAS river discharge animations for any river network."""
from __future__ import annotations

from . import check
from . import progress
from .area import Area, area
from .auth import auth
from .builders import Event, Label, Labels, Panel, cities, event, labels, panel, rivers
from .citation import citation, citations
from .frame import CANVASES, Frame, choose_canvas, fill_fraction, frame
from . import prepare as _prepare_mod
from .prepare import Prepared, prepare
from . import render
from .render import animate, still
from .sources import Bundle, fetch
from .style import Theme, theme, themes

__version__ = "0.1.1"
__all__ = ["Area", "area", "auth", "check", "progress", "Bundle", "Frame", "Event", "Label", "Labels", "Panel", "Prepared", "Theme", "cities", "event", "animate", "still", "render", "labels", "panel", "rivers", "prepare", "theme", "themes", "fetch", "frame", "citation", "citations", "__version__"]

prepare.load = _prepare_mod.load          # riverpulse.prepare.load(path)
