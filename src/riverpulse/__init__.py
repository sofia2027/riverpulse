"""riverpulse — GloFAS river discharge animations for any river network."""
from __future__ import annotations

from . import progress
from .area import Area, area
from .auth import auth
from .citation import citation, citations
from .frame import Frame, frame
from .sources import Bundle, fetch

__version__ = "0.1.0"
__all__ = ["Area", "area", "auth", "progress", "Bundle", "Frame", "fetch", "frame", "citation", "citations", "__version__"]
