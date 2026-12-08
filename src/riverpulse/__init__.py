"""riverpulse — GloFAS river discharge animations for any river network."""
from __future__ import annotations

from . import progress
from .area import Area, area
from .auth import auth
from .citation import citation, citations
from .frame import Frame, frame

__version__ = "0.1.0"
__all__ = ["Area", "area", "auth", "progress", "Frame", "frame", "citation", "citations", "__version__"]
