"""Where the panel furniture sits, for any frame size.

Each hand-built project carries about thirty hardcoded pixel positions, which is why they
all run at one aspect ratio and a second size means a second set of numbers. Here a region
is an anchor plus fractions of the frame, so 1080x1350, 1920x1350 and 1080x1080 all work
from one description. The portrait numbers are calibrated against the South Africa
project, so the look carries over.
"""
from __future__ import annotations

from dataclasses import dataclass

# Anchors: which corner each region is measured from.
_TL, _TR, _BL, _BR = "tl", "tr", "bl", "br"

# name -> (anchor, dx, dy, w, h) as fractions of frame width/height.
# The South Africa frame is 1080x1350: title at x=48 (0.044), legend at x=690 with
# width 330 (0.306 from the right edge), the date block at y=1150 (0.148 from the bottom).
_REGIONS = {
    "title":  (_TL, 0.044, 0.030, 0.62, 0.090),
    "legend": (_TR, 0.028, 0.125, 0.360, 0.055),
    "date":   (_BL, 0.044, 0.148, 0.22, 0.042),
    "metric": (_BL, 0.044, 0.070, 0.22, 0.062),
    "curve":  (_BL, 0.287, 0.070, 0.278, 0.062),
    "footer": (_BL, 0.044, 0.018, 0.70, 0.022),
    "credit": (_BR, 0.044, 0.018, 0.22, 0.022),
}

# role -> fraction of frame height, floored so a small frame stays readable.
_TYPE = {
    "title": 0.0385, "subtitle": 0.0111, "caption": 0.0096, "date": 0.0296,
    "metric": 0.0281, "label": 0.0089, "small": 0.0081,
}
_MIN_TYPE = 9


@dataclass(frozen=True)
class Box:
    x: float
    y: float
    w: float
    h: float
    anchor: str

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def bottom(self) -> float:
        return self.y + self.h


class Layout:
    """Panel geometry for one frame."""

    def __init__(self, frame):
        self.frame = frame
        self.w = float(frame.w)
        self.h = float(frame.h)

    def region(self, name: str) -> Box:
        """The box a piece of furniture lives in, in final-size pixels."""
        try:
            anchor, dx, dy, fw, fh = _REGIONS[name]
        except KeyError:
            raise KeyError(
                f"no region called {name!r}; regions are {sorted(_REGIONS)}") from None
        bw, bh = fw * self.w, fh * self.h
        x = dx * self.w if anchor in (_TL, _BL) else self.w - dx * self.w - bw
        y = dy * self.h if anchor in (_TL, _TR) else self.h - dy * self.h - bh
        # keep a box inside the frame even on an extreme aspect ratio
        x = min(max(x, 0.0), max(self.w - bw, 0.0))
        y = min(max(y, 0.0), max(self.h - bh, 0.0))
        return Box(x=x, y=y, w=min(bw, self.w), h=min(bh, self.h), anchor=anchor)

    def type_size(self, role: str) -> int:
        """Point size for a role, scaled to the frame and floored at something readable."""
        try:
            frac = _TYPE[role]
        except KeyError:
            raise KeyError(f"no type role called {role!r}; roles are {sorted(_TYPE)}") from None
        return max(int(round(frac * self.h)), _MIN_TYPE)

    def pad(self) -> float:
        """The standard gutter, used for gaps between stacked items."""
        return round(0.012 * self.h)
