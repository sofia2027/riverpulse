"""Themes: the palette a map is drawn in, and the passes that give it its look.

A Theme is mostly data -- paper, ink, the land ramp, the sun, the flow colour stops. But
it is not only data. The USA project's look comes as much from a bloom pass over the
ribbons and a dropped country shadow as from its colours, so a Theme also carries three
optional image-to-image hooks. Without them every theme is a reskin of one picture, which
is the fastest route to output that looks generated.

Built in:
  paper   the South Africa look: warm paper, shaded relief, brown-to-blue against the
          reach's own normal. The default, and proven across eighteen areas.
  ember   the USA look: near-black relief, steel blue through amber to gold, with bloom.
          It exists mainly to prove the hook contract carries a real second look.
"""
from __future__ import annotations

import functools
import pathlib
from dataclasses import dataclass, field, fields, replace
from typing import Callable

import numpy as np

_FONTS = pathlib.Path(__file__).resolve().parent / "data" / "fonts"
_FONT_FILES = {
    "sans": "Inter[opsz,wght].ttf",
    "cond": "Oswald[wght].ttf",
    "serif": "SourceSerif4[opsz,wght].ttf",
}
_COLOUR_FIELDS = ("paper", "ink", "land_low", "land_high", "dry_col", "network_col", "accent")


def _colour(value, name: str) -> tuple[float, float, float]:
    """A colour as three floats in 0-1, from #rrggbb, 0-255 ints, or 0-1 floats."""
    if isinstance(value, str):
        v = value.strip().lstrip("#")
        if len(v) != 6:
            raise ValueError(f"{name}: {value!r} is not a #rrggbb colour")
        try:
            return tuple(int(v[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
        except ValueError:
            raise ValueError(f"{name}: {value!r} is not a #rrggbb colour") from None
    try:
        t = tuple(float(c) for c in value)
    except (TypeError, ValueError):
        raise ValueError(f"{name}: {value!r} is not a colour") from None
    if len(t) != 3:
        raise ValueError(f"{name}: a colour needs three components, got {len(t)}")
    if any(c > 1.0 for c in t):
        t = tuple(c / 255.0 for c in t)
    if any(not 0.0 <= c <= 1.0 for c in t):
        raise ValueError(f"{name}: {value!r} is outside the range of a colour")
    return t


@dataclass(frozen=True)
class Theme:
    name: str = "paper"
    paper: tuple = (222 / 255, 205 / 255, 176 / 255)
    ink: tuple = (52 / 255, 38 / 255, 30 / 255)
    land_low: tuple = (0.86, 0.79, 0.67)
    land_high: tuple = (0.70, 0.56, 0.42)
    network_col: tuple = (176 / 255, 150 / 255, 120 / 255)
    dry_col: tuple = (168 / 255, 140 / 255, 102 / 255)
    accent: tuple = (30 / 255, 70 / 255, 120 / 255)
    elev_top: float = 3200.0          # elevation at which the land ramp reaches land_high
    relief_exag: float = 3.0
    sun_az: float = 315.0
    sun_el: float = 42.0
    shade_lo: float = 0.55
    shade_hi: float = 0.55
    shadow: float = 0.30              # 0 drops the country drop-shadow entirely
    flow_stops: tuple = (-1.3, -0.6, -0.15, 0.25, 0.7, 1.2)
    flow_cols: tuple = ((150, 92, 52), (196, 140, 82), (214, 196, 150),
                        (96, 170, 176), (44, 120, 172), (30, 66, 140))
    post_base: Callable | None = field(default=None, compare=False)
    post_ribbons: Callable | None = field(default=None, compare=False)
    post_frame: Callable | None = field(default=None, compare=False)

    @functools.cached_property
    def _cols(self) -> np.ndarray:
        a = np.asarray(self.flow_cols, dtype=float)
        return a / 255.0 if a.max() > 1.0 else a

    def flow_colour(self, lr) -> np.ndarray:
        """Colour for log10(flow / the reach's own reference). Clamped at both ends."""
        stops = np.asarray(self.flow_stops, dtype=float)
        cols = self._cols
        lr = np.asarray(lr, dtype=float)
        return np.stack([np.interp(lr, stops, cols[:, k]) for k in range(3)], axis=-1)

    def font(self, size: int, kind: str = "sans"):
        from PIL import ImageFont
        try:
            name = _FONT_FILES[kind]
        except KeyError:
            raise ValueError(f"font kind must be one of {sorted(_FONT_FILES)}, not {kind!r}") from None
        return _load_font(name, int(size))


@functools.lru_cache(maxsize=64)
def _load_font(name: str, size: int):
    from PIL import ImageFont
    return ImageFont.truetype(str(_FONTS / name), size)


def _bloom(strength: float = 0.5, radius: int = 5):
    """The USA project's glow: blur the bright parts and add them back."""
    def hook(im):
        from PIL import Image, ImageChops, ImageFilter
        glow = im.filter(ImageFilter.GaussianBlur(radius))
        glow = Image.eval(glow, lambda v: int(v * strength))
        return ImageChops.add(im, glow)
    return hook


_BUILTIN = {
    "paper": {},
    "ember": dict(
        name="ember",
        paper=(0.055, 0.063, 0.078),
        ink=(0.88, 0.89, 0.92),
        land_low=(0.085, 0.10, 0.12),
        land_high=(0.21, 0.23, 0.26),
        network_col=(0.16, 0.19, 0.24),
        dry_col=(0.14, 0.16, 0.20),
        accent=(0.94, 0.59, 0.20),
        shade_lo=0.55, shade_hi=0.90, shadow=0.0,
        flow_cols=((34, 48, 66), (56, 74, 98), (80, 106, 136),
                   (236, 150, 50), (240, 96, 60), (255, 196, 150)),
        post_ribbons=_bloom(0.5, 5),
    ),
}


def themes() -> list[str]:
    """The built-in theme names."""
    return sorted(_BUILTIN)


def theme(name: str = "paper", **overrides) -> Theme:
    """A built-in theme, with any field overridden.

    >>> theme("paper", paper="#E8D9BC")
    >>> theme("ember", post_frame=my_grain_pass)
    """
    if name not in _BUILTIN:
        raise ValueError(f"no theme called {name!r}; built-in themes are {themes()}")
    base = Theme(**{**{"name": name}, **_BUILTIN[name]})
    if not overrides:
        return base
    known = {f.name for f in fields(Theme)}
    unknown = sorted(set(overrides) - known)
    if unknown:
        raise TypeError(f"theme() got unexpected keyword(s) {unknown}; fields are {sorted(known)}")
    clean = {k: (_colour(v, k) if k in _COLOUR_FIELDS else v) for k, v in overrides.items()}
    return replace(base, **clean)
