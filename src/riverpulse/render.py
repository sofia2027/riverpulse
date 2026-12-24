"""Drawing the map: shaded relief underneath, a standing ribbon on every river.

Each reach becomes a vertical ribbon on its own course. Height is sqrt(discharge) on one
scale for the whole map, so a big river is visibly bigger than a small one; colour is
today's flow against that reach's own normal, so a small river in flood still reads as a
flood. Ribbons are drawn north to south, which is what makes nearer ones overlap farther
ones and gives the map its depth.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import pathlib

import numpy as np

from . import cache, sources
from .builders import Labels, Panel
from .layout import Layout
from .style import Theme, theme as make_theme

MIN_RIBBON_PX = 0.6        # below this a ribbon is not worth drawing


def format_date(date: str) -> str:
    """'22 Mar 2025'. Built without %-d, which does not exist on Windows."""
    d = _dt.date.fromisoformat(str(date))
    return f"{d.day} {d.strftime('%b %Y')}"


def footer_text(prepared) -> str:
    from .builders import panel as make_panel
    return make_panel().resolve(prepared).footer


def _affine(frame):
    """Projected metres to pixels, at supersample resolution, as a rasterio transform."""
    from rasterio.transform import Affine
    a = frame.km_per_px * 1000.0 / frame.ss
    return Affine(a, 0, -frame.cx * frame.km_per_px * 1000.0,
                  0, -a, frame.cy * frame.km_per_px * 1000.0)


def _area_mask(frame) -> np.ndarray:
    from rasterio import features
    area = getattr(frame, "area", None)
    h, w = frame.h * frame.ss, frame.w * frame.ss
    if area is None:
        return np.ones((h, w), bool)
    import geopandas as gpd
    g = gpd.GeoSeries([area.geometry], crs=4326).to_crs(frame.proj)
    return features.rasterize([(geom, 1) for geom in g], out_shape=(h, w),
                              transform=_affine(frame), fill=0, dtype="uint8").astype(bool)


def _theme_sig(theme: Theme) -> str:
    """Everything about a theme that reaches the canvas.

    Keying on theme.name alone meant theme("paper", paper="#E8D9BC") shared a cached base
    map with the unmodified paper theme, so an override silently did nothing.
    """
    import dataclasses
    bits = []
    for f in dataclasses.fields(theme):
        v = getattr(theme, f.name)
        if callable(v):
            v = f"hook:{getattr(v, '__qualname__', repr(v))}:{id(v)}"
        bits.append(f"{f.name}={v}")
    return "|".join(bits)


def _base_key(prepared, theme: Theme, zoom: int | None) -> str:
    f = prepared.frame
    zoom = sources.terrain_zoom(f) if zoom is None else zoom
    sig = (f"{f.proj}|{f.w}|{f.h}|{f.ss}|{f.km_per_px:.6f}|{f.cx:.3f}|{f.cy:.3f}|"
           f"{zoom}|{_theme_sig(theme)}")
    if getattr(f, "area", None) is not None:
        sig += "|" + f.area.name
    return hashlib.sha1(sig.encode()).hexdigest()[:16]


def content_key(prepared, theme: Theme, labels, panel, events) -> str:
    """A digest of everything drawn on top of the map.

    Without this a second animate() with a new title, new labels or other flows reuses the
    cached frames and silently produces the old film -- or, after an interrupted run, a film
    with the old labels in its first half and the new ones in its second.
    """
    bits = [_theme_sig(theme), prepared.reference_label, f"{prepared.eps}",
            hashlib.sha1(np.ascontiguousarray(prepared.q)).hexdigest()]
    for group in (labels.cities or [], labels.rivers or []):
        bits += [f"{l.name}@{l.lon:.4f},{l.lat:.4f}" for l in group]
    bits += [str(panel.title), str(panel.subtitle), str(panel.metric_kind),
             str(panel.metric_label), str(panel.credit), str(panel.footer),
             str(panel.curve), repr(panel.caption)]
    bits += [f"{e.start}|{e.end}|{e.at}|{e.text}" for e in events]
    return hashlib.sha1("||".join(bits).encode()).hexdigest()[:16]


def day_shown(day_f: float) -> int:
    """The whole day a fractional frame belongs to.

    Plain round() is banker's rounding, so at two frames a day the date and the headline
    number held for three frames on even days and one on odd, while the ribbons glided.
    """
    return int(np.floor(day_f))


def legend_text(prepared) -> tuple[str, str]:
    """The legend's heading and its small print, built from what is actually drawn."""
    head = f"FLOW VS. {prepared.reference_label.upper()}"
    if prepared.eps:
        sub = (f"Height = sqrt(discharge), one scale throughout. Damped by "
               f"{prepared.eps:g} m3/s.")
    else:
        sub = "Height = sqrt(discharge), one scale throughout."
    return head, sub


def base_map(prepared, theme: Theme | None = None, zoom: int | None = None, progress=None):
    """The static map: paper, shaded relief, the country's shadow, the dormant network."""
    from PIL import Image, ImageDraw
    from scipy.ndimage import gaussian_filter, shift as nd_shift

    theme = theme or make_theme("paper")
    f = prepared.frame
    cached = cache.subdir("base") / f"base_{_base_key(prepared, theme, zoom)}.npy"
    if cached.exists():
        img = np.load(cached)
    else:
        # float32 throughout: at 2160x2700 with ss=2 the canvas is 23 Mpx, and in float64
        # the intermediates alone come to two or three gigabytes for a single still.
        z = sources.terrain_px(f, zoom=zoom, progress=progress).astype(np.float32)
        m = _area_mask(f)
        cell = np.float32(f.km_per_px * 1000.0 / f.ss)
        zs = gaussian_filter(z, 0.7)
        gy, gx = np.gradient(zs * theme.relief_exag, cell)
        az, el = np.radians(theme.sun_az), np.radians(theme.sun_el)
        slope = np.arctan(np.hypot(gx, gy))
        aspect = np.arctan2(-gx, gy)
        shade = (np.sin(el) * np.cos(slope)
                 + np.cos(el) * np.sin(slope) * np.cos(az - aspect)).astype(np.float32)
        del slope, aspect, gx, gy, zs
        t = np.clip(z / np.float32(theme.elev_top), 0, 1)[..., None]
        lo = np.asarray(theme.land_low, np.float32)
        hi = np.asarray(theme.land_high, np.float32)
        col = lo * (1 - t) + hi * t
        np.multiply(col, (np.float32(theme.shade_lo)
                          + np.float32(theme.shade_hi) * np.clip(shade, 0, 1)
                          ).astype(np.float32)[..., None], out=col)
        out = np.broadcast_to(np.asarray(theme.paper, np.float32), col.shape).copy()
        if theme.shadow > 0:
            sh = gaussian_filter(nd_shift(m.astype(np.float32), (10 * f.ss, 8 * f.ss), order=0),
                                 6 * f.ss)
            out *= (1 - theme.shadow * sh)[..., None]
        img = (np.clip(np.where(m[..., None], col, out), 0, 1) * 255).astype(np.uint8)
        np.save(cached, img)

    im = Image.fromarray(img)
    d = ImageDraw.Draw(im)
    net = tuple(int(c * 255) for c in theme.network_col)
    for a, b in zip(prepared.seg_a, prepared.seg_b):
        d.line([(a[0], a[1]), (b[0], b[1])], fill=net, width=1)
    if theme.post_base is not None:
        im = theme.post_base(im)
    return im


def _ribbons(prepared, theme: Theme, day: int, base, h_k: float, h_max: float):
    from PIL import Image, ImageDraw

    f = prepared.frame
    q = np.maximum(prepared.q[:, day], 0.0)
    height = np.minimum(h_k * np.sqrt(q), h_max) * f.ss
    cols = (theme.flow_colour(prepared.colour_ratio(day)) * 255).astype(np.uint8)

    im = base.copy()
    d = ImageDraw.Draw(im)
    own = prepared.seg_owner
    hh = height[own]
    draw = hh >= MIN_RIBBON_PX * f.ss
    for a, b, h, o in zip(prepared.seg_a[draw], prepared.seg_b[draw], hh[draw], own[draw]):
        c = cols[o]
        side = (int(c[0] * 0.78), int(c[1] * 0.78), int(c[2] * 0.78))
        top = (min(255, int(c[0] * 1.12 + 10)), min(255, int(c[1] * 1.12 + 10)),
               min(255, int(c[2] * 1.12 + 10)))
        d.polygon([(a[0], a[1]), (b[0], b[1]), (b[0], b[1] - h), (a[0], a[1] - h)], fill=side)
        d.line([(a[0], a[1] - h), (b[0], b[1] - h)], fill=top, width=f.ss)
    if theme.post_ribbons is not None:
        im = theme.post_ribbons(im)
    return im.resize((f.w, f.h), Image.LANCZOS)


def fit_size(theme: Theme, text: str, size: int, box_w: float, kind: str = "sans",
             floor: int = 7) -> int:
    """The largest size at or below `size` whose text fits `box_w`.

    Panel strings change with the area, the reference statistic and the theme, so any
    fixed size eventually overflows for somebody. Shrinking to fit is one line and makes
    the whole class of bug go away.
    """
    size = int(size)
    while size > floor and theme.font(size, kind).getlength(text) > box_w:
        size -= 1
    return size


def _rgba(c, alpha=255):
    return (int(c[0] * 255), int(c[1] * 255), int(c[2] * 255), alpha)


def _draw_panel(o, prepared, theme, lay, resolved, day):
    """Title, legend, date, headline number, the year curve and the credits."""
    ink = _rgba(theme.ink)
    muted = _rgba(theme.ink, 170)
    accent = _rgba(theme.accent)
    paper_soft = _rgba(theme.paper, 200)

    b = lay.region("title")
    o.text((b.x, b.y), resolved.title,
           font=theme.font(fit_size(theme, resolved.title, lay.type_size("title"), b.w, "serif"),
                           "serif"), fill=ink)
    o.text((b.x + 4, b.y + lay.type_size("title") * 1.22), " ".join(resolved.subtitle),
           font=theme.font(lay.type_size("subtitle")), fill=muted)
    caption = resolved.caption_for(prepared.dates[day])
    if caption:
        o.text((b.x + 4, b.y + lay.type_size("title") * 1.95), caption,
               font=theme.font(int(lay.type_size("title") * 0.37), "serif"), fill=accent)

    b = lay.region("legend")
    cap_px = lay.type_size("caption")
    head, legend_sub = legend_text(prepared)
    # A soft backing, because on an arbitrary area there is no guarantee of clear sky
    # behind the legend the way there is over the Atlantic on the South Africa map.
    o.rounded_rectangle([b.x - 10, b.y - cap_px * 2.1, b.x + b.w + 6,
                         b.y + 0.052 * lay.h], 8, fill=_rgba(theme.paper, 170))
    o.text((b.x, b.y - cap_px * 1.7), head,
           font=theme.font(fit_size(theme, head, cap_px, b.w)), fill=ink)
    stops = np.asarray(theme.flow_stops, float)
    lw = int(b.w)
    vals = np.linspace(stops[0], stops[-1], max(lw, 2))
    cols = (theme.flow_colour(vals) * 255).astype(int)
    bar_h = max(int(0.010 * lay.h), 6)
    for j in range(lw):
        o.line([(b.x + j, b.y), (b.x + j, b.y + bar_h)], fill=tuple(cols[j]) + (255,))
    for v, text in ((-1, "/10"), (0, "usual"), (1, "x10")):
        x = b.x + (v - stops[0]) / (stops[-1] - stops[0]) * lw
        o.line([(x, b.y + bar_h), (x, b.y + bar_h + 5)], fill=_rgba(theme.ink, 200))
        o.text((x, b.y + bar_h + 8), text, font=theme.font(lay.type_size("label")),
               fill=_rgba(theme.ink, 230), anchor="ma")
    o.text((b.x, b.y + bar_h + lay.type_size("label") * 2.3), legend_sub,
           font=theme.font(fit_size(theme, legend_sub, lay.type_size("label"), b.w)),
           fill=muted)

    b = lay.region("date")
    o.text((b.x, b.y), format_date(prepared.dates[day]),
           font=theme.font(lay.type_size("date"), "serif"), fill=ink)

    b = lay.region("metric")
    spaced = " ".join(resolved.metric_label)
    o.text((b.x + 2, b.y), spaced,
           font=theme.font(fit_size(theme, spaced, lay.type_size("label"), b.w)), fill=muted)
    value = float(resolved.series[day])
    vf = theme.font(lay.type_size("metric"), "cond")
    o.text((b.x, b.y + lay.type_size("label") * 1.9), f"{value:,.0f}", fill=accent, font=vf)
    o.text((b.x + 12 + o.textlength(f"{value:,.0f}", font=vf),
            b.y + lay.type_size("label") * 1.9 + lay.type_size("metric") * 0.55),
           "m3/s", font=theme.font(lay.type_size("label")), fill=ink)

    if resolved.curve and len(resolved.series) > 2:
        b = lay.region("curve")
        tv = np.log10(np.maximum(resolved.series, 1e-3))
        lo, hi = float(tv.min()), float(tv.max())
        rng = max(hi - lo, 1e-6)
        n = len(tv)
        pts = [(b.x + j / (n - 1) * b.w, b.y + b.h - (tv[j] - lo) / rng * b.h) for j in range(n)]
        o.line(pts, fill=_rgba(theme.ink, 120), width=1)
        o.line(pts[: day + 1], fill=accent, width=2)
        px, py = pts[min(day, n - 1)]
        o.ellipse([px - 4, py - 4, px + 4, py + 4], fill=accent, outline=paper_soft)
        sm = theme.font(lay.type_size("small"))
        o.text((b.x, b.y - lay.type_size("small") * 1.8),
               "all outlets combined (log scale)" if resolved.metric_kind == "outlets"
               else "this reach, all year (log scale)", font=sm, fill=muted)
        for frac, text in ((0.0, prepared.dates[0][:7]),
                           (0.5, prepared.dates[n // 2][:7]),
                           (1.0, prepared.dates[-1][:7])):
            o.text((b.x + frac * b.w, b.y + b.h + 4), text, font=sm, fill=muted, anchor="ma")

    b = lay.region("footer")
    o.text((b.x, b.y), resolved.footer,
           font=theme.font(fit_size(theme, resolved.footer, lay.type_size("small"), b.w)),
           fill=muted)
    if resolved.credit:
        b = lay.region("credit")
        o.text((b.x + b.w, b.y), resolved.credit, font=theme.font(lay.type_size("small")),
               fill=ink, anchor="ra")


def _draw_labels(o, prepared, theme, lay, resolved_labels):
    f = prepared.frame
    fwd = f.transformer()
    halo = _rgba(theme.paper, 190)

    def px(lon, lat):
        x, y = fwd.transform(lon, lat)
        a, b = f.to_px(x, y, ss=1)
        return float(a), float(b)

    for lb in resolved_labels.cities:
        x, y = px(lb.lon, lb.lat)
        r = max(lay.type_size("label") * 0.22, 2.0)
        o.ellipse([x - r, y - r, x + r, y + r], fill=_rgba(theme.ink, 230))
        o.text((x + r + 3, y + 1), lb.name, font=theme.font(lay.type_size("label")),
               fill=_rgba(theme.ink, 235), anchor="lm", stroke_width=2, stroke_fill=halo)
    for lb in resolved_labels.rivers:
        x, y = px(lb.lon, lb.lat)
        o.text((x, y), lb.name, font=theme.font(lay.type_size("label"), "serif"),
               fill=_rgba(theme.accent, 225), anchor="mm", stroke_width=2, stroke_fill=halo)


def _draw_events(o, prepared, theme, lay, events, date):
    f = prepared.frame
    fwd = f.transformer()
    for ev in events:
        if not ev.active(date):
            continue
        x0, y0 = fwd.transform(*ev.at)
        x, y = f.to_px(x0, y0, ss=1)
        x, y = float(x), float(y)
        size = lay.type_size("caption")
        tx, ty = x - 0.23 * lay.w, y + 0.09 * lay.h
        tw = o.textlength(ev.text, font=theme.font(size)) + 16
        o.line([(x - 2, y + 6), (tx + tw * 0.6, ty - 12)], fill=_rgba(theme.ink, 220), width=1)
        o.rounded_rectangle([tx - 8, ty - size, tx + tw, ty + size], 6,
                            fill=_rgba(theme.paper, 232))
        o.text((tx, ty), ev.text, font=theme.font(size), fill=_rgba(theme.ink), anchor="lm")


def still(prepared, date, out=None, theme: Theme | None = None, labels=None, events=None,
          panel=None, zoom: int | None = None, h_k: float | None = None,
          h_max: float | None = None, progress=None):
    """One frame, drawn and optionally saved. Judge the look here before animating."""
    from PIL import Image, ImageDraw

    from .builders import labels as make_labels, panel as make_panel

    theme = theme or make_theme("paper")
    day = prepared.day_index(date)
    f = prepared.frame
    lay = Layout(f)
    hk, hm = f.ribbon_scale(prepared.q, h_k=h_k, h_max=h_max)

    base = base_map(prepared, theme, zoom=zoom, progress=progress)
    im = _ribbons(prepared, theme, day, base, hk, hm).convert("RGBA")

    area = getattr(f, "area", None)
    resolved_labels = (labels or make_labels()).resolve(area) if area is not None else Labels([], [])
    resolved_panel = (panel or make_panel()).resolve(prepared)
    bound = [e.bind(prepared) for e in (events or [])]

    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    o = ImageDraw.Draw(ov)
    _draw_labels(o, prepared, theme, lay, resolved_labels)
    _draw_events(o, prepared, theme, lay, bound, prepared.dates[day])
    _draw_panel(o, prepared, theme, lay, resolved_panel, day)
    frame_img = Image.alpha_composite(im, ov).convert("RGB")
    if theme.post_frame is not None:
        frame_img = theme.post_frame(frame_img)
    if out is not None:
        p = pathlib.Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        frame_img.save(p)
    return frame_img


# ---------------------------------------------------------------- animation

FPS, PER_DAY, INTRO, OUTRO, CRF = 30, 2, 1.0, 2.5, 21


def n_frames(n_days: int, fps: int = FPS, per_day: int = PER_DAY,
             intro: float = INTRO, outro: float = OUTRO) -> int:
    """How many frames a film of this many days comes to."""
    return int(intro * fps) + int(n_days) * int(per_day) + int(outro * fps)


def day_at(i: int, n_days: int, fps: int, per_day: int, intro: float) -> float:
    """The (fractional) day a frame index lands on, held at each end for intro and outro."""
    return float(np.clip((i - intro * fps) / per_day, 0, n_days - 1))


def flows_at(prepared, t: float) -> np.ndarray:
    """Discharge interpolated between two days, so the ribbons move rather than jump."""
    n = prepared.q.shape[1]
    k = int(min(max(t, 0.0), n - 2)) if n > 1 else 0
    f = float(t) - k
    if n == 1:
        return prepared.q[:, 0]
    return prepared.q[:, k] * (1.0 - f) + prepared.q[:, k + 1] * f


def _frame_image(prepared, theme, day_f, base, h_k, h_max, lay, resolved_labels,
                 resolved_panel, bound_events):
    """One composed frame at a fractional day."""
    from PIL import Image, ImageDraw

    f = prepared.frame
    day = day_shown(day_f)
    q = np.maximum(flows_at(prepared, day_f), 0.0)

    height = np.minimum(h_k * np.sqrt(q), h_max) * f.ss
    num = np.maximum(q + prepared.eps, 1e-3)
    den = np.maximum(prepared.ref + prepared.eps, 1e-3)
    cols = (theme.flow_colour(np.log10(num / den)) * 255).astype(np.uint8)

    im = base.copy()
    d = ImageDraw.Draw(im)
    own = prepared.seg_owner
    hh = height[own]
    draw = hh >= MIN_RIBBON_PX * f.ss
    for a, b, h, o in zip(prepared.seg_a[draw], prepared.seg_b[draw], hh[draw], own[draw]):
        c = cols[o]
        side = (int(c[0] * 0.78), int(c[1] * 0.78), int(c[2] * 0.78))
        top = (min(255, int(c[0] * 1.12 + 10)), min(255, int(c[1] * 1.12 + 10)),
               min(255, int(c[2] * 1.12 + 10)))
        d.polygon([(a[0], a[1]), (b[0], b[1]), (b[0], b[1] - h), (a[0], a[1] - h)], fill=side)
        d.line([(a[0], a[1] - h), (b[0], b[1] - h)], fill=top, width=f.ss)
    if theme.post_ribbons is not None:
        im = theme.post_ribbons(im)
    im = im.resize((f.w, f.h), Image.LANCZOS).convert("RGBA")

    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    o = ImageDraw.Draw(ov)
    _draw_labels(o, prepared, theme, lay, resolved_labels)
    _draw_events(o, prepared, theme, lay, bound_events, prepared.dates[day])
    _draw_panel(o, prepared, theme, lay, resolved_panel, day)
    out = Image.alpha_composite(im, ov).convert("RGB")
    return theme.post_frame(out) if theme.post_frame is not None else out


def _ffmpeg() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def animate(prepared, out, fps: int = FPS, per_day: int = PER_DAY, intro: float = INTRO,
            outro: float = OUTRO, crf: int = CRF, theme: Theme | None = None, labels=None,
            events=None, panel=None, zoom: int | None = None, h_k: float | None = None,
            h_max: float | None = None, progress=None, keep_frames: bool = False,
            deadline: float | None = None):
    """Draw every frame and encode the film.

    Frames go to a cache keyed by the data and the options, and existing ones are reused,
    so an interrupted render picks up where it stopped instead of starting again.

    `deadline` (seconds) stops after that long and raises TimeoutError, keeping the frames
    drawn so far. That is for running a long film in bounded slices; call again to carry on.
    """
    import time as _time
    started = _time.monotonic()
    import shutil
    import subprocess

    from .builders import labels as make_labels, panel as make_panel

    f = prepared.frame
    if f.w % 2 or f.h % 2:
        raise ValueError(
            f"H.264 needs even dimensions; this frame is {f.w}x{f.h}. "
            "Choose an even size= when building the frame.")
    n_days = prepared.q.shape[1]
    if n_days < 2:
        raise ValueError(f"an animation needs at least 2 days of data, this has {n_days}")

    theme = theme or make_theme("paper")
    lay = Layout(f)
    hk, hm = f.ribbon_scale(prepared.q, h_k=h_k, h_max=h_max)
    base = base_map(prepared, theme, zoom=zoom, progress=progress)

    area = getattr(f, "area", None)
    res_labels = (labels or make_labels()).resolve(area) if area is not None else Labels([], [])
    res_panel = (panel or make_panel()).resolve(prepared)
    bound = [e.bind(prepared) for e in (events or [])]

    total = n_frames(n_days, fps, per_day, intro, outro)
    key = hashlib.sha1(
        f"{_base_key(prepared, theme, zoom)}|{fps}|{per_day}|{intro}|{outro}|{n_days}|"
        f"{hk:.6f}|{hm:.3f}|{prepared.dates[0]}|{prepared.dates[-1]}|"
        f"{content_key(prepared, theme, res_labels, res_panel, bound)}".encode()
    ).hexdigest()[:16]
    frames = cache.subdir("frames") / key
    frames.mkdir(parents=True, exist_ok=True)

    with sources.report(f"rendering {total} frames", total=total, progress=progress) as r:
        last, last_day = None, None
        for i in range(total):
            p = frames / f"f_{i:05d}.png"
            day = day_at(i, n_days, fps, per_day, intro)
            if not p.exists():
                # write then rename: a long render interrupted part-way must not leave a
                # truncated PNG that the resume counts as finished
                tmp = p.with_suffix(".png.part")
                if day == last_day:         # held for the intro or the outro
                    shutil.copyfile(last, tmp)
                else:
                    _frame_image(prepared, theme, day, base, hk, hm, lay, res_labels,
                                 res_panel, bound).save(tmp, "PNG")
                tmp.replace(p)
            last, last_day = p, day
            r.update()
            if deadline is not None and _time.monotonic() - started > deadline:
                done = sum(1 for _ in frames.glob("f_*.png"))
                raise TimeoutError(
                    f"stopped after {deadline:g}s with {done}/{total} frames drawn; "
                    "call animate again with the same arguments to continue")

    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([_ffmpeg(), "-y", "-loglevel", "error", "-framerate", str(fps),
                    "-i", str(frames / "f_%05d.png"), "-vf", "format=yuv420p",
                    "-c:v", "libx264", "-crf", str(crf), "-movflags", "+faststart",
                    str(out)], check=True)
    if not keep_frames:
        for p in frames.glob("f_*.png"):
            p.unlink()
        frames.rmdir()
    return out
