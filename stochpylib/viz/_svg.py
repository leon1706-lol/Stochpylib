"""Zero-dependency scene graph -> SVG renderer.

Deterministic (same ``Figure`` -> byte-identical SVG), and every element stays inside its
axes' clip rectangle. This is the only rendering path with no optional dependency; the
matplotlib backend (``_mpl.py``) is a separate, optional translation of the same scene.
Text is laid out with embedded Helvetica glyph widths (the AFM table), so tick labels, legends and
titles are measured rather than guessed.
"""

import math
from xml.sax.saxutils import escape

import numpy as np

from stochpylib.viz._colors import colormap
from stochpylib.viz._figure import (
    _CUBE, Arrow, Band, Bars, Circle, Heatmap, Line, RefLine, Scatter, Scatter3D, Segments, Step,
    Stem, Surface3D, Text, _bounds_3d, normalize_3d, view_basis,
)
from stochpylib.viz._ticks import fmt, log_ticks, nice_ticks

__all__ = []

_MARGIN_L = 60
_MARGIN_B = 45
_MARGIN_T = 30
_MARGIN_R = 20
_TITLE_BAND = 34
_COLORBAR_W = 60

# Helvetica advance widths (Adobe AFM, 1/1000 em) for ASCII 32..126; anything else counts as 556
_GLYPH_W = (
    278, 278, 355, 556, 556, 889, 667, 222, 333, 333, 389, 584, 278, 333, 278, 278, 556, 556, 556,
    556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556, 1015, 667, 667, 722, 722, 667,
    611, 778, 722, 278, 500, 667, 556, 833, 722, 778, 667, 778, 722, 667, 611, 722, 667, 944, 667,
    667, 611, 278, 278, 278, 469, 556, 222, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500,
    222, 833, 556, 556, 556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584,
)


def _text_width(s, size):
    """Width in pixels of ``s`` set in Helvetica at ``size`` px."""
    return sum(_GLYPH_W[ord(ch) - 32] if 32 <= ord(ch) <= 126 else 556 for ch in str(s)) * size / 1000.0


def _fit_text(text, max_w, size, min_size=8.0):
    """Lines ``[(text, size)]`` that fit ``max_w``: shrink the font down to ``min_size``, then wrap at
    spaces (a single over-long word is cut with an ellipsis)."""
    text = str(text)
    w = _text_width(text, size)
    if w <= max_w:
        return [(text, size)]
    shrunk = max(min_size, size * max_w / w)
    if _text_width(text, shrunk) <= max_w:
        return [(text, math.floor(shrunk * 100.0) / 100.0)]
    lines, cur = [], ""
    for word in text.split():
        trial = f"{cur} {word}".strip()
        if cur and _text_width(trial, min_size) > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    lines.append(cur)
    out = []
    for ln in lines[:2]:
        if _text_width(ln, min_size) > max_w:
            while len(ln) > 1 and _text_width(ln + "…", min_size) > max_w:
                ln = ln[:-1]
            ln += "…"
        out.append((ln, min_size))
    return out


class _Scale:
    """Data <-> pixel affine map for one axis (linear or log10)."""

    def __init__(self, lo, hi, px_lo, px_hi, log=False):
        self.log = bool(log)
        if self.log:
            lo = max(lo, 1e-300)
            hi = max(hi, lo * 10)
            self.lo, self.hi = math.log10(lo), math.log10(hi)
        else:
            self.lo, self.hi = lo, hi
        self.px_lo, self.px_hi = px_lo, px_hi
        span = (self.hi - self.lo) or 1.0
        self._scale = (px_hi - px_lo) / span

    def __call__(self, v):
        v = math.log10(max(v, 1e-300)) if self.log else v
        return self.px_lo + (v - self.lo) * self._scale


def _pt(sx, sy, x, y):
    return sx(x), sy(y)


def _poly_points(xs, ys, sx, sy):
    return " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in zip(xs, ys))


def _split_finite_runs(x, y):
    """Split (x, y) into contiguous runs with no NaN/inf, for lines that shouldn't
    connect across missing data."""
    finite = np.isfinite(x) & np.isfinite(y)
    runs = []
    start = None
    for i, ok in enumerate(finite):
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            runs.append((start, i))
            start = None
    if start is not None:
        runs.append((start, len(finite)))
    return runs


def _step_path(x, y, where):
    """Expand (x, y) into a piecewise-constant polyline's vertex list."""
    xs, ys = [x[0]], [y[0]]
    if where == "post":
        for i in range(1, len(x)):
            xs.append(x[i])
            ys.append(y[i - 1])
            xs.append(x[i])
            ys.append(y[i])
    else:
        for i in range(1, len(x)):
            xs.append(x[i - 1])
            ys.append(y[i])
            xs.append(x[i])
            ys.append(y[i])
    return xs, ys


def _cell_rect(fig, row, col):
    plot_w = (fig.width - _MARGIN_L - _MARGIN_R) / fig.ncols
    plot_h = (fig.height - _TITLE_BAND - _MARGIN_T - _MARGIN_B) / fig.nrows
    x0 = _MARGIN_L + col * plot_w
    y0 = _TITLE_BAND + row * plot_h
    return x0, y0, x0 + plot_w - (_MARGIN_L + _MARGIN_R) * 0.0, y0 + plot_h


def _axis_ticks(axes):
    """``(xlim, ylim, x_pos, x_labels, y_pos, y_labels)`` for a 2-D axes."""
    xlim, ylim = axes.data_limits()
    if axes.xticklabels is not None:
        xt_pos, xt_lab = axes.xticklabels
    else:
        xt_pos = (log_ticks(*xlim) if axes.xscale == "log" else nice_ticks(*xlim))
        xt_pos = [t for t in xt_pos if xlim[0] - 1e-9 <= t <= xlim[1] + 1e-9]
        xt_lab = [fmt(t) for t in xt_pos]
    if axes.yticklabels is not None:
        yt_pos, yt_lab = axes.yticklabels
    else:
        yt_pos = (log_ticks(*ylim) if axes.yscale == "log" else nice_ticks(*ylim))
        yt_pos = [t for t in yt_pos if ylim[0] - 1e-9 <= t <= ylim[1] + 1e-9]
        yt_lab = [fmt(t) for t in yt_pos]
    return xlim, ylim, xt_pos, xt_lab, yt_pos, yt_lab


def _left_margin(axes):
    """Left margin wide enough for the widest y tick label (never below the default)."""
    if axes.projection == "3d":
        return _MARGIN_L
    _, _, _, _, _, yt_lab = _axis_ticks(axes)
    w = max((_text_width(lab, 10) for lab in yt_lab), default=0.0)
    return max(_MARGIN_L, 8 + w + 14)


def render_svg(fig):
    parts = []
    parts.append(
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{fig.width}" height="{fig.height}" '
        f'viewBox="0 0 {fig.width} {fig.height}" font-family="sans-serif">'
    )
    parts.append(f'<rect x="0" y="0" width="{fig.width}" height="{fig.height}" fill="#FFFFFF"/>')
    if fig.title:
        (line, size), = _fit_text(fig.title, fig.width - 20, 15, min_size=10)[:1]
        parts.append(
            f'<text x="{fig.width / 2:.2f}" y="22" font-size="{size:g}" font-weight="bold" '
            f'text-anchor="middle">{escape(str(line))}</text>'
        )

    plot_w = (fig.width - _MARGIN_L - _MARGIN_R) / fig.ncols
    plot_h = (fig.height - _TITLE_BAND - _MARGIN_T - _MARGIN_B) / fig.nrows

    for i, axes in enumerate(fig.axes):
        row, col = divmod(i, fig.ncols)
        rx0 = col * plot_w + _left_margin(axes)
        ry0 = _TITLE_BAND + row * plot_h + _MARGIN_T
        rx1 = (col + 1) * plot_w - _MARGIN_R
        ry1 = _TITLE_BAND + (row + 1) * plot_h - _MARGIN_B
        has_cbar = axes.colorbar is not None
        if has_cbar:
            rx1 -= _COLORBAR_W
        parts.append(_render_axes(axes, rx0, ry0, rx1, ry1, clip_id=f"clip{i}"))

    parts.append("</svg>")
    return "".join(parts)


def _title_svg(axes, x0, x1, y0):
    out = []
    if axes.title:
        lines = _fit_text(axes.title, x1 - x0, 12)
        for k, (line, size) in enumerate(lines):
            y = y0 - 8 - (len(lines) - 1 - k) * (size + 2)
            out.append(f'<text x="{(x0 + x1) / 2:.2f}" y="{y:.2f}" font-size="{size:g}" '
                       f'text-anchor="middle">{escape(str(line))}</text>')
    return out


def _legend_svg(axes, x1, y0):
    out = []
    labelled = [a for a in axes.artists if getattr(a, "label", None)]
    if axes.legend and labelled:
        lx, ly = x1 - 8, y0 + 8
        box_h = 14 * len(labelled) + 6
        box_w = max(60.0, 24 + max(_text_width(a.label, 9) for a in labelled) + 8)
        out.append(f'<rect x="{lx - box_w:.2f}" y="{ly:.2f}" width="{box_w:.2f}" '
                   f'height="{box_h:.2f}" fill="#FFFFFF" stroke="#CCCCCC" opacity="0.9"/>')
        for k, a in enumerate(labelled):
            yy = ly + 12 + 14 * k
            out.append(f'<line x1="{lx - box_w + 6:.2f}" y1="{yy - 3:.2f}" '
                       f'x2="{lx - box_w + 20:.2f}" y2="{yy - 3:.2f}" '
                       f'stroke="{a.color}" stroke-width="2"/>')
            out.append(f'<text x="{lx - box_w + 24:.2f}" y="{yy:.2f}" font-size="9">'
                       f'{escape(str(a.label))}</text>')
    return out


def _colorbar_svg(axes, x1, y0, y1, clip_id):
    out = []
    if axes.colorbar is not None:
        cb = axes.colorbar
        cx0, cx1 = x1 + 15, x1 + 30
        cmap = colormap(cb.get("cmap", "viridis"))
        stops = "".join(
            f'<stop offset="{(1 - t) * 100:.1f}%" stop-color="{cmap(t)}"/>'
            for t in np.linspace(0, 1, 9)
        )
        out.append(f'<defs><linearGradient id="{clip_id}cbar" x1="0" y1="0" x2="0" y2="1">'
                   f'{stops}</linearGradient></defs>')
        out.append(f'<rect x="{cx0:.2f}" y="{y0:.2f}" width="{cx1 - cx0:.2f}" '
                   f'height="{y1 - y0:.2f}" fill="url(#{clip_id}cbar)" '
                   f'stroke="#333333" stroke-width="0.5"/>')
        vmin, vmax = cb["vmin"], cb["vmax"]
        for t in np.linspace(0, 1, 5):
            yy = y1 - t * (y1 - y0)
            out.append(f'<text x="{cx1 + 4:.2f}" y="{yy + 3:.2f}" font-size="9">'
                       f'{fmt(vmin + t * (vmax - vmin))}</text>')
    return out


def _render_axes(axes, x0, y0, x1, y1, clip_id):
    if axes.projection == "3d":
        return _render_axes_3d(axes, x0, y0, x1, y1, clip_id)
    xlim, ylim, xt_pos, xt_lab, yt_pos, yt_lab = _axis_ticks(axes)
    sx = _Scale(xlim[0], xlim[1], x0, x1, log=(axes.xscale == "log"))
    sy = _Scale(ylim[0], ylim[1], y1, y0, log=(axes.yscale == "log"))

    out = [f'<clipPath id="{clip_id}"><rect x="{x0:.2f}" y="{y0:.2f}" '
           f'width="{x1 - x0:.2f}" height="{y1 - y0:.2f}"/></clipPath>']

    out.append(f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{x1 - x0:.2f}" '
               f'height="{y1 - y0:.2f}" fill="none" stroke="#333333" stroke-width="1"/>')

    last_right = -math.inf
    for t, lab in zip(xt_pos, xt_lab):
        px = sx(t)
        half = _text_width(lab, 10) / 2.0
        if axes.grid:
            out.append(f'<line x1="{px:.2f}" y1="{y0:.2f}" x2="{px:.2f}" y2="{y1:.2f}" '
                       f'stroke="#E0E0E0" stroke-width="1"/>')
        out.append(f'<line x1="{px:.2f}" y1="{y1:.2f}" x2="{px:.2f}" y2="{y1 + 5:.2f}" '
                   f'stroke="#333333"/>')
        if px - half >= last_right + 4:
            out.append(f'<text x="{px:.2f}" y="{y1 + 18:.2f}" font-size="10" '
                       f'text-anchor="middle">{escape(str(lab))}</text>')
            last_right = px + half
    widest = 0.0
    for t, lab in zip(yt_pos, yt_lab):
        pyv = sy(t)
        widest = max(widest, _text_width(lab, 10))
        if axes.grid:
            out.append(f'<line x1="{x0:.2f}" y1="{pyv:.2f}" x2="{x1:.2f}" y2="{pyv:.2f}" '
                       f'stroke="#E0E0E0" stroke-width="1"/>')
        out.append(f'<line x1="{x0 - 5:.2f}" y1="{pyv:.2f}" x2="{x0:.2f}" y2="{pyv:.2f}" '
                   f'stroke="#333333"/>')
        out.append(f'<text x="{x0 - 8:.2f}" y="{pyv + 3:.2f}" font-size="10" '
                   f'text-anchor="end">{escape(str(lab))}</text>')

    out.extend(_title_svg(axes, x0, x1, y0))
    if axes.xlabel:
        out.append(f'<text x="{(x0 + x1) / 2:.2f}" y="{y1 + 36:.2f}" font-size="11" '
                   f'text-anchor="middle">{escape(str(axes.xlabel))}</text>')
    if axes.ylabel:
        cy = (y0 + y1) / 2
        lx = x0 - max(42.0, 8 + widest + 12)
        out.append(f'<text x="{lx:.2f}" y="{cy:.2f}" font-size="11" '
                   f'text-anchor="middle" transform="rotate(-90 {lx:.2f} {cy:.2f})">'
                   f'{escape(str(axes.ylabel))}</text>')

    out.append(f'<g clip-path="url(#{clip_id})">')
    for artist in axes.artists:
        out.append(_render_artist(artist, sx, sy))
    out.append("</g>")

    out.extend(_legend_svg(axes, x1, y0))
    out.extend(_colorbar_svg(axes, x1, y0, y1, clip_id))
    return "".join(out)


def _tooltip_title(text):
    return f"<title>{escape(str(text))}</title>"


def _tip(a, i, auto):
    """Tooltip text for point ``i`` of ``a`` (``None`` when tooltips are off)."""
    tip = a.tooltip
    if tip is None or tip is False:
        return None
    if tip is True:
        return auto
    return str(tip[i]) if i < len(tip) else auto


def _hit_targets(a, x, y, sx, sy, radius=5.0):
    """Transparent circles carrying the tooltips of a line / step's vertices."""
    out = []
    for i, (xv, yv) in enumerate(zip(x, y)):
        if not (math.isfinite(xv) and math.isfinite(yv)):
            continue
        text = _tip(a, i, f"({xv:.4g}, {yv:.4g})")
        if text is not None:
            out.append(f'<circle cx="{sx(xv):.2f}" cy="{sy(yv):.2f}" r="{radius}" fill="#000000" '
                       f'fill-opacity="0">{_tooltip_title(text)}</circle>')
    return "".join(out)


def _render_artist(a, sx, sy):
    if isinstance(a, (Line, Step)):
        x, y = a.x, a.y
        raw_x, raw_y = a.x, a.y
        if isinstance(a, Step):
            x, y = _step_path(x, y, a.where)
            x, y = np.asarray(x), np.asarray(y)
        segs = []
        for s, e in _split_finite_runs(x, y):
            if e - s < 2:
                continue
            pts = _poly_points(x[s:e], y[s:e], sx, sy)
            dash = ' stroke-dasharray="6,4"' if getattr(a, "dash", None) else ""
            segs.append(f'<polyline points="{pts}" fill="none" stroke="{a.color}" '
                        f'stroke-width="{a.width}" opacity="{a.alpha}"{dash}/>')
        if a.tooltip is not None and a.tooltip is not False:
            segs.append(_hit_targets(a, raw_x, raw_y, sx, sy))
        return "".join(segs)
    if isinstance(a, Scatter):
        out = []
        for i, (x, y) in enumerate(zip(a.x, a.y)):
            if not (math.isfinite(x) and math.isfinite(y)):
                continue
            px, py = sx(x), sy(y)
            text = _tip(a, i, f"({x:.4g}, {y:.4g})")
            if text is None:
                out.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="{a.size:.2f}" '
                           f'fill="{a.color}" opacity="{a.alpha}"/>')
            else:
                out.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="{a.size:.2f}" '
                           f'fill="{a.color}" opacity="{a.alpha}">{_tooltip_title(text)}</circle>')
        return "".join(out)
    if isinstance(a, Bars):
        out = []
        widths = np.broadcast_to(np.atleast_1d(a.width), a.x.shape)
        for i, (xv, hv, wv) in enumerate(zip(a.x, a.height, widths)):
            if a.orient == "v":
                px0, px1 = sx(xv - wv / 2), sx(xv + wv / 2)
                py0, py1 = sy(a.bottom), sy(hv)
                rx, ry = min(px0, px1), min(py0, py1)
                rw, rh = abs(px1 - px0), abs(py1 - py0)
            else:
                py0, py1 = sy(xv - wv / 2), sy(xv + wv / 2)
                px0, px1 = sx(a.bottom), sx(hv)
                rx, ry = min(px0, px1), min(py0, py1)
                rw, rh = abs(px1 - px0), abs(py1 - py0)
            text = _tip(a, i, f"{xv:.4g}: {hv:.4g}")
            tail = "/>" if text is None else f">{_tooltip_title(text)}</rect>"
            out.append(f'<rect x="{rx:.2f}" y="{ry:.2f}" width="{rw:.2f}" height="{rh:.2f}" '
                       f'fill="{a.color}" opacity="{a.alpha}"{tail}')
        return "".join(out)
    if isinstance(a, Band):
        pts_top = [(x, u) for x, u in zip(a.x, a.upper) if math.isfinite(u)]
        pts_bot = [(x, lo) for x, lo in zip(a.x, a.lower) if math.isfinite(lo)][::-1]
        pts = pts_top + pts_bot
        if len(pts) < 3:
            return ""
        d = " ".join(f"{sx(x):.2f},{sy(y):.2f}" for x, y in pts)
        return f'<polygon points="{d}" fill="{a.color}" opacity="{a.alpha}" stroke="none"/>'
    if isinstance(a, Stem):
        out = []
        yb = sy(a.baseline)
        for xv, yv in zip(a.x, a.y):
            if not math.isfinite(yv):
                continue
            px, py = sx(xv), sy(yv)
            out.append(f'<line x1="{px:.2f}" y1="{yb:.2f}" x2="{px:.2f}" y2="{py:.2f}" '
                       f'stroke="{a.color}" stroke-width="1.5" opacity="{a.alpha}"/>')
            out.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3" fill="{a.color}" '
                       f'opacity="{a.alpha}"/>')
        return "".join(out)
    if isinstance(a, RefLine):
        dash = ' stroke-dasharray="6,4"' if a.dash else ""
        if a.orient == "h":
            py = sy(a.value)
            return (f'<line x1="{sx.px_lo:.2f}" y1="{py:.2f}" x2="{sx.px_hi:.2f}" y2="{py:.2f}" '
                    f'stroke="{a.color}" stroke-width="1" opacity="{a.alpha}"{dash}/>')
        px = sx(a.value)
        return (f'<line x1="{px:.2f}" y1="{sy.px_lo:.2f}" x2="{px:.2f}" y2="{sy.px_hi:.2f}" '
                f'stroke="{a.color}" stroke-width="1" opacity="{a.alpha}"{dash}/>')
    if isinstance(a, Segments):
        out = []
        for (x0, y0), (x1, y1) in a.segs:
            out.append(f'<line x1="{sx(x0):.2f}" y1="{sy(y0):.2f}" x2="{sx(x1):.2f}" '
                       f'y2="{sy(y1):.2f}" stroke="{a.color}" stroke-width="{a.width}" '
                       f'opacity="{a.alpha}"/>')
        return "".join(out)
    if isinstance(a, Heatmap):
        cmap = colormap(a.cmap)
        vmin = a.vmin if a.vmin is not None else float(np.nanmin(a.Z))
        vmax = a.vmax if a.vmax is not None else float(np.nanmax(a.Z))
        span = (vmax - vmin) or 1.0
        out = []
        ny, nx = a.Z.shape
        for r in range(ny):
            for c in range(nx):
                v = a.Z[r, c]
                if not math.isfinite(v):
                    continue
                t = (v - vmin) / span
                px0, px1 = sx(a.x_edges[c]), sx(a.x_edges[c + 1])
                py0, py1 = sy(a.y_edges[r]), sy(a.y_edges[r + 1])
                rx, ry = min(px0, px1), min(py0, py1)
                rw, rh = abs(px1 - px0), abs(py1 - py0)
                if a.tooltip is None or a.tooltip is False:
                    tail = "/>"
                else:
                    tip = a.tooltip
                    text = f"{v:.4g} [row {r}, col {c}]" if tip is True else str(np.asarray(tip)[r, c])
                    tail = f">{_tooltip_title(text)}</rect>"
                out.append(f'<rect x="{rx:.2f}" y="{ry:.2f}" width="{rw:.2f}" '
                           f'height="{rh:.2f}" fill="{cmap(np.clip(t, 0, 1))}"{tail}')
                if a.annotate:
                    cx, cy = rx + rw / 2, ry + rh / 2
                    out.append(f'<text x="{cx:.2f}" y="{cy + 3:.2f}" font-size="8" '
                               f'text-anchor="middle">{format(v, a.fmt)}</text>')
        return "".join(out)
    if isinstance(a, Text):
        px, py = sx(a.x), sy(a.y)
        return (f'<text x="{px:.2f}" y="{py:.2f}" font-size="{a.size}" '
                f'text-anchor="{a.anchor}" fill="{a.color or "#000000"}">'
                f'{escape(str(a.s))}</text>')
    if isinstance(a, Arrow):
        px0, py0 = sx(a.x0), sy(a.y0)
        px1, py1 = sx(a.x1), sy(a.y1)
        if a.curved:
            mx, my = (px0 + px1) / 2, (py0 + py1) / 2
            dx, dy = px1 - px0, py1 - py0
            nx_, ny_ = -dy, dx
            norm = math.hypot(nx_, ny_) or 1.0
            cx = mx + nx_ / norm * a.curved * math.hypot(dx, dy)
            cy = my + ny_ / norm * a.curved * math.hypot(dx, dy)
            path = f'M {px0:.2f} {py0:.2f} Q {cx:.2f} {cy:.2f} {px1:.2f} {py1:.2f}'
            tx, ty = px1 - cx, py1 - cy
        else:
            path = f'M {px0:.2f} {py0:.2f} L {px1:.2f} {py1:.2f}'
            tx, ty = px1 - px0, py1 - py0
        tnorm = math.hypot(tx, ty) or 1.0
        tx, ty = tx / tnorm, ty / tnorm
        # Manually drawn arrowhead triangle (no <marker>), so one color/opacity applies cleanly in
        # every renderer.
        hx, hy = -ty, tx
        size = 6.0
        p_tip = (px1, py1)
        p_a = (px1 - tx * size + hx * size * 0.5, py1 - ty * size + hy * size * 0.5)
        p_b = (px1 - tx * size - hx * size * 0.5, py1 - ty * size - hy * size * 0.5)
        head = (f'<polygon points="{p_tip[0]:.2f},{p_tip[1]:.2f} {p_a[0]:.2f},{p_a[1]:.2f} '
                f'{p_b[0]:.2f},{p_b[1]:.2f}" fill="{a.color}" opacity="{a.alpha}"/>')
        return (f'<path d="{path}" fill="none" stroke="{a.color}" stroke-width="{a.width}" '
                f'opacity="{a.alpha}"/>{head}')
    if isinstance(a, Circle):
        px, py = sx(a.x), sy(a.y)
        pr = abs(sx(a.x + a.r) - px)
        fill = a.color if a.fill else "none"
        return (f'<circle cx="{px:.2f}" cy="{py:.2f}" r="{pr:.2f}" fill="{fill}" '
                f'stroke="{a.color}" opacity="{a.alpha}"/>')
    return ""


def _render_axes_3d(axes, x0, y0, x1, y1, clip_id):
    """Orthographic 3-D scene: the unit-cube frame, then painter-sorted surface quads / points."""
    (ulo, uhi), (vlo, vhi) = axes.data_limits()
    scale = min((x1 - x0) / ((uhi - ulo) or 1.0), (y1 - y0) / ((vhi - vlo) or 1.0))
    cu, cv = 0.5 * (ulo + uhi), 0.5 * (vlo + vhi)
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)

    def to_px(u, v):
        return cx + (np.asarray(u) - cu) * scale, cy - (np.asarray(v) - cv) * scale

    out = [f'<clipPath id="{clip_id}"><rect x="{x0:.2f}" y="{y0:.2f}" '
           f'width="{x1 - x0:.2f}" height="{y1 - y0:.2f}"/></clipPath>',
           f'<rect x="{x0:.2f}" y="{y0:.2f}" width="{x1 - x0:.2f}" height="{y1 - y0:.2f}" '
           f'fill="none" stroke="#333333" stroke-width="1"/>']
    out.extend(_title_svg(axes, x0, x1, y0))
    solid = [a for a in axes.artists if isinstance(a, (Surface3D, Scatter3D))]
    out.append(f'<g clip-path="url(#{clip_id})">')
    if solid:
        first = solid[0]
        r, up, c = view_basis(first.azim, first.elev)
        for i in range(8):
            for j in range(i + 1, 8):
                if int(np.sum(_CUBE[i] != _CUBE[j])) == 1:
                    pu, pv = to_px(_CUBE[[i, j]] @ r, _CUBE[[i, j]] @ up)
                    out.append(f'<line x1="{pu[0]:.2f}" y1="{pv[0]:.2f}" x2="{pu[1]:.2f}" '
                               f'y2="{pv[1]:.2f}" stroke="#BBBBBB" stroke-width="1"/>')
        for a in solid:
            out.append(_render_artist_3d(a, to_px))
    out.append("</g>")
    if solid:
        r, up, c = view_basis(solid[0].azim, solid[0].elev)
        for text, a_pt, b_pt, dx, dy in (
                (axes.xlabel, (-1, -1, -1), (1, -1, -1), 0, 18), (axes.ylabel, (1, -1, -1), (1, 1, -1), 18, 12),
                (axes.zlabel, (-1, -1, -1), (-1, -1, 1), -22, 0)):
            if text:
                mid = 0.5 * (np.array(a_pt, float) + np.array(b_pt, float))
                pu, pv = to_px(mid @ r, mid @ up)
                out.append(f'<text x="{float(pu) + dx:.2f}" y="{float(pv) + dy:.2f}" font-size="11" '
                           f'text-anchor="middle">{escape(str(text))}</text>')
    out.extend(_legend_svg(axes, x1, y0))
    out.extend(_colorbar_svg(axes, x1, y0, y1, clip_id))
    return "".join(out)


def _surface_quads(a):
    """``(nearness, level, corner indices)`` of every finite surface quad, sorted far to near (painter's order);
    ``level`` is the mean normalised height used for the colour."""
    r, up, c = view_basis(a.azim, a.elev)
    bounds = _bounds_3d(a)
    ny, nx = a.Z.shape
    P = normalize_3d(np.column_stack([a.X.ravel(), a.Y.ravel(), a.Z.ravel()]), bounds).reshape(ny, nx, 3)
    near = P @ c
    zn = (a.Z - bounds[2, 0]) / ((bounds[2, 1] - bounds[2, 0]) or 1.0)
    quads = []
    for i in range(ny - 1):
        for j in range(nx - 1):
            idx = ((i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1))
            if not all(np.isfinite(a.Z[p]) for p in idx):
                continue
            quads.append((float(np.mean([near[p] for p in idx])), float(np.mean([zn[p] for p in idx])), idx))
    quads.sort(key=lambda q: q[0])
    return quads


def _render_artist_3d(a, to_px):
    r, up, c = view_basis(a.azim, a.elev)
    bounds = _bounds_3d(a)
    if isinstance(a, Scatter3D):
        P = normalize_3d(np.column_stack([a.x, a.y, a.z]), bounds)
        ok = np.all(np.isfinite(P), axis=1)
        P = P[ok]
        near = P @ c
        pu, pv = to_px(P @ r, P @ up)
        out = []
        for k in np.argsort(near, kind="stable"):
            out.append(f'<circle cx="{pu[k]:.2f}" cy="{pv[k]:.2f}" r="{a.size:.2f}" fill="{a.color}" '
                       f'opacity="{a.alpha}"/>')
        return "".join(out)
    ny, nx = a.Z.shape
    P = normalize_3d(np.column_stack([a.X.ravel(), a.Y.ravel(), a.Z.ravel()]), bounds).reshape(ny, nx, 3)
    pu, pv = to_px(P @ r, P @ up)
    cmap = colormap(a.cmap)
    quads = _surface_quads(a)
    out = []
    for _, level, idx in quads:
        pts = " ".join(f"{pu[p]:.2f},{pv[p]:.2f}" for p in idx)
        if a.wireframe:
            out.append(f'<polygon points="{pts}" fill="none" stroke="#333333" stroke-width="0.6" '
                       f'opacity="{a.alpha}"/>')
        else:
            out.append(f'<polygon points="{pts}" fill="{cmap(float(np.clip(level, 0, 1)))}" '
                       f'stroke="#FFFFFF" stroke-width="0.3" opacity="{a.alpha}"/>')
    return "".join(out)


_PAN_ZOOM_JS = """
(function () {
  var svg = document.querySelector('#plot svg'), tip = document.getElementById('tip');
  var box0 = svg.viewBox.baseVal, base = [box0.x, box0.y, box0.width, box0.height], v = base.slice();
  function apply() { svg.setAttribute('viewBox', v.join(' ')); }
  function toData(e) {
    var r = svg.getBoundingClientRect();
    return [v[0] + (e.clientX - r.left) / r.width * v[2], v[1] + (e.clientY - r.top) / r.height * v[3]];
  }
  svg.addEventListener('wheel', function (e) {
    e.preventDefault();
    var f = e.deltaY < 0 ? 0.8 : 1.25, p = toData(e);
    v = [p[0] - (p[0] - v[0]) * f, p[1] - (p[1] - v[1]) * f, v[2] * f, v[3] * f];
    apply();
  }, { passive: false });
  var drag = null;
  svg.addEventListener('mousedown', function (e) { drag = { x: e.clientX, y: e.clientY, v: v.slice() }; });
  window.addEventListener('mouseup', function () { drag = null; });
  window.addEventListener('mousemove', function (e) {
    if (!drag) return;
    var r = svg.getBoundingClientRect();
    v = [drag.v[0] - (e.clientX - drag.x) / r.width * v[2], drag.v[1] - (e.clientY - drag.y) / r.height * v[3], v[2], v[3]];
    apply();
  });
  svg.addEventListener('dblclick', function () { v = base.slice(); apply(); });
  svg.addEventListener('mouseover', function (e) {
    var t = e.target.querySelector && e.target.querySelector('title');
    if (t) { tip.textContent = t.textContent; tip.style.display = 'block'; }
  });
  svg.addEventListener('mousemove', function (e) { tip.style.left = (e.pageX + 12) + 'px'; tip.style.top = (e.pageY + 12) + 'px'; });
  svg.addEventListener('mouseout', function () { tip.style.display = 'none'; });
})();
"""


def html_page(svg, interactive=True, title=None):
    """A standalone HTML document around ``svg`` (inline JS only, no external resources)."""
    head = escape(str(title)) if title else "stochpylib figure"
    body = [f'<div id="plot">{svg}</div>']
    style = "body{margin:16px;font-family:sans-serif}#plot svg{max-width:100%;height:auto}"
    if interactive:
        style += ("#tip{position:absolute;display:none;background:#222;color:#fff;padding:3px 7px;"
                  "border-radius:3px;font-size:12px;pointer-events:none}#plot svg{cursor:grab}")
        body.append('<div id="tip"></div>')
        body.append(f"<script>{_PAN_ZOOM_JS}</script>")
    return (f'<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" '
            f'content="width=device-width, initial-scale=1"><title>{head}</title>'
            f"<style>{style}</style></head><body>{''.join(body)}</body></html>")
