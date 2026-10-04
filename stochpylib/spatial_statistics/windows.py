"""Observation windows for point patterns: boxes in any dimension and polygons (with holes) in 2-D.

:class:`ObservationWindow` supplies everything the edge corrections of ``RipleyK`` /
``PairCorrelation`` and the point-process samplers need: the volume, perimeter and bounding box,
vectorised containment, uniform sampling, the distance to the boundary, the set covariance
``|W n (W + h)|`` (translation correction) and the fraction of a circle / sphere around a point that
lies inside the window (isotropic correction). Plain ``((lo, hi), ...)`` boxes are still accepted
everywhere and coerced to a box window.
"""

import numpy as np

from stochpylib._rng import as_generator as _rng

__all__ = ["ObservationWindow"]

_RASTER = 512
_POLY_ANGLES = 720
_SPHERE_DIRECTIONS = 600


def _polygon_area(v):
    x, y = v[:, 0], v[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _in_polygon(points, v):
    """Even-odd ray casting for ``points (m, 2)`` in polygon ``v (k, 2)`` (boundary counts as inside
    only up to floating-point ties)."""
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), dtype=bool)
    x1, y1 = v[:, 0], v[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    for a, b, c, d in zip(x1, y1, x2, y2):
        crosses = (b > y) != (d > y)
        with np.errstate(divide="ignore", invalid="ignore"):
            x_at = a + (y - b) * (c - a) / (d - b)
        inside ^= crosses & (x < x_at)
    return inside


def _segment_distance(points, v):
    """Distance from ``points (m, 2)`` to the closed polyline ``v`` (every edge)."""
    best = np.full(len(points), np.inf)
    for a, b in zip(v, np.roll(v, -1, axis=0)):
        ab = b - a
        denom = float(ab @ ab)
        t = np.clip(((points - a) @ ab) / denom, 0.0, 1.0) if denom > 0 else np.zeros(len(points))
        proj = a + t[:, None] * ab
        best = np.minimum(best, np.linalg.norm(points - proj, axis=1))
    return best


def _fibonacci_sphere(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    theta = np.pi * (1.0 + 5.0 ** 0.5) * i
    return np.column_stack([np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)])


def _box_arc_fraction(px, py, r, bounds):
    """Exact fraction of the circle of radius ``r`` centred at ``(px, py)`` inside the rectangle: one
    outside arc per side (half-angle ``arccos(d/r)`` about the outward normal) and the length of their
    union (arcs of adjacent or opposite sides overlap near corners and in narrow windows)."""
    (xlo, xhi), (ylo, yhi) = bounds
    px, py, r = np.broadcast_arrays(np.asarray(px, float), np.asarray(py, float), np.asarray(r, float))
    shape = r.shape
    px, py, r = px.ravel(), py.ravel(), r.ravel()
    dist = np.stack([xhi - px, yhi - py, px - xlo, py - ylo])
    centre = np.array([0.0, 0.5 * np.pi, np.pi, 1.5 * np.pi])[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = np.where(r[None, :] > dist, np.arccos(np.clip(dist / np.where(r > 0, r, 1.0), -1.0, 1.0)), 0.0)
    two_pi = 2.0 * np.pi
    start = np.mod(centre - alpha, two_pi)
    width = 2.0 * alpha
    end = start + width
    wraps = end > two_pi
    s1, e1 = start, np.where(wraps, two_pi, end)
    s2, e2 = np.zeros_like(start), np.where(wraps, end - two_pi, 0.0)
    S = np.concatenate([s1, s2]).T
    E = np.concatenate([e1, e2]).T
    order = np.argsort(S, axis=1)
    S = np.take_along_axis(S, order, axis=1)
    E = np.take_along_axis(E, order, axis=1)
    prev = np.concatenate([np.full((len(S), 1), -np.inf), np.maximum.accumulate(E, axis=1)[:, :-1]], axis=1)
    union = np.sum(np.maximum(0.0, E - np.maximum(S, prev)), axis=1)
    frac = np.clip(1.0 - union / two_pi, 0.0, 1.0)
    frac = np.where(r > 0, frac, 1.0)
    return frac.reshape(shape)


class ObservationWindow:
    """An observation window: a ``d``-dimensional box or a 2-D polygon with optional holes.

    Build one with :meth:`box` (``bounds`` = ``((lo, hi), ...)``) or :meth:`polygon` (``vertices``
    ``(k, 2)`` in either orientation, ``holes`` a sequence of such arrays inside it). Attributes:
    ``dim``, ``bounds`` (the bounding box ``(d, 2)``), ``volume`` (area for polygons), ``perimeter``
    (boundary length / surface area, holes included).
    """

    def __init__(self, bounds, vertices=None, holes=()):
        b = np.atleast_2d(np.asarray(bounds, dtype=float))
        if b.shape[1] != 2:
            raise ValueError("window must be a sequence of (lo, hi) pairs, one per dimension")
        if np.any(b[:, 1] <= b[:, 0]):
            raise ValueError("every window bound needs hi > lo")
        self.bounds = b
        self.dim = b.shape[0]
        self.vertices = None if vertices is None else np.asarray(vertices, dtype=float)
        self.holes = tuple(np.asarray(h, dtype=float) for h in holes)
        if self.vertices is None:
            if self.holes:
                raise ValueError("holes need a polygon window")
            self.kind = "box"
            ext = b[:, 1] - b[:, 0]
            self.volume = float(np.prod(ext))
            self.perimeter = float(2.0 * sum(np.prod(np.delete(ext, i)) for i in range(self.dim))) \
                if self.dim > 1 else 2.0
        else:
            if self.dim != 2 or self.vertices.ndim != 2 or self.vertices.shape[1] != 2 \
                    or len(self.vertices) < 3:
                raise ValueError("a polygon window needs (k >= 3, 2) vertices")
            self.kind = "polygon"
            area = abs(_polygon_area(self.vertices)) - sum(abs(_polygon_area(h)) for h in self.holes)
            if area <= 0:
                raise ValueError("polygon has non-positive area")
            self.volume = float(area)
            loops = (self.vertices,) + self.holes
            self.perimeter = float(sum(np.linalg.norm(np.roll(v, -1, axis=0) - v, axis=1).sum()
                                       for v in loops))
        self._autocorr = None

    @classmethod
    def box(cls, bounds):
        return cls(bounds)

    @classmethod
    def polygon(cls, vertices, holes=()):
        v = np.asarray(vertices, dtype=float)
        if v.ndim != 2 or v.shape[1] != 2:
            raise ValueError("a polygon window needs (k, 2) vertices")
        lo, hi = v.min(axis=0), v.max(axis=0)
        return cls(np.column_stack([lo, hi]), vertices=v, holes=holes)

    @staticmethod
    def coerce(window):
        """An ``ObservationWindow`` unchanged, or a ``((lo, hi), ...)`` box turned into one."""
        return window if isinstance(window, ObservationWindow) else ObservationWindow.box(window)

    def contains(self, points):
        """Boolean mask of ``points (m, d)`` lying inside the window."""
        P = np.atleast_2d(np.asarray(points, dtype=float))
        inside = np.all((P >= self.bounds[:, 0]) & (P <= self.bounds[:, 1]), axis=1)
        if self.kind == "polygon" and np.any(inside):
            idx = np.where(inside)[0]
            ok = _in_polygon(P[idx], self.vertices)
            for h in self.holes:
                ok &= ~_in_polygon(P[idx], h)
            inside[idx] = ok
        return inside

    def sample_uniform(self, n, random_state=None):
        """``n`` independent uniform points in the window (rejection sampling for polygons)."""
        rng = _rng(random_state)
        lo, hi = self.bounds[:, 0], self.bounds[:, 1]
        n = int(n)
        if self.kind == "box":
            return rng.uniform(lo, hi, size=(n, self.dim))
        out = np.empty((0, 2))
        ratio = self.volume / float(np.prod(hi - lo))
        while len(out) < n:
            cand = rng.uniform(lo, hi, size=(int(np.ceil((n - len(out)) / ratio * 1.2)) + 8, 2))
            out = np.vstack([out, cand[self.contains(cand)]])
        return out[:n]

    def distance_to_boundary(self, points):
        """Distance from each point to the window boundary (0 for points outside)."""
        P = np.atleast_2d(np.asarray(points, dtype=float))
        inside = self.contains(P)
        if self.kind == "box":
            d = np.minimum(P - self.bounds[:, 0], self.bounds[:, 1] - P).min(axis=1)
        else:
            d = _segment_distance(P, self.vertices)
            for h in self.holes:
                d = np.minimum(d, _segment_distance(P, h))
        return np.where(inside, np.maximum(d, 0.0), 0.0)

    def _raster_autocorrelation(self):
        if self._autocorr is None:
            n = _RASTER
            lo, hi = self.bounds[:, 0], self.bounds[:, 1]
            cell = (hi - lo) / n
            g = [lo[i] + (np.arange(n) + 0.5) * cell[i] for i in range(2)]
            X, Y = np.meshgrid(g[0], g[1], indexing="ij")
            mask = self.contains(np.column_stack([X.ravel(), Y.ravel()])).reshape(n, n).astype(float)
            F = np.fft.rfft2(mask, s=(2 * n, 2 * n))
            A = np.fft.irfft2(np.abs(F) ** 2, s=(2 * n, 2 * n))
            A *= self.volume / A[0, 0]
            self._autocorr = (A, cell)
        return self._autocorr

    def set_covariance(self, h):
        """``gamma_W(h) = |W n (W + h)|`` for translation vectors ``h`` of shape ``(m, d)`` (or ``(d,)``).

        Exact for boxes (``prod_i max(L_i - |h_i|, 0)``); for polygons the autocorrelation of a
        512 x 512 raster of the window (bilinear interpolation, normalised so ``gamma_W(0)`` is the
        exact area)."""
        H = np.atleast_2d(np.asarray(h, dtype=float))
        if self.kind == "box":
            L = self.bounds[:, 1] - self.bounds[:, 0]
            return np.prod(np.maximum(L - np.abs(H), 0.0), axis=1)
        A, cell = self._raster_autocorrelation()
        n2 = A.shape[0]
        pos = H / cell
        base = np.floor(pos)
        fx, fy = pos[:, 0] - base[:, 0], pos[:, 1] - base[:, 1]
        i0, j0 = base[:, 0].astype(int) % n2, base[:, 1].astype(int) % n2
        i1, j1 = (i0 + 1) % n2, (j0 + 1) % n2
        out = ((1 - fx) * (1 - fy) * A[i0, j0] + fx * (1 - fy) * A[i1, j0]
               + (1 - fx) * fy * A[i0, j1] + fx * fy * A[i1, j1])
        beyond = np.any(np.abs(H) >= (self.bounds[:, 1] - self.bounds[:, 0]), axis=1)
        return np.where(beyond, 0.0, np.maximum(out, 0.0))

    def isotropic_fraction(self, points, r):
        """Fraction of the circle / sphere of radius ``r`` around each point that lies inside the window.

        ``points`` is ``(m, d)`` and ``r`` a scalar or ``(m,)``. Exact in 1-D and for 2-D boxes (union of the
        outside arcs), 720-angle quadrature for polygons, a 600-point Fibonacci sphere in 3-D and 2000 fixed
        directions in higher dimensions."""
        P = np.atleast_2d(np.asarray(points, dtype=float))
        R = np.broadcast_to(np.asarray(r, dtype=float), (len(P),)).astype(float)
        d = self.dim
        if self.kind == "box" and d == 1:
            lo, hi = self.bounds[0]
            both = ((P[:, 0] - R >= lo) & (P[:, 0] - R <= hi)).astype(float) \
                + ((P[:, 0] + R >= lo) & (P[:, 0] + R <= hi)).astype(float)
            return np.where(R > 0, both / 2.0, 1.0)
        if self.kind == "box" and d == 2:
            return _box_arc_fraction(P[:, 0], P[:, 1], R, self.bounds)
        if d == 2:
            theta = np.linspace(0.0, 2.0 * np.pi, _POLY_ANGLES, endpoint=False)
            dirs = np.column_stack([np.cos(theta), np.sin(theta)])
        elif d == 3:
            dirs = _fibonacci_sphere(_SPHERE_DIRECTIONS)
        else:
            g = np.random.default_rng(0).standard_normal((2000, d))
            dirs = g / np.linalg.norm(g, axis=1, keepdims=True)
        out = np.empty(len(P))
        chunk = max(1, 400_000 // len(dirs))
        for s in range(0, len(P), chunk):
            sl = slice(s, s + chunk)
            pts = P[sl, None, :] + R[sl, None, None] * dirs[None, :, :]
            ins = self.contains(pts.reshape(-1, d)).reshape(-1, len(dirs))
            out[sl] = ins.mean(axis=1)
        return np.where(R > 0, out, 1.0)

    def __repr__(self):
        if self.kind == "box":
            return f"ObservationWindow.box({self.bounds.tolist()})"
        return (f"ObservationWindow.polygon(n_vertices={len(self.vertices)}, holes={len(self.holes)}, "
                f"area={self.volume:.6g})")
