"""3-D plots on the native SVG renderer: surfaces and point clouds.

The scene keeps the raw ``(x, y, z)`` data; the SVG backend projects it orthographically
(:func:`~stochpylib.viz._figure.project_3d`) and paints quads back to front, the matplotlib backend
draws the same artists on a ``projection="3d"`` axes.
"""

import numpy as np

from stochpylib.viz._common import _get_fig_ax, _supports_tooltips

__all__ = ["plot_surface", "plot_scatter3d"]


@_supports_tooltips
def plot_surface(Z, x=None, y=None, ax=None, title=None, azim=-60.0, elev=30.0, cmap="viridis",
                 wireframe=False):
    """Surface plot of a 2-D array ``Z[i, j]`` over ``(x[j], y[i])``, or of a callable ``f(X, Y)`` on the
    ``x`` / ``y`` grids (default ``linspace(-1, 1, 40)``). The camera sits at azimuth ``azim`` and elevation
    ``elev`` degrees; faces are coloured by height (``cmap``) unless ``wireframe=True``."""
    fig, axes = _get_fig_ax(ax, width=640, height=520)
    if callable(Z):
        xs = np.linspace(-1.0, 1.0, 40) if x is None else np.asarray(x, dtype=float).ravel()
        ys = np.linspace(-1.0, 1.0, 40) if y is None else np.asarray(y, dtype=float).ravel()
        X, Y = np.meshgrid(xs, ys)
        Zv = np.asarray(Z(X, Y), dtype=float)
    else:
        Zv = np.asarray(Z, dtype=float)
        if Zv.ndim != 2:
            raise ValueError("Z must be a 2-D array")
        xs = np.arange(Zv.shape[1], dtype=float) if x is None else np.asarray(x, dtype=float).ravel()
        ys = np.arange(Zv.shape[0], dtype=float) if y is None else np.asarray(y, dtype=float).ravel()
        X, Y = np.meshgrid(xs, ys)
    if X.shape != Zv.shape:
        raise ValueError("x and y must match the columns and rows of Z")
    axes.surface(X, Y, Zv, cmap=cmap, wireframe=bool(wireframe), azim=float(azim), elev=float(elev))
    finite = Zv[np.isfinite(Zv)]
    if not wireframe and finite.size:
        axes.colorbar = {"cmap": cmap, "vmin": float(finite.min()), "vmax": float(finite.max())}
    axes.set(title=title, xlabel="x", ylabel="y", zlabel="z", grid=False)
    fig.data = {"X": X, "Y": Y, "Z": Zv, "azim": float(azim), "elev": float(elev)}
    return fig


@_supports_tooltips
def plot_scatter3d(x, y, z, ax=None, title=None, azim=-60.0, elev=30.0, color=None, size=3.0, label=None):
    """3-D scatter of ``(x, y, z)`` points, painted far to near."""
    fig, axes = _get_fig_ax(ax, width=640, height=520)
    xa, ya, za = (np.asarray(a, dtype=float).ravel() for a in (x, y, z))
    if not (xa.shape == ya.shape == za.shape) or xa.size == 0:
        raise ValueError("x, y and z must be non-empty and have the same shape")
    axes.scatter3d(xa, ya, za, color=color, size=float(size), azim=float(azim), elev=float(elev), label=label)
    axes.set(title=title, xlabel="x", ylabel="y", zlabel="z", grid=False,
             legend="best" if label else None)
    fig.data = {"x": xa, "y": ya, "z": za, "azim": float(azim), "elev": float(elev)}
    return fig
