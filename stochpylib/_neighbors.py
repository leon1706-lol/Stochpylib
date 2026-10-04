"""Native nearest-neighbour helpers (no ``scipy.spatial``): chunked brute force, memory-bounded."""

import numpy as np

__all__ = ["knn", "count_within", "sorted_window"]


def _dist_block(A, B, metric):
    diff = A[:, None, :] - B[None, :, :]
    if metric == "chebyshev":
        return np.abs(diff).max(axis=2)
    if metric == "euclidean":
        return np.sqrt((diff * diff).sum(axis=2))
    raise ValueError("metric must be 'euclidean' or 'chebyshev'")


def _chunk_rows(n_ref, d, budget=4_000_000):
    return max(1, budget // max(1, n_ref * d))


def knn(X, k, Y=None, metric="euclidean", exclude_self=None):
    """Distances and indices of the ``k`` nearest rows of ``X`` for each row of ``Y``.

    With ``Y=None`` the query is ``X`` itself and each point's own zero distance is excluded.
    Returns ``(dist, idx)`` of shape ``(len(Y), k)``, sorted ascending.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    self_query = Y is None
    Q = X if self_query else np.atleast_2d(np.asarray(Y, dtype=float))
    if exclude_self is None:
        exclude_self = self_query
    n = X.shape[0]
    kk = int(k) + (1 if exclude_self else 0)
    if kk > n:
        raise ValueError("k must be smaller than the number of reference points")
    rows = _chunk_rows(n, X.shape[1])
    dist = np.empty((Q.shape[0], int(k)))
    idx = np.empty((Q.shape[0], int(k)), dtype=np.intp)
    for s in range(0, Q.shape[0], rows):
        block = _dist_block(Q[s:s + rows], X, metric)
        if exclude_self:
            block[np.arange(block.shape[0]), np.arange(s, s + block.shape[0])] = np.inf
        part = np.argpartition(block, int(k) - 1, axis=1)[:, :int(k)]
        pd = np.take_along_axis(block, part, axis=1)
        order = np.argsort(pd, axis=1)
        idx[s:s + rows] = np.take_along_axis(part, order, axis=1)
        dist[s:s + rows] = np.take_along_axis(pd, order, axis=1)
    return dist, idx


def count_within(X, radius, Y=None, metric="euclidean", strict=True, exclude_self=None):
    """For each query row, the number of reference rows of ``X`` closer than ``radius``
    (scalar or one radius per query row); ``strict`` uses ``<`` instead of ``<=``."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    self_query = Y is None
    Q = X if self_query else np.atleast_2d(np.asarray(Y, dtype=float))
    if exclude_self is None:
        exclude_self = self_query
    r = np.broadcast_to(np.asarray(radius, dtype=float), (Q.shape[0],))
    rows = _chunk_rows(X.shape[0], X.shape[1])
    out = np.empty(Q.shape[0], dtype=np.intp)
    for s in range(0, Q.shape[0], rows):
        block = _dist_block(Q[s:s + rows], X, metric)
        rr = r[s:s + rows, None]
        hit = block < rr if strict else block <= rr
        if exclude_self:
            hit[np.arange(hit.shape[0]), np.arange(s, s + hit.shape[0])] = False
        out[s:s + rows] = hit.sum(axis=1)
    return out


def sorted_window(x_sorted, centers, half_width):
    """Index range ``[lo, hi)`` of the sorted 1-D array within ``half_width`` of each center."""
    c = np.asarray(centers, dtype=float)
    return (np.searchsorted(x_sorted, c - half_width, side="left"),
            np.searchsorted(x_sorted, c + half_width, side="right"))
