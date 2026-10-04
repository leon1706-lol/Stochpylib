"""Forward-mode automatic differentiation on NumPy: second-order jets.

A :class:`Jet` carries a value, its gradient and (optionally) its Hessian with respect to the
seeded inputs, and flows through ``numpy``/``scipy.special`` ufuncs and a core set of array
functions via ``__array_ufunc__``/``__array_function__``. Anything that would silently drop the
derivative (``np.asarray``, ``float``, item assignment, an unsupported function) raises
:class:`AutodiffError`, so callers fall back to finite differences instead of returning a wrong
gradient.
"""

import numpy as np
from scipy import special

__all__ = [
    "Jet", "AutodiffError", "value_and_grad", "grad", "jacobian", "hessian", "is_jet",
    "autodiff_status", "as_float_or_jet", "try_jacobian", "try_hessian",
]

_SQRT_2PI = float(np.sqrt(2.0 * np.pi))
_LN2 = np.log(2.0)
_LN10 = np.log(10.0)


class AutodiffError(TypeError):
    """The function cannot be differentiated by jets (unsupported operation or coercion)."""


class _FirstOrderOnly(AutodiffError):
    """The operation has a first-order rule only (e.g. Cholesky)."""


def is_jet(x):
    return isinstance(x, Jet)


def _val(x):
    return x.val if isinstance(x, Jet) else x


def _e1(x):
    return np.asarray(x, dtype=float)[..., None]


def _e2(x):
    return np.asarray(x, dtype=float)[..., None, None]


def _outer(ga, gb):
    return ga[..., :, None] * gb[..., None, :]


class Jet:
    """Value + gradient (+ Hessian) of an array-valued quantity w.r.t. K seed inputs."""

    __array_priority__ = 1000
    __slots__ = ("val", "g", "h")

    def __init__(self, val, g, h=None):
        self.val = np.asarray(val, dtype=float)
        self.g = g
        self.h = h

    @property
    def shape(self):
        return self.val.shape

    @property
    def ndim(self):
        return self.val.ndim

    @property
    def size(self):
        return self.val.size

    @property
    def dtype(self):
        return self.val.dtype

    @property
    def T(self):
        return _transpose(self)

    def __len__(self):
        if self.val.ndim == 0:
            raise TypeError("len() of a 0-d Jet")
        return self.val.shape[0]

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __repr__(self):
        return f"Jet(val={self.val!r}, n_derivs={self.g.shape[-1]})"

    def __array__(self, dtype=None, copy=None):
        raise AutodiffError("a Jet was converted to a plain array (np.asarray/np.array)")

    def __float__(self):
        raise AutodiffError("a Jet was converted to float")

    __int__ = __index__ = __complex__ = __float__

    def __bool__(self):
        raise AutodiffError("truth value of a Jet is ambiguous; compare its .val")

    def __getitem__(self, idx):
        sel = np.arange(self.val.size).reshape(self.val.shape)[idx]
        n = self.g.shape[-1]
        val = self.val.ravel()[sel]
        g = self.g.reshape(-1, n)[sel]
        h = None if self.h is None else self.h.reshape(-1, n, n)[sel]
        return Jet(val, g, h)

    def __setitem__(self, idx, value):
        raise AutodiffError("item assignment on a Jet is unsupported (build with concatenate/stack)")

    def __neg__(self):
        return np.negative(self)

    def __pos__(self):
        return self

    def __abs__(self):
        return np.absolute(self)

    def __add__(self, o):
        return np.add(self, o)

    def __radd__(self, o):
        return np.add(o, self)

    def __sub__(self, o):
        return np.subtract(self, o)

    def __rsub__(self, o):
        return np.subtract(o, self)

    def __mul__(self, o):
        return np.multiply(self, o)

    def __rmul__(self, o):
        return np.multiply(o, self)

    def __truediv__(self, o):
        return np.true_divide(self, o)

    def __rtruediv__(self, o):
        return np.true_divide(o, self)

    def __pow__(self, o):
        return np.power(self, o)

    def __rpow__(self, o):
        return np.power(o, self)

    def __matmul__(self, o):
        return _bilinear("matmul", (self, o))

    def __rmatmul__(self, o):
        return _bilinear("matmul", (o, self))

    def __lt__(self, o):
        return self.val < _val(o)

    def __le__(self, o):
        return self.val <= _val(o)

    def __gt__(self, o):
        return self.val > _val(o)

    def __ge__(self, o):
        return self.val >= _val(o)

    def __eq__(self, o):
        return self.val == _val(o)

    def __ne__(self, o):
        return self.val != _val(o)

    __hash__ = None

    def sum(self, axis=None, keepdims=False):
        return _sum(self, axis=axis, keepdims=keepdims)

    def mean(self, axis=None, keepdims=False):
        return _mean(self, axis=axis, keepdims=keepdims)

    def dot(self, o):
        return _dot(self, o)

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return _reshape(self, shape)

    def ravel(self):
        return _ravel(self)

    flatten = ravel

    def transpose(self, *axes):
        if len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            axes = tuple(axes[0])
        return _transpose(self, axes or None)

    def copy(self):
        return Jet(self.val.copy(), self.g.copy(), None if self.h is None else self.h.copy())

    def astype(self, dtype):
        if np.dtype(dtype).kind != "f":
            raise AutodiffError("a Jet can only be cast to a float dtype")
        return self

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if method != "__call__":
            raise AutodiffError(f"ufunc method {ufunc.__name__}.{method} unsupported")
        if kwargs.get("out") is not None or kwargs.get("where", True) is not True:
            raise AutodiffError("out=/where= are unsupported")
        name = ufunc.__name__
        if name in _PLAIN:
            return ufunc(*[_val(x) for x in inputs])
        if name == "matmul":
            return _bilinear("matmul", inputs)
        if len(inputs) == 1 and name in _UN:
            return _unary(name, inputs[0])
        if len(inputs) == 2 and name in _BIN:
            return _binary(name, inputs[0], inputs[1])
        raise AutodiffError(f"ufunc {name} unsupported")

    def __array_function__(self, func, types, args, kwargs):
        handler = _FUNCS.get(func)
        if handler is None:
            raise AutodiffError(f"{getattr(func, '__name__', func)} unsupported")
        return handler(*args, **kwargs)


_PLAIN = {
    "less", "less_equal", "greater", "greater_equal", "equal", "not_equal", "isfinite", "isnan",
    "isinf", "signbit", "logical_and", "logical_or", "logical_not", "logical_xor", "sign",
    "floor", "ceil", "rint", "trunc",
}


def _chain1(a, y, f1, f2):
    y = np.asarray(y, dtype=float)
    g = _e1(f1) * a.g
    h = None
    if a.h is not None:
        h = _e2(f1) * a.h
        if f2 is not None:
            h = h + _e2(f2) * _outer(a.g, a.g)
    return Jet(y, g, h)


def _unary(name, a):
    if not isinstance(a, Jet):
        return _UN_RAW[name](a)
    with np.errstate(all="ignore"):
        y, f1, f2 = _UN[name](a.val)
    return _chain1(a, y, f1, f2)


def _binary(name, a, b):
    ja, jb = isinstance(a, Jet), isinstance(b, Jet)
    ua = a.val if ja else np.asarray(a, dtype=float)
    ub = b.val if jb else np.asarray(b, dtype=float)
    with np.errstate(all="ignore"):
        y, fu, fv, fuu, fuv, fvv = _BIN[name](ua, ub, ja, jb)
    y = np.asarray(y, dtype=float)
    shape = y.shape
    ref = a if ja else b
    K = ref.g.shape[-1]
    second = (ja and a.h is not None) or (jb and b.h is not None)
    if second and ((ja and a.h is None) or (jb and b.h is None)):
        raise AutodiffError("mixed first/second-order jets")
    ga = np.broadcast_to(a.g, shape + (K,)) if ja else None
    gb = np.broadcast_to(b.g, shape + (K,)) if jb else None
    g = None
    if ja:
        g = _e1(fu) * ga
    if jb:
        t = _e1(fv) * gb
        g = t if g is None else g + t
    h = None
    if second:
        h = 0.0
        if ja:
            h = h + _e2(fu) * np.broadcast_to(a.h, shape + (K, K))
            if fuu is not None:
                h = h + _e2(fuu) * _outer(ga, ga)
        if jb:
            h = h + _e2(fv) * np.broadcast_to(b.h, shape + (K, K))
            if fvv is not None:
                h = h + _e2(fvv) * _outer(gb, gb)
        if ja and jb and fuv is not None:
            cross = _outer(ga, gb)
            h = h + _e2(fuv) * (cross + np.swapaxes(cross, -1, -2))
    return Jet(y, g, h)


def _u_exp(u):
    y = np.exp(u)
    return y, y, y


def _u_expm1(u):
    y = np.expm1(u)
    return y, y + 1.0, y + 1.0


def _u_log(scale):
    def f(u):
        return np.log(u) / scale, 1.0 / (u * scale), -1.0 / (u * u * scale)
    return f


def _u_log1p(u):
    return np.log1p(u), 1.0 / (1.0 + u), -1.0 / (1.0 + u) ** 2


def _u_sqrt(u):
    y = np.sqrt(u)
    return y, 0.5 / y, -0.25 / (u * y)


def _u_cbrt(u):
    y = np.cbrt(u)
    return y, 1.0 / (3.0 * y ** 2), -2.0 / (9.0 * y ** 5)


def _u_square(u):
    return u * u, 2.0 * u, np.full_like(u, 2.0)


def _u_reciprocal(u):
    y = 1.0 / u
    return y, -y * y, 2.0 * y ** 3


def _u_sin(u):
    return np.sin(u), np.cos(u), -np.sin(u)


def _u_cos(u):
    return np.cos(u), -np.sin(u), -np.cos(u)


def _u_tan(u):
    y = np.tan(u)
    return y, 1.0 + y * y, 2.0 * y * (1.0 + y * y)


def _u_arcsin(u):
    d = 1.0 - u * u
    return np.arcsin(u), d ** -0.5, u * d ** -1.5


def _u_arccos(u):
    d = 1.0 - u * u
    return np.arccos(u), -(d ** -0.5), -u * d ** -1.5


def _u_arctan(u):
    d = 1.0 + u * u
    return np.arctan(u), 1.0 / d, -2.0 * u / d ** 2


def _u_sinh(u):
    return np.sinh(u), np.cosh(u), np.sinh(u)


def _u_cosh(u):
    return np.cosh(u), np.sinh(u), np.cosh(u)


def _u_tanh(u):
    y = np.tanh(u)
    return y, 1.0 - y * y, -2.0 * y * (1.0 - y * y)


def _u_arcsinh(u):
    d = 1.0 + u * u
    return np.arcsinh(u), d ** -0.5, -u * d ** -1.5


def _u_arctanh(u):
    d = 1.0 - u * u
    return np.arctanh(u), 1.0 / d, 2.0 * u / d ** 2


def _u_abs(u):
    return np.abs(u), np.sign(u), np.zeros_like(u)


def _u_neg(u):
    return -u, np.full_like(u, -1.0), None


def _u_pos(u):
    return u, np.ones_like(u), None


def _u_gammaln(u):
    return special.gammaln(u), special.digamma(u), special.polygamma(1, u)


def _u_gamma(u):
    y = special.gamma(u)
    p, p1 = special.digamma(u), special.polygamma(1, u)
    return y, y * p, y * (p * p + p1)


def _u_digamma(u):
    return special.digamma(u), special.polygamma(1, u), special.polygamma(2, u)


def _u_erf(u):
    e = 2.0 / np.sqrt(np.pi) * np.exp(-u * u)
    return special.erf(u), e, -2.0 * u * e


def _u_erfc(u):
    e = 2.0 / np.sqrt(np.pi) * np.exp(-u * u)
    return special.erfc(u), -e, 2.0 * u * e


def _u_ndtr(u):
    phi = np.exp(-0.5 * u * u) / _SQRT_2PI
    return special.ndtr(u), phi, -u * phi


def _u_log_ndtr(u):
    y = special.log_ndtr(u)
    r = np.exp(-0.5 * u * u - np.log(_SQRT_2PI) - y)
    return y, r, -r * (u + r)


def _u_expit(u):
    s = special.expit(u)
    return s, s * (1.0 - s), s * (1.0 - s) * (1.0 - 2.0 * s)


def _u_log_expit(u):
    s = special.expit(u)
    return special.log_expit(u), 1.0 - s, -s * (1.0 - s)


def _u_logit(u):
    return special.logit(u), 1.0 / (u * (1.0 - u)), (2.0 * u - 1.0) / (u * u * (1.0 - u) ** 2)


def _u_i0(u):
    i0, i1 = special.i0(u), special.i1(u)
    return i0, i1, np.where(u == 0, 0.5, i0 - i1 / u)


def _u_i1(u):
    i0, i1 = special.i0(u), special.i1(u)
    d1 = np.where(u == 0, 0.5, i0 - i1 / u)
    d2 = np.where(u == 0, 0.0, i1 - i0 / u + 2.0 * i1 / (u * u))
    return i1, d1, d2


_UN = {
    "exp": _u_exp, "expm1": _u_expm1, "log": _u_log(1.0), "log2": _u_log(_LN2),
    "log10": _u_log(_LN10), "log1p": _u_log1p, "sqrt": _u_sqrt, "cbrt": _u_cbrt,
    "square": _u_square, "reciprocal": _u_reciprocal, "sin": _u_sin, "cos": _u_cos,
    "tan": _u_tan, "arcsin": _u_arcsin, "arccos": _u_arccos, "arctan": _u_arctan,
    "sinh": _u_sinh, "cosh": _u_cosh, "tanh": _u_tanh, "arcsinh": _u_arcsinh,
    "arctanh": _u_arctanh, "absolute": _u_abs, "fabs": _u_abs, "negative": _u_neg,
    "positive": _u_pos, "gammaln": _u_gammaln, "gamma": _u_gamma, "psi": _u_digamma,
    "digamma": _u_digamma, "erf": _u_erf, "erfc": _u_erfc, "ndtr": _u_ndtr,
    "log_ndtr": _u_log_ndtr, "expit": _u_expit, "log_expit": _u_log_expit,
    "logit": _u_logit, "i0": _u_i0, "i1": _u_i1,
}

_UN_RAW = {
    "exp": np.exp, "expm1": np.expm1, "log": np.log, "log2": np.log2, "log10": np.log10,
    "log1p": np.log1p, "sqrt": np.sqrt, "cbrt": np.cbrt, "square": np.square,
    "reciprocal": np.reciprocal, "sin": np.sin, "cos": np.cos, "tan": np.tan,
    "arcsin": np.arcsin, "arccos": np.arccos, "arctan": np.arctan, "sinh": np.sinh,
    "cosh": np.cosh, "tanh": np.tanh, "arcsinh": np.arcsinh, "arctanh": np.arctanh,
    "absolute": np.absolute, "fabs": np.fabs, "negative": np.negative, "positive": np.positive,
    "gammaln": special.gammaln, "gamma": special.gamma, "psi": special.digamma,
    "digamma": special.digamma, "erf": special.erf, "erfc": special.erfc, "ndtr": special.ndtr,
    "log_ndtr": special.log_ndtr, "expit": special.expit, "log_expit": special.log_expit,
    "logit": special.logit, "i0": special.i0, "i1": special.i1,
}


def _b_add(u, v, ja, jb):
    return u + v, 1.0, 1.0, None, None, None


def _b_sub(u, v, ja, jb):
    return u - v, 1.0, -1.0, None, None, None


def _b_mul(u, v, ja, jb):
    return u * v, v, u, None, 1.0, None


def _b_div(u, v, ja, jb):
    return u / v, 1.0 / v, -u / (v * v), None, -1.0 / (v * v), 2.0 * u / v ** 3


def _b_power(u, v, ja, jb):
    y = np.power(u, v)
    fu = fv = fuu = fuv = fvv = None
    if ja:
        fu = np.where(v == 0, 0.0, v * np.power(u, v - 1.0))
        fuu = np.where((v == 0) | (v == 1), 0.0, v * (v - 1.0) * np.power(u, v - 2.0))
    if jb:
        lu = np.log(u)
        fv = y * lu
        fvv = y * lu * lu
    if ja and jb:
        fuv = np.power(u, v - 1.0) * (1.0 + v * np.log(u))
    return y, fu, fv, fuu, fuv, fvv


def _b_max(u, v, ja, jb):
    mask = u >= v
    return np.where(mask, u, v), mask.astype(float), (~mask).astype(float), None, None, None


def _b_min(u, v, ja, jb):
    mask = u <= v
    return np.where(mask, u, v), mask.astype(float), (~mask).astype(float), None, None, None


def _b_logaddexp(u, v, ja, jb):
    y = np.logaddexp(u, v)
    s, t = np.exp(u - y), np.exp(v - y)
    return y, s, t, s * t, -s * t, s * t


def _b_arctan2(u, v, ja, jb):
    r2 = u * u + v * v
    return (np.arctan2(u, v), v / r2, -u / r2, -2.0 * u * v / r2 ** 2,
            (u * u - v * v) / r2 ** 2, 2.0 * u * v / r2 ** 2)


def _b_hypot(u, v, ja, jb):
    r = np.hypot(u, v)
    return r, u / r, v / r, v * v / r ** 3, -u * v / r ** 3, u * u / r ** 3


def _b_xlogy(u, v, ja, jb):
    return special.xlogy(u, v), np.log(v), u / v, None, 1.0 / v, -u / (v * v)


def _b_xlog1py(u, v, ja, jb):
    return (special.xlog1py(u, v), np.log1p(v), u / (1.0 + v), None, 1.0 / (1.0 + v),
            -u / (1.0 + v) ** 2)


def _b_betaln(u, v, ja, jb):
    p = special.digamma(u + v)
    p1 = special.polygamma(1, u + v)
    return (special.betaln(u, v), special.digamma(u) - p, special.digamma(v) - p,
            special.polygamma(1, u) - p1, -p1, special.polygamma(1, v) - p1)


_BIN = {
    "add": _b_add, "subtract": _b_sub, "multiply": _b_mul, "divide": _b_div,
    "true_divide": _b_div, "power": _b_power, "float_power": _b_power, "maximum": _b_max,
    "fmax": _b_max, "minimum": _b_min, "fmin": _b_min, "logaddexp": _b_logaddexp,
    "arctan2": _b_arctan2, "hypot": _b_hypot, "xlogy": _b_xlogy, "xlog1py": _b_xlog1py,
    "betaln": _b_betaln,
}


def _first_jet(objs):
    for o in objs:
        if isinstance(o, Jet):
            return o
    return None


def _lift(x, ref):
    if isinstance(x, Jet):
        return x
    v = np.asarray(x, dtype=float)
    K = ref.g.shape[-1]
    h = None if ref.h is None else np.zeros(v.shape + (K, K))
    return Jet(v, np.zeros(v.shape + (K,)), h)


def _lin(a, op):
    return Jet(op(a.val, 0), op(a.g, 1), None if a.h is None else op(a.h, 2))


def _axes(axis, nd):
    if axis is None:
        return tuple(range(nd))
    if isinstance(axis, (tuple, list)):
        return tuple(int(x) % nd if nd else 0 for x in axis)
    return (int(axis) % nd if nd else 0,)


def _extra(arr, e):
    return arr.shape[arr.ndim - e:]


def _plain_or(a, fn):
    return fn(_val(a))


def _reshape(a, newshape, order="C"):
    if order != "C":
        raise AutodiffError("reshape order must be 'C'")
    shape = (newshape,) if isinstance(newshape, (int, np.integer)) else tuple(newshape)
    if not isinstance(a, Jet):
        return np.reshape(a, shape)
    return _lin(a, lambda arr, e: arr.reshape(shape + _extra(arr, e)))


def _ravel(a, order="C"):
    return _reshape(a, (-1,))


def _squeeze(a, axis=None):
    if not isinstance(a, Jet):
        return np.squeeze(a, axis)
    new = np.squeeze(a.val, axis).shape
    return _lin(a, lambda arr, e: arr.reshape(new + _extra(arr, e)))


def _expand_dims(a, axis):
    if not isinstance(a, Jet):
        return np.expand_dims(a, axis)
    new = np.expand_dims(a.val, axis).shape
    return _lin(a, lambda arr, e: arr.reshape(new + _extra(arr, e)))


def _atleast(nd):
    def f(*arrs):
        out = []
        for a in arrs:
            if not isinstance(a, Jet):
                out.append(np.atleast_1d(a) if nd == 1 else np.atleast_2d(a))
                continue
            new = (np.atleast_1d(a.val) if nd == 1 else np.atleast_2d(a.val)).shape
            out.append(_lin(a, lambda arr, e, new=new: arr.reshape(new + _extra(arr, e))))
        return out[0] if len(out) == 1 else out
    return f


def _broadcast_to(a, shape, subok=False):
    shape = (shape,) if isinstance(shape, (int, np.integer)) else tuple(shape)
    if not isinstance(a, Jet):
        return np.broadcast_to(a, shape)
    return _lin(a, lambda arr, e: np.broadcast_to(arr, shape + _extra(arr, e)))


def _transpose(a, axes=None):
    if not isinstance(a, Jet):
        return np.transpose(a, axes)
    nd = a.val.ndim
    ax = tuple(range(nd))[::-1] if axes is None else tuple(int(x) % nd for x in axes)
    return _lin(a, lambda arr, e: arr.transpose(ax + tuple(range(nd, nd + e))))


def _swapaxes(a, axis1, axis2):
    if not isinstance(a, Jet):
        return np.swapaxes(a, axis1, axis2)
    nd = a.val.ndim
    return _lin(a, lambda arr, e: np.swapaxes(arr, int(axis1) % nd, int(axis2) % nd))


def _moveaxis(a, source, destination):
    if not isinstance(a, Jet):
        return np.moveaxis(a, source, destination)
    nd = a.val.ndim
    src = _axes(source, nd)
    dst = _axes(destination, nd)
    return _lin(a, lambda arr, e: np.moveaxis(arr, src, dst))


def _flip(a, axis=None):
    if not isinstance(a, Jet):
        return np.flip(a, axis)
    ax = _axes(axis, a.val.ndim)
    return _lin(a, lambda arr, e: np.flip(arr, ax))


def _repeat(a, repeats, axis=None):
    if not isinstance(a, Jet):
        return np.repeat(a, repeats, axis)
    if axis is None:
        a = _ravel(a)
        axis = 0
    ax = int(axis) % a.val.ndim
    return _lin(a, lambda arr, e: np.repeat(arr, repeats, ax))


def _tile(a, reps):
    if not isinstance(a, Jet):
        return np.tile(a, reps)
    reps = (reps,) if isinstance(reps, (int, np.integer)) else tuple(reps)
    return _lin(a, lambda arr, e: np.tile(arr, reps + (1,) * e))


def _take(a, indices, axis=None, **kw):
    if not isinstance(a, Jet):
        return np.take(a, indices, axis, **kw)
    if axis is None:
        a = _ravel(a)
        axis = 0
    ax = int(axis) % a.val.ndim
    return _lin(a, lambda arr, e: np.take(arr, indices, axis=ax, **kw))


def _diagonal(a, offset=0, axis1=0, axis2=1):
    if not isinstance(a, Jet):
        return np.diagonal(a, offset, axis1, axis2)
    nd = a.val.ndim
    a1, a2 = int(axis1) % nd, int(axis2) % nd

    def op(arr, e):
        d = np.diagonal(arr, offset, a1, a2)
        return d if e == 0 else np.moveaxis(d, -1, -(e + 1))
    return _lin(a, op)


def _diag(v, k=0):
    if not isinstance(v, Jet):
        return np.diag(v, k)
    if v.val.ndim == 2:
        return _diagonal(v, k)
    if v.val.ndim != 1:
        raise AutodiffError("diag expects a 1-D or 2-D input")

    def op(arr, e):
        if e == 0:
            return np.diag(arr, k)
        cols = [np.diag(arr[(slice(None),) + idx], k) for idx in np.ndindex(*_extra(arr, e))]
        out = np.stack(cols, axis=-1)
        return out.reshape(out.shape[:-1] + _extra(arr, e))
    return _lin(v, op)


def _trace(a, offset=0, axis1=0, axis2=1, dtype=None, out=None):
    return _sum(_diagonal(a, offset, axis1, axis2), axis=-1)


def _tri(fn):
    def f(m, k=0):
        if not isinstance(m, Jet):
            return fn(m, k)
        mask = fn(np.ones(m.val.shape[-2:]), k)
        return _lin(m, lambda arr, e: arr * mask.reshape(mask.shape + (1,) * e))
    return f


def _sum(a, axis=None, dtype=None, out=None, keepdims=False, **kw):
    if not isinstance(a, Jet):
        return np.sum(a, axis=axis, keepdims=keepdims)
    ax = _axes(axis, a.val.ndim)
    return _lin(a, lambda arr, e: arr.sum(axis=ax, keepdims=keepdims))


def _mean(a, axis=None, dtype=None, out=None, keepdims=False, **kw):
    if not isinstance(a, Jet):
        return np.mean(a, axis=axis, keepdims=keepdims)
    ax = _axes(axis, a.val.ndim)
    count = int(np.prod([a.val.shape[i] for i in ax])) if a.val.ndim else 1
    return _sum(a, axis=axis, keepdims=keepdims) / float(count)


def _var(a, axis=None, dtype=None, out=None, ddof=0, keepdims=False, **kw):
    if not isinstance(a, Jet):
        return np.var(a, axis=axis, ddof=ddof, keepdims=keepdims)
    ax = _axes(axis, a.val.ndim)
    count = int(np.prod([a.val.shape[i] for i in ax])) if a.val.ndim else 1
    dev = a - _mean(a, axis=axis, keepdims=True)
    return _sum(dev * dev, axis=axis, keepdims=keepdims) / float(count - ddof)


def _std(a, axis=None, dtype=None, out=None, ddof=0, keepdims=False, **kw):
    return np.sqrt(_var(a, axis=axis, ddof=ddof, keepdims=keepdims))


def _cumsum(a, axis=None, dtype=None, out=None):
    if not isinstance(a, Jet):
        return np.cumsum(a, axis=axis)
    if axis is None:
        a = _ravel(a)
        axis = 0
    ax = int(axis) % a.val.ndim
    return _lin(a, lambda arr, e: np.cumsum(arr, axis=ax))


def _diff(a, n=1, axis=-1, **kw):
    if not isinstance(a, Jet):
        return np.diff(a, n, axis, **kw)
    ax = int(axis) % a.val.ndim
    return _lin(a, lambda arr, e: np.diff(arr, n, axis=ax))


def _prod(a, axis=None, dtype=None, out=None, keepdims=False, **kw):
    if not isinstance(a, Jet):
        return np.prod(a, axis=axis, keepdims=keepdims)
    if axis is None:
        a = _ravel(a)
        axis = 0
    ax = int(axis) % a.val.ndim
    moved = _moveaxis(a, ax, 0)
    acc = moved[0]
    for i in range(1, moved.val.shape[0]):
        acc = acc * moved[i]
    return _expand_dims(acc, ax) if keepdims else acc


def _concat_axis(arrs, axis, nd):
    return int(axis) % nd


def _concatenate(arrays, axis=0, **kw):
    arrays = list(arrays)
    ref = _first_jet(arrays)
    if ref is None:
        return np.concatenate(arrays, axis=axis, **kw)
    if axis is None:
        arrays = [_ravel(_lift(x, ref)) for x in arrays]
        axis = 0
    js = [_lift(x, ref) for x in arrays]
    nd = js[0].val.ndim
    ax = int(axis) % nd
    val = np.concatenate([j.val for j in js], axis=ax)
    g = np.concatenate([j.g for j in js], axis=ax)
    h = None if ref.h is None else np.concatenate([j.h for j in js], axis=ax)
    return Jet(val, g, h)


def _stack(arrays, axis=0, **kw):
    arrays = list(arrays)
    ref = _first_jet(arrays)
    if ref is None:
        return np.stack(arrays, axis=axis, **kw)
    js = [_lift(x, ref) for x in arrays]
    nd = js[0].val.ndim + 1
    ax = int(axis) % nd
    val = np.stack([j.val for j in js], axis=ax)
    g = np.stack([j.g for j in js], axis=ax)
    h = None if ref.h is None else np.stack([j.h for j in js], axis=ax)
    return Jet(val, g, h)


def _hstack(tup, **kw):
    arrays = [_atleast(1)(x) for x in tup]
    if _first_jet(arrays) is None:
        return np.hstack(arrays)
    nd = (arrays[0].val if isinstance(arrays[0], Jet) else np.asarray(arrays[0])).ndim
    return _concatenate(arrays, axis=0 if nd == 1 else 1)


def _vstack(tup, **kw):
    arrays = [_atleast(2)(x) for x in tup]
    if _first_jet(arrays) is None:
        return np.vstack(arrays)
    return _concatenate(arrays, axis=0)


def _column_stack(tup):
    arrays = []
    for x in tup:
        nd = (x.val if isinstance(x, Jet) else np.asarray(x)).ndim
        arrays.append(_reshape(x, (-1, 1)) if nd < 2 else x)
    if _first_jet(arrays) is None:
        return np.column_stack(arrays)
    return _concatenate(arrays, axis=1)


def _where(cond, x=None, y=None):
    if x is None and y is None:
        return np.where(_val(cond))
    cond = np.asarray(_val(cond), dtype=bool)
    ref = _first_jet([x, y])
    if ref is None:
        return np.where(cond, x, y)
    jx, jy = _lift(x, ref), _lift(y, ref)
    shape = np.broadcast_shapes(cond.shape, jx.val.shape, jy.val.shape)
    K = ref.g.shape[-1]
    c1 = np.broadcast_to(cond, shape)[..., None]
    val = np.where(cond, jx.val, jy.val)
    g = np.where(c1, np.broadcast_to(jx.g, shape + (K,)), np.broadcast_to(jy.g, shape + (K,)))
    h = None
    if ref.h is not None:
        c2 = c1[..., None]
        h = np.where(c2, np.broadcast_to(jx.h, shape + (K, K)),
                     np.broadcast_to(jy.h, shape + (K, K)))
    return Jet(val, g, h)


def _clip(a, a_min=None, a_max=None, **kw):
    if not isinstance(a, Jet):
        return np.clip(a, a_min, a_max)
    out = a
    if a_min is not None:
        out = _where(out.val < _val(a_min), a_min, out)
    if a_max is not None:
        out = _where(out.val > _val(a_max), a_max, out)
    return out


def _take_along(a, idx, axis):
    """Jet ``a`` gathered along ``axis`` by integer array ``idx`` (same ndim as ``a.val``)."""
    def op(arr, e):
        ix = idx.reshape(idx.shape + (1,) * e)
        return np.take_along_axis(arr, ix, axis=axis)
    return _lin(a, op)


def _sort(a, axis=-1, **kw):
    if not isinstance(a, Jet):
        return np.sort(a, axis=axis, **kw)
    if axis is None:
        a = _ravel(a)
        axis = 0
    ax = int(axis) % a.val.ndim
    return _take_along(a, np.argsort(a.val, axis=ax, kind="stable"), ax)


def _extreme(fn, argfn):
    def f(a, axis=None, out=None, keepdims=False, **kw):
        if not isinstance(a, Jet):
            return fn(a, axis=axis, keepdims=keepdims)
        if axis is None:
            a = _ravel(a)
            axis = 0
        ax = int(axis) % a.val.ndim
        idx = np.expand_dims(argfn(a.val, axis=ax), ax)
        res = _take_along(a, idx, ax)
        return res if keepdims else _squeeze(res, axis=ax)
    return f


def _norm(x, ord=None, axis=None, keepdims=False):
    if not isinstance(x, Jet):
        return np.linalg.norm(x, ord=ord, axis=axis, keepdims=keepdims)
    if ord not in (None, 2) or (isinstance(axis, tuple) and len(axis) == 2):
        raise AutodiffError("only the 2-norm of vectors (or the Frobenius norm) is supported")
    return np.sqrt(_sum(x * x, axis=axis, keepdims=keepdims))


def _plain_fn(fn):
    def f(a, *args, **kw):
        return fn(_val(a), *args, **kw)
    return f


def _like(fn):
    def f(a, *args, **kw):
        return fn(_val(a), *args, **kw)
    return f


def _letters(used, count):
    pool = [c for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in used]
    if len(pool) < count:
        raise AutodiffError("einsum has too many free indices")
    return pool[:count]


def _einsum_parse(subs, nops):
    subs = subs.replace(" ", "")
    if "->" in subs:
        lhs, out = subs.split("->")
    else:
        lhs, out = subs, None
    ins = lhs.split(",")
    if len(ins) != nops:
        raise AutodiffError("einsum operand count mismatch")
    if out is None:
        flat = "".join(ins).replace("...", "")
        singles = sorted(c for c in set(flat) if flat.count(c) == 1)
        out = ("..." if any("..." in s for s in ins) else "") + "".join(singles)
    return ins, out


def _multilinear(ins, out, ops):
    """Product rule for a multilinear einsum; ``ops`` are Jets or constants."""
    ref = _first_jet(ops)
    used = set("".join(ins) + out)
    Z, W = _letters(used, 2)
    vals = [_val(o) for o in ops]
    spec = lambda items, o: ",".join(items) + "->" + o
    y = np.einsum(spec(ins, out), *vals)
    g = np.zeros(np.shape(y) + (ref.g.shape[-1],))
    jets = [i for i, o in enumerate(ops) if isinstance(o, Jet)]
    for i in jets:
        subs = list(ins)
        subs[i] = ins[i] + Z
        args = list(vals)
        args[i] = ops[i].g
        g = g + np.einsum(spec(subs, out + Z), *args)
    h = None
    if ref.h is not None:
        K = ref.g.shape[-1]
        h = np.zeros(np.shape(y) + (K, K))
        for i in jets:
            subs = list(ins)
            subs[i] = ins[i] + Z + W
            args = list(vals)
            args[i] = ops[i].h
            h = h + np.einsum(spec(subs, out + Z + W), *args)
        for i in jets:
            for j in jets:
                if i == j:
                    continue
                subs = list(ins)
                subs[i] = ins[i] + Z
                subs[j] = ins[j] + W
                args = list(vals)
                args[i] = ops[i].g
                args[j] = ops[j].g
                h = h + np.einsum(spec(subs, out + Z + W), *args)
    return Jet(y, g, h)


def _einsum(subscripts, *operands, **kw):
    if not isinstance(subscripts, str):
        raise AutodiffError("einsum with interleaved operands is unsupported")
    if _first_jet(operands) is None:
        return np.einsum(subscripts, *operands, **kw)
    ins, out = _einsum_parse(subscripts, len(operands))
    return _multilinear(ins, out, list(operands))


def _bilinear(kind, ops):
    a, b = ops
    if _first_jet(ops) is None:
        return {"matmul": np.matmul, "dot": np.dot, "inner": np.inner, "outer": np.outer,
                "vdot": np.vdot}[kind](a, b)
    na, nb = np.ndim(_val(a)), np.ndim(_val(b))
    if kind == "outer":
        return _multilinear(["i", "j"], "ij", [_ravel(a), _ravel(b)])
    if kind == "vdot":
        return _multilinear(["i", "i"], "", [_ravel(a), _ravel(b)])
    if na == 0 or nb == 0:
        return np.multiply(a, b)
    if kind == "inner":
        if na > 2 or nb > 2:
            raise AutodiffError("inner supports up to 2-D operands")
        if na == 1 and nb == 1:
            return _multilinear(["i", "i"], "", [a, b])
        sa = "ij" if na == 2 else "j"
        sb = "kj" if nb == 2 else "j"
        out = ("i" if na == 2 else "") + ("k" if nb == 2 else "")
        return _multilinear([sa, sb], out, [a, b])
    if kind == "dot" and na > 2:
        if nb == 1:
            return _multilinear(["...j", "j"], "...", [a, b])
        raise AutodiffError("dot with N-D x M-D operands is unsupported; use einsum")
    if na == 1 and nb == 1:
        return _multilinear(["i", "i"], "", [a, b])
    if na == 2 and nb == 1:
        return _multilinear(["ij", "j"], "i", [a, b])
    if na == 1 and nb == 2:
        return _multilinear(["j", "jk"], "k", [a, b])
    if na == 2 and nb == 2:
        return _multilinear(["ij", "jk"], "ik", [a, b])
    if kind == "matmul":
        sa = "...ij" if na >= 2 else "j"
        sb = "...jk" if nb >= 2 else "j"
        out = "..." + ("i" if na >= 2 else "") + ("k" if nb >= 2 else "")
        return _multilinear([sa, sb], out, [a, b])
    raise AutodiffError("unsupported operand dimensions for dot")


def _dot(a, b, out=None):
    return _bilinear("dot", (a, b))


def _inner(a, b):
    return _bilinear("inner", (a, b))


def _outer_fn(a, b, out=None):
    return _bilinear("outer", (a, b))


def _vdot(a, b):
    return _bilinear("vdot", (a, b))


def _batch_first1(g):
    return np.moveaxis(g, -1, 0)


def _batch_back1(g):
    return np.moveaxis(g, 0, -1)


def _batch_first2(h):
    return np.moveaxis(h, (-2, -1), (0, 1))


def _batch_back2(h):
    return np.moveaxis(h, (0, 1), (-2, -1))


def _solve(a, b):
    ref = _first_jet([a, b])
    if ref is None:
        return np.linalg.solve(a, b)
    ja, jb = isinstance(a, Jet), isinstance(b, Jet)
    A, B = _val(a), _val(b)
    if A.ndim != 2:
        raise AutodiffError("solve supports a single 2-D matrix")
    vec = B.ndim == 1
    Bm = B[:, None] if vec else B
    m, r = Bm.shape
    K = ref.g.shape[-1]
    X = np.linalg.inv(A)
    x = X @ Bm
    A1 = _batch_first1(a.g) if ja else np.zeros((K, m, m))
    b1 = _batch_first1(b.g.reshape(m, r, K)) if jb else np.zeros((K, m, r))
    x1 = np.einsum("ij,kjr->kir", X, b1 - np.einsum("kij,jr->kir", A1, x))
    g = _batch_back1(x1)
    h = None
    if ref.h is not None:
        A2 = _batch_first2(a.h) if ja else np.zeros((K, K, m, m))
        b2 = _batch_first2(b.h.reshape(m, r, K, K)) if jb else np.zeros((K, K, m, r))
        t = (b2 - np.einsum("klij,jr->klir", A2, x)
             - np.einsum("kij,ljr->klir", A1, x1) - np.einsum("lij,kjr->klir", A1, x1))
        h = _batch_back2(np.einsum("ij,kljr->klir", X, t))
    if vec:
        x = x[:, 0]
        g = g[:, 0, :]
        h = None if h is None else h[:, 0, :, :]
    return Jet(x, g, h)


def _inv(a):
    if not isinstance(a, Jet):
        return np.linalg.inv(a)
    A = a.val
    if A.ndim != 2:
        raise AutodiffError("inv supports a single 2-D matrix")
    X = np.linalg.inv(A)
    A1 = _batch_first1(a.g)
    X1 = -(X @ A1 @ X)
    h = None
    if a.h is not None:
        A2 = _batch_first2(a.h)
        t = A1[:, None] @ X @ A1[None, :]
        X2 = X @ (t + np.swapaxes(t, 0, 1) - A2) @ X
        h = _batch_back2(X2)
    return Jet(X, _batch_back1(X1), h)


def _slogdet(a):
    if not isinstance(a, Jet):
        return np.linalg.slogdet(a)
    A = a.val
    if A.ndim != 2:
        raise AutodiffError("slogdet supports a single 2-D matrix")
    sign, ld = np.linalg.slogdet(A)
    X = np.linalg.inv(A)
    A1 = _batch_first1(a.g)
    g = np.einsum("ij,kji->k", X, A1)
    h = None
    if a.h is not None:
        A2 = _batch_first2(a.h)
        h = (np.einsum("ij,klji->kl", X, A2)
             - np.einsum("ab,kbc,cd,lda->kl", X, A1, X, A1))
    return sign, Jet(ld, g, h)


def _det(a):
    if not isinstance(a, Jet):
        return np.linalg.det(a)
    sign, ld = _slogdet(a)
    return sign * np.exp(ld)


def _cholesky(a, **kw):
    if not isinstance(a, Jet):
        return np.linalg.cholesky(a, **kw)
    if a.h is not None:
        raise _FirstOrderOnly("cholesky has a first-order rule only")
    A = a.val
    if A.ndim != 2:
        raise AutodiffError("cholesky supports a single 2-D matrix")
    L = np.linalg.cholesky(A)
    Li = np.linalg.inv(L)
    A1 = _batch_first1(a.g)
    P = Li @ A1 @ Li.T
    Phi = np.tril(P, -1) + 0.5 * np.einsum("kii->ki", P)[:, :, None] * np.eye(P.shape[-1])
    L1 = L @ Phi
    return Jet(L, _batch_back1(L1), None)


def _shape_fn(a):
    return np.shape(_val(a))


def _ndim_fn(a):
    return np.ndim(_val(a))


def _size_fn(a, axis=None):
    return np.size(_val(a), axis)


_FUNCS = {
    np.sum: _sum, np.mean: _mean, np.var: _var, np.std: _std, np.cumsum: _cumsum, np.diff: _diff,
    np.prod: _prod, np.trace: _trace, np.reshape: _reshape, np.ravel: _ravel,
    np.squeeze: _squeeze, np.expand_dims: _expand_dims, np.atleast_1d: _atleast(1),
    np.atleast_2d: _atleast(2), np.broadcast_to: _broadcast_to, np.transpose: _transpose,
    np.swapaxes: _swapaxes, np.moveaxis: _moveaxis, np.flip: _flip, np.repeat: _repeat,
    np.tile: _tile, np.take: _take, np.diag: _diag, np.diagonal: _diagonal,
    np.triu: _tri(np.triu), np.tril: _tri(np.tril), np.concatenate: _concatenate,
    np.stack: _stack, np.hstack: _hstack, np.vstack: _vstack, np.column_stack: _column_stack,
    np.where: _where, np.clip: _clip, np.sort: _sort,
    np.max: _extreme(np.max, np.argmax), np.amax: _extreme(np.max, np.argmax),
    np.min: _extreme(np.min, np.argmin), np.amin: _extreme(np.min, np.argmin),
    np.linalg.norm: _norm, np.argmax: _plain_fn(np.argmax), np.argmin: _plain_fn(np.argmin),
    np.argsort: _plain_fn(np.argsort), np.any: _plain_fn(np.any), np.all: _plain_fn(np.all),
    np.zeros_like: _like(np.zeros_like), np.ones_like: _like(np.ones_like),
    np.empty_like: _like(np.zeros_like), np.shape: _shape_fn, np.ndim: _ndim_fn,
    np.size: _size_fn, np.dot: _dot, np.inner: _inner, np.outer: _outer_fn, np.vdot: _vdot,
    np.einsum: _einsum, np.linalg.solve: _solve, np.linalg.inv: _inv,
    np.linalg.slogdet: _slogdet, np.linalg.det: _det, np.linalg.cholesky: _cholesky,
    np.copy: lambda a, *args, **kw: a.copy() if isinstance(a, Jet) else np.copy(a),
}


for _name, _fn in (("amax", _extreme(np.max, np.argmax)), ("amin", _extreme(np.min, np.argmin))):
    if hasattr(np, _name):
        _FUNCS[getattr(np, _name)] = _fn


def autodiff_status(thunk):
    """Run ``thunk()``: ``("ok", result)``, ``("unsupported", None)`` when the function cannot be
    differentiated by jets, or ``("domain", None)`` when it failed numerically at this point."""
    try:
        return "ok", thunk()
    except AutodiffError:
        return "unsupported", None
    except (ValueError, FloatingPointError, ArithmeticError):
        return "domain", None
    except (TypeError, AttributeError, IndexError, KeyError, NotImplementedError):
        return "unsupported", None


def _seed(x, second):
    x0 = np.asarray(x, dtype=float)
    n = x0.size
    g = np.eye(n).reshape(x0.shape + (n,))
    h = np.zeros(x0.shape + (n, n)) if second else None
    return Jet(x0, g, h), n


def _call(f, x, args, second):
    jx, n = _seed(x, second)
    out = f(jx, *args)
    return out, n


def value_and_grad(f, x, *args):
    """``(f(x), grad f(x))`` for a scalar-valued ``f`` written with NumPy/SciPy.special ops."""
    out, n = _call(f, x, args, False)
    shape = np.shape(x)
    if isinstance(out, Jet):
        if out.val.size != 1:
            raise AutodiffError("value_and_grad needs a scalar-valued function")
        return float(out.val.reshape(())), out.g.reshape(n).reshape(shape)
    arr = np.asarray(out, dtype=float)
    if arr.size != 1:
        raise AutodiffError("value_and_grad needs a scalar-valued function")
    return float(arr.reshape(())), np.zeros(shape)


def grad(f, x, *args):
    return value_and_grad(f, x, *args)[1]


def jacobian(f, x, *args):
    """Jacobian ``(m, n)`` of a vector-valued ``f``; a scalar output gives shape ``(n,)``."""
    out, n = _call(f, x, args, False)
    if isinstance(out, Jet):
        if out.val.ndim == 0:
            return out.g.reshape(n)
        return out.g.reshape(-1, n)
    arr = np.asarray(out, dtype=float)
    return np.zeros(n) if arr.ndim == 0 else np.zeros((arr.size, n))


def hessian(f, x, *args, fallback=True):
    """Symmetrised Hessian of a scalar-valued ``f``; falls back to differencing the autodiff
    gradient when an operation (Cholesky) has no second-order rule."""
    x0 = np.asarray(x, dtype=float)
    n = x0.size
    try:
        out, _ = _call(f, x0, args, True)
    except _FirstOrderOnly:
        if not fallback:
            raise
        return _hessian_of_grad(f, x0, args)
    if not isinstance(out, Jet):
        return np.zeros((n, n))
    if out.val.size != 1:
        raise AutodiffError("hessian needs a scalar-valued function")
    H = out.h.reshape(n, n)
    return 0.5 * (H + H.T)


def try_jacobian(f, x, *args):
    """Autodiff Jacobian as an ``(m, n)`` array, or ``None`` if ``f`` cannot be traced."""
    x = np.asarray(x, dtype=float)
    status, J = autodiff_status(lambda: jacobian(f, x, *args))
    if status == "ok" and np.all(np.isfinite(J)):
        return np.asarray(J).reshape(-1, x.size)
    return None


def try_hessian(f, x, *args):
    """Autodiff Hessian of a scalar function, or ``None`` if ``f`` cannot be traced."""
    status, H = autodiff_status(lambda: hessian(f, x, *args))
    if status == "ok" and np.all(np.isfinite(H)):
        return H
    return None


def _hessian_of_grad(f, x0, args):
    n = x0.size
    H = np.empty((n, n))
    flat = x0.ravel()
    steps = 1e-5 * np.maximum(1.0, np.abs(flat))
    for i in range(n):
        d = np.zeros(n)
        d[i] = steps[i]
        gp = grad(f, (flat + d).reshape(x0.shape), *args).ravel()
        gm = grad(f, (flat - d).reshape(x0.shape), *args).ravel()
        H[:, i] = (gp - gm) / (2.0 * steps[i])
    return 0.5 * (H + H.T)


def as_float_or_jet(x):
    """``x`` unchanged if it is a Jet, else a float ndarray."""
    return x if isinstance(x, Jet) else np.asarray(x, dtype=float)
