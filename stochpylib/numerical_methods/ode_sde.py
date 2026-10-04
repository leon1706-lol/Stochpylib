"""ODE initial-value-problem solvers (explicit Euler through embedded Runge-Kutta,
multistep Adams-Bashforth, implicit variable-step/variable-order BDF) and SDE path solvers
(Euler-Maruyama, Milstein with diagonal, commutative or general noise).

Every ODE solver's ``.solve(f, t_span, y0, ...)`` returns an
:class:`~stochpylib.numerical_methods._result.ODESolution`; every SDE solver's
``.solve(t_span, x0, ...)`` returns an
:class:`~stochpylib.numerical_methods._result.SDESolution`.
"""

import warnings

import numpy as np

from stochpylib import _autodiff
from stochpylib.numerical_methods._common import _numeric_jacobian
from stochpylib.numerical_methods._result import ODESolution, SDESolution
from stochpylib._rng import as_generator as _rng

__all__ = [
    "EulerMethod", "RungeKutta4", "DormandPrince", "Adams_Bashforth", "BDF",
    "Euler_Maruyama_SDE", "Milstein_SDE",
]


def _wrap_f(f, args):
    def g(t, y):
        return np.atleast_1d(np.asarray(f(t, y, *args), dtype=float))
    return g


def _y0_array(y0):
    y0 = np.atleast_1d(np.asarray(y0, dtype=float))
    return y0


class EulerMethod:
    """Explicit (forward) Euler: strong/local order 1."""

    def solve(self, f, t_span, y0, h=None, n_steps=None, t_eval=None, args=()):
        t0, tf = float(t_span[0]), float(t_span[1])
        n = n_steps if n_steps is not None else (int(round((tf - t0) / h)) if h else 100)
        g = _wrap_f(f, args)
        y0a = _y0_array(y0)
        t = np.linspace(t0, tf, n + 1)
        y = np.empty((n + 1, len(y0a)))
        y[0] = y0a
        n_evals = 0
        for i in range(n):
            dt = t[i + 1] - t[i]
            y[i + 1] = y[i] + dt * g(t[i], y[i])
            n_evals += 1
        sol = ODESolution(t=t, y=y, method="euler", n_evals=n_evals, n_steps=n, success=True)
        return _apply_t_eval(sol, t_eval)

    def __repr__(self):
        return "EulerMethod()"


class RungeKutta4:
    """Classic 4th-order Runge-Kutta (fixed step)."""

    def __init__(self, tableau=None):
        self.tableau = tableau

    def solve(self, f, t_span, y0, h=None, n_steps=None, t_eval=None, args=()):
        t0, tf = float(t_span[0]), float(t_span[1])
        n = n_steps if n_steps is not None else (int(round((tf - t0) / h)) if h else 100)
        g = _wrap_f(f, args)
        y0a = _y0_array(y0)
        t = np.linspace(t0, tf, n + 1)
        y = np.empty((n + 1, len(y0a)))
        y[0] = y0a
        n_evals = 0
        if self.tableau is None:
            for i in range(n):
                dt = t[i + 1] - t[i]
                ti, yi = t[i], y[i]
                k1 = g(ti, yi)
                k2 = g(ti + dt / 2, yi + dt / 2 * k1)
                k3 = g(ti + dt / 2, yi + dt / 2 * k2)
                k4 = g(ti + dt, yi + dt * k3)
                y[i + 1] = yi + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                n_evals += 4
        else:
            A, b, c = self.tableau
            s = len(b)
            for i in range(n):
                dt = t[i + 1] - t[i]
                ti, yi = t[i], y[i]
                ks = []
                for j in range(s):
                    yj = yi + dt * sum(A[j][l] * ks[l] for l in range(j)) if j > 0 else yi
                    ks.append(g(ti + c[j] * dt, yj))
                    n_evals += 1
                y[i + 1] = yi + dt * sum(b[j] * ks[j] for j in range(s))
        sol = ODESolution(t=t, y=y, method="rk4", n_evals=n_evals, n_steps=n, success=True)
        return _apply_t_eval(sol, t_eval)

    def __repr__(self):
        return "RungeKutta4()"


class DormandPrince:
    """Embedded RK5(4)7FM (Dormand-Prince) with adaptive step control (FSAL) and the method's own
    5th-order continuous extension as dense output (``sol(t)``, also after a ``t_eval`` re-grid).
    """

    _C = np.array([0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1, 1])
    _A = [
        [],
        [1 / 5],
        [3 / 40, 9 / 40],
        [44 / 45, -56 / 15, 32 / 9],
        [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729],
        [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
        [35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84],
    ]
    _B5 = np.array([35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84, 0])
    _B4 = np.array([5179 / 57600, 0, 7571 / 16695, 393 / 640, -92097 / 339200,
                    187 / 2100, 1 / 40])

    def __init__(self, rtol=1e-6, atol=1e-9, h0=None, h_min=1e-12, h_max=np.inf,
                max_steps=100_000):
        self.rtol = float(rtol)
        self.atol = float(atol)
        self.h0 = h0
        self.h_min = float(h_min)
        self.h_max = float(h_max)
        self.max_steps = int(max_steps)

    def solve(self, f, t_span, y0, t_eval=None, args=()):
        t0, tf = float(t_span[0]), float(t_span[1])
        g = _wrap_f(f, args)
        y = _y0_array(y0)
        direction = 1.0 if tf >= t0 else -1.0
        f0 = g(t0, y)
        n_evals = 1
        h = self.h0 if self.h0 is not None else _initial_step(g, t0, y, f0, direction, self.rtol, self.atol)
        h = direction * abs(h)
        ts, ys, dys, stage_list = [t0], [y.copy()], [f0.copy()], []
        t, fk = t0, f0
        steps = 0
        success = True
        message = ""
        while (direction > 0 and t < tf - 1e-14) or (direction < 0 and t > tf + 1e-14):
            if steps >= self.max_steps:
                success, message = False, "max_steps exceeded"
                break
            if abs(h) < self.h_min:
                success, message = False, "step size underflow"
                break
            if (direction > 0 and t + h > tf) or (direction < 0 and t + h < tf):
                h = tf - t
            ks = [fk]
            for i in range(1, 7):
                yi = y + h * sum(self._A[i][j] * ks[j] for j in range(i))
                ks.append(g(t + self._C[i] * h, yi))
                n_evals += 1
            y5 = y + h * sum(self._B5[j] * ks[j] for j in range(7))
            y4 = y + h * sum(self._B4[j] * ks[j] for j in range(7))
            err = y5 - y4
            scale = self.atol + self.rtol * np.maximum(np.abs(y), np.abs(y5))
            err_norm = np.sqrt(np.mean((err / scale) ** 2))
            if err_norm <= 1.0 or abs(h) <= self.h_min:
                t = t + h
                y = y5
                fk = g(t, y)  # FSAL: reuse as k1 of next step (still counted)
                n_evals += 1
                ts.append(t)
                ys.append(y.copy())
                dys.append(fk.copy())
                stage_list.append(np.array(ks))
                steps += 1
                factor = 5.0 if err_norm < 1e-300 else min(5.0, max(0.2, 0.9 * err_norm ** (-0.2)))
            else:
                factor = max(0.2, 0.9 * err_norm ** (-0.2))
            h = h * factor
            if abs(h) > self.h_max:
                h = direction * self.h_max
        t_arr = np.array(ts)
        y_arr = np.array(ys)
        dy_arr = np.array(dys)
        sol = ODESolution(t=t_arr, y=y_arr, dy=dy_arr, method="dormand_prince",
                          n_evals=n_evals, n_steps=steps, success=success, message=message,
                          stages=np.array(stage_list) if stage_list else None)
        return _apply_t_eval(sol, t_eval)

    def __repr__(self):
        return f"DormandPrince(rtol={self.rtol}, atol={self.atol})"


def _initial_step(g, t0, y0, f0, direction, rtol, atol):
    """Hairer-Norsett-Wanner initial step-size heuristic (Hairer & Wanner II.4)."""
    scale = atol + rtol * np.abs(y0)
    d0 = np.sqrt(np.mean((y0 / scale) ** 2)) if np.any(scale > 0) else 0.0
    d1 = np.sqrt(np.mean((f0 / scale) ** 2)) if np.any(scale > 0) else 0.0
    h0 = 1e-6 if d0 < 1e-5 or d1 < 1e-5 else 0.01 * d0 / d1
    y1 = y0 + direction * h0 * f0
    f1 = g(t0 + direction * h0, y1)
    d2 = np.sqrt(np.mean(((f1 - f0) / scale) ** 2)) / h0 if np.any(scale > 0) else 0.0
    h1 = (max(1e-6, h0 * 1e-3) if max(d1, d2) <= 1e-15
         else (0.01 / max(d1, d2)) ** (1.0 / 5))
    return min(100 * h0, h1)


def _apply_t_eval(sol, t_eval):
    """Return a new ODESolution whose grid is exactly ``t_eval`` (dense-output query),
    keeping the original solve's diagnostics. ``ODESolution.__post_init__`` normalizes
    ``y`` back to ``(n, d)`` whether ``sol(t_eval)`` came back 1-D or 2-D.
    """
    if t_eval is None:
        return sol
    t_eval = np.asarray(t_eval, dtype=float)
    y_at = sol(t_eval)
    return ODESolution(t=t_eval, y=y_at, method=sol.method, n_evals=sol.n_evals,
                       n_steps=sol.n_steps, success=sol.success, message=sol.message, dense=sol)


_AB_COEFFS = {
    1: [1.0],
    2: [3 / 2, -1 / 2],
    3: [23 / 12, -16 / 12, 5 / 12],
    4: [55 / 24, -59 / 24, 37 / 24, -9 / 24],
    5: [1901 / 720, -2774 / 720, 2616 / 720, -1274 / 720, 251 / 720],
}
_AM_COEFFS = {
    1: [1.0],
    2: [1 / 2, 1 / 2],
    3: [5 / 12, 8 / 12, -1 / 12],
    4: [9 / 24, 19 / 24, -5 / 24, 1 / 24],
    5: [251 / 720, 646 / 720, -264 / 720, 106 / 720, -19 / 720],
}


class Adams_Bashforth:
    """Explicit Adams-Bashforth (orders 1-5), RK4-started; optional PECE corrector
    (Adams-Bashforth-Moulton) of the same order.
    """

    def __init__(self, order=4, corrector=False):
        if order not in _AB_COEFFS:
            raise ValueError("order must be in 1..5")
        self.order = int(order)
        self.corrector = bool(corrector)

    def solve(self, f, t_span, y0, h=None, n_steps=None, t_eval=None, args=()):
        t0, tf = float(t_span[0]), float(t_span[1])
        n = n_steps if n_steps is not None else (int(round((tf - t0) / h)) if h else 100)
        g = _wrap_f(f, args)
        y0a = _y0_array(y0)
        t = np.linspace(t0, tf, n + 1)
        y = np.empty((n + 1, len(y0a)))
        y[0] = y0a
        p = self.order
        n_evals = 0
        f_hist = []
        rk4 = RungeKutta4()
        start = min(p - 1, n)
        for i in range(start):
            dt = t[i + 1] - t[i]
            ti, yi = t[i], y[i]
            k1 = g(ti, yi)
            k2 = g(ti + dt / 2, yi + dt / 2 * k1)
            k3 = g(ti + dt / 2, yi + dt / 2 * k2)
            k4 = g(ti + dt, yi + dt * k3)
            y[i + 1] = yi + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            f_hist.append(k1)
            n_evals += 4
        if start < n:
            f_hist.append(g(t[start], y[start]))
            n_evals += 1
        coeffs = _AB_COEFFS[p]
        for i in range(start, n):
            dt = t[i + 1] - t[i]
            recent = f_hist[-p:][::-1]
            pred = y[i] + dt * sum(c * fk for c, fk in zip(coeffs, recent))
            if self.corrector:
                f_pred = g(t[i + 1], pred)
                n_evals += 1
                am = _AM_COEFFS[p]
                hist_for_corr = [f_pred] + recent[:p - 1]
                pred = y[i] + dt * sum(c * fk for c, fk in zip(am, hist_for_corr))
            y[i + 1] = pred
            f_hist.append(g(t[i + 1], y[i + 1]))
            n_evals += 1
        sol = ODESolution(t=t, y=y, method=f"adams_bashforth{p}{'_moulton' if self.corrector else ''}",
                          n_evals=n_evals, n_steps=n, success=True)
        return _apply_t_eval(sol, t_eval)

    def __repr__(self):
        return f"Adams_Bashforth(order={self.order}, corrector={self.corrector})"


_BDF_COEFFS = {
    # alpha coefficients for y_{n+1} - sum(alpha_j * y_{n+1-j}) = h*beta*f, most-recent-first
    1: {"alpha": [1.0], "beta": 1.0},
    2: {"alpha": [4 / 3, -1 / 3], "beta": 2 / 3},
    3: {"alpha": [18 / 11, -9 / 11, 2 / 11], "beta": 6 / 11},
    4: {"alpha": [48 / 25, -36 / 25, 16 / 25, -3 / 25], "beta": 12 / 25},
    5: {"alpha": [300 / 137, -300 / 137, 200 / 137, -75 / 137, 12 / 137], "beta": 60 / 137},
}


def _bdf_weights(nodes):
    """Derivative weights ``c_j = L_j'(nodes[0])`` of the Lagrange basis on arbitrary ``nodes``: the
    variable-step BDF formula ``sum_j c_j y_j = f(t_new, y_new)`` with ``nodes[0] = t_new``."""
    n = len(nodes)
    c = np.zeros(n)
    for j in range(n):
        if j == 0:
            c[0] = sum(1.0 / (nodes[0] - nodes[k]) for k in range(1, n))
        else:
            num = np.prod([nodes[0] - nodes[k] for k in range(n) if k not in (0, j)])
            den = np.prod([nodes[j] - nodes[k] for k in range(n) if k != j])
            c[j] = num / den
    return c


def _lagrange_extrapolate(nodes, values, t):
    out = np.zeros_like(values[0])
    for j in range(len(nodes)):
        w = np.prod([(t - nodes[k]) / (nodes[j] - nodes[k]) for k in range(len(nodes)) if k != j])
        out = out + w * values[j]
    return out


class BDF:
    """Implicit backward differentiation formulas, orders 1-5, with Newton correctors.

    **Adaptive** (default, when neither ``h`` nor ``n_steps`` is given): variable step size *and*
    order. The step formula is the variable-step BDF of order ``q`` (Lagrange-differentiation weights on the
    actual previous nodes), the predictor extrapolates the interpolating polynomial, the local error is
    estimated by the Milne device ``(y_corrector - y_predictor) / (q + 1)`` in the weighted RMS norm
    ``atol + rtol |y|``, the step is rescaled by ``0.9 err^(-1/(q+1))`` (clipped to ``[0.2, 5]``) and
    the order ramps up from 1 to ``order`` as history accumulates. A singular or non-converging Newton
    iteration halves the step; if the step collapses below ``h_min`` the solve stops with
    ``success=False`` and a message. **Fixed step** (``h`` or ``n_steps`` given): the classical constant-step
    formulas (order ramped during startup), as before. ``jac`` is an optional ``jac(t, y)`` Jacobian;
    otherwise exact autodiff, then finite differences.
    """

    def __init__(self, order=2, newton_tol=1e-10, max_newton=20, jac=None, rtol=1e-6, atol=1e-9,
                 h0=None, h_min=1e-12, h_max=np.inf, max_steps=100_000):
        if order not in _BDF_COEFFS:
            raise ValueError("order must be in 1..5")
        self.order = int(order)
        self.newton_tol = float(newton_tol)
        self.max_newton = int(max_newton)
        self.jac = jac
        self.rtol, self.atol = float(rtol), float(atol)
        self.h0, self.h_min, self.h_max = h0, float(h_min), float(h_max)
        self.max_steps = int(max_steps)

    def _jacobian_f(self, f, g, t, y, args, d):
        if self.jac is not None:
            return np.asarray(self.jac(t, y, *args), dtype=float)
        Jad = _autodiff.try_jacobian(lambda z: f(t, z, *args), y)
        return Jad if Jad is not None else _numeric_jacobian(lambda z: g(t, z), y)

    def solve(self, f, t_span, y0, h=None, n_steps=None, t_eval=None, args=()):
        if h is None and n_steps is None:
            return self._solve_adaptive(f, t_span, y0, t_eval, args)
        t0, tf = float(t_span[0]), float(t_span[1])
        n = n_steps if n_steps is not None else (int(round((tf - t0) / h)) if h else 100)
        g = _wrap_f(f, args)
        y0a = _y0_array(y0)
        t = np.linspace(t0, tf, n + 1)
        d = len(y0a)
        y = np.empty((n + 1, d))
        y[0] = y0a
        n_evals = 0
        success, message = True, ""
        for i in range(n):
            dt = t[i + 1] - t[i]
            cur_order = min(self.order, i + 1)
            spec = _BDF_COEFFS[cur_order]
            hist = y[max(0, i - cur_order + 1):i + 1][::-1]
            rhs_const = sum(a * hk for a, hk in zip(spec["alpha"], hist))
            beta = spec["beta"]
            t_new = t[i + 1]
            y_guess = y[i].copy()

            def G(yv):
                return yv - beta * dt * g(t_new, yv) - rhs_const

            def J(yv):
                if self.jac is not None:
                    return np.asarray(self.jac(t_new, yv, *args), dtype=float) * (-beta * dt) + np.eye(d)
                Jad = _autodiff.try_jacobian(
                    lambda z: z - beta * dt * f(t_new, z, *args) - rhs_const, yv)
                return Jad if Jad is not None else _numeric_jacobian(lambda z: G(z), yv)

            yv = y_guess
            converged = False
            for _ in range(self.max_newton):
                Gv = G(yv)
                n_evals += 1
                if np.linalg.norm(Gv) < self.newton_tol:
                    converged = True
                    break
                Jv = J(yv)
                n_evals += d if self.jac is None else 0
                try:
                    step = np.linalg.solve(Jv, -Gv)
                except np.linalg.LinAlgError:
                    success, message = False, f"singular Newton matrix at t = {t_new:.6g}"
                    break
                yv = yv + step
            else:
                converged = np.linalg.norm(G(yv)) < 1e3 * self.newton_tol
            if not success:
                y[i + 1:] = yv
                break
            if not converged and not np.all(np.isfinite(yv)):
                success, message = False, f"Newton iteration diverged at t = {t_new:.6g}"
                y[i + 1:] = yv
                break
            y[i + 1] = yv
        sol = ODESolution(t=t, y=y, method=f"bdf{self.order}", n_evals=n_evals,
                          n_steps=n, success=success, message=message)
        return _apply_t_eval(sol, t_eval)

    def _solve_adaptive(self, f, t_span, y0, t_eval, args):
        t0, tf = float(t_span[0]), float(t_span[1])
        g = _wrap_f(f, args)
        y = _y0_array(y0)
        d = len(y)
        direction = 1.0 if tf >= t0 else -1.0
        f0 = g(t0, y)
        n_evals = 1
        h = self.h0 if self.h0 is not None else _initial_step(g, t0, y, f0, direction, self.rtol, self.atol)
        h = direction * min(abs(h), self.h_max)
        ts, ys, dys = [t0], [y.copy()], [f0.copy()]
        t = t0
        order = 1
        steps_at_order = 0
        n_accepted = 0
        success, message = True, ""
        consecutive_failures = 0
        while (direction > 0 and t < tf - 1e-14 * max(1.0, abs(tf))) or \
                (direction < 0 and t > tf + 1e-14 * max(1.0, abs(tf))):
            if n_accepted >= self.max_steps:
                success, message = False, "max_steps exceeded"
                break
            if abs(h) < self.h_min:
                success, message = False, f"step size underflow at t = {t:.6g}"
                break
            if (direction > 0 and t + h > tf) or (direction < 0 and t + h < tf):
                h = tf - t
            q = min(order, len(ts))
            t_new = t + h
            nodes = [t_new] + [ts[-1 - k] for k in range(q)]
            hist = [ys[-1 - k] for k in range(q)]
            c = _bdf_weights(nodes)
            pred_nodes = [ts[-1 - k] for k in range(min(q + 1, len(ts)))]
            pred_vals = [ys[-1 - k] for k in range(min(q + 1, len(ts)))]
            y_pred = _lagrange_extrapolate(pred_nodes, pred_vals, t_new) if len(pred_nodes) > 1 \
                else ys[-1] + h * dys[-1]
            rhs_const = sum(cj * hk for cj, hk in zip(c[1:], hist))
            yv = y_pred.copy()
            converged, singular = False, False
            Jf = self._jacobian_f(f, g, t_new, yv, args, d)
            n_evals += 0 if self.jac is not None else d
            M = c[0] * np.eye(d) - Jf
            for _ in range(self.max_newton):
                resid = c[0] * yv + rhs_const - g(t_new, yv)
                n_evals += 1
                try:
                    dy = np.linalg.solve(M, resid)
                except np.linalg.LinAlgError:
                    singular = True
                    break
                yv = yv - dy
                if np.sqrt(np.mean((dy / (self.atol + self.rtol * np.abs(yv))) ** 2)) < 1e-2:
                    converged = True
                    break
            if singular or not converged or not np.all(np.isfinite(yv)):
                consecutive_failures += 1
                if consecutive_failures > 30:
                    success, message = False, f"Newton iteration failed at t = {t:.6g}"
                    break
                h *= 0.25
                continue
            err = (yv - y_pred) / (q + 1)
            scale = self.atol + self.rtol * np.maximum(np.abs(ys[-1]), np.abs(yv))
            err_norm = float(np.sqrt(np.mean((err / scale) ** 2)))
            if err_norm <= 1.0 or abs(h) <= self.h_min:
                consecutive_failures = 0
                t, y = t_new, yv
                fv = g(t, y)
                n_evals += 1
                ts.append(t)
                ys.append(y.copy())
                dys.append(fv.copy())
                n_accepted += 1
                steps_at_order += 1
                if order < self.order and steps_at_order >= order + 2:
                    order += 1
                    steps_at_order = 0
                factor = 5.0 if err_norm < 1e-300 else min(5.0, max(0.2, 0.9 * err_norm ** (-1.0 / (q + 1))))
            else:
                factor = max(0.2, 0.9 * err_norm ** (-1.0 / (q + 1)))
                if order > 1 and factor < 0.5:
                    order -= 1
                    steps_at_order = 0
            h *= factor
            if abs(h) > self.h_max:
                h = direction * self.h_max
        sol = ODESolution(t=np.array(ts), y=np.array(ys), dy=np.array(dys), method=f"bdf{self.order}",
                          n_evals=n_evals, n_steps=n_accepted, success=success, message=message)
        return _apply_t_eval(sol, t_eval)

    def __repr__(self):
        return f"BDF(order={self.order})"


def _brownian_increments(n_paths, n_steps, dt, m, rng, brownian=None):
    if brownian is not None:
        return brownian
    return rng.standard_normal((n_paths, n_steps, m)) * np.sqrt(dt)


class Euler_Maruyama_SDE:
    """Euler-Maruyama SDE path solver: strong order 0.5.

    ``drift(t, x)`` and ``diffusion(t, x)`` are called with ``x`` of shape
    ``(n_paths, d)`` and must broadcast over the path axis. ``noise='diagonal'``:
    ``diffusion`` returns ``(n_paths, d)``, multiplied elementwise by scalar-per-dimension
    Brownian increments (``m = d``). ``noise='general'``: ``diffusion`` returns
    ``(n_paths, d, m)`` and the update uses ``einsum('pdm,pm->pd')``.
    """

    def __init__(self, drift, diffusion, noise="diagonal", n_brownian=None):
        if noise not in ("diagonal", "general"):
            raise ValueError("noise must be 'diagonal' or 'general'")
        self.drift = drift
        self.diffusion = diffusion
        self.noise = noise
        self.n_brownian = n_brownian

    def solve(self, t_span, x0, n_steps=100, n_paths=1, random_state=None, brownian=None):
        rng = _rng(random_state)
        t0, tf = float(t_span[0]), float(t_span[1])
        dt = (tf - t0) / n_steps
        x0a = np.atleast_1d(np.asarray(x0, dtype=float))
        d = len(x0a)
        m = self.n_brownian if self.n_brownian is not None else d
        x = np.tile(x0a, (n_paths, 1))
        paths = np.empty((n_paths, n_steps + 1, d))
        paths[:, 0, :] = x
        dW = _brownian_increments(n_paths, n_steps, dt, m, rng, brownian)
        t = t0
        for i in range(n_steps):
            a = np.atleast_2d(np.asarray(self.drift(t, x), dtype=float))
            b = np.asarray(self.diffusion(t, x), dtype=float)
            if self.noise == "diagonal":
                x = x + a * dt + b * dW[:, i, :]
            else:
                x = x + a * dt + np.einsum("pdm,pm->pd", b, dW[:, i, :])
            paths[:, i + 1, :] = x
            t += dt
        t_grid = np.linspace(t0, tf, n_steps + 1)
        return SDESolution(t=t_grid, paths=paths, method="euler_maruyama_sde", brownian=dW)

    def __repr__(self):
        return f"Euler_Maruyama_SDE(noise={self.noise!r})"


class Milstein_SDE:
    """Milstein SDE path solver, strong order 1.0 for diagonal, commutative *and* general noise.

    ``noise="diagonal"`` (default): one Brownian motion per state, ``diffusion`` returns ``(n_paths, d)``
    and ``diffusion_dx`` ``d b_i / d x_i`` (finite differences otherwise). ``noise="commutative"`` /
    ``"general"``: ``diffusion`` returns ``(n_paths, d, m)`` for ``m`` Brownian motions (``n_brownian``);
    the scheme adds ``sum_{j1,j2} (L^{j1} b^{j2}) I_{j1 j2}`` with ``L^{j} b^{k}_i = sum_l b_{l j}
    d b_{i k} / d x_l`` and the double integrals ``I``; ``diffusion_dx`` may return ``d b_{i j} / d x_l`` of shape
    ``(n_paths, d, m, d)`` (finite differences otherwise). For commutative noise
    ``L^{j1} b^{j2} = L^{j2} b^{j1}``, so ``I_{j1 j2} = dW_{j1} dW_{j2} / 2`` suffices (a ``RuntimeWarning`` is
    raised if the commutator is non-zero at ``x0``). For general noise the Levy areas ``A_{j1 j2}`` are needed:
    pass ``brownian`` at a *finer* resolution (an integer multiple of ``n_steps``) and the areas of
    the sub-increments are aggregated exactly; otherwise they are simulated by the truncated
    Kloeden-Platen-Wright series with ``levy_terms`` terms (default ``ceil(1 / dt)``) including its
    tail correction.
    """

    def __init__(self, drift, diffusion, diffusion_dx=None, fd_eps=1e-6, noise="diagonal",
                 n_brownian=None, levy_terms=None):
        if noise not in ("diagonal", "commutative", "general"):
            raise ValueError("noise must be 'diagonal', 'commutative' or 'general'")
        self.drift = drift
        self.diffusion = diffusion
        self.diffusion_dx = diffusion_dx
        self.fd_eps = float(fd_eps)
        self.noise = noise
        self.n_brownian = n_brownian
        self.levy_terms = levy_terms

    def _dg_dx(self, t, x):
        if self.diffusion_dx is not None:
            return np.asarray(self.diffusion_dx(t, x), dtype=float)
        eps = self.fd_eps
        gp = np.asarray(self.diffusion(t, x + eps), dtype=float)
        gm = np.asarray(self.diffusion(t, x - eps), dtype=float)
        return (gp - gm) / (2 * eps)

    def _db_tensor(self, t, x):
        """``(n_paths, d, m, d)`` array of ``d b_{i j} / d x_l`` (analytic or per-component central differences)."""
        if self.diffusion_dx is not None:
            return np.asarray(self.diffusion_dx(t, x), dtype=float)
        eps = self.fd_eps
        cols = []
        for l in range(x.shape[1]):
            e = np.zeros_like(x)
            e[:, l] = eps
            cols.append((np.asarray(self.diffusion(t, x + e), dtype=float)
                         - np.asarray(self.diffusion(t, x - e), dtype=float)) / (2 * eps))
        return np.stack(cols, axis=-1)

    @staticmethod
    def _fine_levy(dW_fine, factor):
        """Coarse increments and exact discrete Levy areas from fine Brownian increments
        ``(n_paths, n_fine, m)`` aggregated in blocks of ``factor``."""
        n_paths, n_fine, m = dW_fine.shape
        n = n_fine // factor
        blocks = dW_fine.reshape(n_paths, n, factor, m)
        dW = blocks.sum(axis=2)
        prefix = np.cumsum(blocks, axis=2) - blocks
        # A_{j1 j2} = 1/2 sum_k (W_{j1}(t_k) dW_{j2,k} - W_{j2}(t_k) dW_{j1,k})
        A = 0.5 * (np.einsum("pnkj,pnkl->pnjl", prefix, blocks)
                   - np.einsum("pnkj,pnkl->pnlj", prefix, blocks))
        return dW, A

    def _simulated_levy(self, xi, dt, rng):
        """Truncated KPW series for the Levy areas of standard-normal ``xi`` ``(n_paths, m)``."""
        n_paths, m = xi.shape
        R = int(self.levy_terms) if self.levy_terms is not None else int(np.ceil(1.0 / dt))
        r = np.arange(1, R + 1)
        zeta = rng.standard_normal((n_paths, m, R))
        eta = rng.standard_normal((n_paths, m, R))
        mu = rng.standard_normal((n_paths, m))
        coef = 1.0 / (2.0 * np.pi * r)
        series = np.einsum("pjr,r,plr->pjl", zeta, coef, eta)
        A = series - series.transpose(0, 2, 1)
        rho = 1.0 / 12.0 - np.sum(1.0 / r ** 2) / (2.0 * np.pi ** 2)
        tail = -0.5 * np.sqrt(max(rho, 0.0)) * (np.einsum("pj,pl->pjl", mu, xi)
                                                  - np.einsum("pl,pj->pjl", mu, xi))
        return dt * (A + tail)

    def solve(self, t_span, x0, n_steps=100, n_paths=1, random_state=None, brownian=None):
        rng = _rng(random_state)
        t0, tf = float(t_span[0]), float(t_span[1])
        dt = (tf - t0) / n_steps
        x0a = np.atleast_1d(np.asarray(x0, dtype=float))
        d = len(x0a)
        x = np.tile(x0a, (n_paths, 1))
        paths = np.empty((n_paths, n_steps + 1, d))
        paths[:, 0, :] = x
        if self.noise != "diagonal":
            return self._solve_matrix(t0, tf, n_steps, n_paths, rng, brownian, x, paths, d, dt)
        dW = _brownian_increments(n_paths, n_steps, dt, d, rng, brownian)
        t = t0
        for i in range(n_steps):
            a = np.atleast_2d(np.asarray(self.drift(t, x), dtype=float))
            b = np.asarray(self.diffusion(t, x), dtype=float)
            bp = self._dg_dx(t, x)
            dw = dW[:, i, :]
            x = x + a * dt + b * dw + 0.5 * b * bp * (dw ** 2 - dt)
            paths[:, i + 1, :] = x
            t += dt
        t_grid = np.linspace(t0, tf, n_steps + 1)
        return SDESolution(t=t_grid, paths=paths, method="milstein_sde", brownian=dW)

    def _solve_matrix(self, t0, tf, n_steps, n_paths, rng, brownian, x, paths, d, dt):
        m = self.n_brownian if self.n_brownian is not None else (
            brownian.shape[2] if brownian is not None else d)
        levy_exact = None
        if brownian is not None:
            brownian = np.asarray(brownian, dtype=float)
            if brownian.ndim != 3 or brownian.shape[0] != n_paths or brownian.shape[2] != m:
                raise ValueError("brownian must have shape (n_paths, n_increments, m)")
            if brownian.shape[1] % n_steps:
                raise ValueError("brownian's resolution must be an integer multiple of n_steps")
            factor = brownian.shape[1] // n_steps
            if factor > 1 and self.noise == "general":
                dW, levy_exact = self._fine_levy(brownian, factor)
            else:
                dW = brownian.reshape(n_paths, n_steps, factor, m).sum(axis=2)
        else:
            dW = rng.standard_normal((n_paths, n_steps, m)) * np.sqrt(dt)
        t = t0
        eye = np.eye(m, dtype=bool)
        for i in range(n_steps):
            a = np.atleast_2d(np.asarray(self.drift(t, x), dtype=float))
            b = np.asarray(self.diffusion(t, x), dtype=float)
            db = self._db_tensor(t, x)
            dw = dW[:, i, :]
            # LB[p, k, j1, j2] = sum_l b[p, l, j1] * db[p, k, j2, l]
            LB = np.einsum("plj,pkyl->pkjy", b, db)
            if i == 0 and self.noise == "commutative":
                comm = np.max(np.abs(LB - LB.transpose(0, 1, 3, 2)))
                if comm > 1e-6 * max(1.0, float(np.max(np.abs(LB)))):
                    warnings.warn("noise is not commutative at x0 (L^j1 b^j2 != L^j2 b^j1); "
                                  "use noise='general' for strong order 1", RuntimeWarning)
            I = 0.5 * dw[:, :, None] * dw[:, None, :]
            I[:, eye] = 0.5 * (dw ** 2 - dt)
            if self.noise == "general":
                if levy_exact is not None:
                    A = levy_exact[:, i]
                else:
                    A = self._simulated_levy(dw / np.sqrt(dt), dt, rng)
                I = I + A
            x = x + a * dt + np.einsum("pkj,pj->pk", b, dw) + np.einsum("pkjy,pjy->pk", LB, I)
            paths[:, i + 1, :] = x
            t += dt
        t_grid = np.linspace(t0, tf, n_steps + 1)
        return SDESolution(t=t_grid, paths=paths, method=f"milstein_sde_{self.noise}", brownian=dW)

    def __repr__(self):
        return f"Milstein_SDE(noise={self.noise!r})"
