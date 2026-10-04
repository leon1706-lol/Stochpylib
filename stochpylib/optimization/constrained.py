"""Constrained optimization: quadratic penalty, augmented Lagrangian, Lagrangian
relaxation by dual ascent, an active-set solver for linearly constrained quadratics, and a
primal log-barrier interior-point method.

Every class subclasses :class:`~stochpylib.optimization._base.ConstrainedOptimizer` and
takes constraints in the canonical ``{"type": "eq"|"ineq", "fun": ..., "jac": ...}`` form,
with ``"ineq"`` meaning ``fun(x) >= 0`` is feasible -- the same sign convention
``scipy.optimize.minimize(method="SLSQP")`` uses, so the two are directly comparable.
``result_.extras["violation"]`` and ``["feasible"]`` report how well the returned point
actually satisfies the constraints: none of these methods guarantees exact feasibility, and
silently returning an infeasible point would be the worst failure mode here.
"""

import numpy as np

from stochpylib import _autodiff
from stochpylib.optimization._base import ConstrainedOptimizer
from stochpylib.optimization._common import _normalize_bounds, _numeric_jacobian
from stochpylib.optimization._result import OptimizeResult

__all__ = ["LagrangianRelaxation", "PenaltyMethod", "AugmentedLagrangian", "ActiveSet",
           "InteriorPoint"]


def _default_inner():
    from stochpylib.optimization.second_order import LBFGS

    return LBFGS(max_iter=400)


def _relaxed_log(c, delta):
    """``-log(c)``, continued below ``delta`` by its quadratic extrapolation.

    A plain log barrier is ``+inf`` outside the feasible region, so any finite-difference
    gradient taken near the boundary comes back NaN and poisons the inner optimizer. The
    relaxed barrier (Hauser 2003; Feller & Ebenbauer 2017) is C^2 and finite everywhere,
    agrees with ``-log(c)`` wherever ``c > delta``, and grows quadratically outside -- so an
    infeasible trial point is pushed back rather than producing a NaN.
    """
    c = np.asarray(c, dtype=float)
    safe = np.maximum(c, delta)
    k = (c - 2.0 * delta) / delta
    return np.where(c > delta, -np.log(safe), 0.5 * (k * k - 1.0) - np.log(delta))


class PenaltyMethod(ConstrainedOptimizer):
    """Quadratic penalty method: minimize ``f(x) + (mu/2) * ||violation(x)||^2`` for an
    increasing sequence of ``mu``.

    Simple and robust far from the solution, but the subproblem's condition number grows
    like ``mu``, so the last few outer iterations are numerically hard and the returned
    point is only feasible to ``O(1/mu)``. That inexactness is the reason
    :class:`AugmentedLagrangian` exists; use this one when you want the unconstrained
    subproblem to stay a plain smooth minimization.
    """

    method = "penalty"

    def __init__(self, mu0=10.0, mu_factor=10.0, n_outer=12, ctol=1e-6, inner=None,
                 constraints=(), bounds=None, random_state=None):
        self.mu0 = mu0
        self.mu_factor = mu_factor
        self.n_outer = n_outer
        self.ctol = ctol
        self.inner = inner
        self.constraints = constraints
        self.bounds = bounds
        self.random_state = random_state

    def _minimize(self, obj, x0, rng):
        cons = self._normalized_constraints()
        inner = self.inner if self.inner is not None else _default_inner()
        x = self._project(x0)
        mu = float(self.mu0)
        history = [obj(x)]
        converged, nit = False, 0
        for k in range(1, int(self.n_outer) + 1):
            nit = k

            def penalized(z, _mu=mu):
                eq, ineq = self._constraint_values(cons, z)
                pen = float(np.sum(eq ** 2) + np.sum(np.minimum(0.0, ineq) ** 2))
                return obj(z) + 0.5 * _mu * pen

            x = self._project(inner.minimize(penalized, x).result_.x)
            history.append(obj(x))
            if self._violation(cons, x) <= self.ctol:
                converged = True
                break
            mu *= self.mu_factor
        result = OptimizeResult(x, obj(x), nit=nit, converged=converged, method=self.method,
                                message="feasible" if converged else "penalty budget exhausted",
                                history=history, extras={"mu": mu})
        return self._finish(result, cons, x)


class AugmentedLagrangian(ConstrainedOptimizer):
    """Augmented Lagrangian (method of multipliers, Hestenes 1969 / Powell 1969).

    Minimizes ``f(x) - lambda.c(x) + (mu/2)||c(x)||^2`` and then updates the multipliers by
    ``lambda <- lambda - mu * c(x)``. The multiplier term absorbs the constraint force that
    the pure penalty method has to buy with an ever-growing ``mu``, so this converges to an
    *exactly* feasible point at a finite penalty and is far better conditioned.
    Inequalities use the standard shifted form ``min(0, c - lambda/mu)``.
    """

    method = "augmented lagrangian"

    def __init__(self, mu0=10.0, mu_factor=5.0, n_outer=25, ctol=1e-8, inner=None,
                 constraints=(), bounds=None, random_state=None):
        self.mu0 = mu0
        self.mu_factor = mu_factor
        self.n_outer = n_outer
        self.ctol = ctol
        self.inner = inner
        self.constraints = constraints
        self.bounds = bounds
        self.random_state = random_state

    def _minimize(self, obj, x0, rng):
        cons = self._normalized_constraints()
        inner = self.inner if self.inner is not None else _default_inner()
        x = self._project(x0)
        eq0, ineq0 = self._constraint_values(cons, x)
        lam_eq = np.zeros(eq0.size)
        lam_in = np.zeros(ineq0.size)
        mu = float(self.mu0)
        history = [obj(x)]
        converged, nit = False, 0
        prev_violation = np.inf
        for k in range(1, int(self.n_outer) + 1):
            nit = k

            def augmented(z, _mu=mu, _le=lam_eq, _li=lam_in):
                eq, ineq = self._constraint_values(cons, z)
                out = obj(z)
                if eq.size:
                    out += -float(_le @ eq) + 0.5 * _mu * float(np.sum(eq ** 2))
                if ineq.size:
                    shifted = np.minimum(0.0, ineq - _li / _mu)
                    out += 0.5 * _mu * float(np.sum(shifted ** 2)) - float(np.sum(_li ** 2)) / (2 * _mu)
                return out

            x = self._project(inner.minimize(augmented, x).result_.x)
            eq, ineq = self._constraint_values(cons, x)
            if eq.size:
                lam_eq = lam_eq - mu * eq
            if ineq.size:
                lam_in = np.maximum(0.0, lam_in - mu * ineq)
            history.append(obj(x))
            violation = self._violation(cons, x)
            if violation <= self.ctol:
                converged = True
                break
            if violation > 0.25 * prev_violation:
                mu *= self.mu_factor
            prev_violation = violation
        result = OptimizeResult(x, obj(x), nit=nit, converged=converged, method=self.method,
                                message="feasible" if converged else "outer budget exhausted",
                                history=history,
                                extras={"mu": mu, "lambda_eq": lam_eq, "lambda_ineq": lam_in})
        return self._finish(result, cons, x)


class LagrangianRelaxation(ConstrainedOptimizer):
    """Lagrangian relaxation with subgradient dual ascent.

    Drops the constraints into the objective as ``L(x, lambda) = f(x) - lambda.c(x)``,
    minimizes over ``x`` for fixed multipliers, then takes a subgradient *ascent* step on
    ``lambda`` using the constraint residual. Unlike the two methods above, the value it
    reports is a genuine **lower bound** on the constrained optimum (weak duality) --
    ``result_.extras["dual_bound"]`` -- which is what makes relaxation useful even when the
    primal point it returns is infeasible. For a convex problem the duality gap closes;
    otherwise ``extras["duality_gap"]`` quantifies what is left.

    The primal point returned is the least-infeasible iterate seen (objective as
    tie-break), the usual primal-recovery heuristic. It is genuinely not guaranteed
    feasible: check ``extras["violation"]``, and prefer :class:`AugmentedLagrangian` when a
    feasible point rather than a bound is what you need. ``ctol`` defaults to ``1e-4``
    rather than the ``1e-8`` the multiplier methods use, because subgradient dual ascent
    converges at ``O(1/k)`` and a tighter default would report non-convergence on problems
    it has in fact solved.

    ``primal_recovery="averaging"`` adds the step-weighted ergodic average of the primal
    iterates (Anstreicher & Wolsey) as a candidate -- for convex problems it is asymptotically
    feasible -- and ``polish=True`` finishes with an :class:`AugmentedLagrangian` solve from the
    recovered point, which restores exact feasibility whenever the problem allows it; the dual
    bound is unaffected.
    """

    method = "lagrangian relaxation"

    def __init__(self, step_size=0.1, n_outer=400, step_decay=0.995, ctol=1e-4, inner=None,
                 constraints=(), bounds=None, random_state=None, primal_recovery="best",
                 polish=False):
        if primal_recovery not in ("best", "averaging"):
            raise ValueError("primal_recovery must be 'best' or 'averaging'")
        self.primal_recovery = primal_recovery
        self.polish = bool(polish)
        self.step_size = step_size
        self.n_outer = n_outer
        self.step_decay = step_decay
        self.ctol = ctol
        self.inner = inner
        self.constraints = constraints
        self.bounds = bounds
        self.random_state = random_state

    def _minimize(self, obj, x0, rng):
        cons = self._normalized_constraints()
        inner = self.inner if self.inner is not None else _default_inner()
        x = self._project(x0)
        eq0, ineq0 = self._constraint_values(cons, x)
        lam_eq = np.zeros(eq0.size)
        lam_in = np.zeros(ineq0.size)
        # x0 is never a candidate: it minimizes no Lagrangian, and a feasible-but-poor start would
        # otherwise win.
        best_x, best_key = None, None
        dual_bound = -np.inf
        history = []
        step = float(self.step_size)
        avg_num, avg_den = np.zeros_like(x, dtype=float), 0.0
        n_done = 0
        for k in range(1, int(self.n_outer) + 1):
            n_done = k

            def lagrangian(z, _le=lam_eq, _li=lam_in):
                eq, ineq = self._constraint_values(cons, z)
                return obj(z) - float(_le @ eq) - float(_li @ ineq)

            x = self._project(inner.minimize(lagrangian, x).result_.x)
            eq, ineq = self._constraint_values(cons, x)
            dual_bound = max(dual_bound, lagrangian(x))
            f_x = obj(x)
            history.append(f_x)
            violation = self._violation(cons, x)
            key = (max(0.0, violation - self.ctol), f_x)
            if best_key is None or key < best_key:
                best_x, best_key = x.copy(), key
            if self.primal_recovery == "averaging":
                avg_num, avg_den = avg_num + step * x, avg_den + step
                x_avg = self._project(avg_num / avg_den)
                key_avg = (max(0.0, self._violation(cons, x_avg) - self.ctol), obj(x_avg))
                if key_avg < best_key:
                    best_x, best_key = x_avg.copy(), key_avg
            if violation <= self.ctol:
                break
            # dg/dlambda = -c(x*): ascend the dual by stepping against the residual; inequality
            # multipliers stay non-negative by projection.
            if eq.size:
                lam_eq = lam_eq - step * eq
            if ineq.size:
                lam_in = np.maximum(0.0, lam_in - step * ineq)
            step *= self.step_decay
        x_final = best_x if best_x is not None else x
        polished = False
        if self.polish and self._violation(cons, x_final) > min(self.ctol, 1e-8):
            al = AugmentedLagrangian(constraints=self.constraints, bounds=self.bounds,
                                     inner=inner, ctol=min(self.ctol, 1e-8))
            cand = al.minimize(obj, x_final).result_
            if self._violation(cons, cand.x) <= self._violation(cons, x_final):
                x_final, polished = cand.x, True
        primal = obj(x_final)
        result = OptimizeResult(x_final, primal, nit=n_done,
                                converged=self._violation(cons, x_final) <= self.ctol,
                                method=self.method,
                                message="dual ascent finished", history=history,
                                extras={"dual_bound": dual_bound,
                                        "duality_gap": primal - dual_bound,
                                        "lambda_eq": lam_eq, "lambda_ineq": lam_in,
                                        "polished": polished,
                                        "primal_recovery": self.primal_recovery})
        return self._finish(result, cons, x_final)


def _kaczmarz_feasible(A_eq, b_eq, A_ub, b_ub, x, tol=1e-12, max_sweeps=20000):
    """Cyclic projections onto the equality set and every violated half-space (Kaczmarz /
    POCS); converges linearly to a feasible point whenever the polyhedron is non-empty."""
    x = np.asarray(x, dtype=float).copy()
    eq_norm = np.sum(A_eq ** 2, axis=1)
    ub_norm = np.sum(A_ub ** 2, axis=1)
    for _ in range(max_sweeps):
        worst = 0.0
        for i in range(A_eq.shape[0]):
            r = A_eq[i] @ x - b_eq[i]
            worst = max(worst, abs(r))
            if eq_norm[i] > 0:
                x -= r / eq_norm[i] * A_eq[i]
        for i in range(A_ub.shape[0]):
            r = A_ub[i] @ x - b_ub[i]
            if r < 0:
                worst = max(worst, -r)
                if ub_norm[i] > 0:
                    x -= r / ub_norm[i] * A_ub[i]
        if worst <= tol:
            return x, True
    return x, False


class ActiveSet(ConstrainedOptimizer):
    """Primal active-set method for quadratic programs, with an SQP mode for general
    nonlinear objectives and constraints.

    Solves ``min 0.5 x'Gx + c'x`` subject to ``A_eq x = b_eq``, ``A_ub x >= b_ub`` and the box
    ``bounds`` by repeatedly solving the equality-constrained KKT system on the current
    working set, adding a blocking constraint when a step is cut short and dropping the
    working constraint with the most negative multiplier when none is (Nocedal & Wright
    Alg. 16.3). An infeasible ``x0`` is first moved to a feasible point by cyclic projections.
    With ``sqp=False`` the objective's ``G``/``c`` are the Hessian and gradient at ``x0``
    (the objective is taken as quadratic). With ``sqp=True`` the same QP solver is the
    subproblem of a sequential quadratic programming loop (damped-BFGS Lagrangian Hessian,
    linearised ``constraints=``, an l1 merit line search; Nocedal & Wright ch. 18) so a
    non-quadratic objective and nonlinear constraints are solved to a KKT point.
    """

    method = "active set"

    def __init__(self, A_eq=None, b_eq=None, A_ub=None, b_ub=None, max_iter=200, ctol=1e-8,
                 constraints=(), bounds=None, random_state=None, sqp=False, max_outer=100):
        self.A_eq = A_eq
        self.b_eq = b_eq
        self.A_ub = A_ub
        self.b_ub = b_ub
        self.max_iter = max_iter
        self.ctol = ctol
        self.constraints = constraints
        self.bounds = bounds
        self.random_state = random_state
        self.sqp = bool(sqp)
        self.max_outer = int(max_outer)

    def _matrices(self, dim):
        A_eq = np.zeros((0, dim)) if self.A_eq is None else np.atleast_2d(np.asarray(self.A_eq, float))
        b_eq = np.zeros(0) if self.b_eq is None else np.atleast_1d(np.asarray(self.b_eq, float))
        A_ub = np.zeros((0, dim)) if self.A_ub is None else np.atleast_2d(np.asarray(self.A_ub, float))
        b_ub = np.zeros(0) if self.b_ub is None else np.atleast_1d(np.asarray(self.b_ub, float))
        bnds = _normalize_bounds(self.bounds, dim)
        if bnds is not None:
            rows, rhs = [], []
            for i in range(dim):
                if np.isfinite(bnds[0][i]):
                    e = np.zeros(dim)
                    e[i] = 1.0
                    rows.append(e)
                    rhs.append(bnds[0][i])
                if np.isfinite(bnds[1][i]):
                    e = np.zeros(dim)
                    e[i] = -1.0
                    rows.append(e)
                    rhs.append(-bnds[1][i])
            if rows:
                A_ub = np.vstack([A_ub, np.array(rows)])
                b_ub = np.concatenate([b_ub, np.array(rhs)])
        return A_eq, b_eq, A_ub, b_ub

    @staticmethod
    def _kkt_step(G, g, A_work):
        """Solve the equality-constrained QP step; returns ``(p, multipliers)``."""
        n = G.shape[0]
        m = A_work.shape[0]
        if m == 0:
            return np.linalg.lstsq(G, -g, rcond=None)[0], np.zeros(0)
        K = np.block([[G, -A_work.T], [A_work, np.zeros((m, m))]])
        rhs = np.concatenate([-g, np.zeros(m)])
        sol = np.linalg.lstsq(K, rhs, rcond=None)[0]
        return sol[:n], sol[n:]

    def _qp(self, G, c, A_eq, b_eq, A_ub, b_ub, x, record=None):
        """Active-set QP solve from a feasible ``x``; returns ``(x, working, lam_eq, lam_ub,
        converged, nit)`` with multipliers expanded to every constraint row."""
        dim = len(x)
        working = [i for i in range(A_ub.shape[0]) if abs(A_ub[i] @ x - b_ub[i]) <= self.ctol]
        converged, nit = False, 0
        lam = np.zeros(A_eq.shape[0] + len(working))
        for k in range(1, int(self.max_iter) + 1):
            nit = k
            A_work = np.vstack([A_eq, A_ub[working]]) if (A_eq.shape[0] or working) \
                else np.zeros((0, dim))
            g = G @ x + c
            p, lam = self._kkt_step(G, g, A_work)
            if np.linalg.norm(p) <= self.ctol:
                lam_ub = lam[A_eq.shape[0]:]
                if lam_ub.size == 0 or np.min(lam_ub) >= -self.ctol:
                    converged = True
                    break
                working.pop(int(np.argmin(lam_ub)))
                continue
            alpha, blocking = 1.0, None
            for i in range(A_ub.shape[0]):
                if i in working:
                    continue
                denom = A_ub[i] @ p
                if denom < -self.ctol:
                    ratio = (b_ub[i] - A_ub[i] @ x) / denom
                    if ratio < alpha:
                        alpha, blocking = ratio, i
            x = x + alpha * p
            if blocking is not None:
                working.append(blocking)
            if record is not None:
                record(x)
        lam_eq = lam[:A_eq.shape[0]]
        lam_ub_full = np.zeros(A_ub.shape[0])
        lam_ub_full[working] = lam[A_eq.shape[0]:A_eq.shape[0] + len(working)]
        return x, working, lam_eq, lam_ub_full, converged, nit

    def _feasible_start(self, A_eq, b_eq, A_ub, b_ub, x):
        if A_eq.shape[0] == 0 and A_ub.shape[0] == 0:
            return x, True
        if self._linear_violation(A_eq, b_eq, A_ub, b_ub, x) <= self.ctol:
            return x, True
        return _kaczmarz_feasible(A_eq, b_eq, A_ub, b_ub, x)

    @staticmethod
    def _jacobian(con, x):
        if con["jac"] is not None:
            return np.atleast_2d(np.asarray(con["jac"](x), dtype=float))
        fun = lambda z: np.atleast_1d(con["fun"](z))
        J = _autodiff.try_jacobian(fun, x)
        if J is None:
            J = _numeric_jacobian(lambda z: np.atleast_1d(np.asarray(con["fun"](z), float)), x)
        return np.atleast_2d(J)

    def _nonlinear_jacobians(self, cons, x):
        J_eq, J_in = [], []
        for con in cons:
            (J_eq if con["type"] == "eq" else J_in).append(self._jacobian(con, x))
        dim = len(x)
        return (np.vstack(J_eq) if J_eq else np.zeros((0, dim)),
                np.vstack(J_in) if J_in else np.zeros((0, dim)))

    def _minimize(self, obj, x0, rng):
        cons = self._normalized_constraints()
        dim = len(x0)
        A_eq, b_eq, A_ub, b_ub = self._matrices(dim)
        x = np.asarray(x0, dtype=float).copy()
        if self.sqp:
            return self._minimize_sqp(obj, cons, x, A_eq, b_eq, A_ub, b_ub)
        G = obj.hess(x0)
        c = obj.grad(x0) - G @ x0
        if A_eq.shape[0]:
            x = x + np.linalg.lstsq(A_eq, b_eq - A_eq @ x, rcond=None)[0]
        x, _ = self._feasible_start(A_eq, b_eq, A_ub, b_ub, x)
        history = [obj(x)]
        x, working, _, _, converged, nit = self._qp(
            G, c, A_eq, b_eq, A_ub, b_ub, x, record=lambda z: history.append(obj(z)))
        result = OptimizeResult(x, obj(x), nit=nit, converged=converged, method=self.method,
                                message="KKT satisfied" if converged else "max_iter reached",
                                history=history,
                                extras={"working_set": sorted(working), "G": G, "c": c})
        result.extras["violation"] = self._linear_violation(A_eq, b_eq, A_ub, b_ub, x)
        result.extras["feasible"] = result.extras["violation"] <= max(self.ctol, 1e-8)
        if cons:
            result.extras["violation"] = max(result.extras["violation"],
                                             self._violation(cons, x))
        return result

    def _l1_violation(self, cons, A_eq, b_eq, A_ub, b_ub, x):
        eq, ineq = self._constraint_values(cons, x)
        v = float(np.sum(np.abs(eq))) + float(np.sum(np.maximum(0.0, -ineq)))
        if A_eq.shape[0]:
            v += float(np.sum(np.abs(A_eq @ x - b_eq)))
        if A_ub.shape[0]:
            v += float(np.sum(np.maximum(0.0, b_ub - A_ub @ x)))
        return v

    def _minimize_sqp(self, obj, cons, x, A_eq, b_eq, A_ub, b_ub):
        dim = len(x)
        H = np.eye(dim)
        g = obj.grad(x)
        history = [obj(x)]
        converged, nit = False, 0
        lam_nl = None
        for it in range(1, self.max_outer + 1):
            nit = it
            eq, ineq = self._constraint_values(cons, x)
            J_eq, J_in = self._nonlinear_jacobians(cons, x)
            A_eq_k = np.vstack([A_eq, J_eq])
            b_eq_k = np.concatenate([b_eq, J_eq @ x - eq])
            A_ub_k = np.vstack([A_ub, J_in])
            b_ub_k = np.concatenate([b_ub, J_in @ x - ineq])
            r_eq, r_ub = b_eq_k - A_eq_k @ x, b_ub_k - A_ub_k @ x
            start, _ = self._feasible_start(A_eq_k, r_eq, A_ub_k, r_ub, np.zeros(dim))
            p, _, lam_eq, lam_ub, _, _ = self._qp(H, g, A_eq_k, r_eq, A_ub_k, r_ub, start)
            n_lin_eq, n_lin_ub = A_eq.shape[0], A_ub.shape[0]
            lam_nl = (lam_eq[n_lin_eq:], lam_ub[n_lin_ub:])
            mu = float(max(np.max(np.abs(lam_eq)) if lam_eq.size else 0.0,
                           np.max(np.abs(lam_ub)) if lam_ub.size else 0.0)) + 1.0
            f0 = obj(x)
            phi0 = f0 + mu * self._l1_violation(cons, A_eq, b_eq, A_ub, b_ub, x)
            dphi = float(g @ p) - mu * self._l1_violation(cons, A_eq, b_eq, A_ub, b_ub, x)
            alpha = 1.0
            for _ in range(30):
                x_try = x + alpha * p
                phi = obj(x_try) + mu * self._l1_violation(cons, A_eq, b_eq, A_ub, b_ub, x_try)
                if phi <= phi0 + 1e-4 * alpha * min(dphi, 0.0) or alpha < 1e-10:
                    break
                alpha *= 0.5
            x_new = x_try
            g_new = obj.grad(x_new)
            J_eq_n, J_in_n = self._nonlinear_jacobians(cons, x_new)
            lg_old = g - J_eq.T @ lam_nl[0] - J_in.T @ lam_nl[1]
            lg_new = g_new - J_eq_n.T @ lam_nl[0] - J_in_n.T @ lam_nl[1]
            s_vec, y_vec = x_new - x, lg_new - lg_old
            Hs = H @ s_vec
            sHs = float(s_vec @ Hs)
            sy = float(s_vec @ y_vec)
            if sHs > 1e-14:
                theta = 1.0 if sy >= 0.2 * sHs else 0.8 * sHs / (sHs - sy)
                y_d = theta * y_vec + (1.0 - theta) * Hs
                sy_d = float(s_vec @ y_d)
                if sy_d > 1e-14:
                    H = H - np.outer(Hs, Hs) / sHs + np.outer(y_d, y_d) / sy_d
            history.append(obj(x_new))
            small = np.linalg.norm(s_vec) <= 1e-9 * (1.0 + np.linalg.norm(x_new))
            viol = max(self._violation(cons, x_new),
                       self._linear_violation(A_eq, b_eq, A_ub, b_ub, x_new))
            x, g = x_new, g_new
            if small and viol <= max(self.ctol, 1e-8):
                converged = True
                break
        result = OptimizeResult(x, obj(x), nit=nit, converged=converged, method=self.method,
                                message="KKT point" if converged else "max_outer reached",
                                history=history, jac=g, extras={"sqp": True})
        viol = max(self._violation(cons, x),
                   self._linear_violation(A_eq, b_eq, A_ub, b_ub, x))
        result.extras["violation"] = viol
        result.extras["feasible"] = viol <= max(self.ctol, 1e-8)
        return result

    @staticmethod
    def _linear_violation(A_eq, b_eq, A_ub, b_ub, x):
        v = 0.0
        if A_eq.shape[0]:
            v = max(v, float(np.max(np.abs(A_eq @ x - b_eq))))
        if A_ub.shape[0]:
            v = max(v, float(np.max(np.maximum(0.0, b_ub - A_ub @ x))))
        return v


class InteriorPoint(ConstrainedOptimizer):
    """Primal log-barrier interior-point method.

    Replaces each inequality ``c(x) >= 0`` by ``-t * log(c(x))`` and minimizes the barrier
    subproblem for a decreasing sequence of ``t``, so the iterates approach the boundary
    along the central path from strictly inside. The classical duality-gap bound ``m * t``
    (``m`` = number of inequalities) gives the stopping rule and is reported as
    ``extras["duality_gap_bound"]``.

    If ``x0`` is not strictly feasible for the inequalities a **phase I** runs first: the same
    barrier method on ``min s  s.t.  c(x) + s >= 0`` (started at ``s = 1 - min c``) until every
    ``c(x) > 0``; a problem with no strictly feasible point raises ``ValueError``
    (``extras["phase1_iterations"]``). Equality constraints enter the barrier subproblem as an
    augmented-Lagrangian term ``-lambda.eq + (mu_eq / 2)||eq||^2`` whose multipliers are updated
    after every subproblem (and ``mu_eq`` raised when the residual stalls), so they are met to
    ``ctol`` rather than to ``O(1/mu_eq)``. Trial points that leave the region during a
    subproblem are handled by a relaxed barrier (see :func:`_relaxed_log`) rather than ``+inf``.
    """

    method = "interior point"

    def __init__(self, t0=1.0, t_factor=0.2, n_outer=30, mu_eq=1e6, delta=1e-4, tol=1e-9,
                 ctol=1e-6, inner=None, constraints=(), bounds=None, random_state=None):
        self.t0 = t0
        self.t_factor = t_factor
        self.n_outer = n_outer
        self.mu_eq = mu_eq
        self.delta = delta
        self.tol = tol
        self.ctol = ctol
        self.inner = inner
        self.constraints = constraints
        self.bounds = bounds
        self.random_state = random_state

    def _phase1(self, cons, x, inner):
        """Strictly feasible point for the inequalities, or ``ValueError``. The slack is kept above
        -1 so the phase-I problem is bounded when the feasible set is unbounded."""
        _, ineq = self._constraint_values(cons, x)
        if not ineq.size or np.min(ineq) > 0:
            return x, 0
        z = np.concatenate([x, [float(1.0 - np.min(ineq))]])
        t = 1.0
        for k in range(1, int(self.n_outer) + 1):
            def phase(zz, _t=t):
                _, c = self._constraint_values(cons, zz[:-1])
                lower = _relaxed_log(np.array([zz[-1] + 1.0]), self.delta * _t)
                return float(zz[-1] + _t * (np.sum(_relaxed_log(c + zz[-1], self.delta * _t))
                                            + np.sum(lower)))

            z = inner.minimize(phase, z).result_.x
            z[:-1] = self._project(z[:-1])
            _, c = self._constraint_values(cons, z[:-1])
            if np.min(c) > 0:
                return z[:-1].copy(), k
            t *= self.t_factor
        raise ValueError("InteriorPoint found no strictly feasible point: the inequality "
                         "constraints appear infeasible")

    def _minimize(self, obj, x0, rng):
        cons = self._normalized_constraints()
        inner = self.inner if self.inner is not None else _default_inner()
        x, phase1_iters = self._phase1(cons, self._project(x0), inner)
        eq0, ineq0 = self._constraint_values(cons, x)
        m = max(1, ineq0.size)
        t = float(self.t0)
        mu_eq = float(self.mu_eq)
        lam_eq = np.zeros(eq0.size)
        prev_eq = np.inf
        history = [obj(x)]
        converged, nit = False, 0
        for k in range(1, int(self.n_outer) + 1):
            nit = k

            def barrier(z, _t=t, _mu=mu_eq, _le=lam_eq):
                eq, ineq = self._constraint_values(cons, z)
                out = obj(z)
                if ineq.size:
                    out += _t * float(np.sum(_relaxed_log(ineq, self.delta * _t)))
                if eq.size:
                    out += -float(_le @ eq) + 0.5 * _mu * float(np.sum(eq ** 2))
                return out

            x = self._project(inner.minimize(barrier, x).result_.x)
            eq, _ = self._constraint_values(cons, x)
            if eq.size:
                lam_eq = lam_eq - mu_eq * eq
                res = float(np.max(np.abs(eq)))
                if res > 0.25 * prev_eq:
                    mu_eq = min(mu_eq * 10.0, 1e12)
                prev_eq = res
            history.append(obj(x))
            if m * t < self.tol:
                converged = True
                break
            t *= self.t_factor
        result = OptimizeResult(x, obj(x), nit=nit, converged=converged, method=self.method,
                                message="central path converged" if converged else "outer budget exhausted",
                                history=history,
                                extras={"t": t, "duality_gap_bound": m * t,
                                        "phase1_iterations": phase1_iters,
                                        "eq_multipliers": lam_eq})
        return self._finish(result, cons, x)
