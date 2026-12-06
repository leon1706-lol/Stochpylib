"""Survival regression: Cox PH (Breslow/Efron), stratified Cox, Weibull AFT,
Aalen additive hazards and Fine-Gray subdistribution regression."""

import warnings

import numpy as np
from scipy import special
from stochpylib._lazy import optimize

from stochpylib.survival._base import _check_durations_events
from stochpylib.survival.nonparametric import (
    BreslowEstimator,
    KaplanMeier,
)


def _norm_sf(x):
    return special.ndtr(-np.asarray(x, dtype=float))


def _norm_ppf(p):
    return special.ndtri(np.asarray(p, dtype=float))

__all__ = [
    "CoxProportionalHazards", "StratifiedCox", "AcceleratedFailureTime",
    "AalenAdditiveModel", "FineGrayModel",
]

_EPS = 1e-12


def _as_covariates(covariates, n=None):
    X = np.asarray(covariates, dtype=float)
    if X.ndim == 1:
        X = X[:, None]
    if n is not None and len(X) != n:
        raise ValueError("covariates length mismatch")
    return X


def _sorted_blocks(times, events):
    """Ascending sort order plus per-event-time bookkeeping."""
    order = np.argsort(times, kind="mergesort")
    ts, es = times[order], events[order]
    uniq = np.unique(ts[es == 1])
    starts = np.searchsorted(ts, uniq, side="left")
    ends = np.searchsorted(ts, uniq, side="right")
    dmask = (es == 1).astype(float)
    d_counts = np.add.reduceat(dmask, starts).astype(int)
    d_counts = np.minimum(d_counts, ends - starts)
    tie_groups = []
    for k in range(len(uniq)):
        if d_counts[k] > 1:
            idx = starts[k] + np.flatnonzero(es[starts[k]:ends[k]] == 1)
            tie_groups.append((k, idx))
    return order, ts, es, uniq, starts, d_counts, tie_groups


def _cox_neg_ll(beta, ts, es, Xs, starts, d_counts, tie_groups,
                apply_efron=True):
    eta = Xs @ beta
    eta = eta - float(eta.max())
    w = np.exp(eta)
    cs_w = np.concatenate([[0.0], np.cumsum(w)])
    risk_w = cs_w[-1] - cs_w[np.asarray(starts)]
    dmask = (es == 1).astype(float)
    ll = float(np.sum(eta * dmask))
    ll -= float(np.sum(d_counts * np.log(np.maximum(risk_w, _EPS))))
    if apply_efron:
        for k, idx in tie_groups:
            m = len(idx)
            S0D = float(w[idx].sum())
            for l in range(m):
                ll -= np.log(max(risk_w[k] - (l / m) * S0D, _EPS))
    return -ll


def _cox_grad_info(beta, ts, es, Xs, starts, d_counts, tie_groups,
                   apply_efron=True):
    p = Xs.shape[1]
    eta = Xs @ beta
    eta = eta - float(eta.max())
    w = np.exp(eta)
    df = d_counts.astype(float)

    cs_w = np.concatenate([[0.0], np.cumsum(w)])
    WX = w[:, None] * Xs
    cs_wx = np.vstack([np.zeros((1, p)), np.cumsum(WX, axis=0)])
    cs_wxx = np.vstack([np.zeros((1, p, p)),
                        np.cumsum(WX[:, :, None] * Xs[:, None, :], axis=0)])
    sel = np.asarray(starts)
    risk_w = cs_w[-1] - cs_w[sel]
    risk_wx = cs_wx[-1] - cs_wx[sel]
    risk_wxx = cs_wxx[-1] - cs_wxx[sel]

    dmask = (es == 1).astype(float)
    d_theta_x = (w * dmask) @ Xs

    xbar = risk_wx / np.maximum(risk_w, _EPS)[:, None]

    grad = d_theta_x.sum(axis=0) - (df[:, None] * xbar).sum(axis=0)
    term_a = risk_wxx / np.maximum(risk_w, _EPS)[:, None, None]
    info = np.einsum('u,uij->ij', df, term_a) \
        - np.einsum('u,ui,uj->ij', df, xbar, xbar)
    ll = float((eta * dmask).sum()) \
        - float((df * np.log(np.maximum(risk_w, _EPS))).sum())

    # Efron: replace the tied blocks' Breslow contribution with the sum over conditional
    # (l/m)-reduced denominators.
    if apply_efron:
        for k, idx in tie_groups:
            m = len(idx)
            Sw = risk_w[k]
            SwX = risk_wx[k]
            SwXX = risk_wxx[k]
            S0D = float(w[idx].sum())
            S0DX = (w[idx, None] * Xs[idx]).sum(axis=0)
            dk = float(d_counts[k])
            xb = SwX / max(Sw, _EPS)
            grad -= dk * xb
            info -= dk * (SwXX / max(Sw, _EPS) - np.outer(xb, xb))
            ll += dk * np.log(max(Sw, _EPS))
            for l in range(m):
                cfrac = l / m
                st = max(Sw - cfrac * S0D, _EPS)
                xst = (SwX - cfrac * S0DX) / st
                ll -= np.log(st)
                grad += Xs[idx[l]] - xst
                info += SwXX / st - np.outer(xst, xst)
    # convert to the NEGATIVE log-likelihood convention
    return -grad, info, -ll


class CoxProportionalHazards:
    """Cox proportional-hazards regression (Breslow or Efron tie handling)::

        cph = CoxProportionalHazards().fit(durations, events, X)
        cph.coefficients_, cph.hazard_ratios_, cph.concordance_index_
        cph.baseline_.predict(times)     # Breslow baseline cumulative hazard

    Standard errors come from the inverse observed information with Wald
    z-tests; ``summary()`` prints the classic table.
    """

    def __init__(self, ties="efron", alpha=0.05):
        if ties not in ("breslow", "efron"):
            raise ValueError("ties must be 'breslow' or 'efron'")
        self.ties = ties
        self.alpha = float(alpha)

    def fit(self, durations, events, covariates):
        t, e = _check_durations_events(durations, events)
        X = _as_covariates(covariates, n=len(t))
        self.n_obs_ = len(t)
        self.n_features_ = X.shape[1]
        self.feature_names_ = [f"x{j}" for j in range(self.n_features_)]
        order, ts, es, uniq, starts, d_counts, tie_groups = _sorted_blocks(t, e)
        Xs = X[order]

        beta = np.zeros(self.n_features_)
        prev = np.inf
        ll = _cox_neg_ll(beta, ts, es, Xs, starts, d_counts, tie_groups,
                        self.ties == "efron")
        for _ in range(100):
            grad, info, _ll = _cox_grad_info(
                beta, ts, es, Xs, starts, d_counts, tie_groups,
                apply_efron=self.ties == "efron")
            try:
                delta = np.linalg.solve(info, grad)
            except np.linalg.LinAlgError:
                break
            step = 1.0
            for _bt in range(30):
                cand = beta - step * delta
                cand = cand if np.all(np.isfinite(cand)) else beta
                f_new = _cox_neg_ll(cand, ts, es, Xs, starts, d_counts,
                                    tie_groups,
                                    apply_efron=self.ties == "efron")
                if f_new <= ll or step < 2 ** -30:
                    break
                step *= 0.5
            ll_new = f_new
            done = abs(ll - ll_new) < tol_scale(ll)
            beta = cand
            ll = ll_new
            if done:
                break

        self.coefficients_ = beta
        self.log_likelihood_ = -ll
        grad, info, _ = _cox_grad_info(
            beta, ts, es, Xs, starts, d_counts, tie_groups,
            apply_efron=self.ties == "efron")
        var = np.linalg.inv(info) if np.all(np.isfinite(info)) \
            else np.full_like(info, np.nan)
        self.variance_matrix_ = var
        se = np.sqrt(np.clip(np.diag(var), 0.0, np.inf))
        self.standard_errors_ = se
        self.z_scores_ = beta / np.where(se > 0, se, np.nan)
        self.p_values_ = 2.0 * _norm_sf(np.abs(self.z_scores_))
        self.hazard_ratios_ = np.exp(beta)
        self.confidence_intervals_ = np.exp(np.column_stack(
            [beta - _norm_ppf(1 - self.alpha / 2) * se,
             beta + _norm_ppf(1 - self.alpha / 2) * se]))
        self.baseline_ = BreslowEstimator().fit(
            t, e, np.exp(np.clip(X @ beta, -300, 300)))
        self.concordance_index_ = _concordance_index(t, e, X @ beta)
        return self

    def baseline_cumulative_hazard_(self, times=None):
        times = times if times is not None else self.baseline_.times_
        return self.baseline_.predict(times)

    def predict_partial_hazard(self, covariates):
        X = _as_covariates(covariates)
        return np.exp(X @ self.coefficients_)

    def summary(self):
        rows = []
        for j, name in enumerate(self.feature_names_):
            rows.append(
                f"{name}: HR={self.hazard_ratios_[j]:.4f} "
                f"[{self.confidence_intervals_[j, 0]:.4f}, "
                f"{self.confidence_intervals_[j, 1]:.4f}] "
                f"z={self.z_scores_[j]:.2f} p={self.p_values_[j]:.4g}")
        return "\n".join(rows)


def tol_scale(ll):
    return 1e-9 * (abs(ll) + 1e-9)


def _concordance_index(times, events, scores):
    """Harrell's C: fraction of comparable pairs ordered consistently with
    the risk score (higher score -> shorter survival). Ties contribute 0.5."""
    t = np.asarray(times, float)
    e = np.asarray(events, int)
    r = np.asarray(scores, float)
    n = len(t)
    conc = tied = total = 0
    for ii in np.argsort(t, kind="mergesort"):
        if e[ii] == 0:
            continue
        later = np.flatnonzero(
            ((t > t[ii]) | ((t == t[ii]) & (e == 0))) &
            (np.arange(n) != ii))
        if len(later) == 0:
            continue
        diff = r[later] - r[ii]
        conc += int(np.sum(diff < 0))
        tied += int(np.sum(diff == 0))
        total += len(later)
    if total == 0:
        return float("nan")
    return (conc + 0.5 * tied) / total


class StratifiedCox(CoxProportionalHazards):
    """Cox regression with stratum-specific baselines and shared betas::

        sc = StratifiedCox().fit(durations, events, X, strata)
        sc.baseline_by_stratum_['A'].predict(times)
    """

    def fit(self, durations, events, covariates, strata):
        t, e = _check_durations_events(durations, events)
        X = _as_covariates(covariates, n=len(t))
        strata = np.asarray(strata).ravel()
        if len(strata) != len(t):
            raise ValueError("strata must match durations")
        self.n_features_ = X.shape[1]
        self.strata_names_ = sorted(set(strata.tolist()), key=str)
        beta = None
        info_acc = None
        ll_total = 0.0
        parts = {}
        for s in self.strata_names_:
            mask = strata == s
            tb, eb, Xb = t[mask], e[mask], X[mask]
            order, ts, es, uniq, starts, d_counts, tie_groups = _sorted_blocks(tb, eb)
            Xs = Xb[order]
            b0 = np.zeros(self.n_features_)
            prev = np.inf
            ll = _cox_neg_ll(b0, ts, es, Xs, starts, d_counts, tie_groups,
                             apply_efron=self.ties == "efron")
            for _ in range(100):
                grad, info, _ll = _cox_grad_info(
                    b0, ts, es, Xs, starts, d_counts, tie_groups,
                    apply_efron=self.ties == "efron")
                try:
                    delta = np.linalg.solve(info, grad)
                except np.linalg.LinAlgError:
                    break
                step = 1.0
                for _bt in range(30):
                    cand = b0 - step * delta
                    f_new = _cox_neg_ll(cand, ts, es, Xs, starts, d_counts,
                                        tie_groups,
                                        apply_efron=self.ties == "efron")
                    if f_new <= ll or step < 2 ** -30:
                        break
                    step *= 0.5
                done = abs(ll - f_new) < tol_scale(ll)
                b0, prev = cand, abs(ll - f_new)
                ll = f_new
                if done:
                    break
            _grad, info, _ = _cox_grad_info(
                b0, ts, es, Xs, starts, d_counts, tie_groups,
                apply_efron=self.ties == "efron")
            beta = b0 if beta is None else beta
            info_acc = info if info_acc is None else info_acc + info
            ll_total += ll
            parts[s] = b0
        self.coefficients_ = beta
        self.log_likelihood_ = ll_total
        try:
            var = np.linalg.inv(info_acc)
            if not np.all(np.isfinite(var)):
                raise np.linalg.LinAlgError
        except np.linalg.LinAlgError:
            var = np.linalg.pinv(info_acc)
        self.variance_matrix_ = var
        se = np.sqrt(np.clip(np.diag(var), 0, np.inf))
        self.standard_errors_ = se
        self.z_scores_ = beta / np.where(se > 0, se, np.nan)
        self.p_values_ = 2.0 * _norm_sf(np.abs(self.z_scores_))
        self.hazard_ratios_ = np.exp(beta)
        self.confidence_intervals_ = np.exp(np.column_stack(
            [beta - 1.96 * se, beta + 1.96 * se]))
        self.concordance_index_ = _concordance_index(t, e, X @ beta)
        self.baseline_by_stratum_ = {
            s: BreslowEstimator().fit(
                t[strata == s], e[strata == s],
                np.exp(np.clip(X[strata == s] @ beta, -300, 300)))
            for s in self.strata_names_}
        self.baseline_ = self.baseline_by_stratum_[self.strata_names_[0]]
        self.n_obs_ = len(t)
        self.n_features_ = X.shape[1]
        self.feature_names_ = [f"x{j}" for j in range(self.n_features_)]
        return self


class AcceleratedFailureTime:
    """Weibull accelerated-failure-time model::

        aft = AcceleratedFailureTime().fit(durations, events, X)
        aft.coefficients_   # positive => shorter life (acceleration)

    S(t|x) = exp(-(t/lambda(x))^k), lambda(x)=exp(a - x'beta); fitted by maximum likelihood under
    right censoring with L-BFGS-B on exact autodiff gradients (finite differences as a fallback).
    The observed information (autodiff Hessian) gives ``variance_matrix_`` for
    ``(intercept, log shape, coefficients)``, ``standard_errors_`` of the same parameters,
    ``z_scores_``/``p_values_`` of the coefficients and 95% Wald ``confidence_intervals_``.
    """

    def __init__(self):
        self.coefficients_ = None

    def fit(self, durations, events, covariates):
        from stochpylib import _autodiff
        t, e = _check_durations_events(durations, events)
        X = _as_covariates(covariates, n=len(t))
        self.n_obs_ = len(t)
        self.n_features_ = X.shape[1]
        self.feature_names_ = [f"x{j}" for j in range(self.n_features_)]
        ts = np.maximum(t, _EPS)
        logt = np.log(ts)

        def loglik(theta):
            a, log_k, beta = theta[0], theta[1], theta[2:]
            k = np.exp(log_k)
            log_lam = a - X @ beta
            log_r = logt - log_lam
            rk = np.exp(k * log_r)
            return np.sum(e * (log_k - log_lam + (k - 1.0) * log_r) - rk)

        med = max(float(np.median(t)), 1e-3)
        theta0 = np.concatenate([[np.log(med), 0.0], np.zeros(self.n_features_)])
        state = {"ad": True}

        def fun(th):
            if state["ad"]:
                try:
                    v, g = _autodiff.value_and_grad(lambda z: -loglik(z), th)
                    if np.isfinite(v) and np.all(np.isfinite(g)):
                        return float(v), np.asarray(g, dtype=float)
                except _autodiff.AutodiffError:
                    state["ad"] = False
            f0 = float(-loglik(np.asarray(th, dtype=float)))
            g = np.array([(float(-loglik(th + d)) - float(-loglik(th - d))) / (2e-6)
                          for d in 1e-6 * np.eye(len(th))])
            return f0, g

        res = optimize.minimize(fun, theta0, jac=True, method="L-BFGS-B",
                                options={"maxiter": 3000, "ftol": 1e-14, "gtol": 1e-9})
        th = res.x
        self.intercept_ = float(th[0])
        self.shape_ = float(np.exp(th[1]))
        self.coefficients_ = th[2:]
        self.log_likelihood_ = float(loglik(th))
        self.aic_ = -2.0 * self.log_likelihood_ + 2.0 * len(th)
        self.hazard_ratios_ = np.exp(self.coefficients_)
        H = _autodiff.try_hessian(lambda z: -loglik(z), th)
        if H is None:
            H = np.array([(_fun_grad(fun, th + d) - _fun_grad(fun, th - d)) / 2e-5
                          for d in 1e-5 * np.eye(len(th))])
            H = 0.5 * (H + H.T)
        try:
            cov = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            cov = np.linalg.pinv(H)
        self.variance_matrix_ = 0.5 * (cov + cov.T)
        self.standard_errors_ = np.sqrt(np.clip(np.diag(self.variance_matrix_), 0.0, None))
        se_b = self.standard_errors_[2:]
        self.z_scores_ = self.coefficients_ / np.where(se_b > 0, se_b, np.nan)
        self.p_values_ = 2.0 * _norm_sf(np.abs(self.z_scores_))
        self.confidence_intervals_ = np.column_stack([th - 1.959963984540054 * self.standard_errors_,
                                                      th + 1.959963984540054 * self.standard_errors_])
        self.converged_ = bool(res.success)
        return self

    def predict_median(self, covariates):
        X = _as_covariates(covariates)
        lam = np.exp(self.intercept_ - X @ self.coefficients_)
        return lam * (np.log(2.0)) ** (1.0 / self.shape_)


def _fun_grad(fun, th):
    return fun(th)[1]


class AalenAdditiveModel:
    """Aalen additive hazards: dN_i(t) = Y_i(t) x_i' beta(t) dt + noise.

    Per-event-time least squares over risk-set rows, increments accumulated
    into ``cumulative_coefficients_`` (structured steps). With ``penalizer > 0`` each increment is
    the ridge solution ``(X'X + lambda I)^-1 X'dN``, which is defined at every event time (no
    risk set is skipped); with ``penalizer = 0`` event times whose risk-set design is rank
    deficient are skipped and listed in ``skipped_times_``. Include a constant
    column in ``X`` to obtain the nonparametric baseline::

        am = AalenAdditiveModel().fit(durations, events, X_with_const)
        am.predict(x_row, times=[1.0, 2.0])   # cumulative hazard
    """

    def __init__(self, penalizer=0.0):
        if penalizer < 0:
            raise ValueError("penalizer must be >= 0")
        self.penalizer = float(penalizer)
        self.cumulative_coefficients_ = None

    def fit(self, durations, events, covariates):
        t, e = _check_durations_events(durations, events)
        X = _as_covariates(covariates, n=len(t))
        self.n_obs_ = len(t)
        self.n_features_ = X.shape[1]
        self.skipped_times_ = []
        order = np.argsort(t, kind="mergesort")
        ts, es, Xs = t[order], e[order], X[order]
        uniq = np.unique(ts[es == 1])
        steps_time = []
        steps_coef = []
        cum = np.zeros(self.n_features_)
        last_u = -np.inf
        for u in uniq:
            start = int(np.searchsorted(ts, u, side="left"))
            Xr = Xs[start:]
            dr = ((ts[start:] >= u - 1e-12) &
                  (ts[start:] <= u + 1e-12) &
                  (es[start:] > 0)).astype(float)
            n_risk = Xr.shape[0]
            if self.penalizer > 0.0:
                gram = Xr.T @ Xr + self.penalizer * np.eye(self.n_features_)
                b_inc = np.linalg.solve(gram, Xr.T @ dr)
            else:
                if n_risk < self.n_features_ or \
                        np.linalg.matrix_rank(Xr) < self.n_features_:
                    self.skipped_times_.append(float(u))
                    continue
                b_inc, *_ = np.linalg.lstsq(Xr, dr, rcond=None)
            if not np.all(np.isfinite(b_inc)):
                self.skipped_times_.append(float(u))
                continue
            cum = cum + b_inc
            steps_time.append(u)
            steps_coef.append(cum.copy())
        arr = np.empty(len(steps_time),
                       dtype=[("time", float),
                              ("coef", float, self.n_features_)])
        arr["time"] = steps_time
        arr["coef"] = np.asarray(steps_coef, dtype=float).reshape(len(steps_time), self.n_features_)
        self.cumulative_coefficients_ = arr
        return self

    def predict(self, covariates, times):
        x = np.asarray(covariates, dtype=float).ravel()
        times = np.atleast_1d(np.asarray(times, dtype=float))
        cc = self.cumulative_coefficients_
        out = np.empty(len(times))
        for qi, tt in enumerate(times):
            idx = int(np.searchsorted(cc["time"], tt, side="right")) - 1
            out[qi] = 0.0 if idx < 0 else float(x @ cc["coef"][idx])
        return out


class FineGrayModel:
    """Fine-Gray subdistribution-hazards regression for competing risks::

        fg = FineGrayModel().fit(durations, cause, X, cause_of_interest=1)

    ``cause`` codes: 0 = censored, 1..K causes. Weighted-Cox scoring with the Fine-Gray
    time-dependent risk-set weights and inverse-KM-of-censoring correction. ``variance``:
    ``"sandwich"`` (default) is the robust ``I^-1 (sum_i U_i U_i') I^-1`` from the per-subject
    score residuals (it ignores the variability of the estimated censoring weights, which makes
    it slightly conservative -- Fine & Gray 1999), ``"bootstrap"`` resamples subjects
    (``n_bootstrap``, ``random_state``) and refits, and ``"naive"`` is the inverse information
    (too small: the weights make the observations dependent). ``variance_method_`` records the choice.
    """

    def __init__(self):
        self.coefficients_ = None

    @staticmethod
    def _design(t, cause, cause_of_interest):
        km_c = KaplanMeier().fit(t, (cause == 0).astype(float))
        g_vec = lambda s_: np.clip(
            np.asarray(km_c.predict(np.atleast_1d(np.asarray(s_, float))), dtype=float), 1e-8, 1.0)
        is_int = cause == cause_of_interest
        is_comp = (cause != 0) & ~is_int
        uniq = np.unique(t[is_int])
        # subdistribution risk set at each cause-1 failure time s: everyone still event-free (weight 1)
        # plus earlier competing failures j kept at weight G(s) / G(t_j) (Fine & Gray 1999)
        gu, gt = g_vec(uniq), g_vec(t)
        at_risk = t[None, :] >= uniq[:, None]
        comp_before = is_comp[None, :] & (t[None, :] < uniq[:, None])
        W = at_risk.astype(float) + np.where(comp_before, gu[:, None] / gt[None, :], 0.0)
        D = ((np.abs(t[None, :] - uniq[:, None]) < 1e-12) & is_int[None, :]).astype(float)
        return km_c, uniq, W, D

    @staticmethod
    def _score_terms(beta, X, W, D, residuals=False):
        eta = X @ beta
        theta = np.exp(np.clip(eta - eta.max(), None, 50.0))
        SW = W * theta[None, :]
        s0 = SW.sum(axis=1)
        dw = (W * D).sum(axis=1)
        ok = (dw > 0) & (s0 > 0)
        if not ok.any():
            p = X.shape[1]
            zero = (np.zeros(p), np.zeros((p, p)), 0.0)
            return zero + (np.zeros_like(X),) if residuals else zero
        W, D, SW, s0, dw = W[ok], D[ok], SW[ok], s0[ok], dw[ok]
        xbar = (SW @ X) / s0[:, None]
        # theta is shifted by max(eta) for stability, so log(sum w exp(eta)) = log(s0) + max(eta)
        ll = float(((D * W) @ eta).sum() - (dw * (np.log(s0) + eta.max())).sum())
        U = (D * W).sum(axis=0) @ X - dw @ xbar
        I = np.einsum("kn,np,nq->pq", SW / s0[:, None], X, X) - (xbar.T * dw) @ xbar
        if residuals:
            A = W * D - dw[:, None] * SW / s0[:, None]
            R = X * A.sum(axis=0)[:, None] - A.T @ xbar
            return U, I, ll, R
        return U, I, ll

    def _newton(self, X, W, D):
        """Newton-Raphson with step halving; returns ``(beta, converged)``."""
        beta = np.zeros(X.shape[1])
        ll_plus = -np.inf
        converged = False
        for _ in range(100):
            U, I, ll_new = self._score_terms(beta, X, W, D)
            if not np.all(np.isfinite(I)):
                break
            try:
                delta = np.linalg.solve(I, U)
            except np.linalg.LinAlgError:
                break
            step = 1.0
            for _bt in range(40):
                cand = beta + step * delta
                _, _, ll_try = self._score_terms(cand, X, W, D)
                if ll_try >= ll_plus or step < 2 ** -30:
                    break
                step *= 0.5
            done = abs(ll_new - ll_plus) < 1e-9 * (abs(ll_new) + 1e-9)
            beta = cand
            ll_plus = max(ll_plus, ll_new)
            if done:
                converged = True
                break
        return beta, converged and bool(np.all(np.isfinite(beta)))

    def fit(self, durations, cause, covariates, cause_of_interest=1, variance="sandwich",
            n_bootstrap=200, random_state=None):
        if variance not in ("sandwich", "bootstrap", "naive"):
            raise ValueError("variance must be 'sandwich', 'bootstrap' or 'naive'")
        t, _ = _check_durations_events(durations, np.ones(len(durations)))
        cause = np.asarray(cause).ravel().astype(int)
        X = _as_covariates(covariates, n=len(t))
        self.n_obs_ = len(t)
        self.n_features_ = X.shape[1]
        self.feature_names_ = [f"x{j}" for j in range(self.n_features_)]
        km_c, _, W, D = self._design(t, cause, cause_of_interest)
        beta, self.converged_ = self._newton(X, W, D)
        if not self.converged_:
            warnings.warn("FineGrayModel: Newton iteration did not converge", RuntimeWarning)
        self.coefficients_ = beta
        U, I, ll, R = self._score_terms(beta, X, W, D, residuals=True)
        self.log_likelihood_ = ll
        try:
            inv_I = np.linalg.inv(I)
        except np.linalg.LinAlgError:
            inv_I = np.linalg.pinv(I)
        if variance == "naive":
            var = inv_I
        elif variance == "sandwich":
            var = inv_I @ (R.T @ R) @ inv_I
        else:
            from stochpylib._rng import as_generator
            rng = as_generator(random_state)
            n = len(t)
            draws = []
            for _ in range(int(n_bootstrap)):
                idx = rng.integers(0, n, size=n)
                if not np.any(cause[idx] == cause_of_interest):
                    continue
                _, _, Wb, Db = self._design(t[idx], cause[idx], cause_of_interest)
                if Wb.shape[0] == 0:
                    continue
                bb, ok = self._newton(X[idx], Wb, Db)
                if ok and np.all(np.abs(bb) < 30.0):
                    draws.append(bb)
            if len(draws) < 3:
                raise RuntimeError("too few valid bootstrap replicates")
            var = np.atleast_2d(np.cov(np.array(draws), rowvar=False))
            self.bootstrap_coefficients_ = np.array(draws)
        self.variance_method_ = variance
        var = 0.5 * (var + var.T)
        self.variance_matrix_ = var
        se = np.sqrt(np.clip(np.diag(var), 0, np.inf))
        self.standard_errors_ = se
        self.z_scores_ = beta / np.where(se > 0, se, np.nan)
        self.p_values_ = 2.0 * _norm_sf(np.abs(self.z_scores_))
        self.hazard_ratios_ = np.exp(beta)
        self.censoring_survival_ = km_c
        return self
