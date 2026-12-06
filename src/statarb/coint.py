"""Cointegration tests, hedge ratios (OLS and Kalman) and Ornstein-Uhlenbeck fitting.

Everything takes log prices. Functions are pure: they only see the arrays they are given, which
is what makes the walk-forward leak tests meaningful.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize
from statsmodels.tsa.adfvalues import mackinnonp
from statsmodels.tsa.vector_ar.vecm import coint_johansen

FloatArray = np.ndarray


@dataclass(frozen=True)
class OLSFit:
    alpha: float
    beta: float
    resid: FloatArray


def ols_hedge(y: FloatArray, x: FloatArray) -> OLSFit:
    """OLS of y on [1, x]: y = alpha + beta * x + e."""
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    alpha, beta = float(coef[0]), float(coef[1])
    return OLSFit(alpha, beta, y - alpha - beta * x)


def adf_tstat(e: FloatArray, lags: int = 1) -> float:
    """ADF t-statistic on a residual series, no deterministic terms (as in Engle-Granger step 2).

    Regression: d e_t = gamma * e_{t-1} + sum_{i=1..lags} phi_i * d e_{t-i} + u_t.
    """
    de = np.diff(e)
    n = de.size - lags
    cols = [e[lags:-1]]
    cols += [de[lags - i : de.size - i] for i in range(1, lags + 1)]
    X = np.column_stack(cols)
    yv = de[lags:]
    coef, *_ = np.linalg.lstsq(X, yv, rcond=None)
    resid = yv - X @ coef
    dof = n - X.shape[1]
    s2 = resid @ resid / dof
    cov = s2 * np.linalg.inv(X.T @ X)
    return float(coef[0] / np.sqrt(cov[0, 0]))


@dataclass(frozen=True)
class EGResult:
    stat: float
    pvalue: float
    alpha: float
    beta: float


def engle_granger(y: FloatArray, x: FloatArray, lags: int = 1) -> EGResult:
    """Two-step Engle-Granger test with MacKinnon (2010) p-values (constant, 2 variables).

    Matches ``statsmodels.tsa.stattools.coint(y, x, maxlag=lags, autolag=None)``; a fixed lag
    keeps it fast and makes the number of tests per pair explicit.
    """
    fit = ols_hedge(y, x)
    stat = adf_tstat(fit.resid, lags)
    p = float(mackinnonp(stat, regression="c", N=2))
    return EGResult(stat, p, fit.alpha, fit.beta)


def engle_granger_symmetric(y: FloatArray, x: FloatArray, lags: int = 1) -> EGResult:
    """Run EG in both directions; report the larger (more conservative) p-value.

    EG depends on which series is the regressand. Taking the max p makes the decision
    order-invariant. The hedge ratio returned is always for y on x.
    """
    a = engle_granger(y, x, lags)
    b = engle_granger(x, y, lags)
    return EGResult(a.stat, max(a.pvalue, b.pvalue), a.alpha, a.beta)


def johansen_trace_reject(y: FloatArray, x: FloatArray, k_ar_diff: int = 1) -> bool:
    """Johansen trace test of rank 0 vs >= 1 at 5% (constant in the cointegrating relation)."""
    res = coint_johansen(np.column_stack([y, x]), det_order=0, k_ar_diff=k_ar_diff)
    return bool(res.lr1[0] > res.cvt[0, 1])


@dataclass(frozen=True)
class KalmanOutput:
    beta: FloatArray  # filtered beta_t (uses data up to and including t)
    alpha: FloatArray
    innovation: FloatArray  # y_t - prediction from state at t-1 (one-step-ahead error)
    innovation_var: FloatArray


def kalman_hedge(
    y: FloatArray,
    x: FloatArray,
    delta: float = 1e-4,
    obs_var: float = 1e-3,
    init_beta: float = 0.0,
    init_alpha: float = 0.0,
    init_var: float = 1.0,
) -> KalmanOutput:
    """Time-varying hedge ratio: y_t = beta_t x_t + alpha_t + eps, (beta, alpha) random walk.

    State noise covariance is ``delta / (1 - delta) * I`` (Chan, *Algorithmic Trading*, 2013).
    Strictly causal: the innovation at t uses the state estimated from data up to t-1.
    """
    n = y.size
    theta = np.array([init_beta, init_alpha], dtype=float)
    P = np.eye(2) * init_var
    Vw = delta / (1.0 - delta) * np.eye(2)
    beta = np.empty(n)
    alpha = np.empty(n)
    innov = np.empty(n)
    qv = np.empty(n)
    for t in range(n):
        F = np.array([x[t], 1.0])
        R = P + Vw  # prior covariance
        yhat = F @ theta
        Q = F @ R @ F + obs_var
        e = y[t] - yhat
        K = R @ F / Q
        theta = theta + K * e
        P = R - np.outer(K, F) @ R
        beta[t], alpha[t], innov[t], qv[t] = theta[0], theta[1], e, Q
    return KalmanOutput(beta, alpha, innov, qv)


@dataclass(frozen=True)
class OUFit:
    theta: float  # mean-reversion speed per day
    mu: float
    sigma: float
    half_life: float  # days; inf if no mean reversion
    loglik: float


def _ou_negloglik(params: FloatArray, x0: FloatArray, x1: FloatArray, dt: float) -> float:
    log_theta, mu, log_sigma = params
    theta, sigma = np.exp(log_theta), np.exp(log_sigma)
    a = np.exp(-theta * dt)
    m = mu + (x0 - mu) * a
    v = sigma**2 * (1 - a**2) / (2 * theta)
    r = x1 - m
    return float(0.5 * np.sum(np.log(2 * np.pi * v) + r**2 / v))


def fit_ou(s: FloatArray, dt: float = 1.0) -> OUFit:
    """Exact (conditional) maximum likelihood fit of an Ornstein-Uhlenbeck process.

    dX = theta (mu - X) dt + sigma dW, observed every ``dt`` days. Initialised from the
    AR(1) regression X_{t+1} = c + b X_t + e, which is the closed-form conditional MLE when b < 1.
    """
    x0, x1 = s[:-1], s[1:]
    b, c = np.polyfit(x0, x1, 1)
    if not 0 < b < 1:
        return OUFit(0.0, float(np.mean(s)), float(np.std(np.diff(s))), np.inf, np.nan)
    theta0 = -np.log(b) / dt
    mu0 = c / (1 - b)
    resid_sd = np.std(x1 - (c + b * x0))
    sigma0 = resid_sd * np.sqrt(2 * theta0 / (1 - b**2))
    res = optimize.minimize(
        _ou_negloglik,
        np.array([np.log(theta0), mu0, np.log(sigma0)]),
        args=(x0, x1, dt),
        method="Nelder-Mead",
        options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000},
    )
    theta = float(np.exp(res.x[0]))
    return OUFit(
        theta=theta,
        mu=float(res.x[1]),
        sigma=float(np.exp(res.x[2])),
        half_life=float(np.log(2) / theta),
        loglik=float(-res.fun),
    )
