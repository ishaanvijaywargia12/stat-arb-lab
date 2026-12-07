"""Optional numba hot path for the Kalman hedge filter (``pip install -e .[fast]``).

Same model and outputs as ``statarb.coint.kalman_hedge``; the 2x2 algebra is written out by hand
so numba compiles it to straight-line code. ``scripts/bench_kalman.py`` compares the two.
"""

from __future__ import annotations

import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover - numba is optional
    njit = None


def _kalman_loop(
    y: np.ndarray,
    x: np.ndarray,
    delta: float,
    obs_var: float,
    init_beta: float,
    init_alpha: float,
    init_var: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = y.size
    b, a = init_beta, init_alpha
    p00, p01, p11 = init_var, 0.0, init_var
    w = delta / (1.0 - delta)
    beta = np.empty(n)
    alpha = np.empty(n)
    innov = np.empty(n)
    qv = np.empty(n)
    for t in range(n):
        r00, r01, r11 = p00 + w, p01, p11 + w
        f0 = x[t]
        rf0 = r00 * f0 + r01
        rf1 = r01 * f0 + r11
        q = f0 * rf0 + rf1 + obs_var
        e = y[t] - (b * f0 + a)
        k0, k1 = rf0 / q, rf1 / q
        b += k0 * e
        a += k1 * e
        p00 = r00 - k0 * rf0
        p01 = r01 - k0 * rf1
        p11 = r11 - k1 * rf1
        beta[t], alpha[t], innov[t], qv[t] = b, a, e, q
    return beta, alpha, innov, qv


kalman_loop_numba = njit(cache=True)(_kalman_loop) if njit is not None else None


def kalman_hedge_fast(
    y: np.ndarray,
    x: np.ndarray,
    delta: float = 1e-4,
    obs_var: float = 1e-3,
    init_beta: float = 0.0,
    init_alpha: float = 0.0,
    init_var: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(beta, alpha, innovation, innovation_var), numba-compiled when available."""
    fn = kalman_loop_numba if kalman_loop_numba is not None else _kalman_loop
    return fn(
        np.ascontiguousarray(y, dtype=np.float64),
        np.ascontiguousarray(x, dtype=np.float64),
        delta,
        obs_var,
        init_beta,
        init_alpha,
        init_var,
    )
