"""Synthetic price panels with known ground truth, used by the test-suite."""

from __future__ import annotations

import numpy as np
import pandas as pd


def ou_path(n: int, theta: float, mu: float, sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Exact discretisation of an OU process sampled daily, started at its mean."""
    a = np.exp(-theta)
    sd = sigma * np.sqrt((1 - a**2) / (2 * theta))
    out = np.empty(n)
    out[0] = mu
    shocks = rng.standard_normal(n) * sd
    for t in range(1, n):
        out[t] = mu + (out[t - 1] - mu) * a + shocks[t]
    return out


def random_walk_logprices(
    n: int, k: int, rng: np.random.Generator, vol: float = 0.015, start: float = 4.6
) -> np.ndarray:
    """k independent driftless random walks in log price (shape n x k)."""
    return start + np.cumsum(rng.standard_normal((n, k)) * vol, axis=0)


def cointegrated_pair(
    n: int,
    rng: np.random.Generator,
    beta: float = 1.2,
    alpha: float = 0.3,
    theta: float = np.log(2) / 10,
    spread_sigma: float = 0.01,
    vol: float = 0.015,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(log y, log x, spread) with log y = alpha + beta log x + OU spread (half-life ln2/theta)."""
    x = random_walk_logprices(n, 1, rng, vol)[:, 0]
    s = ou_path(n, theta, 0.0, spread_sigma, rng)
    return alpha + beta * x + s, x, s


def panel(
    n: int,
    n_random: int,
    n_pairs: int,
    rng: np.random.Generator,
    start: str = "2015-01-01",
    half_life: float = 2.5,
) -> tuple[pd.DataFrame, set[tuple[str, str]]]:
    """A price panel of independent random walks plus ``n_pairs`` planted cointegrated pairs.

    Returns (prices, true pairs). Prices are exp(log price); dates are business days.
    """
    cols: dict[str, np.ndarray] = {}
    truth: set[tuple[str, str]] = set()
    rw = random_walk_logprices(n, n_random, rng)
    for i in range(n_random):
        cols[f"RW{i:03d}"] = rw[:, i]
    for j in range(n_pairs):
        y, x, _ = cointegrated_pair(
            n, rng, beta=float(rng.uniform(0.6, 1.5)), theta=np.log(2) / half_life
        )
        a, b = f"CA{j:02d}", f"CB{j:02d}"
        cols[a], cols[b] = y, x
        truth.add((a, b))
    idx = pd.bdate_range(start, periods=n)
    return pd.DataFrame(np.exp(np.column_stack(list(cols.values()))), idx, list(cols)), truth
