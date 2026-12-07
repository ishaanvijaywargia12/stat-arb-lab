"""Performance statistics with honest uncertainty.

* Sharpe ratio standard error under non-normal i.i.d. returns (Mertens 2002; Lo 2002).
* Stationary bootstrap confidence intervals (Politis & Romano 1994).
* Probabilistic and Deflated Sharpe Ratio (Bailey & Lopez de Prado 2012, 2014).
* Probability of Backtest Overfitting via CSCV (Bailey, Borwein, Lopez de Prado & Zhu 2017).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252
EULER_GAMMA = 0.5772156649015329


def sharpe(r: np.ndarray, periods: int = TRADING_DAYS) -> float:
    """Annualised Sharpe ratio of excess returns (risk-free = 0; see README)."""
    r = np.asarray(r, dtype=float)
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(periods)) if sd > 0 else 0.0


def sharpe_se(r: np.ndarray, periods: int = TRADING_DAYS) -> float:
    """Standard error of the annualised Sharpe, allowing skew and kurtosis (Mertens 2002).

    Per-period: Var(SR) = (1 + SR^2/2 - g3 SR + (g4 - 3)/4 SR^2) / T.
    """
    r = np.asarray(r, dtype=float)
    if r.std(ddof=1) == 0:
        return float("nan")  # e.g. a strategy that never traded
    sr = r.mean() / r.std(ddof=1)
    g3 = stats.skew(r)
    g4 = stats.kurtosis(r, fisher=False)
    var = (1 + 0.5 * sr**2 - g3 * sr + (g4 - 3) / 4 * sr**2) / r.size
    return float(np.sqrt(var * periods))


def stationary_bootstrap_indices(n: int, mean_block: float, rng: np.random.Generator) -> np.ndarray:
    """One resample of 0..n-1: blocks with geometric lengths (mean ``mean_block``), wrapping."""
    p = 1.0 / mean_block
    idx = np.empty(n, dtype=np.int64)
    idx[0] = rng.integers(n)
    new_block = rng.random(n) < p
    starts = rng.integers(n, size=n)
    for t in range(1, n):
        idx[t] = starts[t] if new_block[t] else (idx[t - 1] + 1) % n
    return idx


def bootstrap_ci(
    r: np.ndarray,
    stat: Callable[[np.ndarray], float],
    n_boot: int = 2000,
    mean_block: float = 20.0,
    level: float = 0.95,
    seed: int = 0,
) -> tuple[float, float, np.ndarray]:
    """Percentile CI of ``stat`` under the stationary bootstrap. Returns (lo, hi, draws)."""
    rng = np.random.default_rng(seed)
    r = np.asarray(r, dtype=float)
    draws = np.array(
        [stat(r[stationary_bootstrap_indices(r.size, mean_block, rng)]) for _ in range(n_boot)]
    )
    a = (1 - level) / 2
    return float(np.quantile(draws, a)), float(np.quantile(draws, 1 - a)), draws


def probabilistic_sharpe(r: np.ndarray, sr_benchmark: float = 0.0) -> float:
    """PSR: P(true per-period SR > benchmark), benchmark given per period (not annualised).

    Returns NaN for a constant series (no trades), where the question has no answer.
    """
    r = np.asarray(r, dtype=float)
    if r.std(ddof=1) == 0:
        return float("nan")
    sr = r.mean() / r.std(ddof=1)
    g3 = stats.skew(r)
    g4 = stats.kurtosis(r, fisher=False)
    denom = np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr**2)
    return float(stats.norm.cdf((sr - sr_benchmark) * np.sqrt(r.size - 1) / denom))


def expected_max_sharpe(sr_variance: float, n_trials: int) -> float:
    """E[max of N per-period Sharpe estimates] under the null of zero true Sharpe (BLdP 2014)."""
    if n_trials < 2:
        return 0.0
    z1 = stats.norm.ppf(1 - 1 / n_trials)
    z2 = stats.norm.ppf(1 - 1 / (n_trials * np.e))
    return float(np.sqrt(sr_variance) * ((1 - EULER_GAMMA) * z1 + EULER_GAMMA * z2))


@dataclass(frozen=True)
class DSRResult:
    dsr: float
    sr0_per_period: float
    n_trials: int


def deflated_sharpe(r: np.ndarray, trial_sharpes_per_period: np.ndarray) -> DSRResult:
    """DSR = PSR against the expected maximum Sharpe of the trials that were run."""
    v = float(np.var(trial_sharpes_per_period, ddof=1))
    sr0 = expected_max_sharpe(v, len(trial_sharpes_per_period))
    return DSRResult(probabilistic_sharpe(r, sr0), sr0, len(trial_sharpes_per_period))


@dataclass(frozen=True)
class PBOResult:
    pbo: float
    logits: np.ndarray
    n_splits: int
    is_best_oos_rank: np.ndarray  # relative OOS rank of each split's IS winner (0..1)


def pbo_cscv(returns: pd.DataFrame, n_blocks: int = 16) -> PBOResult:
    """Combinatorially symmetric cross-validation over a T x N matrix of strategy returns.

    Split rows into ``n_blocks`` contiguous blocks; for every choice of half the blocks as
    in-sample, pick the config with the best IS Sharpe and record its OOS relative rank w.
    logit = log(w / (1 - w)); PBO = share of splits with logit <= 0 (IS winner below the OOS
    median).
    """
    m = returns.to_numpy(dtype=float)
    t, n = m.shape
    blocks = np.array_split(np.arange(t), n_blocks)
    logits, ranks = [], []
    for is_blocks in combinations(range(n_blocks), n_blocks // 2):
        is_idx = np.concatenate([blocks[b] for b in is_blocks])
        oos_idx = np.concatenate([blocks[b] for b in range(n_blocks) if b not in is_blocks])
        sr_is = _col_sharpe(m[is_idx])
        sr_oos = _col_sharpe(m[oos_idx])
        best = int(np.argmax(sr_is))
        # Relative rank in (0,1): (rank among N, 1 = worst) / (N + 1).
        w = (stats.rankdata(sr_oos)[best]) / (n + 1)
        ranks.append(w)
        logits.append(np.log(w / (1 - w)))
    lg = np.array(logits)
    return PBOResult(float(np.mean(lg <= 0)), lg, len(lg), np.array(ranks))


def _col_sharpe(m: np.ndarray) -> np.ndarray:
    sd = m.std(axis=0, ddof=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(sd > 0, m.mean(axis=0) / sd, 0.0)
    return out


def max_drawdown(r: np.ndarray) -> float:
    """Max peak-to-trough fall of cumulative (additive) P&L, as a positive number."""
    eq = np.cumsum(np.asarray(r, dtype=float))
    return float(np.max(np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:] - eq, initial=0.0))


def summary(r: pd.Series) -> dict[str, float]:
    x = r.to_numpy(dtype=float)
    return {
        "days": int(x.size),
        "ann_return": float(x.mean() * TRADING_DAYS),
        "ann_vol": float(x.std(ddof=1) * np.sqrt(TRADING_DAYS)),
        "sharpe": sharpe(x),
        "sharpe_se": sharpe_se(x),
        "max_drawdown": max_drawdown(x),
        "share_days_invested": float(np.mean(x != 0)),
    }
