"""Multiple-testing control: Benjamini-Hochberg FDR and a permutation null for pair screens."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd


def benjamini_hochberg(pvals: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Boolean mask of hypotheses rejected by the BH step-up procedure at FDR level q.

    Finds the largest k with p_(k) <= k q / m and rejects p_(1..k). Valid under independence and
    positive regression dependence (PRDS), which is the standard assumption for pair screens.
    """
    p = np.asarray(pvals, dtype=float)
    m = p.size
    if m == 0:
        return np.zeros(0, dtype=bool)
    order = np.argsort(p)
    thresh = q * np.arange(1, m + 1) / m
    below = p[order] <= thresh
    reject = np.zeros(m, dtype=bool)
    if below.any():
        k = int(np.max(np.nonzero(below)[0]))
        reject[order[: k + 1]] = True
    return reject


def bh_adjusted(pvals: np.ndarray) -> np.ndarray:
    """BH-adjusted p-values (q-values in the BH sense)."""
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(adj, 1.0)
    return out


def joint_day_shuffle(logp: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Null panel: permute the order of days, applying the SAME permutation to every stock.

    Each day's cross-section of returns is kept, so the return correlation matrix (and hence the
    correlation pre-filter) is unchanged. But the time order is now i.i.d., so no spread can
    error-correct: any pair that still "passes" a cointegration test is a false discovery.
    Missing returns stay missing on their (permuted) day.
    """
    r = logp.diff().iloc[1:]
    perm = rng.permutation(len(r))
    rp = r.iloc[perm].to_numpy()
    start = logp.iloc[0].to_numpy()
    levels = start + np.nancumsum(rp, axis=0)
    levels[np.isnan(rp)] = np.nan
    out = np.vstack([start, levels])
    return pd.DataFrame(out, index=logp.index, columns=logp.columns)


def permutation_null_counts(
    logp: pd.DataFrame,
    screen: Callable[[pd.DataFrame], pd.DataFrame],
    n_perm: int,
    q: float,
    alpha: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Re-run the full screen on ``n_perm`` shuffled panels; count raw and BH discoveries."""
    rows = []
    for i in range(n_perm):
        res = screen(joint_day_shuffle(logp, rng))
        p = res["pvalue"].to_numpy()
        rows.append(
            {
                "perm": i,
                "n_tested": int(p.size),
                "n_raw": int((p < alpha).sum()),
                "n_bh": int(benjamini_hochberg(p, q).sum()),
            }
        )
    return pd.DataFrame(rows)
