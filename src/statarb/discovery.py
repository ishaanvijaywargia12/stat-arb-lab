"""Pair discovery on a formation window: correlation pre-filter -> Engle-Granger -> BH -> OU."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from statarb.coint import engle_granger_symmetric, fit_ou, johansen_trace_reject
from statarb.multitest import benjamini_hochberg, bh_adjusted


@dataclass(frozen=True)
class ScreenConfig:
    min_corr: float = 0.3  # Pearson correlation of daily log returns
    min_coverage: float = 0.98  # share of formation days a stock must have a price
    eg_lags: int = 1
    fdr_q: float = 0.05
    min_half_life: float = 2.0
    max_half_life: float = 63.0
    max_pairs: int = 20
    # "bh": only pairs that survive Benjamini-Hochberg at fdr_q (the disciplined selector).
    # "raw": any pair with EG p < raw_alpha (the naive selector most tutorials use).
    selection: str = "bh"
    raw_alpha: float = 0.05


def formation_universe(px: pd.DataFrame, min_coverage: float) -> pd.DataFrame:
    """Log prices of stocks with enough data inside this window only, forward-filled."""
    cov = px.notna().mean()
    keep = cov.index[(cov >= min_coverage) & px.iloc[0].notna()]
    return np.log(px[keep].ffill())


def candidate_pairs(logp: pd.DataFrame, min_corr: float) -> list[tuple[str, str, float]]:
    corr = logp.diff().corr().to_numpy()
    cols = list(logp.columns)
    out = []
    for i, j in combinations(range(len(cols)), 2):
        if corr[i, j] >= min_corr:
            out.append((cols[i], cols[j], float(corr[i, j])))
    return out


def screen_pairs(logp: pd.DataFrame, cfg: ScreenConfig) -> pd.DataFrame:
    """Engle-Granger (both directions, max p) on every pre-filtered pair. One row per pair."""
    rows = []
    for a, b, c in candidate_pairs(logp, cfg.min_corr):
        y, x = logp[a].to_numpy(), logp[b].to_numpy()
        eg = engle_granger_symmetric(y, x, cfg.eg_lags)
        rows.append(
            {
                "a": a,
                "b": b,
                "corr": c,
                "eg_stat": eg.stat,
                "pvalue": eg.pvalue,
                "alpha": eg.alpha,
                "beta": eg.beta,
            }
        )
    cols = ["a", "b", "corr", "eg_stat", "pvalue", "alpha", "beta"]
    return pd.DataFrame(rows, columns=cols)


def select_pairs(logp: pd.DataFrame, screened: pd.DataFrame, cfg: ScreenConfig) -> pd.DataFrame:
    """Apply BH at q (or raw p < raw_alpha), then OU half-life bounds, then keep the
    ``max_pairs`` smallest p-values.

    A stock may appear in more than one pair (no exclusivity rule; this is stated in the
    pre-registration).
    """
    df = screened.copy()
    if df.empty:
        return df.assign(q=[], bh=[], half_life=[], ou_mu=[], spread_sd=[], johansen=[])
    df["q"] = bh_adjusted(df["pvalue"].to_numpy())
    df["bh"] = benjamini_hochberg(df["pvalue"].to_numpy(), cfg.fdr_q)
    keep = df["bh"] if cfg.selection == "bh" else df["pvalue"] < cfg.raw_alpha
    sel = df[keep].copy()
    hl, mu, sd, jo = [], [], [], []
    for r in sel.itertuples():
        s = logp[r.a].to_numpy() - r.beta * logp[r.b].to_numpy()
        ou = fit_ou(s)
        hl.append(ou.half_life)
        mu.append(ou.mu)
        sd.append(float(np.std(s, ddof=1)))
        jo.append(johansen_trace_reject(logp[r.a].to_numpy(), logp[r.b].to_numpy()))
    sel["half_life"], sel["ou_mu"], sel["spread_sd"], sel["johansen"] = hl, mu, sd, jo
    sel = sel[(sel["half_life"] >= cfg.min_half_life) & (sel["half_life"] <= cfg.max_half_life)]
    return sel.sort_values("pvalue").head(cfg.max_pairs).reset_index(drop=True)
