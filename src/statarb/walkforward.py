"""Walk-forward: formation window -> pair selection -> trading window, rolled every half-year.

Look-ahead guard: everything that decides *what* to trade (universe, tests, hedge ratio, z-score
mean/sd, OU half-life) is computed from ``px.iloc[f0:f1]``; the trading window only feeds the
causal z-score and the P&L. ``tests/test_no_lookahead.py`` checks this by corrupting the future.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
import pandas as pd

from statarb.backtest import CostModel, PairResult, RuleConfig, simulate_pair
from statarb.coint import engle_granger_symmetric, kalman_hedge, ols_hedge
from statarb.discovery import (
    ScreenConfig,
    candidate_pairs,
    formation_universe,
    screen_pairs,
    select_pairs,
)
from statarb.multitest import benjamini_hochberg

Selector = Literal["coint", "corr", "random"]
Hedge = Literal["ols", "kalman"]


@dataclass(frozen=True)
class WFConfig:
    formation_days: int = 252
    hedge: Hedge = "ols"
    kalman_delta: float = 1e-5
    rule: RuleConfig = field(default_factory=RuleConfig)
    screen: ScreenConfig = field(default_factory=ScreenConfig)
    cost: CostModel = field(default_factory=CostModel)
    selector: Selector = "coint"
    seed: int = 0  # only used by the random selector

    def label(self) -> str:
        sel = self.selector if self.selector != "coint" else self.screen.selection
        return f"{sel}_F{self.formation_days}_z{self.rule.z_in:g}_{self.hedge}"


@dataclass
class WindowResult:
    start: pd.Timestamp
    end: pd.Timestamp
    n_universe: int
    n_candidates: int
    n_raw: int  # EG p < 0.05 without correction
    n_bh: int
    pairs: pd.DataFrame
    oos_net: pd.Series  # daily portfolio return in the trading window
    oos_gross: pd.Series
    is_net: pd.Series  # same rule run on the formation window (in-sample)
    n_trades: int
    n_stops: int
    persist: list[bool]  # pair still EG-cointegrated (p<0.05) inside the trading window


@dataclass
class WFResult:
    config: WFConfig
    windows: list[WindowResult]

    @property
    def net(self) -> pd.Series:
        return pd.concat([w.oos_net for w in self.windows])

    @property
    def gross(self) -> pd.Series:
        return pd.concat([w.oos_gross for w in self.windows])

    def window_table(self) -> pd.DataFrame:
        rows = []
        for w in self.windows:
            rows.append(
                {
                    "start": w.start.date(),
                    "end": w.end.date(),
                    "universe": w.n_universe,
                    "candidates": w.n_candidates,
                    "raw_p<0.05": w.n_raw,
                    "bh_q0.05": w.n_bh,
                    "traded_pairs": len(w.pairs),
                    "trades": w.n_trades,
                    "stops": w.n_stops,
                    "is_return": float(w.is_net.sum()),
                    "oos_return": float(w.oos_net.sum()),
                    "persist_rate": float(np.mean(w.persist)) if w.persist else np.nan,
                }
            )
        return pd.DataFrame(rows)


def half_year_starts(index: pd.DatetimeIndex, first: str, last: str) -> list[pd.Timestamp]:
    """First trading day of every Jan/Jul between ``first`` and ``last`` (inclusive)."""
    out = []
    for y in range(pd.Timestamp(first).year, pd.Timestamp(last).year + 1):
        for m in (1, 7):
            d = pd.Timestamp(year=y, month=m, day=1)
            if pd.Timestamp(first) <= d <= pd.Timestamp(last):
                pos = index.searchsorted(d)
                if pos < len(index):
                    out.append(index[pos])
    return out


def _zscores(
    la_f: np.ndarray,
    lb_f: np.ndarray,
    la_t: np.ndarray,
    lb_t: np.ndarray,
    cfg: WFConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(z_formation, beta_formation, z_trading, beta_trading); causal in the trading window."""
    fit = ols_hedge(la_f, lb_f)
    if cfg.hedge == "ols":
        mu, sd = float(np.mean(fit.resid)), float(np.std(fit.resid, ddof=1))
        z_f = (fit.resid - mu) / sd
        z_t = (la_t - fit.alpha - fit.beta * lb_t - mu) / sd
        return z_f, np.full(la_f.size, fit.beta), z_t, np.full(la_t.size, fit.beta)
    obs_var = float(np.var(fit.resid, ddof=1))
    y = np.concatenate([la_f, la_t])
    x = np.concatenate([lb_f, lb_t])
    k = kalman_hedge(
        y, x, delta=cfg.kalman_delta, obs_var=obs_var, init_beta=fit.beta, init_alpha=fit.alpha
    )
    z = k.innovation / np.sqrt(k.innovation_var)
    nf = la_f.size
    return z[:nf], k.beta[:nf], z[nf:], k.beta[nf:]


def _pick(
    logp_f: pd.DataFrame, cfg: WFConfig, rng: np.random.Generator
) -> tuple[pd.DataFrame, int, int, int]:
    """Choose pairs from formation data only. Returns (pairs a/b, n_candidates, n_raw, n_bh)."""
    sc = cfg.screen
    if cfg.selector == "coint":
        screened = screen_pairs(logp_f, sc)
        n_raw = int((screened["pvalue"] < 0.05).sum())
        n_bh = int(benjamini_hochberg(screened["pvalue"].to_numpy(), sc.fdr_q).sum())
        return select_pairs(logp_f, screened, sc), len(screened), n_raw, n_bh
    if cfg.selector == "corr":
        cands = candidate_pairs(logp_f, sc.min_corr)
        df = pd.DataFrame(cands, columns=["a", "b", "corr"]).sort_values("corr", ascending=False)
        return df.head(sc.max_pairs).reset_index(drop=True), len(cands), 0, 0
    cols = list(logp_f.columns)
    seen: set[tuple[str, str]] = set()
    while len(seen) < min(sc.max_pairs, len(cols) * (len(cols) - 1) // 2):
        i, j = sorted(rng.choice(len(cols), size=2, replace=False))
        seen.add((cols[i], cols[j]))
    return pd.DataFrame(sorted(seen), columns=["a", "b"]), 0, 0, 0


def run_window(
    px: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    cfg: WFConfig,
    rng: np.random.Generator,
) -> WindowResult:
    """One formation/trading cycle. ``start``/``end`` bound the trading window (inclusive)."""
    i0 = px.index.get_loc(start)
    i1 = px.index.get_loc(end) + 1
    f0 = i0 - cfg.formation_days
    if f0 < 0:
        raise ValueError(f"not enough history before {start.date()}")
    form = px.iloc[f0:i0]
    trade = px.iloc[i0:i1]
    logp_f = formation_universe(form, cfg.screen.min_coverage)
    pairs, n_cand, n_raw, n_bh = _pick(logp_f, cfg, rng)

    slots = cfg.screen.max_pairs
    oos_net = np.zeros(len(trade))
    oos_gross = np.zeros(len(trade))
    is_net = np.zeros(len(form))
    n_trades = n_stops = 0
    persist: list[bool] = []
    for r in pairs.itertuples():
        la_f, lb_f = logp_f[r.a].to_numpy(), logp_f[r.b].to_numpy()
        pa_t, pb_t = trade[r.a].to_numpy(), trade[r.b].to_numpy()
        la_t, lb_t = np.log(_ffill_keep_nan(pa_t)), np.log(_ffill_keep_nan(pb_t))
        z_f, beta_f, z_t, beta_t = _zscores(la_f, lb_f, la_t, lb_t, cfg)
        res_t: PairResult = simulate_pair(pa_t, pb_t, z_t, beta_t, cfg.rule, cfg.cost)
        res_f = simulate_pair(np.exp(la_f), np.exp(lb_f), z_f, beta_f, cfg.rule, cfg.cost)
        oos_net += res_t.ret / slots
        oos_gross += res_t.gross / slots
        is_net += res_f.ret / slots
        n_trades += res_t.n_trades
        n_stops += res_t.n_stops
        ok = np.isfinite(la_t) & np.isfinite(lb_t)
        if ok.sum() >= 60:
            persist.append(engle_granger_symmetric(la_t[ok], lb_t[ok]).pvalue < 0.05)
    return WindowResult(
        start=trade.index[0],
        end=trade.index[-1],
        n_universe=logp_f.shape[1],
        n_candidates=n_cand,
        n_raw=n_raw,
        n_bh=n_bh,
        pairs=pairs,
        oos_net=pd.Series(oos_net, trade.index),
        oos_gross=pd.Series(oos_gross, trade.index),
        is_net=pd.Series(is_net, form.index),
        n_trades=n_trades,
        n_stops=n_stops,
        persist=persist,
    )


def _ffill_keep_nan(a: np.ndarray) -> np.ndarray:
    """Forward-fill gaps but keep leading NaNs (a stock that is missing from day 0)."""
    return pd.Series(a).ffill().to_numpy()


def run_walkforward(
    px: pd.DataFrame, cfg: WFConfig, first: str, last: str, until: str | None = None
) -> WFResult:
    """Trade every half-year window starting between ``first`` and ``last``.

    ``until`` truncates the data (the development run passes the holdout start here, so the
    code physically cannot see later prices).
    """
    if until is not None:
        px = px.loc[: pd.Timestamp(until) - pd.Timedelta(days=1)]
    starts = half_year_starts(px.index, first, last)
    rng = np.random.default_rng(cfg.seed)
    windows = []
    for k, s in enumerate(starts):
        nxt = starts[k + 1] if k + 1 < len(starts) else None
        end = px.index[px.index.get_loc(nxt) - 1] if nxt is not None else _half_year_end(px, s)
        windows.append(run_window(px, s, end, cfg, rng))
    return WFResult(cfg, windows)


def _half_year_end(px: pd.DataFrame, start: pd.Timestamp) -> pd.Timestamp:
    month_end = 6 if start.month <= 6 else 12
    limit = pd.Timestamp(year=start.year, month=month_end, day=30 if month_end == 6 else 31)
    return px.index[px.index <= limit][-1]


def config_grid(base: WFConfig) -> list[WFConfig]:
    """The 12 pre-registered variants used for the Deflated Sharpe Ratio and PBO."""
    out = []
    for f in (252, 504):
        for z in (1.5, 2.0, 2.5):
            for h in ("ols", "kalman"):
                out.append(
                    replace(base, formation_days=f, hedge=h, rule=replace(base.rule, z_in=z))
                )
    return out
