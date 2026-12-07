"""Every analysis in the pre-registration, for one period ("dev" or "holdout").

Writes ``results/<period>/summary.json`` plus CSV tables and the daily return matrix.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sps

from statarb.backtest import CostModel
from statarb.coint import engle_granger_symmetric
from statarb.discovery import ScreenConfig, formation_universe, screen_pairs
from statarb.multitest import permutation_null_counts
from statarb.stats import (
    TRADING_DAYS,
    bootstrap_ci,
    deflated_sharpe,
    pbo_cscv,
    probabilistic_sharpe,
    sharpe,
    summary,
)
from statarb.synthetic import cointegrated_pair
from statarb.walkforward import WFConfig, WFResult, config_grid, half_year_starts, run_walkforward


@dataclass(frozen=True)
class Period:
    name: str
    first: str  # first trading-window start
    last: str  # last trading-window start
    until: str | None  # data cut-off (exclusive)


PERIODS = {
    "dev": Period("dev", "2016-07-01", "2020-07-01", "2021-01-01"),
    "holdout": Period("holdout", "2021-01-01", "2025-07-01", None),
}
# Configs with a 504-day formation need 2 years of history; in dev they start one year later.
DEV_FIRST_504 = "2017-07-01"

N_RANDOM_SEEDS = 200
N_PERM = 100
BOOT = {"n_boot": 2000, "mean_block": 20.0}


def primary_config(selection: str = "raw") -> WFConfig:
    return WFConfig(screen=ScreenConfig(selection=selection))


def _run(px: pd.DataFrame, cfg: WFConfig, period: Period) -> WFResult:
    first = period.first
    if cfg.formation_days > 252 and period.name == "dev":
        first = DEV_FIRST_504
    return run_walkforward(px, cfg, first, period.last, until=period.until)


def _sharpe_block(r: pd.Series, seed: int = 0) -> dict[str, float]:
    x = r.to_numpy()
    lo, hi, _ = bootstrap_ci(x, sharpe, seed=seed, **BOOT)
    out = summary(r)
    out.update(
        {"sharpe_ci_lo": lo, "sharpe_ci_hi": hi, "p_sharpe_gt0": 1 - probabilistic_sharpe(x)}
    )
    return out


def _null_for_window(args: tuple[pd.DataFrame, ScreenConfig, int, int]) -> dict[str, object]:
    form, sc, n_perm, seed = args
    logp = formation_universe(form, sc.min_coverage)
    real = screen_pairs(logp, sc)
    from statarb.multitest import benjamini_hochberg

    null = permutation_null_counts(
        logp, lambda lp: screen_pairs(lp, sc), n_perm, sc.fdr_q, 0.05, np.random.default_rng(seed)
    )
    n_raw = int((real["pvalue"] < 0.05).sum())
    n_bh = int(benjamini_hochberg(real["pvalue"].to_numpy(), sc.fdr_q).sum())
    return {
        "formation_end": str(form.index[-1].date()),
        "n_tested": len(real),
        "real_raw": n_raw,
        "real_bh": n_bh,
        "null_raw_mean": float(null["n_raw"].mean()),
        "null_raw_p95": float(null["n_raw"].quantile(0.95)),
        "null_bh_mean": float(null["n_bh"].mean()),
        "null_bh_p95": float(null["n_bh"].quantile(0.95)),
        "p_raw": float((1 + (null["n_raw"] >= n_raw).sum()) / (1 + n_perm)),
        "p_bh": float((1 + (null["n_bh"] >= n_bh).sum()) / (1 + n_perm)),
        "expected_raw_if_uniform": 0.05 * len(real),
    }


def permutation_study(px: pd.DataFrame, period: Period, n_perm: int = N_PERM) -> pd.DataFrame:
    sc = primary_config().screen
    data = px if period.until is None else px.loc[: pd.Timestamp(period.until) - pd.Timedelta(1)]
    jobs = []
    for k, s in enumerate(half_year_starts(data.index, period.first, period.last)):
        i0 = data.index.get_loc(s)
        jobs.append((data.iloc[i0 - 252 : i0], sc, n_perm, 1000 + k))
    with ProcessPoolExecutor(max_workers=max(1, (os.cpu_count() or 2) - 1)) as ex:
        rows = list(ex.map(_null_for_window, jobs))
    return pd.DataFrame(rows)


def power_curve(
    half_lives: tuple[float, ...] = (2.5, 5, 10, 20, 40),
    lengths: tuple[int, ...] = (126, 252, 504),
    n_sims: int = 400,
    seed: int = 0,
) -> pd.DataFrame:
    """Share of truly cointegrated synthetic pairs that the symmetric EG test flags at 5%.

    Spread stationary sd is held at 5% (log) so only the half-life changes.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for T in lengths:
        for hl in half_lives:
            theta = np.log(2) / hl
            sigma = 0.05 * np.sqrt(2 * theta)
            hits = 0
            for _ in range(n_sims):
                y, x, _ = cointegrated_pair(T, rng, theta=theta, spread_sigma=sigma)
                hits += engle_granger_symmetric(y, x).pvalue < 0.05
            rows.append({"T": T, "half_life": hl, "power": hits / n_sims})
    return pd.DataFrame(rows)


def run_period(px: pd.DataFrame, index_px: pd.DataFrame, period_name: str, out: Path) -> dict:
    period = PERIODS[period_name]
    out.mkdir(parents=True, exist_ok=True)
    res: dict[str, object] = {"period": period.__dict__}

    naive = _run(px, primary_config("raw"), period)
    bh = _run(px, primary_config("bh"), period)
    corr = _run(px, replace(primary_config(), selector="corr"), period)
    days = naive.net.index

    # --- H2: net edge -------------------------------------------------------------------------
    blocks = {"naive": _sharpe_block(naive.net), "bh": _sharpe_block(bh.net, seed=1)}
    blocks["naive_gross"] = _sharpe_block(naive.gross, seed=2)
    blocks["corr"] = _sharpe_block(corr.net, seed=3)
    # A strategy that never trades has no evidence of edge: its p-value is taken as 1 (this
    # NaN handling was added after the holdout run; see PREREGISTRATION.md deviations).
    p = np.nan_to_num(
        np.array([blocks["naive"]["p_sharpe_gt0"], blocks["bh"]["p_sharpe_gt0"]]), nan=1.0
    )
    order = np.argsort(p)
    holm = np.empty(2)
    holm[order[0]] = min(1.0, 2 * p[order[0]])
    holm[order[1]] = min(1.0, max(holm[order[0]], p[order[1]]))
    blocks["naive"]["p_holm"], blocks["bh"]["p_holm"] = float(holm[0]), float(holm[1])

    # --- Grid: DSR and PBO ----------------------------------------------------------------------
    grid = {c.label(): _run(px, c, period).net for c in config_grid(primary_config("raw"))}
    gm = pd.DataFrame(grid).dropna()
    trial_sr = np.array([gm[c].mean() / gm[c].std(ddof=1) for c in gm.columns])
    dsr = deflated_sharpe(naive.net.loc[gm.index].to_numpy(), trial_sr)
    pbo = pbo_cscv(gm, n_blocks=16)
    res["grid"] = {
        "sharpe": {c: sharpe(gm[c].to_numpy()) for c in gm.columns},
        "days_common": int(len(gm)),
        "dsr": dsr.dsr,
        "dsr_sr0_annual": dsr.sr0_per_period * np.sqrt(TRADING_DAYS),
        "pbo": pbo.pbo,
        "pbo_splits": pbo.n_splits,
    }
    gm.to_csv(out / "grid_returns.csv")

    # --- H3: random pairs -----------------------------------------------------------------------
    rand_sr, rand_persist = [], []
    for s in range(N_RANDOM_SEEDS):
        r = _run(px, replace(primary_config(), selector="random", seed=s), period)
        rand_sr.append(sharpe(r.net.to_numpy()))
        rand_persist.extend(p for w in r.windows for p in w.persist)
    rand_sr_a = np.array(rand_sr)
    naive_sr = blocks["naive"]["sharpe"]
    res["random_pairs"] = {
        "n_seeds": N_RANDOM_SEEDS,
        "sharpe_mean": float(rand_sr_a.mean()),
        "sharpe_p05": float(np.quantile(rand_sr_a, 0.05)),
        "sharpe_p95": float(np.quantile(rand_sr_a, 0.95)),
        "p_naive_beats_random": float((1 + (rand_sr_a >= naive_sr).sum()) / (1 + rand_sr_a.size)),
    }
    pd.Series(rand_sr_a, name="sharpe").to_csv(out / "random_pair_sharpes.csv", index=False)

    # --- H4: persistence ------------------------------------------------------------------------
    naive_persist = [p for w in naive.windows for p in w.persist]
    a, b = sum(naive_persist), len(naive_persist) - sum(naive_persist)
    c, d = sum(rand_persist), len(rand_persist) - sum(rand_persist)
    _, fisher_p = sps.fisher_exact([[a, b], [c, d]], alternative="greater")
    res["persistence"] = {
        "naive_rate": a / max(1, a + b),
        "naive_n": a + b,
        "random_rate": c / max(1, c + d),
        "random_n": c + d,
        "fisher_p_greater": float(fisher_p),
        "naive_break_rate": 1 - a / max(1, a + b),
    }

    # --- Secondary ------------------------------------------------------------------------------
    wt = naive.window_table()
    is_sr, oos_sr = [], []
    for w in naive.windows:
        is_sr.append(sharpe(w.is_net.to_numpy()))
        oos_sr.append(sharpe(w.oos_net.to_numpy()))
    wt["is_sharpe"], wt["oos_sharpe"] = is_sr, oos_sr
    wt.to_csv(out / "windows_naive.csv", index=False)
    bh.window_table().to_csv(out / "windows_bh.csv", index=False)
    res["is_vs_oos"] = {
        "is_sharpe_mean": float(np.mean(is_sr)),
        "oos_sharpe_mean": float(np.mean(oos_sr)),
        "oos_sharpe_full_period": naive_sr,
    }
    res["johansen_agreement"] = _johansen_agreement(naive)
    res["trades"] = {
        "naive_trades": int(wt["trades"].sum()),
        "naive_stops": int(wt["stops"].sum()),
        "bh_traded_pairs": int(sum(len(w.pairs) for w in bh.windows)),
        "bh_trades": int(sum(w.n_trades for w in bh.windows)),
    }
    sens = {}
    for name, cfg in {
        "cost_x0": replace(primary_config(), cost=CostModel(scale=0.0)),
        "cost_x2": replace(primary_config(), cost=CostModel(scale=2.0)),
        "lag0": replace(primary_config(), rule=replace(primary_config().rule, lag=0)),
    }.items():
        sens[name] = summary(_run(px, cfg, period).net)
    res["sensitivity"] = sens

    nifty = index_px["NIFTY100"].pct_change().reindex(days).fillna(0.0)
    vol = index_px["NIFTY100"].pct_change().rolling(63).std().reindex(days)
    high = vol > vol.median()
    res["regime"] = {
        "high_vol": summary(naive.net[high]),
        "low_vol": summary(naive.net[~high]),
        "by_year": {
            str(y): summary(g) for y, g in naive.net.groupby(naive.net.index.year) if len(g) > 20
        },
    }
    ew = px.pct_change(fill_method=None).reindex(days).mean(axis=1).fillna(0.0)
    res["benchmarks"] = {"nifty100_buy_hold": summary(nifty), "equal_weight_universe": summary(ew)}
    res["strategies"] = blocks

    daily = pd.DataFrame(
        {
            "naive_net": naive.net,
            "naive_gross": naive.gross,
            "bh_net": bh.net,
            "corr_net": corr.net,
            "nifty100": nifty,
        }
    )
    daily.to_csv(out / "daily_returns.csv")
    pd.concat([w.pairs.assign(window=str(w.start.date())) for w in naive.windows]).to_csv(
        out / "pairs_naive.csv", index=False
    )
    (out / "summary.json").write_text(json.dumps(res, indent=2, default=_json_default))
    return res


def _johansen_agreement(res: WFResult) -> dict[str, float]:
    flags = [bool(j) for w in res.windows if "johansen" in w.pairs for j in w.pairs["johansen"]]
    return {"n_pairs": len(flags), "share_johansen_also_rejects": float(np.mean(flags or [np.nan]))}


def _json_default(o: object) -> object:
    if isinstance(o, np.generic):
        return o.item()
    raise TypeError(type(o))
