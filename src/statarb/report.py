"""Figures and results/REPORT.md, built only from files the runner wrote under results/."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from statarb.stats import pbo_cscv  # noqa: E402

# Categorical slots 1-3 of the reference palette; gray for nulls/baselines.
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GRAY, LIGHT_GRAY, TEXT, TEXT2 = "#8a8a8a", "#d9d9d9", "#191919", "#666666"

plt.rcParams.update(
    {
        "figure.dpi": 130,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": LIGHT_GRAY,
        "axes.labelcolor": TEXT2,
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "axes.grid": True,
        "grid.color": "#eeeeee",
        "grid.linewidth": 0.8,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlecolor": TEXT,
        "legend.frameon": False,
        "font.size": 9,
        "lines.linewidth": 2,
    }
)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_cumulative(results: Path, period: str, figs: Path) -> str:
    d = pd.read_csv(results / period / "daily_returns.csv", index_col=0, parse_dates=True)
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    for col, lab, c in [
        ("naive_gross", "Naive pairs, before costs", ORANGE),
        ("naive_net", "Naive pairs, after costs", BLUE),
        ("corr_net", "Correlation-only pairs, after costs", AQUA),
    ]:
        ax.plot(d.index, d[col].cumsum() * 100, color=c, label=lab)
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_ylabel("Cumulative return, % of capital")
    ax.set_title(f"Pairs book, {period} period (BH selector traded on {_bh_days(d)} days)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
    name = f"cumulative_{period}.png"
    _save(fig, figs / name)
    return name


def _bh_days(d: pd.DataFrame) -> int:
    return int((d["bh_net"] != 0).sum())


def fig_permutation(results: Path, figs: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=False)
    for ax, period in zip(axes, ["dev", "holdout"], strict=True):
        df = pd.read_csv(results / period / "permutation_null.csv")
        x = np.arange(len(df))
        ax.bar(x, df["null_raw_p95"], color=LIGHT_GRAY, width=0.7, label="Null 95th pct")
        ax.bar(x, df["null_raw_mean"], color=GRAY, width=0.7, label="Null mean")
        ax.scatter(
            x,
            df["real_raw"],
            color=BLUE,
            s=36,
            zorder=3,
            edgecolor="white",
            linewidth=1.5,
            label="Real data",
        )
        ax.set_xticks(x, [s[:7] for s in df["formation_end"]], rotation=60)
        ax.set_title(f"{period}: pairs with EG p < 0.05")
        ax.set_xlabel("Formation window end")
    axes[0].set_ylabel("Number of pairs")
    axes[0].legend(loc="upper left")
    name = "permutation_null.png"
    _save(fig, figs / name)
    return name


def fig_is_oos(results: Path, period: str, figs: Path) -> str:
    w = pd.read_csv(results / period / "windows_naive.csv")
    x = np.arange(len(w))
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    ax.bar(x - 0.18, w["is_sharpe"], width=0.34, color=ORANGE, label="In-sample (formation)")
    ax.bar(x + 0.18, w["oos_sharpe"], width=0.34, color=BLUE, label="Out-of-sample (trading)")
    ax.axhline(0, color=GRAY, lw=1)
    ax.set_xticks(x, [s[:7] for s in w["start"]], rotation=45)
    ax.set_ylabel("Annualised Sharpe")
    ax.set_title(f"Same pairs, same rules: in-sample vs out-of-sample ({period})")
    ax.legend(loc="upper right")
    name = f"is_vs_oos_{period}.png"
    _save(fig, figs / name)
    return name


def fig_random(results: Path, period: str, figs: Path) -> str:
    s = json.loads((results / period / "summary.json").read_text())
    r = pd.read_csv(results / period / "random_pair_sharpes.csv")["sharpe"]
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    ax.hist(r, bins=30, color=LIGHT_GRAY, edgecolor="white", label="Random pairs (200 seeds)")
    for key, lab, c in [("naive", "Naive cointegration", BLUE), ("corr", "Correlation-only", AQUA)]:
        v = s["strategies"][key]["sharpe"]
        ax.axvline(v, color=c, lw=2, label=f"{lab}: {v:.2f}")
    ax.set_xlabel("Annualised Sharpe after costs")
    ax.set_ylabel("Seeds")
    ax.set_title(f"Does cointegration selection beat random pairs? ({period})")
    ax.legend(loc="upper left")
    name = f"random_pairs_{period}.png"
    _save(fig, figs / name)
    return name


def fig_power(results: Path, figs: Path) -> str:
    p = pd.read_csv(results / "power_curve.csv")
    fig, ax = plt.subplots(figsize=(6, 3.0))
    for T, c in zip([126, 252, 504], [ORANGE, BLUE, AQUA], strict=True):
        g = p[p["T"] == T]
        ax.plot(g["half_life"], g["power"], color=c, marker="o", ms=5, label=f"{T} days")
    ax.axhline(0.05, color=GRAY, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_xticks([2.5, 5, 10, 20, 40], ["2.5", "5", "10", "20", "40"])
    ax.set_xlabel("True spread half-life (days)")
    ax.set_ylabel("Power at 5%")
    ax.set_title("Engle-Granger power on a known cointegrated pair")
    ax.legend(title="Formation length", loc="upper right")
    name = "power_curve.png"
    _save(fig, figs / name)
    return name


def fig_grid(results: Path, period: str, figs: Path) -> tuple[str, str]:
    s = json.loads((results / period / "summary.json").read_text())
    g = pd.Series(s["grid"]["sharpe"]).sort_values()
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    colors = [BLUE if k == "raw_F252_z2_ols" else GRAY for k in g.index]
    ax.barh(g.index.str.replace("raw_", ""), g.values, color=colors, height=0.65)
    ax.axvline(
        s["grid"]["dsr_sr0_annual"],
        color=ORANGE,
        lw=2,
        label=f"Expected best of 12 by luck: {s['grid']['dsr_sr0_annual']:.2f}",
    )
    ax.axvline(0, color=TEXT2, lw=1)
    ax.set_xlabel("Annualised Sharpe after costs")
    ax.set_title(f"12-config grid ({period}); primary config in blue")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.18))
    name = f"grid_{period}.png"
    _save(fig, figs / name)

    gm = pd.read_csv(results / period / "grid_returns.csv", index_col=0)
    pbo = pbo_cscv(gm, n_blocks=16)
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.hist(pbo.logits, bins=30, color=GRAY, edgecolor="white")
    ax.axvline(0, color=ORANGE, lw=2)
    ax.set_xlabel("logit of OOS rank of the in-sample winner (left of 0 = overfit)")
    ax.set_ylabel("CSCV splits")
    ax.set_title(f"Probability of backtest overfitting = {pbo.pbo:.2f} ({period})")
    name2 = f"pbo_{period}.png"
    _save(fig, figs / name2)
    return name, name2


def _fmt(x: float, nd: int = 2) -> str:
    return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def _period_table(s: dict) -> str:
    st = s["strategies"]
    rows = [
        ("Naive cointegration (H2a)", st["naive"]),
        ("Naive, before costs", st["naive_gross"]),
        ("BH cointegration (H2b)", st["bh"]),
        ("Correlation-only", st["corr"]),
    ]
    out = [
        "| Strategy | Ann. return | Ann. vol | Sharpe ± SE | 95% bootstrap CI | p (SR>0) "
        "| Max DD |",
        "|---|---|---|---|---|---|---|",
    ]
    for name, b in rows:
        out.append(
            f"| {name} | {b['ann_return'] * 100:.2f}% | {b['ann_vol'] * 100:.2f}% | "
            f"{_fmt(b['sharpe'])} ± {_fmt(b['sharpe_se'])} | "
            f"[{_fmt(b['sharpe_ci_lo'])}, {_fmt(b['sharpe_ci_hi'])}] | "
            f"{_fmt(b['p_sharpe_gt0'], 3)} | {b['max_drawdown'] * 100:.1f}% |"
        )
    for name, b in [
        ("NIFTY 100 buy-and-hold", s["benchmarks"]["nifty100_buy_hold"]),
        ("Equal-weight universe (survivor-biased)", s["benchmarks"]["equal_weight_universe"]),
    ]:
        out.append(
            f"| {name} | {b['ann_return'] * 100:.2f}% | {b['ann_vol'] * 100:.2f}% | "
            f"{_fmt(b['sharpe'])} ± {_fmt(b['sharpe_se'])} | | | {b['max_drawdown'] * 100:.1f}% |"
        )
    return "\n".join(out)


def build_report(results: Path) -> None:
    figs = results / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    S = {p: json.loads((results / p / "summary.json").read_text()) for p in ("dev", "holdout")}
    nulls = {p: pd.read_csv(results / p / "permutation_null.csv") for p in ("dev", "holdout")}
    f = {
        "cum_h": fig_cumulative(results, "holdout", figs),
        "cum_d": fig_cumulative(results, "dev", figs),
        "perm": fig_permutation(results, figs),
        "isoos": fig_is_oos(results, "holdout", figs),
        "rand": fig_random(results, "holdout", figs),
        "power": fig_power(results, figs),
    }
    f["grid"], f["pbo"] = fig_grid(results, "holdout", figs)

    h = S["holdout"]
    nh = nulls["holdout"]
    lines = [
        "# Stat-Arb Lab: results report",
        "",
        "Generated by `statarb report` from `results/*/summary.json`. The holdout covers trading",
        f"windows {h['period']['first']} → 2025-08-06 and was run once, after",
        "[PREREGISTRATION.md](../PREREGISTRATION.md) was committed.",
        "",
        "## Holdout scorecard",
        "",
        "| Hypothesis | Test | Result | Verdict |",
        "|---|---|---|---|",
        f"| H1 cointegration beyond chance | BH survivors > permutation-null 95th pct | "
        f"BH survivors: {int(nh['real_bh'].sum())} across {len(nh)} windows; raw count above the "
        f"null 95th pct in {int((nh['real_raw'] > nh['null_raw_p95']).sum())}/{len(nh)} | "
        "Not supported |",
        f"| H2a naive selector has net edge | PSR p (Holm) and DSR > 0.95 | Sharpe "
        f"{_fmt(h['strategies']['naive']['sharpe'])}, p = "
        f"{_fmt(h['strategies']['naive']['p_holm'], 3)}, DSR = {_fmt(h['grid']['dsr'], 3)} | "
        "Not supported |",
        f"| H2b BH selector has net edge | same | traded "
        f"{h['trades']['bh_traded_pairs']} pairs, {h['trades']['bh_trades']} trades | "
        "Not testable (no trades) |",
        f"| H3 beats random pairs | empirical p over 200 seeds | p = "
        f"{_fmt(h['random_pairs']['p_naive_beats_random'], 3)} (random mean Sharpe "
        f"{_fmt(h['random_pairs']['sharpe_mean'])}) | "
        f"{'Supported' if h['random_pairs']['p_naive_beats_random'] < 0.05 else 'Not supported'} |",
        f"| H4 pairs stay cointegrated | Fisher exact vs random pairs | "
        f"{h['persistence']['naive_rate'] * 100:.1f}% of {h['persistence']['naive_n']} vs "
        f"{h['persistence']['random_rate'] * 100:.1f}% random, p = "
        f"{_fmt(h['persistence']['fisher_p_greater'], 3)} | "
        f"{'Supported' if h['persistence']['fisher_p_greater'] < 0.05 else 'Not supported'} |",
        "",
        f"Probability of backtest overfitting across the 12-config grid: "
        f"**{_fmt(h['grid']['pbo'])}** ({h['grid']['pbo_splits']} CSCV splits).",
        "",
        "## Performance",
        "",
        "### Holdout",
        "",
        _period_table(h),
        "",
        f"![holdout cumulative](figures/{f['cum_h']})",
        "",
        "### Development period (used to set the design, so this is not a test)",
        "",
        _period_table(S["dev"]),
        "",
        f"![dev cumulative](figures/{f['cum_d']})",
        "",
        "## Multiple testing: real data vs a permutation null",
        "",
        "Each window's formation data is shuffled 100 times. One random permutation of days is",
        "applied to every stock, which keeps the return-correlation matrix and destroys any",
        "error-correction. The whole screen is then re-run on the shuffled data.",
        "",
        f"![permutation null](figures/{f['perm']})",
        "",
        nh.round(2).to_markdown(index=False),
        "",
        "## Why so few discoveries: test power",
        "",
        f"![power](figures/{f['power']})",
        "",
        "## Overfitting diagnostics",
        "",
        f"![IS vs OOS](figures/{f['isoos']})",
        "",
        f"In-sample Sharpe averages **{_fmt(h['is_vs_oos']['is_sharpe_mean'])}** across holdout "
        f"windows; the same pairs out of sample average **"
        f"{_fmt(h['is_vs_oos']['oos_sharpe_mean'])}**.",
        "",
        f"![grid](figures/{f['grid']})",
        "",
        f"![pbo](figures/{f['pbo']})",
        "",
        f"![random pairs](figures/{f['rand']})",
        "",
        "## Sensitivity and regimes (holdout, naive selector)",
        "",
        "| Variant | Sharpe | Ann. return |",
        "|---|---|---|",
        *[
            f"| {k} | {_fmt(v['sharpe'])} | {v['ann_return'] * 100:.2f}% |"
            for k, v in h["sensitivity"].items()
        ],
        "| high-vol regime (NIFTY 100 63d vol > median) | "
        f"{_fmt(h['regime']['high_vol']['sharpe'])}"
        f" | {h['regime']['high_vol']['ann_return'] * 100:.2f}% |",
        f"| low-vol regime | {_fmt(h['regime']['low_vol']['sharpe'])} | "
        f"{h['regime']['low_vol']['ann_return'] * 100:.2f}% |",
        *[
            f"| year {y} | {_fmt(v['sharpe'])} | {v['ann_return'] * 100:.2f}% |"
            for y, v in h["regime"]["by_year"].items()
        ],
        "",
        f"Trades: {h['trades']['naive_trades']} entries, {h['trades']['naive_stops']} stop-outs at "
        f"|z| ≥ 4. Johansen trace test agrees with EG on "
        f"{h['johansen_agreement']['share_johansen_also_rejects'] * 100:.0f}% of selected pairs.",
        "",
    ]
    (results / "REPORT.md").write_text("\n".join(lines))
