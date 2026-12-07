# Stat-Arb Lab

**A pairs-trading research harness built to tell real edges from luck.**

The lab tests roughly 500–3,200 correlation-filtered stock pairs per half-year on NSE large caps. It looks
for cointegration, controls false discoveries, and trades the survivors walk-forward with Indian
costs. It then asks whether any profit beats what chance, data-mining and costs explain. The
holdout was [pre-registered](PREREGISTRATION.md) before it was run.

**Holdout result (2021-01 → 2025-08): no edge after costs.**

| Question | Holdout answer |
|---|---|
| Do more pairs look cointegrated than chance predicts? | **No.** 423 pairs at raw p < 0.05 out of 16,405 tests, vs 361 on shuffled data. Benjamini–Hochberg keeps **0** pairs in all 10 windows. |
| Does the naive "top-20 by p-value" strategy make money? | Net Sharpe **0.05** (95% bootstrap CI −0.75 to 0.83), p = 0.46. Before costs it is 0.25. |
| Is the best of 12 variants real? | Deflated Sharpe Ratio **0.25** (needs > 0.95). Probability of backtest overfitting **0.76**. |
| Do the selected pairs stay cointegrated? | **96%** do not (EG p ≥ 0.05 in the trading window). |
| Does it beat random pairs? | Better than the random-pair average (−0.52), but p = 0.095, not significant. |
| In-sample vs out-of-sample | Average Sharpe **6.1** in the formation window vs **0.04** when the same pairs trade the next half-year. |

Full numbers, tables and charts: **[results/REPORT.md](results/REPORT.md)**.

![holdout](results/figures/cumulative_holdout.png)
![permutation null](results/figures/permutation_null.png)
![in-sample vs out-of-sample](results/figures/is_vs_oos_holdout.png)

## What the project does

```mermaid
flowchart LR
  A["Kaggle CC0<br/>NIFTY 100 15-min bars"] --> B["data.py<br/>15:15 close, cleaning,<br/>jump log"]
  B --> C["discovery.py<br/>corr ≥ 0.3 → Engle–Granger<br/>(both ways, max p)"]
  C --> D["multitest.py<br/>Benjamini–Hochberg +<br/>joint-day-shuffle null"]
  D --> E["coint.py<br/>OLS / Kalman hedge,<br/>OU MLE half-life, Johansen"]
  E --> F["walkforward.py + backtest.py<br/>252-day formation → half-year trading,<br/>z-score rules, lag 1, NSE costs"]
  F --> G["stats.py<br/>Sharpe SE, stationary bootstrap,<br/>PSR / DSR, PBO (CSCV)"]
  G --> H["report.py<br/>REPORT.md + figures"]
```

| Module | What is in it |
|---|---|
| `src/statarb/data.py` | Daily panel built from 15-minute bars. Zero-price rows are dropped. Jumps above \|log r\| > 0.51 and reversed blips above 0.35 are mechanically masked or truncated, and every action is logged in `results/data_stats.json`. |
| `src/statarb/coint.py` | Engle–Granger (fixed ADF lag, MacKinnon 2010 p-values; matches `statsmodels.coint`), Johansen trace test, OLS hedge, Kalman hedge (time-varying β and α), Ornstein–Uhlenbeck exact maximum-likelihood fit with half-life. |
| `src/statarb/multitest.py` | Benjamini–Hochberg (matches `statsmodels`), BH-adjusted p-values, joint-day-shuffle permutation null. |
| `src/statarb/discovery.py` | Formation universe, correlation pre-filter, screen, selection (BH or raw p), half-life bounds. |
| `src/statarb/backtest.py` | Signal state machine (entry, exit, stop with no re-entry), share-based P&L, buy/sell-side cost model. |
| `src/statarb/walkforward.py` | Half-year walk-forward, coint / correlation / random selectors, the 12-config grid. |
| `src/statarb/stats.py` | Sharpe SE (Mertens), stationary bootstrap (Politis–Romano), PSR, expected max Sharpe, Deflated Sharpe, PBO via CSCV. |
| `src/statarb/experiments.py` | Every pre-registered analysis, power curve, permutation study. |
| `src/statarb/fast.py` | numba version of the Kalman filter (optional extra). |

### Why the permutation null is the right one

Pair candidates are pre-filtered on return correlation, so a null that shuffles each stock
independently would destroy the correlations and empty the candidate list. The lab instead applies
**one random permutation of days to every stock**:
- **What it keeps:** each day's cross-section of returns, so the correlation matrix and the
  candidate list are exactly the same.
- **What it destroys:** time order, so no spread can error-correct.

Any pair that still "passes" on shuffled data is a false discovery, and the full screen is re-run
100 times per window. There is a test for the "keeps correlations" property.

### Why so few discoveries: power

Engle–Granger on one year of daily data has little power unless the spread reverts fast
(`results/power_curve.csv`, 400 simulations per cell):

| True half-life | 126 days | 252 days | 504 days |
|---|---|---|---|
| 2.5 days | 0.62 | 1.00 | 1.00 |
| 5 days | 0.24 | 0.82 | 1.00 |
| 10 days | 0.11 | 0.36 | 0.93 |
| 20 days | 0.09 | 0.13 | 0.40 |

When true relationships are slow, or absent, the significant pairs are mostly noise. The BH and
permutation results above are consistent with that.

## Tests (48)

```bash
.venv/bin/pytest -q
```

Grouped by what they prove:
- **Agreement with references:** EG matches `statsmodels.coint` to 1e-8, BH matches `statsmodels`,
  and the numba Kalman matches the reference to 1e-9.
- **Ground truth:** planted cointegrated pairs are recovered with correct β and OU half-life. EG
  size on random walks stays within 3 SD of 5%. Sharpe SE matches a Monte-Carlo SD, and the
  expected max Sharpe matches simulation.
- **Nulls:** a panel of 25 independent random walks (300 pairs tested per window, 6 windows)
  selects at most 3 pairs. PBO averages about 0.5 on noise strategies and stays under 0.05 when
  one strategy is genuinely better.
- **No look-ahead** (`tests/test_no_lookahead.py`):
  - Corrupting all prices after a date leaves every return booked up to that date unchanged,
    for both OLS and Kalman.
  - Corrupting the trading window leaves the selected pairs and in-sample results unchanged.
  - `until=` really cuts the data.
  - The execution lag delays fills by one day.
- **Accounting:** a hand-computed P&L with lag and buy/sell-side costs, forced exit at window end
  and on missing prices.

## Reproduce

```bash
python3.11 -m venv .venv && .venv/bin/pip install -e ".[dev,fast]"
```

```bash
.venv/bin/statarb download
```

```bash
.venv/bin/statarb all
```

`download` fetches the ~88 MB public CC0 zip; no Kaggle token is used. `all` runs data, power,
the dev null and run, the holdout null and run, then the report, in about 3 minutes on an M-series
laptop. Docker: `docker build -t stat-arb-lab .` then `docker run --rm stat-arb-lab` (tests). The
Dockerfile has a comment showing how to mount `data/` and `results/` for a full run. CI
(`.github/workflows/ci.yml`) runs ruff and pytest.

Numba benchmark (`scripts/bench_kalman.py`, `results/bench_kalman.md`). The comparison is against
the reference numpy implementation, which loops in Python with small 2×2 arrays:

| Series length | numpy | numba |
|---|---|---|
| 378 (one formation + trading window) | 2.0 ms | 0.005 ms |
| 100,000 | 519 ms | 1.5 ms |

## Data

* **Source:** Kaggle dataset
  [`debashis74017/stock-market-data-nifty-100-stocks-15-min-data`](https://www.kaggle.com/datasets/debashis74017/stock-market-data-nifty-100-stocks-15-min-data),
  **licence CC0: Public Domain**. It covers 100 stocks plus the NIFTY 50, NIFTY 100 and NIFTY Bank
  indices, in 15-minute bars from 2015-02 to 2025-08. The uploader's description says the data
  was "collected from the internet" and is shared for research and education; it is used here for
  exactly that.
* **Download:** the public download endpoint, without a token. `kaggle.com/robots.txt` returned
  no disallow rules when checked on 2026-12-07, and the RL project uses the same method. Raw data is not committed (`.gitignore`).
* **Daily close:** the close of the 15:15 bar (the last regular-session bar). Muhurat and other
  evening prints are dropped. Prices are already split/bonus-adjusted by the vendor (checked, e.g.
  RELIANCE trades at ~₹216 in 2015). They are **not dividend-adjusted**: both legs lose small
  ex-dividend drops, which is a minor and roughly symmetric bias for a long/short book.
* **Cleaning:** 10 mechanical actions, each logged in `results/data_stats.json`:
  - 5 short unadjusted-price blips masked (INFY, BEL, DIVISLAB, ZYDUSLIFE, MOTHERSON in 2015).
  - Pre-listing junk truncated for HDFCLIFE, SBILIFE and IRFC.
  - History before the 2015/2016 demerger breaks truncated for ADANIENT and CGPOWER.
* **Result:** 2,591 trading days, 2015-02-02 → 2025-08-06.

### Survivorship bias (not fixed; stated)

The universe is the **current** NIFTY 100 list in the dataset. Stocks that left the index
between 2015 and 2025 are absent. Firms that were not yet listed enter the panel only from their
listing date, through the ≥98% formation-coverage rule, so no stock is traded before it existed.
Survivorship bias still flatters the buy-and-hold baselines a lot: the equal-weight universe
returns 25% a year in the holdout. That number is shown only to make the bias visible. It also
probably flatters pairs strategies, since failures that would have caused stop-outs are missing.
Fixing this needs point-in-time index membership plus delisted prices, which this dataset does
not have.

### Costs and shorting

Retail investors in India cannot hold a cash-equity short overnight. In practice a pairs book
uses **single-stock futures**, so costs are modelled on futures (per side):
- brokerage 1 bp and exchange 0.2 bp, plus 18% GST on both;
- stamp duty 0.2 bp on buys;
- STT 2 bp on sells (the current futures rate; it was lower before Oct 2024);
- slippage 5 bp.

These are conservative round numbers, not a broker quote. Using cash prices as a futures proxy
ignores basis and roll, and not every NIFTY 100 name is in F&O; both are limitations. The
sensitivity runs (holdout Sharpe):

| Costs | Sharpe |
|---|---|
| Zero | 0.25 |
| Baseline | 0.05 |
| Doubled | −0.15 |
| Same-day fill instead of next day | 0.05 |

### Return convention

Each of 20 pair slots gets 1/20 of capital, with gross exposure 1 at entry, so total gross
exposure is at most 1×. Volatility is therefore low (~2% a year). Sharpe does not depend on that
scale. The risk-free rate is taken as 0, because the book is long/short and self-financing up to
margin.

## Development period (2016-07 → 2020-12)

This period was used to debug the pipeline and set the design, so it is **not** a test:

| Measure | Value |
|---|---|
| Naive-strategy Sharpe | 0.58 (CI −0.38 to 1.59) |
| Deflated Sharpe Ratio | 0.35 |
| Probability of backtest overfitting | 0.56 |
| Beats 200 random-pair seeds | p = 0.015 |
| Pairs passing BH | 6 across 9 windows |

The apparent edge over random pairs did not replicate in the holdout (p = 0.095). That is the
point of keeping a holdout.

## Limitations

* The universe is survivorship-biased (above), with only ~100 stocks. No sector or industry data
  is used, which a practitioner would use to pick economically linked pairs.
* There is one pre-filter and one test family (EG). Johansen is reported (it agrees on 89% of
  selected holdout pairs) but not used for selection.
* Fills are at daily closes with fixed slippage; there is no intraday execution, borrowing cost
  or margin model.
* The Kalman variants trade the one-step innovation z-score, which is a different, shorter-horizon
  signal than the OLS spread z-score. They are in the robustness grid, not the primary hypothesis.

## Layout

`src/statarb/` (package) · `tests/` · `scripts/bench_kalman.py` · `results/` (summary JSON, CSV
tables, figures, REPORT.md) · `PREREGISTRATION.md` · `RESUME_NOTES.md`

## References

Engle & Granger (1987); Johansen (1991); MacKinnon (2010); Benjamini & Hochberg (1995);
Politis & Romano (1994); Mertens (2002); Lo (2002); Bailey & López de Prado (2012, 2014);
Bailey, Borwein, López de Prado & Zhu (2017); Gatev, Goetzmann & Rouwenhorst (2006);
Chan (2013).
