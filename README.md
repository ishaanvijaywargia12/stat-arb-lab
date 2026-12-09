# Stat-Arb Lab

A pairs-trading research harness for NSE NIFTY 100 stocks, built to tell real edges from luck. It finds
cointegrated pairs, controls false discoveries, trades them walk-forward with Indian costs, and tests the
result on a pre-registered holdout. The honest answer: **no edge after costs.**

[![CI](https://github.com/ishaanvijaywargia12/stat-arb-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/ishaanvijaywargia12/stat-arb-lab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![tests](https://img.shields.io/badge/pytest-48%20tests-green)
![lint](https://img.shields.io/badge/ruff-clean-lightgrey)
![data](https://img.shields.io/badge/data-CC0-lightgrey)

## Highlights

- **Multiple testing:** across **16,405** holdout pair tests, **423** passed at raw p < 0.05 vs **361**
  expected under a correlation-preserving permutation null; **0** survived Benjamini-Hochberg at q = 0.05.
- **Pre-registered holdout (2021-01 to 2025-08):** net Sharpe **0.05** (95% stationary-bootstrap CI
  −0.75 to 0.83), gross **0.25**. Deflated Sharpe Ratio **0.25** (a claim needs > 0.95), Probability of
  Backtest Overfitting **0.76**.
- **Overfitting made visible:** in-sample Sharpe **6.1** fell to **0.04** out of sample with the same pairs
  and rules; **96%** of selected pairs lost cointegration in their trading window.
- **A development-period edge did not replicate:** beating random pairs at p = 0.015 in development became
  p = 0.095 in the holdout.
- **48 pytest tests**, including leak tests that prove no look-ahead; a numba Kalman filter **339-477×**
  faster than the NumPy reference.

## What it does

- Builds a daily close panel for 100 NIFTY 100 stocks (2,591 trading days, 2015-02-02 to 2025-08-06)
  from public-domain 15-minute bars, with every cleaning action logged.
- Each half-year, screens correlation-filtered pairs (468 to 3,173 per holdout window) with
  Engle-Granger, both directions, and controls false discoveries with Benjamini-Hochberg and a
  permutation null.
- Fits OLS or Kalman-filter hedge ratios and Ornstein-Uhlenbeck half-lives by exact maximum likelihood,
  all implemented from scratch and checked against reference libraries.
- Trades selected pairs walk-forward (252-day formation, then a half-year of trading) on z-score rules
  with next-day fills and an Indian single-stock-futures cost model.
- Scores the result with Sharpe standard errors, stationary-bootstrap CIs, the Probabilistic and Deflated
  Sharpe Ratios, PBO via combinatorially symmetric cross-validation, and a random-pair baseline.

## Architecture

```mermaid
flowchart LR
  A["Kaggle CC0 dataset<br/>NIFTY 100 15-min bars"] --> B["data.py<br/>15:15 close, cleaning, jump log"]
  B --> C["discovery.py<br/>correlation filter, Engle-Granger"]
  C --> D["multitest.py<br/>Benjamini-Hochberg, permutation null"]
  D --> E["coint.py<br/>OLS and Kalman hedge, OU half-life, Johansen"]
  E --> F["walkforward.py + backtest.py<br/>formation then trading, NSE costs"]
  F --> G["stats.py<br/>bootstrap CI, PSR, DSR, PBO"]
  G --> H["report.py<br/>REPORT.md and figures"]
  P["PREREGISTRATION.md<br/>frozen config, committed before holdout"] -->|"fixes rules for"| X["experiments.py<br/>dev and holdout runs"]
  X -->|"drives"| C
  T["tests/<br/>48 tests incl. leak tests"] -.->|"check"| F
```

- **A permutation null that keeps correlations.** Candidates are pre-filtered on return correlation, so
  shuffling each stock independently would empty the candidate list. The lab applies one random
  permutation of days to every stock: each day's cross-section, and so the correlation matrix and the
  candidate list, stays the same, while time order (and any error-correction) is destroyed. The full
  screen is re-run 100 times per window, 19 windows; a test checks the "keeps correlations" property.
- **Pre-registration by commit order.** Hypotheses H1-H4, the frozen configuration and the 12-config
  robustness grid are in [PREREGISTRATION.md](PREREGISTRATION.md), committed in `126fef0` before the
  holdout run in `8f63522`. Dev runs use `until=2021-01-01`, which cuts the panel so later prices are never
  loaded. One reporting-only deviation is logged.
- **No look-ahead, enforced by tests.** Signals at close t fill at close t+1; the leak tests corrupt future
  prices and check that earlier returns and pair selection do not change.
- **Costs modelled on single-stock futures**, because retail investors in India cannot hold a cash short
  overnight: per side brokerage 1 bp, exchange 0.2 bp, 18% GST on both, stamp duty 0.2 bp on buys,
  STT 2 bp on sells, slippage 5 bp. Round, conservative numbers, not a broker quote.
- **Deterministic runner.** `statarb all` rebuilds every file in `results/` from the raw data.

| Module | Contents |
|---|---|
| `src/statarb/data.py` | Daily panel from 15-minute bars; jump detection; logged masking and truncation |
| `src/statarb/coint.py` | Engle-Granger (MacKinnon 2010 p-values), Johansen trace test, OLS and Kalman hedges, OU exact MLE |
| `src/statarb/multitest.py` | Benjamini-Hochberg, BH-adjusted p-values, joint-day-shuffle permutation null |
| `src/statarb/discovery.py` | Formation universe, correlation pre-filter, screen, selection, half-life bounds |
| `src/statarb/backtest.py` | Signal state machine (entry, exit, stop, no re-entry), share-based P&L, cost model |
| `src/statarb/walkforward.py` | Half-year walk-forward; cointegration, correlation and random selectors; the 12-config grid |
| `src/statarb/stats.py` | Sharpe SE (Mertens), stationary bootstrap, PSR, expected max Sharpe, DSR, PBO via CSCV |
| `src/statarb/experiments.py` | Every pre-registered analysis, the power curve, the permutation study |
| `src/statarb/fast.py` | numba Kalman filter (optional extra) |

## Results

Holdout: 10 half-year trading windows starting 2021-01-01 to 2025-07-01, data to 2025-08-06, run once
with the frozen configuration (top 20 pairs by p-value, 20 equal capital slots). Full tables and figures:
**[results/REPORT.md](results/REPORT.md)**.

| Hypothesis | Holdout result | Verdict | Evidence |
|---|---|---|---|
| H1 cointegration beyond chance | 0 BH survivors in all 10 windows; raw hits 423 of 16,405 vs a null mean of 361 | Not supported | [permutation_null.csv](results/holdout/permutation_null.csv) |
| H2a naive selector has net edge | Sharpe 0.05 ± 0.47, CI [−0.75, 0.83], Holm p = 0.918, DSR 0.246 | Not supported | [summary.json](results/holdout/summary.json) |
| H2b BH selector has net edge | 0 pairs passed, 0 trades | Not testable | [summary.json](results/holdout/summary.json) |
| H3 beats random pairs | p = 0.095 over 200 random-pair seeds (random mean Sharpe −0.52) | Not supported | [summary.json](results/holdout/summary.json), [random_pair_sharpes.csv](results/holdout/random_pair_sharpes.csv) |
| H4 pairs stay cointegrated | 3.6% of 167 vs 2.4% for random pairs, Fisher p = 0.207 | Not supported | [summary.json](results/holdout/summary.json) |

Other measured numbers:
- **Overfitting:** PBO 0.76 across the 12-config grid (12,870 CSCV splits). Mean in-sample Sharpe 6.1 vs
  0.04 out of sample, per window, same pairs and rules
  ([windows_naive.csv](results/holdout/windows_naive.csv)).
- **Cost sensitivity (holdout Sharpe):** zero costs 0.25, baseline 0.05, doubled costs −0.15, same-day
  fill 0.05.
- **Trades:** 251 entries, 106 stop-outs at |z| ≥ 4. Johansen agrees with Engle-Granger on 89% of selected
  pairs.
- **Context:** NIFTY 100 buy-and-hold had Sharpe 0.96 in the holdout. The equal-weight universe returned
  25% a year, which mostly shows the survivorship bias described below.

![holdout cumulative returns](results/figures/cumulative_holdout.png)
![in-sample vs out-of-sample Sharpe](results/figures/is_vs_oos_holdout.png)

**Why so few discoveries: power.** Engle-Granger on one year of daily data has little power unless the
spread reverts fast ([power_curve.csv](results/power_curve.csv), 400 simulations per cell):

| True half-life | 126 days | 252 days | 504 days |
|---|---|---|---|
| 2.5 days | 0.62 | 1.00 | 1.00 |
| 5 days | 0.24 | 0.82 | 1.00 |
| 10 days | 0.11 | 0.36 | 0.93 |
| 20 days | 0.09 | 0.13 | 0.40 |

**Development period (2016-07 to 2020-12), used to set the design, so not a test:** naive Sharpe 0.58
(CI −0.38 to 1.59), DSR 0.35, PBO 0.56, 6 BH pairs across 9 windows, beats random pairs at p = 0.015
([results/dev/summary.json](results/dev/summary.json)). That edge did not replicate in the holdout, which is
the point of keeping one.

**numba benchmark** ([results/bench_kalman.md](results/bench_kalman.md), `scripts/bench_kalman.py`, Apple
arm64, Python 3.11): the numba Kalman filter is 339-477× faster than the reference NumPy loop, for series
of 378 to 100,000 points.

## How to run

```bash
python3.11 -m venv .venv && .venv/bin/pip install -e ".[dev,fast]"
.venv/bin/statarb download   # ~88 MB public CC0 zip; no Kaggle token used
.venv/bin/statarb all        # data -> power -> dev and holdout nulls and runs -> report (~3 min)
```

Single steps: `statarb data`, `statarb power`, `statarb null --period dev|holdout`,
`statarb run --period dev|holdout`, `statarb report`. Benchmark: `.venv/bin/python scripts/bench_kalman.py`.
No environment variables or keys are needed.

Docker: `docker build -t stat-arb-lab .` then `docker run --rm stat-arb-lab` runs the tests. The
[Dockerfile](Dockerfile) shows how to mount `data/` and `results/` for a full run.

## Tests

```bash
.venv/bin/pytest -q      # 48 passed in about 4 s
.venv/bin/ruff check .   # clean
```

All tests use synthetic data. What they prove:
- **Agreement with references:** Engle-Granger matches `statsmodels.coint` to 1e-8, BH matches
  `statsmodels`, and the numba Kalman matches the reference to 1e-9.
- **Ground truth:** planted cointegrated pairs are recovered with the right β and OU half-life; Engle-Granger
  size on random walks stays within 3 SD of 5%; Sharpe SE and expected max Sharpe match simulation.
- **Nulls:** a panel of independent random walks selects almost no pairs; PBO averages about 0.5 on noise
  strategies and stays low when one strategy is genuinely better.
- **No look-ahead** ([tests/test_no_lookahead.py](tests/test_no_lookahead.py)): corrupting prices after a
  date leaves earlier returns unchanged (OLS and Kalman), corrupting the trading window leaves pair selection
  unchanged, `until=` really cuts the data, and the execution lag delays fills by one day.
- **Accounting:** a hand-computed P&L with lag and costs, forced exits at window end and on missing prices.

A GitHub Actions workflow ([.github/workflows/ci.yml](.github/workflows/ci.yml)) runs ruff and pytest on
every push and passes on GitHub Actions.

## Tech stack

| Area | Tools |
|---|---|
| Language | Python 3.11 |
| Numerics and statistics | NumPy, pandas, SciPy, statsmodels |
| Speed | numba (optional `fast` extra) |
| Plots and report | matplotlib, tabulate |
| Quality | pytest, ruff, Docker |

## Limitations

- **Research result only.** No profitable strategy, no live or paper trading.
- **Survivorship bias (not fixed).** The universe is the current NIFTY 100 list; stocks that left the
  index since 2015 are absent. This flatters buy-and-hold baselines and probably pairs strategies too.
  Fixing it needs point-in-time membership and delisted prices, which this dataset does not have.
- **Cost and price proxies.** Cash closes stand in for futures prices, ignoring basis and roll, and not
  every NIFTY 100 name trades in F&O. Fills are at daily closes with fixed slippage; there is no intraday
  execution, borrowing cost or margin model.
- **Narrow search.** About 100 stocks, no sector data, one pre-filter and one test family (Engle-Granger).
  Johansen is reported but not used for selection.
- Prices are split-adjusted by the vendor but not dividend-adjusted; both legs lose small ex-dividend drops.
- Kalman variants trade a one-step innovation z-score, a shorter-horizon signal than the OLS spread; they
  are in the robustness grid, not the primary hypothesis.
- Volatility is low (about 2% a year) because total gross exposure is at most 1×; Sharpe does not depend
  on that scale. The risk-free rate is taken as 0 for a self-financing long/short book.

## Data

- **Source:** Kaggle dataset
  [`debashis74017/stock-market-data-nifty-100-stocks-15-min-data`](https://www.kaggle.com/datasets/debashis74017/stock-market-data-nifty-100-stocks-15-min-data),
  licence **CC0: Public Domain**, 15-minute bars from 2015-02 to 2025-08, used for research and education.
  Raw data is not committed.
- **Daily close:** the close of the 15:15 bar, the last regular-session bar.
- **Cleaning:** 10 mechanical actions, each logged in [results/data_stats.json](results/data_stats.json):
  5 short unadjusted-price blips masked, pre-listing junk truncated for 3 stocks, and history before a
  2015/2016 demerger break truncated for 2.

## Repository layout

```
src/statarb/     package: data, coint, multitest, discovery, backtest, walkforward, stats, experiments, report, cli
tests/           48 pytest tests on synthetic data
scripts/         bench_kalman.py
results/         REPORT.md, dev/ and holdout/ summaries and CSVs, figures/, power curve, benchmark
PREREGISTRATION.md, Dockerfile, .github/workflows/ci.yml
```

No LICENSE file is included.

## References

Engle and Granger (1987); Johansen (1991); MacKinnon (2010); Benjamini and Hochberg (1995); Politis and
Romano (1994); Mertens (2002); Lo (2002); Bailey and López de Prado (2012, 2014); Bailey, Borwein,
López de Prado and Zhu (2017); Gatev, Goetzmann and Rouwenhorst (2006); Chan (2013).
