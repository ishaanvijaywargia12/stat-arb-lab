# Pre-registration: Stat-Arb Lab holdout evaluation

**Registered:** 2026-12-07, in the git commit that adds this file. That commit comes before any
code is run on trading windows starting on or after 2021-01-01 (check with `git log -- PREREGISTRATION.md`
against `git log -- results/holdout`).

## What has been seen before registering

* **Whole sample (2015-02-02 → 2025-08-06), data quality only:** the jump detector, the cleaning
  actions and the ten largest daily moves (to check that no unadjusted splits remain). No pair
  test, spread or strategy return was computed on post-2020 trading windows.
* **Development period, all analysis:** trading windows 2016-07 → 2020-12, with formation data
  from 2015-07. The runs used `until=2021-01-01`, which cuts the price panel, so later prices were
  never loaded into those runs.

### Design changes made after looking at the development period

1. **Correlation pre-filter lowered from 0.5 to 0.3.** At 0.5, a window had only 18–132 candidate
   pairs (870 in the COVID window), too few for a meaningful multiple-testing study.
2. **Formation-length grid changed from {126, 252} to {252, 504} days.** A synthetic power check
   showed Engle–Granger has low power at short formation windows.
3. **Added a "naive" selector** (top-20 by raw p < 0.05) next to the BH selector. In development,
   BH at q = 0.05 passed 0–5 pairs per window, so the BH strategy alone would hardly trade. Raw
   rejection rates were 2–5%, about what chance predicts.

The dev-period numbers that drove these changes are reproducible with `statarb run --period dev`.

## Hypotheses (holdout: trading windows starting 2021-01-01 → 2025-07-01, data to 2025-08-06)

**H1: cointegration beyond chance.** In each half-year formation window, the number of pairs that
pass Benjamini–Hochberg at q = 0.05 exceeds the 95th percentile of the joint-day-shuffle
permutation null (100 permutations per window). H1 is supported if this holds in a majority of
holdout windows. The count at raw p < 0.05 is reported against the same null.

**H2: net edge (primary).** The net-of-cost daily returns of the primary configuration have
annualised Sharpe > 0. The test is one-sided, using the Probabilistic Sharpe Ratio: p = 1 − PSR(0).
It is run separately for:

* **H2a, naive selector:** EG p < 0.05, half-life in [2, 63], top 20 by p.
* **H2b, BH selector:** BH q < 0.05, half-life in [2, 63], top 20 by p.

Holm correction is applied across H2a and H2b at family-wise α = 0.05. A stationary-bootstrap 95%
CI for Sharpe (mean block 20 days, 2,000 resamples) is reported as a robustness check. A claim of
"edge" also requires the **Deflated Sharpe Ratio > 0.95**, computed over the 12-configuration grid
below.

**H3: does cointegration selection add value?** The H2a Sharpe is compared with the distribution
of Sharpe ratios from 200 seeds of the *random-pair* selector under identical rules and costs. The
empirical one-sided p = (1 + #random ≥ naive) / 201. H3 is supported if p < 0.05. The
correlation-only selector (top-20 return correlation, no cointegration test) is reported alongside.

**H4: persistence.** The share of naive-selected pairs that are still EG-cointegrated (p < 0.05)
inside their trading window is higher than the share for random pairs. The test is Fisher's exact,
one-sided, α = 0.05. Caveat registered in advance: with 126-day trading windows the test has low
power, so a small persistence rate is expected even for genuine pairs.

## Primary configuration (frozen)

| Item | Value |
|---|---|
| Universe | Stocks in the dataset with ≥ 98% price coverage in the formation window and a price on its first day |
| Formation | 252 trading days immediately before the trading window |
| Trading windows | Calendar half-years (Jan–Jun, Jul–Dec); the last one is partial (to 2025-08-06) |
| Pre-filter | Pearson correlation of daily log returns ≥ 0.3 |
| Test | Engle–Granger, constant, ADF lag 1, run in both directions, max p-value (MacKinnon 2010) |
| Hedge | OLS on formation log prices |
| Spread z | (spread − formation mean) / formation sd |
| Rules | Enter at \|z\| ≥ 2, exit at \|z\| ≤ 0.5, stop at \|z\| ≥ 4 (no re-entry in that window), flat at window end |
| Execution | Signal at close t, fill at close t+1 |
| Sizing | 20 equal capital slots; empty slots earn 0; gross exposure 1 per pair at entry; shares held fixed |
| Costs (per side, bps of notional) | brokerage 1, exchange 0.2, GST 18% on both, stamp 0.2 (buys), STT 2 (sells), slippage 5 |
| Risk-free | 0 (returns are on a self-financing long/short book; see README) |

**Robustness grid (12 configs, naive selector):** formation {252, 504} × entry z {1.5, 2.0, 2.5} ×
hedge {OLS, Kalman (δ = 1e-5, innovation z-score)}. The grid is used for the Deflated Sharpe Ratio
(N = 12 trials, trial-Sharpe variance taken from the grid) and for the Probability of Backtest
Overfitting (CSCV, 16 blocks).

## Secondary and descriptive (no hypothesis test)

In-sample vs out-of-sample Sharpe for each window, stop-loss counts, Johansen/EG agreement, cost
sensitivity (cost scale 0 and 2), execution lag 0, regime split (NIFTY 100 63-day realised vol
above/below the holdout median), returns by calendar year, and NIFTY 100 index and
equal-weight buy-and-hold for context.

## Commitments

* The holdout is run once with the configuration above. Bugs found afterwards are fixed and both
  the original and the corrected numbers are reported, with the change logged below.
* The result is reported as is, including "no edge after costs".

## Deviations log

1. **2026-12-07, after the holdout run: NaN handling in Holm (reporting only).** The BH strategy
   made no trades in the holdout, so its PSR is undefined. The first run produced NaN p-values,
   which `argsort` handled silently. The code now sets an undefined p to 1 (no evidence) before
   the Holm step, and the PSR and Sharpe-SE functions return NaN instead of warning on constant
   returns. Effect: the BH row shows p = n/a instead of NaN. The naive selector's Holm-adjusted p
   is 0.918 both before and after the fix. Every other number is identical between the two runs
   (the runner is deterministic).
2. **Not a change, recorded for transparency:** the holdout was run a second time, with the same
   configuration, to regenerate the files after fix 1. Both runs printed the same headline line
   (naive Sharpe 0.05 [−0.75, 0.83], DSR 0.246, PBO 0.76).
