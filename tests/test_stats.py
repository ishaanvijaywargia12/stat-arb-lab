import numpy as np
import pandas as pd
import pytest

from statarb.stats import (
    bootstrap_ci,
    deflated_sharpe,
    expected_max_sharpe,
    max_drawdown,
    pbo_cscv,
    probabilistic_sharpe,
    sharpe,
    sharpe_se,
    stationary_bootstrap_indices,
)


def test_sharpe_se_matches_monte_carlo_for_gaussian():
    rng = np.random.default_rng(0)
    T = 500
    est = [sharpe(rng.normal(0.0005, 0.01, T)) for _ in range(3000)]
    r = rng.normal(0.0005, 0.01, T)
    assert sharpe_se(r) == pytest.approx(np.std(est), rel=0.1)


def test_sharpe_se_grows_with_fat_tails():
    rng = np.random.default_rng(1)
    g = rng.normal(0.001, 0.01, 2000)
    t = rng.standard_t(3, 2000) * 0.01 / np.sqrt(3) + 0.001
    assert sharpe_se(t) > sharpe_se(g)


def test_stationary_bootstrap_block_length():
    rng = np.random.default_rng(2)
    idx = stationary_bootstrap_indices(100_000, 20.0, rng)
    breaks = np.mean(np.diff(idx) != 1)
    assert breaks == pytest.approx(1 / 20, rel=0.1)


def test_bootstrap_ci_covers_truth_for_iid_mean():
    rng = np.random.default_rng(3)
    hits = 0
    for s in range(60):
        r = rng.normal(0.1, 1.0, 300)
        lo, hi, _ = bootstrap_ci(r, np.mean, n_boot=300, mean_block=5, seed=s)
        hits += lo <= 0.1 <= hi
    assert hits / 60 > 0.85


def test_bootstrap_ci_widens_for_autocorrelated_returns():
    rng = np.random.default_rng(4)
    e = rng.normal(size=2000)
    ar = np.empty_like(e)
    ar[0] = e[0]
    for t in range(1, e.size):
        ar[t] = 0.8 * ar[t - 1] + e[t]
    lo1, hi1, _ = bootstrap_ci(ar, np.mean, n_boot=300, mean_block=1.0, seed=0)
    lo2, hi2, _ = bootstrap_ci(ar, np.mean, n_boot=300, mean_block=40.0, seed=0)
    assert (hi2 - lo2) > 1.8 * (hi1 - lo1)


def test_psr_half_at_benchmark_and_monotone():
    rng = np.random.default_rng(5)
    r = rng.normal(0.001, 0.01, 1000)
    sr = r.mean() / r.std(ddof=1)
    assert probabilistic_sharpe(r, sr) == pytest.approx(0.5)
    assert probabilistic_sharpe(r, 0.0) > probabilistic_sharpe(r, 0.05)


def test_expected_max_sharpe_matches_simulation():
    rng = np.random.default_rng(6)
    n, T = 20, 500
    maxes = [max(sharpe(rng.normal(0, 1, T), 1) for _ in range(n)) for _ in range(400)]
    v = 1 / T  # variance of per-period SR estimate under the null
    assert expected_max_sharpe(v, n) == pytest.approx(np.mean(maxes), rel=0.1)


def test_dsr_penalises_more_trials():
    rng = np.random.default_rng(7)
    r = rng.normal(0.0008, 0.01, 750)
    few = deflated_sharpe(r, rng.normal(0, 0.03, 3))
    many = deflated_sharpe(r, rng.normal(0, 0.03, 200))
    assert many.dsr < few.dsr


def test_pbo_noise_strategies_near_half_on_average():
    # One draw can land anywhere (the CSCV splits share data), so average over draws.
    rng = np.random.default_rng(8)
    pbos = [
        pbo_cscv(pd.DataFrame(rng.normal(0, 0.01, (400, 12))), n_blocks=8).pbo for _ in range(40)
    ]
    assert 0.38 < np.mean(pbos) < 0.62


def test_pbo_low_when_one_strategy_is_genuinely_better():
    rng = np.random.default_rng(9)
    m = rng.normal(0, 0.01, (1000, 12))
    m[:, 3] += 0.003
    assert pbo_cscv(pd.DataFrame(m), n_blocks=10).pbo < 0.05


def test_max_drawdown():
    assert max_drawdown(np.array([0.1, -0.05, -0.1, 0.2])) == pytest.approx(0.15)
    assert max_drawdown(np.array([-0.1, 0.05])) == pytest.approx(0.1)


def test_constant_returns_give_nan_not_warnings():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(probabilistic_sharpe(np.zeros(100)))
        assert np.isnan(sharpe_se(np.zeros(100)))
        assert sharpe(np.zeros(100)) == 0.0
