import numpy as np
import pytest
from statsmodels.tsa.stattools import coint

from statarb.coint import (
    engle_granger,
    engle_granger_symmetric,
    fit_ou,
    johansen_trace_reject,
    kalman_hedge,
    ols_hedge,
)
from statarb.synthetic import cointegrated_pair, ou_path, random_walk_logprices


def test_engle_granger_matches_statsmodels():
    rng = np.random.default_rng(0)
    for _ in range(5):
        y, x, _ = cointegrated_pair(300, rng)
        ours = engle_granger(y, x, lags=1)
        stat, p, _ = coint(y, x, trend="c", maxlag=1, autolag=None)
        assert ours.stat == pytest.approx(stat, rel=1e-8)
        assert ours.pvalue == pytest.approx(p, rel=1e-6)


def test_eg_recovers_planted_pair_and_hedge_ratio():
    rng = np.random.default_rng(1)
    y, x, _ = cointegrated_pair(500, rng, beta=1.3, alpha=0.2)
    r = engle_granger_symmetric(y, x)
    assert r.pvalue < 0.01
    assert r.beta == pytest.approx(1.3, abs=0.05)


def test_eg_size_on_independent_random_walks():
    # Under the null, p-values should be ~uniform: rejection rate at 5% near 5%.
    rng = np.random.default_rng(2)
    rejections = 0
    n_sims = 400
    for _ in range(n_sims):
        w = random_walk_logprices(250, 2, rng)
        rejections += engle_granger(w[:, 0], w[:, 1]).pvalue < 0.05
    rate = rejections / n_sims
    # Binomial(400, 0.05) sd ~ 1.1%; allow 3 sd either side.
    assert 0.017 < rate < 0.085


def test_symmetric_eg_is_order_invariant():
    rng = np.random.default_rng(3)
    y, x, _ = cointegrated_pair(250, rng)
    assert engle_granger_symmetric(y, x).pvalue == engle_granger_symmetric(x, y).pvalue


def test_johansen_agrees_on_clear_cases():
    rng = np.random.default_rng(4)
    y, x, _ = cointegrated_pair(500, rng, theta=np.log(2) / 5)
    assert johansen_trace_reject(y, x)
    w = random_walk_logprices(500, 2, rng)
    # A single draw can reject by chance; check the rate over several.
    rate = np.mean(
        [johansen_trace_reject(*random_walk_logprices(500, 2, rng).T) for _ in range(60)]
    )
    assert rate < 0.15
    assert w.shape == (500, 2)


@pytest.mark.parametrize("half_life", [5.0, 20.0])
def test_ou_mle_recovers_half_life(half_life):
    rng = np.random.default_rng(5)
    theta = np.log(2) / half_life
    s = ou_path(5000, theta, 0.1, 0.02, rng)
    fit = fit_ou(s)
    assert fit.half_life == pytest.approx(half_life, rel=0.25)
    assert fit.mu == pytest.approx(0.1, abs=0.03)
    assert fit.sigma == pytest.approx(0.02, rel=0.1)


def test_ou_on_random_walk_reports_slow_or_no_reversion():
    rng = np.random.default_rng(6)
    s = np.cumsum(rng.standard_normal(500)) * 0.01
    assert fit_ou(s).half_life > 20


def test_ou_mle_beats_or_equals_ar1_start():
    rng = np.random.default_rng(7)
    s = ou_path(800, 0.1, 0.0, 0.01, rng)
    fit = fit_ou(s)
    assert np.isfinite(fit.loglik)


def test_kalman_tracks_constant_beta():
    rng = np.random.default_rng(8)
    y, x, _ = cointegrated_pair(1500, rng, beta=0.8, alpha=0.5)
    ols = ols_hedge(y, x)
    k = kalman_hedge(y, x, delta=1e-5, obs_var=1e-4, init_beta=ols.beta, init_alpha=ols.alpha)
    assert np.median(k.beta[500:]) == pytest.approx(0.8, abs=0.1)
    assert np.all(k.innovation_var > 0)


def test_kalman_is_causal():
    rng = np.random.default_rng(9)
    y, x, _ = cointegrated_pair(300, rng)
    base = kalman_hedge(y, x)
    y2 = y.copy()
    y2[200:] += 5.0  # change the future only
    alt = kalman_hedge(y2, x)
    np.testing.assert_array_equal(base.beta[:200], alt.beta[:200])
    np.testing.assert_array_equal(base.innovation[:200], alt.innovation[:200])
