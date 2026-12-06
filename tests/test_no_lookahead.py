"""Leak tests: corrupt the future and check that nothing decided earlier changes."""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from statarb.backtest import CostModel, RuleConfig, signals, simulate_pair
from statarb.synthetic import panel
from statarb.walkforward import WFConfig, run_walkforward, run_window


@pytest.fixture(scope="module")
def px():
    rng = np.random.default_rng(42)
    p, _ = panel(800, 10, 4, rng, start="2015-01-01")
    return p


def _corrupt_after(px: pd.DataFrame, t: pd.Timestamp, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = px.copy()
    mask = out.index > t
    out.loc[mask] = out.loc[mask].to_numpy() * np.exp(rng.normal(0, 0.3, (mask.sum(), px.shape[1])))
    return out


@pytest.mark.parametrize("hedge", ["ols", "kalman"])
def test_selection_and_formation_ignore_trading_window(px, hedge):
    cfg = WFConfig(hedge=hedge)
    start, end = px.index[400], px.index[525]
    a = run_window(px, start, end, cfg, np.random.default_rng(0))
    b = run_window(
        _corrupt_after(px, start - pd.Timedelta(days=1)), start, end, cfg, np.random.default_rng(0)
    )
    pd.testing.assert_frame_equal(a.pairs, b.pairs)
    pd.testing.assert_series_equal(a.is_net, b.is_net)


@pytest.mark.parametrize("hedge", ["ols", "kalman"])
def test_positions_and_returns_up_to_t_ignore_prices_after_t(px, hedge):
    cfg = WFConfig(hedge=hedge, cost=CostModel())
    start, end = px.index[400], px.index[525]
    cut = px.index[460]
    a = run_window(px, start, end, cfg, np.random.default_rng(0))
    b = run_window(_corrupt_after(px, cut), start, end, cfg, np.random.default_rng(0))
    assert len(a.pairs) > 0
    # Returns booked on days <= cut depend only on prices <= cut.
    pd.testing.assert_series_equal(a.oos_net.loc[:cut], b.oos_net.loc[:cut])
    assert not a.oos_net.loc[cut:].equals(b.oos_net.loc[cut:])


def test_signal_uses_only_past_z():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 2, 200)
    base, _ = signals(z, RuleConfig())
    z2 = z.copy()
    z2[120:] = -z2[120:]
    alt, _ = signals(z2, RuleConfig())
    np.testing.assert_array_equal(base[:120], alt[:120])


def test_execution_lag_delays_positions():
    z = np.array([0, -3, -3, -3, 0, 0, 0], dtype=float)
    ones = np.ones(7)
    r0 = simulate_pair(ones, ones, z, ones, RuleConfig(lag=0), CostModel(scale=0))
    r1 = simulate_pair(ones, ones, z, ones, RuleConfig(lag=1), CostModel(scale=0))
    assert np.argmax(r1.position != 0) == np.argmax(r0.position != 0) + 1


def test_until_truncates_data(px):
    cfg = WFConfig()
    until = "2017-07-01"
    a = run_walkforward(px, cfg, "2016-01-01", "2017-01-01", until=until)
    b = run_walkforward(
        _corrupt_after(px, pd.Timestamp(until)), cfg, "2016-01-01", "2017-01-01", until=until
    )
    pd.testing.assert_series_equal(a.net, b.net)
    assert a.net.index.max() < pd.Timestamp(until)


def test_random_selector_is_seeded(px):
    cfg = replace(WFConfig(), selector="random", seed=7)
    a = run_walkforward(px, cfg, "2016-01-01", "2016-07-01")
    b = run_walkforward(px, cfg, "2016-01-01", "2016-07-01")
    pd.testing.assert_series_equal(a.net, b.net)
