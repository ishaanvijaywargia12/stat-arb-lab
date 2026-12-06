import numpy as np
import pandas as pd
import pytest

from statarb.backtest import CostModel, RuleConfig, signals, simulate_pair
from statarb.discovery import ScreenConfig
from statarb.synthetic import panel
from statarb.walkforward import WFConfig, half_year_starts, run_walkforward

FREE = CostModel(scale=0.0)


def test_signal_state_machine():
    rule = RuleConfig(z_in=2.0, z_out=0.5, z_stop=4.0, lag=1)
    z = np.array([0.0, 2.1, 1.0, 0.4, -2.5, -0.3, 3.0, 4.5, 0.0, 2.5])
    pos, stops = signals(z, rule)
    np.testing.assert_array_equal(pos, [0, -1, -1, 0, 1, 0, -1, 0, 0, 0])
    assert stops == 1  # after the stop at 4.5 the pair is not re-entered


def test_no_entry_beyond_stop_level():
    pos, _ = signals(np.array([5.0, -5.0]), RuleConfig())
    assert not pos.any()


def test_cost_rates_are_as_documented():
    c = CostModel()
    common = (1.0 + 0.2) * 1.18 + 5.0
    assert c.buy_rate == pytest.approx((common + 0.2) / 1e4)
    assert c.sell_rate == pytest.approx((common + 2.0) / 1e4)
    assert CostModel(scale=2).sell_rate == pytest.approx(2 * c.sell_rate)


def test_hand_computed_pnl_with_lag_and_costs():
    # Signal on day 1 (z=-3 -> long spread), executed day 2 (lag 1). beta = 1 -> w = +-0.5.
    pa = np.array([100.0, 100.0, 100.0, 110.0, 110.0])
    pb = np.array([50.0, 50.0, 50.0, 50.0, 55.0])
    z = np.array([0.0, -3.0, -1.0, 0.0, 0.0])  # exit signal day 3 -> executed day 4
    beta = np.ones(5)
    c = CostModel()
    res = simulate_pair(pa, pb, z, beta, RuleConfig(lag=1), c)
    np.testing.assert_array_equal(res.position, [0, 0, 1, 1, 0])
    # Day 3: long 0.5/100 sh of A gains 10 -> +0.05. Day 4: short 0.5/50 sh of B loses 5 -> -0.05.
    np.testing.assert_allclose(res.gross, [0, 0, 0, 0.05, -0.05])
    entry = 0.5 * c.buy_rate + 0.5 * c.sell_rate
    exit_ = 0.55 * c.sell_rate + 0.55 * c.buy_rate  # both legs worth 0.55 at exit
    np.testing.assert_allclose(res.cost, [0, 0, entry, 0, exit_])
    assert res.n_trades == 1


def test_always_flat_on_last_day():
    z = np.full(10, -3.0)
    res = simulate_pair(np.ones(10), np.ones(10), z, np.ones(10), RuleConfig(z_stop=9), FREE)
    assert res.position[-1] == 0


def test_missing_price_forces_exit():
    pa = np.array([1.0, 1.0, 1.0, np.nan, 1.0, 1.0])
    z = np.array([-3.0, -3.0, -3.0, -3.0, -3.0, -3.0])
    res = simulate_pair(pa, np.ones(6), z, np.ones(6), RuleConfig(z_stop=9), FREE)
    assert res.position[3] == 0


def _synthetic_wf(n_random, n_pairs, seed, **kw):
    rng = np.random.default_rng(seed)
    px, truth = panel(1000, n_random, n_pairs, rng, start="2015-01-01", **kw)
    # Independent random walks are uncorrelated, so drop the correlation pre-filter to make the
    # null test bite: every pair goes through Engle-Granger + BH.
    cfg = WFConfig(cost=FREE, screen=ScreenConfig(min_corr=-1.0))
    return run_walkforward(px, cfg, "2016-01-01", "2018-07-01"), truth


def test_planted_pairs_are_traded_profitably_gross():
    res, truth = _synthetic_wf(10, 4, seed=0)
    picked = {(a, b) for w in res.windows for a, b in zip(w.pairs["a"], w.pairs["b"], strict=True)}
    assert picked and picked <= truth
    assert res.gross.sum() > 0
    assert sum(w.n_trades for w in res.windows) > 10


def test_pure_random_walk_null_mostly_does_not_trade():
    res, _ = _synthetic_wf(25, 0, seed=1)
    n_pairs = sum(len(w.pairs) for w in res.windows)
    # 300 pairs tested per window x 6 windows; BH should let through almost none.
    assert all(w.n_candidates == 300 for w in res.windows)
    assert n_pairs <= 3


def test_half_year_starts():
    idx = pd.bdate_range("2020-01-01", "2021-12-31")
    s = half_year_starts(idx, "2020-01-01", "2021-07-01")
    assert [d.strftime("%Y-%m-%d") for d in s] == [
        "2020-01-01",
        "2020-07-01",
        "2021-01-01",
        "2021-07-01",
    ]
