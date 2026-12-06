"""Single-pair z-score trading with share-based P&L and Indian transaction costs.

Conventions (all checked by tests):
* The signal at close t uses prices up to t only. With ``lag`` = 1 the trade is executed at the
  close of t+1 (the default: one full day between signal and fill).
* A position holds a fixed number of shares from entry to exit (no daily rebalancing). Capital per
  pair is 1; gross exposure at entry is 1 (|w_a| + |w_b| = 1).
* Returns are booked on the day they happen; costs on the day of the trade.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CostModel:
    """Per-side costs in basis points of traded notional.

    Modelled on NSE single-stock futures, since shorting cash equities overnight is not possible
    for retail in India (see README). Values are conservative round numbers, not a broker quote.
    """

    brokerage_bps: float = 1.0  # flat ~Rs 20/order is ~0.4 bp on a Rs 5 lakh leg; 1 bp is cautious
    exchange_bps: float = 0.2  # NSE futures transaction charge ~0.173 bp + SEBI fee
    gst_rate: float = 0.18  # on brokerage + exchange charges
    stamp_buy_bps: float = 0.2  # stamp duty on futures buys (0.002%)
    stt_sell_bps: float = 2.0  # STT on futures sells (0.02% since Oct 2024; lower before)
    slippage_bps: float = 5.0  # half-spread + impact at the close, per side
    scale: float = 1.0  # multiply every cost (0 = frictionless, 2 = stress test)

    def _common(self) -> float:
        fees = self.brokerage_bps + self.exchange_bps
        return fees * (1 + self.gst_rate) + self.slippage_bps

    @property
    def buy_rate(self) -> float:
        return self.scale * (self._common() + self.stamp_buy_bps) / 1e4

    @property
    def sell_rate(self) -> float:
        return self.scale * (self._common() + self.stt_sell_bps) / 1e4


@dataclass(frozen=True)
class RuleConfig:
    z_in: float = 2.0
    z_out: float = 0.5
    z_stop: float = 4.0
    lag: int = 1


@dataclass
class PairResult:
    ret: np.ndarray  # daily net return on the pair's capital (length n)
    gross: np.ndarray
    cost: np.ndarray
    position: np.ndarray  # executed position held at the close of day t (-1, 0, +1)
    n_trades: int
    n_stops: int


def signals(z: np.ndarray, rule: RuleConfig) -> tuple[np.ndarray, int]:
    """Desired position after observing z_t. +1 = long spread (z very negative), -1 = short.

    After a stop-loss the pair is not re-entered in the same window (treated as broken).
    Returns (desired positions, number of stops).
    """
    n = z.size
    out = np.zeros(n)
    pos = 0.0
    stopped = False
    n_stops = 0
    for t in range(n):
        zt = z[t]
        if not np.isfinite(zt) or stopped:
            pos = 0.0
        elif pos == 0.0:
            if zt >= rule.z_in and zt < rule.z_stop:
                pos = -1.0
            elif zt <= -rule.z_in and zt > -rule.z_stop:
                pos = 1.0
        elif abs(zt) >= rule.z_stop:
            pos = 0.0
            stopped = True
            n_stops += 1
        elif (pos == -1.0 and zt <= rule.z_out) or (pos == 1.0 and zt >= -rule.z_out):
            pos = 0.0
        out[t] = pos
    return out, n_stops


def simulate_pair(
    pa: np.ndarray,
    pb: np.ndarray,
    z: np.ndarray,
    beta: np.ndarray,
    rule: RuleConfig,
    cost: CostModel,
) -> PairResult:
    """Trade spread log(pa) - beta log(pb) on z over one trading window. Flat at the end.

    ``beta`` is the hedge ratio known at each close (constant for OLS, filtered for Kalman).
    Days with a missing price force the pair flat (exit at the last valid price).
    """
    n = pa.size
    desired, n_stops = signals(z, rule)
    target = np.zeros(n)
    if rule.lag > 0:
        target[rule.lag :] = desired[: n - rule.lag]
    else:
        target[:] = desired
    target[-1] = 0.0  # always flat at the end of the window
    valid = np.isfinite(pa) & np.isfinite(pb)
    pa_f = _ffill(pa)
    pb_f = _ffill(pb)
    target[~valid] = 0.0

    gross = np.zeros(n)
    costs = np.zeros(n)
    held = np.zeros(n)
    sh_a = sh_b = 0.0  # shares per unit capital
    cur = 0.0
    n_trades = 0
    for t in range(n):
        if t > 0:
            gross[t] = sh_a * (pa_f[t] - pa_f[t - 1]) + sh_b * (pb_f[t] - pb_f[t - 1])
        if target[t] != cur:
            if cur != 0.0:  # close: sell longs, buy back shorts at today's price
                costs[t] += _trade_cost(sh_a * pa_f[t], sh_b * pb_f[t], closing=True, cost=cost)
                sh_a = sh_b = 0.0
            if target[t] != 0.0 and valid[t]:
                b = beta[t - rule.lag] if t >= rule.lag else beta[0]
                w_a = target[t] / (1 + abs(b))
                w_b = -target[t] * b / (1 + abs(b))
                sh_a, sh_b = w_a / pa_f[t], w_b / pb_f[t]
                costs[t] += _trade_cost(w_a, w_b, closing=False, cost=cost)
                n_trades += 1
            cur = target[t] if valid[t] else 0.0
        held[t] = cur
    return PairResult(gross - costs, gross, costs, held, n_trades, n_stops)


def _trade_cost(v_a: float, v_b: float, closing: bool, cost: CostModel) -> float:
    """Cost of trading values v_a, v_b (signed holdings). Opening a long = buy; closing = sell."""
    total = 0.0
    for v in (v_a, v_b):
        is_buy = (v > 0) != closing
        total += abs(v) * (cost.buy_rate if is_buy else cost.sell_rate)
    return total


def _ffill(a: np.ndarray) -> np.ndarray:
    out = a.astype(float).copy()
    for t in range(1, out.size):
        if not np.isfinite(out[t]):
            out[t] = out[t - 1]
    return out
