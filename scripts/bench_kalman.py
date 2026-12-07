"""Benchmark: reference numpy Kalman vs numba version. Prints a markdown table."""

import platform
import time

import numpy as np

from statarb.coint import kalman_hedge
from statarb.fast import kalman_hedge_fast
from statarb.synthetic import cointegrated_pair


def best_of(fn, reps=5):
    t = []
    for _ in range(reps):
        s = time.perf_counter()
        fn()
        t.append(time.perf_counter() - s)
    return min(t)


rng = np.random.default_rng(0)
kalman_hedge_fast(*cointegrated_pair(10, rng)[:2])  # JIT warm-up (excluded)
print(f"machine: {platform.machine()} {platform.system()}, Python {platform.python_version()}")
print("| series length | numpy (ms) | numba (ms) | speed-up |")
print("|---|---|---|---|")
for n in (378, 5_000, 100_000):
    y, x, _ = cointegrated_pair(n, rng)
    a = best_of(lambda y=y, x=x: kalman_hedge(y, x))
    b = best_of(lambda y=y, x=x: kalman_hedge_fast(y, x))
    print(f"| {n:,} | {a * 1e3:.2f} | {b * 1e3:.3f} | {a / b:.0f}x |")
