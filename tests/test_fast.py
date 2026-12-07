import numpy as np
import pytest

from statarb.coint import kalman_hedge
from statarb.fast import _kalman_loop, kalman_hedge_fast, kalman_loop_numba
from statarb.synthetic import cointegrated_pair


@pytest.mark.parametrize("impl", ["python_unrolled", "numba"])
def test_fast_kalman_matches_reference(impl):
    if impl == "numba" and kalman_loop_numba is None:
        pytest.skip("numba not installed")
    rng = np.random.default_rng(0)
    y, x, _ = cointegrated_pair(800, rng)
    ref = kalman_hedge(y, x, delta=1e-5, obs_var=2e-4, init_beta=1.1, init_alpha=0.2)
    if impl == "numba":
        out = kalman_hedge_fast(y, x, 1e-5, 2e-4, 1.1, 0.2, 1.0)
    else:
        out = _kalman_loop(y, x, 1e-5, 2e-4, 1.1, 0.2, 1.0)
    for a, b in zip(out, (ref.beta, ref.alpha, ref.innovation, ref.innovation_var), strict=True):
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-12)
