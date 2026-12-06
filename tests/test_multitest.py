import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from statarb.discovery import ScreenConfig, formation_universe, screen_pairs, select_pairs
from statarb.multitest import (
    benjamini_hochberg,
    bh_adjusted,
    joint_day_shuffle,
    permutation_null_counts,
)
from statarb.synthetic import panel


def test_bh_matches_statsmodels():
    rng = np.random.default_rng(0)
    p = np.concatenate([rng.uniform(size=200), rng.uniform(0, 0.001, size=20)])
    rej, adj, *_ = multipletests(p, alpha=0.05, method="fdr_bh")
    np.testing.assert_array_equal(benjamini_hochberg(p, 0.05), rej)
    np.testing.assert_allclose(bh_adjusted(p), adj)


def test_bh_rejects_nothing_under_global_null_mostly():
    rng = np.random.default_rng(1)
    any_rej = np.mean([benjamini_hochberg(rng.uniform(size=300)).any() for _ in range(300)])
    # Under the global null, BH controls FWER at q: P(any rejection) <= 0.05.
    assert any_rej < 0.09


def test_joint_shuffle_preserves_return_correlation():
    rng = np.random.default_rng(2)
    px, _ = panel(300, 6, 2, rng)
    logp = np.log(px)
    sh = joint_day_shuffle(logp, rng)
    pd.testing.assert_frame_equal(logp.diff().corr(), sh.diff().corr(), atol=1e-10)
    assert not np.allclose(sh.to_numpy(), logp.to_numpy())


def test_screen_finds_planted_pairs_with_few_false_discoveries():
    rng = np.random.default_rng(3)
    px, truth = panel(252, 30, 5, rng)
    cfg = ScreenConfig(min_corr=-1.0)  # test every pair: 40 choose 2 = 780 tests
    logp = formation_universe(px, cfg.min_coverage)
    res = screen_pairs(logp, cfg)
    assert len(res) == 780
    res["bh"] = benjamini_hochberg(res["pvalue"].to_numpy(), cfg.fdr_q)
    found = {(r.a, r.b) for r in res[res["bh"]].itertuples()}
    assert len(found & truth) >= 4  # power: most planted pairs recovered
    assert len(found - truth) <= 3  # FDR 5% of ~5 discoveries -> expect < 1 false
    # Raw p < 0.05 admits false pairs (the symmetric max-p test is conservative, so fewer than
    # 0.05 * 775 ~ 39); BH removes them.
    false_raw = (res["pvalue"] < 0.05) & ~res.apply(lambda r: (r.a, r.b) in truth, axis=1)
    assert false_raw.sum() > 5


def test_pure_random_walk_panel_selects_almost_nothing():
    rng = np.random.default_rng(4)
    px, _ = panel(252, 40, 0, rng)
    cfg = ScreenConfig(min_corr=-1.0)
    logp = formation_universe(px, cfg.min_coverage)
    sel = select_pairs(logp, screen_pairs(logp, cfg), cfg)
    assert len(sel) <= 2


def test_permutation_null_kills_planted_pairs():
    rng = np.random.default_rng(5)
    px, _ = panel(252, 4, 4, rng)
    cfg = ScreenConfig(min_corr=-1.0)
    logp = formation_universe(px, cfg.min_coverage)
    real = select_pairs(logp, screen_pairs(logp, cfg), cfg)
    null = permutation_null_counts(
        logp, lambda lp: screen_pairs(lp, cfg), n_perm=10, q=0.05, alpha=0.05, rng=rng
    )
    assert len(real) >= 3
    assert null["n_bh"].mean() < 1.0
