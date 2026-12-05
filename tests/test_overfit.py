import numpy as np

from quant_lab.overfit import deflated_sharpe, expected_max_sharpe, purged_splits


def test_more_trials_lower_dsr():
    rng = np.random.default_rng(0)
    r = rng.normal(0.001, 0.01, 1000)
    assert deflated_sharpe(r, 1) > deflated_sharpe(r, 100) > deflated_sharpe(r, 10000)


def test_expected_max_grows_with_trials():
    assert expected_max_sharpe(1, 0.01) == 0.0
    assert expected_max_sharpe(1000, 0.01) > expected_max_sharpe(10, 0.01) > 0


def test_noise_not_significant_after_many_trials():
    rng = np.random.default_rng(1)
    r = rng.normal(0, 0.01, 500)
    assert deflated_sharpe(r, 200) < 0.95


def test_purged_splits_no_overlap():
    for tr, te in purged_splits(100, k=5, embargo=3, horizon=5):
        assert not set(tr) & set(range(te[0] - 5, te[-1] + 4))
