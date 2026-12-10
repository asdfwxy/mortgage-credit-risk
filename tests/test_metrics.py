"""Hand-checked cases for src/validation/metrics.py."""
import numpy as np
import pandas as pd
import pytest

from src.validation import metrics as m


def test_auc_hand_computed():
    # Defaulters score 0.35 and 0.8; non-defaulters 0.1 and 0.4.
    # Of the 4 defaulter/non-defaulter pairs, 3 are ordered correctly -> AUC 0.75.
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.4, 0.35, 0.8])
    assert m.auc(y, p) == pytest.approx(0.75)
    assert m.gini(y, p) == pytest.approx(0.5)


def test_auc_ties_count_half():
    assert m.auc(np.array([0, 1]), np.array([0.3, 0.3])) == pytest.approx(0.5)


def test_auc_perfect_and_reversed():
    y = np.array([0, 0, 1, 1])
    assert m.auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    assert m.auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == pytest.approx(0.0)


def test_ks_perfect_separation_and_hand_case():
    y = np.array([0, 0, 1, 1])
    assert m.ks(y, np.array([0.1, 0.2, 0.8, 0.9])) == pytest.approx(1.0)
    # Same data as the AUC case: largest CDF gap is 0.5 (at threshold 0.1 or 0.35).
    assert m.ks(y, np.array([0.1, 0.4, 0.35, 0.8])) == pytest.approx(0.5)


def test_psi_identical_is_zero():
    x = np.arange(1000, dtype=float)
    assert m.psi(x, x) == pytest.approx(0.0, abs=1e-9)


def test_psi_hand_computed_categories():
    # Shares 50/50 -> 25/75:
    # (0.25-0.5)ln(0.25/0.5) + (0.75-0.5)ln(0.75/0.5) = 0.17329 + 0.10137 = 0.27465
    expected = np.array(["A"] * 50 + ["B"] * 50)
    actual = np.array(["A"] * 25 + ["B"] * 75)
    assert m.psi(expected, actual) == pytest.approx(0.27465, abs=1e-4)
    assert m.psi_label(0.27465) == "significant shift"


def test_psi_numeric_uses_expected_quantiles():
    rng = np.random.default_rng(0)
    base = rng.normal(size=20_000)
    assert m.psi(base, rng.normal(size=20_000)) < 0.01        # same distribution
    assert m.psi(base, rng.normal(loc=1.0, size=20_000)) > 0.25  # shifted by 1 sd


def test_calibration_table_exact_counts():
    # Two groups of 100 with PD 0.1 and 0.3 and exactly 10 and 30 defaults.
    p = np.array([0.1] * 100 + [0.3] * 100)
    y = np.array([1] * 10 + [0] * 90 + [1] * 30 + [0] * 70)
    t = m.calibration_table(y, p, n_groups=2)
    assert t.observed_dr.tolist() == pytest.approx([0.1, 0.3])
    assert t.expected_defaults.tolist() == pytest.approx([10, 30])
    assert t.within_interval.all()
    assert (t.binomial_p_value > 0.9).all()


def test_calibration_detects_bias():
    # Predicted 1%, observed 5% on 10,000 loans: far outside the interval.
    p = np.full(10_000, 0.01)
    y = np.zeros(10_000, dtype=int)
    y[:500] = 1
    t = m.calibration_table(y, p, n_groups=1)
    assert not t.within_interval.iloc[0]
    assert t.binomial_p_value.iloc[0] < 1e-10


def test_hosmer_lemeshow_zero_when_observed_equals_expected():
    p = np.array([0.1] * 100 + [0.3] * 100 + [0.5] * 100)
    y = np.array([1] * 10 + [0] * 90 + [1] * 30 + [0] * 70 + [1] * 50 + [0] * 50)
    stat, pval = m.hosmer_lemeshow(y, p, n_groups=3)
    assert stat == pytest.approx(0.0, abs=1e-9)
    assert pval == pytest.approx(1.0)


def test_rank_order():
    edges = np.array([0.0, 0.2, 0.5, 1.0])
    p = np.array([0.1, 0.1, 0.3, 0.3, 0.7, 0.7])
    y_good = np.array([0, 0, 0, 1, 1, 1])
    t, ok = m.rank_order(y_good, p, edges)
    assert ok and t.observed_dr.tolist() == pytest.approx([0.0, 0.5, 1.0])
    y_bad = np.array([1, 1, 0, 0, 1, 1])
    _, ok = m.rank_order(y_bad, p, edges)
    assert not ok
