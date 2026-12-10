"""Validation metrics for PD models.

Pure functions on numpy arrays, each checked against hand-computed cases in
tests/test_metrics.py. Notation: y is the 0/1 default flag, p the predicted PD.
"""
import numpy as np
import pandas as pd
from scipy import stats


# ---------------------------------------------------------------- discrimination
def auc(y: np.ndarray, p: np.ndarray) -> float:
    """Probability that a random defaulter has a higher PD than a random non-defaulter
    (ties count one half). Computed from ranks (Mann-Whitney U)."""
    y = np.asarray(y)
    ranks = stats.rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def gini(y: np.ndarray, p: np.ndarray) -> float:
    return 2 * auc(y, p) - 1


def ks(y: np.ndarray, p: np.ndarray) -> float:
    """Largest gap between the cumulative PD distributions of defaulters and non-defaulters."""
    y = np.asarray(y)
    p = np.asarray(p)
    thresholds = np.unique(p)
    cdf_bad = np.searchsorted(np.sort(p[y == 1]), thresholds, side="right") / max(y.sum(), 1)
    cdf_good = np.searchsorted(np.sort(p[y == 0]), thresholds, side="right") / max((1 - y).sum(), 1)
    return float(np.max(np.abs(cdf_bad - cdf_good)))


# ---------------------------------------------------------------- calibration
def calibration_table(y: np.ndarray, p: np.ndarray, n_groups: int = 10, alpha: float = 0.05) -> pd.DataFrame:
    """Groups by predicted PD (equal counts). For each group: predicted and observed
    default rates, an exact two-sided binomial test of observed defaults against the
    mean predicted PD, and the 95% interval for defaults under the prediction."""
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["group"] = pd.qcut(df.p.rank(method="first"), n_groups, labels=False) + 1
    rows = []
    for g, d in df.groupby("group"):
        n, k, pd_mean = len(d), int(d.y.sum()), float(d.p.mean())
        lo, hi = stats.binom.ppf([alpha / 2, 1 - alpha / 2], n, pd_mean)
        rows.append({
            "group": int(g), "n": n, "mean_pd": pd_mean, "observed_dr": k / n, "defaults": k,
            "expected_defaults": n * pd_mean, "expected_low": int(lo), "expected_high": int(hi),
            "binomial_p_value": float(stats.binomtest(k, n, pd_mean).pvalue),
        })
    table = pd.DataFrame(rows)
    table["within_interval"] = table.defaults.between(table.expected_low, table.expected_high)
    return table


def hosmer_lemeshow(y: np.ndarray, p: np.ndarray, n_groups: int = 10) -> tuple[float, float]:
    """Chi-square of observed vs expected defaults and non-defaults across PD groups
    (n_groups - 2 degrees of freedom). Returns (statistic, p-value)."""
    t = calibration_table(y, p, n_groups)
    exp_bad = t.expected_defaults
    exp_good = t.n - exp_bad
    obs_bad = t.defaults
    obs_good = t.n - obs_bad
    stat = float((((obs_bad - exp_bad) ** 2) / exp_bad + ((obs_good - exp_good) ** 2) / exp_good).sum())
    return stat, float(stats.chi2.sf(stat, n_groups - 2))


# ---------------------------------------------------------------- stability
def psi(expected: np.ndarray, actual: np.ndarray, edges: np.ndarray | None = None,
        n_bins: int = 10, eps: float = 1e-6) -> float:
    """Population stability index of `actual` against `expected`.
    Numeric inputs are binned on the expected sample's quantiles (or given edges);
    non-numeric inputs are compared category by category."""
    e, a = pd.Series(expected), pd.Series(actual)
    if pd.api.types.is_numeric_dtype(e):
        if edges is None:
            edges = np.unique(np.nanquantile(e, np.linspace(0, 1, n_bins + 1)))
        inner = edges[1:-1]
        e_bins = pd.Series(np.searchsorted(inner, e, side="right")).where(e.notna().to_numpy(), -1)
        a_bins = pd.Series(np.searchsorted(inner, a, side="right")).where(a.notna().to_numpy(), -1)
    else:
        e_bins, a_bins = e.astype(str), a.astype(str)
    e_share = e_bins.value_counts(normalize=True)
    a_share = a_bins.value_counts(normalize=True)
    keys = e_share.index.union(a_share.index)
    e_s = e_share.reindex(keys, fill_value=0).to_numpy() + eps
    a_s = a_share.reindex(keys, fill_value=0).to_numpy() + eps
    return float(np.sum((a_s - e_s) * np.log(a_s / e_s)))


def psi_label(value: float) -> str:
    return "stable" if value < 0.10 else "monitor" if value < 0.25 else "significant shift"


# ---------------------------------------------------------------- rank ordering
def rank_order(y: np.ndarray, p: np.ndarray, edges: np.ndarray) -> tuple[pd.DataFrame, bool]:
    """Observed default rate in PD bands defined by fixed edges (usually training deciles).
    Returns the table and whether observed rates never fall as the band rises."""
    band = np.searchsorted(edges[1:-1], p, side="right") + 1
    t = (pd.DataFrame({"band": band, "y": y, "p": p})
         .groupby("band").agg(n=("y", "size"), mean_pd=("p", "mean"), observed_dr=("y", "mean"))
         .reset_index())
    return t, bool(np.all(np.diff(t.observed_dr) >= 0))
