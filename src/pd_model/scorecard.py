"""Step 2 of the scorecard: variable selection and the logit PD model.

1. Candidate variables: IV >= 0.02, minus those excluded by design (see EXCLUDED).
2. WoE transform with the binning fitted in step 1 (training sample only).
3. Correlation check: of any pair with |r| > 0.6, keep the higher-IV variable.
4. Logistic regression on WoE. Variables are removed one at a time if their sign differs
   from the univariate sign (a sign of multicollinearity) or p > 0.05.
5. VIF on the final set, then scorecard points (base 600 at 50:1 good:bad odds, 20 points
   to double the odds).

Writes reports/tables/scorecard_*.csv and artifacts/scorecard.pkl.
Run from the repo root after step 1:  python -m src.pd_model.scorecard
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score

from src.pd_model.data import TARGET, load

TABLES = Path("reports/tables")
ARTIFACTS = Path("artifacts")
CORR_MAX = 0.6
P_MAX = 0.05
BASE_SCORE, BASE_ODDS, PDO = 600, 50, 20

# Excluded before modeling, with the reason recorded for the validation report.
EXCLUDED = {
    "orig_interest_rate": "Mostly identifies the origination era (6%+ pre-2008, 3-4% after); replaced by SATO",
    "rate_spread": "Equals SATO plus the change in market rates since origination, a macro component",
    "hpi_change_since_orig_pct": "Macro; its loan-level effect is carried by estimated current LTV",
    "hpi_yoy_pct": "Macro; same value for every loan in a state and year, acts as a year effect",
    "unemployment_rate": "Macro; enters through the stress-testing satellite model instead",
    "unemployment_change_12m": "Macro; enters through the stress-testing satellite model instead",
    "orig_ltv": "Superseded by estimated current LTV",
    "orig_cltv": "Superseded by estimated current LTV",
    "dti_status": "Bins identical to harp_indicator on the training sample",
}


# ---------------------------------------------------------------- helpers
def ks_stat(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(p)
    y = y[order]
    cum_bad = np.cumsum(y) / y.sum()
    cum_good = np.cumsum(1 - y) / (1 - y).sum()
    return float(np.max(np.abs(cum_bad - cum_good)))


def vif(X: pd.DataFrame) -> pd.Series:
    """VIF_j is the j-th diagonal element of the inverse correlation matrix."""
    inv = np.linalg.inv(np.corrcoef(X.to_numpy(), rowvar=False))
    return pd.Series(np.diag(inv), index=X.columns, name="vif")


def drop_correlated(woe: pd.DataFrame, iv: pd.Series) -> tuple[list[str], list[dict]]:
    keep = sorted(woe.columns, key=lambda v: -iv[v])
    corr = woe.corr().abs()
    dropped = []
    for v in list(keep):
        if v not in keep:
            continue
        for w in list(keep):
            if w != v and w in keep and iv[w] < iv[v] and corr.loc[v, w] > CORR_MAX:
                keep.remove(w)
                dropped.append({"variable": w, "reason": f"|r| = {corr.loc[v, w]:.2f} with {v} (higher IV)"})
    return keep, dropped


def fit_logit(X: pd.DataFrame, y: np.ndarray):
    return sm.Logit(y, sm.add_constant(X, has_constant="add")).fit(disp=False, maxiter=100)


# ---------------------------------------------------------------- main
def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    with open(ARTIFACTS / "binning_process.pkl", "rb") as f:
        process = pickle.load(f)

    summary = process.summary().set_index("name")
    iv = summary["iv"].astype(float)
    candidates = [v for v in summary.index[summary["selected"]] if v not in EXCLUDED]
    print(f"Candidates after IV and design exclusions ({len(candidates)}): {candidates}")

    df = load()
    woe = pd.DataFrame(index=df.index)
    for v in candidates:
        woe[v] = process.get_binned_variable(v).transform(df[v].to_numpy(), metric="woe")
    y = df[TARGET].to_numpy()
    train = (df["sample"] == "train").to_numpy()

    # 1. correlation
    selected, log = drop_correlated(woe.loc[train, candidates], iv)
    woe.loc[train, candidates].corr().round(3).to_csv(TABLES / "scorecard_woe_correlation.csv")

    # 2. univariate signs, then iterative multivariate fit
    uni_sign = {v: np.sign(fit_logit(woe.loc[train, [v]], y[train]).params[v]) for v in selected}
    while True:
        model = fit_logit(woe.loc[train, selected], y[train])
        coefs = model.params.drop("const")
        flipped = [v for v in selected if np.sign(coefs[v]) != uni_sign[v]]
        weak = [v for v in selected if model.pvalues[v] > P_MAX]
        bad = flipped or weak
        if not bad:
            break
        worst = min(bad, key=lambda v: iv[v])
        log.append({"variable": worst,
                    "reason": "sign differs from univariate fit" if worst in flipped else f"p = {model.pvalues[worst]:.3f}"})
        selected.remove(worst)

    removed = pd.DataFrame(
        [{"variable": k, "reason": r} for k, r in EXCLUDED.items()] + log
    )
    removed.to_csv(TABLES / "scorecard_removed_variables.csv", index=False)

    # 3. final model tables
    vifs = vif(woe.loc[train, selected])
    coef_table = pd.DataFrame({
        "iv": iv[selected],
        "coef": model.params[selected],
        "std_err": model.bse[selected],
        "p_value": model.pvalues[selected],
        "vif": vifs,
    }).sort_values("iv", ascending=False)
    coef_table.to_csv(TABLES / "scorecard_coefficients.csv")

    # 4. points: score = offset + factor * ln(good/bad odds)
    factor = PDO / np.log(2)
    offset = BASE_SCORE - factor * np.log(BASE_ODDS)
    alpha, n = model.params["const"], len(selected)
    rows = []
    for v in selected:
        table = process.get_binned_variable(v).binning_table.build()
        table = table[table.index != "Totals"]
        for _, r in table.iterrows():
            if r["Count"] == 0:
                continue
            woe_val = float(r["WoE"])
            points = offset / n - factor * (model.params[v] * woe_val + alpha / n)
            rows.append({"variable": v, "bin": str(r["Bin"]), "count": int(r["Count"]),
                         "event_rate": float(r["Event rate"]), "woe": woe_val,
                         "points": round(points)})
    pd.DataFrame(rows).to_csv(TABLES / "scorecard_points.csv", index=False)

    # 5. quick performance check (full validation comes in the validation module)
    pd_hat = model.predict(sm.add_constant(woe[selected], has_constant="add"))
    perf = []
    for s in ["train", "oos", "oot"]:
        m = (df["sample"] == s).to_numpy()
        perf.append({"sample": s, "n": int(m.sum()),
                     "auc": roc_auc_score(y[m], pd_hat[m]),
                     "gini": 2 * roc_auc_score(y[m], pd_hat[m]) - 1,
                     "ks": ks_stat(y[m], np.asarray(pd_hat[m])),
                     "actual_dr_pct": y[m].mean() * 100,
                     "mean_pd_pct": float(np.mean(pd_hat[m])) * 100})
    perf = pd.DataFrame(perf)
    perf.to_csv(TABLES / "scorecard_performance.csv", index=False)

    with open(ARTIFACTS / "scorecard.pkl", "wb") as f:
        pickle.dump({"variables": selected, "params": model.params,
                     "factor": factor, "offset": offset}, f)

    print("\nRemoved during modeling:")
    print(pd.DataFrame(log).to_string(index=False) if log else "  none")
    print(f"\nFinal model ({len(selected)} variables):")
    print(coef_table.round(4).to_string())
    print("\nPerformance:")
    print(perf.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
