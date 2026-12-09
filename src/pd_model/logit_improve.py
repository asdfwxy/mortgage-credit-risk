"""Step 7: how far can the interpretable logit scorecard be improved?

Every version is developed on 80% of training-period loans and selected on the other
20% (all snapshots of a loan kept together). Logit coefficients are then refit on the
full training sample with the same binning and scored on 2017-2018 and 2019-2025,
which are never used for any choice.

| Version | Change                                                                  |
| ------- | ----------------------------------------------------------------------- |
| L0      | champion setup: 11 variables, monotone WoE bins                         |
| L1      | L0 + L1 / L2 regularization (strength chosen on the hold-out)           |
| L2      | finer bins, and loan age may rise then fall (seasoning peak)            |
| L3      | L2 + second-lien flag (CLTV above LTV) and original loan amount         |
| L4      | L3, segmented: separate scorecards for current and 30-60 days late loans |

Writes:
  reports/tables/logit_improvement.csv
  reports/tables/logit_improvement_coefficients.csv

Run from the repo root after scorecard.py:  python -m src.pd_model.logit_improve
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from optbinning import BinningProcess
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from src.pd_model.data import CATEGORICAL, TARGET, load
from src.pd_model.scorecard import ks_stat

ARTIFACTS = Path("artifacts")
TABLES = Path("reports/tables")
P_MAX = 0.05
SPARSE = ["months_delinquent_at_snapshot", "max_months_delinquent_12m", "ever_modified"]
EXTRA = ["has_second_lien", "orig_upb"]
CAT = CATEGORICAL + ["has_second_lien"]
REG_GRID = [("l2", 0.001), ("l2", 0.01), ("l2", 0.1), ("l1", 0.001), ("l1", 0.01), ("l1", 0.1)]


# ---------------------------------------------------------------- building blocks
def fit_binning(X: pd.DataFrame, y: np.ndarray, variables: list[str], improved: bool) -> BinningProcess:
    numeric = [v for v in variables if v not in CAT]
    params = {v: {"monotonic_trend": "auto_asc_desc"} for v in numeric}
    if improved:
        for v in numeric:
            params[v].update({"min_prebin_size": 0.01, "max_n_prebins": 50})
        if "loan_age" in params:
            params["loan_age"]["monotonic_trend"] = "peak"   # default risk peaks a few years in
    for v in SPARSE:
        if v in params:
            params[v] = {"monotonic_trend": "ascending", "min_prebin_size": 0.001}
    process = BinningProcess(variable_names=variables,
                             categorical_variables=[v for v in variables if v in CAT],
                             binning_fit_params=params)
    return process.fit(X[variables], y)


def to_woe(process: BinningProcess, X: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {v: process.get_binned_variable(v).transform(X[v].to_numpy(), metric="woe") for v in variables},
        index=X.index,
    ).astype("float64")


def logit(W: pd.DataFrame, y: np.ndarray):
    return sm.Logit(y, sm.add_constant(W, has_constant="add")).fit(disp=False, maxiter=200)


def fit_pruned(W: pd.DataFrame, y: np.ndarray) -> tuple[object, list[str]]:
    """Same rule as the champion: drop sign flips against the univariate fit, then p > 0.05."""
    keep = [v for v in W.columns if W[v].std() > 0]
    sign = {v: np.sign(logit(W[[v]], y).params[v]) for v in keep}
    while True:
        model = logit(W[keep], y)
        flipped = [v for v in keep if np.sign(model.params[v]) != sign[v]]
        weak = [v for v in keep if model.pvalues[v] > P_MAX]
        if not (flipped or weak):
            return model, keep
        keep.remove((flipped or weak)[0])


def predict(model, W: pd.DataFrame, keep: list[str]) -> np.ndarray:
    return np.asarray(model.predict(sm.add_constant(W[keep], has_constant="add")))


def metrics(version: str, sample: str, y: np.ndarray, p: np.ndarray) -> dict:
    auc = roc_auc_score(y, p)
    return {"version": version, "sample": sample, "gini": 2 * auc - 1, "ks": ks_stat(y, p),
            "log_loss": log_loss(y, np.clip(p, 1e-7, 1 - 1e-7)),
            "pd_to_actual": float(p.mean() / y.mean())}


# ---------------------------------------------------------------- one version, end to end
def run_version(name, df, y, fit_m, hold_m, train_m, variables, improved, segments=None):
    """Bin on the fit part, select on the hold-out, refit coefficients on all training data."""
    segments = segments or {"all": np.ones(len(df), dtype=bool)}
    p_hold = np.zeros(len(df))
    p_final = np.zeros(len(df))
    coef_rows = []
    for seg, seg_m in segments.items():
        seg_vars = [v for v in variables if not (seg == "current" and v == "months_delinquent_at_snapshot")]
        process = fit_binning(df[fit_m & seg_m], y[fit_m & seg_m], seg_vars, improved)
        W = to_woe(process, df[seg_m], seg_vars)
        local = lambda m: m[seg_m]                         # mask restricted to this segment
        model_fit, keep = fit_pruned(W[local(fit_m)], y[fit_m & seg_m])
        p_hold[seg_m] = predict(model_fit, W, keep)
        model_all = logit(W.loc[local(train_m), keep], y[train_m & seg_m])
        p_final[seg_m] = predict(model_all, W, keep)
        coef_rows += [{"version": name, "segment": seg, "variable": v,
                       "coef": model_all.params[v], "p_value": model_all.pvalues[v]} for v in keep]
        print(f"  {name} [{seg}]: {len(keep)} variables kept")
    return p_hold, p_final, coef_rows


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    df = load()
    df["has_second_lien"] = np.where(df.orig_cltv > df.orig_ltv, "Y", "N")
    y = df[TARGET].to_numpy()
    sample = df["sample"].to_numpy()
    with open(ARTIFACTS / "scorecard.pkl", "rb") as f:
        base_vars = pickle.load(f)["variables"]

    train_m = sample == "train"
    bucket = pd.util.hash_pandas_object(df["loan_id"], index=False).to_numpy() % 5
    fit_m, hold_m = train_m & (bucket != 0), train_m & (bucket == 0)
    masks = {"holdout": hold_m, "oos": sample == "oos", "oot": sample == "oot"}

    rows, coefs = [], []

    def record(name, p_hold, p_final):
        rows.append(metrics(name, "holdout", y[hold_m], p_hold[hold_m]))
        for s in ("oos", "oot"):
            rows.append(metrics(name, s, y[masks[s]], p_final[masks[s]]))

    # L0: champion setup re-developed on the fit part
    print("L0 champion setup")
    p_hold, p_final, c = run_version("L0 champion setup", df, y, fit_m, hold_m, train_m, base_vars, False)
    record("L0 champion setup", p_hold, p_final)
    coefs += c

    # L1: regularization on L0's bins and variables
    print("L1 regularization")
    process = fit_binning(df[fit_m], y[fit_m], base_vars, False)
    W = to_woe(process, df, base_vars)
    best = None
    for penalty, C in REG_GRID:
        # scikit-learn 1.8+: the penalty type is set through l1_ratio (0 = L2, 1 = L1)
        clf = LogisticRegression(C=C, l1_ratio=1.0 if penalty == "l1" else 0.0,
                                 solver="saga", max_iter=300, tol=1e-4)
        clf.fit(W[fit_m], y[fit_m])
        loss = log_loss(y[hold_m], clf.predict_proba(W[hold_m])[:, 1])
        print(f"  {penalty} C={C}: hold-out log loss {loss:.5f}")
        if best is None or loss < best[0]:
            best = (loss, penalty, C, clf)
    _, penalty, C, clf = best
    p_hold = clf.predict_proba(W)[:, 1]
    clf_all = LogisticRegression(C=C, l1_ratio=1.0 if penalty == "l1" else 0.0,
                                 solver="saga", max_iter=300, tol=1e-4).fit(W[train_m], y[train_m])
    record(f"L1 regularized ({penalty}, C={C})", p_hold, clf_all.predict_proba(W)[:, 1])

    # L2: finer bins, seasoning peak allowed for loan age
    print("L2 improved binning")
    p_hold, p_final, c = run_version("L2 improved binning", df, y, fit_m, hold_m, train_m, base_vars, True)
    record("L2 improved binning", p_hold, p_final)
    coefs += c

    # L3: + second lien flag and loan amount
    print("L3 extra variables")
    l3_vars = base_vars + EXTRA
    p_hold, p_final, c = run_version("L3 + second lien, loan amount", df, y, fit_m, hold_m, train_m, l3_vars, True)
    record("L3 + second lien, loan amount", p_hold, p_final)
    coefs += c

    # L4: separate scorecards for current and 30-60 days late loans
    print("L4 segmented")
    late = df.months_delinquent_at_snapshot.to_numpy() > 0
    p_hold, p_final, c = run_version("L4 segmented (current / late)", df, y, fit_m, hold_m, train_m, l3_vars, True,
                                     segments={"current": ~late, "late": late})
    record("L4 segmented (current / late)", p_hold, p_final)
    coefs += c

    table = pd.DataFrame(rows)
    base = table[table.version == "L0 champion setup"].set_index("sample")["gini"]
    table["gini_vs_L0"] = table.gini - table["sample"].map(base)
    table.to_csv(TABLES / "logit_improvement.csv", index=False)
    pd.DataFrame(coefs).to_csv(TABLES / "logit_improvement_coefficients.csv", index=False)

    hold = table[table["sample"] == "holdout"].set_index("version")
    print("\nGini by version and sample:")
    print(table.pivot(index="version", columns="sample", values="gini").round(4).to_string())
    print("\nLog loss and predicted / actual:")
    print(table.pivot(index="version", columns="sample", values=["log_loss", "pd_to_actual"]).round(4).to_string())
    print(f"\nChosen on hold-out log loss: {hold['log_loss'].idxmin()}")
    print("For reference, XGBoost V3 out-of-time Gini: 0.7383")


if __name__ == "__main__":
    main()
