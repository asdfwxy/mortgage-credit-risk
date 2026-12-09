"""Step 5: give the random forest a fair chance as a champion candidate.

The first comparison fit the random forest without tuning, monotone constraints or
probability calibration. This step adds all three, using only training-period data:

1. Hold out 20% of 2006-2016 loans (all snapshots of a loan together).
2. Tune a small grid (depth, leaf size) by AUC on that hold-out.
3. Fit with monotone constraints on the variables whose direction is known.
4. Calibrate probabilities with isotonic regression fitted on the hold-out.
5. Check monotonicity empirically: average prediction as each variable moves
   across its range, counting steps in the wrong direction.
6. Compare with the champion scorecard and XGBoost on all samples.

Writes:
  reports/tables/rf_fair_comparison.csv
  reports/tables/rf_fair_tuning.csv
  reports/tables/rf_monotonicity_check.csv
  artifacts/rf_calibrated.pkl

Run from the repo root after model_comparison.py:  python -m src.pd_model.rf_fair
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss, roc_auc_score

from src.pd_model.challenger import MONOTONE, to_matrix
from src.pd_model.data import TARGET, load
from src.pd_model.model_comparison import woe_matrix
from src.pd_model.scorecard import ks_stat

ARTIFACTS = Path("artifacts")
TABLES = Path("reports/tables")
SEED = 42
FIT_ROWS = 500_000
GRID = [
    {"max_depth": 10, "min_samples_leaf": 100},
    {"max_depth": 10, "min_samples_leaf": 500},
    {"max_depth": 14, "min_samples_leaf": 100},
    {"max_depth": 14, "min_samples_leaf": 500},
]
CHECK_ROWS = 5_000
CHECK_POINTS = 20


def make_rf(constrained: bool, variables: list[str], **params) -> RandomForestClassifier:
    cst = [MONOTONE.get(v, 0) for v in variables] if constrained else None
    return RandomForestClassifier(n_estimators=200, max_features="sqrt", monotonic_cst=cst,
                                  n_jobs=-1, random_state=SEED, **params)


def evaluate(name: str, p: np.ndarray, y: np.ndarray, sample: np.ndarray) -> list[dict]:
    rows = []
    for s in ["train", "oos", "oot"]:
        m = sample == s
        auc = roc_auc_score(y[m], p[m])
        rows.append({
            "model": name, "sample": s, "gini": 2 * auc - 1, "ks": ks_stat(y[m], p[m]),
            "log_loss": log_loss(y[m], np.clip(p[m], 1e-6, 1 - 1e-6)),
            "mean_pd_pct": float(p[m].mean()) * 100, "actual_dr_pct": float(y[m].mean()) * 100,
            "pd_to_actual": float(p[m].mean() / y[m].mean()),
        })
    return rows


def monotonicity_violations(model, X_check: pd.DataFrame, variables: list[str]) -> list[dict]:
    """Average prediction as one variable sweeps its 1st-99th percentile range."""
    rows = []
    for v in variables:
        if v not in MONOTONE:
            continue
        grid = np.unique(np.nanquantile(X_check[v], np.linspace(0.01, 0.99, CHECK_POINTS)))
        means = []
        for g in grid:
            Xg = X_check.copy()
            Xg[v] = g
            means.append(model.predict_proba(Xg)[:, 1].mean())
        steps = np.diff(means) * MONOTONE[v]          # should be >= 0 in the expected direction
        rows.append({"variable": v, "expected": "rising" if MONOTONE[v] > 0 else "falling",
                     "grid_points": len(grid), "wrong_direction_steps": int((steps < -1e-9).sum())})
    return rows


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    df = load()
    y = df[TARGET].to_numpy()
    sample = df["sample"].to_numpy()

    woe, sc = woe_matrix(df)
    variables = sc["variables"]
    # Monotone trees in scikit-learn do not accept missing values; -1 sits below every real value.
    X = to_matrix(df, variables).fillna(-1)

    is_train = sample == "train"
    bucket = pd.util.hash_pandas_object(df["loan_id"], index=False).to_numpy() % 5
    fit_idx = np.flatnonzero(is_train & (bucket != 0))
    hold_idx = np.flatnonzero(is_train & (bucket == 0))
    rng = np.random.default_rng(SEED)
    sub_idx = rng.choice(fit_idx, size=min(FIT_ROWS, len(fit_idx)), replace=False)

    # 1. Tune the constrained forest on the hold-out
    tuning = []
    best, best_auc = None, -1.0
    for params in GRID:
        rf = make_rf(True, variables, **params).fit(X.iloc[sub_idx], y[sub_idx])
        auc = roc_auc_score(y[hold_idx], rf.predict_proba(X.iloc[hold_idx])[:, 1])
        tuning.append({**params, "holdout_auc": auc})
        print(f"tuning {params}: hold-out AUC {auc:.4f}")
        if auc > best_auc:
            best, best_auc, best_params = rf, auc, params
    pd.DataFrame(tuning).to_csv(TABLES / "rf_fair_tuning.csv", index=False)

    # 2. Unconstrained forest with the same settings, for the effect of the constraints
    rf_free = make_rf(False, variables, **best_params).fit(X.iloc[sub_idx], y[sub_idx])
    print("unconstrained forest fit")

    # 3. Isotonic calibration on hold-out predictions
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(best.predict_proba(X.iloc[hold_idx])[:, 1], y[hold_idx])

    p_free = rf_free.predict_proba(X)[:, 1]
    p_cons = best.predict_proba(X)[:, 1]
    p_cal = iso.predict(p_cons)
    linear = sc["params"]["const"] + woe[variables].to_numpy() @ sc["params"][variables].to_numpy()
    p_champ = 1 / (1 + np.exp(-linear))
    booster = xgb.XGBClassifier()
    booster.load_model(ARTIFACTS / "challenger_xgb.json")
    p_xgb = booster.predict_proba(to_matrix(df, variables))[:, 1]
    print("all models scored")

    results = (evaluate("Logit scorecard (champion)", p_champ, y, sample)
               + evaluate("XGBoost", p_xgb, y, sample)
               + evaluate("RF unconstrained", p_free, y, sample)
               + evaluate("RF monotone", p_cons, y, sample)
               + evaluate("RF monotone + isotonic calibration", p_cal, y, sample))
    table = pd.DataFrame(results)
    champ = table[table.model.str.contains("champion")].set_index("sample")["gini"]
    table["gini_vs_champion"] = table.gini - table["sample"].map(champ)
    table.to_csv(TABLES / "rf_fair_comparison.csv", index=False)

    # 4. Monotonicity check on a training subsample
    check_idx = rng.choice(np.flatnonzero(is_train), size=CHECK_ROWS, replace=False)
    X_check = X.iloc[check_idx]
    mono = pd.DataFrame(
        [{"model": "RF unconstrained", **r} for r in monotonicity_violations(rf_free, X_check, variables)]
        + [{"model": "RF monotone", **r} for r in monotonicity_violations(best, X_check, variables)]
    )
    mono.to_csv(TABLES / "rf_monotonicity_check.csv", index=False)

    with open(ARTIFACTS / "rf_calibrated.pkl", "wb") as f:
        pickle.dump({"forest": best, "calibrator": iso, "variables": variables, "params": best_params}, f)

    print(f"\nChosen settings: {best_params} (hold-out AUC {best_auc:.4f})")
    print("\nOut-of-time sample (2019-2025):")
    print(table[table["sample"] == "oot"].drop(columns="sample").round(4).to_string(index=False))
    print("\nAll samples, Gini and predicted / actual default rate:")
    print(table.pivot(index="model", columns="sample", values=["gini", "pd_to_actual"]).round(3).to_string())
    print("\nMonotonicity check (wrong-direction steps out of grid points):")
    print(mono.pivot(index="variable", columns="model", values="wrong_direction_steps").to_string())


if __name__ == "__main__":
    main()
