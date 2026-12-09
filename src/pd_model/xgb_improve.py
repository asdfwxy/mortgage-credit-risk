"""Step 6: can XGBoost be improved, and where would the gain come from?

Three versions, all tuned and selected on a hold-out of training-period loans only.
The 2017-2018 and 2019-2025 samples are scored at the end and never used for any choice.

| Version | Variables                                   | Tuning                                |
| ------- | ------------------------------------------- | ------------------------------------- |
| V1      | champion's 11                               | challenger.py (20 trials, 500k rows)  |
| V2      | champion's 11                               | 40 trials, 800k rows, wider space     |
| V3      | 11 + 9 dropped for logit-specific reasons   | same as V2                            |

V1 -> V2 isolates the effect of tuning; V2 -> V3 the effect of the extra variables.
Macro variables, the origination rate and the property state stay excluded: they
mostly identify the year or region, which would not generalize out of time.

Writes:
  reports/tables/xgb_improvement.csv          metrics by version and sample
  reports/tables/xgb_improvement_params.csv   tuned settings per version
  reports/tables/xgb_v3_shap_importance.csv   which variables the extended model uses
  artifacts/xgb_v2.json, artifacts/xgb_v3.json

Run from the repo root after challenger.py:  python -m src.pd_model.xgb_improve
"""
import pickle
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss, roc_auc_score

from src.pd_model.challenger import MONOTONE, to_matrix
from src.pd_model.data import TARGET, load
from src.pd_model.scorecard import ks_stat

ARTIFACTS = Path("artifacts")
TABLES = Path("reports/tables")
SEED = 42
N_TRIALS = 40
TUNE_ROWS = 800_000
SHAP_ROWS = 50_000

# Dropped from the logit for reasons that do not apply to trees.
EXTRA = [
    "mi_pct",                     # sign flip from collinearity with LTV
    "orig_ltv", "orig_cltv",      # superseded by current LTV in the logit
    "orig_upb", "property_type", "occupancy_status",
    "first_time_homebuyer_flag", "ever_modified",   # IV below 0.02 on their own
    "dti_status",                 # duplicated the HARP flag in WoE bins
]
EXTRA_MONOTONE = {"orig_ltv": 1, "orig_cltv": 1, "ever_modified": 1}


def evaluate(name: str, p: np.ndarray, y: np.ndarray, sample: np.ndarray, groups: dict) -> list[dict]:
    rows = []
    for s, m in groups.items():
        auc = roc_auc_score(y[m], p[m])
        rows.append({
            "version": name, "sample": s, "auc": auc, "gini": 2 * auc - 1, "ks": ks_stat(y[m], p[m]),
            "log_loss": log_loss(y[m], np.clip(p[m], 1e-6, 1 - 1e-6)),
            "mean_pd_pct": float(p[m].mean()) * 100, "actual_dr_pct": float(y[m].mean()) * 100,
            "pd_to_actual": float(p[m].mean() / y[m].mean()),
        })
    return rows


def tune_and_fit(name, X, y, tune_idx, hold_idx, train_idx, mono):
    def objective(trial: optuna.Trial) -> float:
        model = xgb.XGBClassifier(
            n_estimators=3000,
            learning_rate=trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 10),
            min_child_weight=trial.suggest_float("min_child_weight", 1, 500, log=True),
            gamma=trial.suggest_float("gamma", 1e-3, 5, log=True),
            subsample=trial.suggest_float("subsample", 0.5, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.5, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 50, log=True),
            reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            tree_method="hist", eval_metric="logloss", early_stopping_rounds=75,
            monotone_constraints=mono, random_state=SEED, n_jobs=-1,
        )
        model.fit(X.iloc[tune_idx], y[tune_idx], eval_set=[(X.iloc[hold_idx], y[hold_idx])], verbose=False)
        trial.set_user_attr("n_trees", model.best_iteration + 1)
        return model.best_score          # hold-out log loss

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)
    best = study.best_trial
    print(f"{name}: hold-out log loss {best.value:.5f}, {best.user_attrs['n_trees']} trees")

    final = xgb.XGBClassifier(
        n_estimators=best.user_attrs["n_trees"], **best.params,
        tree_method="hist", monotone_constraints=mono, random_state=SEED, n_jobs=-1,
    )
    final.fit(X.iloc[train_idx], y[train_idx], verbose=False)
    params = {"version": name, **best.params, "n_trees": best.user_attrs["n_trees"],
              "holdout_log_loss": best.value}
    return final, params


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    df = load()
    y = df[TARGET].to_numpy()
    sample = df["sample"].to_numpy()
    with open(ARTIFACTS / "scorecard.pkl", "rb") as f:
        base_vars = pickle.load(f)["variables"]
    all_vars = base_vars + [v for v in EXTRA if v not in base_vars]

    is_train = sample == "train"
    bucket = pd.util.hash_pandas_object(df["loan_id"], index=False).to_numpy() % 5
    fit_idx = np.flatnonzero(is_train & (bucket != 0))
    hold_idx = np.flatnonzero(is_train & (bucket == 0))
    train_idx = np.flatnonzero(is_train)
    rng = np.random.default_rng(SEED)
    tune_idx = rng.choice(fit_idx, size=min(TUNE_ROWS, len(fit_idx)), replace=False)

    groups = {"train": is_train, "oos": sample == "oos", "oot": sample == "oot"}

    X_base = to_matrix(df, base_vars)
    X_all = to_matrix(df, all_vars)
    mono_base = {v: MONOTONE[v] for v in base_vars if v in MONOTONE}
    mono_all = {**mono_base, **{v: c for v, c in EXTRA_MONOTONE.items() if v in all_vars}}

    results, params = [], []

    v1 = xgb.XGBClassifier()
    v1.load_model(ARTIFACTS / "challenger_xgb.json")
    results += evaluate("V1 baseline", v1.predict_proba(X_base)[:, 1], y, sample, groups)

    v2, p2 = tune_and_fit("V2 stronger tuning", X_base, y, tune_idx, hold_idx, train_idx, mono_base)
    v2.save_model(ARTIFACTS / "xgb_v2.json")
    results += evaluate("V2 stronger tuning", v2.predict_proba(X_base)[:, 1], y, sample, groups)
    params.append(p2)

    v3, p3 = tune_and_fit("V3 + extra variables", X_all, y, tune_idx, hold_idx, train_idx, mono_all)
    v3.save_model(ARTIFACTS / "xgb_v3.json")
    results += evaluate("V3 + extra variables", v3.predict_proba(X_all)[:, 1], y, sample, groups)
    params.append(p3)

    table = pd.DataFrame(results)
    v1_gini = table[table.version == "V1 baseline"].set_index("sample")["gini"]
    table["gini_vs_v1"] = table.gini - table["sample"].map(v1_gini)
    table.to_csv(TABLES / "xgb_improvement.csv", index=False)
    pd.DataFrame(params).to_csv(TABLES / "xgb_improvement_params.csv", index=False)

    # Which variables does the extended model use?
    shap_idx = rng.choice(train_idx, size=min(SHAP_ROWS, len(train_idx)), replace=False)
    contribs = v3.get_booster().predict(xgb.DMatrix(X_all.iloc[shap_idx]), pred_contribs=True)[:, :-1]
    shap = pd.Series(np.abs(contribs).mean(axis=0), index=all_vars, name="mean_abs_shap") \
        .sort_values(ascending=False).to_frame()
    shap["added_in_v3"] = shap.index.isin(EXTRA)
    shap.to_csv(TABLES / "xgb_v3_shap_importance.csv")

    # Selection uses the tuning hold-out only (final models are refit on all training
    # data, so their training-sample metrics are in-sample and not used for choosing).
    chosen = min(params, key=lambda p: p["holdout_log_loss"])["version"]

    print("\nTuned settings:")
    print(pd.DataFrame(params).round(4).to_string(index=False))
    print("\nGini by version and sample:")
    print(table.pivot(index="version", columns="sample", values="gini").round(4).to_string())
    print("\nLog loss and predicted / actual by version and sample:")
    print(table.pivot(index="version", columns="sample", values=["log_loss", "pd_to_actual"]).round(4).to_string())
    print("\nV3 SHAP importance (extra variables marked):")
    print(shap.round(4).to_string())
    print(f"\nChosen on tuning hold-out log loss (V2 vs V3): {chosen}")


if __name__ == "__main__":
    main()
