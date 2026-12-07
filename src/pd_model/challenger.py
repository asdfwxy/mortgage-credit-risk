"""Step 3: XGBoost challenger, compared with the logit scorecard (the champion).

- Same 11 variables as the champion, raw values instead of WoE.
- Monotone constraints where the direction is known, so the trees cannot learn
  counter-intuitive steps (for example a higher FICO score being riskier).
- Tuning and early stopping use a 20% hold-out of training-period loans (all of a
  loan's snapshots kept together). The 2017-2018 and 2019-2025 samples are never used
  for any choice, so both comparisons are on unseen data.
- SHAP values from XGBoost's own TreeSHAP (pred_contribs), compared with the champion's IV ranking.

Writes:
  reports/tables/champion_vs_challenger.csv
  reports/tables/challenger_shap_importance.csv
  reports/tables/challenger_best_params.csv
  reports/figures/challenger_shap_importance.png
  artifacts/challenger_xgb.json

Run from the repo root after the scorecard step:  python -m src.pd_model.challenger
"""
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import optuna
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from src.pd_model.data import CATEGORICAL, TARGET, load
from src.pd_model.scorecard import ks_stat

ARTIFACTS = Path("artifacts")
TABLES = Path("reports/tables")
FIG = Path("reports/figures")
SEED = 42
N_TRIALS = 20
TUNE_ROWS = 500_000
SHAP_ROWS = 50_000

# +1: default risk must not fall as the value rises; -1: must not rise.
MONOTONE = {
    "fico": -1,
    "est_current_ltv": 1,
    "orig_dti": 1,
    "sato": 1,
    "months_delinquent_at_snapshot": 1,
    "max_months_delinquent_12m": 1,
    "num_borrowers": -1,
}

BLUE, INK, INK_2, GRID = "#257de0", "#191919", "#666666", "#e6e6e6"


def champion_pd(df: pd.DataFrame) -> tuple[np.ndarray, pd.Series]:
    with open(ARTIFACTS / "binning_process.pkl", "rb") as f:
        process = pickle.load(f)
    with open(ARTIFACTS / "scorecard.pkl", "rb") as f:
        sc = pickle.load(f)
    variables, params = sc["variables"], sc["params"]
    woe = np.column_stack([
        process.get_binned_variable(v).transform(df[v].to_numpy(), metric="woe") for v in variables
    ])
    linear = params["const"] + woe @ params[variables].to_numpy()
    iv = process.summary().set_index("name")["iv"].astype(float)[variables]
    return 1 / (1 + np.exp(-linear)), iv


def to_matrix(df: pd.DataFrame, variables: list[str]) -> pd.DataFrame:
    """Numeric matrix for XGBoost; categories become integer codes, fixed on the full data."""
    X = df[variables].copy()
    for c in variables:
        if c in CATEGORICAL:
            X[c] = X[c].astype("category").cat.codes
        X[c] = X[c].astype("float32")
    return X


def metrics(y: np.ndarray, p: np.ndarray) -> dict:
    auc = roc_auc_score(y, p)
    return {"auc": auc, "gini": 2 * auc - 1, "ks": ks_stat(y, p), "mean_pd_pct": float(np.mean(p)) * 100}


def main() -> None:
    for d in (TABLES, FIG):
        d.mkdir(parents=True, exist_ok=True)

    df = load()
    y = df[TARGET].to_numpy()
    pd_champ, iv = champion_pd(df)
    variables = list(iv.index)
    X = to_matrix(df, variables)
    mono = {v: MONOTONE[v] for v in variables if v in MONOTONE}

    sample = df["sample"].to_numpy()
    train_idx = np.flatnonzero(sample == "train")
    loan_bucket = pd.util.hash_pandas_object(df["loan_id"], index=False).to_numpy() % 5
    is_train = sample == "train"
    fit_idx = np.flatnonzero(is_train & (loan_bucket != 0))
    valid_idx = np.flatnonzero(is_train & (loan_bucket == 0))
    rng = np.random.default_rng(SEED)
    tune_idx = rng.choice(fit_idx, size=min(TUNE_ROWS, len(fit_idx)), replace=False)

    def objective(trial: optuna.Trial) -> float:
        model = xgb.XGBClassifier(
            n_estimators=3000,
            learning_rate=trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            max_depth=trial.suggest_int("max_depth", 3, 7),
            min_child_weight=trial.suggest_float("min_child_weight", 1, 200, log=True),
            subsample=trial.suggest_float("subsample", 0.6, 1.0),
            colsample_bytree=trial.suggest_float("colsample_bytree", 0.6, 1.0),
            reg_lambda=trial.suggest_float("reg_lambda", 1e-3, 10, log=True),
            tree_method="hist",
            eval_metric="auc",
            early_stopping_rounds=50,
            monotone_constraints=mono,
            random_state=SEED,
            n_jobs=-1,
        )
        model.fit(X.iloc[tune_idx], y[tune_idx], eval_set=[(X.iloc[valid_idx], y[valid_idx])], verbose=False)
        trial.set_user_attr("n_trees", model.best_iteration + 1)
        return model.best_score

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)
    best = study.best_trial
    pd.Series({**best.params, "n_trees": best.user_attrs["n_trees"], "holdout_auc": best.value}) \
        .to_csv(TABLES / "challenger_best_params.csv", header=["value"])

    # Refit on the full training sample with the tuned settings.
    final = xgb.XGBClassifier(
        n_estimators=best.user_attrs["n_trees"], **best.params,
        tree_method="hist", monotone_constraints=mono, random_state=SEED, n_jobs=-1,
    )
    final.fit(X.iloc[train_idx], y[train_idx], verbose=False)
    final.save_model(ARTIFACTS / "challenger_xgb.json")
    pd_chall = final.predict_proba(X)[:, 1]

    # Comparison by sample.
    rows = []
    for s in ["train", "oos", "oot"]:
        m = sample == s
        champ, chall = metrics(y[m], pd_champ[m]), metrics(y[m], pd_chall[m])
        rows.append({
            "sample": s, "n": int(m.sum()), "actual_dr_pct": y[m].mean() * 100,
            "champion_auc": champ["auc"], "challenger_auc": chall["auc"],
            "champion_gini": champ["gini"], "challenger_gini": chall["gini"],
            "champion_ks": champ["ks"], "challenger_ks": chall["ks"],
            "champion_mean_pd_pct": champ["mean_pd_pct"], "challenger_mean_pd_pct": chall["mean_pd_pct"],
        })
    comparison = pd.DataFrame(rows)
    comparison["gini_gain"] = comparison.challenger_gini - comparison.champion_gini
    comparison.to_csv(TABLES / "champion_vs_challenger.csv", index=False)

    # SHAP importance from XGBoost's TreeSHAP on a training subsample.
    shap_idx = rng.choice(train_idx, size=min(SHAP_ROWS, len(train_idx)), replace=False)
    contribs = final.get_booster().predict(xgb.DMatrix(X.iloc[shap_idx]), pred_contribs=True)[:, :-1]
    importance = pd.DataFrame({
        "mean_abs_shap": np.abs(contribs).mean(axis=0),
        "champion_iv": iv.to_numpy(),
    }, index=variables).sort_values("mean_abs_shap", ascending=False)
    importance["shap_rank"] = range(1, len(importance) + 1)
    importance["iv_rank"] = importance.champion_iv.rank(ascending=False).astype(int)
    importance.to_csv(TABLES / "challenger_shap_importance.csv")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    imp = importance.iloc[::-1]
    ax.barh(imp.index, imp.mean_abs_shap, color=BLUE, height=0.65)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.tick_params(colors=INK_2, length=0, labelsize=9)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Mean |SHAP| (log-odds)", color=INK_2, fontsize=9)
    ax.set_title("Delinquency, FICO and current LTV drive both models", loc="left", fontsize=12, color=INK, pad=12)
    fig.text(0.01, 0.01, "XGBoost challenger, 50,000 training snapshots.", fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "challenger_shap_importance.png", dpi=200)
    plt.close(fig)

    print("\nBest parameters:", {k: round(v, 4) if isinstance(v, float) else v for k, v in best.params.items()},
          "| trees:", best.user_attrs["n_trees"])
    print("\nChampion (logit scorecard) vs challenger (XGBoost):")
    print(comparison.round(4).to_string(index=False))
    print("\nSHAP importance vs champion IV:")
    print(importance.round(4).to_string())


if __name__ == "__main__":
    main()
