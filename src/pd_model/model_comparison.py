"""Step 4: compare the champion scorecard with five challenger model families.

All models use the champion's 11 variables, are fit on the 2006-2016 training sample
only, and are scored on the same three samples. The 2017-2018 and 2019-2025 samples
are never used for any modeling choice.

| Model                     | Inputs     | What it tests                                              |
| ------------------------- | ---------- | ---------------------------------------------------------- |
| Logit scorecard (champion)| WoE        | additive, fully interpretable baseline                     |
| Logit + interactions      | WoE        | whether "double trigger" interactions close the gap        |
| Random forest             | raw values | bagged deep trees, no monotone constraints                 |
| Hist. gradient boosting   | raw values | sklearn boosting with monotone constraints                 |
| XGBoost                   | raw values | tuned boosting from challenger.py (loaded, not refit)      |
| Neural network (MLP)      | WoE        | smooth non-linear model, least interpretable               |

Writes:
  reports/tables/model_comparison.csv
  reports/tables/logit_interaction_coefficients.csv
  reports/figures/model_comparison_gini.png

Run from the repo root after challenger.py:  python -m src.pd_model.model_comparison
"""
import pickle
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from src.pd_model.challenger import MONOTONE, to_matrix
from src.pd_model.data import CATEGORICAL, TARGET, load
from src.pd_model.scorecard import ks_stat

ARTIFACTS = Path("artifacts")
TABLES = Path("reports/tables")
FIG = Path("reports/figures")
SEED = 42
SUBSAMPLE = 500_000          # random forest and MLP are fit on a training subsample for speed

# "Double trigger": negative equity becomes dangerous together with weak credit or income.
INTERACTIONS = [
    ("est_current_ltv", "fico"),
    ("est_current_ltv", "num_borrowers"),
    ("est_current_ltv", "orig_dti"),
    ("fico", "months_delinquent_at_snapshot"),
]

BLUE, ORANGE, INK, INK_2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


def woe_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    with open(ARTIFACTS / "binning_process.pkl", "rb") as f:
        process = pickle.load(f)
    with open(ARTIFACTS / "scorecard.pkl", "rb") as f:
        sc = pickle.load(f)
    woe = pd.DataFrame(
        {v: process.get_binned_variable(v).transform(df[v].to_numpy(), metric="woe") for v in sc["variables"]},
        index=df.index,
    ).astype("float64")
    return woe, sc


def evaluate(name: str, p: np.ndarray, y: np.ndarray, sample: np.ndarray, seconds: float) -> list[dict]:
    rows = []
    for s in ["train", "oos", "oot"]:
        m = sample == s
        auc = roc_auc_score(y[m], p[m])
        rows.append({
            "model": name, "sample": s, "auc": auc, "gini": 2 * auc - 1, "ks": ks_stat(y[m], p[m]),
            "brier": brier_score_loss(y[m], p[m]), "mean_pd_pct": float(p[m].mean()) * 100,
            "actual_dr_pct": float(y[m].mean()) * 100, "fit_seconds": round(seconds, 1),
        })
    return rows


def timed(fn):
    start = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - start


def main() -> None:
    for d in (TABLES, FIG):
        d.mkdir(parents=True, exist_ok=True)

    df = load()
    y = df[TARGET].to_numpy()
    sample = df["sample"].to_numpy()
    train_idx = np.flatnonzero(sample == "train")
    rng = np.random.default_rng(SEED)
    sub_idx = rng.choice(train_idx, size=min(SUBSAMPLE, len(train_idx)), replace=False)

    woe, sc = woe_matrix(df)
    variables = sc["variables"]
    X = to_matrix(df, variables)
    results = []

    # 1. Champion: WoE logit scorecard (already fit; recompute its PD)
    linear = sc["params"]["const"] + woe[variables].to_numpy() @ sc["params"][variables].to_numpy()
    results += evaluate("Logit scorecard (champion)", 1 / (1 + np.exp(-linear)), y, sample, 0)
    print("1/6 champion scored")

    # 2. Logit with interaction terms on WoE
    Xi = woe[variables].copy()
    for a, b in INTERACTIONS:
        Xi[f"{a} x {b}"] = woe[a] * woe[b]
    logit_i, sec = timed(lambda: sm.Logit(y[train_idx], sm.add_constant(Xi.iloc[train_idx])).fit(disp=False, maxiter=200))
    p = np.asarray(logit_i.predict(sm.add_constant(Xi)))
    results += evaluate("Logit + interactions", p, y, sample, sec)
    terms = [f"{a} x {b}" for a, b in INTERACTIONS]
    pd.DataFrame({"coef": logit_i.params[terms], "std_err": logit_i.bse[terms],
                  "p_value": logit_i.pvalues[terms]}).to_csv(TABLES / "logit_interaction_coefficients.csv")
    print("2/6 logit with interactions fit")

    # 3. Random forest (no NaN support assumed: fill with a sentinel the trees can split on)
    X_rf = X.fillna(-1)
    rf = RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=200,
                                max_features="sqrt", n_jobs=-1, random_state=SEED)
    _, sec = timed(lambda: rf.fit(X_rf.iloc[sub_idx], y[sub_idx]))
    results += evaluate("Random forest", rf.predict_proba(X_rf)[:, 1], y, sample, sec)
    print("3/6 random forest fit")

    # 4. sklearn histogram gradient boosting with monotone constraints
    hgb = HistGradientBoostingClassifier(
        max_iter=1000, learning_rate=0.05, max_depth=6, min_samples_leaf=200, l2_regularization=1.0,
        categorical_features=[v for v in variables if v in CATEGORICAL],
        monotonic_cst={v: MONOTONE[v] for v in variables if v in MONOTONE},
        early_stopping=True, validation_fraction=0.2, n_iter_no_change=30, random_state=SEED,
    )
    _, sec = timed(lambda: hgb.fit(X.iloc[train_idx], y[train_idx]))
    results += evaluate("Hist. gradient boosting", hgb.predict_proba(X)[:, 1], y, sample, sec)
    print(f"4/6 histogram gradient boosting fit ({hgb.n_iter_} iterations)")

    # 5. XGBoost challenger from challenger.py
    booster = xgb.XGBClassifier()
    booster.load_model(ARTIFACTS / "challenger_xgb.json")
    results += evaluate("XGBoost", booster.predict_proba(X)[:, 1], y, sample, np.nan)
    print("5/6 XGBoost scored")

    # 6. Neural network on standardized WoE
    scaler = StandardScaler().fit(woe.iloc[sub_idx][variables])
    mlp = MLPClassifier(hidden_layer_sizes=(32, 16), alpha=1e-4, batch_size=2048, learning_rate_init=1e-3,
                        max_iter=50, early_stopping=True, validation_fraction=0.1, n_iter_no_change=5,
                        random_state=SEED)
    _, sec = timed(lambda: mlp.fit(scaler.transform(woe.iloc[sub_idx][variables]), y[sub_idx]))
    results += evaluate("Neural network (MLP)", mlp.predict_proba(scaler.transform(woe[variables]))[:, 1],
                        y, sample, sec)
    print("6/6 neural network fit")

    table = pd.DataFrame(results)
    champ = table[table.model == "Logit scorecard (champion)"].set_index("sample")["gini"]
    table["gini_vs_champion"] = table.gini - table["sample"].map(champ)
    table.to_csv(TABLES / "model_comparison.csv", index=False)

    # Figure: out-of-time Gini by model, champion highlighted
    oot = table[table["sample"] == "oot"].sort_values("gini")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    colors = [ORANGE if "champion" in m else BLUE for m in oot.model]
    ax.barh(oot.model, oot.gini, color=colors, height=0.6)
    for i, g in enumerate(oot.gini):
        ax.text(g + 0.004, i, f"{g:.3f}", va="center", fontsize=9, color=INK)
    ax.set_xlim(max(0, oot.gini.min() - 0.08), oot.gini.max() + 0.04)
    ax.spines[["top", "right", "bottom"]].set_visible(False)
    ax.tick_params(colors=INK_2, length=0, labelsize=9)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("Gini, 2019-2025 out-of-time sample", color=INK_2, fontsize=9)
    ax.set_title("Out-of-time discrimination by model", loc="left", fontsize=12, color=INK, pad=12)
    fig.text(0.01, 0.01, "Orange: champion logit scorecard. All models use the same 11 variables.",
             fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "model_comparison_gini.png", dpi=200)
    plt.close(fig)

    show = table.pivot(index="model", columns="sample", values=["gini", "mean_pd_pct"]).round(4)
    print("\nGini and mean PD (%) by model and sample:")
    print(show.to_string())
    print("\nOut-of-time detail:")
    print(table[table["sample"] == "oot"].drop(columns="sample").round(4).to_string(index=False))
    print("\nInteraction terms in the logit:")
    print(pd.read_csv(TABLES / "logit_interaction_coefficients.csv", index_col=0).round(4).to_string())


if __name__ == "__main__":
    main()
