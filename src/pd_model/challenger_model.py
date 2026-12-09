"""The retained challenger: XGBoost V3 from xgb_improve.py.

It is kept as the benchmark model. The validation and stress-testing steps score it
next to the champion, and the model monitoring plan uses the Gini gap between them
as a trigger for redevelopment.

The model itself was trained in xgb_improve.py. This module saves what is needed to
score it reliably on any data later: the variable order, and the category lists for
the categorical variables, so the integer codes match those used in training even when
a scenario or monitoring sample lacks some categories.

Build once:   python -m src.pd_model.challenger_model
Use elsewhere:
    from src.pd_model.challenger_model import load_challenger, predict_pd_challenger
    pd_hat = predict_pd_challenger(df, load_challenger())

Writes:
  artifacts/challenger_meta.pkl
  reports/tables/challenger_performance.csv
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import log_loss, roc_auc_score

from src.pd_model.challenger import to_matrix
from src.pd_model.data import CATEGORICAL, TARGET, load
from src.pd_model.scorecard import ks_stat
from src.pd_model.xgb_improve import EXTRA

ARTIFACTS = Path("artifacts")
TABLES = Path("reports/tables")
MODEL_PATH = ARTIFACTS / "xgb_v3.json"
META_PATH = ARTIFACTS / "challenger_meta.pkl"


def load_challenger() -> dict:
    booster = xgb.XGBClassifier()
    booster.load_model(MODEL_PATH)
    with open(META_PATH, "rb") as f:
        meta = pickle.load(f)
    return {"model": booster, **meta}


def predict_pd_challenger(df: pd.DataFrame, challenger: dict) -> np.ndarray:
    X = df[challenger["variables"]].copy()
    for c, cats in challenger["categories"].items():
        X[c] = pd.Categorical(X[c], categories=cats).codes
    return challenger["model"].predict_proba(X.astype("float32"))[:, 1]


def build() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    df = load()
    with open(ARTIFACTS / "scorecard.pkl", "rb") as f:
        base_vars = pickle.load(f)["variables"]
    variables = base_vars + [v for v in EXTRA if v not in base_vars]   # same order as xgb_improve.py
    categories = {c: list(df[c].astype("category").cat.categories) for c in variables if c in CATEGORICAL}
    with open(META_PATH, "wb") as f:
        pickle.dump({"variables": variables, "categories": categories}, f)

    challenger = load_challenger()
    p = predict_pd_challenger(df, challenger)

    # Check: the stored category lists reproduce the training encoding exactly.
    p_train_encoding = challenger["model"].predict_proba(to_matrix(df, variables))[:, 1]
    max_diff = float(np.max(np.abs(p - p_train_encoding)))

    y = df[TARGET].to_numpy()
    sample = df["sample"].to_numpy()
    perf = []
    for s in ["train", "oos", "oot"]:
        m = sample == s
        auc = roc_auc_score(y[m], p[m])
        perf.append({"sample": s, "n": int(m.sum()), "gini": 2 * auc - 1, "ks": ks_stat(y[m], p[m]),
                     "log_loss": log_loss(y[m], np.clip(p[m], 1e-7, 1 - 1e-7)),
                     "actual_dr_pct": y[m].mean() * 100, "mean_pd_pct": p[m].mean() * 100})
    perf = pd.DataFrame(perf)
    perf.to_csv(TABLES / "challenger_performance.csv", index=False)

    print(f"Variables ({len(variables)}): {variables}")
    print(f"Encoding check, max difference in PD: {max_diff:.2e} (should be 0)")
    print("\nPerformance (oos and oot should match V3: Gini 0.7672 and 0.7383):")
    print(perf.round(4).to_string(index=False))


if __name__ == "__main__":
    build()
