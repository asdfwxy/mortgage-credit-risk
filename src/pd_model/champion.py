"""The champion PD model: a segmented logit scorecard (version L4 of logit_improve.py).

Two scorecards, chosen by the pre-set rule (lowest hold-out log loss):
  current - loans paying on time at the snapshot
  late    - loans 30-60 days past due at the snapshot

Each segment uses the L3 variable set (champion variables + second-lien flag + loan
amount) with finer monotone WoE bins and a seasoning peak for loan age. Bins and
variable selection come from 80% of training-period loans; coefficients are refit on
the full 2006-2016 training sample. This reproduces L4 exactly.

Build once:   python -m src.pd_model.champion
Use elsewhere:
    from src.pd_model.champion import load_champion, predict_pd
    pd_hat = predict_pd(df, load_champion())

Writes:
  artifacts/champion.pkl
  reports/tables/champion_coefficients.csv
  reports/tables/champion_points.csv
  reports/tables/champion_performance.csv
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from src.pd_model.data import TARGET, load
from src.pd_model.logit_improve import EXTRA, fit_binning, fit_pruned, logit, to_woe
from src.pd_model.scorecard import BASE_ODDS, BASE_SCORE, PDO, ks_stat, vif

ARTIFACTS = Path("artifacts")
TABLES = Path("reports/tables")
PATH = ARTIFACTS / "champion.pkl"


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    if "has_second_lien" not in df:
        df = df.assign(has_second_lien=np.where(df.orig_cltv > df.orig_ltv, "Y", "N"))
    return df


def segment_masks(df: pd.DataFrame) -> dict[str, np.ndarray]:
    late = df.months_delinquent_at_snapshot.to_numpy() > 0
    return {"current": ~late, "late": late}


def load_champion() -> dict:
    with open(PATH, "rb") as f:
        return pickle.load(f)


def predict_pd(df: pd.DataFrame, champion: dict) -> np.ndarray:
    df = add_features(df)
    p = np.full(len(df), np.nan)
    for seg, mask in segment_masks(df).items():
        if not mask.any():
            continue
        part = champion["segments"][seg]
        W = to_woe(part["process"], df[mask], part["variables"])
        linear = part["params"]["const"] + W.to_numpy() @ part["params"][part["variables"]].to_numpy()
        p[mask] = 1 / (1 + np.exp(-linear))
    return p


def build() -> dict:
    TABLES.mkdir(parents=True, exist_ok=True)
    df = add_features(load())
    y = df[TARGET].to_numpy()
    sample = df["sample"].to_numpy()
    with open(ARTIFACTS / "scorecard.pkl", "rb") as f:
        variables = pickle.load(f)["variables"] + EXTRA

    train_m = sample == "train"
    bucket = pd.util.hash_pandas_object(df["loan_id"], index=False).to_numpy() % 5
    fit_m = train_m & (bucket != 0)

    factor = PDO / np.log(2)
    offset = BASE_SCORE - factor * np.log(BASE_ODDS)
    champion = {"segments": {}, "factor": factor, "offset": offset}
    coef_rows, point_rows = [], []

    for seg, seg_m in segment_masks(df).items():
        seg_vars = [v for v in variables if not (seg == "current" and v == "months_delinquent_at_snapshot")]
        process = fit_binning(df[fit_m & seg_m], y[fit_m & seg_m], seg_vars, improved=True)
        W = to_woe(process, df[seg_m], seg_vars)
        _, keep = fit_pruned(W[fit_m[seg_m]], y[fit_m & seg_m])
        model = logit(W.loc[train_m[seg_m], keep], y[train_m & seg_m])
        champion["segments"][seg] = {"process": process, "variables": keep, "params": model.params}

        vifs = vif(W.loc[train_m[seg_m], keep])
        for v in keep:
            coef_rows.append({"segment": seg, "variable": v, "coef": model.params[v],
                              "std_err": model.bse[v], "p_value": model.pvalues[v], "vif": vifs[v]})

        alpha, n = model.params["const"], len(keep)
        for v in keep:
            table = process.get_binned_variable(v).binning_table.build()
            for _, r in table[table.index != "Totals"].iterrows():
                if r["Count"] == 0:
                    continue
                woe = float(r["WoE"])
                point_rows.append({
                    "segment": seg, "variable": v, "bin": str(r["Bin"]), "count": int(r["Count"]),
                    "event_rate": float(r["Event rate"]), "woe": woe,
                    "points": round(offset / n - factor * (model.params[v] * woe + alpha / n)),
                })
        print(f"{seg}: {len(keep)} variables, {int((train_m & seg_m).sum()):,} training snapshots")

    with open(PATH, "wb") as f:
        pickle.dump(champion, f)
    pd.DataFrame(coef_rows).to_csv(TABLES / "champion_coefficients.csv", index=False)
    pd.DataFrame(point_rows).to_csv(TABLES / "champion_points.csv", index=False)

    # Reproducibility check: should match the L4 row of logit_improve.py for oos and oot.
    p = predict_pd(df, champion)
    perf = []
    for s in ["train", "oos", "oot"]:
        m = sample == s
        auc = roc_auc_score(y[m], p[m])
        perf.append({"sample": s, "n": int(m.sum()), "gini": 2 * auc - 1, "ks": ks_stat(y[m], p[m]),
                     "log_loss": log_loss(y[m], np.clip(p[m], 1e-7, 1 - 1e-7)),
                     "actual_dr_pct": y[m].mean() * 100, "mean_pd_pct": p[m].mean() * 100})
    perf = pd.DataFrame(perf)
    perf.to_csv(TABLES / "champion_performance.csv", index=False)

    print("\nCoefficients:")
    print(pd.DataFrame(coef_rows).round(4).to_string(index=False))
    print("\nPerformance (oos and oot should match L4: Gini 0.7343 and 0.7019):")
    print(perf.round(4).to_string(index=False))
    return champion


if __name__ == "__main__":
    build()
