"""Run the quantitative validation tests on the champion and the challenger.

Tests (SR 11-7 "outcomes analysis" and "ongoing monitoring"):
  1. Discrimination by sample, by snapshot year, and by champion segment
  2. Calibration: PD deciles with exact binomial tests, Hosmer-Lemeshow
  3. Stability: PSI of the predicted PD, CSI of each champion input variable
  4. Rank ordering: observed default rate across training-decile PD bands

Writes reports/tables/validation_*.csv and two figures in reports/figures/.
Run from the repo root after champion.py and challenger_model.py:
    python -m src.validation.run_validation
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.pd_model.challenger_model import load_challenger, predict_pd_challenger
from src.pd_model.champion import add_features, load_champion, predict_pd, segment_masks
from src.pd_model.data import CATEGORICAL, TARGET, load
from src.validation import metrics as m

TABLES = Path("reports/tables")
FIG = Path("reports/figures")
SAMPLES = ["train", "oos", "oot"]
BLUE, ORANGE, INK, INK_2, GRID, SHADE = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6", "#f2f2f2"


def discrimination(y, p, mask) -> dict:
    return {"n": int(mask.sum()), "defaults": int(y[mask].sum()), "default_rate_pct": y[mask].mean() * 100,
            "gini": m.gini(y[mask], p[mask]), "ks": m.ks(y[mask], p[mask])}


def main() -> None:
    for d in (TABLES, FIG):
        d.mkdir(parents=True, exist_ok=True)

    df = add_features(load())
    y = df[TARGET].to_numpy()
    sample = df["sample"].to_numpy()
    year = df["snapshot_year"].to_numpy()
    champion = load_champion()
    models = {
        "Champion (segmented logit)": predict_pd(df, champion),
        "Challenger (XGBoost V3)": predict_pd_challenger(df, load_challenger()),
    }
    print("Models scored")

    # 1. Discrimination ------------------------------------------------------------
    rows = []
    for name, p in models.items():
        for s in SAMPLES:
            rows.append({"model": name, "cut": "sample", "group": s, **discrimination(y, p, sample == s)})
        for yr in sorted(np.unique(year)):
            rows.append({"model": name, "cut": "year", "group": str(yr), **discrimination(y, p, year == yr)})
    p_champ = models["Champion (segmented logit)"]
    for seg, seg_m in segment_masks(df).items():
        for s in SAMPLES:
            rows.append({"model": "Champion (segmented logit)", "cut": f"segment: {seg}", "group": s,
                         **discrimination(y, p_champ, seg_m & (sample == s))})
    disc = pd.DataFrame(rows)
    disc.to_csv(TABLES / "validation_discrimination.csv", index=False)
    print("Discrimination done")

    # 2. Calibration -----------------------------------------------------------------
    cal_rows, hl_rows = [], []
    for name, p in models.items():
        for s in SAMPLES:
            mask = sample == s
            t = m.calibration_table(y[mask], p[mask])
            cal_rows.append(t.assign(model=name, sample=s))
            stat, pval = m.hosmer_lemeshow(y[mask], p[mask])
            hl_rows.append({"model": name, "sample": s, "hl_stat": stat, "hl_p_value": pval,
                            "deciles_within_95pct": int(t.within_interval.sum()),
                            "pd_to_actual": p[mask].mean() / y[mask].mean()})
    calib = pd.concat(cal_rows, ignore_index=True)
    calib.to_csv(TABLES / "validation_calibration_deciles.csv", index=False)
    hl = pd.DataFrame(hl_rows)
    hl.to_csv(TABLES / "validation_calibration_summary.csv", index=False)
    print("Calibration done")

    # 3. Stability ---------------------------------------------------------------------
    train = sample == "train"
    psi_rows = []
    for name, p in models.items():
        for s in ["oos", "oot"]:
            v = m.psi(p[train], p[sample == s])
            psi_rows.append({"model": name, "compared": f"train vs {s}", "psi": v, "status": m.psi_label(v)})
    psi_table = pd.DataFrame(psi_rows)
    psi_table.to_csv(TABLES / "validation_psi.csv", index=False)

    variables = sorted({v for part in champion["segments"].values() for v in part["variables"]})
    csi_rows = []
    for v in variables:
        # Discrete variables with few values (e.g. months delinquent 0/1/2) are compared value by
        # value: quantile bins collapse to a single bin when one value dominates, hiding any shift.
        discrete = v in CATEGORICAL or v == "has_second_lien" or df[v].nunique() <= 10
        col = df[v].astype(str) if discrete else df[v].astype("float64")
        for s in ["oos", "oot"]:
            value = m.psi(col[train].to_numpy(), col[sample == s].to_numpy())
            csi_rows.append({"variable": v, "compared": f"train vs {s}", "csi": value, "status": m.psi_label(value)})
    csi = pd.DataFrame(csi_rows)
    csi.to_csv(TABLES / "validation_csi.csv", index=False)
    print("Stability done")

    # 4. Rank ordering -------------------------------------------------------------------
    rank_rows, rank_summary = [], []
    for name, p in models.items():
        edges = np.unique(np.quantile(p[train], np.linspace(0, 1, 11)))
        for s in SAMPLES:
            t, ok = m.rank_order(y[sample == s], p[sample == s], edges)
            rank_rows.append(t.assign(model=name, sample=s))
            rank_summary.append({"model": name, "sample": s, "bands": len(t), "monotonic": ok})
    pd.concat(rank_rows, ignore_index=True).to_csv(TABLES / "validation_rank_order.csv", index=False)
    rank_summary = pd.DataFrame(rank_summary)
    rank_summary.to_csv(TABLES / "validation_rank_order_summary.csv", index=False)

    # Figures ---------------------------------------------------------------------------
    by_year = disc[disc.cut == "year"].copy()
    by_year["year"] = by_year.group.astype(int)
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for (start, end, label) in [(2006, 2016, "Train"), (2017, 2018, "OOS"), (2019, 2025, "OOT")]:
        if label != "Train":
            ax.axvspan(start - 0.5, end + 0.5, color=SHADE, zorder=0)
        ax.text((start + end) / 2, 0.98, label, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9, color=INK_2)
    handles = []
    for name, color in [("Challenger (XGBoost V3)", ORANGE), ("Champion (segmented logit)", BLUE)]:
        d = by_year[by_year.model == name]
        h, = ax.plot(d.year, d.gini, color=color, linewidth=2, marker="o", markersize=4)
        handles.append(h)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=INK_2, length=0, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xticks(sorted(by_year.year.unique())[::2])
    ax.set_ylabel("Gini", color=INK_2, fontsize=9)
    ax.set_title("Gini by snapshot year", loc="left", fontsize=12, color=INK, pad=14)
    ax.legend(handles, ["Challenger (XGBoost V3)", "Champion (segmented logit)"], frameon=False,
              fontsize=9, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "validation_gini_by_year.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5.4))
    oot_cal = calib[calib["sample"] == "oot"]
    lim = [oot_cal[["mean_pd", "observed_dr"]].replace(0, np.nan).min().min() * 0.7,
           oot_cal[["mean_pd", "observed_dr"]].max().max() * 1.4]
    ax.plot(lim, lim, color=INK_2, linewidth=1, linestyle="--")
    ax.text(lim[1] / 1.5, lim[1] / 1.5 * 1.15, "perfect calibration", fontsize=8, color=INK_2,
            rotation=38, ha="center")
    for name, color in [("Champion (segmented logit)", BLUE), ("Challenger (XGBoost V3)", ORANGE)]:
        d = oot_cal[oot_cal.model == name]
        ax.plot(d.mean_pd, d.observed_dr.replace(0, np.nan), color=color, marker="o", markersize=5,
                linewidth=1.5, label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2%}"))
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.2%}"))
    ax.set_xlabel("Predicted PD (decile mean)", color=INK_2, fontsize=9)
    ax.set_ylabel("Observed default rate", color=INK_2, fontsize=9)
    ax.set_title("Out-of-time calibration by PD decile", loc="left", fontsize=12, color=INK, pad=12)
    ax.legend(frameon=False, fontsize=9, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "validation_calibration_oot.png", dpi=200)
    plt.close(fig)

    # Console summary ----------------------------------------------------------------------
    pd.set_option("display.width", 160)
    print("\n1. Gini by sample:")
    print(disc[disc.cut == "sample"].pivot(index="model", columns="group", values="gini")[SAMPLES].round(4).to_string())
    print("\n   Gini by year:")
    print(by_year.pivot(index="year", columns="model", values="gini").round(3)
          .join(by_year.groupby("year")[["defaults"]].first()).to_string())
    print("\n   Champion by segment (Gini):")
    seg = disc[disc.cut.str.startswith("segment")]
    print(seg.pivot(index="cut", columns="group", values="gini")[SAMPLES].round(4)
          .join(seg[seg.group == "oot"].set_index("cut")[["n", "defaults"]].rename(columns=lambda c: f"oot_{c}")).to_string())
    print("\n2. Calibration summary:")
    print(hl.round(4).to_string(index=False))
    print("\n3. PSI of predicted PD:")
    print(psi_table.round(4).to_string(index=False))
    print("\n   CSI of champion variables (train vs oot):")
    print(csi[csi.compared == "train vs oot"].sort_values("csi", ascending=False).round(4).to_string(index=False))
    print("\n4. Rank ordering monotonic:")
    print(rank_summary.to_string(index=False))


if __name__ == "__main__":
    main()
