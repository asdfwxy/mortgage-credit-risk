"""Stress testing step 3.4a: loss given default (LGD) from realised Freddie Mac losses.

LGD = P(liquidation | default) x loss severity on liquidation.
Defaults that cure and pay off lose nothing, so using severity alone would overstate LGD.

Both parts are estimated by current LTV band at the last snapshot before default, the same
LTV the portfolio carries, so a stressed LTV maps directly to a stressed LGD. Two versions:
  long-run  - all defaults resolved by the end of the resolution window
  downturn  - defaults first reported in 2008-2011 (Basel asks for downturn LGD in stress)

Only defaults that started at least RESOLUTION_YEARS before the data ends, and that have
been resolved (liquidated, or cured and paid off / sold as re-performing), are used, so
defaults still in workout do not bias the liquidation rate either way.

Writes:
  reports/tables/lgd_by_ltv_band.csv     input to the loss step
  reports/tables/lgd_by_default_year.csv

Run from the repo root after `dbt build`:  python -m src.stress.lgd
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

DB = Path("data/warehouse.duckdb")
TABLES = Path("reports/tables")
RESOLUTION_YEARS = 3
SEVERITY_CLIP = (0.0, 1.5)    # losses can exceed the balance slightly once costs are added
LTV_BANDS = [0, 60, 80, 100, 120, np.inf]
BAND_LABELS = ["<60", "60-79", "80-99", "100-119", "120+"]
DOWNTURN = (2008, 2011)


def lgd_table(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for band, g in d.groupby("ltv_band", observed=True):
        liq = g[g.outcome == "liquidated"]
        sev = liq.dropna(subset=["severity"])
        weights = sev.zero_balance_removal_upb
        severity = float(np.average(sev.severity, weights=weights)) if len(sev) else np.nan
        rate = float((g.outcome == "liquidated").mean())
        rows.append({"ltv_band": band, "defaults": len(g), "liquidated": len(liq),
                     "liquidation_rate": rate, "severity": severity, "lgd": rate * severity})
    return pd.DataFrame(rows)


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB), read_only=True)
    df = con.execute("select * from mart_lgd").df()
    last = pd.Timestamp(con.execute("select max(period) from stg_freddie__perf").fetchall()[0][0])

    df["first_default_date"] = pd.to_datetime(df.first_default_date)
    df["default_year"] = df.first_default_date.dt.year
    df["severity"] = df.loss_severity.clip(*SEVERITY_CLIP)
    df["ltv_band"] = pd.cut(df.est_current_ltv, LTV_BANDS, right=False, labels=BAND_LABELS)

    window_end = last - pd.DateOffset(years=RESOLUTION_YEARS)
    early = df[df.first_default_date <= window_end]
    print(f"Defaults in the mart: {len(df):,}; started by {window_end:%Y-%m}: {len(early):,}")
    print("Their outcomes (only liquidated and resolved-without-loss are used):")
    print(early.outcome.value_counts().to_string())
    resolved = early[early.outcome.isin(["liquidated", "resolved_without_loss"])]

    long_run = lgd_table(resolved).assign(sample="long-run")
    downturn = lgd_table(resolved[resolved.default_year.between(*DOWNTURN)]).assign(sample="downturn")
    table = pd.concat([long_run, downturn], ignore_index=True)
    table.to_csv(TABLES / "lgd_by_ltv_band.csv", index=False)

    by_year = resolved.groupby("default_year").agg(
        defaults=("loan_id", "size"),
        liquidation_rate=("outcome", lambda s: (s == "liquidated").mean()),
        severity=("severity", "mean"),
    )
    by_year["lgd"] = by_year.liquidation_rate * by_year.severity
    by_year.to_csv(TABLES / "lgd_by_default_year.csv")

    pd.set_option("display.width", 160)
    print("\nLGD by current LTV band at the last snapshot before default:")
    print(table.round(3).to_string(index=False))
    print("\nBy year the default started:")
    print(by_year.round(3).to_string())


if __name__ == "__main__":
    main()
