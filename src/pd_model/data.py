"""Load the PD modeling mart and assign the time-based development samples."""
from pathlib import Path

import duckdb
import pandas as pd

DB = Path("data/warehouse.duckdb")

TARGET = "default_12m"
TARGET_BROAD = "default_12m_incl_forbearance"

# Out-of-time design: develop on 2006-2016, check on unseen years.
SAMPLES = {"train": (2006, 2016), "oos": (2017, 2018), "oot": (2019, 2025)}

NUMERIC = [
    "fico", "orig_ltv", "orig_cltv", "orig_dti", "orig_upb", "orig_interest_rate", "sato",
    "num_borrowers", "mi_pct", "loan_age", "est_current_ltv",
    "hpi_change_since_orig_pct", "hpi_yoy_pct", "unemployment_rate",
    "unemployment_change_12m", "rate_spread", "months_delinquent_at_snapshot",
    "max_months_delinquent_12m", "ever_modified",
]
CATEGORICAL = [
    "loan_purpose", "occupancy_status", "property_type", "channel",
    "first_time_homebuyer_flag", "harp_indicator", "dti_status", "payment_deferral_flag",
]
FEATURES = NUMERIC + CATEGORICAL


def load() -> pd.DataFrame:
    cols = ["loan_id", "snapshot_year", TARGET, TARGET_BROAD, *FEATURES]
    con = duckdb.connect(str(DB), read_only=True)
    df = con.execute(f"select {', '.join(cols)} from mart_pd_modeling").df()

    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
    for c in CATEGORICAL:
        df[c] = df[c].astype("object").where(df[c].notna(), "Missing").astype(str)

    df["sample"] = "excluded"
    for name, (start, end) in SAMPLES.items():
        df.loc[df.snapshot_year.between(start, end), "sample"] = name
    return df
