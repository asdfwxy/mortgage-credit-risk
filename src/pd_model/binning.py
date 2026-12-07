"""Step 1 of the scorecard: monotonic optimal binning, WoE and Information Value.

Fits on the 2006-2016 training sample only. Writes:
  reports/tables/iv_summary.csv          one row per candidate feature (IV, Gini, bins, selected)
  reports/tables/binning/<feature>.csv   the binning table for each feature
  artifacts/binning_process.pkl          fitted transformer reused by the scorecard step

Run from the repo root:  python -m src.pd_model.binning
"""
import pickle
from pathlib import Path

from optbinning import BinningProcess

from src.pd_model.data import CATEGORICAL, FEATURES, NUMERIC, TARGET, load

TABLES = Path("reports/tables")
ARTIFACTS = Path("artifacts")
IV_MIN = 0.02   # below this a feature carries too little information to keep
# Delinquency and modification flags are rare (well under 5% of snapshots), so the default
# minimum bin size merges them into a single bin. Allow small bins for these, and require
# default risk to rise with delinquency.
SPARSE = ["months_delinquent_at_snapshot", "max_months_delinquent_12m", "ever_modified"]
FIT_PARAMS = {v: {"monotonic_trend": "auto_asc_desc"} for v in NUMERIC}
FIT_PARAMS.update({v: {"monotonic_trend": "ascending", "min_prebin_size": 0.001} for v in SPARSE})

def main() -> None:
    (TABLES / "binning").mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(exist_ok=True)

    df = load()
    print("Sample sizes and default rates:")
    print(df.groupby("sample")[TARGET].agg(n="size", default_rate="mean")
            .assign(default_rate=lambda d: (d.default_rate * 100).round(2)).to_string())

    train = df[df["sample"] == "train"]
    process = BinningProcess(
        variable_names=FEATURES,
        categorical_variables=CATEGORICAL,
        selection_criteria={"iv": {"min": IV_MIN}},
        # Monotonic WoE keeps each scorecard effect in one direction, which is
        # easier to explain and to defend in validation.
        binning_fit_params=FIT_PARAMS,
    )
    process.fit(train[FEATURES], train[TARGET].to_numpy())

    summary = (process.summary()
               .sort_values("iv", ascending=False)
               [["name", "dtype", "n_bins", "iv", "gini", "selected"]])
    summary.to_csv(TABLES / "iv_summary.csv", index=False)

    for name in FEATURES:
        table = process.get_binned_variable(name).binning_table.build()
        table.to_csv(TABLES / "binning" / f"{name}.csv")

    with open(ARTIFACTS / "binning_process.pkl", "wb") as f:
        pickle.dump(process, f)

    print(f"\nInformation Value on the training sample (selected if IV >= {IV_MIN}):")
    print(summary.round({"iv": 4, "gini": 4}).to_string(index=False))


if __name__ == "__main__":
    main()
