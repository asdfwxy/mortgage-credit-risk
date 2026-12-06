"""Exploratory analysis of the PD modeling mart.

Produces four outputs under reports/figures/:
  1. default_rate_by_year.png    - 12-month default rate per January snapshot, main vs broad definition
  2. vintage_default_curves.png  - cumulative default rate by months since first payment, selected vintages
  3. risk_driver_bands.png       - default rate by FICO, estimated current LTV and DTI band
  4. feature_missingness.csv     - share of missing values per modeling feature

Run from the repo root after `dbt build`:  python src/eda.py
"""
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DB = Path("data/warehouse.duckdb")
FIG = Path("reports/figures")

# Colors: categorical slots 1-4 of the reference palette, assigned in fixed order.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK_2, GRID, SHADE = "#191919", "#666666", "#e6e6e6", "#f2f2f2"

VINTAGES = [2006, 2007, 2012, 2019]
FEATURES = [
    "fico", "orig_ltv", "orig_cltv", "orig_dti", "orig_upb", "orig_interest_rate",
    "loan_purpose", "occupancy_status", "property_type", "num_borrowers",
    "first_time_homebuyer_flag", "channel", "mi_pct", "current_upb", "loan_age",
    "current_interest_rate", "est_current_ltv", "hpi_change_since_orig_pct",
    "hpi_yoy_pct", "unemployment_rate", "unemployment_change_12m", "rate_spread",
]


# ---------------------------------------------------------------- queries
def load(con: duckdb.DuckDBPyConnection) -> dict[str, pd.DataFrame]:
    by_year = con.execute("""
        select snapshot_year,
               count(*)                           as n,
               avg(default_12m)                   as dr_main,
               avg(default_12m_incl_forbearance)  as dr_broad
        from mart_pd_modeling
        group by 1 order by 1
    """).df()

    vintages = con.execute(f"""
        with loans as (
            select o.loan_id, o.orig_year, o.first_payment_date, d.first_default_date
            from stg_freddie__orig o
            left join int_default_events d using (loan_id)
            where o.orig_year in ({",".join(map(str, VINTAGES))})
        ),
        horizon as (
            -- last loan age at which every loan in the vintage is still observed
            select orig_year,
                   least(120, date_diff('month', max(first_payment_date),
                                        (select max(period) from stg_freddie__perf))) as max_age
            from loans
            group by 1
        ),
        ages as (select range as months from range(0, 121))
        select
            l.orig_year,
            a.months,
            avg(case when l.first_default_date is not null
                      and date_diff('month', l.first_payment_date, l.first_default_date) <= a.months
                     then 1.0 else 0.0 end) as cum_default_rate
        from loans l
        join horizon h using (orig_year)
        cross join ages a
        where a.months <= h.max_age
        group by 1, 2
        order by 1, 2
    """).df()

    bands = con.execute("""
        with b as (
            select
                default_12m,
                case when fico is null then null
                     when fico < 620 then '<620'
                     when fico < 660 then '620-659'
                     when fico < 700 then '660-699'
                     when fico < 740 then '700-739'
                     when fico < 780 then '740-779'
                     else '780+' end                         as fico_band,
                case when est_current_ltv is null then null
                     when est_current_ltv < 60  then '<60'
                     when est_current_ltv < 70  then '60-69'
                     when est_current_ltv < 80  then '70-79'
                     when est_current_ltv < 90  then '80-89'
                     when est_current_ltv < 100 then '90-99'
                     else '100+' end                         as ltv_band,
                case when orig_dti is null then null
                     when orig_dti < 20 then '<20'
                     when orig_dti < 30 then '20-29'
                     when orig_dti < 40 then '30-39'
                     when orig_dti <= 45 then '40-45'
                     else '>45' end                          as dti_band
            from mart_pd_modeling
        )
        select 'FICO' as driver, fico_band as band, count(*) as n, avg(default_12m) as dr
        from b where fico_band is not null group by 1, 2
        union all
        select 'Est. current LTV', ltv_band, count(*), avg(default_12m)
        from b where ltv_band is not null group by 1, 2
        union all
        select 'DTI', dti_band, count(*), avg(default_12m)
        from b where dti_band is not null group by 1, 2
    """).df()

    null_exprs = ",\n".join(
        f"avg(case when {c} is null then 1.0 else 0.0 end) as {c}" for c in FEATURES
    )
    missing = con.execute(f"select {null_exprs} from mart_pd_modeling").df().T
    missing.columns = ["share_missing"]
    missing.index.name = "feature"

    return {"by_year": by_year, "vintages": vintages, "bands": bands, "missing": missing}


# ---------------------------------------------------------------- styling
def style(ax: plt.Axes) -> None:
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color(INK_2)
    ax.tick_params(colors=INK_2, length=0, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def pct(ax: plt.Axes, decimals: int = 1) -> None:
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v * 100:.{decimals}f}%"))


# ---------------------------------------------------------------- charts
def plot_by_year(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for start, end, label in [(2008, 2011, "Financial crisis"), (2020, 2021, "COVID")]:
        ax.axvspan(start - 0.5, end + 0.5, color=SHADE, zorder=0)
        ax.text((start + end) / 2, 0.98, label, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=9, color=INK_2)

    broad, = ax.plot(df.snapshot_year, df.dr_broad, color=ORANGE, linewidth=2, marker="o", markersize=4)
    main, = ax.plot(df.snapshot_year, df.dr_main, color=BLUE, linewidth=2, marker="o", markersize=4)
    ax.set_ylim(0, max(df.dr_broad.max(), df.dr_main.max()) * 1.2)

    last = df.iloc[-1]
    ax.annotate("Broad: D90+ incl. forbearance", (last.snapshot_year, last.dr_broad),
                xytext=(8, 8), textcoords="offset points", color=INK, fontsize=9)
    ax.annotate("Main: forbearance and\ndisaster delinquency excluded", (last.snapshot_year, last.dr_main),
                xytext=(8, -22), textcoords="offset points", color=INK, fontsize=9)
    covid = df.loc[df.snapshot_year == 2020].iloc[0]
    ax.annotate(f"{covid.dr_broad:.1%} vs {covid.dr_main:.1%}", (2020, covid.dr_broad),
                xytext=(-12, 0), textcoords="offset points", ha="right", va="center",
                fontsize=9, color=INK)

    style(ax)
    pct(ax)
    ax.set_xlim(df.snapshot_year.min() - 0.5, df.snapshot_year.max() + 3.5)
    ax.set_xticks(df.snapshot_year[::2])
    ax.set_ylabel("12-month default rate", color=INK_2, fontsize=9)
    ax.set_title("Excluding forbearance removes the 2020 spike but keeps the 2009 peak",
                 loc="left", fontsize=12, color=INK, pad=14)
    ax.legend([broad, main], ["Broad definition", "Main definition"], frameon=False, fontsize=9,
              loc="upper right", labelcolor=INK)
    fig.text(0.01, 0.01, "Freddie Mac SFLLD sample, January snapshots of performing loans.",
             fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_vintages(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for year, color in zip(VINTAGES, [BLUE, ORANGE, AQUA, YELLOW]):
        d = df[df.orig_year == year]
        if d.empty:
            continue
        ax.plot(d.months, d.cum_default_rate, color=color, linewidth=2)
        end = d.iloc[-1]
        ax.annotate(f"{year} ({end.cum_default_rate:.1%})", (end.months, end.cum_default_rate),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=9, color=INK)

    style(ax)
    pct(ax)
    ax.set_xlim(0, 138)
    ax.set_xticks(range(0, 121, 12))
    ax.set_xlabel("Months since first payment", color=INK_2, fontsize=9)
    ax.set_ylabel("Cumulative default rate", color=INK_2, fontsize=9)
    ax.set_title("Pre-crisis vintages defaulted several times more than post-crisis ones",
                 loc="left", fontsize=12, color=INK, pad=14)
    ax.legend([str(v) for v in VINTAGES], title="Vintage", frameon=False, fontsize=9,
              title_fontsize=9, loc="upper left")
    fig.text(0.01, 0.01, "Main default definition. Each curve stops at the last age observed for every loan in the vintage.",
             fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, dpi=200)
    plt.close(fig)


BAND_ORDER = {
    "FICO": ["<620", "620-659", "660-699", "700-739", "740-779", "780+"],
    "Est. current LTV": ["<60", "60-69", "70-79", "80-89", "90-99", "100+"],
    "DTI": ["<20", "20-29", "30-39", "40-45", ">45"],
}


def plot_bands(df: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 4), sharey=True)
    for ax, (driver, order) in zip(axes, BAND_ORDER.items()):
        d = df[df.driver == driver].set_index("band").reindex(order).dropna(subset=["dr"])
        bars = ax.bar(range(len(d)), d.dr, color=BLUE, width=0.72)
        for patch in bars:
            patch.set_joinstyle("round")
        hi, lo = d.dr.idxmax(), d.dr.idxmin()
        for band in {hi, lo}:
            i = list(d.index).index(band)
            ax.text(i, d.loc[band, "dr"], f"{d.loc[band, 'dr']:.2%}", ha="center", va="bottom",
                    fontsize=9, color=INK)
        style(ax)
        pct(ax)
        ax.set_xticks(range(len(d)))
        ax.set_xticklabels(d.index, fontsize=8.5)
        ax.set_title(driver, loc="left", fontsize=10, color=INK)
    axes[0].set_ylabel("12-month default rate", color=INK_2, fontsize=9)
    fig.suptitle("Default risk falls with FICO and rises with current LTV and DTI",
                 x=0.01, ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.01, "All January snapshots 2006-2025, main default definition.",
             fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(path, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB), read_only=True)
    data = load(con)

    plot_by_year(data["by_year"], FIG / "default_rate_by_year.png")
    plot_vintages(data["vintages"], FIG / "vintage_default_curves.png")
    plot_bands(data["bands"], FIG / "risk_driver_bands.png")
    data["missing"].sort_values("share_missing", ascending=False).to_csv(FIG / "feature_missingness.csv")

    print(f"Snapshots: {data['by_year'].n.sum():,}")
    print("\nDefault rate by band:")
    print(data["bands"].assign(dr=lambda d: (d.dr * 100).round(2)).to_string(index=False))
    print("\nFeatures with missing values:")
    m = data["missing"].query("share_missing > 0").sort_values("share_missing", ascending=False)
    print((m * 100).round(2).to_string())
    print(f"\nFigures written to {FIG}/")


if __name__ == "__main__":
    main()