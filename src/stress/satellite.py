"""Stress testing, step 3.2-3.3: macro satellite model and Fed scenario projections.

Main model: binomial GLM on state x quarter default counts with state fixed effects,
    logit(quarterly default rate) = state effect + b1 * unemployment + b2 * house price growth
                                    + b3 * loan age + b4 * loan age^2
  Default counts are modelled directly, so state-quarters with zero defaults need no
  adjustment. Standard errors are clustered by state. Lags of unemployment (0 or 2
  quarters) and of house price growth (0, 2 or 4 quarters) are chosen by AIC.
Benchmark: national ARIMAX(1,0,0) on the logit of the national default rate.

Estimation sample: 2006 Q1 onward, excluding 2020 Q2 - 2021 Q4, when forbearance and
fiscal support broke the usual link between unemployment and default (the ARIMAX keeps
those quarters with a dummy, since it needs an unbroken series).

Backtests:
  1. In-sample fit of the national default rate, 2006-2026.
  2. Crisis hold-out: re-estimate without 2009-2010 and predict those eight quarters.

Projections: Fed 2026 baseline and severely adverse scenarios, 13 quarters from 2026 Q1,
on a static portfolio (the latest quarter's loans by state, aging one quarter per quarter).
The Fed publishes national paths only, so each state's unemployment moves with the
national rate by the state's historical sensitivity (beta), and each state's house price
growth is mapped from national growth by a state regression. The Fed's house price index
differs from FHFA's, so only growth rates are used, never levels.

Main projections hold loan age at its jump-off level: the age terms are fitted on
2006-2026, where age and calendar time move together, and extrapolating the quadratic
past the oldest portfolio observed would drive the paths by itself. Projections with
aging are kept as a sensitivity. Panel paths are also aligned at jump-off: a constant
shift in log-odds so the model matches the actual default rate of the last four
quarters (the ARIMAX already starts from the actual level through its AR term).

Writes reports/tables/stress_*.csv and reports/figures/stress_default_paths.png.
Run from the repo root:  python -m src.stress.satellite
"""
from itertools import product
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.statespace.sarimax import SARIMAX

DB = Path("data/warehouse.duckdb")
FED = Path("data/raw/fed")
TABLES = Path("reports/tables")
FIG = Path("reports/figures")
EST_START = pd.Timestamp("2006-01-01")
COVID = (pd.Timestamp("2020-04-01"), pd.Timestamp("2021-10-01"))
CRISIS = (pd.Timestamp("2009-01-01"), pd.Timestamp("2010-10-01"))
HORIZON = 9           # quarters, the stress-test capital horizon
JUMP_OFF_QUARTERS = 4 # quarters used to align the model with the actual default rate at jump-off
UR_LAGS, HPI_LAGS = [0, 2], [0, 2, 4]
BLUE, ORANGE, AQUA, INK, INK_2, GRID, SHADE = (
    "#257de0", "#f47230", "#00b894", "#191919", "#666666", "#e6e6e6", "#f2f2f2")


# ---------------------------------------------------------------- data
def fed_quarter(s: pd.Series) -> pd.Series:
    return pd.PeriodIndex(s.str.replace(" ", ""), freq="Q").to_timestamp()


def load_fed() -> dict[str, pd.DataFrame]:
    """National paths: unemployment rate and house price growth, history + each scenario."""
    out = {}
    hist = pd.read_csv(FED / "historic.csv")
    hist["quarter_start"] = fed_quarter(hist["Date"])
    for name in ["baseline", "severely_adverse"]:
        scen = pd.read_csv(FED / f"{name}.csv")
        scen["quarter_start"] = fed_quarter(scen["Date"])
        both = pd.concat([hist, scen], ignore_index=True).sort_values("quarter_start")
        both = both.rename(columns={"Unemployment rate": "nat_ur", "House Price Index (Level)": "hpi_level"})
        both["nat_hpi_yoy"] = both.hpi_level.pct_change(4) * 100
        out[name] = both.set_index("quarter_start")[["nat_ur", "nat_hpi_yoy"]]
    out["jump_off"] = hist.quarter_start.max()
    return out


def load_data(con) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    dr = con.execute("""
        select state, quarter_start, loans_at_risk, defaults, avg_loan_age_years
        from mart_state_quarter_dr""").df()
    macro = con.execute("""
        with ur as (
            select state, date_trunc('quarter', month)::date as quarter_start, avg(unemployment_rate) as ur
            from stg_fred__state_unemployment group by 1, 2
        )
        select ur.state, ur.quarter_start, ur.ur, h.hpi
        from ur left join stg_fred__state_hpi h
          on h.state = ur.state and h.quarter_start = ur.quarter_start""").df()
    nat = con.execute("""
        select series_id, date_trunc('quarter', date)::date as quarter_start, avg(value) as value
        from stg_fred__national where series_id in ('UNRATE', 'USSTHPI') group by 1, 2""").df()

    for d in (dr, macro, nat):
        d["quarter_start"] = pd.to_datetime(d["quarter_start"])
    nat = nat.pivot(index="quarter_start", columns="series_id", values="value").sort_index()
    nat = nat.rename(columns={"UNRATE": "nat_ur", "USSTHPI": "nat_hpi"})
    nat["nat_hpi_yoy"] = nat.nat_hpi.pct_change(4, fill_method=None) * 100

    macro = macro.sort_values(["state", "quarter_start"])
    macro["hpi_yoy"] = macro.groupby("state").hpi.pct_change(4, fill_method=None) * 100
    return dr, add_lags(macro), nat


def add_lags(macro: pd.DataFrame) -> pd.DataFrame:
    macro = macro.sort_values(["state", "quarter_start"]).copy()
    g = macro.groupby("state")
    for lag in UR_LAGS:
        macro[f"ur_l{lag}"] = g.ur.shift(lag)
    for lag in HPI_LAGS:
        macro[f"hpi_yoy_l{lag}"] = g.hpi_yoy.shift(lag)
    return macro


# ---------------------------------------------------------------- panel GLM
def design(d: pd.DataFrame, feats: list[str], columns=None) -> pd.DataFrame:
    X = pd.get_dummies(d["state"], prefix="st", drop_first=columns is None, dtype=float)
    X[feats] = d[feats].to_numpy()
    X = sm.add_constant(X, has_constant="add")
    return X if columns is None else X.reindex(columns=columns, fill_value=0.0)


def fit_glm(d: pd.DataFrame, feats: list[str]):
    X = design(d, feats)
    endog = np.column_stack([d.defaults, d.loans_at_risk - d.defaults])
    model = sm.GLM(endog, X, family=sm.families.Binomial())
    return model.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["state"])[0]}), X.columns


def predict_glm(res, columns, d: pd.DataFrame, feats: list[str]) -> np.ndarray:
    return np.asarray(res.predict(design(d, feats, columns)))


def national(d: pd.DataFrame, rate: np.ndarray) -> pd.Series:
    w = d.assign(expected=rate * d.loans_at_risk)
    agg = w.groupby("quarter_start")[["expected", "loans_at_risk"]].sum()
    return agg.expected / agg.loans_at_risk


# ---------------------------------------------------------------- scenario mapping
def state_mappings(macro: pd.DataFrame, nat: pd.DataFrame) -> pd.DataFrame:
    """Per state: unemployment beta on national changes, house price growth on national growth."""
    m = macro.merge(nat[["nat_ur", "nat_hpi_yoy"]], left_on="quarter_start", right_index=True)
    m = m[m.quarter_start >= EST_START]
    rows = []
    for st, d in m.groupby("state"):
        d = d.sort_values("quarter_start")
        du, dn = d.ur.diff(), d.nat_ur.diff()
        ok = du.notna() & dn.notna()
        beta_ur = np.polyfit(dn[ok], du[ok], 1)[0]
        ok = d.hpi_yoy.notna() & d.nat_hpi_yoy.notna()
        g_hpi, a_hpi = np.polyfit(d.nat_hpi_yoy[ok], d.hpi_yoy[ok], 1)
        rows.append({"state": st, "beta_ur": beta_ur, "hpi_slope": g_hpi, "hpi_intercept": a_hpi})
    return pd.DataFrame(rows)


def scenario_macro(macro, maps, path: pd.DataFrame, jump_off) -> pd.DataFrame:
    """State unemployment and house price growth for every quarter: actual where FRED has it,
    mapped from the national scenario path after that."""
    quarters = path.index[path.index > jump_off - pd.DateOffset(years=2)]
    grid = pd.DataFrame(list(product(maps.state, quarters)), columns=["state", "quarter_start"])
    grid = grid.merge(maps, on="state").merge(path, left_on="quarter_start", right_index=True)

    base_ur = (macro[macro.quarter_start <= jump_off].dropna(subset=["ur"])
               .sort_values("quarter_start").groupby("state").last()[["ur"]]
               .rename(columns={"ur": "ur_jump"}))
    grid = grid.merge(base_ur, left_on="state", right_index=True)
    nat_jump = path.loc[jump_off, "nat_ur"]
    grid["ur_mapped"] = grid.ur_jump + grid.beta_ur * (grid.nat_ur - nat_jump)
    grid["hpi_mapped"] = grid.hpi_intercept + grid.hpi_slope * grid.nat_hpi_yoy

    actual = macro[["state", "quarter_start", "ur", "hpi_yoy"]]
    grid = grid.merge(actual, on=["state", "quarter_start"], how="left")
    future = grid.quarter_start > jump_off
    grid["ur"] = np.where(future | grid.ur.isna(), grid.ur_mapped, grid.ur)
    grid["hpi_yoy"] = np.where(future | grid.hpi_yoy.isna(), grid.hpi_mapped, grid.hpi_yoy)
    return add_lags(grid[["state", "quarter_start", "ur", "hpi_yoy"]])


# ---------------------------------------------------------------- main
def main() -> None:
    for d in (TABLES, FIG):
        d.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB), read_only=True)
    dr, macro, nat = load_data(con)
    fed = load_fed()
    jump_off = fed["jump_off"]

    # The Fed's house price index is not FHFA's, and the model is estimated on FHFA growth.
    # Map Fed growth to FHFA-equivalent growth with a regression over their shared history.
    overlap = (fed["baseline"][["nat_hpi_yoy"]].rename(columns={"nat_hpi_yoy": "fed_yoy"})
               .join(nat[["nat_hpi_yoy"]].rename(columns={"nat_hpi_yoy": "fhfa_yoy"}), how="inner").dropna())
    overlap = overlap[overlap.index <= jump_off]
    hpi_k, hpi_c = np.polyfit(overlap.fed_yoy, overlap.fhfa_yoy, 1)
    fed_raw_hpi = {n: fed[n].nat_hpi_yoy.copy() for n in ["baseline", "severely_adverse"]}
    for n in ["baseline", "severely_adverse"]:
        fed[n] = fed[n].assign(nat_hpi_yoy=hpi_c + hpi_k * fed[n].nat_hpi_yoy)

    panel = dr.merge(macro, on=["state", "quarter_start"], how="inner")
    panel["age"] = panel.avg_loan_age_years
    panel["age2"] = panel.age ** 2
    in_covid = panel.quarter_start.between(*COVID)
    est = panel[(panel.quarter_start >= EST_START) & ~in_covid].dropna(
        subset=[f"ur_l{l}" for l in UR_LAGS] + [f"hpi_yoy_l{l}" for l in HPI_LAGS])
    print(f"Estimation sample: {len(est):,} state-quarters, {est.state.nunique()} states, "
          f"{est.quarter_start.min():%Y-%m} to {est.quarter_start.max():%Y-%m}")

    # 1. Lag selection by AIC
    specs = []
    for ul, hl in product(UR_LAGS, HPI_LAGS):
        feats = [f"ur_l{ul}", f"hpi_yoy_l{hl}", "age", "age2"]
        res, _ = fit_glm(est, feats)
        specs.append({"ur_lag": ul, "hpi_lag": hl, "aic": res.aic, "feats": feats})
    specs = pd.DataFrame(specs).sort_values("aic")
    feats = specs.iloc[0].feats
    res, cols = fit_glm(est, feats)
    print(f"Chosen lags: unemployment {specs.iloc[0].ur_lag}q, house prices {specs.iloc[0].hpi_lag}q")

    coef = pd.DataFrame({"coef": res.params[feats], "std_err_clustered": res.bse[feats],
                         "p_value": res.pvalues[feats]})
    coef["odds_ratio_per_unit"] = np.exp(coef.coef)
    coef.to_csv(TABLES / "stress_satellite_coefficients.csv")
    specs.drop(columns="feats").to_csv(TABLES / "stress_lag_selection.csv", index=False)

    # 2. Backtests
    full = panel[panel.quarter_start >= EST_START].dropna(subset=feats)
    actual = (full.groupby("quarter_start")[["defaults", "loans_at_risk"]].sum()
              .pipe(lambda a: a.defaults / a.loans_at_risk))
    fitted = national(full, predict_glm(res, cols, full, feats))

    no_crisis = est[~est.quarter_start.between(*CRISIS)]
    res_h, cols_h = fit_glm(no_crisis, feats)
    crisis = full[full.quarter_start.between(*CRISIS)]
    holdout = national(crisis, predict_glm(res_h, cols_h, crisis, feats))

    backtest = pd.DataFrame({"actual": actual, "fitted": fitted, "crisis_holdout": holdout}) * 400
    backtest.index.name = "quarter_start"
    backtest.to_csv(TABLES / "stress_backtest.csv")

    # 3. ARIMAX benchmark on the national series
    nat_hist = (full.assign(d=full.defaults, n=full.loans_at_risk, a=full.age * full.loans_at_risk)
                .groupby("quarter_start")[["d", "n", "a"]].sum())
    nat_hist = nat_hist.join(nat[["nat_ur", "nat_hpi_yoy"]])
    ul, hl = int(specs.iloc[0].ur_lag), int(specs.iloc[0].hpi_lag)
    nat_hist["ur_x"] = nat_hist.nat_ur.shift(ul)
    nat_hist["hpi_x"] = nat_hist.nat_hpi_yoy.shift(hl)
    nat_hist["age"] = nat_hist.a / nat_hist.n
    nat_hist["covid"] = nat_hist.index.to_series().between(*COVID).astype(float)
    nat_hist = nat_hist.dropna(subset=["ur_x", "hpi_x"])
    nat_hist = nat_hist[nat_hist.index <= jump_off]
    y_nat = np.log(nat_hist.d.clip(lower=0.5) / (nat_hist.n - nat_hist.d))
    arimax = SARIMAX(y_nat, exog=nat_hist[["ur_x", "hpi_x", "age", "covid"]], order=(1, 0, 0),
                     trend="c").fit(disp=False)

    # 4. Scenario projections on a static portfolio
    maps = state_mappings(macro, nat)
    maps.to_csv(TABLES / "stress_state_mappings.csv", index=False)
    last_q = dr.quarter_start.max()
    book = dr[dr.quarter_start == last_q][["state", "loans_at_risk", "avg_loan_age_years"]]
    book = book[book.state.isin(maps.state)]

    # Jump-off alignment: log-odds gap between actual and fitted over the last quarters
    recent = backtest[backtest.index <= last_q].dropna(subset=["actual", "fitted"]).tail(JUMP_OFF_QUARTERS)
    logit = lambda x: np.log(x / (1 - x))
    shift = float(logit(recent.actual.mean() / 400) - logit(recent.fitted.mean() / 400))
    age0 = float((book.avg_loan_age_years * book.loans_at_risk).sum() / book.loans_at_risk.sum())

    proj_rows = []
    for name, aging in product(["baseline", "severely_adverse"], [False, True]):
        smac = scenario_macro(macro, maps, fed[name], jump_off)
        future_q = fed[name].index[fed[name].index > jump_off]
        grid = smac[smac.quarter_start.isin(future_q)].merge(book, on="state")
        steps = ((grid.quarter_start.dt.year - last_q.year) * 4
                 + (grid.quarter_start.dt.quarter - last_q.quarter))
        grid["age"] = grid.avg_loan_age_years + (steps / 4 if aging else 0)
        grid["age2"] = grid.age ** 2
        raw = predict_glm(res, cols, grid, feats)
        adjusted = 1 / (1 + np.exp(-(logit(raw) + shift)))
        panel_raw = national(grid, raw)
        panel_path = national(grid, adjusted)

        ex = fed[name].reindex(future_q).copy()
        ex["ur_x"] = fed[name].nat_ur.shift(ul).reindex(future_q)
        ex["hpi_x"] = fed[name].nat_hpi_yoy.shift(hl).reindex(future_q)
        ex["age"] = age0 + (np.arange(1, len(future_q) + 1) / 4 if aging else 0)
        ex["covid"] = 0.0
        fc = arimax.get_forecast(len(future_q), exog=ex[["ur_x", "hpi_x", "age", "covid"]]).predicted_mean
        arimax_path = pd.Series(1 / (1 + np.exp(-fc.to_numpy())), index=future_q)

        for q in future_q:
            proj_rows.append({"scenario": name, "aging": aging, "quarter_start": q,
                              "nat_ur": fed[name].loc[q, "nat_ur"], "nat_hpi_yoy": fed[name].loc[q, "nat_hpi_yoy"],
                              "fed_hpi_yoy_raw": fed_raw_hpi[name].loc[q],
                              "panel_quarterly_dr": panel_path.loc[q], "panel_unadjusted_quarterly_dr": panel_raw.loc[q],
                              "arimax_quarterly_dr": arimax_path.loc[q]})
    proj = pd.DataFrame(proj_rows)
    proj.to_csv(TABLES / "stress_projections.csv", index=False)

    summary = []
    for (name, aging), d in proj.groupby(["scenario", "aging"]):
        first9 = d.sort_values("quarter_start").head(HORIZON)
        summary.append({
            "scenario": name,
            "loan_age": "ages" if aging else "held at jump-off",
            "peak_unemployment": d.nat_ur.max(),
            "trough_fed_hpi_yoy": d.fed_hpi_yoy_raw.min(),
            "trough_fhfa_equiv_yoy": d.nat_hpi_yoy.min(),
            "panel_peak_annualized_dr_pct": d.panel_quarterly_dr.max() * 400,
            "panel_9q_cumulative_default_pct": (1 - np.prod(1 - first9.panel_quarterly_dr)) * 100,
            "panel_unadjusted_9q_pct": (1 - np.prod(1 - first9.panel_unadjusted_quarterly_dr)) * 100,
            "arimax_peak_annualized_dr_pct": d.arimax_quarterly_dr.max() * 400,
            "arimax_9q_cumulative_default_pct": (1 - np.prod(1 - first9.arimax_quarterly_dr)) * 100,
        })
    summary = pd.DataFrame(summary)
    summary.to_csv(TABLES / "stress_summary.csv", index=False)

    # Long-run effect in the ARIMAX: short-run coefficient / (1 - AR coefficient)
    phi = arimax.params["ar.L1"]
    long_run = (arimax.params[["ur_x", "hpi_x"]] / (1 - phi)).rename("long_run_effect")

    # 5. Figure
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.axvspan(*COVID, color=SHADE, zorder=0)
    ax.text(COVID[0] + (COVID[1] - COVID[0]) / 2, 0.98, "COVID\n(excluded)", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=8, color=INK_2)
    h1, = ax.plot(backtest.index, backtest.actual, color=BLUE, linewidth=2)
    h2, = ax.plot(backtest.index, backtest.fitted, color=INK_2, linewidth=1.2, linestyle="--")
    handles, labels = [h1, h2], ["Actual", "Model fit"]
    for name, color, label in [("baseline", AQUA, "Fed baseline"), ("severely_adverse", ORANGE, "Fed severely adverse")]:
        d = proj[(proj.scenario == name) & ~proj.aging]
        h, = ax.plot(d.quarter_start, d.panel_quarterly_dr * 400, color=color, linewidth=2)
        handles.append(h)
        labels.append(label)
    ax.axvline(jump_off, color=INK_2, linewidth=0.8, linestyle=":")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(colors=INK_2, length=0, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:.1f}%"))
    ax.set_ylabel("Annualized default rate", color=INK_2, fontsize=9)
    ax.set_title("Default rate history and Fed 2026 scenario projections", loc="left",
                 fontsize=12, color=INK, pad=12)
    ax.legend(handles, labels, frameon=False, fontsize=9, loc="upper right")
    fig.text(0.01, 0.01, "State panel GLM, static portfolio, loan age held at jump-off, aligned to the actual rate at jump-off.",
             fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "stress_default_paths.png", dpi=200)
    plt.close(fig)

    # Console
    pd.set_option("display.width", 160)
    print("\nLag selection (AIC, lower is better):")
    print(specs.drop(columns="feats").round(1).to_string(index=False))
    print("\nSatellite coefficients (clustered by state):")
    print(coef.round(4).to_string())
    print("\nBacktest, annualized default rate (%):")
    bt = backtest[(backtest.index >= "2007-01-01") & (backtest.index <= "2011-10-01")]
    print(bt.round(2).to_string())
    peak_q = backtest.actual.idxmax()
    print(f"\nActual peak {backtest.actual.max():.2f}% ({peak_q:%Y-%m}); fitted peak {backtest.fitted.max():.2f}%; "
          f"crisis hold-out peak {backtest.crisis_holdout.max():.2f}%")
    print("\nARIMAX coefficients:")
    print(arimax.params.round(4).to_string())
    print(f"ARIMAX long-run effects (coefficient / (1 - {phi:.3f})):")
    print(long_run.round(4).to_string())
    crisis_cmp = overlap[(overlap.index >= "2007-01-01") & (overlap.index <= "2011-10-01")].min()
    print(f"\nHouse price index bridge: FHFA growth = {hpi_c:.2f} + {hpi_k:.3f} x Fed growth "
          f"(2007-2011 trough: Fed {crisis_cmp.fed_yoy:.1f}%, FHFA {crisis_cmp.fhfa_yoy:.1f}%)")
    print(f"\nJump-off alignment: log-odds shift {shift:+.3f} "
          f"(actual {recent.actual.mean():.2f}% vs fitted {recent.fitted.mean():.2f}% over the last {len(recent)} quarters)")
    print(f"\nScenario projections (jump-off {jump_off.year} Q{jump_off.quarter}; portfolio as of {last_q:%Y-%m}, "
          f"{int(book.loans_at_risk.sum()):,} loans):")
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
