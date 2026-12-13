"""Stress testing step 3.3: stressed PD for every loan in the portfolio.

Portfolio: loans performing at the January 2025 snapshot, the latest snapshot with a
complete feature set and a known 12-month outcome (used as a reality check).

Two ways to turn the scenarios into loan-level PDs:

A. Satellite overlay (main). Keep each loan's champion PD ranking and shift all PDs by one
   constant in log-odds, so the portfolio average equals the satellite model's scenario
   default rate. Done for a 12-month horizon and for the 9-quarter stress horizon. Under the
   baseline this is also the point-in-time recalibration that removes the champion's known
   over-prediction (validation finding 3).

B. Collateral channel. Revalue each home along its state's scenario house price path,
   recompute estimated current LTV, and rescore the loan with the champion and the
   challenger. Only the house price channel moves here (unemployment is not a model input),
   so the gap to A shows how much of the stress runs through collateral alone.

Writes:
  reports/tables/stress_loan_level_summary.csv
  reports/tables/stress_pd_by_ltv_band.csv
  data/processed/stress_loan_pd.parquet   (one row per loan, input to the Monte Carlo step)

Run from the repo root after satellite.py:  python -m src.stress.loan_level
"""
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit

from src.pd_model.challenger_model import load_challenger, predict_pd_challenger
from src.pd_model.champion import add_features, load_champion, predict_pd
from src.pd_model.data import TARGET, load
from src.stress.satellite import load_data, load_fed, scenario_macro, state_mappings

DB = Path("data/warehouse.duckdb")
TABLES = Path("reports/tables")
PROCESSED = Path("data/processed")
PORTFOLIO_YEAR = 2025
SCENARIOS = ["baseline", "severely_adverse"]
LTV_BANDS = [0, 60, 80, 100, 120, np.inf]


def satellite_targets() -> dict[str, dict[str, float]]:
    """Cumulative default rates from the satellite projections (loan age held at jump-off)."""
    proj = pd.read_csv(TABLES / "stress_projections.csv", parse_dates=["quarter_start"])
    proj = proj[~proj["aging"].astype(bool)]
    out = {}
    for name, d in proj.groupby("scenario"):
        q = d.sort_values("quarter_start").panel_quarterly_dr.to_numpy()
        out[name] = {"12m": 1 - np.prod(1 - q[:4]), "9q": 1 - np.prod(1 - q[:9])}
    return out


def shift_to_mean(p: np.ndarray, target: float) -> float:
    """Constant log-odds shift that makes the average PD equal the target."""
    z = logit(np.clip(p, 1e-9, 1 - 1e-9))
    return brentq(lambda d: expit(z + d).mean() - target, -15, 15)


def house_price_ratios() -> tuple[dict[str, pd.Series], dict[str, float]]:
    """Per scenario: each state's worst house price level over the first two years,
    relative to jump-off (FHFA-equivalent growth, as in satellite.py)."""
    con = duckdb.connect(str(DB), read_only=True)
    _, macro, nat = load_data(con)
    fed = load_fed()
    jump_off = fed["jump_off"]

    overlap = (fed["baseline"][["nat_hpi_yoy"]].rename(columns={"nat_hpi_yoy": "fed_yoy"})
               .join(nat[["nat_hpi_yoy"]].rename(columns={"nat_hpi_yoy": "fhfa_yoy"}), how="inner").dropna())
    overlap = overlap[overlap.index <= jump_off]
    k, c = np.polyfit(overlap.fed_yoy, overlap.fhfa_yoy, 1)
    maps = state_mappings(macro, nat)

    q1, q2 = jump_off + pd.DateOffset(months=12), jump_off + pd.DateOffset(months=24)
    state_ratio, national_ratio = {}, {}
    for name in SCENARIOS:
        path = fed[name].assign(nat_hpi_yoy=c + k * fed[name].nat_hpi_yoy)
        smac = scenario_macro(macro, maps, path, jump_off).set_index(["state", "quarter_start"]).hpi_yoy
        yoy1 = smac.xs(q1, level="quarter_start")
        yoy2 = smac.xs(q2, level="quarter_start")
        r1, r2 = 1 + yoy1 / 100, (1 + yoy1 / 100) * (1 + yoy2 / 100)
        state_ratio[name] = np.minimum(r1, r2)
        n1, n2 = 1 + path.loc[q1, "nat_hpi_yoy"] / 100, 1 + path.loc[q2, "nat_hpi_yoy"] / 100
        national_ratio[name] = float(min(n1, n1 * n2))
    return state_ratio, national_ratio


def main() -> None:
    TABLES.mkdir(parents=True, exist_ok=True)
    PROCESSED.mkdir(parents=True, exist_ok=True)

    df = add_features(load())
    con = duckdb.connect(str(DB), read_only=True)
    extra = con.execute(f"""
        select loan_id, property_state, current_upb
        from mart_pd_modeling where snapshot_year = {PORTFOLIO_YEAR}""").df()
    port = df[df.snapshot_year == PORTFOLIO_YEAR].merge(extra, on="loan_id").reset_index(drop=True)
    print(f"Portfolio: {len(port):,} loans performing at January {PORTFOLIO_YEAR}, "
          f"${port.current_upb.sum() / 1e9:.1f}bn balance")

    champion, challenger = load_champion(), load_challenger()
    port["pd_champion"] = predict_pd(port, champion)
    port["pd_challenger"] = predict_pd_challenger(port, challenger)
    actual_12m = port[TARGET].mean()

    targets = satellite_targets()
    state_ratio, national_ratio = house_price_ratios()

    rows = []
    for name in SCENARIOS:
        # A. satellite overlay
        for horizon in ["12m", "9q"]:
            d = shift_to_mean(port.pd_champion.to_numpy(), targets[name][horizon])
            port[f"pd_{horizon}_overlay_{name}"] = expit(logit(port.pd_champion.clip(1e-9, 1 - 1e-9)) + d)
            rows.append({"scenario": name, "method": f"A. satellite overlay, {horizon}",
                         "mean_pd_pct": targets[name][horizon] * 100, "log_odds_shift": d})

        # B. collateral channel
        ratio = port.property_state.map(state_ratio[name]).fillna(national_ratio[name])
        port[f"ltv_{name}"] = port.est_current_ltv / ratio
        stressed = port.assign(est_current_ltv=port[f"ltv_{name}"])
        port[f"pd_ltv_champion_{name}"] = predict_pd(stressed, champion)
        port[f"pd_ltv_challenger_{name}"] = predict_pd_challenger(stressed, challenger)
        for model in ["champion", "challenger"]:
            rows.append({"scenario": name, "method": f"B. collateral channel, {model}",
                         "mean_pd_pct": port[f"pd_ltv_{model}_{name}"].mean() * 100,
                         "share_underwater_pct": (port[f"ltv_{name}"] > 100).mean() * 100})

    summary = pd.DataFrame(rows)
    unstressed = pd.DataFrame([
        {"scenario": "none", "method": "Actual 12-month default rate", "mean_pd_pct": actual_12m * 100},
        {"scenario": "none", "method": "Champion PD, unstressed", "mean_pd_pct": port.pd_champion.mean() * 100,
         "share_underwater_pct": (port.est_current_ltv > 100).mean() * 100},
        {"scenario": "none", "method": "Challenger PD, unstressed", "mean_pd_pct": port.pd_challenger.mean() * 100},
    ])
    summary = pd.concat([unstressed, summary], ignore_index=True)
    summary.to_csv(TABLES / "stress_loan_level_summary.csv", index=False)

    # How much of the 12-month stress the collateral channel explains (champion)
    base = port.pd_champion.mean()
    explained = {
        name: (port[f"pd_ltv_champion_{name}"].mean() - base) / (targets[name]["12m"] - base)
        for name in SCENARIOS
    }

    # Stressed PD by current LTV band (input check for the loss step)
    port["ltv_band"] = pd.cut(port.est_current_ltv, LTV_BANDS, right=False,
                              labels=["<60", "60-79", "80-99", "100-119", "120+"])
    by_band = port.groupby("ltv_band", observed=True).agg(
        loans=("loan_id", "size"),
        balance_bn=("current_upb", lambda s: s.sum() / 1e9),
        actual_dr_pct=(TARGET, lambda s: s.mean() * 100),
        pd_champion_pct=("pd_champion", lambda s: s.mean() * 100),
        pd_12m_baseline_pct=("pd_12m_overlay_baseline", lambda s: s.mean() * 100),
        pd_12m_severe_pct=("pd_12m_overlay_severely_adverse", lambda s: s.mean() * 100),
        pd_9q_severe_pct=("pd_9q_overlay_severely_adverse", lambda s: s.mean() * 100),
    )
    by_band.to_csv(TABLES / "stress_pd_by_ltv_band.csv")

    keep = ["loan_id", "property_state", "current_upb", "est_current_ltv", "orig_ltv", "mi_pct",
            TARGET, "pd_champion", "pd_challenger"] + [c for c in port.columns if c.startswith(("pd_", "ltv_"))]
    out = port[list(dict.fromkeys(keep))].drop(columns="ltv_band", errors="ignore")
    out_path = PROCESSED / "stress_loan_pd.parquet"
    duckdb.from_df(out).write_parquet(str(out_path))

    pd.set_option("display.width", 160)
    print("\nSatellite targets (cumulative default rate):")
    print(pd.DataFrame(targets).T.mul(100).round(2).to_string())
    print("\nWorst two-year house price level vs jump-off (national, FHFA-equivalent):",
          {k: round(v, 3) for k, v in national_ratio.items()})
    print("\nLoan-level summary:")
    print(summary.round(3).to_string(index=False))
    print("\nShare of the 12-month stress explained by the collateral channel (champion):",
          {k: f"{v:.0%}" for k, v in explained.items()})
    print("\nBy current LTV band:")
    print(by_band.round(3).to_string())
    print(f"\nLoan-level file written to {out_path} ({len(out):,} rows)")


if __name__ == "__main__":
    main()
