"""Stress testing step 3.4b: portfolio losses, Monte Carlo loss distribution and capital.

Inputs
  data/processed/stress_loan_pd.parquet   loan-level PDs from loan_level.py
  reports/tables/lgd_by_ltv_band.csv      LGD by current LTV band from lgd.py
  reports/tables/stress_backtest.csv      satellite backtest, for the model-risk overlay

Expected loss = PD x LGD x EAD, with EAD = current balance (no further amortisation).
  baseline         12-month PD (satellite overlay), long-run LGD at current LTV
  severely adverse 12-month and 9-quarter PD, downturn LGD at the stressed LTV
  severely adverse + overlay: 9-quarter PD scaled up by the satellite's peak under-prediction
                   in the 2009 backtest (actual peak / fitted peak)

Monte Carlo (one year, baseline point-in-time PDs, downturn LGD as for regulatory capital):
  One-factor Gaussian copula (Vasicek). Each draw of the systematic factor Z sets every
  loan's conditional PD:  PD(Z) = N( (N^-1(PD) - sqrt(rho) Z) / sqrt(1 - rho) ).
  Loans are grouped by PD and LGD, and defaults in each group are drawn from a binomial,
  which keeps 100,000 draws fast while preserving idiosyncratic risk.
Check: the Monte Carlo unexpected loss at 99.9% is compared with the Basel IRB formula for
residential mortgages (rho = 0.15, no maturity adjustment), which is the same model's
infinitely granular limit.

Writes:
  reports/tables/portfolio_expected_loss.csv
  reports/tables/portfolio_loss_distribution.csv
  reports/tables/portfolio_rho_sensitivity.csv
  reports/figures/portfolio_loss_distribution.png

Run from the repo root after loan_level.py and lgd.py:  python -m src.stress.portfolio_loss
"""
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

PROCESSED = Path("data/processed")
TABLES = Path("reports/tables")
FIG = Path("reports/figures")
SEED = 42
RHO = 0.15                      # Basel asset correlation for residential mortgages
N_SIMS = 100_000
CHUNK = 10_000
PD_BUCKETS = 200                # fine enough that averaging PD within a group does not bias the tail
RHO_GRID = [0.05, 0.10, 0.15, 0.20, 0.30]
LTV_BANDS = [0, 60, 80, 100, 120, np.inf]
BAND_LABELS = ["<60", "60-79", "80-99", "100-119", "120+"]
BLUE, ORANGE, INK, INK_2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e6e6e6"


# ---------------------------------------------------------------- building blocks
def assign_lgd(ltv: pd.Series, table: pd.DataFrame, sample: str) -> np.ndarray:
    t = table[table["sample"] == sample].set_index("ltv_band")["lgd"]
    band = pd.cut(ltv, LTV_BANDS, right=False, labels=BAND_LABELS).astype(str)
    fallback = float(t.mean())
    return band.map(t).fillna(fallback).to_numpy()


def irb_capital(pd_: np.ndarray, lgd: np.ndarray, ead: np.ndarray, rho: float, q: float = 0.999) -> float:
    """Basel IRB unexpected-loss capital for retail mortgages: sum of K x EAD."""
    p = np.clip(pd_, 1e-9, 1 - 1e-9)
    stressed = norm.cdf((norm.ppf(p) + np.sqrt(rho) * norm.ppf(q)) / np.sqrt(1 - rho))
    return float(np.sum(lgd * (stressed - p) * ead))


def make_buckets(pd_: np.ndarray, lgd: np.ndarray, ead: np.ndarray) -> pd.DataFrame:
    d = pd.DataFrame({"pd": pd_, "lgd": lgd, "loss_if_default": lgd * ead})
    d["pd_bucket"] = pd.qcut(d.pd.rank(method="first"), PD_BUCKETS, labels=False)
    return (d.groupby(["pd_bucket", "lgd"])
             .agg(n=("pd", "size"), pd=("pd", "mean"), loss_per_default=("loss_if_default", "mean"))
             .reset_index())


def simulate(buckets: pd.DataFrame, rho: float, n_sims: int, rng: np.random.Generator) -> np.ndarray:
    n = buckets.n.to_numpy()
    threshold = norm.ppf(np.clip(buckets.pd.to_numpy(), 1e-9, 1 - 1e-9))
    lpd = buckets.loss_per_default.to_numpy()
    losses = np.empty(n_sims)
    for start in range(0, n_sims, CHUNK):
        size = min(CHUNK, n_sims - start)
        z = rng.standard_normal((size, 1))
        p_cond = norm.cdf((threshold - np.sqrt(rho) * z) / np.sqrt(1 - rho))
        losses[start:start + size] = rng.binomial(n, p_cond) @ lpd
    return losses


def tail_metrics(losses: np.ndarray) -> dict:
    out = {"mean": float(losses.mean())}
    for q in (0.99, 0.999):
        var = float(np.quantile(losses, q))
        out[f"var_{q}"] = var
        out[f"es_{q}"] = float(losses[losses >= var].mean())
    return out


# ---------------------------------------------------------------- main
def main() -> None:
    for d in (TABLES, FIG):
        d.mkdir(parents=True, exist_ok=True)
    loans = duckdb.read_parquet(str(PROCESSED / "stress_loan_pd.parquet")).df()
    lgd_table = pd.read_csv(TABLES / "lgd_by_ltv_band.csv")
    backtest = pd.read_csv(TABLES / "stress_backtest.csv")
    overlay = float(backtest.actual.max() / backtest.fitted.max())

    ead = loans.current_upb.to_numpy()
    balance = ead.sum()
    lgd_lr_now = assign_lgd(loans.est_current_ltv, lgd_table, "long-run")
    lgd_dt_now = assign_lgd(loans.est_current_ltv, lgd_table, "downturn")
    lgd_dt_stress = assign_lgd(loans.ltv_severely_adverse, lgd_table, "downturn")

    # 1. Expected loss by scenario
    pd9_sev = loans.pd_9q_overlay_severely_adverse.to_numpy()
    cases = [
        ("Baseline, 12 months", loans.pd_12m_overlay_baseline.to_numpy(), lgd_lr_now),
        ("Severely adverse, 12 months", loans.pd_12m_overlay_severely_adverse.to_numpy(), lgd_dt_stress),
        ("Severely adverse, 9 quarters", pd9_sev, lgd_dt_stress),
        (f"Severely adverse, 9 quarters + model overlay (x{overlay:.2f})",
         np.clip(pd9_sev * overlay, 0, 1), lgd_dt_stress),
    ]
    el_rows = []
    for name, p, lgd in cases:
        el = float(np.sum(p * lgd * ead))
        el_rows.append({"case": name, "mean_pd_pct": p.mean() * 100,
                        "ead_weighted_lgd_pct": np.average(lgd, weights=ead * p) * 100,
                        "expected_loss_musd": el / 1e6, "loss_rate_pct": el / balance * 100})
    el_table = pd.DataFrame(el_rows)
    el_table.to_csv(TABLES / "portfolio_expected_loss.csv", index=False)

    # 2. Monte Carlo, baseline PIT PDs, downturn LGD
    rng = np.random.default_rng(SEED)
    pd_base = loans.pd_12m_overlay_baseline.to_numpy()
    buckets = make_buckets(pd_base, lgd_dt_now, ead)
    losses = simulate(buckets, RHO, N_SIMS, rng)
    m = tail_metrics(losses)
    el_exact = float(np.sum(pd_base * lgd_dt_now * ead))
    irb = irb_capital(pd_base, lgd_dt_now, ead, RHO)
    severe_12m = el_rows[1]["expected_loss_musd"] * 1e6
    severe_pct = float((losses < severe_12m).mean())

    dist = pd.DataFrame([{
        "rho": RHO, "sims": N_SIMS, "buckets": len(buckets),
        "expected_loss_exact_musd": el_exact / 1e6,
        "mc_mean_musd": m["mean"] / 1e6,
        "var_99_musd": m["var_0.99"] / 1e6, "es_99_musd": m["es_0.99"] / 1e6,
        "var_999_musd": m["var_0.999"] / 1e6, "es_999_musd": m["es_0.999"] / 1e6,
        "mc_unexpected_loss_999_musd": (m["var_0.999"] - m["mean"]) / 1e6,
        "irb_capital_musd": irb / 1e6,
        "irb_capital_pct_balance": irb / balance * 100,
        "severe_12m_loss_percentile": severe_pct,
    }])
    dist.to_csv(TABLES / "portfolio_loss_distribution.csv", index=False)

    # 3. Asset-correlation sensitivity
    sens = []
    for rho in RHO_GRID:
        l_rho = simulate(buckets, rho, 20_000, np.random.default_rng(SEED))
        mt = tail_metrics(l_rho)
        sens.append({"rho": rho, "irb_capital_musd": irb_capital(pd_base, lgd_dt_now, ead, rho) / 1e6,
                     "mc_unexpected_loss_999_musd": (mt["var_0.999"] - mt["mean"]) / 1e6,
                     "mc_es_999_musd": mt["es_0.999"] / 1e6})
    sens = pd.DataFrame(sens)
    sens.to_csv(TABLES / "portfolio_rho_sensitivity.csv", index=False)

    # 4. Figure
    fig, ax = plt.subplots(figsize=(9, 4.6))
    x = losses / 1e6
    cap = np.quantile(x, 0.9995)
    ax.hist(x[x <= cap], bins=120, color=BLUE, alpha=0.85)
    ax.set_yscale("log")
    marks = [(m["mean"] / 1e6, "Expected loss", INK_2, "--"),
             (m["var_0.999"] / 1e6, "VaR 99.9%", INK, "-"),
             (m["es_0.999"] / 1e6, "ES 99.9%", INK, ":"),
             (severe_12m / 1e6, "Fed severely adverse,\n12-month loss", ORANGE, "-")]
    for value, label, color, style in marks:
        if value <= cap * 1.05:
            ax.axvline(value, color=color, linewidth=1.5, linestyle=style)
            ax.text(value, 0.97, f" {label}\n ${value:,.0f}m", transform=ax.get_xaxis_transform(),
                    va="top", fontsize=8, color=color)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(colors=INK_2, labelsize=9)
    ax.set_xlabel("One-year portfolio loss ($ millions)", color=INK_2, fontsize=9)
    ax.set_ylabel("Simulations (log scale)", color=INK_2, fontsize=9)
    ax.set_title("Simulated one-year loss distribution", loc="left", fontsize=12, color=INK, pad=12)
    fig.text(0.01, 0.01, f"{N_SIMS:,} draws, one-factor model, rho = {RHO}, baseline PDs, downturn LGD. "
             f"Portfolio ${balance / 1e9:.1f}bn.", fontsize=8, color=INK_2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(FIG / "portfolio_loss_distribution.png", dpi=200)
    plt.close(fig)

    pd.set_option("display.width", 160)
    print(f"Portfolio: {len(loans):,} loans, ${balance / 1e9:.1f}bn")
    print("\n1. Expected loss by scenario:")
    print(el_table.round(3).to_string(index=False))
    print("\n2. Monte Carlo loss distribution ($m):")
    print(dist.T.round(3).to_string(header=False))
    print(f"\n   The severely adverse 12-month loss sits at the {severe_pct:.2%} point of the simulated "
          f"baseline distribution (about a 1-in-{1 / max(1 - severe_pct, 1e-6):,.0f}-year loss).")
    print("\n3. Asset correlation sensitivity ($m):")
    print(sens.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
