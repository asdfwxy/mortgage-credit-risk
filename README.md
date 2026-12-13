# Mortgage Credit Risk: PD Modeling, Validation & Stress Testing

[![dbt build](https://github.com/asdfwxy/mortgage-credit-risk/actions/workflows/dbt.yml/badge.svg)](https://github.com/asdfwxy/mortgage-credit-risk/actions/workflows/dbt.yml)

A bank-style credit risk workflow on **900,000 Freddie Mac mortgages (2005–2022 vintages)
and 56 million monthly performance records**:

1. a dbt + DuckDB data pipeline,
2. a 12-month probability-of-default (PD) scorecard with a machine-learning challenger,
3. an independent validation in the style of the Federal Reserve's SR 11-7 guidance,
4. loss and capital projections under the Fed's 2026 stress scenarios.

![12-month default rate by year](reports/figures/default_rate_by_year.png)

**Default rates peaked at 4.1% in 2009.** In 2020, counting every 90-day delinquency as a
default would suggest a second crisis (3.9%). Most of those borrowers were in COVID
forbearance, a sanctioned payment pause, and resumed paying. Excluding forbearance and
disaster-related delinquency gives 0.36%, so the model learns credit risk rather than
policy relief.

## Key results

| Area | Result |
| --- | --- |
| Champion PD model | Segmented logit scorecard (current / 30–59 days late), 21 WoE variables, all coefficients in the expected direction, VIF ≤ 1.34 |
| Discrimination | Gini 0.80 training, 0.73 out of sample (2017–18), 0.70 out of time (2019–25) |
| Challenger | Monotone-constrained XGBoost, out-of-time Gini 0.74; gap to champion stable at about 0.04 |
| Calibration | Over-predicts out of time (predicted / actual 1.53), driven by crisis years in training; January 2025 portfolio 0.51% predicted vs 0.50% actual |
| Stress test | Fed 2026 severely adverse: 9-quarter cumulative default 4.80% (baseline 1.31%) |
| Expected loss | Severely adverse 9 quarters: $681m, 1.51% of a $45.1bn portfolio ($861m with model overlay) |
| Capital | Monte Carlo 99.9% unexpected loss $477m vs Basel IRB formula $479m |

The full write-up, with a findings register and remediation plan, is in the
**model validation report**.

---

## Data

| Source | Content | Use |
| --- | --- | --- |
| [Freddie Mac Single-Family Loan-Level Dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset) | 50,000-loan random sample per vintage, 2005–2022: origination attributes (31 fields) and monthly performance (35 fields) | Loan features, default and loss outcomes |
| [FRED](https://fred.stlouisfed.org) | FHFA state house price indices, state unemployment rates, 30-year mortgage rate | Current LTV, macro features, stress testing |
| [Federal Reserve stress test scenarios](https://www.federalreserve.gov/publications/2026-stress-test-scenarios.htm) | Baseline and severely adverse macro paths | Scenario projections |

Freddie Mac's terms prohibit redistributing the loan data, so it is not in this repository.
Download instructions are under [Reproduce](#reproduce).

## Pipeline

```
data/raw  ──►  staging  ──►  intermediate  ──►  marts
               typed,         default events,    mart_pd_modeling       (PD model)
               missing        January loan       mart_state_quarter_dr  (stress satellite)
               codes → NULL   snapshots, macro   mart_lgd               (loss given default)
                              features
```

| Layer | Models |
| --- | --- |
| Staging | `stg_freddie__orig`, `stg_freddie__perf`, `stg_fred__state_hpi`, `stg_fred__state_unemployment`, `stg_fred__national` |
| Intermediate | `int_default_events`, `int_loan_snapshots`, `int_snapshot_macro` |
| Marts | `mart_pd_modeling` (4.27M loan-snapshots), `mart_state_quarter_dr` (default rate by state × quarter), `mart_lgd` (one row per default with its loss outcome) |

- **19 dbt data tests** across 11 models cover key uniqueness, referential integrity between performance and origination records, one row per loan per month, per snapshot and per state-quarter, valid target values, and complete macro coverage.
- **Unit tests:** 11 pytest tests for the validation metrics (AUC, KS, PSI, calibration, Hosmer–Lemeshow, rank ordering).
- **Continuous integration:** GitHub Actions runs the unit tests and the full `dbt build` on every push. Because the real data cannot be committed, CI uses a synthetic dataset in the identical file layout (`scripts/make_fixture_data.py`). It includes performing, prepaid, defaulted, forbearance and missing-value cases.

## Modeling sample and default definition

| Element | Definition |
| --- | --- |
| Observation point | Every January 1, 2006–2025, for each loan that is performing (less than 90 days past due) and has not previously defaulted |
| Default event | First month with 90+ days past due, REO acquisition, or a credit-related zero balance (third-party sale, short sale, REO disposition, non-performing note sale) |
| Target `default_12m` | Default within the 12 months after the observation point |
| Exclusions | Delinquency while in forbearance or flagged as disaster-related; snapshots without a full 12-month outcome window |
| Sensitivity target | `default_12m_incl_forbearance` keeps the broader definition for comparison |

Result: **4.27 million loan-snapshots and about 37,000 defaults** (0.88% overall).

| Sample | Snapshot years | Use |
| --- | --- | --- |
| Training | 2006–2016 | Binning and fitting; 20% of loans held out (by loan ID) for model selection |
| Out of sample (OOS) | 2017–2018 | First unseen-period test |
| Out of time (OOT) | 2019–2025 | Final test, including COVID |

## Features without look-ahead

Each macro series uses the latest value already published on the January 1 snapshot date.

| Feature | Construction | Timing |
| --- | --- | --- |
| Estimated current LTV | Original LTV × amortized balance ÷ original balance × state HPI at origination ÷ state HPI now | HPI from Q3 of the prior year |
| House price change | State HPI change since origination and over the past year | Q3 of the prior year |
| Unemployment | State rate and 12-month change | November of the prior year |
| Rate spread | Loan rate minus the 30-year mortgage rate, a refinancing-incentive measure | December of the prior year |
| Spread at origination (SATO) | Loan rate minus the 30-year mortgage rate when the loan was made, a borrower-quality signal | Origination month |
| Payment history | Worst delinquency in the prior 12 months, ever modified | Up to the snapshot month |

**Check against Freddie Mac's own estimate.** Freddie Mac publishes an estimated LTV only from 2018 onward, too late for the training years. Where both exist, the estimated current LTV built here correlates **0.94–0.98** with Freddie Mac's figure each year.

## Exploratory findings

![Default rate by risk driver](reports/figures/risk_driver_bands.png)

- **Each driver moves default risk in one direction.** Default rates run about 21× higher for FICO below 620 than above 780, about 15× higher for loans worth less than their balance (current LTV 100+) than for LTV below 60, and about 5× higher for DTI above 45 than below 20.
- **Current LTV matters more than original LTV.** House price moves after origination are what push borrowers underwater.

![Cumulative default by vintage](reports/figures/vintage_default_curves.png)

- **Vintage drives outcomes.** Within ten years, 13.7% of 2006 loans and 15.8% of 2007 loans had defaulted. The 2012 vintage reached 2.0%. Even through COVID, the 2019 vintage tracks 2012 closely once forbearance is excluded.

**Missing DTI has two meanings.** 13.6% of snapshots have no DTI. 96% of these are HARP refinances, which did not require income re-verification. They default *less* than average (0.68% vs 0.90%) because HARP required 12 months of on-time payments. The remainder (DTI above 65% or unknown) default at 2.55%. The two groups are kept separate, and the HARP flag is a model feature: without it, HARP borrowers' high LTVs would overstate their risk.

## PD model

**Champion: segmented logit scorecard.** Variables are binned with monotonic weight of evidence (`optbinning`) and kept only if information value, sign and VIF all pass. Two scorecards are fitted: loans current at the snapshot (11 variables) and loans 30–59 days late (10 variables; FICO adds nothing once a loan is already late). Scores use a points scale of 600 at 50:1 odds, 20 points to double the odds.

- The note rate has the highest information value (1.14), but mostly as a proxy for origination era. The rate spread at origination (SATO, IV 0.21) keeps the borrower-quality signal and is used instead.
- Mortgage insurance coverage was dropped because its coefficient flipped sign.

**Challenger: XGBoost** with monotone constraints on every variable whose direction is known, tuned with Optuna, explained with SHAP.

**Model comparison** (same variables, out-of-time Gini):

| Model | OOT Gini | Note |
| --- | --- | --- |
| Logit scorecard, single | 0.697 | Starting point |
| Logit + interaction terms | 0.703 | |
| Neural network (MLP) | 0.707 | |
| Histogram gradient boosting | 0.720 | |
| Random forest, monotone + isotonic calibration | 0.733 | Unconstrained version scores 0.742 but has 9 wrong-direction effects and predicts 2× the actual default rate |
| **Logit, segmented (champion)** | **0.702** | Transparent, stable, carries macro stress through cleanly |
| **XGBoost, tuned + extra variables (challenger)** | **0.738** | Benchmark |

Finer bins and regularization did not help the logit: finer bins improved the random hold-out but lowered out-of-time Gini. A random loan-level hold-out shares the training years, so it cannot detect overfitting to an era.

## Validation

| Test | Champion | Assessment |
| --- | --- | --- |
| Gini, train / OOS / OOT | 0.799 / 0.734 / 0.702 | Strong; the OOT drop is concentrated in 2020 (Gini 0.571) |
| Gini within segments, OOT | Current 0.525, late 0.306 | Late scorecard is weak (small training sample) |
| Rank ordering | Monotonic in all samples | Pass |
| Calibration, predicted / actual | OOS 1.49, OOT 1.53 | Conservative; same bias in the challenger (1.37), so it comes from the training period |
| PSI of predicted PD | OOS 0.21, OOT 0.35 | Shift driven by house price growth, a channel coding change and an aging book |

Overall rating: **fit for purpose, with conditions**. Hosmer–Lemeshow rejects in every sample, including training; at 1.9 million observations it is not informative, so decile binomial tests and predicted / actual ratios are used instead.

## Stress testing and losses

**Satellite model.** A binomial GLM on state × quarter default rates (state fixed effects, clustered standard errors) links defaults to unemployment (same quarter, odds ratio 1.19 per point) and house price growth (two-quarter lag). Re-estimated without 2009–2010, it still predicts a 3.5% peak for those years against 4.75% actual; the shortfall sets a ×1.28 model overlay. Scenario paths hold loan age at the jump-off level and map the Fed's house price index to the FHFA index the model was fitted on.

![Stressed default paths](reports/figures/stress_default_paths.png)

| Scenario | Peak annualized default | 9-quarter cumulative default |
| --- | --- | --- |
| Baseline | 0.61% | 1.31% |
| Severely adverse | 3.35% | 4.80% |

Stressed rates are passed to each loan by a constant log-odds shift, which keeps the scorecard's ranking. Collateral revaluation alone explains only 23% of the 12-month severe stress; the rest comes through unemployment, which the scorecard cannot see.

**Loss given default** = probability of liquidation × loss severity, by current LTV band. Long-run LGD runs from 8.6% (LTV < 60) to 32.5% (LTV 120+); downturn LGD (2008–2011 defaults) from 15.3% to 36.7%.

| Case | Expected loss | Share of balance |
| --- | --- | --- |
| Baseline, 12 months | $50m | 0.11% |
| Severely adverse, 12 months | $187m | 0.41% |
| Severely adverse, 9 quarters | $681m | 1.51% |
| Severely adverse, 9 quarters + overlay | $861m | 1.91% |

![Portfolio loss distribution](reports/figures/portfolio_loss_distribution.png)

**Capital.** A one-factor Vasicek Monte Carlo (asset correlation 0.15, 100,000 draws) gives VaR 99.9% of $548m and unexpected loss of $477m, matching the Basel IRB formula ($479m, 1.06% of balance). The severe 12-month loss sits at about the 95th percentile, roughly a 1-in-20-year outcome. Asset correlation is the largest assumption: IRB capital ranges from $178m at 0.05 to $1,023m at 0.30.

## Reproduce

```bash
# 1. Environment (Python 3.12; on macOS XGBoost needs `brew install libomp`)
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Data
#    Freddie Mac: register at Clarity Data Intelligence, download sample_2005.zip ... sample_2022.zip
#    into data/raw/freddie/ and unzip them there.
python scripts/download_fred.py
python scripts/download_fed_scenarios.py

# 3. Build and test the warehouse
cd warehouse && dbt build --profiles-dir . && cd ..
pytest tests

# 4. Exploratory figures
python src/eda.py

# 5. PD models
python -m src.pd_model.champion            # champion scorecards
python -m src.pd_model.challenger_model    # XGBoost challenger

# 6. Validation
python -m src.validation.run_validation

# 7. Stress testing and losses (in this order)
python -m src.stress.satellite
python -m src.stress.loan_level
python -m src.stress.lgd
python -m src.stress.portfolio_loss
```

Optional: the benchmarking scripts `src.pd_model.model_comparison`, `rf_fair`, `xgb_improve` and `logit_improve` reproduce the model comparison (`xgb_improve` tuning takes about 3 hours).

## Repository structure

```
mortgage-credit-risk/
├── .github/workflows/dbt.yml      # CI: unit tests + dbt build on synthetic fixture data
├── scripts/
│   ├── check_freddie.py           # row and column checks on the raw files
│   ├── download_fred.py           # FRED macro series
│   ├── download_fed_scenarios.py  # Fed 2026 stress scenarios
│   ├── inspect_losses.py          # checks of the loss fields used for LGD
│   └── make_fixture_data.py       # synthetic Freddie-format data for CI
├── warehouse/                     # dbt project (staging → intermediate → marts)
├── src/
│   ├── eda.py                     # exploratory figures
│   ├── pd_model/                  # binning, champion scorecard, challenger, benchmarks
│   ├── validation/                # metric library and validation run
│   └── stress/                    # satellite model, loan-level stress, LGD, portfolio loss
├── tests/test_metrics.py          # unit tests for the validation metrics
└── reports/figures/
```

## Data use

Loan data © Freddie Mac, used under the [Single-Family Loan-Level Dataset terms](https://capitalmarkets.freddiemac.com/crt/docs/pdfs/fre_terms_conditions_sflld.pdf). Only aggregated statistics and figures are published here.
