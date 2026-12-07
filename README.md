# Mortgage Credit Risk: PD Modeling, Validation & Stress Testing

[![dbt build](https://github.com/asdfwxy/mortgage-credit-risk/actions/workflows/dbt.yml/badge.svg)](https://github.com/asdfwxy/mortgage-credit-risk/actions/workflows/dbt.yml)

A bank-style credit risk workflow on **900,000 Freddie Mac mortgages (2005–2022 vintages)
and 56 million monthly performance records**: a dbt + DuckDB data pipeline, a 12-month
probability-of-default (PD) model, an independent validation in the style of the Federal
Reserve's SR 11-7 guidance, and loss projections under the Fed's stress scenarios.

![12-month default rate by year](reports/figures/default_rate_by_year.png)

**Default rates peaked at 4.1% in 2009.** In 2020, counting every 90-day delinquency as a
default would suggest a second crisis (3.9%). Most of those borrowers were in COVID
forbearance, a sanctioned payment pause, and resumed paying. Excluding forbearance and
disaster-related delinquency gives 0.36%, so the model learns credit risk rather than
policy relief.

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
               typed,         default events,    mart_pd_modeling
               missing        January loan       (4.27M loan-snapshots,
               codes → NULL   snapshots, macro   one row per loan per year)
                              features
```

| Layer | Models |
| --- | --- |
| Staging | `stg_freddie__orig`, `stg_freddie__perf`, `stg_fred__state_hpi`, `stg_fred__state_unemployment`, `stg_fred__national` |
| Intermediate | `int_default_events`, `int_loan_snapshots`, `int_snapshot_macro` |
| Marts | `mart_pd_modeling` |

- **27 dbt data tests** cover key uniqueness, referential integrity between performance and origination records, one row per loan per month and per snapshot, valid target values, and complete macro coverage.
- **Continuous integration:** GitHub Actions runs the full `dbt build` on every push. Because the real data cannot be committed, CI uses a synthetic dataset in the identical file layout (`scripts/make_fixture_data.py`). It includes performing, prepaid, defaulted, forbearance and missing-value cases.

## Modeling sample and default definition

| Element | Definition |
| --- | --- |
| Observation point | Every January 1, 2006–2025, for each loan that is performing (less than 90 days past due) and has not previously defaulted |
| Default event | First month with 90+ days past due, REO acquisition, or a credit-related zero balance (third-party sale, short sale, REO disposition, non-performing note sale) |
| Target `default_12m` | Default within the 12 months after the observation point |
| Exclusions | Delinquency while in forbearance or flagged as disaster-related; snapshots without a full 12-month outcome window |
| Sensitivity target | `default_12m_incl_forbearance` keeps the broader definition for comparison |

Result: **4.27 million loan-snapshots and about 37,000 defaults** (0.88% overall).

## Features without look-ahead

Each macro series uses the latest value already published on the January 1 snapshot date.

| Feature | Construction | Timing |
| --- | --- | --- |
| Estimated current LTV | Original LTV × amortized balance ÷ original balance × state HPI at origination ÷ state HPI now | HPI from Q3 of the prior year |
| House price change | State HPI change since origination and over the past year | Q3 of the prior year |
| Unemployment | State rate and 12-month change | November of the prior year |
| Rate spread | Loan rate minus the 30-year mortgage rate, a refinancing-incentive measure | December of the prior year |
| Payment history | Worst delinquency in the prior 12 months, ever modified | Up to the snapshot month |

**Check against Freddie Mac's own estimate.** Freddie Mac publishes an estimated LTV only from 2018 onward, too late for the training years. Where both exist, the estimated current LTV built here correlates **0.94–0.98** with Freddie Mac's figure each year.

## Exploratory findings

![Default rate by risk driver](reports/figures/risk_driver_bands.png)

- **Each driver moves default risk in one direction.** Default rates run about 21× higher for FICO below 620 than above 780, about 15× higher for loans worth less than their balance (current LTV 100+) than for LTV below 60, and about 5× higher for DTI above 45 than below 20.
- **Current LTV matters more than original LTV.** House price moves after origination are what push borrowers underwater.

![Cumulative default by vintage](reports/figures/vintage_default_curves.png)

- **Vintage drives outcomes.** Within ten years, 13.7% of 2006 loans and 15.8% of 2007 loans had defaulted. The 2012 vintage reached 2.0%. Even through COVID, the 2019 vintage tracks 2012 closely once forbearance is excluded.

**Missing DTI has two meanings.** 13.6% of snapshots have no DTI. 96% of these are HARP refinances, which did not require income re-verification. They default *less* than average (0.68% vs 0.90%) because HARP required 12 months of on-time payments. The remainder (DTI above 65% or unknown) default at 2.55%. The two groups are kept separate, and the HARP flag is a model feature: without it, HARP borrowers' high LTVs would overstate their risk.

## Reproduce

```bash
# 1. Environment (Python 3.12)
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 2. Data
#    Freddie Mac: register at Clarity Data Intelligence, download sample_2005.zip ... sample_2022.zip
#    into data/raw/freddie/ and unzip them there.
python scripts/download_fred.py

# 3. Build and test the warehouse
cd warehouse && dbt build && cd ..

# 4. Exploratory figures
python src/eda.py
```

## Repository structure

```
mortgage-credit-risk/
├── .github/workflows/dbt.yml      # CI: dbt build on synthetic fixture data
├── scripts/
│   ├── check_freddie.py           # row and column checks on the raw files
│   ├── download_fred.py           # FRED macro series
│   └── make_fixture_data.py       # synthetic Freddie-format data for CI
├── warehouse/                     # dbt project (staging → intermediate → marts)
├── src/
│   └── eda.py                     # exploratory figures
└── reports/figures/
```

## Data use

Loan data © Freddie Mac, used under the [Single-Family Loan-Level Dataset terms](https://capitalmarkets.freddiemac.com/crt/docs/pdfs/fre_terms_conditions_sflld.pdf). Only aggregated statistics and figures are published here.
