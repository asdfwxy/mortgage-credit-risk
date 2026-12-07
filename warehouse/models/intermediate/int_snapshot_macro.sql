-- Macro and collateral features for each loan snapshot.
-- To avoid look-ahead, each series uses the latest value that was already published on
-- the January 1 snapshot date: house prices from Q3 of the prior year, unemployment from
-- November, mortgage rates from December. Loans in PR/GU/VI fall back to national series.
with base as (
    select
        s.loan_id,
        s.snapshot_date,
        s.current_upb,
        o.orig_upb,
        o.orig_ltv,
        o.orig_interest_rate,
        o.property_state,
        make_date(o.orig_year, (o.orig_quarter - 1) * 3 + 1, 1)   as orig_quarter_start,
        (s.snapshot_date - interval 6 month)::date                as hpi_quarter,
        (s.snapshot_date - interval 18 month)::date               as hpi_quarter_lag4,
        (s.snapshot_date - interval 2 month)::date                as ur_month,
        (s.snapshot_date - interval 14 month)::date               as ur_month_lag12,
        (s.snapshot_date - interval 1 month)::date                as rate_month
    from {{ ref('int_loan_snapshots') }} s
    join {{ ref('stg_freddie__orig') }} o using (loan_id)
),

hpi    as (select state, quarter_start, hpi from {{ ref('stg_fred__state_hpi') }}),
us_hpi as (select date as quarter_start, value as hpi from {{ ref('stg_fred__national') }} where series_id = 'USSTHPI'),
ur     as (select state, month, unemployment_rate from {{ ref('stg_fred__state_unemployment') }}),
us_ur  as (select date as month, value as unemployment_rate from {{ ref('stg_fred__national') }} where series_id = 'UNRATE'),
rates  as (
    select date_trunc('month', date)::date as month, avg(value) as mortgage_rate_30y
    from {{ ref('stg_fred__national') }}
    where series_id = 'MORTGAGE30US'
    group by 1
),
orig_rates as (
    -- average market rate in the origination quarter, for spread at origination (SATO)
    select date_trunc('quarter', date)::date as quarter_start, avg(value) as market_rate_at_orig
    from {{ ref('stg_fred__national') }}
    where series_id = 'MORTGAGE30US'
    group by 1
),

joined as (
    select
        b.loan_id,
        b.snapshot_date,
        b.orig_ltv,
        b.current_upb,
        b.orig_upb,
        b.orig_interest_rate,
        q.market_rate_at_orig,
        coalesce(h0.hpi, u0.hpi)                                  as hpi_at_orig,
        coalesce(h1.hpi, u1.hpi)                                  as hpi_at_snapshot,
        coalesce(h2.hpi, u2.hpi)                                  as hpi_year_before,
        coalesce(r0.unemployment_rate, n0.unemployment_rate)      as unemployment_rate,
        coalesce(r1.unemployment_rate, n1.unemployment_rate)      as unemployment_rate_year_before,
        m.mortgage_rate_30y
    from base b
    left join hpi        h0 on h0.state = b.property_state and h0.quarter_start = b.orig_quarter_start
    left join us_hpi     u0 on u0.quarter_start = b.orig_quarter_start
    left join hpi        h1 on h1.state = b.property_state and h1.quarter_start = b.hpi_quarter
    left join us_hpi     u1 on u1.quarter_start = b.hpi_quarter
    left join hpi        h2 on h2.state = b.property_state and h2.quarter_start = b.hpi_quarter_lag4
    left join us_hpi     u2 on u2.quarter_start = b.hpi_quarter_lag4
    left join ur         r0 on r0.state = b.property_state and r0.month = b.ur_month
    left join us_ur      n0 on n0.month = b.ur_month
    left join ur         r1 on r1.state = b.property_state and r1.month = b.ur_month_lag12
    left join us_ur      n1 on n1.month = b.ur_month_lag12
    left join rates      m  on m.month = b.rate_month
    left join orig_rates q  on q.quarter_start = b.orig_quarter_start
)

select
    loan_id,
    snapshot_date,
    orig_ltv,
    hpi_at_orig,
    hpi_at_snapshot,
    round(orig_ltv * (current_upb / orig_upb) * (hpi_at_orig / hpi_at_snapshot), 1) as est_current_ltv,
    round((hpi_at_snapshot / hpi_at_orig - 1) * 100, 2)        as hpi_change_since_orig_pct,
    round((hpi_at_snapshot / hpi_year_before - 1) * 100, 2)    as hpi_yoy_pct,
    unemployment_rate,
    round(unemployment_rate - unemployment_rate_year_before, 2) as unemployment_change_12m,
    round(mortgage_rate_30y, 3)                                as mortgage_rate_30y,
    round(orig_interest_rate - market_rate_at_orig, 3)         as sato
from joined