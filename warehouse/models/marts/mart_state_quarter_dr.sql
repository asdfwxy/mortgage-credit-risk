-- Quarterly default rate by state, for the stress-testing satellite model.
-- At risk: loans performing (under 90 days past due, never defaulted) at the start of the quarter.
-- Default: first default (main definition, forbearance excluded) within the next three months.
-- Average loan age is kept as a portfolio-composition control (default risk rises with seasoning).
with quarter_starts as (
    select
        p.loan_id,
        p.period                    as quarter_start,
        p.loan_age,
        o.property_state            as state
    from {{ ref('stg_freddie__perf') }} p
    join {{ ref('stg_freddie__orig') }} o using (loan_id)
    where month(p.period) in (1, 4, 7, 10)
      and p.months_delinquent between 0 and 2
      and p.current_upb > 0
),

cutoff as (
    select max(period) as last_period from {{ ref('stg_freddie__perf') }}
),

at_risk as (
    select
        q.state,
        q.quarter_start,
        q.loan_age,
        case
            when d.first_default_date >  q.quarter_start
             and d.first_default_date <= q.quarter_start + interval 3 month
            then 1 else 0
        end as defaulted
    from quarter_starts q
    left join {{ ref('int_default_events') }} d using (loan_id)
    cross join cutoff c
    where (d.first_default_date is null or d.first_default_date > q.quarter_start)
      and q.quarter_start + interval 3 month <= c.last_period
)

select
    state,
    quarter_start,
    count(*)                       as loans_at_risk,
    sum(defaulted)                 as defaults,
    sum(defaulted) / count(*)      as default_rate,
    avg(loan_age) / 12.0           as avg_loan_age_years
from at_risk
group by 1, 2
