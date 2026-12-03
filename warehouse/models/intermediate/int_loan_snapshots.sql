-- One row per performing loan per January snapshot, with 12-month forward default flags.
-- Behavioural features use only information available at the snapshot date (no look-ahead).
with perf as (
    select
        loan_id, period, months_delinquent, current_upb, loan_age,
        current_interest_rate, eltv, modification_flag, payment_deferral_flag
    from {{ ref('stg_freddie__perf') }}
),

history as (
    select
        *,
        max(months_delinquent) over (
            partition by loan_id order by period
            rows between 12 preceding and 1 preceding
        ) as max_months_delinquent_12m,
        max(case when modification_flag = 'Y' then 1 else 0 end) over (
            partition by loan_id order by period
            rows between unbounded preceding and current row
        ) as ever_modified
    from perf
),

cutoff as (
    select max(period) as last_period from perf
)

select
    h.loan_id,
    h.period                                    as snapshot_date,
    h.current_upb,
    h.loan_age,
    h.current_interest_rate,
    h.eltv,
    h.months_delinquent                         as months_delinquent_at_snapshot,
    coalesce(h.max_months_delinquent_12m, 0)    as max_months_delinquent_12m,
    h.ever_modified,
    h.payment_deferral_flag,
    case
        when d.first_default_date >  h.period
         and d.first_default_date <= h.period + interval 12 month
        then 1 else 0
    end                                         as default_12m,
    case
        when d.first_default_date_incl_forbearance >  h.period
         and d.first_default_date_incl_forbearance <= h.period + interval 12 month
        then 1 else 0
    end                                         as default_12m_incl_forbearance
from history h
left join {{ ref('int_default_events') }} d using (loan_id)
cross join cutoff c
where month(h.period) = 1
  and h.months_delinquent between 0 and 2          -- performing at snapshot
  and h.current_upb > 0
  and (d.first_default_date is null or d.first_default_date > h.period)
  and h.period + interval 12 month <= c.last_period  -- full 12-month outcome window