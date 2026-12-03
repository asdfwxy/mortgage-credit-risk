-- First default date per loan.
-- Main definition excludes D90+ months that occur under forbearance ('F') or
-- disaster-related delinquency, which are payment pauses rather than credit deterioration.
-- A broader definition that counts them is kept for sensitivity analysis.
with flagged as (
    select
        loan_id,
        period,
        (months_delinquent >= 3
            and coalesce(borrower_assistance_status, '') <> 'F'
            and coalesce(disaster_delinquency_flag, 'N') <> 'Y')
          or is_reo_acquisition
          or zero_balance_code in ('02', '03', '09', '15')     as is_default_strict,
        months_delinquent >= 3
          or is_reo_acquisition
          or zero_balance_code in ('02', '03', '09', '15')     as is_default_broad
    from {{ ref('stg_freddie__perf') }}
),

firsts as (
    select
        loan_id,
        min(case when is_default_strict then period end)     as first_default_date,
        min(case when is_default_broad  then period end)     as first_default_date_incl_forbearance
    from flagged
    group by 1
)

select *
from firsts
where first_default_date_incl_forbearance is not null