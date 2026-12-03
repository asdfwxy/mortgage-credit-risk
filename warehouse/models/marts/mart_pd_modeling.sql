-- Modeling table: one row per loan-snapshot, origination + behavioural features + target.
-- Macro features (state unemployment, house prices) are added in a later step.
select
    s.loan_id,
    s.snapshot_date,
    year(s.snapshot_date)           as snapshot_year,
    s.default_12m,
    s.default_12m_incl_forbearance,
    -- origination attributes
    o.orig_year,
    o.fico,
    o.orig_ltv,
    o.orig_cltv,
    o.orig_dti,
    o.orig_upb,
    o.orig_interest_rate,
    o.orig_loan_term,
    o.loan_purpose,
    o.occupancy_status,
    o.property_type,
    o.num_units,
    o.num_borrowers,
    o.first_time_homebuyer_flag,
    o.channel,
    o.mi_pct,
    o.property_state,

    -- status at snapshot
    s.current_upb,
    s.loan_age,
    s.current_interest_rate,
    s.eltv,
    s.months_delinquent_at_snapshot,
    s.max_months_delinquent_12m,
    s.ever_modified,
    s.payment_deferral_flag
from {{ ref('int_loan_snapshots') }} s
join {{ ref('stg_freddie__orig') }} o using (loan_id)
where year(s.snapshot_date) >= 2006