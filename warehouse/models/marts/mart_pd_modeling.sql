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
        coalesce(o.harp_indicator, 'N')                       as harp_indicator,
    case
        when o.orig_dti is not null       then 'Reported'
        when o.harp_indicator = 'Y'       then 'Missing - HARP'
        else 'Missing - unknown or >65'
    end                                                   as dti_status,
    o.property_state,

    -- status at snapshot
    s.current_upb,
    s.loan_age,
    s.current_interest_rate,
    s.eltv,
    s.months_delinquent_at_snapshot,
    s.max_months_delinquent_12m,
    s.ever_modified,
    s.payment_deferral_flag,
    -- collateral and macro (as known on the snapshot date)
    m.est_current_ltv,
    m.hpi_change_since_orig_pct,
    m.hpi_yoy_pct,
    m.unemployment_rate,
    m.unemployment_change_12m,
    m.mortgage_rate_30y,
    m.sato,
    round(s.current_interest_rate - m.mortgage_rate_30y, 3) as rate_spread
from {{ ref('int_loan_snapshots') }} s
join {{ ref('int_snapshot_macro') }} m using (loan_id, snapshot_date)
join {{ ref('stg_freddie__orig') }} o using (loan_id)
where year(s.snapshot_date) >= 2006