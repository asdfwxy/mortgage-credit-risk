-- One row per loan. Column positions follow the Freddie Mac SFLLD file layout.
-- Freddie codes "not available" as 9 / 99 / 999 / 9999; these become NULL here.
with src as (
    select * from {{ source('freddie', 'orig') }}
),

typed as (
    select
        column19                                            as loan_id,
        2000 + cast(substr(column19, 2, 2) as integer)      as orig_year,
        cast(substr(column19, 5, 1) as integer)             as orig_quarter,
        try_cast(column00 as integer)                       as fico_raw,
        try_strptime(column01 || '01', '%Y%m%d')::date      as first_payment_date,
        nullif(column02, '9')                               as first_time_homebuyer_flag,
        try_strptime(column03 || '01', '%Y%m%d')::date      as maturity_date,
        column04                                            as msa,
        nullif(try_cast(column05 as integer), 999)          as mi_pct,
        nullif(try_cast(column06 as integer), 99)           as num_units,
        nullif(column07, '9')                               as occupancy_status,
        nullif(try_cast(column08 as integer), 999)          as orig_cltv,
        nullif(try_cast(column09 as integer), 999)          as orig_dti,
        try_cast(column10 as double)                        as orig_upb,
        nullif(try_cast(column11 as integer), 999)          as orig_ltv,
        try_cast(column12 as double)                        as orig_interest_rate,
        nullif(column13, '9')                               as channel,
        column14                                            as prepayment_penalty_flag,
        column15                                            as amortization_type,
        column16                                            as property_state,
        nullif(column17, '99')                              as property_type,
        column18                                            as postal_code,
        nullif(column20, '9')                               as loan_purpose,
        try_cast(column21 as integer)                       as orig_loan_term,
        nullif(try_cast(column22 as integer), 99)           as num_borrowers,
        column23                                            as seller_name,
        column24                                            as super_conforming_flag,
        column25                                            as pre_harp_loan_id,
        column26                                            as special_eligibility_program,
        column27                                            as harp_indicator,
        nullif(column28, '9')                               as property_valuation_method,
        column29                                            as interest_only_flag,
        nullif(try_cast(column30 as integer), 9999)         as vantage_score_4
    from src
)

select
    * exclude (fico_raw),
    case when fico_raw between 300 and 850 then fico_raw end as fico
from typed