-- One row per loan per reporting month. Keeps the fields needed for
-- default flags (delinquency, zero balance) and loss given default (recoveries, expenses).
with src as (
    select * from {{ source('freddie', 'perf') }}
)

select
    column00                                            as loan_id,
    try_strptime(column01 || '01', '%Y%m%d')::date      as period,
    try_cast(column02 as double)                        as current_upb,
    column03                                            as delinquency_status_raw,
    try_cast(column03 as integer)                       as months_delinquent,  -- NULL for 'RA' (REO acquisition)
    column03 = 'RA'                                     as is_reo_acquisition,
    try_cast(column04 as integer)                       as loan_age,
    try_cast(column05 as integer)                       as remaining_months,
    column07                                            as modification_flag,
    nullif(column08, '')                                as zero_balance_code,
    try_strptime(column09 || '01', '%Y%m%d')::date      as zero_balance_date,
    try_cast(column10 as double)                        as current_interest_rate,
    try_cast(column13 as double)                        as mi_recoveries,
    try_cast(column14 as double)                        as net_sales_proceeds,  -- 'C'/'U' codes become NULL
    try_cast(column15 as double)                        as non_mi_recoveries,
    try_cast(column16 as double)                        as total_expenses,
    try_cast(column21 as double)                        as actual_loss,
    column24                                            as payment_deferral_flag,
    nullif(try_cast(column25 as integer), 999)          as eltv,
    try_cast(column26 as double)                        as zero_balance_removal_upb,
    try_cast(column27 as double)                        as delinquent_accrued_interest,
    column28                                            as disaster_delinquency_flag,
    column29                                            as borrower_assistance_status
from src
