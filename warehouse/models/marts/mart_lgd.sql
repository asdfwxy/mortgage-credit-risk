-- One row per default that the PD model predicts: each loan-snapshot with default_12m = 1.
-- Adds how the default was resolved and, for liquidations, the realised loss.
--   liquidated            third-party sale, short sale, REO disposition, non-performing note sale
--   resolved_without_loss prepaid / paid off after curing, or sold as a re-performing loan
--   other                 repurchase or other removal
--   open                  no zero-balance event yet (recent defaults still in workout)
-- Loss severity = realised loss / balance removed at disposition.
-- Sign convention in this release (checked by rebuilding the loss from its parts):
--   actual_loss = removal UPB + delinquent interest + expenses - |recoveries|, positive = loss;
--   net sales proceeds and MI / non-MI recoveries are reported as negative numbers.
-- Dispositions with under $1,000 removed are dropped: a tiny denominator gives absurd ratios.
with defaults as (
    select
        s.loan_id,
        s.snapshot_date,
        m.est_current_ltv,
        d.first_default_date
    from {{ ref('int_loan_snapshots') }} s
    join {{ ref('int_snapshot_macro') }} m using (loan_id, snapshot_date)
    join {{ ref('int_default_events') }} d using (loan_id)
    where s.default_12m = 1
),

final_record as (
    select
        loan_id,
        zero_balance_code,
        zero_balance_date,
        zero_balance_removal_upb,
        actual_loss
    from {{ ref('stg_freddie__perf') }}
    where zero_balance_code is not null
    qualify row_number() over (partition by loan_id order by period desc) = 1
)

select
    d.loan_id,
    d.snapshot_date,
    d.first_default_date,
    d.est_current_ltv,
    o.property_state,
    o.mi_pct,
    f.zero_balance_code,
    f.zero_balance_date,
    f.zero_balance_removal_upb,
    case
        when f.zero_balance_code in ('02', '03', '09', '15') then 'liquidated'
        when f.zero_balance_code in ('01', '16')             then 'resolved_without_loss'
        when f.zero_balance_code is not null                 then 'other'
        else 'open'
    end                                                       as outcome,
    case
        when f.zero_balance_code in ('02', '03', '09', '15')
         and f.actual_loss is not null
         and f.zero_balance_removal_upb >= 1000
        then f.actual_loss / f.zero_balance_removal_upb
    end                                                       as loss_severity
from defaults d
join {{ ref('stg_freddie__orig') }} o using (loan_id)
left join final_record f using (loan_id)
