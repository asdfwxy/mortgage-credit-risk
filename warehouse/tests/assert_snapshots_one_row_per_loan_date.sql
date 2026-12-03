select loan_id, snapshot_date, count(*) as n
from {{ ref('int_loan_snapshots') }}
group by 1, 2
having count(*) > 1