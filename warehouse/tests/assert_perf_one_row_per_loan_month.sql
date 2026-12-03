select loan_id, period, count(*) as n
from {{ ref('stg_freddie__perf') }}
group by 1, 2
having count(*) > 1
