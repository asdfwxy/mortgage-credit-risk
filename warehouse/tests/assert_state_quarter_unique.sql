select state, quarter_start, count(*) as n
from {{ ref('mart_state_quarter_dr') }}
group by 1, 2
having count(*) > 1