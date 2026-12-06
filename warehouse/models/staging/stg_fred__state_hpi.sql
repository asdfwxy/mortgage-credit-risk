select
    state,
    cast(date as date)   as quarter_start,
    cast(value as double) as hpi
from {{ source('fred', 'state_hpi') }}
