select
    state,
    cast(date as date)   as month,
    cast(value as double) as unemployment_rate
from {{ source('fred', 'state_unemployment') }}
