select
    series_id,
    cast(date as date)   as date,
    cast(value as double) as value
from {{ source('fred', 'national_macro') }}
