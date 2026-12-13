"""Look at loss fields for liquidated loans: staging values and the raw file columns."""
import duckdb

con = duckdb.connect("data/warehouse.duckdb", read_only=True)

print("1. Loss severity in mart_lgd before clipping (liquidated loans):")
print(con.execute("""
    select count(*) as liquidated,
           count(loss_severity) as with_severity,
           round(min(loss_severity), 3) as min,
           round(quantile_cont(loss_severity, 0.5), 3) as median,
           round(max(loss_severity), 3) as max,
           round(avg(case when loss_severity < 0 then 1.0 else 0 end), 3) as share_negative
    from mart_lgd where outcome = 'liquidated'
""").df().to_string(index=False))

print("\n2. Staging loss fields on the disposition record of five REO sales (code 09):")
print(con.execute("""
    select loan_id, period, zero_balance_code, current_upb, zero_balance_removal_upb,
           actual_loss, net_sales_proceeds, mi_recoveries, non_mi_recoveries, total_expenses,
           delinquent_accrued_interest
    from stg_freddie__perf
    where zero_balance_code = '09'
    order by loan_id limit 5
""").df().to_string(index=False))

print("\n3. Raw file: every column of three REO disposition rows (2007 vintage):")
raw = con.execute("""
    select * from read_csv('data/raw/freddie/sample_perf_2007.txt', delim='|', header=false, all_varchar=true)
    where column08 = '09' limit 3
""").df()
print(raw.T.to_string())