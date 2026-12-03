"""Sanity-check the Freddie Mac sample files: row counts and column counts per vintage."""
from pathlib import Path
import duckdb

RAW = Path("data/raw/freddie")
con = duckdb.connect()

def profile(path: Path):
    rel = con.execute(f"""
        select count(*) as n_rows
        from read_csv('{path}', delim='|', header=false, all_varchar=true)
    """).fetchall()[0][0]
    n_cols = len(con.execute(f"""
        select * from read_csv('{path}', delim='|', header=false, all_varchar=true) limit 1
    """).description)
    return rel, n_cols

print(f"{'year':<6}{'orig_rows':>12}{'orig_cols':>11}{'perf_rows':>14}{'perf_cols':>11}")
for orig in sorted(RAW.glob("sample_orig_*.txt")):
    year = orig.stem.split("_")[-1]
    perf = RAW / f"sample_perf_{year}.txt"
    o_rows, o_cols = profile(orig)
    p_rows, p_cols = profile(perf) if perf.exists() else (0, 0)
    print(f"{year:<6}{o_rows:>12,}{o_cols:>11}{p_rows:>14,}{p_cols:>11}")

first = sorted(RAW.glob("sample_orig_*.txt"))[0]
print("\nFirst 3 rows of", first.name)
print(con.execute(f"""
    select * from read_csv('{first}', delim='|', header=false, all_varchar=true) limit 3
""").df().to_string())