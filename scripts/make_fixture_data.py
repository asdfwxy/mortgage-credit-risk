"""Generate a small synthetic dataset for CI.

Writes files in exactly the same layout as the real inputs, so the dbt pipeline runs
unchanged on GitHub Actions without the licensed Freddie Mac data:

    <out>/freddie/sample_orig_YYYY.txt   31 pipe-delimited columns, no header
    <out>/freddie/sample_perf_YYYY.txt   35 pipe-delimited columns, no header
    <out>/fred/state_hpi.csv             state, date, value (quarterly)
    <out>/fred/state_unemployment.csv    state, date, value (monthly)
    <out>/fred/national_macro.csv        series_id, date, value

The loans cover the cases the models must handle: performing, prepaid, defaulted
(D90+ then REO), forbearance that cures, a loan with missing LTV, and loans in PR,
which has no state FRED series and so exercises the national fallback.

Usage:  python scripts/make_fixture_data.py            (writes to data/raw)
        python scripts/make_fixture_data.py --out DIR
Refuses to write over existing Freddie Mac files unless --force is given.
"""
import argparse
import csv
import random
import sys
from pathlib import Path

SEED = 42
VINTAGES = [2005, 2006, 2007]
LOANS_PER_VINTAGE = 20
LAST_PERIOD = (2010, 12)
LOAN_STATES = ["CA", "TX", "PR"]   # PR has no state series in FRED -> national fallback
FRED_STATES = ["CA", "TX"]
FRED_YEARS = range(2003, 2012)


def add_months(y: int, m: int, k: int) -> tuple[int, int]:
    t = y * 12 + (m - 1) + k
    return t // 12, t % 12 + 1


def ym(y: int, m: int) -> str:
    return f"{y}{m:02d}"


def before_or_at(a: tuple[int, int], b: tuple[int, int]) -> bool:
    return a[0] * 12 + a[1] <= b[0] * 12 + b[1]


# ------------------------------------------------------------------ loans
def make_loan(rng: random.Random, vintage: int, i: int):
    quarter = rng.randint(1, 4)
    loan_id = f"F{vintage % 100:02d}Q{quarter}{i:07d}"
    first_pay = add_months(vintage, (quarter - 1) * 3 + 1, 2)
    state = LOAN_STATES[i % len(LOAN_STATES)]
    ltv = rng.choice([60, 70, 75, 80, 90, 95])
    ltv_str = "999" if (vintage == 2006 and i == 0) else str(ltv)   # missing LTV case
    upb = rng.randrange(100_000, 500_000, 1_000)
    rate = round(rng.uniform(5.0, 7.0), 3)

    orig = [
        str(rng.randint(580, 820)),            # 0  credit score
        ym(*first_pay),                        # 1  first payment date
        rng.choice(["N", "Y"]),                # 2  first-time homebuyer
        ym(*add_months(*first_pay, 359)),      # 3  maturity date
        "",                                    # 4  MSA
        "0",                                   # 5  MI %
        "1",                                   # 6  units
        "P",                                   # 7  occupancy
        ltv_str,                               # 8  CLTV
        str(rng.randint(15, 50)),              # 9  DTI
        str(upb),                              # 10 original UPB
        ltv_str,                               # 11 LTV
        f"{rate:.3f}",                         # 12 interest rate
        "R",                                   # 13 channel
        "N",                                   # 14 prepayment penalty
        "FRM",                                 # 15 amortization type
        state,                                 # 16 property state
        "SF",                                  # 17 property type
        "94100",                               # 18 postal code
        loan_id,                               # 19 loan identifier
        "P",                                   # 20 loan purpose
        "360",                                 # 21 term
        "2",                                   # 22 borrowers
        "OTHER",                               # 23 seller
        "N",                                   # 24 super conforming
        "",                                    # 25 pre-HARP loan id
        "",                                    # 26 special eligibility program
        "N",                                   # 27 HARP indicator
        "9",                                   # 28 property valuation method
        "N",                                   # 29 interest only
        "9999",                                # 30 VantageScore 4.0
    ]
    assert len(orig) == 31

    fate = ["perform", "prepay", "default", "forbear", "perform"][i % 5]
    event_age = rng.randint(6, 30)
    perf = []
    age = 0
    period = first_pay
    while before_or_at(period, LAST_PERIOD):
        row = [""] * 35
        row[0], row[1], row[4], row[5] = loan_id, ym(*period), str(age), str(360 - age)
        row[7], row[10], row[24] = "N", f"{rate:.3f}", "N"
        current_upb = round(upb * (1 - age / 400), 2)
        dq, last = "0", False

        if fate == "prepay" and age == event_age:
            current_upb, last = 0, True
            row[8], row[9] = "01", ym(*period)
        elif fate == "default" and age >= event_age:
            months_late = age - event_age + 1
            if months_late <= 6:
                dq = str(months_late)
            else:                                   # REO disposition with a loss
                dq, current_upb, last = "RA", 0, True
                row[8], row[9] = "09", ym(*period)
                row[14], row[16], row[21] = str(round(upb * 0.7)), "15000", str(-round(upb * 0.25))
        elif fate == "forbear" and event_age <= age < event_age + 6:
            dq = str(age - event_age + 1)           # D1..D6 while in forbearance, then cures
            row[29] = "F"

        row[2], row[3] = str(current_upb), dq
        perf.append(row)
        if last:
            break
        age += 1
        period = add_months(*period, 1)
    return orig, perf


# ------------------------------------------------------------------ FRED
def hpi_level(year: int, quarter: int) -> float:
    """Boom to 2006, bust to 2009, flat after: enough to move current LTV around."""
    t = year + (quarter - 1) / 4
    if t <= 2006.5:
        return 150 + (t - 2003) * 20
    if t <= 2009.5:
        return 220 - (t - 2006.5) * 25
    return 145.0


def ur_level(year: int, month: int) -> float:
    t = year + (month - 1) / 12
    return round(5.0 + max(0.0, min(t - 2008, 2.0)) * 2.5, 1)


def write_fred(out: Path) -> None:
    fred = out / "fred"
    fred.mkdir(parents=True, exist_ok=True)
    with open(fred / "state_hpi.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["state", "date", "value"])
        for k, st in enumerate(FRED_STATES):
            for y in FRED_YEARS:
                for q in range(1, 5):
                    w.writerow([st, f"{y}-{(q - 1) * 3 + 1:02d}-01", round(hpi_level(y, q) * (1 + 0.1 * k), 2)])
    with open(fred / "state_unemployment.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["state", "date", "value"])
        for k, st in enumerate(FRED_STATES):
            for y in FRED_YEARS:
                for m in range(1, 13):
                    w.writerow([st, f"{y}-{m:02d}-01", round(ur_level(y, m) + 0.3 * k, 1)])
    with open(fred / "national_macro.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["series_id", "date", "value"])
        for y in FRED_YEARS:
            for q in range(1, 5):
                w.writerow(["USSTHPI", f"{y}-{(q - 1) * 3 + 1:02d}-01", round(hpi_level(y, q), 2)])
            for m in range(1, 13):
                w.writerow(["UNRATE", f"{y}-{m:02d}-01", ur_level(y, m)])
                for day in (1, 15):   # MORTGAGE30US is weekly; two readings a month is enough
                    w.writerow(["MORTGAGE30US", f"{y}-{m:02d}-{day:02d}", round(6.3 - (y - 2003) * 0.15, 2)])


# ------------------------------------------------------------------ main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", default="data/raw", type=Path)
    parser.add_argument("--force", action="store_true", help="overwrite existing Freddie Mac files")
    args = parser.parse_args()

    freddie = args.out / "freddie"
    if any(freddie.glob("sample_*.txt")) and not args.force:
        sys.exit(f"{freddie} already holds Freddie Mac files; refusing to overwrite them "
                 "(use --out to write elsewhere, or --force).")
    freddie.mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)
    n_loans = n_rows = 0
    for vintage in VINTAGES:
        loans = [make_loan(rng, vintage, i) for i in range(LOANS_PER_VINTAGE)]
        with open(freddie / f"sample_orig_{vintage}.txt", "w") as f:
            f.writelines("|".join(orig) + "\n" for orig, _ in loans)
        with open(freddie / f"sample_perf_{vintage}.txt", "w") as f:
            for _, perf in loans:
                f.writelines("|".join(r) + "\n" for r in perf)
                n_rows += len(perf)
        n_loans += len(loans)

    write_fred(args.out)
    print(f"Wrote {n_loans} synthetic loans and {n_rows:,} monthly records to {args.out}/")


if __name__ == "__main__":
    main()
