"""Download FHFA state house price indices, state unemployment rates and national
macro series from FRED's public CSV endpoint (no API key needed)."""
import time
import urllib.request
from io import StringIO
from pathlib import Path

import pandas as pd

OUT = Path("data/raw/fred")
OUT.mkdir(parents=True, exist_ok=True)
URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={}"

STATES = [
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL", "GA", "HI", "ID",
    "IL", "IN", "IA", "KS", "KY", "LA", "ME", "MD", "MA", "MI", "MN", "MS", "MO",
    "MT", "NE", "NV", "NH", "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA",
    "RI", "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
]


def fetch(series_id: str) -> pd.DataFrame:
    req = urllib.request.Request(URL.format(series_id), headers={"User-Agent": "Mozilla/5.0"})
    text = urllib.request.urlopen(req, timeout=60).read().decode()
    df = pd.read_csv(StringIO(text))
    df.columns = ["date", "value"]
    df["value"] = pd.to_numeric(df["value"], errors="coerce")  # FRED marks missing as "."
    return df.dropna()


def download_state_panel(suffix: str, filename: str) -> None:
    frames = []
    for st in STATES:
        df = fetch(f"{st}{suffix}")
        df.insert(0, "state", st)
        frames.append(df)
        time.sleep(0.3)
    out = pd.concat(frames, ignore_index=True)
    out.to_csv(OUT / filename, index=False)
    print(f"{filename}: {len(out):,} rows, {out['state'].nunique()} states, "
          f"{out['date'].min()} to {out['date'].max()}")


if __name__ == "__main__":
    download_state_panel("STHPI", "state_hpi.csv")             # FHFA all-transactions HPI, quarterly
    download_state_panel("UR", "state_unemployment.csv")       # unemployment rate, monthly, SA

    national = []
    for series in ["USSTHPI", "UNRATE", "MORTGAGE30US"]:
        df = fetch(series)
        df.insert(0, "series_id", series)
        national.append(df)
        print(f"{series}: {len(df):,} rows, {df['date'].min()} to {df['date'].max()}")
    pd.concat(national).to_csv(OUT / "national_macro.csv", index=False)
    