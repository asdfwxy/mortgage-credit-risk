"""Download the Federal Reserve's final 2026 supervisory stress test scenarios (domestic)."""
import urllib.request
from io import StringIO
from pathlib import Path

import pandas as pd

OUT = Path("data/raw/fed")
OUT.mkdir(parents=True, exist_ok=True)
BASE = "https://www.federalreserve.gov/supervisionreg/files/"
FILES = {
    "historic": "2026_Final_Historic_Domestic.csv",
    "baseline": "2026_Final_Supervisory_Baseline_Domestic.csv",
    "severely_adverse": "2026_Final_Supervisory_Severely_Adverse_Domestic.csv",
}

for name, file in FILES.items():
    req = urllib.request.Request(BASE + file, headers={"User-Agent": "Mozilla/5.0"})
    text = urllib.request.urlopen(req, timeout=60).read().decode("utf-8-sig")
    (OUT / f"{name}.csv").write_text(text)
    df = pd.read_csv(StringIO(text))
    print(f"\n{name}: {df.shape[0]} rows")
    print("columns:", list(df.columns))
    print(df.head(3).to_string())