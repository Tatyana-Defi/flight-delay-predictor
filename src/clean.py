"""Turn raw BTS zips into one clean DFW-departures CSV.

Usage:  python -m src.clean
Output: data/processed/dfw_clean.csv
"""
from pathlib import Path

import zipfile
import pandas as pd


RAW = Path("data/raw")
OUT = Path("data/processed/dfw_clean.csv")

# BTS files come with different header styles (FlightDate vs FL_DATE,
# Reporting_Airline vs OP_UNIQUE_CARRIER, DepDel15 vs DEP_DEL15...).
# We normalise by upper-casing and stripping underscores.
ALIASES = {
    "FLDATE": "FL_DATE", "FLIGHTDATE": "FL_DATE",
    "OPUNIQUECARRIER": "OP_UNIQUE_CARRIER", "REPORTINGAIRLINE": "OP_UNIQUE_CARRIER",
    "UNIQUECARRIER": "OP_UNIQUE_CARRIER",
    "ORIGIN": "ORIGIN", "DEST": "DEST", "CRSDEPTIME": "CRS_DEP_TIME",
    "DEPDEL15": "DEP_DEL15", "CANCELLED": "CANCELLED", "DIVERTED": "DIVERTED",
    "DISTANCE": "DISTANCE",
}


def canon(col: str):
    return ALIASES.get(col.upper().replace("_", ""))


def bank(hour: int) -> str:
    # Rough buckets - tune these with your ramp knowledge of DFW's banks.
    if hour < 12:
        return "morning"
    if hour < 17:
        return "afternoon"
    return "evening"


def load_month(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, compression="infer",
                     usecols=lambda c: canon(c) is not None, low_memory=False)
    df.columns = [canon(c) for c in df.columns]
    df = df.loc[:, ~df.columns.duplicated()]
    df = df[df["ORIGIN"] == "DFW"]
    df = df[(df["CANCELLED"] == 0) & (df["DIVERTED"] == 0)]
    return df.dropna(subset=["DEP_DEL15", "CRS_DEP_TIME", "DISTANCE"])


def main() -> None:
    zips = sorted(list(RAW.glob("*.zip")) + list(RAW.glob("*.csv")))
    if not zips:
        raise SystemExit("No zips in data/raw - run src.download first.")
    frames = []
    for z in zips:
        try:
            d = load_month(z)
        except zipfile.BadZipFile:
            print(f"SKIPPING {z.name}: corrupt zip - delete it and re-download")
            continue
        print(f"{z.name}: {len(d):,} DFW departures")
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)

    df["FL_DATE"] = pd.to_datetime(df["FL_DATE"])
    df["month"] = df["FL_DATE"].dt.month
    df["day_of_month"] = df["FL_DATE"].dt.day
    df["day_of_week"] = df["FL_DATE"].dt.dayofweek          # Mon=0
    df["dep_hour"] = (df["CRS_DEP_TIME"].astype(int) // 100) % 24   # 2400 -> 0
    df["bank"] = df["dep_hour"].map(bank)
    df["route"] = df["ORIGIN"] + "-" + df["DEST"]
    df["DEP_DEL15"] = df["DEP_DEL15"].astype(int)

    df = df.rename(columns={"OP_UNIQUE_CARRIER": "carrier", "DEST": "dest",
                            "DISTANCE": "distance", "DEP_DEL15": "delayed"})
    keep = ["FL_DATE", "carrier", "dest", "route", "distance", "month",
            "day_of_month", "day_of_week", "dep_hour", "bank", "delayed"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df[keep].to_csv(OUT, index=False)
    print(f"\nWrote {OUT}  rows={len(df):,}  delay rate={df['delayed'].mean():.1%}")
    print(df[keep].isna().sum().to_string())


if __name__ == "__main__":
    main()
