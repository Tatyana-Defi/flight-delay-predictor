"""Download BTS On-Time Reporting Carrier zips into data/raw/.

Usage:
    python -m src.download --start 2025-01 --end 2025-01     # day-1 task: one month
    python -m src.download --start 2024-01 --end 2025-06     # full train + test range
"""
import argparse
import time
import urllib.request
import zipfile
from pathlib import Path

URL = ("https://transtats.bts.gov/PREZIP/"
       "On_Time_Reporting_Carrier_On_Time_Performance_1987_present_{year}_{month}.zip")
RAW = Path("data/raw")


def months(start: str, end: str):
    y, m = map(int, start.split("-"))
    ey, em = map(int, end.split("-"))
    while (y, m) <= (ey, em):
        yield y, m
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)


def fetch(year: int, month: int) -> None:
    dest = RAW / f"bts_{year}_{month:02d}.zip"
    if dest.exists():
        print(f"skip   {dest.name} (already downloaded)")
        return
    url = URL.format(year=year, month=month)
    print(f"get    {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    tmp = dest.with_suffix(".part")
    with urllib.request.urlopen(req, timeout=300) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if not zipfile.is_zipfile(tmp) or zipfile.ZipFile(tmp).testzip() is not None:
        tmp.unlink()
        raise RuntimeError("download was not a valid zip (truncated or error page)")
        tmp.rename(dest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="YYYY-MM")
    ap.add_argument("--end", required=True, help="YYYY-MM")
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    for y, m in months(a.start, a.end):
        try:
            fetch(y, m)
        except Exception as e:  # BTS sometimes lags on recent months
            print(f"FAILED {y}-{m:02d}: {e}")
        time.sleep(1)
