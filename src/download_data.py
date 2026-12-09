"""Download raw data (public, no API key needed).

* EIA-930 Hourly Electric Grid Monitor, six-month "BALANCE" files
  https://www.eia.gov/electricity/gridmonitor/
  Per balancing authority and hour: the BA's own day-ahead "Demand Forecast (MW)",
  actual "Demand (MW)" and net generation by fuel (incl. solar).
* Open-Meteo Previous Runs API  https://open-meteo.com/en/docs/previous-runs-api
  Archived weather *forecasts* (not observations). ``*_previous_day2`` is the value forecast
  48 h before the valid time (older than what the operator had when issuing its day-ahead forecast).

Usage:  python src/download_data.py          # development grids + hold-out grids
"""
from __future__ import annotations

import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

from config import ALL_POINTS, EIA_FILES, EIA_URL, RAW, WX_END, WX_START, WX_URL, WX_VARS

UA = {"User-Agent": "Mozilla/5.0 (academic research script)"}


def fetch(url: str, dest: Path, retries: int = 4) -> None:
    """Download ``url`` to ``dest`` with retries; skip if the file already exists."""
    if dest.exists() and dest.stat().st_size > 0:
        print(f"  [skip] {dest.name}")
        return
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
                data = r.read()
            dest.write_bytes(data)
            print(f"  [ok]   {dest.name}  {len(data) / 1e6:.1f} MB")
            return
        except Exception as exc:  # network errors are retried, then re-raised
            print(f"  [retry {attempt + 1}] {dest.name}: {exc}")
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"failed to download {url}")


def download_eia() -> None:
    print("EIA-930 balance files")
    for y, h in EIA_FILES:
        fetch(EIA_URL.format(y=y, h=h), RAW / f"EIA930_BALANCE_{y}_{h}.csv")


def download_weather() -> None:
    """One request per city; each city is saved immediately so an interrupted run resumes.
    Only the 48 h-ahead forecasts (``*_previous_day2``) are requested - the only ones the models use."""
    print("Open-Meteo archived day-ahead forecasts (48 h lead)")
    hourly = ",".join(f"{v}_previous_day2" for v in WX_VARS)
    for ba, pts in ALL_POINTS.items():
        dest = RAW / f"weather_{ba}.parquet"
        if dest.exists():
            print(f"  [skip] {dest.name}")
            continue
        parts = []
        for name, lat, lon in pts:
            part = RAW / f"_weather_{ba}_{name}.parquet"
            if not part.exists():
                url = (f"{WX_URL}?latitude={lat}&longitude={lon}&hourly={hourly}"
                       f"&start_date={WX_START}&end_date={WX_END}&timezone=UTC")
                for attempt in range(6):
                    try:
                        with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=300) as r:
                            js = json.load(r)
                        break
                    except Exception as exc:  # HTTP 429 = free-tier rate limit: back off and retry
                        wait = 120 * (attempt + 1) if "429" in str(exc) else 20 * (attempt + 1)
                        print(f"    retry {ba}/{name} in {wait}s: {exc}")
                        time.sleep(wait)
                else:
                    raise RuntimeError(f"weather download failed for {ba}/{name}; re-run later to resume")
                df = pd.DataFrame(js["hourly"])
                df["time"] = pd.to_datetime(df["time"], utc=True)
                df["point"] = name
                df.to_parquet(part, index=False)
                time.sleep(2)
            parts.append(part)
        pd.concat([pd.read_parquet(p) for p in parts]).to_parquet(dest, index=False)
        for p in parts:
            p.unlink()
        print(f"  [ok]   {dest.name}  ({len(pts)} points)")


if __name__ == "__main__":
    download_eia()
    download_weather()
