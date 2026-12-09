"""Parse raw EIA-930 + weather files into one validated hourly table per group of grids.

Outputs data/processed/hourly.parquet (development grids) and hourly_holdout.parquet (hold-out grids):
  ba, ts (UTC end of hour), date (local), hour (local hour-beginning 0-23), y (actual demand MW),
  f (BA day-ahead forecast MW), solar (utility-scale solar MW),
  wx_<var>_d2 (BA-mean archived weather forecast with 48 h lead).

Usage:  python src/prepare.py
"""
from __future__ import annotations

import pandas as pd

from config import DATA_START, DEV_BAS, HOLDOUT_BAS, RAW, data_path
from validate import validate_hourly

COLS = {
    "Balancing Authority": "ba", "Data Date": "date", "Local Time at End of Hour": "local",
    "UTC Time at End of Hour": "ts", "Demand Forecast (MW)": "f", "Demand (MW)": "y",
    "Net Generation (MW) from Solar without Integrated Battery Storage": "solar",
    "Net Generation (MW) from Solar": "solar",   # column name used before mid-2024
}


def load_eia(bas: list[str]) -> pd.DataFrame:
    """Read the six-month EIA files and keep the selected BAs and columns."""
    frames = []
    files = sorted(RAW.glob("EIA930_BALANCE_*.csv"))
    if not files:
        raise FileNotFoundError("no EIA files in data/raw - run src/download_data.py first")
    for p in files:
        df = pd.read_csv(p, usecols=lambda c: c in COLS, thousands=",", low_memory=False).rename(columns=COLS)
        frames.append(df[df["ba"].isin(bas)])
    df = pd.concat(frames, ignore_index=True)
    df["ts"] = pd.to_datetime(df["ts"], format="%m/%d/%Y %I:%M:%S %p", utc=True)
    local = pd.to_datetime(df["local"], format="%m/%d/%Y %I:%M:%S %p")
    df["hour"] = (local - pd.Timedelta(hours=1)).dt.hour
    df["date"] = pd.to_datetime(df["date"], format="%m/%d/%Y")
    for c in ("f", "y", "solar"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.drop(columns="local").drop_duplicates(["ba", "ts"]).sort_values(["ba", "ts"])


def load_weather(bas: list[str]) -> pd.DataFrame:
    """Average each BA's per-city forecasts into one BA-level series (equal weights)."""
    frames = []
    for ba in bas:
        path = RAW / f"weather_{ba}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"{path.name} missing - run src/download_data.py first")
        w = pd.read_parquet(path).drop(columns="point")
        w = w[["time"] + [c for c in w.columns if c.endswith("_previous_day2")]]   # 48 h-ahead only
        w = w.groupby("time").mean(numeric_only=True).reset_index()
        w.columns = ["ts"] + ["wx_" + c.replace("_previous_day", "_d") for c in w.columns[1:]]
        w["ba"] = ba
        frames.append(w)
    return pd.concat(frames, ignore_index=True)


def build_table(bas: list[str]) -> pd.DataFrame:
    df = load_eia(bas).merge(load_weather(bas), on=["ba", "ts"], how="inner")
    df = df[df["ts"] >= DATA_START]
    return validate_hourly(df)


if __name__ == "__main__":
    for holdout, bas in ((False, DEV_BAS), (True, HOLDOUT_BAS)):
        print("holdout grids" if holdout else "development grids")
        try:
            df = build_table(bas)
        except FileNotFoundError as exc:          # e.g. weather download interrupted by rate limiting
            print(f"  WARNING: skipped ({exc})")
            continue
        df.to_parquet(data_path(holdout), index=False)
        print(df.groupby("ba").agg(rows=("y", "size"), start=("ts", "min"), end=("ts", "max"),
                                   missing_y=("y", lambda s: round(s.isna().mean(), 4)),
                                   missing_f=("f", lambda s: round(s.isna().mean(), 4))).to_string())
