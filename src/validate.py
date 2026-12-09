"""Input validation and graceful degradation.

How the pipeline handles errors and unexpected inputs:
  1. Schema: required columns must exist and the table must be non-empty -> otherwise ``ValueError``
     with a clear message. Non-numeric text in numeric columns is coerced to NaN.
  2. Timestamps: unparseable timestamps are dropped; duplicates are dropped (first kept); gaps are
     re-indexed to a regular hourly grid so that "lag h" always means h hours (missing hours become
     NaN rows, data is never silently shifted).
  3. Implausible values: demand / operator forecast <= 0, < 20 % or > 300 % of the initial training-period BA median -> NaN.
     Weather outside physical ranges (e.g. temperature beyond -60..60 C) -> NaN.
  4. Missing inputs at prediction time: experts that cannot be computed return NaN and the aggregator
     re-normalises the weights over the experts that are available. If no expert is available the
     prediction falls back to the operator forecast, and if that is missing too, to the
     seasonal-naive forecast (same hour one week earlier). Every fallback is counted and reported.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import GAP_HOURS, VAL_START

REQUIRED = ["ba", "ts", "date", "hour", "y", "f"]
PHYSICAL = {"wx_temperature_2m": (-60, 60), "wx_dew_point_2m": (-70, 40), "wx_cloud_cover": (0, 100),
            "wx_shortwave_radiation": (0, 1500), "wx_wind_speed_10m": (0, 250)}


def validate_hourly(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Return a cleaned copy of an hourly BA table; raise ValueError on unusable input."""
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"input is missing required columns: {missing}")
    if df.empty:
        raise ValueError("input table is empty")
    df = df.copy()
    df["ts"] = pd.to_datetime(df["ts"], utc=True, errors="coerce")
    report = {"bad_timestamps": int(df["ts"].isna().sum())}
    df = df.dropna(subset=["ts"])
    for c in ["y", "f"] + [c for c in df if c.startswith("wx_")]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    n0 = len(df)
    df = df.drop_duplicates(["ba", "ts"], keep="first")
    report["duplicates_dropped"] = n0 - len(df)

    frames = []  # regular hourly grid per BA (gaps -> NaN rows) so that shift(h) == h hours
    for ba, d in df.groupby("ba", sort=False):
        grid = pd.date_range(d["ts"].min(), d["ts"].max(), freq="h")
        d = d.set_index("ts").reindex(grid)
        d.index.name = "ts"
        d["ba"] = ba
        frames.append(d.reset_index())
    out = pd.concat(frames, ignore_index=True)
    report["gap_hours_inserted"] = len(out) - len(df)
    if out["hour"].isna().any():  # calendar fields for inserted rows (UTC fallback)
        m = out["hour"].isna()
        out.loc[m, "hour"] = out.loc[m, "ts"].dt.hour
        out.loc[m, "date"] = out.loc[m, "ts"].dt.tz_localize(None).dt.normalize()
        out["hour"] = out["hour"].astype(int)

    n_bad = 0
    for c in ("y", "f"):
        calibration = out.loc[out["ts"] < VAL_START - pd.Timedelta(hours=GAP_HOURS)]
        medians = calibration.loc[calibration[c] > 0].groupby("ba")[c].median()
        med = out["ba"].map(medians)
        bad = (out[c] <= 0) | (out[c] < 0.2 * med) | (out[c] > 3 * med)
        n_bad += int(bad.sum())
        out.loc[bad, c] = np.nan
    for c in out.columns:
        for key, (lo, hi) in PHYSICAL.items():
            if c.startswith(key):
                bad = (out[c] < lo) | (out[c] > hi)
                n_bad += int(bad.sum())
                out.loc[bad, c] = np.nan
    report["implausible_values_set_nan"] = n_bad
    if verbose:
        print("  validate_hourly:", report)
    return out.sort_values(["ba", "ts"]).reset_index(drop=True)


def with_fallback(pred: pd.Series, df: pd.DataFrame) -> tuple[pd.Series, dict]:
    """Fill missing predictions: model -> operator forecast -> seasonal naive (y, t-168 h)."""
    p = pred.copy()
    stats = {"model": int(p.notna().sum())}
    m = p.isna()
    p[m] = df.loc[p.index[m], "f"]
    stats["fallback_operator"] = int((m & p.notna()).sum())
    m2 = p.isna()
    naive = df.groupby("ba")["y"].shift(168)
    p[m2] = naive.loc[p.index[m2]]
    stats["fallback_seasonal_naive"] = int((m2 & p.notna()).sum())
    stats["still_missing"] = int(p.isna().sum())
    return p, stats
