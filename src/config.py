"""Project-wide constants: paths, grids (balancing authorities), weather points and time splits."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
CACHE = RESULTS / "cache"          # expert predictions (re-creatable, git-ignored)
for _p in (RAW, PROCESSED, RESULTS, FIGURES, CACHE):
    _p.mkdir(parents=True, exist_ok=True)

# Representative load centres per balancing authority (BA); the BA weather is their equal-weight mean.
DEV_POINTS: dict[str, list[tuple[str, float, float]]] = {
    "ISNE": [("Boston", 42.36, -71.06), ("Hartford", 41.76, -72.67), ("Providence", 41.82, -71.41),
             ("Worcester", 42.26, -71.80), ("Manchester", 42.99, -71.46), ("Portland", 43.66, -70.26)],
    "NYIS": [("NYC", 40.71, -74.01), ("LongIsland", 40.79, -73.13), ("Albany", 42.65, -73.75),
             ("Syracuse", 43.05, -76.15), ("Buffalo", 42.89, -78.88)],
    "PJM":  [("Philadelphia", 39.95, -75.17), ("Washington", 38.91, -77.04), ("Baltimore", 39.29, -76.61),
             ("Chicago", 41.88, -87.63), ("Columbus", 39.96, -83.00), ("Richmond", 37.54, -77.44)],
    "MISO": [("Minneapolis", 44.98, -93.27), ("Detroit", 42.33, -83.05), ("StLouis", 38.63, -90.20),
             ("Indianapolis", 39.77, -86.16), ("NewOrleans", 29.95, -90.07)],
    "ERCO": [("Houston", 29.76, -95.37), ("Dallas", 32.78, -96.80), ("Austin", 30.27, -97.74),
             ("SanAntonio", 29.42, -98.49), ("Midland", 31.99, -102.08)],
    "CISO": [("LosAngeles", 34.05, -118.24), ("SanFrancisco", 37.77, -122.42), ("Sacramento", 38.58, -121.49),
             ("Fresno", 36.74, -119.79), ("SanDiego", 32.72, -117.16)],
}
# Grids never used while developing the method: generalisation check only.
HOLDOUT_POINTS: dict[str, list[tuple[str, float, float]]] = {
    "SOCO": [("Atlanta", 33.75, -84.39), ("Birmingham", 33.52, -86.80), ("Montgomery", 32.38, -86.30),
             ("Savannah", 32.08, -81.09), ("Mobile", 30.69, -88.04)],
    "TVA":  [("Nashville", 36.16, -86.78), ("Memphis", 35.15, -90.05), ("Knoxville", 35.96, -83.92),
             ("Chattanooga", 35.05, -85.31), ("Huntsville", 34.73, -86.59)],
    "FPL":  [("Miami", 25.76, -80.19), ("FortLauderdale", 26.12, -80.14), ("WestPalmBeach", 26.72, -80.05),
             ("FortMyers", 26.64, -81.87), ("Daytona", 29.21, -81.02)],
    "DUK":  [("Charlotte", 35.23, -80.84), ("Raleigh", 35.78, -78.64), ("Greensboro", 36.07, -79.79),
             ("GreenvilleSC", 34.85, -82.40), ("Durham", 35.99, -78.90)],
    "SWPP": [("OklahomaCity", 35.47, -97.52), ("KansasCity", 39.10, -94.58), ("Omaha", 41.26, -95.94),
             ("Wichita", 37.69, -97.34), ("Tulsa", 36.15, -95.99)],
}
ALL_POINTS = {**DEV_POINTS, **HOLDOUT_POINTS}
DEV_BAS = list(DEV_POINTS)
HOLDOUT_BAS = list(HOLDOUT_POINTS)
BA_NAMES = {"ISNE": "ISO-NE", "NYIS": "NYISO", "PJM": "PJM", "MISO": "MISO", "ERCO": "ERCOT",
            "CISO": "CAISO", "SOCO": "Southern Co.", "TVA": "TVA", "FPL": "Florida P&L",
            "DUK": "Duke Energy", "SWPP": "SPP"}


def centroid(ba: str) -> tuple[float, float]:
    """Mean latitude/longitude of a BA's weather points (used for solar geometry)."""
    pts = ALL_POINTS[ba]
    return float(np.mean([p[1] for p in pts])), float(np.mean([p[2] for p in pts]))


# Data sources
EIA_URL = "https://www.eia.gov/electricity/gridmonitor/sixMonthFiles/EIA930_BALANCE_{y}_{h}.csv"
EIA_FILES = [(y, h) for y in (2024, 2025, 2026) for h in ("Jan_Jun", "Jul_Dec")]
WX_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
WX_VARS = ["temperature_2m", "dew_point_2m", "cloud_cover", "shortwave_radiation", "wind_speed_10m"]
WX_START, WX_END = "2024-03-01", "2026-12-06"   # archived day-ahead forecasts exist from ~2024-03

# Time splits (UTC).  Train < VAL_START <= validation < TEST_START <= test (1 Jan - 6 Dec 2026, latest data).
DATA_START = pd.Timestamp("2024-03-03", tz="UTC")
VAL_START = pd.Timestamp("2025-07-01", tz="UTC")
TEST_START = pd.Timestamp("2026-01-01", tz="UTC")
GAP_HOURS = 48     # information delay: for target day D only data from day D-2 or earlier is used


def data_path(holdout: bool = False) -> Path:
    """Processed hourly table for the development grids or the hold-out grids."""
    return PROCESSED / ("hourly_holdout.parquet" if holdout else "hourly.parquet")
