"""Data diagnostics that motivated the design decisions (problem analysis on the webpage).

Outputs (results/diagnostics_*.csv):
  operator_drift        operator midday bias as % of mean load, per grid and year (non-stationarity)
  isne_sky              ISO-NE 2026 operator error by midday / sky condition (solar blind spot)
  solar_capacity        median utility-solar capacity proxy per period (why V1 failed: extrapolation)
  temperature_support   2026 temperatures vs the training range (why V6 / V7 were needed)
  cold_anchor_mismatch  validation: operator bias vs 7-day anchor in extreme-cold hours (motivates V12)

Usage:  python src/diagnostics.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import DEV_BAS, GAP_HOURS, RESULTS, TEST_START, VAL_START
from features import load


def main() -> None:
    df = load()
    df["period"] = np.where(df.ts >= TEST_START, "2026 (test)", np.where(df.ts >= "2025-01-01", "2025", "2024"))
    mid = df.hour.between(10, 15)

    drift = (100 * df[mid].groupby(["ba", "period"])["e"].mean()
             / df.groupby(["ba", "period"])["y"].mean()).unstack().loc[DEV_BAS]
    drift.to_csv(RESULTS / "diagnostics_operator_drift.csv")

    d = df[(df.ba == "ISNE") & (df.ts >= TEST_START)].dropna(subset=["e"]).copy()
    d["sky"] = pd.cut(d.wx_cloud_cover_d2, [-1, 30, 70, 101], labels=["clear", "partly cloudy", "overcast"])
    d["time"] = np.where(d.hour.between(10, 15), "midday 10-15h", "other hours")
    isne = d.groupby(["time", "sky"], observed=True)["e"].agg(
        bias_MW="mean", MAE_MW=lambda s: s.abs().mean(), hours="size")
    isne.to_csv(RESULTS / "diagnostics_isne_sky.csv")

    df.groupby(["ba", "period"])["solar_cap"].median().unstack().loc[DEV_BAS] \
      .to_csv(RESULTS / "diagnostics_solar_capacity.csv")

    T = "wx_temperature_2m_d2"
    tr = df[df.ts < TEST_START - pd.Timedelta(hours=GAP_HOURS)]
    rows = []
    for ba in DEV_BAS:
        a, b = tr.loc[tr.ba == ba, T], df.loc[(df.ba == ba) & (df.ts >= TEST_START), T]
        rows.append({"BA": ba, "train_min_C": a.min(), "train_p1_C": a.quantile(0.01), "test_min_C": b.min(),
                     "test_p1_C": b.quantile(0.01),
                     "test_hours_below_train_p1_%": 100 * (b < a.quantile(0.01)).mean()})
    pd.DataFrame(rows).set_index("BA").to_csv(RESULTS / "diagnostics_temperature_support.csv")

    v = df[(df.ts >= VAL_START) & (df.ts < TEST_START)]
    cold = v[v[T] <= v.groupby("ba")[T].transform(lambda s: s.quantile(0.05))]
    cold.groupby("ba").agg(operator_bias_MW=("e", "mean"), anchor_7day_MW=("e_ma7", "mean"),
                           temp_change_vs_week_C=("d_wx_temperature_2m_d2", "mean"), hours=("e", "size")) \
        .loc[DEV_BAS].to_csv(RESULTS / "diagnostics_cold_anchor_mismatch.csv")

    for name in ("operator_drift", "isne_sky", "temperature_support", "cold_anchor_mismatch"):
        print(f"--- {name}\n", pd.read_csv(RESULTS / f"diagnostics_{name}.csv").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
