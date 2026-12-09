"""Feature construction for the correction experts.

Leakage rules for target day D (enforced by construction):
  * weather: archived 48 h-ahead forecasts only (``wx_*_d2``)
  * demand, operator errors and solar generation: lags >= 48 h (day D-2 or earlier)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import GAP_HOURS, centroid


def clear_sky_ghi(ts: pd.Series, lat: float, lon: float) -> np.ndarray:
    """Haurwitz clear-sky global horizontal irradiance (W/m2) at the middle of the hour ending ``ts``."""
    t = ts - pd.Timedelta(minutes=30)
    doy = t.dt.dayofyear.to_numpy()
    hr = t.dt.hour.to_numpy() + t.dt.minute.to_numpy() / 60
    decl = np.deg2rad(23.44) * np.sin(2 * np.pi * (284 + doy) / 365)
    b = 2 * np.pi * (doy - 81) / 364
    eot = 9.87 * np.sin(2 * b) - 7.53 * np.cos(b) - 1.5 * np.sin(b)   # equation of time, minutes
    ha = np.deg2rad(15 * (hr + lon / 15 + eot / 60 - 12))
    la = np.deg2rad(lat)
    cosz = np.clip(np.sin(la) * np.sin(decl) + np.cos(la) * np.cos(decl) * np.cos(ha), 0, None)
    with np.errstate(divide="ignore", over="ignore"):
        return np.where(cosz > 0.01, 1098 * cosz * np.exp(-0.057 / np.maximum(cosz, 0.01)), 0.0)


def _lag(df: pd.DataFrame, col: str, h: int) -> pd.Series:
    return df.groupby("ba")[col].shift(h)


def build(df: pd.DataFrame, cfg: set[str]) -> tuple[pd.DataFrame, list[str]]:
    """Add features to ``df`` (sorted by ba, ts; regular hourly grid) and return the feature list.

    cfg components:
      ""        level expert: weather + calendar + operator forecast + error memory   (V0)
      solar     clear-sky geometry, clear-sky index, solar-capacity proxy             (V1)
      anchor    anchored-deviation learning (deviation from the 7-day bias anchor)    (V2)
      anchor28  same with a 28-day anchor                                             (V10)
      hdd       heating / cooling degree-hour anomalies                               (V6)
    """
    df["e"] = df["y"] - df["f"]                                  # operator forecast error
    for h in (48, 72, 168, 336):
        df[f"e_l{h}"] = _lag(df, "e", h)
    df["y_l168"] = _lag(df, "y", 168)                            # seasonal-naive forecast
    df["e_ma7"] = sum(_lag(df, "e", 48 + 24 * k) for k in range(7)) / 7   # same-hour 7-day bias
    df["dow"], df["month"] = df["date"].dt.dayofweek, df["date"].dt.month
    wx = [c for c in df if c.startswith("wx_") and c.endswith("_d2")]
    feats = ["hour", "dow", "month", "f"] + wx + ["e_l48", "e_l72", "e_l168", "e_ma7"]

    if "solar" in cfg:
        cs = np.zeros(len(df))
        for ba in df["ba"].unique():
            m = (df["ba"] == ba).to_numpy()
            cs[m] = clear_sky_ghi(df.loc[m, "ts"], *centroid(ba))
        df["cs_ghi"] = cs
        rad = df["wx_shortwave_radiation_d2"]
        df["cs_index"] = np.where(cs > 50, (rad / np.maximum(cs, 1)).clip(0, 1.3), np.nan)
        sol = _lag(df, "solar", 48)          # installed-capacity proxy: 30-day rolling max, known by D-2
        df["solar_cap"] = sol.groupby(df["ba"]).transform(lambda s: s.rolling(24 * 30, min_periods=24).max())
        df["solar_proxy"] = df["solar_cap"] * rad / 1000
        df["solar_proxy_cs"] = df["solar_cap"] * cs / 1000
        feats += ["cs_ghi", "cs_index", "solar_cap", "solar_proxy", "solar_proxy_cs"]

    if "anchor" in cfg:
        # Anchored-deviation learning: the K-day same-hour operator bias is the anchor and the model
        # learns only the deviation from it, explained by how tomorrow's conditions differ from the
        # anchor window. All inputs are stationary (no trending levels the trees would have to extrapolate).
        K = 28 if "anchor28" in cfg else 7
        sx = "_28" if K == 28 else ""

        def ma(col: str) -> pd.Series:
            return sum(_lag(df, col, 48 + 24 * k) for k in range(K)) / K

        df["e_anc" + sx] = df["e_ma7"] if K == 7 else ma("e")
        base = ["wx_temperature_2m_d2", "wx_dew_point_2m_d2", "wx_cloud_cover_d2",
                "wx_shortwave_radiation_d2", "wx_wind_speed_10m_d2", "f"]
        for c in base:
            df[f"d_{c}{sx}"] = df[c] - ma(c)
        past_f = _lag(df, "f", GAP_HOURS)
        scale = past_f.groupby(df["ba"]).transform(lambda s: s.expanding().mean())
        df["d_f" + sx] = df["d_f" + sx] / scale.where(scale > 0)
        new = [f"d_{c}{sx}" for c in base]
        if "solar" in cfg:  # expected change in solar output vs the anchor window
            df["d_solar" + sx] = df["solar_cap"] * df["d_wx_shortwave_radiation_d2" + sx] / 1000
            new += ["d_solar" + sx, "cs_ghi", "cs_index"]
        df["e_dev_l48" + sx] = df["e_l48"] - df["e_anc" + sx]
        feats = ["hour", "dow", "wx_temperature_2m_d2"] + new + ["e_dev_l48" + sx]
        if "hdd" in cfg:  # V6: piecewise-linear temperature response (balance points 15 / 20 C)
            t = df["wx_temperature_2m_d2"]
            df["hdd"], df["cdd"] = (15.0 - t).clip(lower=0), (t - 20.0).clip(lower=0)
            df["d_hdd"] = df["hdd"] - sum(_lag(df, "hdd", 48 + 24 * k) for k in range(7)) / 7
            df["d_cdd"] = df["cdd"] - sum(_lag(df, "cdd", 48 + 24 * k) for k in range(7)) / 7
            feats += ["hdd", "cdd", "d_hdd", "d_cdd"]
    return df, feats


def load(holdout: bool = False) -> pd.DataFrame:
    """Processed table with every feature used anywhere in the project."""
    from config import data_path
    df = pd.read_parquet(data_path(holdout)).sort_values(["ba", "ts"]).reset_index(drop=True)
    for cfg in ({"solar", "anchor"}, {"solar", "anchor", "anchor28"}):
        df, _ = build(df, cfg)
    return df
