"""Metrics, regime breakdowns and significance tests.

Every model is scored on exactly the same test hours: ts >= 2026-01-01 with actual demand, operator
forecast, 7-day bias and seasonal-naive forecast all available (see ``eval_mask``).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from config import TEST_START


def eval_mask(df: pd.DataFrame, start: pd.Timestamp = TEST_START, end: pd.Timestamp | None = None) -> pd.Series:
    m = (df["ts"] >= start) & df[["y", "f", "e_ma7", "y_l168"]].notna().all(axis=1)
    return m & (df["ts"] < end) if end is not None else m


def baseline_strongest(df: pd.DataFrame) -> pd.Series:
    """Strongest simple baseline: operator forecast + 7-day same-hour bias correction."""
    return df["f"] + df["e_ma7"]


def regimes(d: pd.DataFrame) -> pd.Series:
    """Label each hour: extreme hot / extreme cold (BA-specific 95th / 5th temperature percentile in the
    evaluated period), midday clear / cloudy (10-15 h, forecast cloud cover < / >= 30 %), other."""
    T = "wx_temperature_2m_d2"
    hi = d.groupby("ba")[T].transform(lambda s: s.quantile(0.95))
    lo = d.groupby("ba")[T].transform(lambda s: s.quantile(0.05))
    mid = d["hour"].between(10, 15)
    return pd.Series(np.select([d[T] >= hi, d[T] <= lo, mid & (d["wx_cloud_cover_d2"] < 30), mid],
                               ["extreme_hot", "extreme_cold", "midday_clear", "midday_cloudy"], "other"),
                     index=d.index)


def score(df: pd.DataFrame, pred: pd.Series, bas: list[str]) -> pd.DataFrame:
    """Per-BA MAPE / MAE of ``pred`` and of the reference forecasts, plus regime gains vs the baseline."""
    d = df[eval_mask(df)].copy()
    d["p"] = pred.reindex(d.index)
    if d["p"].isna().any():
        raise ValueError(f"{int(d['p'].isna().sum())} evaluated hours have no prediction")
    d["pb"] = baseline_strongest(d)
    d["regime"] = regimes(d)
    rows = []
    for ba in bas:
        g = d[d["ba"] == ba]
        ae, ab, ao = (g.y - g.p).abs(), (g.y - g.pb).abs(), (g.y - g.f).abs()
        r = {"BA": ba, "hours": len(g), "MAPE": 100 * (ae / g.y).mean(), "MAE": ae.mean(),
             "MAPE_baseline": 100 * (ab / g.y).mean(), "MAE_baseline": ab.mean(),
             "MAPE_operator": 100 * (ao / g.y).mean(), "MAE_operator": ao.mean()}
        r["gain_vs_baseline_%"] = 100 * (1 - r["MAE"] / r["MAE_baseline"])
        best = min(r["MAE_baseline"], r["MAE_operator"])
        r["gain_vs_best_reference_%"] = 100 * (1 - r["MAE"] / best)
        for reg, s in g.groupby("regime"):
            r[f"gain_{reg}_%"] = 100 * (1 - (s.y - s.p).abs().mean() / (s.y - s.pb).abs().mean())
        rows.append(r)
    return pd.DataFrame(rows).set_index("BA")


def norm_mae(df: pd.DataFrame, pred: pd.Series) -> float:
    """Mean over BAs of MAE / mean load on the rows of ``pred`` (scale-free; used for tuning)."""
    d = df.loc[pred.index].assign(p=pred).dropna(subset=["y", "p"])
    return float(d.groupby("ba").apply(lambda g: (g.y - g.p).abs().mean() / g.y.mean()).mean())


def dm_test(loss_diff: np.ndarray, lag: int = 48) -> tuple[float, float]:
    """Diebold-Mariano statistic and two-sided p-value (Newey-West HAC variance, ``lag`` hours).
    loss_diff = loss(reference) - loss(model); positive mean => model better."""
    d = loss_diff[np.isfinite(loss_diff)]
    n, mu = len(d), d.mean()
    dc = d - mu
    var = dc @ dc / n
    for k in range(1, lag + 1):
        var += 2 * (1 - k / (lag + 1)) * (dc[k:] @ dc[:-k]) / n
    stat = mu / np.sqrt(var / n)
    return float(stat), float(2 * (1 - stats.norm.cdf(abs(stat))))


def significance(df: pd.DataFrame, pred: pd.Series, bas: list[str]) -> pd.DataFrame:
    """DM tests of the model against the strongest baseline, the operator, and the better of the two."""
    d = df[eval_mask(df)].assign(p=pred, pb=lambda x: baseline_strongest(x))
    rows = []
    for ba in bas:
        g = d[d["ba"] == ba]
        am, ab, ao = (g.y - g.p).abs(), (g.y - g.pb).abs(), (g.y - g.f).abs()
        best_name, abest = ("baseline", ab) if ab.mean() <= ao.mean() else ("operator", ao)
        r = {"BA": ba, "hours": len(g), "MAE_model": am.mean(), "MAE_baseline": ab.mean(),
             "MAE_operator": ao.mean(), "best_reference": best_name}
        for nm, a in (("baseline", ab), ("operator", ao), ("best", abest)):
            r[f"DM_vs_{nm}"], r[f"p_vs_{nm}"] = dm_test((a - am).to_numpy())
        rows.append(r)
    return pd.DataFrame(rows).set_index("BA")
