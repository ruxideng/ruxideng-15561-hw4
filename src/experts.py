"""Correction experts. Every expert outputs a demand forecast for each hour of day D.

  E0_oper      operator day-ahead forecast f                          ("do no harm" option)
  E1_bias      f + 7-day same-hour bias                               (strongest simple baseline)
  E2_level     f + LightGBM(operator error | weather, calendar, error memory)        (V0)
  E3_anchor    f + 7-day anchor + LightGBM(deviation | weather anomalies)            (V2)
  E4_fast3     f + 3-day same-hour bias                               (training-free, V9)
  E5_slow28    f + 28-day same-hour bias                              (training-free, V9)
  E6_anchor28  f + 28-day anchor + LightGBM(deviation | anomalies vs 28 days)        (V10)
  E7_analog    f + mean bias of the 7 most weather-similar recent days (training-free, V12)

Trained experts are fitted on data before ``start`` (minus the 48 h information gap) and predict
[start, end). Predictions are cached in results/cache.
"""
from __future__ import annotations

import os
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
warnings.filterwarnings("ignore")

import lightgbm as lgb  # noqa: E402
import numpy as np      # noqa: E402
import pandas as pd     # noqa: E402

from config import CACHE, GAP_HOURS  # noqa: E402
from features import build           # noqa: E402

PARAMS = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=50,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, verbose=-1)
TRAINED = {"E2_level": "", "E3_anchor": "anchor,solar", "E6_anchor28": "anchor,anchor28,solar"}


def parse(cfg: str) -> set[str]:
    return {c for c in cfg.split(",") if c}


def fit_predict(df: pd.DataFrame, cfg: set[str], start: pd.Timestamp, end: pd.Timestamp | None,
                seed: int = 0) -> pd.Series:
    """Predicted operator error ê on [start, end) for every BA, trained on ts < start - 48 h."""
    df, feats = build(df, cfg)
    params = dict(PARAMS, random_state=seed)
    if "lintree" in cfg:                        # V6b: linear models in the leaves
        params.update(linear_tree=True, linear_lambda=1.0)
    out = pd.Series(np.nan, index=df.index)
    for ba in df["ba"].unique():
        d = df[df["ba"] == ba]
        tr = d[(d["ts"] < start - pd.Timedelta(hours=GAP_HOURS)) & d["e"].notna()]
        te = d[(d["ts"] >= start) & ((d["ts"] < end) if end is not None else True)]
        if "anchor" in cfg:                     # learn the deviation from the anchor, add it back
            anc = "e_anc_28" if "anchor28" in cfg else "e_ma7"
            tr = tr[tr[anc].notna()]
            if "lintree" in cfg:
                tr = tr.dropna(subset=feats)
            m = lgb.LGBMRegressor(**params).fit(tr[feats], tr["e"] - tr[anc])
            out.loc[te.index] = te[anc] + m.predict(te[feats])
        else:
            m = lgb.LGBMRegressor(**params).fit(tr[feats], tr["e"])
            out.loc[te.index] = m.predict(te[feats])
    return out


def analog_anchor(df: pd.DataFrame, k: int = 7, days: int = 60, lam: float = 0.1) -> pd.Series:
    """Mean operator error over the k past days (lags 2..days+1, same hour) whose forecast temperature
    is closest to the target hour's; distance = |dT| + lam * lag_days (prefers recent days)."""
    out = pd.Series(np.nan, index=df.index)
    T = "wx_temperature_2m_d2"
    lags = np.arange(2, days + 2)
    for _, d in df.groupby("ba"):
        Tl = np.column_stack([d[T].shift(24 * L).to_numpy() for L in lags])
        El = np.column_stack([d["e"].shift(24 * L).to_numpy() for L in lags])
        dist = np.abs(Tl - d[T].to_numpy()[:, None]) + lam * lags[None, :]
        dist[np.isnan(El) | np.isnan(Tl)] = np.inf
        nn = np.argsort(dist, axis=1)[:, :k]
        sel = np.take_along_axis(El, nn, axis=1)
        valid = np.isfinite(np.take_along_axis(dist, nn, axis=1))
        with np.errstate(invalid="ignore", divide="ignore"):
            val = np.nansum(np.where(valid, sel, 0), 1) / valid.sum(1)
        out.loc[d.index] = np.where(valid.sum(1) >= k // 2 + 1, val, np.nan)
    return out


def _same_hour_bias(df: pd.DataFrame, k: int) -> pd.Series:
    g = df.groupby("ba")["e"]
    return sum(g.shift(48 + 24 * j) for j in range(k)) / k


def expert(df: pd.DataFrame, name: str, start: pd.Timestamp, end: pd.Timestamp | None,
           seed: int = 0, tag: str = "") -> pd.Series:
    """Demand forecast of one expert on [start, end)."""
    window = (df["ts"] >= start) & ((df["ts"] < end) if end is not None else True)
    if name == "E0_oper":
        p = df["f"]
    elif name == "E1_bias":
        p = df["f"] + df["e_ma7"]
    elif name == "E4_fast3":
        p = df["f"] + _same_hour_bias(df, 3)
    elif name == "E5_slow28":
        p = df["f"] + _same_hour_bias(df, 28)
    elif name == "E7_analog":
        p = df["f"] + analog_anchor(df)
    elif name in TRAINED or name.startswith("single:"):
        cfg = TRAINED.get(name, name.removeprefix("single:"))
        split = f"{start:%Y%m%d}"
        path = CACHE / f"{tag}{name.replace(':', '_').replace(',', '-')}_{split}_s{seed}.parquet"
        if path.exists():
            return pd.read_parquet(path)["p"]
        p = (df["f"] + fit_predict(df, parse(cfg), start, end, seed))[window]
        p.rename("p").to_frame().to_parquet(path)
        return p
    else:
        raise KeyError(f"unknown expert {name}")
    return p[window]


def expert_matrix(df: pd.DataFrame, names: list[str], start: pd.Timestamp, end: pd.Timestamp | None,
                  seed: int = 0, tag: str = "") -> pd.DataFrame:
    """Columns = experts (in the given order), rows = hours in [start, end)."""
    return pd.DataFrame({n: expert(df, n, start, end, seed, tag) for n in names})
