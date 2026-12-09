"""Gates that combine the experts' forecasts.

All online gates use delayed feedback: the weights used on day D only depend on outcomes of days
<= D-2, the information actually available when the day-ahead forecast is issued.

  aggregate_hedge   exponentially weighted (Hedge-style) expert weights with forgetting   (V3, V4, V7)
  simplex_stack     offline convex weights fitted on validation predictions               (V5)
  aggregate_eg      exponentiated-gradient weights: tracks the best convex *mixture*      (V8-V12, final version)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from config import GAP_HOURS

BLOCKS = [-1, 5, 9, 15, 21, 23]  # hour blocks: night / morning / midday / evening / late


def _keys(df: pd.DataFrame, index: pd.Index, blocks: bool) -> pd.Series:
    k = df.loc[index, "ba"].astype(str)
    if blocks:
        k = k + "|" + pd.cut(df.loc[index, "hour"], BLOCKS, labels=False).astype(str)
    return k


def _historical_scales(df: pd.DataFrame, index: pd.Index, blocks: bool) -> pd.Series:
    """Estimate the load scale before the prediction window, with the information gap."""
    cutoff = df.loc[index, "ts"].min() - pd.Timedelta(hours=GAP_HOURS)
    history = df.loc[(df["ts"] < cutoff) & (df["y"] > 0)]
    return history["y"].groupby(_keys(history, history.index, blocks)).mean()


def _combine(pv: np.ndarray, wv: np.ndarray) -> np.ndarray:
    """Weighted mean over the available (non-NaN) experts; NaN if none is available."""
    ok = ~np.isnan(pv)
    den = (ok * wv).sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = (np.where(ok, pv, 0) * wv).sum(1) / den
    return np.where(den > 0, out, np.nan)


def ood_distance(df: pd.DataFrame, index: pd.Index, train_end: pd.Timestamp) -> pd.Series:
    """V7: degrees C by which the forecast temperature lies outside the training support [p1, p99]."""
    T = "wx_temperature_2m_d2"
    tr = df[df["ts"] < train_end - pd.Timedelta(hours=GAP_HOURS)]
    lo, hi = tr.groupby("ba")[T].quantile(0.01), tr.groupby("ba")[T].quantile(0.99)
    d = df.loc[index]
    return (np.maximum(d["ba"].map(lo) - d[T], 0) + np.maximum(d[T] - d["ba"].map(hi), 0)).fillna(0)


def aggregate_hedge(df: pd.DataFrame, P: pd.DataFrame, eta: float, forget: float, blocks: bool = False,
                    ood: pd.Series | None = None, kappa: float = 0.0,
                    damped: tuple[str, ...] = ("E2_level",)) -> tuple[pd.Series, pd.DataFrame]:
    """Weights proportional to exp(-eta * discounted cumulative daily loss); loss = MAE / mean load."""
    pred, wlog = pd.Series(np.nan, index=P.index), []
    key = _keys(df, P.index, blocks)
    scales = _historical_scales(df, P.index, blocks)
    for k in sorted(key.unique()):
        idx = P.index[key == k]
        d = df.loc[idx, ["date", "y"]].join(P.loc[idx])
        scale = scales.get(k, np.nan)
        # Without prior history, normalize each feedback day's loss by that day's load.
        daily = d.groupby("date")
        absolute_errors = d[P.columns].sub(d["y"], axis=0).abs()
        losses = absolute_errors.groupby(d["date"]).mean()
        if np.isfinite(scale) and scale > 0:
            L = losses / scale
        else:
            daily_scale = daily["y"].mean()
            L = losses.div(daily_scale.where(daily_scale > 0), axis=0)
        days = L.index.sort_values()
        cum, hist = np.zeros(len(P.columns)), {}
        for i, day in enumerate(days):
            w = np.exp(-eta * (cum - cum.min()))
            hist[day] = w / w.sum()                      # uses losses up to day-2 only
            if i >= 1:
                cum = forget * cum + np.nan_to_num(L.loc[days[i - 1]].to_numpy(), nan=0.0)
        W = pd.DataFrame(hist, index=P.columns).T
        wlog.append(W.assign(key=k))
        dd = d.join(W, on="date", rsuffix="_w")
        wv = dd[[c + "_w" for c in P.columns]].to_numpy().copy()
        if ood is not None and kappa > 0:                # V7: distrust level experts off-support
            damp = np.exp(-kappa * ood.loc[idx].to_numpy())
            for j, c in enumerate(P.columns):
                if c in damped:
                    wv[:, j] *= damp
        pred.loc[idx] = _combine(dd[list(P.columns)].to_numpy(), wv)
    return pred, pd.concat(wlog)


def simplex_stack(df: pd.DataFrame, Pv: pd.DataFrame, Pt: pd.DataFrame,
                  blocks: bool = False) -> tuple[pd.Series, pd.DataFrame]:
    """Convex weights per key minimising validation MAE, applied unchanged to ``Pt``."""
    from scipy.optimize import minimize

    kv, kt = _keys(df, Pv.index, blocks), _keys(df, Pt.index, blocks)
    pred, rows = pd.Series(np.nan, index=Pt.index), {}
    n = Pv.shape[1]
    for k in sorted(kt.unique()):
        v = Pv[kv == k].join(df["y"]).dropna()
        X, y = v[Pv.columns].to_numpy(), v["y"].to_numpy()
        r = minimize(lambda w: np.abs(X @ w - y).mean(), np.full(n, 1 / n), method="SLSQP",
                     bounds=[(0, 1)] * n, constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},))
        w = np.clip(r.x, 0, None)
        w /= w.sum()
        rows[k] = w
        t = Pt[kt == k]
        pred.loc[t.index] = _combine(t.to_numpy(), np.broadcast_to(w, t.shape))
    return pred, pd.DataFrame(rows, index=Pv.columns).T


def aggregate_eg(df: pd.DataFrame, P: pd.DataFrame, eta: float, w0: pd.DataFrame | None = None,
                 blocks: bool = False) -> tuple[pd.Series, pd.DataFrame]:
    """Exponentiated-gradient aggregation (tracks the best convex combination, not the best expert).

    Daily update with 2-day delay: w_i <- w_i * exp(-eta * g_i), with g_i the gradient of the
    normalised absolute loss of the *combined* forecast w.r.t. w_i on the latest usable day.
    w0: optional warm-start weights (rows = key, columns = experts); uniform if None.
    """
    pred, wlog = pd.Series(np.nan, index=P.index), []
    key = _keys(df, P.index, blocks)
    scales = _historical_scales(df, P.index, blocks)
    n = len(P.columns)
    for k in sorted(key.unique()):
        idx = P.index[key == k]
        d = df.loc[idx, ["date", "y"]].join(P.loc[idx])
        scale = scales.get(k, np.nan)
        w = (w0.loc[k, list(P.columns)].to_numpy(dtype=float) if w0 is not None and k in w0.index
             else np.full(n, 1 / n))
        w = np.clip(w, 1e-3, None)
        w /= w.sum()                                    # keep every expert alive
        hist, pending = {}, []
        for day, g in d.groupby("date"):
            X, y = g[P.columns].to_numpy(), g["y"].to_numpy()
            with np.errstate(all="ignore"):
                Xf = np.where(np.isnan(X), np.nanmean(X, 1, keepdims=True), X)
            pred.loc[g.index] = Xf @ w
            hist[day] = w.copy()
            ok = ~np.isnan(X).any(1) & np.isfinite(y)   # missing actuals must not poison the update
            pending.append((X[ok], y[ok]))
            if len(pending) >= 2:                       # day-1's outcome is usable from day+1 on
                Xo, yo = pending.pop(0)
                if len(yo):
                    # With no training scale, use only the feedback day being applied.
                    feedback_scale = scale if np.isfinite(scale) and scale > 0 else yo.mean()
                    if not np.isfinite(feedback_scale) or feedback_scale <= 0:
                        continue
                    grad = (np.sign(Xo @ w - yo)[:, None] * Xo).mean(0) / feedback_scale
                    if np.isfinite(grad).all():
                        w = w * np.exp(-eta * (grad - grad.min()))
                        w = np.clip(w / w.sum(), 1e-3, None)
                        w /= w.sum()
        wlog.append(pd.DataFrame(hist, index=P.columns).T.assign(key=k))
    return pred, pd.concat(wlog)
