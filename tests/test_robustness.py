"""Robustness tests for unexpected inputs.  Run:  python tests/test_robustness.py   (or: pytest tests)"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aggregation import aggregate_eg  # noqa: E402
from validate import validate_hourly, with_fallback  # noqa: E402


def toy(n_days: int = 20, ba: str = "X") -> pd.DataFrame:
    ts = pd.date_range("2025-01-01", periods=24 * n_days, freq="h", tz="UTC")
    y = 1000 + 100 * np.sin(np.arange(len(ts)) * 2 * np.pi / 24)
    return pd.DataFrame({"ba": ba, "ts": ts, "date": ts.tz_localize(None).normalize(), "hour": ts.hour,
                         "y": y, "f": y + 20, "wx_temperature_2m_d2": 5.0})


def test_missing_column_raises():
    try:
        validate_hourly(toy().drop(columns=["f"]), verbose=False)
    except ValueError as e:
        assert "missing required columns" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_empty_input_raises():
    try:
        validate_hourly(toy().iloc[:0], verbose=False)
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def test_duplicates_gaps_outliers_and_text():
    df = toy()
    df = pd.concat([df, df.iloc[[5]]])                  # duplicate hour
    df = df.drop(df.index[100:103])                      # 3-hour gap
    df.loc[df.index[10], "y"] = -50                      # impossible negative demand
    df.loc[df.index[11], "f"] = 1e9                      # absurd forecast
    df.loc[df.index[12], "wx_temperature_2m_d2"] = 999  # impossible temperature
    df["y"] = df["y"].astype(object)
    df.loc[df.index[13], "y"] = "n/a"                    # non-numeric text
    out = validate_hourly(df, verbose=False)
    assert len(out) == 24 * 20                           # duplicate removed, gap re-inserted
    assert out["ts"].diff().dropna().eq(pd.Timedelta("1h")).all()
    assert out["y"].isna().sum() >= 5 and out["f"].isna().sum() >= 4
    assert out["wx_temperature_2m_d2"].isna().sum() >= 1


def test_fallback_chain():
    df = toy()
    pred = pd.Series(df["y"].to_numpy(), index=df.index)
    pred.iloc[200:210] = np.nan                          # model missing -> operator forecast
    df.loc[df.index[205:210], "f"] = np.nan              # operator missing too -> seasonal naive
    p, st = with_fallback(pred, df)
    assert st["fallback_operator"] == 5 and st["fallback_seasonal_naive"] == 5
    assert p.iloc[200:210].notna().all()


def test_gate_tolerates_missing_experts_and_actuals():
    df = toy(30)
    rng = np.random.default_rng(0)
    noise = lambda: rng.normal(0, 40, len(df))         # realistic: experts are noisy, not exact
    P = pd.DataFrame({"A": df["y"] + 10 + noise(), "B": df["y"] - 30 + noise(),
                      "C": df["y"] + 200 + noise()}, index=df.index)
    P.loc[P.index[100:150], "A"] = np.nan                 # one expert unavailable for two days
    df.loc[df.index[300:330], "y"] = np.nan               # actuals missing (must not poison the weights)
    pred, W = aggregate_eg(df, P, eta=10)
    assert pred.notna().all()
    assert np.isfinite(W[["A", "B", "C"]].to_numpy()).all()
    assert W["C"].iloc[-1] < 0.2                          # the biased expert keeps only a small weight
    late = df.index[-24 * 5:]                             # mixing beats the best single expert
    assert (pred[late] - df.loc[late, "y"]).abs().mean() < (P.loc[late, "A"] - df.loc[late, "y"]).abs().mean()


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
