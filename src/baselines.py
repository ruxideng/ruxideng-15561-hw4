"""Reference forecasts on the 2026 test period, scored on exactly the hours used for every model.

  seasonal_naive     demand at the same hour one week earlier            (non-AI)
  operator           the grid operator's own day-ahead forecast          (industry; itself ML-based)
  operator_bias7     operator + 7-day same-hour bias correction          (non-AI; strongest baseline)
  lightgbm_direct    LightGBM predicting demand from weather + calendar + lagged demand,
                     without the operator forecast                       (generic ML alternative)

Output: results/baselines.csv     Usage: python src/baselines.py
"""
from __future__ import annotations

import os
import warnings

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")
warnings.filterwarnings("ignore")

import lightgbm as lgb  # noqa: E402
import pandas as pd     # noqa: E402

from config import DEV_BAS, GAP_HOURS, RESULTS, TEST_START  # noqa: E402
from evaluate import baseline_strongest, score               # noqa: E402
from experts import PARAMS                                    # noqa: E402
from features import load                                     # noqa: E402


def lightgbm_direct(df: pd.DataFrame) -> pd.Series:
    df["y_l48"] = df.groupby("ba")["y"].shift(48)
    X = ["hour", "dow", "month"] + [c for c in df if c.startswith("wx_") and c.endswith("_d2")] + ["y_l48", "y_l168"]
    out = pd.Series(float("nan"), index=df.index)
    for ba in df["ba"].unique():
        d = df[df["ba"] == ba]
        tr = d[(d["ts"] < TEST_START - pd.Timedelta(hours=GAP_HOURS)) & d["y"].notna()]
        te = d[d["ts"] >= TEST_START]
        m = lgb.LGBMRegressor(**dict(PARAMS, n_estimators=600, num_leaves=31, random_state=0)).fit(tr[X], tr["y"])
        out.loc[te.index] = m.predict(te[X])
    return out


def main() -> pd.DataFrame:
    df = load()
    preds = {"seasonal_naive": df["y_l168"], "operator": df["f"], "operator_bias7": baseline_strongest(df),
             "lightgbm_direct": lightgbm_direct(df)}
    rows = []
    for name, p in preds.items():
        s = score(df, p, DEV_BAS)
        for ba in DEV_BAS:
            rows.append({"model": name, "BA": ba, "MAPE": s.loc[ba, "MAPE"], "MAE": s.loc[ba, "MAE"],
                         "hours": s.loc[ba, "hours"]})
    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "baselines.csv", index=False)
    print(out.pivot(index="model", columns="BA", values="MAPE")[DEV_BAS].round(2).to_string())
    return out


if __name__ == "__main__":
    main()
