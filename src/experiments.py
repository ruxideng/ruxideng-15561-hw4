"""Final-version (V12) experiments: results, significance, ablation, seeds, hold-out grids, regimes.

Outputs (results/):
  v12_test_predictions.csv      hourly 2026 predictions (actual, operator, baseline, v12)
  v12_metrics.csv               per-grid MAPE / MAE / gains
  v12_weights.csv               daily gate weights per grid
  significance_v12.csv          Diebold-Mariano tests
  ablation.csv                  remove one component at a time
  seeds.csv                     random-seed robustness (seeds 0, 1, 2)
  holdout_metrics.csv, holdout_significance.csv, holdout_weights.csv   unseen grids
  regime_analysis.csv, gain_by_month.csv, worst_days.csv               where it wins / fails

Usage:  python src/experiments.py   [--development-only | --holdout-only]
"""
from __future__ import annotations

import pandas as pd
from pandas.tseries.holiday import USFederalHolidayCalendar

from config import DEV_BAS, HOLDOUT_BAS, RESULTS
from evaluate import baseline_strongest, eval_mask, score, significance
from features import load
from pipeline import V12, V12_EXPERTS, run_spec


def drop(*names: str) -> dict:
    return {**V12, "experts": [e for e in V12_EXPERTS if e not in names]}


ABLATIONS = [
    ("full final version (V12)", V12),
    ("- weather-analog anchor (E7)", drop("E7_analog")),
    ("- 28-day anchored ML expert (E6)", drop("E6_anchor28")),
    ("- all anchored ML experts (E3, E6)", drop("E3_anchor", "E6_anchor28")),
    ("- level ML expert (E2)", drop("E2_level")),
    ("- do-no-harm operator expert (E0)", drop("E0_oper")),
    ("- training-free anchors (E1, E4, E5, E7)", drop("E1_bias", "E4_fast3", "E5_slow28", "E7_analog")),
    ("Hedge gate instead of exponentiated gradient", {**V12, "kind": "hedge"}),
    ("EG gate without warm start", {**V12, "warm": False}),
]


def mean_weights(W: pd.DataFrame) -> pd.DataFrame:
    W = W.copy()
    W["BA"] = W.pop("key").str.split("|").str[0]
    return W.groupby("BA").mean()


def regime_analysis(df: pd.DataFrame, pred: pd.Series) -> None:
    d = df[eval_mask(df)].assign(v12=pred, base=lambda x: baseline_strongest(x))
    for c in ("v12", "base", "f"):
        d[f"ae_{c}"] = (d.y - d[c]).abs()
    T = "wx_temperature_2m_d2"
    q = lambda c, p: d.groupby("ba")[c].transform(lambda s: s.quantile(p))
    hol = USFederalHolidayCalendar().holidays("2026-01-01", "2026-12-31")
    masks = {
        "all hours": pd.Series(True, index=d.index),
        "midday clear (10-15h, cloud<30%)": d.hour.between(10, 15) & (d.wx_cloud_cover_d2 < 30),
        "midday cloudy (10-15h)": d.hour.between(10, 15) & (d.wx_cloud_cover_d2 >= 30),
        "night (0-5h)": d.hour.between(0, 5),
        "extreme hot (>= p95 temperature)": d[T] >= q(T, 0.95),
        "extreme cold (<= p5 temperature)": d[T] <= q(T, 0.05),
        "peak load (>= p95 demand)": d.y >= q("y", 0.95),
        "federal holidays": d.date.isin(hol),
        "weekends": d.date.dt.dayofweek >= 5,
    }
    rows = []
    for ba in DEV_BAS:
        g = d[d.ba == ba]
        for name, m in masks.items():
            s = g[m.loc[g.index]]
            rows.append({"BA": ba, "regime": name, "hours": len(s), "MAE_operator": s.ae_f.mean(),
                         "MAE_baseline": s.ae_base.mean(), "MAE_v12": s.ae_v12.mean(),
                         "gain_vs_baseline_%": 100 * (1 - s.ae_v12.mean() / s.ae_base.mean())})
    pd.DataFrame(rows).to_csv(RESULTS / "regime_analysis.csv", index=False)
    d["month"] = d.date.dt.month
    M = d.groupby(["ba", "month"]).apply(lambda g: 100 * (1 - g.ae_v12.mean() / g.ae_base.mean())).unstack(0)
    M[DEV_BAS].to_csv(RESULTS / "gain_by_month.csv")
    dd = d.groupby(["ba", "date"]).agg(MAE_v12=("ae_v12", "mean"), MAE_baseline=("ae_base", "mean"),
                                       mean_load=("y", "mean"), tmin=(T, "min"), tmax=(T, "max"))
    dd["v12_error_%_of_load"] = 100 * dd.MAE_v12 / dd.mean_load
    dd.sort_values("v12_error_%_of_load", ascending=False).groupby("ba").head(3).reset_index() \
      .to_csv(RESULTS / "worst_days.csv", index=False)


def development() -> None:
    df = load()

    print("final version (V12) on development grids")
    out = run_spec(df, V12, verbose=True)
    pred = out["pred"]
    s = score(df, pred, DEV_BAS)
    s.to_csv(RESULTS / "v12_metrics.csv")
    m = eval_mask(df)
    pd.DataFrame({"ts": df.loc[m, "ts"], "ba": df.loc[m, "ba"], "hour": df.loc[m, "hour"],
                  "actual": df.loc[m, "y"], "operator": df.loc[m, "f"],
                  "baseline": baseline_strongest(df)[m], "v12": pred[m]}).round(1) \
      .to_csv(RESULTS / "v12_test_predictions.csv", index=False)
    W = out["weights"].copy()
    W["BA"] = W.pop("key")
    W.rename_axis("date").to_csv(RESULTS / "v12_weights.csv")
    significance(df, pred, DEV_BAS).to_csv(RESULTS / "significance_v12.csv")
    regime_analysis(df, pred)
    print(s[["MAPE", "MAPE_baseline", "gain_vs_baseline_%"]].round(2).to_string())

    print("ablation")
    rows = []
    for name, spec in ABLATIONS:
        o = run_spec(df, spec)
        sc = score(df, o["pred"], DEV_BAS)
        rows.append({"variant": name, "val_norm_MAE": o["val"], "mean_MAPE": sc["MAPE"].mean(),
                     "mean_gain_vs_baseline_%": sc["gain_vs_baseline_%"].mean(),
                     **{f"MAPE_{ba}": sc.loc[ba, "MAPE"] for ba in DEV_BAS}})
        print(f"  {name:45s} gain={rows[-1]['mean_gain_vs_baseline_%']:.1f}%")
    pd.DataFrame(rows).to_csv(RESULTS / "ablation.csv", index=False)

    print("random seeds")
    rows = []
    for seed in (0, 1, 2):
        sc = score(df, run_spec(df, V12, seed=seed)["pred"], DEV_BAS)
        rows.append({"seed": seed, "mean_MAPE": sc["MAPE"].mean(),
                     "mean_gain_vs_baseline_%": sc["gain_vs_baseline_%"].mean(),
                     **{f"MAPE_{ba}": sc.loc[ba, "MAPE"] for ba in DEV_BAS}})
        print(f"  seed {seed}: gain={rows[-1]['mean_gain_vs_baseline_%']:.2f}%")
    pd.DataFrame(rows).to_csv(RESULTS / "seeds.csv", index=False)



def holdout() -> None:
    print("hold-out grids (method frozen)")
    dh = load(holdout=True)
    oh = run_spec(dh, V12, tag="holdout_", verbose=True)
    sh = score(dh, oh["pred"], HOLDOUT_BAS)
    sh.to_csv(RESULTS / "holdout_metrics.csv")
    significance(dh, oh["pred"], HOLDOUT_BAS).to_csv(RESULTS / "holdout_significance.csv")
    mean_weights(oh["weights"]).to_csv(RESULTS / "holdout_weights.csv")
    print(sh[["MAPE", "MAPE_baseline", "MAPE_operator", "gain_vs_best_reference_%"]].round(2).to_string())


if __name__ == "__main__":
    import sys
    if "--holdout-only" not in sys.argv:
        development()
    if "--development-only" not in sys.argv:
        holdout()
