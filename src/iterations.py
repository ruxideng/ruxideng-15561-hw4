"""Re-run the full development history: versions V0 ... V12 (V12 = final version).

Each version is scored on the 2026 test period against the strongest baseline and on the 2025-H2
validation period (scale-free normalised MAE). Output: results/iteration_log.csv

Usage:  python src/iterations.py
"""
from __future__ import annotations

import time

import pandas as pd

from config import DEV_BAS, RESULTS
from evaluate import score
from features import load
from pipeline import BASE4, V12, run_spec

VERSIONS = [
    ("V0", "Residual LightGBM on the operator's error (level expert)", {"kind": "single", "cfg": ""}),
    ("V1", "+ solar physics features (clear-sky index, capacity proxy)", {"kind": "single", "cfg": "solar"}),
    ("V2", "Anchored-deviation learning on a 7-day anchor", {"kind": "single", "cfg": "anchor,solar"}),
    ("V3", "Online Hedge gate over 4 experts incl. do-no-harm operator", {"kind": "hedge", "experts": BASE4}),
    ("V4", "Hedge gate with per-(grid, hour-block) weights", {"kind": "hedge", "experts": BASE4, "blocks": True}),
    ("V5", "Offline convex stacking gate per (grid, hour block)", {"kind": "stack", "experts": BASE4, "blocks": True}),
    ("V6a", "Anchored expert + degree-hour anomalies (single expert)", {"kind": "single", "cfg": "anchor,solar,hdd"}),
    ("V6b", "+ linear-leaf trees to extrapolate (single expert)", {"kind": "single", "cfg": "anchor,solar,hdd,lintree"}),
    ("V7", "Hedge gate + support-aware damping of the level expert", {"kind": "hedge", "experts": BASE4, "ood": True}),
    ("V8", "Exponentiated-gradient gate, warm start", {"kind": "eg", "experts": BASE4, "warm": True}),
    ("V9", "+ training-free 3-day and 28-day anchors", {"kind": "eg", "experts": BASE4 + ["E4_fast3", "E5_slow28"], "warm": True}),
    ("V10", "+ anchored-deviation expert on a 28-day anchor",
     {"kind": "eg", "experts": BASE4 + ["E4_fast3", "E5_slow28", "E6_anchor28"], "warm": True}),
    ("V11", "EG gate with per-(grid, hour-block) weights",
     {"kind": "eg", "experts": BASE4 + ["E4_fast3", "E5_slow28", "E6_anchor28"], "warm": True, "blocks": True}),
    ("V12", "+ weather-analog anchor (= final version)", V12),
]


# Decision taken after each version (based on validation and the diagnosis that followed).
KEPT = {"V0", "V2", "V3", "V8", "V9", "V10", "V12"}


def main() -> None:
    df = load()
    rows = []
    for rid, desc, spec in VERSIONS:
        t0 = time.time()
        out = run_spec(df, spec)
        s = score(df, out["pred"], DEV_BAS)
        row = {"version": rid, "description": desc, "decision": "kept" if rid in KEPT else "rejected",
               "val_norm_MAE": out["val"],
               "mean_MAPE": s["MAPE"].mean(), "mean_gain_vs_baseline_%": s["gain_vs_baseline_%"].mean(),
               "grids_beating_baseline": int((s["gain_vs_baseline_%"] > 0).sum()),
               "gate_params": {k: v for k, v in out["info"].items() if k in ("eta", "forget", "kappa", "warm_start")}}
        for ba in DEV_BAS:
            row[f"MAPE_{ba}"] = s.loc[ba, "MAPE"]
            row[f"gain_{ba}_%"] = s.loc[ba, "gain_vs_baseline_%"]
            row[f"gain_cold_{ba}_%"] = s.loc[ba].get("gain_extreme_cold_%")
        rows.append(row)
        print(f"{rid:4s} val={out['val']:.5f}  mean MAPE={row['mean_MAPE']:.3f}  "
              f"gain={row['mean_gain_vs_baseline_%']:.1f}%  ({time.time() - t0:.0f}s)")
    pd.DataFrame(rows).to_csv(RESULTS / "iteration_log.csv", index=False)


if __name__ == "__main__":
    main()
