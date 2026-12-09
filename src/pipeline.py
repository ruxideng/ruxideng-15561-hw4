"""Run one method specification end to end: experts -> gate (tuned on validation) -> test predictions.

Specs are plain dicts so that every iteration (version) and every ablation is one line of configuration.
Gate settings and initial weights use validation outcomes available before the first test forecast.
Experts are trained separately for the validation and test periods, with a 48-hour information gap.
"""
from __future__ import annotations

import itertools

import pandas as pd

from aggregation import aggregate_eg, aggregate_hedge, ood_distance, simplex_stack
from config import TEST_START, VAL_START
from evaluate import norm_mae
from experts import expert, expert_matrix
from validate import with_fallback

BASE4 = ["E0_oper", "E1_bias", "E2_level", "E3_anchor"]
V12_EXPERTS = BASE4 + ["E4_fast3", "E5_slow28", "E7_analog", "E6_anchor28"]
V12 = {"kind": "eg", "experts": V12_EXPERTS, "warm": True}

HEDGE_GRID = list(itertools.product([1, 2, 5, 10, 20, 50, 100], [0.9, 0.95, 0.98, 0.99, 1.0]))
EG_GRID = [0.5, 1, 2, 5, 10, 20, 50]
KAPPA_GRID = [0, 0.1, 0.25, 0.5, 1, 2, 5]


def run_spec(df: pd.DataFrame, spec: dict, seed: int = 0, tag: str = "", verbose: bool = False) -> dict:
    """Return {'pred': test predictions (with fallback), 'val': validation score, 'weights', 'info'}."""
    kind, info = spec["kind"], {}
    # The split is UTC, but forecast days are local. Use the same D-2 feedback rule
    # at the split that the online gates use during the test period.
    first_test_day = df.loc[df["ts"] >= TEST_START].groupby("ba")["date"].min()
    last_feedback_day = df["ba"].map(first_test_day - pd.Timedelta(days=2))
    validation_rows = df.index[
        (df["ts"] >= VAL_START) & (df["ts"] < TEST_START) & (df["date"] <= last_feedback_day)
    ]
    if kind == "single":
        name = "single:" + spec["cfg"]
        pv = expert(df, name, VAL_START, TEST_START, seed, tag)
        pt = expert(df, name, TEST_START, None, seed, tag)
        val, W = norm_mae(df, pv.loc[pv.index.intersection(validation_rows)]), None
    else:
        Pv = expert_matrix(df, spec["experts"], VAL_START, TEST_START, seed, tag)
        Pv = Pv.loc[Pv.index.intersection(validation_rows)]
        Pt = expert_matrix(df, spec["experts"], TEST_START, None, seed, tag)
        blocks = spec.get("blocks", False)
        if kind == "hedge":
            scores = {(e, f): norm_mae(df, aggregate_hedge(df, Pv, e, f, blocks)[0]) for e, f in HEDGE_GRID}
            (eta, forget), val = min(scores.items(), key=lambda kv: kv[1])
            kappa = 0.0
            if spec.get("ood"):
                ov = ood_distance(df, Pv.index, VAL_START)
                ks = {k: norm_mae(df, aggregate_hedge(df, Pv, eta, forget, blocks, ov, k)[0]) for k in KAPPA_GRID}
                kappa = min(ks, key=ks.get)
                val = ks[kappa]
            ot = ood_distance(df, Pt.index, TEST_START)
            pt, W = aggregate_hedge(df, Pt, eta, forget, blocks, ot, kappa)
            info = {"eta": eta, "forget": forget, "kappa": kappa}
        elif kind == "stack":
            pt, W = simplex_stack(df, Pv, Pt, blocks)
            val = norm_mae(df, simplex_stack(df, Pv, Pv, blocks)[0])   # in-sample on validation
            info = {"note": "validation score is in-sample for offline stacking"}
        elif kind == "eg":
            scores = {e: norm_mae(df, aggregate_eg(df, Pv, e, None, blocks)[0]) for e in EG_GRID}
            eta = min(scores, key=scores.get)
            val = scores[eta]
            w0 = simplex_stack(df, Pv, Pv, blocks)[1] if spec.get("warm") else None
            pt, W = aggregate_eg(df, Pt, eta, w0, blocks)
            info = {"eta": eta, "warm_start": bool(spec.get("warm"))}
        else:
            raise ValueError(f"unknown spec kind {kind}")
        info["single_expert_val"] = {c: round(norm_mae(df, Pv[c]), 5) for c in Pv.columns}
    pred, fallback = with_fallback(pt, df)
    info["prediction_sources"] = fallback
    if verbose:
        print("   ", info)
    return {"pred": pred, "val": val, "weights": W, "info": info}
