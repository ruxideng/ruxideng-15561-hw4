"""Create every figure shown on the webpage from the CSV files in results/.

Usage:  python src/make_figures.py        Output: figures/*.png
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402
import pandas as pd              # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from config import BA_NAMES, DEV_BAS, FIGURES, HOLDOUT_BAS, RESULTS  # noqa: E402

# Validated categorical palette (fixed order) + neutral ink / surface tokens.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200,
})
names = lambda bas: [BA_NAMES[b] for b in bas]


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(FIGURES / name, bbox_inches="tight")
    plt.close(fig)
    print("  wrote", name)


def bars(ax, x, h, width, color, label=None):
    return ax.bar(x, h, width, color=color, label=label, edgecolor=SURFACE, linewidth=2, zorder=3)


def fig_iterations() -> None:
    it = pd.read_csv(RESULTS / "iteration_log.csv")
    base = pd.read_csv(RESULTS / "baselines.csv")
    b = base[base.model == "operator_bias7"].MAPE.mean()
    fig, ax = plt.subplots(figsize=(10, 4.4))
    x = np.arange(len(it))
    ax.axhline(b, color=SERIES[1], lw=2, ls="--", zorder=2)
    ax.text(-0.3, b + 0.006, f"strongest baseline {b:.2f}%", color=INK2, ha="left", va="bottom")
    ax.plot(x, it.mean_MAPE, color=SERIES[0], lw=2, zorder=3)
    kept = it.decision == "kept"
    ax.scatter(x[kept], it.mean_MAPE[kept], s=60, color=SERIES[0], zorder=4, edgecolor=SURFACE, linewidth=2,
               label="kept")
    ax.scatter(x[~kept], it.mean_MAPE[~kept], s=60, facecolor=SURFACE, edgecolor=SERIES[0], linewidth=2,
               zorder=4, label="tried and rejected")
    for i, r in it.iterrows():
        ax.annotate(f"{r.mean_MAPE:.2f}", (i, r.mean_MAPE), textcoords="offset points", xytext=(0, -16),
                    ha="center", color=INK2, fontsize=8)
    ax.set_xticks(x, it["version"])
    ax.set_ylabel("Mean MAPE over 6 grids (%)")
    ax.set_title("12 iterations to the final version (V12): test-period error of each version (lower is better)", loc="left")
    ax.set_ylim(it.mean_MAPE.min() - 0.04, max(b, it.mean_MAPE.max()) + 0.03)
    ax.legend(loc="center right")
    save(fig, "fig_iterations.png")


def fig_main_results() -> None:
    base = pd.read_csv(RESULTS / "baselines.csv").pivot(index="BA", columns="model", values="MAPE")
    v12 = pd.read_csv(RESULTS / "v12_metrics.csv", index_col="BA")["MAPE"]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    x, w = np.arange(len(DEV_BAS)), 0.26
    series = [("Operator day-ahead forecast", base.loc[DEV_BAS, "operator"], SERIES[2]),
              ("Strongest baseline (operator + 7-day bias)", base.loc[DEV_BAS, "operator_bias7"], SERIES[1]),
              ("Final version (V12)", v12.loc[DEV_BAS], SERIES[0])]
    for k, (lab, vals, col) in enumerate(series):
        rects = bars(ax, x + (k - 1) * w, vals.to_numpy(), w, col, lab)
        for r_, v in zip(rects, vals):
            ax.text(r_.get_x() + r_.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", fontsize=7.5, color=INK2)
    ax.set_xticks(x, names(DEV_BAS))
    ax.set_ylabel("MAPE on 2026 test period (%)")
    ax.set_title("Day-ahead load forecast error by grid (lower is better)", loc="left")
    ax.legend(loc="upper left")
    save(fig, "fig_main_results.png")


def fig_drift() -> None:
    d = pd.read_csv(RESULTS / "diagnostics_operator_drift.csv", index_col="ba").loc[DEV_BAS]
    cols = ["2024", "2025", "2026 (test)"]
    shades = ["#a9c9f0", "#5f9be3", "#1d5fae"]   # one hue, light -> dark (sequential)
    fig, axes = plt.subplots(1, 6, figsize=(12, 3.2), sharey=True)
    for ax, ba in zip(axes, DEV_BAS):
        v = d.loc[ba, cols].to_numpy()
        rects = bars(ax, np.arange(3), v, 0.75, shades)
        for r_, val in zip(rects, v):
            ax.text(r_.get_x() + r_.get_width() / 2, val + (0.6 if val >= 0 else -2.6), f"{val:.1f}",
                    ha="center", fontsize=8, color=INK2)
        ax.axhline(0, color=MUTED, lw=1)
        ax.set_xticks(range(3), ["2024", "2025", "2026"])
        ax.set_title(BA_NAMES[ba], fontsize=10)
    axes[0].set_ylabel("Midday operator bias\n(% of mean load)")
    fig.suptitle("The operator's midday error drifts year to year (actual - forecast, 10-15 h)",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    save(fig, "fig_operator_drift.png")


def fig_isne_sky() -> None:
    d = pd.read_csv(RESULTS / "diagnostics_isne_sky.csv")
    skies = ["clear", "partly cloudy", "overcast"]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    x, w = np.arange(3), 0.36
    for k, (t, col) in enumerate([("midday 10-15h", SERIES[1]), ("other hours", SERIES[0])]):
        v = d[d.time == t].set_index("sky").loc[skies, "bias_MW"].to_numpy()
        rects = bars(ax, x + (k - 0.5) * w, v, w, col, t)
        for r_, val in zip(rects, v):
            ax.text(r_.get_x() + r_.get_width() / 2, val + 8, f"{val:.0f}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x, ["clear sky", "partly cloudy", "overcast"])
    ax.set_ylabel("Mean error, actual - forecast (MW)")
    ax.set_title("ISO-NE 2026: the operator under-forecasts most on sunny middays", loc="left")
    ax.legend()
    save(fig, "fig_isne_solar_blind_spot.png")


def fig_weights() -> None:
    W = pd.read_csv(RESULTS / "v12_weights.csv").groupby("BA").mean(numeric_only=True).loc[DEV_BAS]
    labels = {"E0_oper": "operator (do no harm)", "E1_bias": "7-day bias", "E2_level": "level ML",
              "E3_anchor": "7-day anchored ML", "E4_fast3": "3-day bias", "E5_slow28": "28-day bias",
              "E7_analog": "weather-analog bias", "E6_anchor28": "28-day anchored ML"}
    fig, ax = plt.subplots(figsize=(10, 3.8))
    left = np.zeros(len(DEV_BAS))
    for k, c in enumerate(W.columns):
        ax.barh(names(DEV_BAS), W[c], left=left, color=SERIES[k], edgecolor=SURFACE, linewidth=2,
                label=labels.get(c, c), zorder=3)
        left += W[c].to_numpy()
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean gate weight in 2026")
    ax.set_title("What the gate learned: expert weights per grid", loc="left")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18), fontsize=8.5)
    ax.grid(axis="y", visible=False)
    save(fig, "fig_gate_weights.png")


def fig_regimes() -> None:
    r = pd.read_csv(RESULTS / "regime_analysis.csv")
    order = list(dict.fromkeys(r.regime))
    M = r.pivot(index="regime", columns="BA", values="gain_vs_baseline_%").loc[order, DEV_BAS]
    cmap = LinearSegmentedColormap.from_list("div", ["#c0392b", "#f2f1ee", "#2a78d6"])
    lim = np.nanmax(np.abs(M.to_numpy()))
    fig, ax = plt.subplots(figsize=(9, 4.6))
    im = ax.imshow(M.to_numpy(), cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M.iat[i, j]
            ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=8.5,
                    color="white" if abs(v) > 0.6 * lim else INK)
    ax.set_xticks(range(len(DEV_BAS)), names(DEV_BAS))
    ax.set_yticks(range(len(order)), order)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.85)
    cb.set_label("MAE reduction vs strongest baseline (%)")
    ax.set_title("Where the final version (V12) wins (blue) and where it still fails (red)", loc="left")
    save(fig, "fig_regimes.png")


def fig_case_week() -> None:
    p = pd.read_csv(RESULTS / "v12_test_predictions.csv", parse_dates=["ts"])
    d = p[p.ba == "ISNE"].copy()
    d["day"] = d.ts.dt.tz_convert("America/New_York").dt.normalize()
    daily = (d.actual - d.operator).abs().groupby(d.day).mean() - (d.actual - d.v12).abs().groupby(d.day).mean()
    week = daily.rolling(7).sum().idxmax()                   # week where V12 helped most
    w = d[(d.day > week - pd.Timedelta(days=7)) & (d.day <= week)]
    t = w.ts.dt.tz_convert("America/New_York")
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(t, w.actual, color=INK, lw=2, label="actual demand")
    ax.plot(t, w.operator, color=SERIES[2], lw=2, label="operator forecast")
    ax.plot(t, w.v12, color=SERIES[0], lw=2, label="final version (V12)")
    ax.set_ylabel("MW")
    ax.set_title(f"ISO-NE, week ending {week:%b %d, %Y}: V12 removes the operator's systematic gap", loc="left")
    ax.legend(loc="upper left", ncol=3)
    fig.autofmt_xdate()
    save(fig, "fig_case_week.png")


def fig_ablation() -> None:
    a = pd.read_csv(RESULTS / "ablation.csv")
    fig, ax = plt.subplots(figsize=(9, 4))
    cols = [SERIES[0] if i == 0 else "#a9c9f0" for i in range(len(a))]
    ax.barh(a.variant, a["mean_gain_vs_baseline_%"], color=cols, edgecolor=SURFACE, linewidth=2, zorder=3)
    for i, v in enumerate(a["mean_gain_vs_baseline_%"]):
        ax.text(v + 0.1, i, f"{v:.1f}%", va="center", fontsize=8.5, color=INK2)
    ax.invert_yaxis()
    ax.set_xlabel("Mean MAE reduction vs strongest baseline (%)")
    ax.set_title("Ablation (2026 test period): removing any component makes V12 worse", loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "fig_ablation.png")


def fig_holdout() -> None:
    m = pd.read_csv(RESULTS / "holdout_metrics.csv", index_col="BA").loc[HOLDOUT_BAS]
    s = pd.read_csv(RESULTS / "holdout_significance.csv", index_col="BA").loc[HOLDOUT_BAS]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    g = m["gain_vs_best_reference_%"]
    rects = bars(ax, np.arange(len(g)), g.to_numpy(), 0.6, SERIES[0])
    for r_, v, p in zip(rects, g, s["p_vs_best"]):
        ax.text(r_.get_x() + r_.get_width() / 2, v + 0.3, f"{v:.1f}%\np={p:.3f}" if p >= 0.001 else f"{v:.1f}%\np<0.001",
                ha="center", fontsize=8, color=INK2)
    ax.set_xticks(range(len(g)), names(HOLDOUT_BAS))
    ax.set_ylabel("MAE reduction vs best reference (%)")
    ax.set_title("Generalisation: frozen V12 on five grids never used in development", loc="left")
    ax.set_ylim(0, max(g) * 1.35)
    save(fig, "fig_holdout.png")


if __name__ == "__main__":
    for f in (fig_iterations, fig_main_results, fig_drift, fig_isne_sky, fig_weights, fig_regimes,
              fig_case_week, fig_ablation):
        f()
    if (RESULTS / "holdout_metrics.csv").exists():
        fig_holdout()
    else:
        print("  WARNING: hold-out results missing - run src/experiments.py --holdout-only first")
