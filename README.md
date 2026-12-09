# Correcting grid operators' day-ahead load forecasts (15.561 HW4)

**Webpage:** https://ruxideng.github.io/ruxideng-15561-hw4/site/  (source in `site/`)

Every US grid operator publishes a **day-ahead forecast of hourly electricity demand**; it drives
generator scheduling and day-ahead prices. This project learns *where and how those official forecasts
are systematically wrong* and corrects them for the next day.

* **Input** (for each hour of tomorrow, day D): the operator's own day-ahead forecast, archived
  **48-hour-ahead** weather forecasts, calendar fields, and the operator's past errors up to day D-2.
* **Output**: a corrected hourly demand forecast for day D (MW).
* **Final version (V12)**, reached after 12 iterations (V0 → V12): eight correction "experts" (the raw operator forecast, simple bias anchors,
  and LightGBM models that learn the operator's error) combined by an **online exponentiated-gradient
  gate** that only uses information available when the forecast is issued.

On the 2026 test period (never used for training) the final version (V12) reduces the mean absolute error of the
**strongest baseline** (operator forecast + 7-day bias correction) by **13.8 %** on average across six
grids (mean MAPE 2.15 % → 1.84 %), and beats each grid's best reference with Diebold–Mariano
p < 0.05 on all six grids. The webpage explains the problem, the 12 iterations (V0–V12), the evaluation
and the limitations; this README explains how to reproduce every number and figure.

---

## Repository layout

```
run_all.py                 one command that reproduces everything (calls the scripts below in order)
requirements.txt           pinned Python dependencies
src/
  config.py                paths, grids, weather points, time splits
  download_data.py         downloads EIA-930 + Open-Meteo data            -> data/raw/        (git-ignored)
  prepare.py               parses + validates into hourly tables          -> data/processed/
  validate.py              input validation and fallback logic (error handling)
  features.py              leakage-safe features (weather anomalies, solar geometry, error memory)
  experts.py               the eight correction experts (E0-E7)
  aggregation.py           gates: Hedge, offline convex stacking, exponentiated gradient (EG)
  pipeline.py              runs one method specification end to end (tuning on validation)
  evaluate.py              metrics, regime breakdown, Diebold-Mariano tests
  diagnostics.py           data analyses that motivated the design      -> results/diagnostics_*.csv
  baselines.py             reference forecasts                          -> results/baselines.csv
  iterations.py            re-runs versions V0-V12                         -> results/iteration_log.csv
  experiments.py           V12 results, significance, ablation, seeds, hold-out grids, regimes
  make_figures.py          every figure on the webpage                   -> figures/*.png
tests/test_robustness.py   tests for unexpected inputs (missing columns, gaps, outliers, missing data)
site/                      the project webpage (index.html + style.css; figures are loaded from figures/)
ITERATIONS.md              development log of versions V0-V12 (what was tried, what failed, why)
data/processed/            the exact hourly tables used for all results (evaluation data, ~5 MB)
results/                   every number shown on the webpage (CSV)
figures/                   every figure shown on the webpage (PNG)
```

## Reproducing the results

Requires Python 3.11+ (tested on 3.13, Windows 11, CPU only — no GPU, no API keys).

```bash
pip install -r requirements.txt
python run_all.py                  # download -> prepare -> tests -> diagnostics -> baselines
                                   #   -> iterations -> experiments -> figures
```

Runtime on a laptop CPU: ~5 min of downloads (~300 MB) and ~25 min of computation (most of it in the
Hedge-gate grid searches of versions V3/V4/V7 and the ablation). Steps can be run individually, e.g.
`python run_all.py --skip-download` or `python run_all.py --from experiments`, or each script on its own
(`python src/baselines.py`, ...). LightGBM is seeded, so results are deterministic on the same platform;
`results/seeds.csv` shows the spread across three seeds (13.76 % / 14.00 % / 13.84 % mean gain).

**Note on the weather API:** Open-Meteo's free tier is rate-limited. `download_data.py` saves each city
as soon as it is downloaded and backs off on HTTP 429, so if it stops, simply re-run it later and it
resumes. `data/processed/` is committed, so every step after `prepare` can be reproduced without
downloading anything (`python run_all.py --from tests`).

### Where each webpage number comes from

| Webpage content | File | Produced by |
|---|---|---|
| Baselines (seasonal naive, operator, operator + bias, LightGBM direct) | `results/baselines.csv` | `src/baselines.py` |
| Problem analysis: error drift, solar blind spot, cold snaps | `results/diagnostics_*.csv` | `src/diagnostics.py` |
| 12 iterations (V0–V12) | `results/iteration_log.csv` | `src/iterations.py` |
| V12 per-grid results, gate weights, hourly predictions | `results/v12_metrics.csv`, `v12_weights.csv`, `v12_test_predictions.csv` | `src/experiments.py` |
| Significance tests | `results/significance_v12.csv` | `src/experiments.py` |
| Ablation, random seeds | `results/ablation.csv`, `results/seeds.csv` | `src/experiments.py` |
| Where it wins / fails | `results/regime_analysis.csv`, `gain_by_month.csv`, `worst_days.csv` | `src/experiments.py` |
| Generalisation to unseen grids | `results/holdout_metrics.csv`, `holdout_significance.csv` | `src/experiments.py` |
| All figures | `figures/*.png` | `src/make_figures.py` |

## Data

| Source | What | Link |
|---|---|---|
| U.S. EIA, Hourly Electric Grid Monitor (EIA-930) | per grid and hour: the operator's day-ahead demand forecast, actual demand, solar generation | https://www.eia.gov/electricity/gridmonitor/ |
| Open-Meteo Previous Runs API | archived weather **forecasts** (not observations), 48 h before the valid time: temperature, dew point, cloud cover, solar radiation, wind | https://open-meteo.com/en/docs/previous-runs-api |

* **Development grids (6):** ISO New England, NYISO, PJM, MISO, ERCOT, CAISO.
  Weather = equal-weight mean of 5–6 major cities per grid (`src/config.py`).
* **Hold-out grids (5), used only once at the end with the method frozen:** Southern Company, TVA,
  Florida Power & Light, Duke Energy, SPP.
* **Period:** 2024-03-03 to 2026-12-06 (archived day-ahead weather forecasts start in early 2024).
* **Splits:** training < 2025-07-01 ≤ validation < 2026-01-01 ≤ **test (1 Jan – 6 Dec 2026, the latest data available)**. Gate
  hyper-parameters are selected on validation with experts trained before 2025-07-01; for the test period
  the experts are re-trained on all data before 2026-01-01. **The models are never trained on test data.**
* **No information leakage by construction:** for target day D only 48-h-ahead weather forecasts and
  demand/error data from day D-2 or earlier are used (a 48-h gap also separates training and prediction).
* **Evaluation hours:** every model is scored on exactly the same 47,257 test hours (hours where the
  actual demand, operator forecast, 7-day bias and seasonal-naive forecast all exist).

## Method in one paragraph

The operator's error is systematic and **drifts over time** (e.g. CAISO's midday under-forecast grew
from 11.6 % to 17.6 % to 23.4 % of load in 2024/2025/2026), so a model trained on past errors goes stale.
The final version (V12) therefore combines experts that adapt at different speeds: **anchored-deviation experts** learn only
the deviation from a recent bias "anchor" (7-day or 28-day) using weather *anomalies* relative to the
anchor window, which keeps every input stationary; a **level expert** learns the long-run error
structure; **training-free anchors** (3-, 7-, 28-day and a weather-analog anchor that averages the most
temperature-similar recent days) and the **raw operator forecast** ("do no harm") complete the set. An
**exponentiated-gradient gate** updates convex weights daily from the most recent *usable* day (D-2),
tracking the best mixture rather than the best single expert; it is warm-started from convex weights
fitted on the validation period.

## Main results (2026 test period, mean over 6 grids)

| Forecast | Mean MAPE | Type |
|---|---|---|
| Seasonal naive (same hour last week) | 8.66 % | non-AI |
| LightGBM direct (weather + calendar + lags, no operator forecast) | 3.85 % | generic ML |
| Operator day-ahead forecast | 3.77 % | industry (itself ML-based) |
| Operator + 7-day bias correction (**strongest baseline**) | 2.15 % | non-AI |
| **Final version (V12)** | **1.84 %** | this project |

Per grid (MAPE %, 2026 test period; Diebold–Mariano test against each grid's better reference):

| Grid | Operator | Strongest baseline | **Final version (V12)** | MAE reduction vs better reference | p-value |
|---|---|---|---|---|---|
| ISO-NE | 3.16 | 2.12 | **1.77** | 15.7 % | < 0.001 |
| NYISO | 2.65 | 2.14 | **1.87** | 11.8 % | < 0.001 |
| PJM | 3.53 | 2.36 | **1.85** | 20.8 % | < 0.001 |
| MISO | 2.50 | 1.59 | **1.41** | 11.6 % | < 0.001 |
| ERCOT | 1.70 | 1.83 | **1.63** | 3.9 % (vs operator) | 0.034 |
| CAISO | 9.10 | 2.87 | **2.52** | 12.2 % | < 0.001 |

* **Ablation** (`results/ablation.csv`): removing any single component lowers the test gain
  (13.8 % → 12.1–13.5 %); the largest drops come from removing the level ML expert or the anchored ML
  experts, and from replacing the exponentiated-gradient gate with Hedge (12.9 %).
* **Random seeds** (`results/seeds.csv`): 13.76 % / 14.00 % / 13.84 % mean gain for seeds 0 / 1 / 2.
* **Hold-out grids** (`results/holdout_*.csv`): the frozen method improves on the better reference in
  all five unseen grids (mean 8.2 %): SPP 14.6 %, TVA 10.1 %, Florida P&L 9.0 % (all p < 0.001),
  Duke 5.8 % (p = 0.056) and Southern Co. 1.7 % (p = 0.59, its bias-corrected baseline is already at
  0.44 % MAPE). Gains on unseen grids are smaller than on the development grids.
* **Development history**: [`ITERATIONS.md`](ITERATIONS.md) documents all 12 iterations (V0–V12), including the
  rejected ideas and why each next change was made.

## How the code handles errors and unexpected inputs

* **Schema / empty input** → `ValueError` with a clear message (`validate.validate_hourly`).
* **Non-numeric text, unparseable timestamps, duplicate hours** → coerced to NaN / dropped.
* **Gaps in the hourly series** → re-indexed to a regular grid, so "48 hours earlier" is never a
  different hour.
* **Implausible values** (demand or forecast ≤ 0, < 20 % or > 300 % of the grid median; weather outside
  physical ranges) → set to NaN (233 values in the development data).
* **Missing experts or missing actuals at prediction time** → the gate re-normalises weights over the
  available experts and skips updates on days without actuals; if no expert is available the forecast
  falls back to the operator forecast, then to the seasonal-naive forecast. Fallbacks are counted
  (189 of 48,960 test-period hours used the seasonal-naive fallback, all of them hours where the operator
  forecast itself was missing; these hours are excluded from scoring because no baseline exists there).
* **Missing raw files / interrupted downloads** → explicit error message telling you which script to
  re-run; the weather download resumes where it stopped.
* `python tests/test_robustness.py` runs five tests covering all of the above.

## Known limitations

* PJM's extreme-cold hours remain worse than the baseline (−9.7 %): the 2026 winter was colder than any
  winter in the training data, and three attempts to fix this (V6, V7, V12) did not.
* Gains are smallest in the highest-stakes hours of ISO-NE and NYISO (peak load: +3.9 % / +4.6 %).
* CAISO's raw operator forecast (9.1 % MAPE) likely differs in definition from EIA's demand series, so
  CAISO is only compared with the bias-corrected baseline.
* Point forecasts only (no uncertainty intervals).

## License and attribution

Code: MIT (see `LICENSE`). EIA-930 data is public-domain U.S. government data. Weather data © Open-Meteo,
CC BY 4.0.
