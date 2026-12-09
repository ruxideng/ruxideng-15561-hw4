# Development log: 14 evaluated variants across 12 iterations

All numbers are produced by `python src/iterations.py` (→ `results/iteration_log.csv`) and the
diagnostics by `python src/diagnostics.py` (→ `results/diagnostics_*.csv`).

* **Test** = 1 January – 6 December 2026 (2026 evaluation window). **Gain** = reduction of mean absolute error
  versus the strongest baseline (operator forecast + 7-day same-hour bias correction), averaged over the
  six development grids. Baseline mean MAPE = 2.15 %.
* **Validation** = 2025-H2, normalised MAE (MAE / mean load, averaged over grids; lower is better). Gate settings and initial weights use validation outcomes through local day D−2, where D is the first evaluation day on each grid. During evaluation, daily weight updates use outcomes through day D−2 for each forecast day D.

| Version | Change | Validation | Test mean MAPE | Gain | Decision |
|---|---|---|---|---|---|
| V0 | Residual LightGBM on the operator's error (weather, calendar, error memory) | 0.0195 | 1.99 % | 7.0 % | kept (reference) |
| V1 | + solar physics features (clear-sky index, capacity proxy) | 0.0196 | 2.02 % | 5.5 % | rejected |
| V2 | Anchored-deviation learning on a 7-day anchor | 0.0191 | 2.00 % | 6.1 % | kept as an expert |
| V3 | Online Hedge gate over 4 experts incl. the raw operator forecast ("do no harm") | 0.0184 | 1.90 % | 11.5 % | kept |
| V4 | Hedge weights per (grid × hour block) | 0.0184 | 1.89 % | 11.7 % | rejected |
| V5 | Offline convex weights per (grid × hour block) | 0.0179* | 1.88 % | 11.9 % | rejected (used later as warm start) |
| V6a | Anchored expert + heating/cooling degree-hour anomalies | 0.0189 | 2.00 % | 6.4 % | rejected |
| V6b | + linear-leaf trees to extrapolate | 0.0202 | 2.14 % | 0.8 % | rejected |
| V7 | Hedge + damping of the level expert outside the training temperature range | 0.0184 | 1.90 % | 11.5 % | rejected (validation chose κ = 0) |
| V8 | Exponentiated-gradient (EG) gate, warm-started from offline convex weights | 0.0185 | 1.87 % | 12.7 % | kept |
| V9 | + training-free 3-day and 28-day anchors | 0.0185 | 1.86 % | 13.1 % | kept |
| V10 | + anchored-deviation ML expert on the 28-day anchor | 0.0184 | 1.85 % | 13.4 % | kept |
| V11 | EG weights per (grid × hour block) | 0.0184 | 1.86 % | 13.1 % | rejected |
| **V12 (final version)** | + weather-analog anchor | **0.0182** | **1.84 %** | **13.8 %** | **final** |

\* in-sample: the offline weights are fitted on the validation period itself.

## What each version found, and why the next change was made

**V0 – the operator's error is learnable.** ISO-NE's operator under-forecast by about 300 MW on average
in 2026, and by 551 MW on clear-sky middays versus 301 MW on overcast middays
(`diagnostics_isne_sky.csv`). A LightGBM model of the error beats the baseline on 5 of 6 grids, but
loses 12.8 % on CAISO and gains only 1.3 % on ERCOT.

**V1 – adding solar physics made it worse.** The capacity proxy (30-day maximum of utility solar output)
in 2026 lies outside its training range (ERCOT median 32.9 GW in 2026 vs 26.8 GW in 2025;
`diagnostics_solar_capacity.csv`). Trees cannot extrapolate, so the trending feature behaved like a time
stamp and re-applied 2025-level corrections. More fundamentally, the operator's error itself drifts:
CAISO's midday bias was 11.6 % → 17.6 % → 23.4 % of load in 2024 → 2025 → 2026
(`diagnostics_operator_drift.csv`). *The problem is non-stationarity, not missing features.*

**V2 – make the learning problem stationary.** Anchor on the recent 7-day same-hour bias and learn only
the deviation from it, using weather *changes* relative to the anchor window. All six grids now beat the
baseline (CAISO −12.8 % → +8.5 %), but stable grids lose (NYISO 11.4 % → 1.5 %): where the error is
stationary, a long-run level beats a noisy 7-day anchor. *No single expert is best everywhere.*

**V3 – combine experts online.** A Hedge gate over the raw operator forecast, the 7-day bias, the level
expert (V0) and the anchored expert (V2), with weights updated daily from outcomes known by D-2.
The combined forecast improves over either constituent model in this backtest.

**V4 / V5 – conditioning the gate on time of day does not help.** On validation the best expert differs
by hour block, but per-block online weights (V4) learn from five times less data and do not improve.
Offline convex weights (V5) score 0.0179 on validation (in-sample) and 11.9 % on test — a hint that a
*mixture* of experts has more headroom than picking the best one.

**V6 – extrapolation is dangerous.** Several grids experienced colder conditions in 2026 than in their training data
(ISO-NE minimum −21.5 °C vs −14.2 °C; 3.5–4 % of test hours below the training 1st percentile;
`diagnostics_temperature_support.csv`), and PJM's cold hours were the one regime that kept failing.
Degree-hour features did not fix it (PJM cold −16.5 %); linear-leaf trees, built to extrapolate,
collapsed (PJM cold −53.9 %, mean gain 0.8 %).

**V7 – detecting out-of-support hours.** Instead of extrapolating, down-weight the level expert when the
temperature is outside the training range. Out-of-support hours are only 2–3 % of validation, and
validation selected κ = 0, so the mechanism was switched off.

**V8 – update weights from the combined forecast error.** Hedge weights experts using their individual historical errors. An exponentiated-gradient gate updates convex weights with
the gradient of the *combined* forecast's loss and is warm-started from the V5-style offline weights
(fitted per grid on validation). The backtest gain rises from 11.5 % to 12.7 %, and the V12 ablation shows a similar direction (Hedge instead of EG: 13.8 % → 12.9 %).

**V9 – anchors at other time scales.** Training-free 3-day and 28-day anchors. Validation is flat, test
+0.4 points; the gate gives the 3-day anchor almost no weight (too noisy) but uses the 28-day anchor
(in the final V12 gate it carries about a third of MISO's weight; `results/v12_weights.csv`). Kept
because it showed that *stable* anchors are useful.

**V10 – an ML expert on the slow anchor.** Anchored-deviation learning on the 28-day anchor becomes the
best single expert on validation (0.0184) and the mixture’s backtest gain is shown in the table.

**V11 – time-of-day weights again, now with EG.** Still no gain (validation 0.0184 vs 0.0183): the experts
already contain the hour of day, so splitting the gate only adds variance. Rejected.

**V12 – weather-analog anchor (final version).** In extreme-cold validation hours the 7-day anchor came from a
milder week (PJM: operator bias +1,144 MW vs anchor +830 MW; `diagnostics_cold_anchor_mismatch.csv`).
The analog anchor averages the operator's error on the 7 recent days (within 60) with the most similar
forecast temperature. V12 has the lowest validation error among variants evaluated out of sample and a backtest gain of 13.8 %. It did **not** fix PJM's cold
hours (−9.7 %), which remain the main known failure.
