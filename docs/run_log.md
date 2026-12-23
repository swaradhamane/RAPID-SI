# RAPID: Run Log

> This log was written as the work happened. File names in it are the working names from that time: `eyewall_features_v3.csv` and `eyewall_features_v4.csv` are now `data/features.csv`, and the final model is reproduced by `train_rapid.py` (see `docs/model.md`).

One entry per run: what we tried, what happened, what we learned, and what we changed next.
Each run's files are saved in `results/run_XX/`.

**How every model run is tested:** leave-one-storm-out. Each of the 45 storms is hidden in turn, the model trains on the other 44, and it predicts the hidden storm. So every score comes from storms the model never saw.

**Scores used**
- RI warning: hit rate (share of real RI cases flagged), false alarm share (share of warnings that were wrong), AUC (0.5 = coin flip, 1 = perfect).
- Wind correction: MAE (average size of error, kt) and bias (average signed error, kt; negative = forecast too low).

---

## Run 00: Building the dataset (Dec 11-12, 2026)

**Goal:** one table with one row per storm time: inputs now, answers 24 h later.

**What we did**
- Best track (NOAA IBTrACS): real winds; labeled RI = wind up 30 kt or more in 24 h.
- WeatherNext forecasts (Google Weather Lab, FNV3P2 ensemble mean): 24 h wind forecast for each storm time.
- Environment (TC PRIMED, from ERA5 reanalysis): shear, ocean temperature, humidity, moisture, potential intensity, distance to land.
- Satellite (TC PRIMED microwave passes, GMI / AMSR2 / SSMIS): latest pass in the 6 h before each forecast; core coldness and eyewall closure.

**Result:** 673 rows, 45 Atlantic storms (2023-2026), 61 RI rows in 15 storms.

**Baseline: how good is WeatherNext alone?**

| Cases | n | MAE | Bias |
|---|---|---|---|
| All | 673 | 7.3 kt | -1.0 kt |
| RI | 61 | 15.5 kt | -12.2 kt |
| No RI | 612 | 6.5 kt | +0.1 kt |

**What we learned / changed**
- WeatherNext is accurate normally but runs low during RI. That is the gap we target.
- CYGNSS was tested as a real-wind check (13 storms, 243 times). It read far too low in strong storms (about -61 kt above 96 kt). Initial finding only; likely causes are signal saturation, rain, and missing the small eyewall. Dropped as a check for peak winds.
- TC PRIMED environment data is reanalysis, not satellite, so we added real microwave satellite inputs.
- 13 RI moments are missing from the table (Lee, Franklin, Idalia 2023; Oscar 2024): no matching WeatherNext forecast. Not yet fixed.

---

## Run 01: First models (Dec 13, 2026)

**Question:** can the 16 inputs (a) warn of RI and (b) correct WeatherNext's wind forecast?

**Setup**
- RI warning: logistic regression (balanced class weights) and boosted trees; warning when probability >= 0.5.
- Correction: boosted trees predicting WeatherNext's error; corrected = forecast + predicted error.
- Range: boosted trees predicting the 10th and 90th percentile error.
- Also ran each without satellite inputs to see if they help.

**Results: RI warning**

| Model | RI caught | False alarm share | AUC |
|---|---|---|---|
| WeatherNext alone (gain >= 30 kt) | 31/61 (51%) | 35% | 0.92 |
| Logistic, all 16 inputs | 48/61 (79%) | 58% | 0.93 |
| Logistic, no satellite | 52/61 (85%) | 57% | 0.93 |
| Boosted trees, all 16 inputs | 30/61 (49%) | 52% | 0.92 |

**Results: wind correction**

| Version | RI MAE | RI bias | No-RI MAE |
|---|---|---|---|
| WeatherNext raw | 15.5 kt | -12.2 kt | 6.5 kt |
| Corrected, all inputs | 15.1 kt | -12.2 kt | 6.9 kt |
| Corrected, no satellite | 15.0 kt | -12.2 kt | 6.9 kt |

**Results: range**
The 10-90% range should hold the real answer 80% of the time; it did 62% (52% during RI).

**What we learned**
- The RI warning works: it catches about 1.5x as many RI cases as WeatherNext alone, but with more false alarms.
- The correction failed: RI is only 9% of rows, so the model learned to predict about 0 error and ignored the rare big misses.
- Satellite inputs did not help yet.
- The range is too narrow.

**Changes for Run 02**
- Feed the RI warning probability into the correction, so the forecast is pushed up only when RI is likely.
- Weight RI rows more when training the correction.
- Tune the warning cutoff (catches vs false alarms).
- Try to recover the 13 missing RI moments.

**Files:** `results/run_01/test_results.csv`, `results/run_01/cv_predictions.csv`

---

## Run 02: Let the RI warning drive the correction (Dec 13, 2026)

**Question:** if the correction knows how likely RI is, does it fix the RI underestimate?

**Setup**
- RI probability computed with an inner test loop (5 groups of storms inside each training set), so the correction never sees a probability made from its own answers.
- A: one boosted-tree correction with the RI probability as an extra input; RI rows weighted 1x, 5x or 10x.
- B: an "RI expert" (ridge regression trained only on RI rows) and a "normal expert" (boosted trees on non-RI rows), blended by the RI probability.

**Results**

| Version | All MAE | RI MAE | RI bias | No-RI MAE | No-RI bias |
|---|---|---|---|---|---|
| WeatherNext raw | 7.3 | 15.5 | -12.2 | 6.5 | +0.1 |
| Run 01 correction | 7.6 | 15.1 | -12.2 | 6.9 | +1.2 |
| A, weight 1 | 7.8 | 16.3 | -13.2 | 7.0 | +1.1 |
| A, weight 5 | 8.0 | 14.1 | -9.2 | 7.4 | +1.6 |
| A, weight 10 | 8.1 | 13.9 | -8.2 | 7.5 | +1.8 |
| B, two experts | 8.6 | 12.7 | -4.5 | 8.2 | +3.5 |

**What we learned**
- Weighting RI and using two experts does push RI forecasts up: RI bias -12.2 to -4.5 kt.
- But normal cases got worse (6.5 to 8.2 kt). Every false alarm pushes a normal forecast up too.
- The correction is only as good as the warning. Next: cut false alarms, and leave normal forecasts alone.

---

## Run 03: Cut false alarms and only boost when warned (Dec 13, 2026)

**Setup**
- Warning: tune the cutoff inside each training set (best balance of catches and false alarms while catching at least 75%), and average logistic + boosted-tree probabilities.
- Correction: no "normal expert" any more (normal forecasts stay as WeatherNext made them). The RI expert's boost is (a) used only when warned, (b) scaled by the RI probability, or (c) scaled by the probability squared.

**Results: warning**

| Model | RI caught | False alarms | False alarm share |
|---|---|---|---|
| Logistic, cutoff 0.5 (Run 01) | 48/61 (79%) | 67 | 58% |
| Logistic, tuned cutoff | 46/61 (75%) | 80 | 63% |
| Logistic + trees average, cutoff 0.5 | 43/61 (70%) | 47 | 52% |
| Logistic + trees average, tuned cutoff | 48/61 (79%) | 79 | 62% |

**Results: correction**

| Version | All MAE | RI MAE | RI bias | No-RI MAE | No-RI bias |
|---|---|---|---|---|---|
| WeatherNext raw | 7.3 | 15.5 | -12.2 | 6.5 | +0.1 |
| Boost only when warned | 8.6 | 12.6 | -3.0 | 8.2 | +2.0 |
| Boost x probability | 7.8 | 12.2 | -4.5 | 7.4 | +2.0 |
| Boost x probability squared | 7.6 | 13.0 | -6.5 | 7.1 | +0.9 |

**What we learned**
- Tuning the cutoff backfired: it chose low cutoffs and added false alarms. Averaging two models cut false alarms from 67 to 47 but caught fewer.
- Scaling the boost by probability squared was the best balance: most of the RI gain while hurting normal cases the least.
- Two discoveries while checking the errors:
  - 81% of "false alarms" still strengthened by 15 kt or more (43% by 20 kt or more). They are mostly near misses, not wild errors.
  - Satellite bug: SSMIS (59% of passes, 91.7 GHz) reads about 38 K warmer than AMSR2 (89 GHz) for the same storms, so the same clouds looked different depending on the satellite.

---

## Run 04: Fix the satellite inputs (Dec 13, 2026)

**Setup**
- Put each sensor on its own scale (each value compared with that sensor's own average, in standard deviations), using all 2,200 passes and no RI labels.
- Added trends: change in eyewall closure, deep convection and core coldness between the latest pass and an earlier pass 3-24 h before forecast time (per 12 h). 405 rows have a trend.
- Compared four input sets with the same models (logistic + trees average, cutoff 0.5; boost x probability squared).

**Separation after the fix (mean, no RI vs RI):** eyewall closure 0.36 vs 1.28; closure trend -0.12 vs +0.53 (before the fix: 0.33 vs 0.60).

**Results**

| Inputs | RI caught | False alarms | AUC | RI MAE | All MAE |
|---|---|---|---|---|---|
| No satellite | 41/61 (67%) | 47 | 0.928 | 12.5 | 7.6 |
| Old satellite | 43/61 (70%) | 47 | 0.930 | 13.0 | 7.6 |
| Sensor-fixed | 43/61 (70%) | 46 | 0.931 | 13.1 | 7.6 |
| Sensor-fixed + trends | 42/61 (69%) | 47 | 0.931 | 13.3 | 7.6 |

**What we learned**
- The fix made satellite features separate RI much better on their own, but in the full model the gain was tiny.
- Likely reason: with 16+ inputs and only 61 RI cases, the model spreads its learning thin, and the environment inputs already carry similar information.

---

## Run 05: Smaller model so satellite inputs can matter (Dec 13, 2026)

**Setup**
- Compact logistic model: 6 core inputs (WeatherNext change, past 12 h change, deep shear, room to grow, mid humidity, core size), with and without 3 satellite inputs (eyewall closure, core coldness, closure trend).
- Two strengths of regularization (C = 0.05 strong, 0.5 weak); cutoffs 0.5, 0.6, 0.7.
- Also counted how many of the 30 RI cases WeatherNext missed (forecast gain under 30 kt) each model catches.

**Results (C = 0.05)**

| Model | Cutoff | RI caught | False alarms | Caught of 30 WeatherNext misses | AUC |
|---|---|---|---|---|---|
| No satellite | 0.5 | 52/61 (85%) | 88 | 23 | 0.935 |
| With satellite | 0.5 | 54/61 (89%) | 81 | 24 | 0.941 |
| No satellite | 0.6 | 45/61 (74%) | 62 | 17 | 0.935 |
| With satellite | 0.6 | 48/61 (79%) | 56 | 20 | 0.941 |
| No satellite | 0.7 | 37/61 (61%) | 43 | 9 | 0.935 |
| With satellite | 0.7 | 40/61 (66%) | 37 | 12 | 0.941 |

**What we learned**
- In the compact model, satellite inputs help at every cutoff: 3 more RI cases caught and 6-7 fewer false alarms, and 3 more of WeatherNext's misses caught. First consistent satellite benefit.
- Best balance so far: compact + satellite, cutoff 0.6. Same catch rate as Run 01 (79%) with fewer false alarms (56 vs 67).
- Caveat: we tried many settings on the same 45 storms, so the best numbers are a little optimistic. A final test on storms never used for choosing is needed.

**Progress vs goals (best so far)**
- Warning: 79% caught (kept), false alarms 67 -> 56.
- Correction: RI underestimate -12.2 -> about -6 kt; RI MAE 15.5 -> about 12.5-13 kt; normal cases slightly worse (6.5 -> 7.1-7.3 kt).
- Satellite: now adds a small, consistent gain.

**Files:** `results/run_02/` to `results/run_05/`; new satellite features in `data/eyewall_features_v3.csv`.

---

## Run 06: Watch level, calibrated confidence, wind range (Dec 13, 2026)

**Question:** can we (1) turn near misses into a useful "Watch" level, (2) make the RI probability honest, and (3) give a wind range that holds the real answer 80% of the time?

**Setup**
- Inputs: the Run 05 compact set (6 core + 3 satellite).
- Two warning models: chance of gaining 30+ kt (RI Warning) and chance of gaining 20+ kt (Watch).
- Calibration: Platt scaling fitted on inner-loop predictions inside each training set, so a stated chance matches how often it happens.
- Correction: RI expert boost x (calibrated RI chance) squared.
- Range: 10th-90th percentile of the corrected forecast's errors on training storms, separate for low (<0.2), medium (0.2-0.5) and high (0.5+) RI chance.
- Cases: 61 RI (30+ kt), 65 near misses (20-29 kt), 547 below 20 kt.

**Results: calibration** (Brier score 0.097 raw -> 0.055 calibrated; AUC 0.937)

| Model said | n | Average stated chance | Actually happened |
|---|---|---|---|
| 0-10% | 528 | 2% | 1% |
| 10-30% | 76 | 18% | 22% |
| 30-50% | 29 | 38% | 41% |
| 50-70% | 19 | 56% | 63% |
| 70-100% | 21 | 83% | 62% |

**Results: Watch + Warning levels**

| Cutoff | RI caught by Warning | RI caught by Warning or Watch | Warnings | Warnings below 20 kt | Watches | Watches below 20 kt |
|---|---|---|---|---|---|---|
| 0.3 | 37/61 | 53/61 (87%) | 69 | 20 | 81 | 39 |
| 0.4 | 30/61 | 49/61 (80%) | 50 | 12 | 73 | 33 |
| 0.5 | 25/61 | 44/61 (72%) | 40 | 9 | 56 | 24 |

**Results: correction and range**

| Cases | Raw MAE | Corrected MAE | Corrected bias | Range holds answer | Range width |
|---|---|---|---|---|---|
| All | 7.3 | 7.4 | -0.6 | 80% | 22.0 kt |
| RI | 15.5 | 14.8 | -9.9 | 69% | 34.7 kt |
| No RI | 6.5 | 6.7 | +0.3 | 81% | 20.8 kt |

**What we learned**
- Calibration works: stated chances now match reality up to 70%. Above 70% it is still overconfident (says 83%, happens 62%; only 21 cases).
- The Watch level helps: at cutoff 0.3, Warning or Watch catches 87% of RI, and only 20 of 69 Warnings (29%) were storms gaining less than 20 kt. Most "false alarms" are now Watch-worthy near misses.
- The range hits the 80% goal overall, but only 69% during RI (RI is harder to predict).
- Trade-off found: honest (calibrated) chances are smaller, so the squared boost shrank. RI bias went back to -9.9 kt (Run 03 had -6.5). Normal cases are now almost unchanged (6.7 kt).

**Changes for Run 07**
- Rebuild the boost for calibrated chances (boost x chance, not chance squared, or a boost sized by level).
- Widen the range for high-RI-chance cases.
- Final fair test on storms not used for choosing settings.

**Files:** `results/run_06/`

---

## Run 07: Get accuracy back after calibration (Dec 13, 2026)

**Question:** Run 06 made the RI chances honest, but the boost shrank (RI bias back to -9.9 kt). Can we rebuild the boost, size the range by alert level, and fix the overconfident top end?

**Setup**
- Same inputs as Runs 05-06 (6 core + 3 satellite); Watch/Warning cutoff 0.3.
- Two calibration methods: Platt (Run 06) and isotonic (a step-shaped fit, aimed at the top end).
- Four boosts: chance squared (Run 06), chance x RI expert, a fixed boost per alert level, and a scale and power learned from training storms.
- Range: 10th-90th percentile of training errors, sized separately for None, Watch and Warning.

**Results: calibration**

| Model said | Platt: stated / happened | Isotonic: stated / happened |
|---|---|---|
| 0-10% | 2% / 1% | 1% / 1% |
| 10-30% | 18% / 22% | 19% / 23% |
| 30-50% | 38% / 41% | 40% / 38% |
| 50-70% | 56% / 63% | 60% / 57% |
| 70-100% | 83% / 62% (21 cases) | 85% / 55% (11 cases) |
| Brier score | 0.055 | 0.057 |

**Results: boost and range**

| Calibration | Boost | All MAE | RI MAE | RI bias | No-RI MAE | Range holds answer |
|---|---|---|---|---|---|---|
| none | WeatherNext raw | 7.3 | 15.5 | -12.2 | 6.5 | - |
| Platt | chance squared (Run 06) | 7.4 | 14.8 | -9.9 | 6.7 | 78% |
| Platt | chance x expert | 7.5 | 13.9 | -7.9 | 6.9 | 78% |
| Platt | fixed per level | 7.4 | 16.4 | -13.5 | 6.6 | 78% |
| Platt | learned | 7.4 | 14.6 | -10.7 | 6.7 | 78% |
| Isotonic | chance squared | 7.4 | 14.3 | -10.0 | 6.7 | 79% |
| Isotonic | chance x expert | 7.5 | 13.4 | -7.7 | 6.9 | 79% |
| Isotonic | fixed per level | 7.5 | 15.9 | -12.5 | 6.6 | 78% |
| Isotonic | learned | 7.4 | 14.4 | -10.7 | 6.7 | 79% |

**Range by alert level (isotonic, chance x expert):** None 79% (width 17 kt), Watch 80% (29 kt), RI Warning 75% (42 kt).

**What we learned**
- Best accuracy: isotonic + chance x expert. RI MAE 15.5 -> 13.4 kt and RI bias -12.2 -> -7.7 kt, with normal cases 6.5 -> 6.9 kt. Recovers most of what calibration cost (Run 06: 14.8 / -9.9).
- The "learned" boost mostly chose half-size boosts. When the goal is lowest error over all cases, the data prefers small boosts, because big boosts hurt the 91% normal cases. There is a real trade-off between fixing RI and keeping normal forecasts sharp.
- A fixed boost per level did worst: one number per level is too blunt.
- Range: judged fairly by alert level (what we know at forecast time), it holds the answer 75-80% of the time, and widens automatically for Watch and Warning. Earlier "69% during RI" mixed in the fact that we can't know a case is RI in advance.
- Top-end fix failed: both methods still overconfident above 70% (few cases). Next idea: cap stated chances at 70% until more data.
- Milton, Oct 6 18Z: chance 50%, corrected 103 kt, range 80-121 kt, actual 150 kt. Still missed.

**Chosen for next runs:** isotonic calibration + chance x RI expert boost + range by alert level.

**Files:** `results/run_07/`

---

## Run 08: Why we keep missing Milton (Dec 13, 2026)

**Rule:** no tuning to Milton. Any fix must be general and tested on all 45 storms the same fair way.

**Diagnosis**
- RI jumps in our data: median 35 kt, max 80 kt (Milton). 14 extreme RI rows (50+ kt) in 7 storms: Beryl, Erin, Gabrielle, Humberto, Helene, Melissa, Milton.
- Misses grow with the jump: WeatherNext misses moderate RI (30-39 kt) by 4.9 kt but extreme RI (50+) by 28.0 kt; our Run 07 model still misses extreme RI by 23.9 kt.
- Reason 1, over-trusting WeatherNext: the size of WeatherNext's miss tracks its own forecast change (correlation -0.67). Early on, WeatherNext gave Milton only +14 to +17 kt, so our model gave 0-11%, even though Milton's setup was near perfect (shear 3-5 kt, 30 C water, 86% humidity, 128 kt room to grow). In near-perfect setups, RI happened 47% of the time (19 rows) vs 9% overall.
- Reason 2, can't size the jump: extreme and moderate RI look the same on every input except core size (34 km vs 47 km). Milton's core was 28 km.

**Setup**
- A: Run 07 best (baseline).
- B: add label-free "perfect setup" flags using textbook thresholds, not tuned on our labels: count of (shear < 10 kt, SST >= 28.5 C, mid humidity >= 70%, room to grow >= 80 kt); small core (< 40 km); and "perfect setup while WeatherNext is calm" (score x WeatherNext change < 25 kt).
- C: boost expert retrained on all storms gaining 20+ kt (126 rows instead of 61), with a compact input set that includes core size and small-core flag.
- D: B + C.

**Results**

| Version | All MAE | RI MAE | RI bias | No-RI MAE | Extreme 50+ MAE | RI flagged (Warning or Watch) | Warnings | Warnings below 20 kt |
|---|---|---|---|---|---|---|---|---|
| A: Run 07 best | 7.5 | 13.4 | -7.7 | 6.9 | 24.7 | 57/61 | 80 | 25 |
| B: + perfect-setup flags | 7.5 | 13.3 | -7.8 | 6.9 | 24.7 | 60/61 | 88 | 29 |
| C: + core-size boost expert | 7.2 | 12.7 | -10.2 | 6.7 | 25.1 | 57/61 | 80 | 25 |
| D: B + C | 7.3 | 12.7 | -10.1 | 6.7 | 24.8 | 60/61 | 88 | 29 |

**Milton timeline (D)**

| Time (UTC) | Level | RI chance | Our forecast | Actual 24 h later |
|---|---|---|---|---|
| Oct 5 12Z | Watch | 0% | 45 | 55 |
| Oct 5 18Z | Watch | 0% | 49 | 70 |
| Oct 6 00Z | Watch | 3% | 50 | 75 |
| Oct 6 06Z | Watch | 8% | 63 | 90 |
| Oct 6 12Z | RI Warning | 50% | 84 | 120 |
| Oct 6 18Z | RI Warning | 50% | 104 | 150 |

(Run 07 had Milton at no alert on Oct 5 18Z to Oct 6 06Z, and only 30% at Oct 6 12Z.)

**What we learned**
- Warning side improved: perfect-setup flags give Milton a Watch 24 h before its first Warning, raise the Oct 6 12Z chance from 30% to 50%, and flag 60 of 61 RI cases overall. Cost: 8 more Warnings (4 more below 20 kt).
- Size of the jump is still not fixed: extreme RI misses stay about 25 kt, and Milton's forecast is still ~104 kt vs 150. With only 14 extreme rows, the data can't teach the model how big a jump will be.
- The core-size expert made everything else better (All MAE 7.5 -> 7.2, No-RI 6.9 -> 6.7, RI MAE 13.4 -> 12.7), but RI bias got worse (-7.7 -> -10.2).
- Tried an "extreme jump possible" flag (small core + perfect setup + Warning): it caught only 2 of 14 extreme cases. Rejected.
- Honest limit for the writeup: we can warn earlier that Milton-type storms may blow up, but we cannot yet predict how far.

**Chosen for next runs:** D (perfect-setup flags + core-size boost expert).

**Files:** `results/run_08/`

---

## Run 09: Fair test on a season the model never saw (Dec 14, 2026)

**Question:** how does RAPID do on 2025 storms when it is trained only on 2023-2024?

**Setup**
- Model frozen as chosen in Run 08 (perfect-setup flags + core-size boost expert, isotonic calibration, chance x expert boost, range by alert level, cutoff 0.3).
- Trained on 2023-2024 only: 428 rows, 29 storms, 32 RI. Calibration and range built from an inner loop on those storms.
- Tested once on 2025: 182 rows, 10 storms (Chantal, Dexter, Erin, Fernand, Gabrielle, Humberto, Imelda, Jerry, Lorenzo, Melissa), 23 RI rows.
- Caveat: the settings were chosen in Runs 01-08 using leave-one-storm-out tests that included 2025 storms, so this is not perfectly untouched. No new tuning was done for this test.

**Results: warnings (2025)**

| Method | RI caught | Alerts | Alerts on storms gaining < 20 kt |
|---|---|---|---|
| WeatherNext alone (forecast gain 30+ kt) | 8/23 | 9 | 0 |
| RAPID Warning | 11/23 | 12 | 1 |
| RAPID Warning or Watch | 22/23 | 53 | 23 |

AUC 0.965.

**Results: wind forecast (2025)**

| Forecast | All MAE | RI MAE | RI bias | No-RI MAE |
|---|---|---|---|---|
| WeatherNext raw | 8.1 | 19.8 | -18.9 | 6.4 |
| RAPID corrected | 7.9 | 17.9 | -17.3 | 6.5 |

Range held the real answer 79% of the time (average width 22.8 kt).

**Calibration (2025)**

| Model said | n | Average stated chance | Actually happened |
|---|---|---|---|
| 0-10% | 156 | 3% | 4% |
| 10-30% | 14 | 15% | 43% |
| 30-50% | 2 | 50% | 50% |
| 50-100% | 10 | 54% | 100% |

**RI storms in 2025**

| Storm | RI rows | Flagged (Warning or Watch) | WeatherNext bias | RAPID bias |
|---|---|---|---|---|
| Erin | 4 | 4 | -35.0 | -32.6 |
| Gabrielle | 4 | 4 | -28.3 | -26.4 |
| Humberto | 6 | 6 | -19.8 | -17.7 |
| Melissa | 9 | 8 | -6.9 | -6.1 |

**What we learned**
- Warning holds up on new storms: Warning or Watch flagged 22 of 23 RI cases vs 8 for WeatherNext alone, and RAPID Warnings alone caught 11 vs 8 with only 1 alert below 20 kt.
- Correction barely helps on new storms: RI underestimate -18.9 -> -17.3 kt (about 10% better). 2025 RI misses were much bigger than the training years (-18.9 vs -12.2 kt), and the boost is sized from training years.
- Chances were too cautious in 2025: things said at 15% happened 43% of the time, and at 54% happened 100% (only 10 cases). 2025 had more RI (13% of rows vs 7% in training).
- Range held 79% of the time, matching the 80% goal.
- Headline for the writeup: on a season it never saw, RAPID flagged 22 of 23 rapid-intensification cases (WeatherNext: 8), but only trimmed the size of the forecast miss by about 10%. Warning works; sizing the jump is the open problem.

**Files:** `results/run_09/`

---

## Run 10: When should the boost apply? (Dec 14, 2026)

**Question:** the correction helps real RI (30-49 kt: error 11.5 -> 9.1 kt; 50+ kt: 29.2 -> 24.8 kt) but slightly hurts storms that gain 0-19 kt (6.7 -> 7.1 kt). Can a simple rule apply the boost only where it helps?

**Where the Run 08 correction helps (leave-one-storm-out, all 673 moments)**

| What the storm did | n | Google MAE | RAPID MAE |
|---|---|---|---|
| Weakened 30+ kt | 39 | 9.1 | 9.2 |
| Weakened a bit / flat | 229 | 5.1 | 5.2 |
| Gained 0-19 kt | 279 | 6.7 | 7.1 |
| Gained 20-29 kt | 65 | 9.3 | 9.3 |
| RI 30-49 kt | 47 | 11.5 | 9.1 |
| RI 50+ kt | 14 | 29.2 | 24.8 |

**Setup:** label-free rules on top of the Run 08 boost, with thresholds fixed in advance (no tuning):
- R1: no boost if Google already forecasts a 30+ kt gain.
- R2: boost shrinks as Google's forecast gain rises (to zero at 40 kt).
- R3: boost only on RI Warning, not Watch.
- R4: boost only if RI chance is 50% or more.
- R5: R1 + R3.

**Results**

| Version | All MAE | RI MAE | RI 50+ MAE | Gain 0-19 MAE | No-RI MAE | RI bias |
|---|---|---|---|---|---|---|
| Google raw | 7.34 | 15.54 | 29.22 | 6.70 | 6.52 | -12.2 |
| Run 08 (always boost) | 7.27 | 12.68 | 24.83 | 7.07 | 6.72 | -10.1 |
| R1 | 7.34 | 13.73 | 26.42 | 7.04 | 6.71 | -10.2 |
| R2 | 7.27 | 14.34 | 27.88 | 6.77 | 6.56 | -10.9 |
| R3 | 7.37 | 13.35 | 25.69 | 7.18 | 6.78 | -10.7 |
| R4 | 7.38 | 13.92 | 26.12 | 7.02 | 6.72 | -11.0 |
| R5 | 7.45 | 14.38 | 27.28 | 7.16 | 6.76 | -10.8 |

**What we learned**
- No rule beat the Run 08 boost. Every rule that removed false-alarm boosts also removed some real-RI boosts, and lost more on RI than it saved elsewhere.
- Skipping the boost when Google already calls RI (R1) hurt: Google's forecast gain was 30+ kt in 48 moments, 31 of them real RI, and the boost still helped those.
- R2 gives the best normal-storm accuracy (No-RI 6.56 kt, close to Google's 6.52) but keeps only about a third of the RI gain. A possible "conservative mode".
- Correction to an earlier claim: Helene's RI moments did NOT get worse. Google over-forecast them by +12.8 kt and RAPID cut that to +4.6 kt (the expert can lower forecasts too). The storms RAPID made slightly worse were Debby (-0.4 -> -1.6 kt) and Fay (-2.2 -> -3.7 kt).
- Decision: keep the Run 08 boost. The real fix for false-alarm boosts is a sharper warning, not a rule on top.

**Files:** `results/run_10/`

---

## Run 11: Google forecast signals and storm history (Dec 19, 2026)

**Question:** do Google forecast fields we had ignored, and the storm's own recent history, sharpen the warning or the correction? (No new downloads; all fields were already in our files.)

**New inputs**
- Google forecast pressure drop over 24 h (hPa; + = deepening).
- Google forecast core shrinking over 24 h (radius of maximum winds now minus at 24 h, km; clipped to +/-100).
- Run-to-run jump: Google's 24 h wind forecast minus its previous run's (6 h earlier) forecast for the same time (630 of 673 rows).
- Wind change over the past 24 h (best track; 618 rows).
- Already had RI earlier in this storm (any 30+ kt gain over a past 24 h window ending at or before now).

**Separation (mean, no RI vs RI):** pressure drop -0.8 vs 20.7 hPa; core shrinking 3.2 vs 15.4 km; past 24 h change 5.2 vs 21.0 kt; run-to-run jump 0.0 vs 1.3 kt; had RI before 31% vs 26%.

**Results**

| Test | Version | AUC | RI flagged (Warning or Watch) | RI caught by Warning | Warnings | Warnings below 20 kt | RI MAE | No-RI MAE | Range holds answer |
|---|---|---|---|---|---|---|---|---|---|
| All storms (leave-one-storm-out) | Run 08 | 0.917 | 60/61 | 40/61 | 88 | 29 | 12.68 | 6.72 | 80% |
| All storms | + Google signals | 0.909 | 56/61 | 45/61 | 96 | 31 | 12.69 | 6.77 | 79% |
| All storms | + history | 0.907 | 58/61 | 42/61 | 95 | 33 | 12.72 | 6.70 | 79% |
| All storms | + both | 0.907 | 56/61 | 46/61 | 99 | 31 | 12.79 | 6.74 | 79% |
| 2025 (trained 2023-24) | Run 08 | 0.965 | 22/23 | 11/23 | 12 | 1 | 17.86 | 6.47 | 79% |
| 2025 | + Google signals | 0.966 | 22/23 | 12/23 | 13 | 1 | 17.69 | 6.46 | 75% |
| 2025 | + history | 0.972 | 23/23 | 12/23 | 14 | 1 | 17.93 | 6.41 | 75% |
| 2025 | + both | 0.981 | 22/23 | 12/23 | 13 | 1 | 17.66 | 6.42 | 77% |

(Google alone RI MAE: 15.54 kt all storms, 19.84 kt in 2025.)

**What we learned**
- The new signals separate RI clearly on their own, but they mostly repeat what Google's forecast change already says, so the model gains little.
- Mixed result: on 2025, "+ both" scored slightly better (AUC 0.981 vs 0.965, one more Warning hit). On all 45 storms, Run 08 was as good or better (AUC 0.917 vs 0.907, 60 vs 56 RI flagged, fewer Warnings).
- Milton lost its early Watches with the new signals (Run 08 gave a Watch from Oct 5 12Z).
- Differences are small (within what a few cases can swing). The bigger test (61 RI cases) favors Run 08.
- Decision: final model stays Run 08. Run 11 is recorded as tested, no clear gain.

**Model frozen:** Run 08 (6 core + 3 satellite inputs, perfect-setup flags, core-size boost expert, isotonic calibration, chance x expert boost, range by alert level, cutoff 0.3).

**Files:** `results/run_11/`, `data/eyewall_features_v4.csv`

---

## Run 12: Keep Run 08's strengths and add the new signals (Dec 19, 2026)

**Question:** Run 11 caught more RI with Warnings but lost what Run 08 won on (AUC, 60/61 flagged, fewer Warnings, Milton's early Watches). Can we get both?

**Setup** (same tests as Run 11: leave-one-storm-out on all 45 storms, and train 2023-24 / test 2025)
- 1: Run 08 + Google's pressure drop only (fewer added inputs). 1b: also in the boost expert.
- 2: hybrid: RI Warning from the Run 11 model; Watch level and wind boost from Run 08.
- 3: blend: average the Run 08 and Run 11 chances (RI and 20+ kt); boost and range from Run 08.

**Results: all storms (leave-one-storm-out, 61 RI)**

| Version | AUC | RI flagged | RI caught by Warning | Warnings | Warnings below 20 kt | All alerts below 20 kt | All MAE | RI MAE | No-RI MAE | Range |
|---|---|---|---|---|---|---|---|---|---|---|
| Run 08 | 0.917 | 60/61 | 40/61 | 88 | 29 | 82 | 7.27 | 12.68 | 6.72 | 80% |
| Run 11 both | 0.907 | 56/61 | 46/61 | 99 | 31 | 75 | 7.29 | 12.79 | 6.74 | 79% |
| 1: + pressure drop | 0.913 | 60/61 | 46/61 | 97 | 32 | 83 | 7.28 | 12.55 | 6.76 | 80% |
| 1b: + pressure drop in boost | 0.913 | 60/61 | 46/61 | 97 | 32 | 83 | 7.30 | 12.59 | 6.77 | 80% |
| 2: hybrid | 0.907 | 60/61 | 46/61 | 99 | 31 | 82 | 7.27 | 12.68 | 6.72 | 80% |
| 3: blend | **0.919** | 60/61 | 45/61 | 93 | **27** | **77** | **7.26** | 12.70 | 6.72 | 79% |

**Results: 2025 (23 RI)**

| Version | AUC | RI flagged | RI caught by Warning | Warnings | All alerts below 20 kt | All MAE | RI MAE | Range |
|---|---|---|---|---|---|---|---|---|
| Run 08 | 0.965 | 22/23 | 11/23 | 12 | 23 | 7.91 | 17.86 | 79% |
| Run 11 both | 0.981 | 22/23 | 12/23 | 13 | 24 | 7.84 | 17.66 | 77% |
| 1: + pressure drop | 0.975 | 22/23 | 12/23 | 13 | 22 | 7.91 | 17.89 | 74% |
| 2: hybrid | 0.981 | 22/23 | 12/23 | 13 | 23 | 7.91 | 17.86 | 79% |
| 3: blend | 0.976 | 22/23 | 12/23 | 13 | **21** | 7.86 | 17.69 | 79% |

**Milton (leave-one-storm-out):** Run 08 and hybrid give a Watch from Oct 5 12Z; blend and pressure-drop-only from Oct 5 18Z (6 h later, still 18 h before the first Warning at Oct 6 12Z).

**What we learned**
- The blend recovers everything Run 08 won on and keeps Run 11's gains: AUC 0.919 (Run 08: 0.917), still 60/61 flagged, 45 vs 40 RI caught by Warning, fewer wrong alerts (77 vs 82 below 20 kt; Warnings below 20 kt 27 vs 29), best overall error (7.26 kt). On 2025 it also beats Run 08 (AUC 0.976 vs 0.965, 12 vs 11 Warnings, 21 vs 23 wrong alerts).
- Costs: 5 more Warnings in total (93 vs 88, though fewer of them wrong), and Milton's first Watch comes 6 h later.
- The hybrid keeps Milton's earliest Watch but has lower AUC and the most Warnings (99).
- Averaging two models works because each makes different mistakes: Run 08 leans on the environment, Run 11 on Google's forecast signals.
- Caveat: this choice was made after seeing both tests, so its edge is slightly optimistic; the gains are small.

**Final model:** Run 12 blend (average of the Run 08 and Run 11 chances; Run 08 boost and range).

**Files:** `results/run_12/`
