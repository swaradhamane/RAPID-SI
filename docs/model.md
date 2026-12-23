# Model

The final model is the Run 12 blend, in `train_rapid.py`. The run log ([run_log.md](run_log.md)) records the 13 runs that led to it.

## Warning

Two logistic regressions (balanced class weights, strong regularization, C = 0.05) each estimate the chance of a 30+ kt gain and of a 20+ kt gain in the next 24 hours:

- **Environment model:** WeatherNext forecast change, past 12 h change, deep shear, room to grow, mid-level humidity, core size, three satellite inputs (eyewall closure, core coldness, closure trend) and three setup flags (`ideal_score`, `small_core`, `ideal_x_calm`).
- **Signal model:** the same, plus WeatherNext's forecast pressure drop, core shrinking and run-to-run jump, the past 24 h change and whether the storm already had RI.

Each model's chances are calibrated with isotonic regression fitted on out-of-fold predictions (5 groups of storms), so a stated 40% happens about 40% of the time. RAPID averages the two models' calibrated chances. Averaging helps because they err differently: one leans on the environment, the other on WeatherNext's own signals.

**Alert level:** RI Warning if the RI chance is 30% or more; otherwise Watch if the 20+ kt chance is 30% or more; otherwise No alert.

## Wind forecast

RAPID forecast = WeatherNext 24 h forecast + RI chance x expected undershoot.

The expected undershoot comes from a ridge regression (alpha = 10) trained on the 126 moments that gained 20+ kt, with inputs WeatherNext forecast change, core size, small-core flag, room to grow, shear and wind now. Scaling by the chance keeps ordinary forecasts close to WeatherNext's.

## Range

The 10th to 90th percentile of past forecast errors, computed separately for No alert, Watch and RI Warning from out-of-fold training predictions. In the leave-one-storm-out test it averaged 17 kt wide with no alert, 26 kt on a Watch and 41 kt on an RI Warning.

## Testing

Every number comes from storms the model did not train on:

- **Leave one storm out:** each of the 45 storms is held out in turn, and calibration, boost and range are rebuilt inside every training set.
- **2025 season:** trained on 2023-2024 only (29 storms, 32 RI cases) and applied once to 2025 (10 storms, 23 RI cases).

## What did not work

From the run log, with the run where each was tried:

- A boosted-tree wind correction that ignored the warning predicted near-zero changes (Run 01).
- Tuning the warning cutoff added false alarms (Run 03).
- A 16-input model drowned out the satellite signal; the compact model let it count (Runs 04-05).
- Fixed boost sizes per alert level were too blunt (Run 07).
- An "extreme jump" flag caught 2 of 14 extreme cases (Run 08).
- Rules for when to skip the boost all lost more on RI than they saved (Run 10).
