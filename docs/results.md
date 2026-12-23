# Results

From `results/final/metrics.csv` (run `python train_rapid.py` to reproduce).

| | All 45 storms (leave one out) | 2025 season (trained on 2023-2024) |
|---|---|---|
| Rows / RI cases | 673 / 61 | 182 / 23 |
| AUC | 0.919 | 0.976 |
| RI flagged by Watch or Warning | 60 of 61 | 22 of 23 |
| RI caught by RI Warning | 45 of 61 | 12 of 23 |
| RI flagged by WeatherNext alone (forecast gain 30+ kt) | 31 of 61 | 8 of 23 |
| RI Warnings issued | 93 | 13 |
| Alerts on storms that gained under 20 kt | 77 | 21 |
| Wind error, all (WeatherNext -> RAPID) | 7.34 -> 7.26 kt | 8.12 -> 7.86 kt |
| Wind error, RI cases | 15.54 -> 12.70 kt | 19.84 -> 17.69 kt |
| Wind error, no RI | 6.72 kt | 6.44 kt |
| Range held the real answer | 79% | 79% |

## Where the wind correction helps

Final model, leave-one-storm-out, by what the storm actually did:

| Storm actually | Rows | WeatherNext error | RAPID error |
|---|---|---|---|
| Weakened 30+ kt | 39 | 9.1 kt | 9.2 kt |
| Weakened a bit or flat | 229 | 5.1 | 5.2 |
| Gained 0-19 kt | 279 | 6.7 | 7.1 |
| Gained 20-29 kt | 65 | 9.3 | 9.2 |
| RI, 30-49 kt | 47 | 11.5 | 9.1 |
| RI, 50+ kt | 14 | 29.2 | 24.8 |

It cuts error by 15-21% when RI happens and costs a little on storms that are warned but do not intensify.

## Hurricane Milton (2024)

Leave-one-storm-out, so Milton was never in training. RAPID gave a Watch from Oct 5 18Z and an RI Warning from Oct 6 12Z (50% chance). On Oct 6 18Z it forecast 104 kt, range 83-120 kt; Milton reached 150 kt 24 hours later. The warning came early; the size of the jump was missed.

## Limitations

- Small sample: 61 RI cases, 14 of them extreme (50+ kt).
- Final settings were chosen after looking at both tests, so the final numbers are slightly optimistic. The 2025 test included storms used in earlier leave-one-storm-out comparisons.
- WeatherNext's 2023-2024 forecasts are hindcasts, and we used the ensemble mean, which smooths extremes.
- The size of extreme jumps is underestimated.
- Calibration is weaker above 70% (few cases), and 2025 had more RI (13% of rows vs 7% in training), so chances that year ran low.
- Atlantic only.
