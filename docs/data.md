# Data

One row per storm and forecast time (every 6 hours): what is known now, and what happened 24 hours later.

- 673 rows from 45 Atlantic storms, 2023-2026 (14 in 2023, 15 in 2024, 10 in 2025, 6 in 2026).
- 61 rows are rapid intensification (RI): the best-track wind rose 30 kt or more in the next 24 hours. 65 more gained 20-29 kt.
- The 6 storms from 2026 have no environment data yet (TC PRIMED had not published them).

## Sources

| Source | Used for | File |
|---|---|---|
| NOAA IBTrACS best track | Actual wind now and 24 h later; RI labels; storm history | `data/raw/best_track.csv` |
| Google Weather Lab, WeatherNext (FNV3P2 ensemble mean) | The 24 h forecast being corrected; its pressure and core-size forecasts | `data/raw/weathernext.csv` |
| TC PRIMED environment files (ERA5 reanalysis) | Wind shear, sea surface temperature, potential intensity, humidity, moisture, distance to land | in `data/training_table.csv` |
| TC PRIMED microwave overpasses (GMI, AMSR2 89 GHz; SSMIS 91.7 GHz) | Storm-core satellite features | `data/raw/mw_passes.csv` (2,200 passes) |

WeatherNext forecasts for 2023-2024 were produced after the fact (hindcasts), not issued live.

## How rows are built

1. Best-track times at 00, 06, 12 and 18 UTC while the storm is tropical, with a best-track wind 24 h later.
2. Matched to the WeatherNext run issued at that time (same storm ID).
3. Environment values from the TC PRIMED file at that time.
4. Satellite values from the latest microwave pass in the 6 hours before forecast time. 477 of 673 rows have one (median age 1.6 h).

## Satellite features

Each pass is reduced to four numbers using the polarization-corrected temperature (PCT = 1.818 V - 0.818 H, Spencer et al. 1989). Colder PCT means deeper thunderstorms.

- **Core coldness:** minimum and mean PCT within 100 km of the center.
- **Deep convection:** share of that core colder than 250 K.
- **Eyewall closure:** share of 8 slices around the eye (20-80 km out) with deep convection; 1 is a closed ring.

SSMIS reads about 38 K warmer than AMSR2 for the same storms because it uses a different frequency, so the model uses each value on its sensor's own scale (z-score over that sensor's passes). The trend is the change between the latest pass and an earlier one 3-24 h before forecast time, per 12 h.

## Model inputs (`data/features.csv`)

| Column | Meaning | Units |
|---|---|---|
| `wind_now_kt` | Best-track wind now | kt |
| `change_past12h_kt`, `change_past24h_kt` | Wind change over the past 12 / 24 h | kt |
| `had_RI_before` | Storm already gained 30+ kt in some past 24 h window | 0/1 |
| `wn_forecast_24h_kt` | WeatherNext 24 h wind forecast | kt |
| `wn_forecast_change_24h_kt` | WeatherNext forecast minus wind now | kt |
| `wn_core_radius_km` | WeatherNext radius of maximum winds now | km |
| `wn_pres_drop_24h` | WeatherNext forecast pressure fall over 24 h | hPa |
| `wn_rmw_shrink_24h` | WeatherNext forecast core shrinking over 24 h (clipped to +/-100) | km |
| `wn_run_jump` | This run's 24 h forecast minus the previous run's for the same time | kt |
| `shear_deep_kt`, `shear_mid_kt` | Vertical wind shear, 850-200 and 850-500 hPa, 0-500 km | kt |
| `sst_c` | Sea surface temperature under the storm | deg C |
| `room_to_grow_kt` | Potential intensity minus wind now | kt |
| `mid_humidity_pct` | Relative humidity, mean of 700 and 500 hPa | % |
| `inner_moisture_kgm2` | Precipitable water near the core | kg/m2 |
| `distance_to_land_km` | Distance to land (negative over land) | km |
| `mw_*` | Satellite values above, raw; `_z` on the sensor's scale; `_trend` per 12 h | K, 0-1 |
| `mw_pass_age_h`, `mw_sensor` | Age and sensor of the pass used | h, text |
| `ideal_score` | Count of: shear < 10 kt, SST >= 28.5 C, humidity >= 70%, room to grow >= 80 kt | 0-4 |
| `small_core` | Core radius under 40 km | 0/1 |
| `ideal_x_calm` | `ideal_score` when WeatherNext forecasts a gain under 25 kt, else 0 | 0-4 |
| `actual_24h_kt` | Best-track wind 24 h later (answer) | kt |
| `RI` | 1 if the wind rose 30+ kt (answer) | 0/1 |
| `forecast_error_kt` | Actual minus WeatherNext forecast (positive = forecast too low) | kt |

## Data we tested and did not use

CYGNSS satellite surface winds were tested as a check on real winds (13 storms, 243 times). Compared with best track, they read far too low as storms got stronger: -4.7 kt below 34 kt, -15.5 kt at 34-63 kt, -28.3 kt at 64-95 kt and -60.9 kt above 96 kt (Milton's 150 kt peak read 33 kt). Likely causes are signal saturation, heavy rain and missing the small eyewall. This is an initial finding for strong storms, not a judgment on CYGNSS in general.
