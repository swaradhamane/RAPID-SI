# RAPID-SI

**Real-time Atmospheric Prediction of Intensification and Danger**

RAPID warns when an Atlantic hurricane is about to strengthen much faster than forecast (rapid intensification, RI: a gain of 30 kt or more in 24 hours). It takes Google's WeatherNext AI cyclone forecast and adds what that forecast misses, using microwave satellite views of the storm core and the storm's environment. Every 6 hours it gives:

- the chance of RI in the next 24 hours, and of a 20+ kt gain
- an alert level: No alert, Watch (likely 20-29 kt gain) or RI Warning (likely 30+ kt)
- a corrected 24-hour peak wind forecast
- a wind range that held the real answer about 80% of the time

RAPID is a research project. It does not replace official National Hurricane Center or National Weather Service warnings.

## Results

Tested by storm, so a storm is never in its own training data. Full numbers in [docs/results.md](docs/results.md).

| | 2025 season (never seen) | All 45 storms (leave one out) |
|---|---|---|
| RI cases flagged (Watch or Warning) | **22 of 23** | **60 of 61** |
| Flagged by Google's forecast alone (30+ kt gain) | 8 of 23 | 31 of 61 |
| AUC | 0.976 | 0.919 |
| Forecast error when RI happens (Google -> RAPID) | 19.8 -> 17.7 kt | 15.5 -> 12.7 kt |

The warning is the strong part. The wind correction helps when RI happens but still undershoots the biggest jumps: for Hurricane Milton (2024) RAPID issued a Watch 18 hours before its first RI Warning, yet forecast about 104 kt for a 150 kt peak.

## Run it

```
pip install -r requirements.txt
python build_table.py    # optional: re-downloads everything (15-25 min); the data is already in data/
python features.py       # data/training_table.csv + data/raw/ -> data/features.csv
python train_rapid.py    # trains and tests the final model -> results/final/
```

`train_rapid.py` takes about 10 seconds and reproduces the numbers above.

## Layout

| Path | What it is |
|---|---|
| `build_table.py` | Downloads best track, WeatherNext forecasts and TC PRIMED files; writes `data/training_table.csv` and `data/raw/` |
| `features.py` | Builds the model inputs (`data/features.csv`) |
| `train_rapid.py` | The final model (Run 12 blend) and both tests |
| `data/` | Training table, model inputs, and the raw extracts they come from |
| `results/final/` | Final metrics and predictions |
| `results/run_01` ... `run_12` | Every experiment along the way |
| `docs/` | [Data](docs/data.md), [model](docs/model.md), [results](docs/results.md), [run log](docs/run_log.md) |

## Data credits

- NOAA NCEI, International Best Track Archive for Climate Stewardship (IBTrACS) v04r01.
- Google DeepMind Weather Lab, WeatherNext cyclone forecasts (FNV3P2 ensemble mean), licensed CC BY 4.0.
- NOAA/NESDIS and Colorado State University, Tropical Cyclone PRecipitation, Infrared, Microwave, and Environmental Dataset (TC PRIMED) v01r01, via the NOAA Open Data Dissemination program on AWS. Environment fields come from ERA5 reanalysis.
