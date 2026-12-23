"""Turn data/training_table.csv and data/raw/ into data/features.csv, the model's inputs.

    python features.py

Everything here uses only information available at forecast time.
"""
import os
import sys

import numpy as np
import pandas as pd

DATA = "data"
RAW = os.path.join(DATA, "raw")
MS_TO_KT = 1.94384
MW = ["mw_core_min_pct_k", "mw_core_mean_pct_k", "mw_deep_convection_frac", "mw_eyewall_closure"]


def load(name, **kw):
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        sys.exit(f"Missing {path}. Run build_table.py first.")
    return pd.read_csv(path, low_memory=False, **kw)


def base_features(t):
    f = t[["storm_id", "storm", "season", "time"]].copy()
    f["wind_now_kt"] = t.wind_now_kt
    f["change_past12h_kt"] = t.dv_past12h
    f["wn_forecast_change_24h_kt"] = t.wn_change_24h
    f["wn_core_radius_km"] = t.wn_rmw_0h
    f["shear_deep_kt"] = t.shear_magnitude_5 * MS_TO_KT  # 850-200 hPa, 0-500 km
    f["shear_mid_kt"] = t.shear_magnitude_1 * MS_TO_KT   # 850-500 hPa, 0-500 km
    f["sst_c"] = t.sst_0 - 273.15
    f["room_to_grow_kt"] = t.potential_intensity_theoretical_0 - t.wind_now_kt
    f["mid_humidity_pct"] = (t.relative_humidity_700 + t.relative_humidity_500) / 2
    f["inner_moisture_kgm2"] = t.precipitable_water_0
    f["distance_to_land_km"] = t.distance_to_land
    f["lat"] = t.lat
    return f


def satellite(f, passes):
    """Latest microwave pass in the 6 h before forecast time, plus its change since an earlier pass.

    SSMIS (91.7 GHz) reads warmer than GMI/AMSR2 (89 GHz), so each value is also put on its
    sensor's own scale (z-score over all passes of that sensor)."""
    passes = passes.sort_values("pass_time")
    for v in MW:
        passes[v + "_z"] = passes.groupby("sensor")[v].transform(lambda s: (s - s.mean()) / s.std())
    by_storm = dict(tuple(passes.groupby("storm_id")))
    out = []
    for sid, t in zip(f.storm_id, f.time):
        row = {}
        p = by_storm.get(sid)
        if p is not None:
            p = p[p.pass_time <= t]
            last = p[p.pass_time > t - pd.Timedelta(hours=6)]
            if len(last):
                L = last.iloc[-1]
                row.update({v: L[v] for v in MW})
                row.update({v + "_z": L[v + "_z"] for v in MW})
                row["mw_pass_age_h"] = (t - L.pass_time).total_seconds() / 3600
                row["mw_sensor"] = L.sensor
                prev = p[(p.pass_time <= L.pass_time - pd.Timedelta(hours=3)) & (p.pass_time >= t - pd.Timedelta(hours=24))]
                if len(prev):
                    P = prev.iloc[-1]
                    hours = (L.pass_time - P.pass_time).total_seconds() / 3600
                    for v in ["mw_core_min_pct_k", "mw_eyewall_closure", "mw_deep_convection_frac"]:
                        row[v + "_trend"] = (L[v + "_z"] - P[v + "_z"]) / hours * 12  # per 12 h
        out.append(row)
    return pd.concat([f, pd.DataFrame(out, index=f.index)], axis=1)


def google_signals(f, t, wn):
    f["wn_pres_drop_24h"] = t.wn_pres_0h - t.wn_pres_24h
    f["wn_rmw_shrink_24h"] = (t.wn_rmw_0h - t.wn_rmw_24h).clip(-100, 100)
    # previous run (6 h earlier) for the same verifying time is its 30 h forecast
    prev = wn.set_index(["track_id", "init_time", "valid_time"]).wind
    prev = prev[~prev.index.duplicated()]
    keys = zip(f.storm_id, f.time - pd.Timedelta(hours=6), f.time + pd.Timedelta(hours=24))
    f["wn_run_jump"] = t.wn_wind_24h.values - np.array([prev.get(k, np.nan) for k in keys], float)
    return f


def history(f, bt):
    bt = bt.dropna(subset=["USA_WIND"]).drop_duplicates(["USA_ATCF_ID", "ISO_TIME"])
    wind = bt.set_index(["USA_ATCF_ID", "ISO_TIME"]).USA_WIND
    change, had = [], []
    for sid, t, now in zip(f.storm_id, f.time, f.wind_now_kt):
        before = wind.get((sid, t - pd.Timedelta(hours=24)), np.nan)
        change.append(now - before)
        h = wind.loc[sid]
        h = h[(h.index <= t) & (h.index.hour % 6 == 0) & (h.index.minute == 0)]
        had.append(int((h.values[4:] - h.values[:-4] >= 30).any()) if len(h) > 4 else 0)
    f["change_past24h_kt"] = change
    f["had_RI_before"] = had
    return f


def setup_flags(f):
    """Textbook thresholds for a favourable setup (not tuned on our labels)."""
    f["ideal_score"] = ((f.shear_deep_kt < 10).astype(int) + (f.sst_c >= 28.5).astype(int)
                        + (f.mid_humidity_pct >= 70).astype(int) + (f.room_to_grow_kt >= 80).astype(int)
                        ).where(f.shear_deep_kt.notna())
    f["small_core"] = (f.wn_core_radius_km < 40).astype(int)
    f["ideal_x_calm"] = f.ideal_score * (f.wn_forecast_change_24h_kt < 25)
    return f


def main():
    t = load("training_table.csv", parse_dates=["time"])
    passes = load("raw/mw_passes.csv", parse_dates=["pass_time"])
    bt = load("raw/best_track.csv", parse_dates=["ISO_TIME"])
    wn = load("raw/weathernext.csv")
    for c in ["init_time", "valid_time"]:  # midnight times are written without the clock part
        wn[c] = pd.to_datetime(wn[c], format="mixed")
    bt["USA_WIND"] = pd.to_numeric(bt.USA_WIND, errors="coerce")

    f = satellite(base_features(t), passes)
    f["wn_forecast_24h_kt"] = t.wn_wind_24h
    f["actual_24h_kt"] = t.wind_actual_24h_kt
    f["RI"] = t.RI
    f["forecast_error_kt"] = t.forecast_error
    f = setup_flags(history(google_signals(f, t, wn), bt))
    f.to_csv(os.path.join(DATA, "features.csv"), index=False)
    print(f"{len(f)} rows, {f.shape[1]} columns -> data/features.csv")


if __name__ == "__main__":
    main()
