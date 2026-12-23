"""Download the public data and build data/training_table.csv plus the raw inputs in data/raw/.

Sources: NOAA IBTrACS (best track), Google Weather Lab WeatherNext cyclone forecasts
(FNV3P2 ensemble mean, CC BY 4.0), and NOAA/CSU TC PRIMED (ERA5 environment files and
GMI / AMSR2 / SSMIS microwave overpasses). Takes 15-25 minutes and needs internet access.

    python build_table.py
"""
import io
import os
import re
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor

import netCDF4
import numpy as np
import pandas as pd

DATA = "data"
RAW = os.path.join(DATA, "raw")
FIRST_SEASON = 2023
HEADERS = {"User-Agent": "rapid-ai/1.0 (student research project)"}

IBTRACS = ("https://www.ncei.noaa.gov/data/international-best-track-archive-for-climate-stewardship-ibtracs/"
           "v04r01/access/csv/ibtracs.NA.list.v04r01.csv")
WEATHERLAB = "https://deepmind.google.com/science/weatherlab/download/cyclones/{m}/ensemble_mean/paired/csv/{m}_{t}_paired.csv"
WN_MODEL = "FNV3P2"  # has history back to 2023
TCPRIMED = "https://noaa-nesdis-tcprimed-pds.s3.amazonaws.com"
S3_NS = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}

ENV_VARS = ["shear_generalized", "shear_magnitude", "sst", "potential_intensity_theoretical",
            "potential_intensity_empirical", "precipitable_water", "distance_to_land", "relative_humidity",
            "vertical_velocity_average", "temperature_anomaly", "theta_e"]
PROFILE_LEVELS = (850, 700, 500, 200)  # hPa
MW_SENSORS = ("_GMI_", "_AMSR2_", "_SSMIS_")
TB_89 = re.compile(r"^TB_[A-Za-z]*(8[5-9]|9[0-2])(\.\d+)?([VH])$")  # 85-92 GHz channels


def get(url, timeout=120):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def download(url, path, timeout=300):
    with open(path, "wb") as f:
        f.write(get(url, timeout))


def s3_keys(prefix):
    keys, token = [], None
    while True:
        url = f"{TCPRIMED}/?list-type=2&prefix={prefix}&max-keys=1000"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token)
        root = ET.fromstring(get(url))
        keys += [c.find("s:Key", S3_NS).text for c in root.findall("s:Contents", S3_NS)]
        nxt = root.find("s:NextContinuationToken", S3_NS)
        if nxt is None:
            return keys
        token = nxt.text


def best_track():
    ib = pd.read_csv(io.BytesIO(get(IBTRACS)), skiprows=[1], low_memory=False, keep_default_na=False)
    ib["ISO_TIME"] = pd.to_datetime(ib.ISO_TIME)
    for c in ["SEASON", "USA_WIND", "LAT", "LON"]:
        ib[c] = pd.to_numeric(ib[c], errors="coerce")
    ib = ib[ib.SEASON >= FIRST_SEASON]
    ib[["SID", "NAME", "SEASON", "USA_ATCF_ID", "ISO_TIME", "NATURE", "LAT", "LON", "USA_WIND"]].to_csv(
        os.path.join(RAW, "best_track.csv"), index=False)

    synoptic = (ib.ISO_TIME.dt.hour % 6 == 0) & (ib.ISO_TIME.dt.minute == 0)
    bt = ib[(ib.NATURE == "TS") & synoptic]
    bt = bt[["NAME", "SEASON", "USA_ATCF_ID", "ISO_TIME", "LAT", "LON", "USA_WIND"]].rename(columns={"USA_WIND": "WIND"})
    bt = bt.dropna(subset=["WIND"]).drop_duplicates(["USA_ATCF_ID", "ISO_TIME"])

    shifted = bt[["USA_ATCF_ID", "ISO_TIME", "WIND"]]
    later = shifted.assign(ISO_TIME=shifted.ISO_TIME - pd.Timedelta(hours=24)).rename(columns={"WIND": "WIND24"})
    earlier = shifted.assign(ISO_TIME=shifted.ISO_TIME + pd.Timedelta(hours=12)).rename(columns={"WIND": "WIND_m12"})
    bt = bt.merge(later, on=["USA_ATCF_ID", "ISO_TIME"]).merge(earlier, on=["USA_ATCF_ID", "ISO_TIME"], how="left")
    bt["DV24"] = bt.WIND24 - bt.WIND
    bt["RI"] = (bt.DV24 >= 30).astype(int)  # rapid intensification: +30 kt in 24 h
    bt["dv_past12h"] = bt.WIND - bt.WIND_m12
    return bt


def weathernext_run(t):
    url = WEATHERLAB.format(m=WN_MODEL, t=t.strftime("%Y_%m_%dT%H_00"))
    try:
        lines = get(url, 60).decode().splitlines()
    except urllib.error.HTTPError as e:
        if e.code == 404:  # no run issued at this time
            return None
        raise
    start = next(i for i, line in enumerate(lines) if not line.startswith("#"))
    run = pd.read_csv(io.StringIO("\n".join(lines[start:])))
    return run[run.track_id.astype(str).str.startswith("AL")]


def weathernext(bt):
    days = bt.ISO_TIME.dt.floor("D").unique()
    inits = sorted({d + pd.Timedelta(hours=h) for d in days for h in (0, 6, 12, 18)})
    with ThreadPoolExecutor(8) as pool:
        runs = [r for r in pool.map(weathernext_run, inits) if r is not None]
    print(f"WeatherNext: {len(runs)} of {len(inits)} runs found")
    wn = pd.concat(runs, ignore_index=True)
    wn["init_time"] = pd.to_datetime(wn.init_time, format="mixed")
    wn["valid_time"] = pd.to_datetime(wn.valid_time, format="mixed")
    wn["lead_h"] = pd.to_timedelta(wn.lead_time).dt.total_seconds() / 3600
    wn["r34"] = wn[[c for c in wn.columns if c.startswith("radius_34")]].mean(axis=1)
    wn = wn.rename(columns={"maximum_sustained_wind_speed_knots": "wind", "minimum_sea_level_pressure_hpa": "pres",
                            "radius_of_maximum_winds_km": "rmw"})
    wn[["init_time", "track_id", "valid_time", "lead_h", "wind", "pres", "rmw"]].to_csv(
        os.path.join(RAW, "weathernext.csv"), index=False)

    def at_lead(h):
        d = wn[wn.lead_h == h][["init_time", "track_id", "wind", "pres", "rmw", "r34"]]
        return d.rename(columns={c: f"wn_{c}_{h}h" for c in ["wind", "pres", "rmw", "r34"]})

    return at_lead(0).merge(at_lead(24), on=["init_time", "track_id"])


def env_file(storm_id):
    year, num = storm_id[4:], storm_id[2:4]
    for kind in ("final", "preliminary"):
        keys = [k for k in s3_keys(f"v01r01/{kind}/{year}/AL/{num}/") if "_env_" in k]
        if keys:
            return keys[0]
    return None


def env_features(storm_id, path):
    with netCDF4.Dataset(path) as ds:
        g = next(ds.groups[k] for k in ds.groups if "shear_generalized" in ds.groups[k].variables)
        times = pd.to_datetime(g["time"][:].astype("int64"), unit="s")
        rec = pd.DataFrame({"USA_ATCF_ID": storm_id, "ISO_TIME": times})
        levels = np.asarray(g["level"][:]) if "level" in g.variables else None
        for v in ENV_VARS:
            if v not in g.variables:
                continue
            a = np.ma.filled(g[v][:].astype(float), np.nan)
            if a.ndim == 1:
                rec[v] = a
                continue
            flat = a.reshape(a.shape[0], -1)
            if flat.shape[1] > 12:  # vertical profile: a few levels, innermost radial bin
                if levels is not None and a.ndim == 3:
                    for lev in PROFILE_LEVELS:
                        rec[f"{v}_{lev}"] = a[:, int(np.argmin(np.abs(levels - lev))), 0]
                continue
            for j in range(flat.shape[1]):
                rec[f"{v}_{j}"] = flat[:, j]
    return rec


def environment(storm_ids, tmp):
    frames = []
    for sid in storm_ids:
        key = env_file(sid)
        if key is None:
            print(f"  {sid}: no TC PRIMED environment file yet")
            continue
        path = os.path.join(tmp, os.path.basename(key))
        download(f"{TCPRIMED}/{key}", path)
        frames.append(env_features(sid, path))
        os.remove(path)
    return pd.concat(frames, ignore_index=True)


def pass_features(path):
    with netCDF4.Dataset(path) as ds:
        t = pd.to_datetime(int(ds.groups["overpass_storm_metadata"]["time"][0]), unit="s")
        for g in ds.groups["passive_microwave"].groups.values():
            pairs = {}
            for v in g.variables:
                m = TB_89.match(v)
                if m:
                    pairs.setdefault(v[:-1], {})[m.group(3)] = v
            pair = next((p for p in pairs.values() if "V" in p and "H" in p), None)
            if pair is None or "x" not in g.variables:
                continue
            tb_v = np.ma.filled(g[pair["V"]][:].astype(float), np.nan)
            tb_h = np.ma.filled(g[pair["H"]][:].astype(float), np.nan)
            x = np.ma.filled(g["x"][:].astype(float), np.nan)
            y = np.ma.filled(g["y"][:].astype(float), np.nan)
            pct = 1.818 * tb_v - 0.818 * tb_h  # polarization-corrected temperature, Spencer et al. (1989)
            r = np.hypot(x, y)
            ok = np.isfinite(pct) & np.isfinite(r)
            core = ok & (r <= 100)
            if core.sum() < 30:
                return None
            ring = ok & (r >= 20) & (r <= 80)
            sector = (np.degrees(np.arctan2(y, x)) % 360) // 45
            closed = []
            for s in range(8):
                pts = pct[ring & (sector == s)]
                closed.append(np.nan if len(pts) < 5 else float((pts < 250).mean() >= 0.25))
            closed = np.array(closed)
            return {"pass_time": t, "channel": pair["V"][:-1],
                    "mw_core_min_pct_k": float(np.nanmin(pct[core])),
                    "mw_core_mean_pct_k": float(np.nanmean(pct[core])),
                    "mw_deep_convection_frac": float((pct[core] < 250).mean()),
                    "mw_eyewall_closure": float(np.nanmean(closed)) if np.isfinite(closed).sum() >= 6 else np.nan}
    return None


def microwave(storm_ids, tmp):
    rows, failed = [], 0
    for sid in storm_ids:
        year, num = sid[4:], sid[2:4]
        keys = [k for k in s3_keys(f"v01r01/final/{year}/AL/{num}/") if any(s in k for s in MW_SENSORS)]
        for key in keys:
            path = os.path.join(tmp, os.path.basename(key))
            try:
                download(f"{TCPRIMED}/{key}", path)
                f = pass_features(path)  # one file at a time: netCDF4 is not thread-safe
            except (OSError, urllib.error.URLError, KeyError) as e:
                failed += 1
                print(f"  skipped {os.path.basename(key)}: {e}")
                continue
            finally:
                if os.path.exists(path):
                    os.remove(path)
            if f:
                f["storm_id"] = sid
                f["sensor"] = next(s.strip("_") for s in MW_SENSORS if s in key)
                rows.append(f)
    print(f"Microwave: {len(rows)} passes kept, {failed} files failed")
    cols = ["storm_id", "pass_time", "channel", "mw_core_min_pct_k", "mw_core_mean_pct_k",
            "mw_deep_convection_frac", "mw_eyewall_closure", "sensor"]
    pd.DataFrame(rows)[cols].to_csv(os.path.join(RAW, "mw_passes.csv"), index=False)


def main():
    os.makedirs(RAW, exist_ok=True)
    bt = best_track()
    table = bt.merge(weathernext(bt), left_on=["USA_ATCF_ID", "ISO_TIME"], right_on=["track_id", "init_time"])
    table["wn_change_24h"] = table.wn_wind_24h - table.WIND
    table["forecast_error"] = table.WIND24 - table.wn_wind_24h  # positive = forecast too low

    storms = sorted(table.USA_ATCF_ID.unique())
    with tempfile.TemporaryDirectory() as tmp:
        table = table.merge(environment(storms, tmp), on=["USA_ATCF_ID", "ISO_TIME"], how="left")
        microwave(storms, tmp)

    table = table.rename(columns={"USA_ATCF_ID": "storm_id", "NAME": "storm", "SEASON": "season", "ISO_TIME": "time",
                                  "LAT": "lat", "LON": "lon", "WIND": "wind_now_kt", "WIND24": "wind_actual_24h_kt",
                                  "DV24": "actual_change_24h_kt"})
    table = table.drop(columns=["track_id", "init_time", "WIND_m12"])
    first = ["storm_id", "storm", "season", "time", "lat", "lon", "wind_now_kt", "dv_past12h",
             "wn_wind_0h", "wn_wind_24h", "wn_change_24h", "wn_pres_0h", "wn_pres_24h", "wn_rmw_0h", "wn_rmw_24h",
             "wn_r34_0h", "wn_r34_24h", "wind_actual_24h_kt", "actual_change_24h_kt", "RI", "forecast_error"]
    table = table[first + [c for c in table.columns if c not in first]]
    table.to_csv(os.path.join(DATA, "training_table.csv"), index=False)
    print(f"{len(table)} rows, {table.storm_id.nunique()} storms, {int(table.RI.sum())} RI cases")


if __name__ == "__main__":
    try:
        main()
    except urllib.error.URLError as e:
        sys.exit(f"Download failed: {e}. Check your internet connection and try again.")
