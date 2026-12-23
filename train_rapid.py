"""Train and test the final RAPID model (Run 12 blend) from data/features.csv.

    python train_rapid.py

Two tests, both by storm so no storm is ever in its own training data:
  loso  - leave one storm out, over all 45 storms
  2025  - train on 2023-2024, predict the 2025 season once
Writes results/final/{metrics.csv, predictions_loso.csv, predictions_2025.csv}.
"""
import argparse
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore", category=ConvergenceWarning)

CUTOFF = 0.3  # chance needed for a Watch (20+ kt) or an RI Warning (30+ kt)
LEVELS = np.array(["No alert", "Watch", "RI Warning"])

ENV_MODEL = ["wn_forecast_change_24h_kt", "change_past12h_kt", "shear_deep_kt", "room_to_grow_kt",
             "mid_humidity_pct", "wn_core_radius_km", "mw_eyewall_closure_z", "mw_core_mean_pct_k_z",
             "mw_eyewall_closure_trend", "ideal_score", "small_core", "ideal_x_calm"]
SIGNAL_MODEL = ENV_MODEL + ["wn_pres_drop_24h", "wn_rmw_shrink_24h", "wn_run_jump",
                            "change_past24h_kt", "had_RI_before"]
EXPERT = ["wn_forecast_change_24h_kt", "wn_core_radius_km", "small_core", "room_to_grow_kt",
          "shear_deep_kt", "wind_now_kt"]


def logit():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                         LogisticRegression(class_weight="balanced", C=0.05, max_iter=2000))


def ridge():
    return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=10))


def isotonic(p, y):
    return IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(p, y)


class Warner:
    """Calibrated chances of a 30+ kt and a 20+ kt gain from one input set.

    Calibration is fitted on out-of-fold predictions (5 groups of storms) so it never sees a
    prediction made from its own answers."""

    def __init__(self, cols):
        self.cols = cols

    def fit(self, df, groups):
        X, y30, y20 = df[self.cols].values, df.ri.values, df.gain20.values
        oof30, oof20 = np.zeros(len(df)), np.zeros(len(df))
        for a, b in GroupKFold(5).split(X, y30, groups):
            oof30[b] = logit().fit(X[a], y30[a]).predict_proba(X[b])[:, 1]
            oof20[b] = logit().fit(X[a], y20[a]).predict_proba(X[b])[:, 1]
        self.cal30, self.cal20 = isotonic(oof30, y30), isotonic(oof20, y20)
        self.m30, self.m20 = logit().fit(X, y30), logit().fit(X, y20)
        self.oof = self._calibrate(oof30, oof20)
        return self

    def _calibrate(self, r30, r20):
        p30 = self.cal30.predict(r30)
        return p30, np.maximum(self.cal20.predict(r20), p30)

    def predict(self, df):
        X = df[self.cols].values
        return self._calibrate(self.m30.predict_proba(X)[:, 1], self.m20.predict_proba(X)[:, 1])


class Rapid:
    """Blend of two warners, plus a wind boost and an 80% range taken from the environment warner."""

    def fit(self, df):
        groups = df.storm_id.values
        self.env = Warner(ENV_MODEL).fit(df, groups)
        self.sig = Warner(SIGNAL_MODEL).fit(df, groups)

        # boost expert: how far WeatherNext undershoots, learned from moments that gained 20+ kt
        Xe, err = df[EXPERT].values, df.forecast_error_kt.values
        oof_boost = np.zeros(len(df))
        for a, b in GroupKFold(5).split(Xe, err, groups):
            a = a[df.gain20.values[a] == 1]
            oof_boost[b] = ridge().fit(Xe[a], err[a]).predict(Xe[b])
        grew = df.gain20.values == 1
        self.expert = ridge().fit(Xe[grew], err[grew])

        # range: 10th-90th percentile of past errors, separately for each alert level
        p30, p20 = self.env.oof
        level = alert_level(p30, p20)
        resid = df.actual_24h_kt.values - (df.wn_forecast_24h_kt.values + p30 * oof_boost)
        overall = np.quantile(resid, [0.1, 0.9])
        self.band = np.array([np.quantile(resid[level == k], [0.1, 0.9]) if (level == k).sum() >= 15 else overall
                              for k in range(3)])
        return self

    def predict(self, df):
        e30, e20 = self.env.predict(df)
        s30, s20 = self.sig.predict(df)
        p30, p20 = (e30 + s30) / 2, (e20 + s20) / 2
        level = alert_level(p30, p20)
        forecast = df.wn_forecast_24h_kt.values + p30 * self.expert.predict(df[EXPERT].values)
        return pd.DataFrame({"p_ri": p30, "p_gain20": p20, "level": LEVELS[level], "rapid_forecast_kt": forecast,
                             "range_low_kt": forecast + self.band[level, 0],
                             "range_high_kt": forecast + self.band[level, 1]}, index=df.index)


def alert_level(p30, p20):
    return np.where(p30 >= CUTOFF, 2, np.where(p20 >= CUTOFF, 1, 0))


def scores(df, pred):
    ri = df.ri.values == 1
    small_gain = (df.actual_24h_kt - df.wind_now_kt).values < 20
    alert, warn = pred.level.values != "No alert", pred.level.values == "RI Warning"
    err = pred.rapid_forecast_kt.values - df.actual_24h_kt.values
    raw = df.wn_forecast_24h_kt.values - df.actual_24h_kt.values
    inside = (df.actual_24h_kt >= pred.range_low_kt) & (df.actual_24h_kt <= pred.range_high_kt)
    google_warn = df.wn_forecast_change_24h_kt.values >= 30
    return {"storms": df.storm_id.nunique(), "rows": len(df), "ri_cases": int(ri.sum()),
            "auc": round(roc_auc_score(ri, pred.p_ri), 3),
            "ri_flagged": int((alert & ri).sum()), "ri_warned": int((warn & ri).sum()),
            "google_ri_flagged": int((google_warn & ri).sum()),
            "warnings": int(warn.sum()), "alerts_on_gain_under_20kt": int((alert & small_gain).sum()),
            "mae_all_kt": round(np.abs(err).mean(), 2), "mae_ri_kt": round(np.abs(err[ri]).mean(), 2),
            "mae_no_ri_kt": round(np.abs(err[~ri]).mean(), 2),
            "google_mae_all_kt": round(np.abs(raw).mean(), 2), "google_mae_ri_kt": round(np.abs(raw[ri]).mean(), 2),
            "range_coverage": round(inside.mean(), 2)}


def leave_one_storm_out(df):
    parts = []
    for tr, te in LeaveOneGroupOut().split(df, groups=df.storm_id):
        parts.append(Rapid().fit(df.iloc[tr]).predict(df.iloc[te]))
    return pd.concat(parts).loc[df.index]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features", default=os.path.join("data", "features.csv"))
    ap.add_argument("--out", default=os.path.join("results", "final"))
    args = ap.parse_args()
    if not os.path.exists(args.features):
        sys.exit(f"Missing {args.features}. Run features.py first.")

    df = pd.read_csv(args.features)
    missing = sorted(set(SIGNAL_MODEL + EXPERT) - set(df.columns))
    if missing:
        sys.exit(f"{args.features} lacks columns: {', '.join(missing)}. Re-run features.py.")
    df["ri"] = df.RI.astype(int)
    df["gain20"] = ((df.actual_24h_kt - df.wind_now_kt) >= 20).astype(int)
    keep = ["storm_id", "storm", "time", "wind_now_kt", "wn_forecast_24h_kt", "actual_24h_kt", "RI"]

    os.makedirs(args.out, exist_ok=True)
    loso = leave_one_storm_out(df)
    pd.concat([df[keep], loso], axis=1).to_csv(os.path.join(args.out, "predictions_loso.csv"), index=False)

    train, test = df[df.season.isin([2023, 2024])], df[df.season == 2025]
    y25 = Rapid().fit(train).predict(test)
    pd.concat([test[keep], y25], axis=1).to_csv(os.path.join(args.out, "predictions_2025.csv"), index=False)

    metrics = pd.DataFrame([{"test": "leave one storm out", **scores(df, loso)},
                            {"test": "2025 (trained on 2023-2024)", **scores(test, y25)}])
    metrics.to_csv(os.path.join(args.out, "metrics.csv"), index=False)
    print(metrics.T.to_string(header=False))


if __name__ == "__main__":
    main()
