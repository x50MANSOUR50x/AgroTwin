"""Train the weather model.   python train_model.py

Split by the TARGET date, so no training example is scored on a validation or test day:
train <= 2021, validation 2022-2023, test 2024-2025.
Model choice and rain threshold use validation only; test is used once, for the report.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, mean_absolute_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import weather_features as wf

HERE = Path(__file__).resolve().parent
TRAIN_END, VAL_END = pd.Timestamp("2021-12-31"), pd.Timestamp("2023-12-31")


def candidates():
    return {
        "ridge": make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        "hgb": HistGradientBoostingRegressor(max_iter=200, learning_rate=0.08, random_state=0),
    }


def best_threshold(y, p):
    grid = np.linspace(0.05, 0.9, 35)
    return float(grid[int(np.argmax([f1_score(y, p >= t, zero_division=0) for t in grid]))])


def split_data(data):
    """Return train, validation, test. A row is dropped if it was observed in an earlier period."""
    made, target = data["timestamp"], data["target_date"]
    return (data[target <= TRAIN_END],
            data[(made > TRAIN_END) & (target <= VAL_END)],
            data[made > VAL_END])


def train(data_dir, out_dir, horizon=3):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df = wf.load_data(str(data_dir))
    feat = wf.build_features(df)
    cols = wf.feature_columns(feat)

    past = df[df["timestamp"] <= TRAIN_END]
    clim = past.groupby(["zone_id", past["timestamp"].dt.dayofyear.rename("doy")])[wf.REG_TARGETS].mean()
    rain_rate = (past["rainfall_mm"] >= wf.RAIN_MM).groupby(past["zone_id"]).mean()

    bundle = {"features": cols, "horizon": horizon, "models": {}, "rain_threshold": {}, "test_mae": {}}
    rows, start = [], time.time()
    for h in range(1, horizon + 1):
        data = feat.join(wf.build_targets(df, h).drop(columns=["zone_id", "timestamp"])).dropna()
        tr, va, te = split_data(data)
        print(f"\nDay +{h}: train {len(tr)}, validation {len(va)}, test {len(te)}")
        for tgt in wf.REG_TARGETS:
            y = f"y_{tgt}"
            fitted = {n: m.fit(tr[cols], tr[y]) for n, m in candidates().items()}
            best = min(fitted, key=lambda n: mean_absolute_error(va[y], fitted[n].predict(va[cols])))
            mae = mean_absolute_error(te[y], fitted[best].predict(te[cols]))
            same_as_today = mean_absolute_error(te[y], te[f"{tgt}_lag0"])
            keys = pd.MultiIndex.from_arrays([te["zone_id"], te["target_date"].dt.dayofyear])
            season = mean_absolute_error(te[y], clim[tgt].reindex(keys).to_numpy())
            beats = bool(mae < min(same_as_today, season))
            rows.append(dict(day=h, target=tgt, model=best, MAE=mae, MAE_same_as_today=same_as_today,
                             MAE_seasonal_average=season, beats_both=beats))
            bundle["models"][(h, tgt)] = fitted[best]
            bundle["test_mae"][(h, tgt)] = float(mae)
            print(f"  {tgt:18s} {best:5s} MAE {mae:6.2f} | same as today {same_as_today:6.2f} | "
                  f"season {season:6.2f} | {'OK' if beats else 'NOT BETTER'}")

        # No class weights: they inflate rain_probability far above the real chance of rain.
        clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, l2_regularization=1.0, random_state=0)
        clf.fit(tr[cols], tr["y_rain_day"])
        thr = best_threshold(va["y_rain_day"], clf.predict_proba(va[cols])[:, 1])
        p, yt = clf.predict_proba(te[cols])[:, 1], te["y_rain_day"].to_numpy()
        hit = (p >= thr) & (yt == 1)
        both = len(np.unique(yt)) == 2
        brier = brier_score_loss(yt, p)
        brier_rate = brier_score_loss(yt, te["zone_id"].map(rain_rate).to_numpy())
        rows.append(dict(day=h, target="rain_day", model="hgb", threshold=thr,
                         precision=hit.sum() / max((p >= thr).sum(), 1), recall=hit.sum() / max((yt == 1).sum(), 1),
                         F1=f1_score(yt, p >= thr, zero_division=0),
                         ROC_AUC=roc_auc_score(yt, p) if both else np.nan,
                         PR_AUC=average_precision_score(yt, p) if both else np.nan,
                         Brier=brier, Brier_zone_average=brier_rate, beats_both=bool(brier < brier_rate),
                         mean_probability=p.mean(), real_rain_share=yt.mean()))
        r = rows[-1]
        print(f"  rain: recall {r['recall']:.2f}, precision {r['precision']:.2f}, F1 {r['F1']:.2f} | "
              f"mean probability {p.mean():.3f} vs real {yt.mean():.3f} | "
              f"Brier {brier:.4f} vs {brier_rate:.4f} {'OK' if brier < brier_rate else 'NOT BETTER'}")
        bundle["models"][(h, "rain_day")] = clf
        bundle["rain_threshold"][h] = thr

        wet, wet_te = tr[tr["y_rain_day"] == 1], te[te["y_rain_day"] == 1]
        amount = None
        if len(wet) >= 50:
            amount = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.05, random_state=0)
            amount.fit(wet[cols], np.log1p(wet["y_rain_mm"]))
            if len(wet_te):
                rows.append(dict(day=h, target="rainfall_mm_on_rainy_days", model="hgb",
                                 MAE=mean_absolute_error(wet_te["y_rain_mm"], np.expm1(amount.predict(wet_te[cols])))))
        bundle["models"][(h, "rain_amount")] = amount
        bundle["rain_fallback_mm"] = float(wet["y_rain_mm"].median()) if len(wet) else 2.0

    joblib.dump(bundle, out_dir / "weather_model.joblib", compress=3)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out_dir / "metrics.csv", index=False)
    checks = metrics.dropna(subset=["beats_both"])
    print(f"\nBetter than the simple baselines: {int(checks['beats_both'].sum())} of {len(checks)}")
    print(f"Saved to {out_dir} in {time.time() - start:.0f}s")
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=HERE / "data")
    ap.add_argument("--out-dir", default=HERE / "models")
    ap.add_argument("--horizon", type=int, default=3)
    a = ap.parse_args()
    train(a.data_dir, a.out_dir, a.horizon)
