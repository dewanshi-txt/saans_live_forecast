"""Train and evaluate the AQI forecaster.

    python -m pipeline.train            # downloads the public dataset on first run

Split by time, never shuffled:
    fit 2017-2023 | early stopping 2024 | scored once on 2025
2026 is deliberately not used for fitting, tuning or scoring.
The shipped model is then refitted on 2017-2025 with the chosen tree counts.
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import requests

from .features import HORIZONS, NCR_CITIES, QUANTILES, build_features, history_columns

ROOT = Path(__file__).resolve().parents[1]
URL = "https://raw.githubusercontent.com/Vonter/india-cpcb-aqi/main/data/cpcb-aqi.parquet"
PARAMS = dict(objective="quantile", learning_rate=0.06, num_leaves=47, min_data_in_leaf=400,
              feature_fraction=0.8, bagging_fraction=0.7, bagging_freq=1, max_bin=127,
              verbosity=-1, seed=7, num_threads=0)


def load(path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        r = requests.get(URL, timeout=300)
        r.raise_for_status()
        path.write_bytes(r.content)
    raw = pd.read_parquet(path)
    raw = raw[raw["City"].isin(NCR_CITIES)]
    hours = [c for c in raw.columns if c[:2].isdigit()]
    long = raw.melt(["Station ID", "City", "Date"], hours, "h", "aqi").dropna(subset=["aqi"])
    long["time"] = long["Date"] + pd.to_timedelta(long["h"].str[:2].astype(int), unit="h")
    long = long[long["aqi"].between(1, 500)]
    m = long.pivot_table(index="time", columns="Station ID", values="aqi", aggfunc="last")
    m = m.reindex(pd.date_range(m.index.min(), m.index.max(), freq="h"))
    meta = raw.sort_values("Date").groupby("Station ID")[["Station Name", "City"]].last()
    return m, meta


def dataset(m, city_of, start, end, h, every, rng, cold=0.0):
    t = m.index[(m.index >= start) & (m.index < end)]
    # targets must stay inside the split, so no label crosses into the next one
    t = t[t + pd.Timedelta(hours=h) < pd.Timestamp(end)]
    if every > 1:
        t = t[np.sort(rng.choice(len(t), len(t) // every, replace=False))]
    x = build_features(m, city_of, t)
    y = m.to_numpy("float32")[m.index.get_indexer(t + pd.Timedelta(hours=h))].ravel()
    ok = np.isfinite(y) & np.isfinite(x["now"].to_numpy())
    x, y = x[ok], y[ok]
    if cold:
        x.loc[rng.random(len(x)) < cold, history_columns(x.columns)] = np.nan
    return x, y - x["now"].to_numpy(), y


def band(v):
    return np.digitize(v, [50, 100, 200, 300, 400], right=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=ROOT / "data" / "cpcb-aqi.parquet")
    a = ap.parse_args()
    m, meta = load(a.data)
    city_of = meta["City"].to_dict()
    pre = m[m.index < "2026-01-01"]
    pre = pre.loc[:, pre.notna().sum() > 24 * 90]
    report, out = [], ROOT / "models"
    out.mkdir(exist_ok=True)
    for h in HORIZONS:
        rng = np.random.default_rng(7)
        xtr, dtr, _ = dataset(pre, city_of, "2017-01-01", "2024-01-01", h, 4, rng, 0.15)
        xva, dva, _ = dataset(pre, city_of, "2024-01-01", "2025-01-01", h, 4, rng, 0.15)
        xte, _, yte = dataset(pre, city_of, "2025-01-01", "2026-01-01", h, 1, rng)
        now, preds, trees = xte["now"].to_numpy(), {}, {}
        cold = xte.copy()
        cold[history_columns(cold.columns)] = np.nan
        for q in QUANTILES:
            tr = lgb.Dataset(xtr, dtr)
            b = lgb.train({**PARAMS, "alpha": q}, tr, 400, [lgb.Dataset(xva, dva, reference=tr)],
                          callbacks=[lgb.early_stopping(25, verbose=False)])
            trees[q], preds[q] = b.best_iteration, now + b.predict(xte)
            if q == 0.5:
                cold_mae = np.abs(now + b.predict(cold) - yte).mean()
        lo, mid, hi = np.sort(np.stack([preds[q] for q in QUANTILES]), axis=0)
        e, p = np.abs(mid - yte), np.abs(now - yte)
        # uncertainty of the gain: resample whole weeks, since hours are correlated
        wk = xte.index.get_level_values(0).to_period("W").astype(str)
        g = pd.DataFrame({"w": wk, "e": e, "p": p}).groupby("w").agg(["sum", "count"])
        ix = np.random.default_rng(1).integers(0, len(g), (2000, len(g)))
        se, sp = g["e"]["sum"].to_numpy()[ix].sum(1), g["p"]["sum"].to_numpy()[ix].sum(1)
        ci = np.percentile(100 * (1 - se / sp), [2.5, 97.5])
        bad = yte > 300
        r = dict(horizon=h, n=int(len(yte)), mae=e.mean(), mae_persistence=p.mean(),
                 rmse=np.sqrt(((mid - yte) ** 2).mean()), rmse_persistence=np.sqrt(((now - yte) ** 2).mean()),
                 gain_pct=100 * (1 - e.mean() / p.mean()), gain_ci=ci.tolist(),
                 coverage80=100 * ((yte >= lo) & (yte <= hi)).mean(),
                 band_acc=100 * (band(mid) == band(yte)).mean(),
                 band_acc_persistence=100 * (band(now) == band(yte)).mean(),
                 mae_above300=e[bad].mean(), mae_above300_persistence=p[bad].mean(),
                 mae_no_history=cold_mae, trees={str(k): v for k, v in trees.items()})
        r = {k: round(float(v), 2) if isinstance(v, (float, np.floating)) else v for k, v in r.items()}
        r["gain_ci"] = [round(v, 1) for v in r["gain_ci"]]
        report.append(r)
        print(json.dumps(r), flush=True)
        xf, df, _ = dataset(pre, city_of, "2017-01-01", "2026-01-01", h, 4, rng, 0.15)
        for q in QUANTILES:
            b = lgb.train({**PARAMS, "alpha": q}, lgb.Dataset(xf, df), trees[q])
            b.save_model(out / f"aqi_h{h}_q{int(q * 100)}.txt")
    (out / "metrics.json").write_text(json.dumps(
        dict(target="CPCB station AQI", stations=int(pre.shape[1]), fit="2017-2023",
             early_stopping="2024", test="2025", not_used="2026", shipped_model_fit="2017-2025",
             results=report), indent=2))


if __name__ == "__main__":
    main()
