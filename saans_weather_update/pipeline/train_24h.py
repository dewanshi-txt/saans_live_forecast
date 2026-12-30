"""Train the 24-hour model with weather. Run after pipeline.train:

    python get_weather.py               # about 10 minutes, writes weather_parts/
    python -m pipeline.train_24h

Fit on 2017-2023 with the weather that occurred, plus March-December 2024 with
the forecasts issued a day earlier (weighted x4, since that is what the live
site gets). Method and tree counts were chosen by cross-validation inside 2024.
2025 is scored with real day-old forecasts. 2026 is not used.
"""
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import QUANTILES, build_features, history_columns
from .train import PARAMS, ROOT, band, load
from .weather import COLUMNS, SUFFIX, VARS, add_weather, weather_features

H, WEIGHT = 24, 4
FOLDS = [("2024-03-20", "2024-06-01"), ("2024-06-01", "2024-09-01"),
         ("2024-09-01", "2024-11-01"), ("2024-11-01", "2025-01-01")]


def read_weather(folder, kind):
    w = pd.concat(pd.read_csv(f, parse_dates=["time"]) for f in sorted(Path(folder).glob(f"{kind}_*.csv")))
    s = SUFFIX if kind == "forecast" else ""
    return weather_features(w[["city", "time"] + [v + s for v in VARS]]
                            .rename(columns={v + s: k for v, k in VARS.items()}))


def rows(m, city, wx, start, end, every, rng, blank=0.0):
    t = m.index[(m.index >= start) & (m.index < end)]
    t = t[t + pd.Timedelta(hours=H) < pd.Timestamp(end)]
    if every > 1:
        t = t[np.sort(rng.choice(len(t), len(t) // every, replace=False))]
    x = build_features(m, city, t)
    y = m.to_numpy("float32")[m.index.get_indexer(t + pd.Timedelta(hours=H))].ravel()
    ok = np.isfinite(y) & np.isfinite(x["now"].to_numpy())
    x, y = add_weather(x[ok], city, wx), y[ok]
    if blank:  # so the model copes with no history or no weather
        x.loc[rng.random(len(x)) < blank, history_columns(x.columns)] = np.nan
        x.loc[rng.random(len(x)) < blank, COLUMNS] = np.nan
    return x, y - x["now"].to_numpy(), y


def main():
    m, meta = load(ROOT / "data" / "cpcb-aqi.parquet")
    city = meta["City"].to_dict()
    m = m[m.index < "2026-01-01"]
    m = m.loc[:, m.notna().sum() > 24 * 90]
    actual, issued = (read_weather(ROOT / "weather_parts", k) for k in ("past", "forecast"))
    rng = np.random.default_rng(7)
    xa, da, _ = rows(m, city, actual, "2017-01-01", "2024-01-01", 4, rng, 0.15)
    xb, db, _ = rows(m, city, issued, "2024-03-20", "2025-01-01", 2, rng, 0.15)
    xv, dv, _ = rows(m, city, issued, "2024-03-20", "2025-01-01", 6, rng)
    tb, tv = (x.index.get_level_values(0) for x in (xb, xv))

    def data(x, d):
        return lgb.Dataset(pd.concat([xa, x]), np.r_[da, d], weight=np.r_[np.ones(len(da)), np.full(len(d), WEIGHT)])

    trees = {}
    for q in QUANTILES:
        total = 0
        for s, e in FOLDS:
            gap = pd.Timedelta(days=5)
            tr = ~((tb >= pd.Timestamp(s) - gap) & (tb < pd.Timestamp(e) + gap))
            va = (tv >= s) & (tv < e)
            train, ev = data(xb[tr], db[tr]), {}
            lgb.train({**PARAMS, "alpha": q}, train, 500, [lgb.Dataset(xv[va], dv[va], reference=train)],
                      callbacks=[lgb.record_evaluation(ev)])
            total = total + np.array(ev["valid_0"]["quantile"]) * va.sum()
        trees[q] = int(total.argmin()) + 1
        print("trees", q, trees[q], flush=True)

    xe, _, y = rows(m, city, issued, "2025-01-01", "2026-01-01", 1, rng)
    now = xe["now"].to_numpy()
    train = data(xb, db)
    fit = {q: lgb.train({**PARAMS, "alpha": q}, train, trees[q]) for q in QUANTILES}
    lo, mid, hi = np.sort(np.stack([now + fit[q].predict(xe) for q in QUANTILES]), axis=0)
    e, p = np.abs(mid - y), np.abs(now - y)
    blind, cold = xe.copy(), xe.copy()
    blind[COLUMNS] = np.nan
    cold[history_columns(cold.columns)] = np.nan
    wk = xe.index.get_level_values(0).to_period("W").astype(str)
    g = pd.DataFrame({"w": wk, "e": e, "p": p}).groupby("w").agg(["sum", "count"])
    ix = np.random.default_rng(1).integers(0, len(g), (2000, len(g)))
    ci = np.percentile(100 * (1 - g["e"]["sum"].to_numpy()[ix].sum(1) / g["p"]["sum"].to_numpy()[ix].sum(1)), [2.5, 97.5])
    bad = y > 300
    r = dict(horizon=H, n=int(len(y)), mae=e.mean(), mae_persistence=p.mean(),
             rmse=np.sqrt(((mid - y) ** 2).mean()), rmse_persistence=np.sqrt(((now - y) ** 2).mean()),
             gain_pct=100 * (1 - e.mean() / p.mean()), coverage80=100 * ((y >= lo) & (y <= hi)).mean(),
             band_acc=100 * (band(mid) == band(y)).mean(), band_acc_persistence=100 * (band(now) == band(y)).mean(),
             mae_above300=e[bad].mean(), mae_above300_persistence=p[bad].mean(),
             mae_no_history=np.abs(now + fit[0.5].predict(cold) - y).mean(),
             mae_no_weather=np.abs(now + fit[0.5].predict(blind) - y).mean())
    r = {k: round(float(v), 2) if k not in ("horizon", "n") else v for k, v in r.items()}
    r |= dict(gain_ci=[round(v, 1) for v in ci], trees={str(k): v for k, v in trees.items()},
              weather="day-ahead forecast, Open-Meteo", fit="2017-2024")
    print(json.dumps(r, indent=1), flush=True)

    path = ROOT / "models" / "metrics.json"
    doc = json.loads(path.read_text())
    doc["results"] = [r if q["horizon"] == H else q for q in doc["results"]]
    path.write_text(json.dumps(doc, indent=2))
    xc, dc, _ = rows(m, city, issued, "2024-03-20", "2026-01-01", 2, rng, 0.15)
    final = data(xc, dc)
    for q in QUANTILES:
        lgb.train({**PARAMS, "alpha": q}, final, trees[q]).save_model(ROOT / "models" / f"aqi_h{H}_q{int(q * 100)}.txt")
    print("saved")


if __name__ == "__main__":
    main()
