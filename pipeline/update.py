"""Hourly job: fetch readings, extend history, forecast, write the site's JSON.

    python -m pipeline.update --state state --out site/data
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import HORIZONS, QUANTILES, build_features
from .sources import fetch, norm
from .weather import add_weather, fetch_weather

ROOT = Path(__file__).resolve().parents[1]
KEEP = pd.Timedelta(days=10)
FRESH = pd.Timedelta(hours=6)   # older than this, the page stops calling it live
SHOW = 72


def merge(hist, rows, stations):
    ids = {norm(s["name"]): s["id"] for s in stations.values()}
    new = []
    for r in rows:
        sid = ids.get(norm(r["name"]))
        if sid is None:  # station opened after training: the model needs no station id
            sid = "new_" + norm(r["name"])
            stations[sid] = dict(id=sid, name=r["name"], city=r["city"])
            ids[norm(r["name"])] = sid
        new.append((r["time"].floor("h"), sid, r["aqi"], r["pm25_index"]))
    new = pd.DataFrame(new, columns=["time", "station", "aqi", "pm25_index"])
    if len(new):
        hist = new if hist.empty else pd.concat([hist, new])
    hist = hist.drop_duplicates(["time", "station"], keep="last").sort_values(["time", "station"])
    return hist[hist["time"] > hist["time"].max() - KEEP]


def forecast(m, city_of, models, wx=None):
    """{station: {h: (lo, mid, hi)}} from the last hour in m. Missing now -> skipped."""
    x = build_features(m, city_of, [m.index[-1]])
    x = add_weather(x[x["now"].notna()], city_of, wx)
    now = x["now"].to_numpy()
    out = {s: {} for s in x.index.get_level_values(1)}
    for h in HORIZONS:
        p = np.sort(np.stack([now + models[h, q].predict(x[models[h, q].feature_name()]) for q in QUANTILES]), axis=0)
        for s, v in zip(out, np.clip(p, 1, 500).round().astype(int).T.tolist()):
            out[s][h] = v
    return out


def load_models(folder=ROOT / "models"):
    return {(h, q): lgb.Booster(model_file=str(folder / f"aqi_h{h}_q{int(q * 100)}.txt"))
            for h in HORIZONS for q in QUANTILES}


def build(hist, stations, source, now, models, wx=None):
    end = hist["time"].max()
    grid = pd.date_range(hist["time"].min(), end, freq="h")
    m = hist.pivot(index="time", columns="station", values="aqi").reindex(grid)
    # A station that skipped the newest hour keeps its last value for up to 2 h.
    m = m.ffill(limit=2)
    city_of = {s: stations[s]["city"] for s in m.columns}
    fc = forecast(m, city_of, models, wx)
    pm = hist[hist["time"] == end].set_index("station")["pm25_index"]
    items = []
    for s, f in fc.items():
        v = m[s].iloc[-SHOW:]
        p = pm.get(s)
        items.append(dict(id=s, name=stations[s]["name"], city=stations[s]["city"],
                          aqi=int(round(m[s].iloc[-1])), pm25_index=None if pd.isna(p) else int(p),
                          history=[None if np.isnan(a) else int(round(a)) for a in v],
                          forecast={str(h): r for h, r in f.items()}))
    items.sort(key=lambda r: -r["aqi"])
    return dict(generated=f"{now:%Y-%m-%dT%H:%M}+05:30", observed=f"{end:%Y-%m-%dT%H:%M}+05:30",
                source=source, weather=wx is not None, fresh_hours=FRESH / pd.Timedelta(hours=1), stations=items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", type=Path, default=ROOT / "state")
    ap.add_argument("--out", type=Path, default=ROOT / "site" / "data")
    ap.add_argument("--offline", action="store_true", help="rebuild from stored history only")
    a = ap.parse_args()
    a.state.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)

    stations = {s["id"]: s for s in json.loads((ROOT / "seed" / "stations.json").read_text())}
    extra = a.state / "stations.json"
    if extra.exists():
        stations.update({s["id"]: s for s in json.loads(extra.read_text())})
    hf, meta = a.state / "history.csv", a.state / "source.json"
    seeded = not hf.exists()
    hist = pd.read_csv(ROOT / "seed" / "history.csv" if seeded else hf, parse_dates=["time"])
    source, rows = (None, []) if a.offline else fetch()
    now = pd.Timestamp.now("Asia/Kolkata").tz_localize(None)
    rows = [r for r in rows if r["time"] <= now + pd.Timedelta(hours=1)]  # drop bad clocks
    if rows:
        hist = merge(hist, rows, stations)
        meta.write_text(json.dumps(source))
    label = (source or (json.loads(meta.read_text()) if meta.exists() else "bundled sample"))
    wx = None if a.offline else fetch_weather()
    doc = build(hist, stations, label, now, load_models(), wx)
    (a.out / "latest.json").write_text(json.dumps(doc, separators=(",", ":")))
    (a.out / "metrics.json").write_text((ROOT / "models" / "metrics.json").read_text())
    hist.to_csv(hf, index=False)
    extra.write_text(json.dumps(list(stations.values())))
    print(f"{len(doc['stations'])} stations, observed {doc['observed']}, source: {label}")


if __name__ == "__main__":
    main()
