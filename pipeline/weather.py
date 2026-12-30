"""Weather inputs for the 24-hour model, shared by training and live serving.

Every value is the forecast that had been issued a day before the hour it
describes (Open-Meteo's `_previous_day1`). At forecast time t, all values up to
t + 24 h were therefore already known, so nothing leaks from the future.
"""
import numpy as np
import pandas as pd
import requests

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
# City centres: the weather models' grids are coarser than a city.
CITIES = {"Delhi": (28.65, 77.23), "Ghaziabad": (28.67, 77.45), "Noida": (28.57, 77.33),
          "Greater Noida": (28.47, 77.50), "Gurugram": (28.46, 77.03), "Faridabad": (28.41, 77.31)}
VARS = {"temperature_2m": "temp", "relative_humidity_2m": "rh", "precipitation": "rain",
        "wind_speed_10m": "wind", "wind_direction_10m": "dir", "surface_pressure": "press"}
SUFFIX = "_previous_day1"
HOURS = 24
BASE = ("temp", "rh", "rain", "wind", "press", "u", "v")
COLUMNS = [f"{p}_{b}" for p in ("wx_past", "wx_next", "wx_change") for b in BASE] + [
    "wx_next_windmax", "wx_next_rainhours"]


def weather_features(w):
    """w: columns city, time, and VARS' short names, hourly. Index: (city, time)."""
    out = {}
    for city, g in w.groupby("city"):
        g = g.set_index("time").sort_index()
        g = g.reindex(pd.date_range(g.index[0], g.index[-1], freq="h"))
        rad = np.deg2rad(g["dir"])
        g = g.assign(u=-g["wind"] * np.sin(rad), v=-g["wind"] * np.cos(rad))
        ahead = dict(window=HOURS, min_periods=HOURS * 3 // 4)
        past = g[list(BASE)].rolling(HOURS, min_periods=18).mean()
        nxt = g[list(BASE)].rolling(**ahead).mean().shift(-HOURS)
        f = pd.concat([past.add_prefix("wx_past_"), nxt.add_prefix("wx_next_"),
                       (nxt - past).add_prefix("wx_change_")], axis=1)
        f["wx_next_windmax"] = g["wind"].rolling(**ahead).max().shift(-HOURS)
        rainy = (g["rain"] > 0.1).where(g["rain"].notna()).astype(float)
        f["wx_next_rainhours"] = rainy.rolling(**ahead).mean().shift(-HOURS)
        out[city] = f[COLUMNS].astype("float32")
    return pd.concat(out, names=["city", "time"])


def add_weather(x, city_of, feats):
    """Join weather to rows indexed by (time, station). No weather -> blanks."""
    if feats is None:
        return x.assign(**{c: np.float32("nan") for c in COLUMNS})
    key = pd.MultiIndex.from_arrays([[city_of[s] for s in x.index.get_level_values(1)],
                                     x.index.get_level_values(0)])
    return pd.concat([x, feats.reindex(key).set_axis(x.index)], axis=1)


def parse(body):
    rows = []
    for city, place in zip(CITIES, body):
        h = place["hourly"]
        d = pd.DataFrame({short: h[name + SUFFIX] for name, short in VARS.items()}, dtype=float)
        newest = pd.DataFrame({short: h[name] for name, short in VARS.items()}, dtype=float)
        d = d.fillna(newest)  # hours the day-old forecast does not reach
        rows.append(d.assign(city=city, time=pd.to_datetime(h["time"])))
    return pd.concat(rows, ignore_index=True)


def fetch_weather():
    """Weather features for now, or None. The site must work without them."""
    try:
        r = requests.get(URL, timeout=60, params={
            "latitude": ",".join(str(p[0]) for p in CITIES.values()),
            "longitude": ",".join(str(p[1]) for p in CITIES.values()),
            "hourly": ",".join([v + SUFFIX for v in VARS] + list(VARS)), "past_days": 3, "forecast_days": 3,
            "timezone": "Asia/Kolkata", "wind_speed_unit": "ms"})
        r.raise_for_status()
        w = parse(r.json())
        last = w.dropna(subset=["wind"])["time"].max()
        print(f"[weather] forecast available until {last}")
        return weather_features(w)
    except Exception as e:  # a missing forecast must not stop the update
        print(f"[weather] failed: {type(e).__name__}. The 24 h forecast runs without weather.")
        return None
