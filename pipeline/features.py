"""Feature building, shared by training and live serving.

Both paths call `build_features` on the same hour x station matrix, so the live
model sees exactly the features it was trained on. Every feature uses only
readings at or before the anchor hour.
"""
import numpy as np
import pandas as pd

HORIZONS = (1, 6, 24)
LAGS = (1, 2, 3, 6, 12, 18, 24, 36, 48, 72)
QUANTILES = (0.1, 0.5, 0.9)
NCR_CITIES = ("Delhi", "Ghaziabad", "Noida", "Greater Noida", "Gurugram", "Faridabad")
# Features that need stored history. Some training rows have these blanked so the
# model still behaves in its first hours online, before history has built up.
HISTORY_PREFIXES = ("d_lag", "roll", "ncr_d", "city_d")


def build_features(aqi, city_of, anchors=None):
    """aqi: DataFrame, hourly IST index, one column per station id.

    Returns a long DataFrame indexed by (time, station).
    """
    aqi = aqi.astype("float32")
    ncr = aqi.mean(axis=1)
    cities = pd.Series({s: city_of[s] for s in aqi.columns})
    city = pd.DataFrame(
        {c: aqi[cities.index[cities == c]].mean(axis=1) for c in cities.unique()}
    )
    city = city[cities.values].set_axis(aqi.columns, axis=1)

    f = {"now": aqi}
    for k in LAGS:
        f[f"d_lag{k}"] = aqi - aqi.shift(k)
    roll = aqi.rolling(24, min_periods=6)
    f["roll_mean24"] = roll.mean() - aqi
    f["roll_min24"] = roll.min() - aqi
    f["roll_max24"] = roll.max() - aqi
    f["ncr_gap"] = -aqi.sub(ncr, axis=0)
    f["city_gap"] = city - aqi
    for k in (3, 6, 24):
        d = (ncr - ncr.shift(k)).to_numpy()[:, None]
        f[f"ncr_d{k}"] = pd.DataFrame(
            np.repeat(d, aqi.shape[1], axis=1), index=aqi.index, columns=aqi.columns
        )
        f[f"city_d{k}"] = city - city.shift(k)

    rows = aqi.index if anchors is None else pd.DatetimeIndex(anchors)
    pos = aqi.index.get_indexer(rows)
    out = {k: v.to_numpy(dtype="float32")[pos].ravel() for k, v in f.items()}
    n = aqi.shape[1]
    hour = np.repeat(rows.hour.to_numpy(), n)
    doy = np.repeat(rows.dayofyear.to_numpy(), n)
    out["hour"] = hour.astype("float32")
    out["doy_sin"] = np.sin(2 * np.pi * doy / 365.25).astype("float32")
    out["doy_cos"] = np.cos(2 * np.pi * doy / 365.25).astype("float32")
    idx = pd.MultiIndex.from_product([rows, aqi.columns], names=["time", "station"])
    return pd.DataFrame(out, index=idx)


def history_columns(columns):
    return [c for c in columns if c.startswith(HISTORY_PREFIXES)]
