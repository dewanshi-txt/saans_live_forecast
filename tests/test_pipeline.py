import json
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import sources
from pipeline.features import build_features
from pipeline.update import ROOT, build, load_models, merge

FIX = Path(__file__).parent / "fixtures"


def matrix(n=200):
    rng = np.random.default_rng(0)
    t = pd.date_range("2025-01-01", periods=n, freq="h")
    return pd.DataFrame(rng.uniform(50, 400, (n, 3)), t, ["a", "b", "c"])


CITY = {"a": "Delhi", "b": "Delhi", "c": "Noida"}


def test_features_never_see_the_future():
    m = matrix()
    t = m.index[120]
    changed = m.copy()
    changed.loc[changed.index > t] = 499
    pd.testing.assert_frame_equal(build_features(m, CITY, [t]), build_features(changed, CITY, [t]))


def test_live_features_match_training_features():
    m = matrix()
    t = m.index[-1]
    full = build_features(m, CITY)
    pd.testing.assert_frame_equal(full.loc[[t]], build_features(m.iloc[-96:], CITY, [t]), rtol=1e-4)


def test_cpcb_parser():
    rows = sources.parse_cpcb((FIX / "cpcb.xml").read_text())
    assert [(r["city"], r["aqi"]) for r in rows] == [("Delhi", 312), ("Greater Noida", 280)]
    assert rows[0]["time"] == pd.Timestamp("2026-12-24 18:00") and rows[0]["pm25_index"] == 312


def test_data_gov_parser_applies_three_pollutant_rule():
    def rec(st, p, v):
        return dict(station=st, city="Ghaziabad", pollutant_id=p, avg_value=v, last_update="24-12-2026 18:00:00")
    rows = sources.parse_data_gov([rec("Loni", "PM2.5", "301"), rec("Loni", "PM10", "220"), rec("Loni", "CO", "40"),
                                   rec("X", "PM2.5", "99"), rec("X", "CO", "NA")])
    assert len(rows) == 1 and rows[0]["aqi"] == 301


def test_failed_sources_do_not_raise(monkeypatch):
    def boom():
        raise OSError("down")
    monkeypatch.setattr(sources, "from_cpcb", boom)
    monkeypatch.setattr(sources, "from_data_gov", boom)
    assert sources.fetch() == (None, [])


def test_end_to_end_after_a_long_gap():
    """First live run: one new hour, weeks after the bundled sample."""
    stations = {s["id"]: s for s in json.loads((ROOT / "seed/stations.json").read_text())}
    hist = pd.read_csv(ROOT / "seed/history.csv", parse_dates=["time"])
    hist = merge(hist, sources.parse_cpcb((FIX / "cpcb.xml").read_text()), stations)
    doc = build(hist, stations, "test", pd.Timestamp("2026-12-24 18:30"), load_models())
    assert [s["aqi"] for s in doc["stations"]] == [312, 280]
    assert doc["stations"][0]["id"] == "site_301"
    for s in doc["stations"]:
        for lo, mid, hi in s["forecast"].values():
            assert 1 <= lo <= mid <= hi <= 500


def test_data_gov_reads_every_city_when_the_server_caps_pages(monkeypatch):
    store = {"Delhi": 7, "Ghaziabad": 3, "Noida": 2, "Greater_Noida": 2, "Gurugram": 2, "Faridabad": 1}

    class Reply:
        ok, status_code = True, 200

        def __init__(self, body):
            self.body = body

        def json(self):
            return self.body

    def get(url, params, **_):
        city = params["filters[city]"]
        rows = [dict(station=f"{city} {i}", city=city, pollutant_id=p, avg_value="150",
                     last_update="25-12-2026 14:00:00")
                for i in range(store.get(city, 0)) for p in ("PM2.5", "PM10", "CO")]
        o = params["offset"]
        return Reply(dict(total=len(rows), records=rows[o:o + 10]))  # capped at 10

    monkeypatch.setenv("DATA_GOV_IN_KEY", "test")
    monkeypatch.setattr(sources.requests, "get", get)
    rows = sources.from_data_gov()
    assert len(rows) == 17
    assert {r["city"] for r in rows} == set(sources.NCR_CITIES)


def fake_weather(hours=120, start="2026-12-22"):
    from pipeline import weather
    t = pd.date_range(start, periods=hours, freq="h")
    rng = np.random.default_rng(1)
    h = {"time": t.strftime("%Y-%m-%dT%H:%M").tolist()}
    for v in weather.VARS:
        h[v] = rng.uniform(1, 10, hours).tolist()
        h[v + weather.SUFFIX] = rng.uniform(1, 10, hours).tolist()
    return [dict(hourly=h) for _ in weather.CITIES], t


def test_weather_uses_nothing_beyond_24_hours():
    from pipeline import weather
    body, t = fake_weather()
    w = weather.parse(body)
    at = t[60]
    changed = w.copy()
    late = changed["time"] > at + pd.Timedelta(hours=24)
    changed.loc[late, ["wind", "rain", "temp"]] = 99
    a, b = (weather.weather_features(x).loc[("Delhi", at)] for x in (w, changed))
    pd.testing.assert_series_equal(a, b)
    assert a.notna().all()


def test_day_old_forecast_gaps_are_filled_by_the_newest_run():
    from pipeline import weather
    body, t = fake_weather()
    h = body[0]["hourly"]
    h["wind_speed_10m_previous_day1"][100] = None
    w = weather.parse(body)
    assert w.loc[(w["city"] == "Delhi") & (w["time"] == t[100]), "wind"].item() == h["wind_speed_10m"][100]


def test_forecast_changes_with_weather_and_survives_without_it(monkeypatch):
    from pipeline import weather
    stations = {s["id"]: s for s in json.loads((ROOT / "seed/stations.json").read_text())}
    hist = pd.read_csv(ROOT / "seed/history.csv", parse_dates=["time"])
    hist = merge(hist, sources.parse_cpcb((FIX / "cpcb.xml").read_text()), stations)
    now, models = pd.Timestamp("2026-12-24 18:30"), load_models()
    wx = weather.weather_features(weather.parse(fake_weather()[0]))
    a, b = (build(hist, stations, "t", now, models, x)["stations"][0]["forecast"] for x in (wx, None))
    assert a["1"] == b["1"] and a["6"] == b["6"] and a["24"] != b["24"]

    def down(*_, **__):
        raise OSError("down")
    monkeypatch.setattr(weather.requests, "get", down)
    assert weather.fetch_weather() is None
