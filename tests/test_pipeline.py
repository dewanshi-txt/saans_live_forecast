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
