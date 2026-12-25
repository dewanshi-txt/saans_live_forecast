"""Live station readings. Each source returns a list of dicts:

    {id?, name, city, time (IST, naive), aqi, pm25_index, lat, lon}

CPCB's public feed needs no key. data.gov.in republishes the same readings and
needs a free key (env DATA_GOV_IN_KEY). If neither answers, the site says so
instead of showing old numbers as current.
"""
import os
import re
import xml.etree.ElementTree as ET

import pandas as pd
import requests

from .features import NCR_CITIES

CPCB_FEED = "https://airquality.cpcb.gov.in/caaqms/rss_feed"
DATA_GOV = "https://api.data.gov.in/resource/3b01bcb8-0b14-4abf-b6f2-c1bfd384ba69"
HEADERS = {"User-Agent": "saans-ncr (student air-quality forecast; hourly)"}


def norm(name):
    """'Anand Vihar, Delhi - DPCC' and 'Anand Vihar, Delhi-DPCC' are one station."""
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def city_key(c):
    return {"gurgaon": "Gurugram", "greater noida": "Greater Noida"}.get(
        c.replace("_", " ").strip().lower(), c.replace("_", " ").strip().title())


def number(v):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if 0 < v <= 500 else None


def when(v):
    t = pd.to_datetime(v, dayfirst=True, errors="coerce")
    return None if pd.isna(t) else t


def parse_cpcb(xml):
    rows = []
    for city in ET.fromstring(xml).iter("City"):
        name = city_key(city.get("id", ""))
        if name not in NCR_CITIES:
            continue
        for st in city.iter("Station"):
            idx = st.find("Air_Quality_Index")
            aqi = number(idx.get("Value")) if idx is not None else None
            t = when(st.get("lastupdate"))
            if aqi is None or t is None:
                continue
            pm = next((p for p in st.iter("Pollutant_Index") if p.get("id") == "PM2.5"), None)
            rows.append(dict(name=st.get("id"), city=name, time=t, aqi=aqi,
                             pm25_index=number(pm.get("Avg")) if pm is not None else None))
    return rows


def parse_data_gov(records):
    """One record per station and pollutant; AQI is the worst sub-index.

    CPCB only issues an AQI with at least three pollutants, one of them
    PM2.5 or PM10, so the same rule applies here.
    """
    by = {}
    for r in records:
        c = city_key(r.get("city", ""))
        v = number(r.get("avg_value", r.get("pollutant_avg")))
        t = when(r.get("last_update"))
        if c in NCR_CITIES and v is not None and t is not None:
            by.setdefault((r["station"], c, t), {})[r["pollutant_id"]] = v
    return [dict(name=n, city=c, time=t, aqi=max(p.values()), pm25_index=p.get("PM2.5"))
            for (n, c, t), p in by.items()
            if len(p) >= 3 and ("PM2.5" in p or "PM10" in p)]


def from_cpcb():
    r = requests.get(CPCB_FEED, headers=HEADERS, timeout=60)
    r.raise_for_status()
    return parse_cpcb(r.content)


# Asked for by city, not state: spellings differ between the two lists, and a
# state's first page can end before the cities we need.
CITY_NAMES = ("Delhi", "Ghaziabad", "Noida", "Greater Noida", "Greater_Noida",
              "Gurugram", "Gurgaon", "Faridabad")


def from_data_gov():
    key = os.environ.get("DATA_GOV_IN_KEY")
    if not key:
        raise RuntimeError("DATA_GOV_IN_KEY not set")
    records, errors = [], []
    for city in CITY_NAMES:
        offset = 0
        for _ in range(60):  # the server may return fewer rows than we ask for
            r = requests.get(DATA_GOV, headers=HEADERS, timeout=60, params={
                "api-key": key, "format": "json", "limit": 500, "offset": offset,
                "filters[city]": city})
            if not r.ok:  # never print the URL: it holds the key
                errors.append(f"{city}: HTTP {r.status_code}")
                break
            body = r.json()
            page = body.get("records", [])
            records += page
            offset += len(page)
            if not page or offset >= int(body.get("total") or 0):
                break
    if not records:
        raise RuntimeError("data.gov.in: " + ("; ".join(errors) or "no records"))
    rows = parse_data_gov(records)
    count = {c: sum(r["city"] == c for r in rows) for c in NCR_CITIES}
    print("[data.gov.in] by city:", ", ".join(f"{c} {n}" for c, n in count.items()))
    if errors:
        print("[data.gov.in] problems:", "; ".join(errors))
    return rows


def fetch():
    """Returns (source name, rows). Tries each source once, newest data wins."""
    best = (None, [])
    for name, fn in (("CPCB public feed", from_cpcb), ("data.gov.in", from_data_gov)):
        try:
            rows = fn()
        except Exception as e:  # one broken source must not stop the site
            print(f"[{name}] failed: {type(e).__name__}: "
                  f"{e if isinstance(e, RuntimeError) else 'no usable answer'}")
            continue
        print(f"[{name}] {len(rows)} NCR stations")
        if rows and (not best[1] or max(r["time"] for r in rows) > max(r["time"] for r in best[1])):
            best = (name, rows)
        if rows and pd.Timestamp.now("Asia/Kolkata").tz_localize(None) - max(
                r["time"] for r in rows) < pd.Timedelta(hours=3):
            break
    return best
