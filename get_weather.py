"""Download weather for Saans NCR. Run:  python get_weather.py
Needs only Python (nothing to install, no account, no key). Takes about 8 minutes.
Safe to stop and run again: finished parts are kept.

Two kinds of data, from Open-Meteo (free for non-commercial use, CC BY 4.0):
  past      what the weather was, 2017-2023, for training
  forecast  what was PREDICTED a day before, 2024-2025, so testing stays honest
"""
import csv, json, time, urllib.error, urllib.parse, urllib.request, zipfile
from pathlib import Path

CITIES = {"Delhi": (28.65, 77.23), "Ghaziabad": (28.67, 77.45), "Noida": (28.57, 77.33),
          "Greater Noida": (28.47, 77.50), "Gurugram": (28.46, 77.03), "Faridabad": (28.41, 77.31)}
VARS = ["temperature_2m", "relative_humidity_2m", "precipitation", "wind_speed_10m",
        "wind_direction_10m", "surface_pressure"]
PAST = "https://archive-api.open-meteo.com/v1/archive"
FORECAST = "https://previous-runs-api.open-meteo.com/v1/forecast"
OUT = Path("weather_parts")


def get(url, params):
    full = url + "?" + urllib.parse.urlencode(params, safe=",")
    for attempt in range(6):
        try:
            with urllib.request.urlopen(full, timeout=120) as r:
                return json.load(r)["hourly"]
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise SystemExit(f"Stopped: HTTP {e.code}: {e.read().decode()[:300]}")
            why = f"HTTP {e.code}"
        except (OSError, ValueError, KeyError) as e:
            why = type(e).__name__
        print(f"   {why}, waiting a minute and trying again")
        time.sleep(60)
    raise SystemExit("Stopped: no answer after 6 tries. Run the script again later.")


def main():
    OUT.mkdir(exist_ok=True)
    jobs = [("past", PAST, VARS, f"{y}-01-01", f"{y}-12-31") for y in range(2017, 2024)]
    ends = ["03-31", "06-30", "09-30", "12-31"]
    starts = ["01-01", "04-01", "07-01", "10-01"]
    both = VARS + [v + "_previous_day1" for v in VARS]
    jobs += [("forecast", FORECAST, both, f"{y}-{a}", f"{y}-{b}")
             for y in (2024, 2025) for a, b in zip(starts, ends)]
    total, n = len(jobs) * len(CITIES), 0
    for kind, url, names, start, end in jobs:
        for city, (lat, lon) in CITIES.items():
            n += 1
            f = OUT / f"{kind}_{city.replace(' ', '_')}_{start}.csv"
            if f.exists():
                continue
            print(f"[{n}/{total}] {kind} {city} {start}")
            h = get(url, {"latitude": lat, "longitude": lon, "hourly": ",".join(names),
                          "start_date": start, "end_date": end,
                          "timezone": "Asia/Kolkata", "wind_speed_unit": "ms"})
            tmp = f.with_suffix(".tmp")
            with tmp.open("w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["city", "time"] + names)
                empty = [None] * len(h["time"])
                w.writerows(zip([city] * len(h["time"]), h["time"], *(h.get(v, empty) for v in names)))
            tmp.replace(f)
            time.sleep(5)
    with zipfile.ZipFile("saans_weather.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(OUT.glob("*.csv")):
            z.write(f, f.name)
    print("Done. Upload this file to the chat:", Path("saans_weather.zip").resolve())


if __name__ == "__main__":
    main()
