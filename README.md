# Saans NCR

**Live site: [Saans NCR](https://dewanshi-txt.github.io/saans_live_forecast/)**
**Project report: [PDF, 5 pages](docs/Saans_NCR_Report.pdf)**

Air quality now, and 1, 6 and 24 hours ahead, for stations across Delhi, Ghaziabad, Noida, Greater Noida, Gurugram and Faridabad. A GitHub Action refreshes it every hour. There is no server to run or pay for.

Built by Dewanshi, final-year B.Tech Computer Science (AI) student.

## Results

Average miss (MAE, in AQI points) on 2025. The 1 h and 6 h models were fitted on 2017–2023, with 2024 used for early stopping. The 24 h model was fitted on 2017–2024 and also uses weather forecasts.

| Ahead | This model | No change | Better by (95% range) | Correct AQI band |
|---|---|---|---|---|
| 1 h | 2.4 | 3.2 | 24% (21 to 28) | 97.2% vs 96.6% |
| 6 h | 10.4 | 13.6 | 23% (21 to 26) | 88.6% vs 85.3% |
| 24 h | 27.9 | 34.1 | 18% (15 to 21) | 69.8% vs 64.4% |

- "No change" assumes the current AQI holds. Ranges come from resampling whole weeks.
- Weather is what improved 24 h: the same model without it misses by 30.3. It was scored with forecasts issued a day earlier, not with the weather that actually happened. It made no difference at 6 h, so only the 24 h model uses it.
- The 80% intervals contained the true value 80% of the time at 1 h, 78% at 6 h and 75% at 24 h, so the 24 h range is a little too narrow.
- With no stored history, as in the first hours after deployment, the gain is about 0% at 1 h and 6 h, and 13% at 24 h. If the weather service does not answer, the 24 h model still runs, with a miss of 30.4.
- 2026 was not used for fitting, tuning or scoring.
- The shipped model is refitted on 2017–2025. Full numbers: [`models/metrics.json`](models/metrics.json).

## How it works

```
CPCB feed ─┐                                    ┌─ GitHub Pages site
           ├─ pipeline/update.py ─ LightGBM ────┤
data.gov.in┘   (hourly Action)     3 horizons   └─ live-data branch (last 10 days)
                                   3 quantiles
Open-Meteo (CAMS PM2.5) ───────────────────────── fetched by the visitor's browser
Open-Meteo (day-ahead weather) ─ pipeline/weather.py ─ 24 h model only
```

The model predicts the change from the current AQI, using the station's last 72 hours, the city and NCR averages, hour and season. Training and live serving share one feature function, and a test checks that no feature can see the future.

It forecasts CPCB's AQI because that is the reading published live. That index is a 24-hour average, which makes short horizons easier than forecasting hourly PM2.5. The two kinds of score are not comparable.

## Put it online

1. Push this repo to GitHub as a **public** repo, branch `main`.
2. **Settings → Pages → Source: GitHub Actions**.
3. **Actions → Update and publish site → Run workflow**.

Recommended: get a free key from [data.gov.in](https://data.gov.in/) and add it under **Settings → Secrets and variables → Actions** as `DATA_GOV_IN_KEY`. Sign-up may ask for identity verification through Jan Parichay. Without the key, the site relies on CPCB's own feed, which may not answer from GitHub's servers.

If no source answers, the page says it is not live and gives the time of its last reading. The "Fetch readings and forecast" step in the Action log shows which source failed. GitHub pauses scheduled workflows in public repos after 60 days without activity; re-enable them in the Actions tab.

## Run it locally

```bash
pip install -r requirements-dev.txt
python -m pytest -q
python -m pipeline.update              # add --offline to use the bundled sample
python -m http.server -d site 8000     # open http://localhost:8000
python -m pipeline.train               # optional, retrains in about 5 minutes
python get_weather.py                  # optional, downloads weather history
python -m pipeline.train_24h           # optional, retrains the 24 h model
```

## Data and licences

- Code: MIT.
- Station AQI history: [Vonter/india-cpcb-aqi](https://github.com/Vonter/india-cpcb-aqi), from CPCB, under the [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/). `seed/` is an excerpt and stays under the ODbL.
- PM2.5 outlook: Copernicus Atmosphere Monitoring Service (CAMS), through [Open-Meteo](https://open-meteo.com/), free for non-commercial use.
- Weather: [Open-Meteo](https://open-meteo.com/), CC BY 4.0.
- Fonts: Anek Latin and Anek Devanagari, SIL Open Font License.

A student project, not an official advisory.
