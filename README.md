# GB day-ahead power price forecaster

Forecasts the hourly N2EX day-ahead electricity price for Great Britain (£/MWh), using only information published before the auction closes.

**Result:** over a full unseen year, the model's average error was **41% smaller** than using the same hour yesterday. The gain is statistically significant (Diebold-Mariano statistic 8.33, p < 0.0001).

| Forecast | MAE | RMSE | MASE | MAE vs naive |
|---|---|---|---|---|
| **LightGBM (main model)** | **13.36** | **22.50** | **0.75** | **0.59** |
| LightGBM + weather (experiment) | 13.29 | 22.33 | 0.74 | 0.58 |
| Same hour yesterday (naive) | 22.76 | 37.54 | 1.27 | 1.00 |
| Same hour last week | 30.51 | 48.64 | 1.70 | 1.34 |

Test: 24 December 2025 to 23 December 2026, 8,736 hours, retrained every day.

![Average error by month](reports/error_by_month.png)

## App preview

![Streamlit forecast app](docs/app_screenshot.png)

## Run it on Windows

1. Install [Python 3.14](https://www.python.org/downloads/).
2. Download this project and unzip it.
3. Double-click `Setup.bat` (once only, takes a few minutes).
4. Double-click `Start Forecast.bat`. The page opens in your browser.
5. Press **Download latest data**. The first download takes a few minutes.

On Mac or Linux (not tested):

```
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app/page.py
```

## Repeat the results

On Windows, replace `python` with `.venv\Scripts\python.exe`. Run the steps in this order:

| Command | What it does |
|---|---|
| `python -m data.load` | Downloads and checks the data |
| `python -m features.build` | Builds 28 features and tests them for look-ahead leakage |
| `python -m models.run_baselines` | Scores the naive forecasts |
| `python -m models.run_lightgbm` | Runs the walk-forward test |
| `python -m evaluation.report` | Significance test, error tables and charts |
| `python -m models.forecast_tomorrow` | Forecasts the next delivery day |
| `python -m pytest` | Runs the automatic tests |

NESO publishes only the last five years of prices, so in later years a new download will no longer reach back to September 2021.

## How it works

- **Data:** prices, demand and wind forecasts, and weather forecasts. For demand and wind, only versions published by 09:30 UK time on the day before delivery are used.
- **Features:** past prices, demand minus wind, and the calendar.
- **Model:** LightGBM, 300 small decision trees, trained on the last two years.
- **Testing:** walk-forward. Train on the past, forecast one day, move forward, repeat. Settings were chosen on the year before the test.

More detail: [plain-English guide (PDF)](docs/Project_Guide.pdf), [data dictionary](data/DATA_DICTIONARY.md), [feature list](features/FEATURES.md).

## Project structure

```text
.
├── app/              Streamlit web app (page.py)
├── data/             Data loaders, checks, README, and data dictionary (cache/processed ignored)
├── docs/             Plain-English project guide (PDF)
├── evaluation/       Metrics, walk-forward runner, significance test, and report charts
├── features/         Feature engineering, leakage checks, and feature list
├── models/           Naive baselines, LightGBM model, tuning, and next-day forecast
├── reports/          Evaluation CSV tables and charts
├── tests/            Pytest suite
├── config.yaml       Project configuration
├── requirements.txt  Pinned Python dependencies
├── settings.py       Shared paths and settings loader
├── Setup.bat         Windows setup script
└── Start Forecast.bat Windows launcher for the Streamlit app
```

## Limits

- It misses price spikes: in hours at £300 or more, the average error was £132, no better than naive.
- It does not include gas prices, power station outages or flows to other countries.
- Beating a naive forecast does not show that it could make money. This is a learning project, not trading advice.

## Data sources

- Prices: [NESO data portal](https://www.neso.energy/data-portal/day-ahead-power-exchange-prices-nordpool), published by Nord Pool, under the NESO Open Data Licence
- Demand and wind forecasts: [Elexon Insights](https://data.elexon.co.uk/)
- Weather forecasts: [Open-Meteo](https://open-meteo.com/) (free for non-commercial use)

More detail on downloading and regenerating datasets: [data/README.md](data/README.md).

## License

This project is released under the [MIT License](LICENSE).
