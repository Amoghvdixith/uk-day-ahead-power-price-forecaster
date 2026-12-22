# Data

Raw, cached, and processed data files (`data/raw/`, `data/cache/`, `data/processed/`, and `*.parquet`) are excluded from this repository via `.gitignore`.

## How to download the data

From the project root (with your virtual environment activated — on Windows use `.venv\Scripts\python.exe`):

```bash
python -m data.load
```

Or launch the Streamlit app (`python -m streamlit run app/page.py` or `Start Forecast.bat` on Windows) and press **Download latest data**.

The first download takes a few minutes and populates:

- `data/cache/` — downloaded source data (`prices.parquet`, `ndf/`, `windfor/`, `weather/`)
- `data/processed/hourly.parquet` — cleaned hourly dataset aligned in UTC

Running `python -m features.build`, `python -m models.run_baselines`, and `python -m models.run_lightgbm` creates `data/processed/features.parquet` and `data/processed/predictions/`.

## Sources

No API keys are required:

- **Day-ahead prices (N2EX):** [NESO data portal](https://www.neso.energy/data-portal/day-ahead-power-exchange-prices-nordpool) (published by Nord Pool, NESO Open Data Licence). NESO publishes only the last five years of prices.
- **Demand & wind forecasts (NDF, WINDFOR):** [Elexon Insights](https://data.elexon.co.uk/) — only versions published by 09:30 UK time on D-1 are kept.
- **Weather forecasts:** [Open-Meteo](https://open-meteo.com/) (free for non-commercial use; archive available from delivery day 2024-03-08).

See [DATA_DICTIONARY.md](DATA_DICTIONARY.md) for column definitions, cleaning rules, and assumptions.
