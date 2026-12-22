# Data dictionary

File: `data/processed/hourly.parquet`. One row per hour. The index `ts_utc` is the **start** of the hour in **UTC**.

"Known by" is when the value is available for delivery day D. The auction closes at 09:50 UK time on D-1; we use nothing published after 09:30.

| Column | Meaning | Unit | Source | Known by |
|---|---|---|---|---|
| `price_gbp_mwh` | N2EX day-ahead price. **This is the target.** | GBP/MWh | NESO data portal | About 10:00 on D-1, **after** the auction. Use only as a lag. |
| `demand_fc_mw` | National Demand forecast, mean of two half-hours | MW | Elexon NDF | 09:30 on D-1 |
| `demand_fc_published` | When that forecast was published | UTC time | Elexon NDF | - |
| `wind_fc_mw` | Forecast output of transmission-metered wind farms | MW | Elexon WINDFOR | 09:30 on D-1 |
| `wind_fc_published` | When that forecast was published | UTC time | Elexon WINDFOR | - |
| `temp_fc_c` | Temperature forecast, weighted over six cities | deg C | Open-Meteo, 2 days ahead | End of D-2 |
| `wind100_fc_kmh` | Wind-speed forecast at 100 m, five wind-farm areas | km/h | Open-Meteo, 2 days ahead | End of D-2 |
| `solar_fc_wm2` | Solar radiation forecast, four solar areas | W/m2 | Open-Meteo, 2 days ahead | End of D-2 |
| `delivery_day` | Market day, 23:00-23:00 UK time | date | Calculated | Always |
| `hour_local` | Hour on the UK clock, 0-23 | - | Calculated | Always |
| `weekday` | 0 = Monday, 6 = Sunday (UK date) | - | Calculated | Always |
| `month`, `season` | UK month; winter = Dec-Feb, and so on | - | Calculated | Always |
| `is_weekend` | Saturday or Sunday | true/false | Calculated | Always |
| `is_holiday` | England & Wales bank holiday | true/false | `holidays` package | Always |
| `*_filled` | The value was missing and we interpolated it | true/false | Calculated | - |

## Cleaning rules

- **Prices are never filled.** A missing price stays missing.
- Forecast gaps of up to 2 hours inside one delivery day are interpolated and flagged. Longer gaps stay missing.
- An hour of demand needs both half-hours.
- Weather is empty before delivery day 2024-03-08, because the archive is incomplete before then.

## Assumptions

- **Price time zone is UTC.** NESO does not say so. Evidence: clock-change days have 24 rows, and UTC labels match Elexon's market index better than labels one hour either side.
- Weather locations and weights in `config.yaml` are our own judgement.
- Scottish bank holidays are not flagged separately.
- `wind_fc_mw` leaves out most small wind farms on local networks. These reduce `demand_fc_mw` instead, as does small-scale solar.
