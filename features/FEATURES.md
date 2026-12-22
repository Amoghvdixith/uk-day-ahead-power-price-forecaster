# Feature list

Written by `python -m features.build`. D is the delivery day we forecast. The auction closes at 09:50 UK time on D-1 and our cutoff is 09:30.

| Feature | Group | Meaning | Known at (UK time) |
|---|---|---|---|
| `price_lag_1d` | price | Price at the same UK hour, 1 day before | D-2, about 10:00 (auction for D-1) |
| `price_lag_2d` | price | Price at the same UK hour, 2 days before | D-3, about 10:00 |
| `price_lag_7d` | price | Price at the same UK hour, 7 days before | D-8, about 10:00 |
| `price_hour_mean_7d` | price | Mean price at this UK hour over D-7 to D-1 | D-2, about 10:00 (auction for D-1) |
| `price_d1_mean` | price | Mean price over all hours of D-1 | D-2, about 10:00 (auction for D-1) |
| `price_d1_min` | price | Lowest price of D-1 | D-2, about 10:00 (auction for D-1) |
| `price_d1_max` | price | Highest price of D-1 | D-2, about 10:00 (auction for D-1) |
| `price_d1_spread` | price | Highest minus lowest price of D-1 | D-2, about 10:00 (auction for D-1) |
| `price_d1_last` | price | Price in the last hour of D-1 (22:00-23:00 UK) | D-2, about 10:00 (auction for D-1) |
| `price_mean_7d` | price | Mean of the daily mean prices over D-7 to D-1 | D-2, about 10:00 (auction for D-1) |
| `demand_fc_mw` | forecast | Forecast national demand | D-1, 09:30 (last version before our cutoff) |
| `wind_fc_mw` | forecast | Forecast wind output | D-1, 09:30 (last version before our cutoff) |
| `residual_demand_mw` | forecast | Demand minus wind: what other plants must supply | D-1, 09:30 (last version before our cutoff) |
| `residual_day_mean` | forecast | Mean residual demand over delivery day D | D-1, 09:30 (last version before our cutoff) |
| `residual_day_max` | forecast | Peak residual demand on delivery day D | D-1, 09:30 (last version before our cutoff) |
| `residual_change_1d` | forecast | Residual demand minus its forecast for the same hour of D-1 | D-1, 09:30 (last version before our cutoff) |
| `temp_fc_c` | weather | Forecast temperature | End of D-2 (forecast made 2 days ahead) |
| `wind100_fc_kmh` | weather | Forecast wind speed at 100 m | End of D-2 (forecast made 2 days ahead) |
| `solar_fc_wm2` | weather | Forecast solar radiation | End of D-2 (forecast made 2 days ahead) |
| `hour_local` | calendar | Hour on the UK clock, 0-23 | Always known |
| `weekday` | calendar | 0 = Monday ... 6 = Sunday | Always known |
| `month` | calendar | Month, 1-12 | Always known |
| `is_weekend` | calendar | 1 on Saturday and Sunday | Always known |
| `is_holiday` | calendar | 1 on England & Wales bank holidays | Always known |
| `hour_sin` | calendar | Hour as a circle, so 23:00 is next to 00:00 (for SARIMAX) | Always known |
| `hour_cos` | calendar | Second half of the hour circle | Always known |
| `year_sin` | calendar | Day of year as a circle, so December is next to January | Always known |
| `year_cos` | calendar | Second half of the year circle | Always known |
