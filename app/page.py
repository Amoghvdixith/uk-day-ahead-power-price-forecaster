"""Streamlit page. Run from the project folder:   streamlit run app/page.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so the page can find our modules

import altair as alt
import pandas as pd
import streamlit as st

import data.load
import features.build
from data.timeutils import MARKET, UK
from models.forecast_tomorrow import forecast_day
from settings import HOURLY_FILE, PROCESSED, REPORTS

COLOURS = {"LightGBM forecast": "#257de0", "Same hour yesterday": "#f47230", "Actual price": "#191919"}
PREDICTIONS = PROCESSED / "predictions"
LGBM_FILE = PREDICTIONS / "lightgbm.parquet"
NAIVE_FILE = PREDICTIONS / "naive_yesterday.parquet"


def plot_day(shown: pd.DataFrame, lines: list[str], label_col: str | None = None):
    """Draw the hourly price comparison chart for one delivery day."""
    id_col = label_col if label_col else "Time (UK)"
    long = shown.melt(id_col, lines, "Line", "Price")
    if label_col:
        x = alt.X(f"{label_col}:N", sort=shown[label_col].tolist(),
                  axis=alt.Axis(grid=False, labelAngle=-45), title="UK time")
        tip_x = alt.Tooltip(f"{label_col}:N", title="Time (UK)")
    else:
        x = alt.X("Time (UK):T", axis=alt.Axis(format="%H:%M", grid=False), title="UK time")
        tip_x = alt.Tooltip("Time (UK):T", format="%d %b %H:%M")
    st.altair_chart(
        alt.Chart(long).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=30)).encode(
            x=x,
            y=alt.Y("Price:Q", title="£/MWh"),
            color=alt.Color("Line:N", scale=alt.Scale(domain=lines, range=[COLOURS[n] for n in lines]),
                            legend=alt.Legend(orient="top", title=None)),
            tooltip=[tip_x, "Line:N", alt.Tooltip("Price:Q", format=".2f")],
        ).properties(height=340), width="stretch")


@st.cache_data
def load_past_data(lgbm_mtime: float, naive_mtime: float, hourly_mtime: float) -> pd.DataFrame:
    """Join saved test-year predictions with actual prices from hourly.parquet."""
    lgbm = pd.read_parquet(LGBM_FILE)
    naive = pd.read_parquet(NAIVE_FILE)
    hourly = data.load.load_hourly()[["price_gbp_mwh", "delivery_day"]]
    return lgbm.join(naive).join(hourly)


def slice_past_day(past: pd.DataFrame, day) -> pd.DataFrame:
    """Return one delivery day's forecasts, actuals, and absolute miss."""
    rows = past[past["delivery_day"] == pd.Timestamp(day)].sort_index()
    uk = rows.index.tz_convert(UK)
    out = pd.DataFrame({
        "Time (UK)": uk.tz_localize(None),
        "LightGBM forecast": rows["lightgbm"].round(2),
        "Same hour yesterday": rows["naive_yesterday"].round(2),
        "Actual price": rows["price_gbp_mwh"].round(2),
    }, index=rows.index)
    out["Miss"] = (out["Actual price"] - out["LightGBM forecast"]).abs().round(2)
    # On the 25-hour autumn clock-change day, 01:00 repeats (BST then GMT).
    if out["Time (UK)"].duplicated().any():
        out["Hour (UK)"] = uk.strftime("%H:%M %Z")
    return out


def day_summary(table: pd.DataFrame) -> tuple[float, float, str] | None:
    """Return (model MAE, naive MAE, short comparison sentence), or None if no actuals."""
    known = table.dropna(subset=["Actual price", "LightGBM forecast", "Same hour yesterday"])
    if known.empty:
        return None
    model_mae = (known["Actual price"] - known["LightGBM forecast"]).abs().mean()
    naive_mae = (known["Actual price"] - known["Same hour yesterday"]).abs().mean()
    diff = abs(round(naive_mae, 2) - round(model_mae, 2))
    if model_mae < naive_mae:
        text = f"LightGBM was closer by £{diff:.2f}/MWh on average."
    elif naive_mae < model_mae:
        text = f"Same hour yesterday was closer by £{diff:.2f}/MWh on average."
    else:
        text = "Both forecasts had the same average miss."
    return model_mae, naive_mae, text

@st.cache_data(show_spinner="Training the model ...")
def get_forecast(saved_at: float):
    """saved_at changes when the data changes, which tells Streamlit to forecast again."""
    feats = features.build.load_features()
    day = feats["delivery_day"].max()
    return day, forecast_day(feats, day)


def main():
    st.set_page_config(page_title="GB power price forecast", layout="centered")
    st.title("GB day-ahead power price forecast")

    if st.button("Download latest data"):
        with st.spinner("Downloading data and rebuilding features. This takes about 30 seconds."):
            try:
                ok = data.load.main() == 0 and features.build.main() == 0
            except Exception as err:                      # for example, no internet
                ok = False
                st.error(f"Update failed: {err}")
        if ok:
            st.success("Data updated.")
        else:
            st.warning("The update did not finish, so the page is using the last saved data.")

    if not features.build.FEATURES_FILE.exists():
        st.info("No data yet. Press the button above to download it.")
        st.stop()

    day, table = get_forecast(features.build.FEATURES_FILE.stat().st_mtime)
    today = pd.Timestamp.now(MARKET).tz_localize(None).normalize()

    st.header(f"{day:%A %d %B %Y}")
    if day <= today:
        st.warning("This data is old. Press the button above to forecast tomorrow.")
    if not table["inputs_complete"].all():
        st.warning("Some inputs for this day are not published yet, so the forecast is less reliable. "
                   "The demand forecast normally arrives at about 08:45 UK time.")

    high, low = table.loc[table["forecast"].idxmax()], table.loc[table["forecast"].idxmin()]
    a, b, c = st.columns(3)
    a.metric("Average forecast", f"£{table['forecast'].mean():.0f}/MWh")
    b.metric(f"Highest, at {high['time_uk']:%H:%M}", f"£{high['forecast']:.0f}/MWh")
    c.metric(f"Lowest, at {low['time_uk']:%H:%M}", f"£{low['forecast']:.0f}/MWh")

    shown = table.rename(columns={"time_uk": "Time (UK)", "forecast": "LightGBM forecast",
                                  "same_hour_yesterday": "Same hour yesterday", "actual": "Actual price"})
    lines = [name for name in COLOURS if shown[name].notna().any()]
    plot_day(shown, lines)

    if "Actual price" in lines:
        known = table.dropna(subset=["actual", "forecast", "same_hour_yesterday"])
        model_miss = (known["actual"] - known["forecast"]).abs().mean()
        naive_miss = (known["actual"] - known["same_hour_yesterday"]).abs().mean()
        st.caption(f"The auction result for this day is already out. The model did not use it. "
                   f"Average miss: model £{model_miss:.2f}, same hour yesterday £{naive_miss:.2f} per MWh.")

    view = shown[["Time (UK)", *lines]]
    with st.expander("Hourly table"):
        st.dataframe(view, hide_index=True, width="stretch",
                     column_config={"Time (UK)": st.column_config.DatetimeColumn(format="DD MMM HH:mm"),
                                    **{n: st.column_config.NumberColumn(format="£%.2f") for n in lines}})
    st.download_button("Download as CSV", view.to_csv(index=False), f"forecast_{day:%Y-%m-%d}.csv", "text/csv")

    st.header("Compare a past day")
    if not LGBM_FILE.exists() or not NAIVE_FILE.exists():
        st.info("Saved predictions were not found. Run `python -m models.run_baselines`, "
                "then `python -m models.run_lightgbm`.")
    elif not HOURLY_FILE.exists():
        st.info("Saved actual prices were not found. Run `python -m data.load` first.")
    else:
        past = load_past_data(LGBM_FILE.stat().st_mtime, NAIVE_FILE.stat().st_mtime, HOURLY_FILE.stat().st_mtime)
        first_day = past["delivery_day"].min().date()
        last_day = past["delivery_day"].max().date()
        chosen = st.date_input("Delivery day", value=last_day, min_value=first_day, max_value=last_day,
                               help="Test year only (23:00 to 23:00 UK time).")
        past_table = slice_past_day(past, chosen)
        past_lines = [name for name in COLOURS if past_table[name].notna().any()]
        label_col = "Hour (UK)" if "Hour (UK)" in past_table.columns else None
        plot_day(past_table, past_lines, label_col=label_col)

        summary = day_summary(past_table)
        if summary is None:
            st.info("No actual prices are saved for this day, so only the forecasts are shown.")
        else:
            model_mae, naive_mae, verdict = summary
            m1, m2 = st.columns(2)
            m1.metric("LightGBM average miss (MAE)", f"£{model_mae:.2f}/MWh")
            m2.metric("Same hour yesterday MAE", f"£{naive_mae:.2f}/MWh")
            st.write(verdict)

        cols = [label_col or "Time (UK)", "LightGBM forecast", "Actual price", "Miss"]
        past_view = past_table[cols]
        col_cfg = {n: st.column_config.NumberColumn(format="£%.2f")
                   for n in ("LightGBM forecast", "Actual price", "Miss")}
        if not label_col:
            col_cfg["Time (UK)"] = st.column_config.DatetimeColumn(format="DD MMM HH:mm")
        with st.expander("Hourly comparison table"):
            st.dataframe(past_view, hide_index=True, width="stretch", column_config=col_cfg)
        st.download_button("Download comparison as CSV", past_view.to_csv(index=False),
                           f"compare_{chosen:%Y-%m-%d}.csv", "text/csv", key="past_day_csv")

    st.header("How good is the model?")
    if (REPORTS / "lightgbm_scores.csv").exists() and (REPORTS / "dm_test.csv").exists():
        scores = pd.read_csv(REPORTS / "lightgbm_scores.csv", index_col="model")
        dm = pd.read_csv(REPORTS / "dm_test.csv").iloc[0]
        model, naive = scores.loc["lightgbm"], scores.loc["naive_yesterday"]
        st.write(f"Over a full unseen test year, the model missed by **£{model['MAE']:.2f}/MWh** on average, against "
                 f"**£{naive['MAE']:.2f}/MWh** for \"same hour yesterday\": an error {1 - model['MAE'] / naive['MAE']:.0%} smaller. "
                 + ("The difference is statistically significant (Diebold-Mariano test)." if dm["p_value"] < 0.05
                    else "The difference is not statistically significant."))
        for chart in ("error_by_month.png", "error_by_hour.png"):
            if (REPORTS / chart).exists():
                st.image(str(REPORTS / chart))
        st.write("**Main weakness:** price spikes. In hours at £300/MWh or more, the model forecasts far too low "
                 "and does no better than \"same hour yesterday\".")
    else:
        st.info("Run the LightGBM and report modules to see the test results here.")

    st.caption("Student project for learning, not trading advice. Data: NESO, Elexon, Open-Meteo.")


if __name__ == "__main__":
    main()
