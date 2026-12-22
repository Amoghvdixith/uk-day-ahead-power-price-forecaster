"""Streamlit page. Run from the project folder:   streamlit run app/page.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # so the page can find our modules

import altair as alt
import pandas as pd
import streamlit as st

import data.load
import features.build
from data.timeutils import MARKET
from models.forecast_tomorrow import forecast_day
from settings import REPORTS

COLOURS = {"LightGBM forecast": "#257de0", "Same hour yesterday": "#f47230", "Actual price": "#191919"}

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


@st.cache_data(show_spinner="Training the model ...")
def get_forecast(saved_at: float):
    """saved_at changes when the data changes, which tells Streamlit to forecast again."""
    feats = features.build.load_features()
    day = feats["delivery_day"].max()
    return day, forecast_day(feats, day)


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
long = shown.melt("Time (UK)", lines, "Line", "Price")
st.altair_chart(
    alt.Chart(long).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=30)).encode(
        x=alt.X("Time (UK):T", axis=alt.Axis(format="%H:%M", grid=False), title="UK time"),
        y=alt.Y("Price:Q", title="£/MWh"),
        color=alt.Color("Line:N", scale=alt.Scale(domain=lines, range=[COLOURS[n] for n in lines]),
                        legend=alt.Legend(orient="top", title=None)),
        tooltip=[alt.Tooltip("Time (UK):T", format="%d %b %H:%M"), "Line:N", alt.Tooltip("Price:Q", format=".2f")],
    ).properties(height=340), width="stretch")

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
