"""Is LightGBM really better than "same hour yesterday", and where?

Run from the project folder:   python -m evaluation.report
"""
import matplotlib
import matplotlib.dates
matplotlib.use("Agg")                      # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from data.load import load_hourly
from data.timeutils import UK
from models.run_baselines import PREDICTIONS
from settings import REPORTS

BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#191919", "#666666"


def diebold_mariano(naive_error: pd.Series, model_error: pd.Series, lags: int = 7):
    """Diebold-Mariano test on DAILY mean absolute errors.

    1. For each day, take naive error minus model error. Positive = the model won that day.
    2. Ask whether the average of these differences is clearly above zero.
    It is a t-test, with standard errors (Newey-West) that allow nearby days to be related.
    Returns the average gain, the test statistic and the one-sided p-value.
    """
    diff = (naive_error - model_error).to_numpy()
    fit = sm.OLS(diff, np.ones(len(diff))).fit(cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": True})
    stat = float(fit.tvalues[0])
    p = float(fit.pvalues[0]) / 2          # one-sided: we ask "better?", not "different?"
    return float(diff.mean()), stat, p if stat > 0 else 1 - p


def load_errors() -> pd.DataFrame:
    """Actual price, both forecasts, and their absolute errors, for every scored hour."""
    df = load_hourly()
    for col, name in (("model", "lightgbm"), ("naive", "naive_yesterday")):
        df[col] = pd.read_parquet(PREDICTIONS / f"{name}.parquet")[name]
    df = df.dropna(subset=["price_gbp_mwh", "model", "naive"]).rename(columns={"price_gbp_mwh": "actual"})
    df["model_error"] = (df["actual"] - df["model"]).abs()
    df["naive_error"] = (df["actual"] - df["naive"]).abs()
    return df


def breakdown(df: pd.DataFrame) -> pd.DataFrame:
    """MAE of both forecasts in different situations."""
    price = pd.cut(df["actual"], [-np.inf, 0, 300, np.inf], right=False,
                   labels=["negative", "normal (0-300)", "spike (300+)"])
    groups = {"day type": df["is_weekend"].map({True: "weekend", False: "weekday"}),
              "season": df["season"], "price": price}
    parts = []
    for name, key in groups.items():
        g = df.groupby(key, observed=True)
        t = g[["model_error", "naive_error"]].mean().rename(columns={"model_error": "LightGBM", "naive_error": "naive"})
        t["hours"] = g.size()
        parts.append(pd.concat({name: t}, names=["group", "part"]))
    return pd.concat(parts)


def style(ax, title, subtitle, ylabel, xlabel=""):
    ax.set_title(title, loc="left", color=INK, fontsize=13, fontweight="bold", pad=26)
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, color=GREY, fontsize=9.5)
    ax.set_ylabel(ylabel, color=GREY)
    ax.set_xlabel(xlabel, color=GREY)
    ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=GREY, length=0)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#c2c2c2")


def finish(fig, ax, name):
    ax.legend(frameon=False, labelcolor=GREY, loc="upper left", ncols=3)
    ax.set_ylim(top=ax.get_ylim()[1] * 1.12)          # room for the legend
    fig.tight_layout()
    fig.savefig(REPORTS / name, dpi=150, facecolor="white")
    plt.close(fig)


def charts(df: pd.DataFrame):
    names = {"model_error": ("LightGBM", BLUE), "naive_error": ("Same hour yesterday", ORANGE)}

    fig, ax = plt.subplots(figsize=(9, 4.8))
    hourly = df.groupby("hour_local")[list(names)].mean()
    for col, (label, colour) in names.items():
        ax.plot(hourly.index, hourly[col], color=colour, linewidth=2, label=label)
    ax.set_xticks(range(0, 24, 3))
    ax.set_ylim(bottom=0)
    style(ax, "Average error by hour of day", "Test year, lower is better", "Mean absolute error (£/MWh)", "Hour (UK time)")
    finish(fig, ax, "error_by_hour.png")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    monthly = df[list(names)].groupby(df["delivery_day"].dt.to_period("M")).mean()
    x = np.arange(len(monthly))
    for shift, (col, (label, colour)) in zip((-0.19, 0.19), names.items()):
        ax.bar(x + shift, monthly[col], width=0.34, color=colour, label=label)
    ax.set_xticks(x, [m.strftime("%b\n%Y" if i == 0 or m.month == 1 else "%b") for i, m in enumerate(monthly.index)])
    style(ax, "Average error by month", "Test year, lower is better. December 2025 covers its last 8 days only.",
          "Mean absolute error (£/MWh)")
    finish(fig, ax, "error_by_month.png")

    fig, ax = plt.subplots(figsize=(11, 4.8))
    week = df[df["delivery_day"] > df["delivery_day"].max() - pd.Timedelta(days=7)]
    time = week.index.tz_convert(UK).tz_localize(None)
    ax.plot(time, week["actual"], color=INK, linewidth=2, label="Actual price")
    ax.plot(time, week["model"], color=BLUE, linewidth=2, label="LightGBM")
    ax.plot(time, week["naive"], color=ORANGE, linewidth=1.5, linestyle=":", label="Same hour yesterday")
    ax.xaxis.set_major_locator(matplotlib.dates.DayLocator())
    ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%a %d %b"))
    style(ax, "Forecast and actual prices, last week of the test",
          f"{week['delivery_day'].min():%d %b} to {week['delivery_day'].max():%d %b %Y}, UK time", "£/MWh")
    finish(fig, ax, "forecast_vs_actual.png")


def main():
    df = load_errors()
    daily = df.groupby("delivery_day")[["naive_error", "model_error"]].mean()
    gain, stat, p = diebold_mariano(daily["naive_error"], daily["model_error"])
    print(f"Diebold-Mariano test, LightGBM against 'same hour yesterday' ({len(daily)} days)")
    print(f"  average gain   {gain:.2f} GBP/MWh")
    print(f"  test statistic {stat:.2f}")
    print(f"  p-value        {'below 0.0001' if p < 0.0001 else f'{p:.4f}'}")
    print("  LightGBM is significantly better at the 5% level." if p < 0.05 else "  The improvement is not significant.")

    table = breakdown(df)
    REPORTS.mkdir(exist_ok=True)
    table.to_csv(REPORTS / "error_breakdown.csv")
    pd.DataFrame([{"days": len(daily), "gain": gain, "statistic": stat, "p_value": p}]).to_csv(REPORTS / "dm_test.csv", index=False)
    print("\nMean absolute error (GBP/MWh)\n" + table.round(1).to_string())
    charts(df)
    print(f"\nSaved 3 charts and 2 tables in {REPORTS}")


if __name__ == "__main__":
    main()
