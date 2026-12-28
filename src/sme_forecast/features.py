import pandas as pd

from sme_forecast import config
from sme_forecast.files import replacing

LAGS = [0, 1, 2, 3, 7]
WINDOWS = [4, 12, 26]

FEATURES = [
    "horizon",
    "week_of_year",
    "weeks_to_christmas",
    *(f"lag_{n}" for n in LAGS),
    *(f"mean_{n}" for n in WINDOWS),
    "std_12",
    "active_weeks",
    "last_year",
    "last_year_level",
]


def history_features(weekly: pd.DataFrame) -> pd.DataFrame:
    """Describe each series as it looked at the end of every week (the origin).

    lag_0 is the origin week itself, which is already known when we forecast.
    """
    df = weekly.sort_values([*config.SERIES, "week"]).reset_index(drop=True)
    units = df.groupby(config.SERIES, sort=False)["units"]

    def rolling(n, how, min_periods=1):
        result = units.rolling(n, min_periods=min_periods).agg(how)
        return result.reset_index(level=config.SERIES, drop=True)

    for n in LAGS:
        df[f"lag_{n}"] = units.shift(n)
    for n in WINDOWS:
        df[f"mean_{n}"] = rolling(n, "mean")
    df["std_12"] = rolling(12, "std", min_periods=2)

    sold = df.assign(sold=df["units"].gt(0).astype(int)).groupby(config.SERIES, sort=False)["sold"]
    df["active_weeks"] = (
        sold.rolling(config.ACTIVE_WINDOW, min_periods=1)
        .sum()
        .reset_index(level=config.SERIES, drop=True)
    )
    df["last_year_level"] = df.groupby(config.SERIES, sort=False)["mean_12"].shift(52)
    return df.rename(columns={"week": "origin"}).drop(columns="units")


def add_targets(history: pd.DataFrame, weekly: pd.DataFrame) -> pd.DataFrame:
    """Make one row per origin and horizon, and add what depends on the target week.

    `units` is what we predict. It is empty for weeks that have not happened yet.
    """
    rows = history.merge(pd.DataFrame({"horizon": range(1, config.HORIZON + 1)}), how="cross")
    rows["week"] = rows["origin"] + pd.to_timedelta(rows["horizon"] * 7, unit="D")
    rows["week_of_year"] = rows["week"].dt.isocalendar().week.astype(int)

    christmas = pd.to_datetime(rows["week"].dt.year.astype(str) + "-12-25")
    rows["weeks_to_christmas"] = (christmas - rows["week"]).dt.days // 7

    last_year = weekly.rename(columns={"units": "last_year"})
    last_year = last_year.assign(week=last_year["week"] + pd.Timedelta("364D"))
    rows = rows.merge(last_year, on=[*config.SERIES, "week"], how="left")
    return rows.merge(weekly, on=[*config.SERIES, "week"], how="left")


def build(weekly: pd.DataFrame) -> pd.DataFrame:
    history = history_features(weekly)
    active = history[history["active_weeks"] >= config.MIN_ACTIVE_WEEKS]
    return add_targets(active, weekly)


def main() -> None:
    rows = build(pd.read_parquet(config.WEEKLY))
    with replacing(config.FEATURES) as tmp:
        rows.to_parquet(tmp, index=False)
    print(f"{len(rows):,} rows, {len(FEATURES)} features")


if __name__ == "__main__":
    main()
