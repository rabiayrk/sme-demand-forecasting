import zipfile

import pandas as pd

from sme_forecast import config
from sme_forecast.files import replacing

COLUMNS = {
    "Invoice": "invoice",
    "StockCode": "stock_code",
    "Quantity": "quantity",
    "InvoiceDate": "date",
    "Price": "price",
    "Customer ID": "customer",
    "Country": "country",
}


def read_raw(path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z, z.open("online_retail_II.xlsx") as f:
        sheets = pd.read_excel(
            f, sheet_name=None, engine="calamine", dtype={"Invoice": str, "StockCode": str}
        )
    return join_years(*(s[list(COLUMNS)].rename(columns=COLUMNS) for s in sheets.values()))


def join_years(first: pd.DataFrame, second: pd.DataFrame) -> pd.DataFrame:
    # 1-9 December 2010 is in both sheets
    return pd.concat([first[first["date"] < second["date"].min()], second], ignore_index=True)


def drop_cancelled(lines: pd.DataFrame) -> pd.DataFrame:
    """Drop cancellations and the orders they cancel.

    Each one is matched to the customer's last order with the same product and quantity.
    Partial returns have no match, so the original order stays: that demand was real.
    """
    is_cancel = lines["invoice"].str.startswith("C")
    orders = lines[~is_cancel]
    cancels = lines[is_cancel & lines["customer"].notna() & (lines["quantity"] < 0)]

    open_orders: dict[tuple, list] = {}
    cancelled = []
    events = pd.concat([orders[orders["customer"].notna()], cancels]).sort_values(
        "date", kind="stable"
    )
    for row in events.itertuples():
        key = (row.customer, row.stock_code, abs(row.quantity))
        if row.quantity > 0:
            open_orders.setdefault(key, []).append(row.Index)
        elif open_orders.get(key):
            cancelled.append(open_orders[key].pop())
    return orders.drop(index=cancelled)


def clean_lines(raw: pd.DataFrame) -> pd.DataFrame:
    lines = raw.assign(stock_code=raw["stock_code"].str.strip().str.upper())
    # products are five digits and maybe a letter; the rest is postage, fees and vouchers
    lines = lines[lines["stock_code"].str.fullmatch(r"\d{5}[A-Z]*")]
    lines = drop_cancelled(lines)
    # zero price means a stock correction
    return lines[(lines["quantity"] > 0) & (lines["price"] > 0)]


def to_weekly(lines: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Sum units per week (Monday to Sunday) and drop the incomplete weeks at both ends.

    Weeks without sales are filled with zero, starting from the first sale of each series.
    """
    days = pd.date_range(start.normalize(), end.normalize(), freq="D")
    mondays = days[(days.day_of_week == 0) & (days + pd.Timedelta("6D") <= days[-1])]

    day = lines["date"].dt.normalize()
    week = day - pd.to_timedelta(day.dt.day_of_week, unit="D")
    units = lines.assign(week=week).groupby([*config.SERIES, "week"])["quantity"].sum()

    wide = units.unstack("week").reindex(columns=mondays.rename("week"))
    started = wide.notna().cummax(axis=1)
    weekly = wide.fillna(0).where(started).stack().dropna().rename("units").reset_index()
    return weekly.astype({"units": "int64"})


def known_at(raw: pd.DataFrame, as_of: str) -> pd.DataFrame:
    return raw[raw["date"] < pd.Timestamp(as_of) + pd.Timedelta("1D")]


def check(raw: pd.DataFrame, lines: pd.DataFrame, weekly: pd.DataFrame) -> None:
    """Stop the pipeline when the numbers look wrong, before a model learns from them."""
    problems = []
    if weekly.empty:
        problems.append("no complete week in the data")
    if raw["date"].isna().any():
        problems.append("some lines have no date")
    if len(lines) < 0.9 * len(raw):
        problems.append(f"cleaning kept only {len(lines) / len(raw):.0%} of the lines")
    if weekly.duplicated([*config.SERIES, "week"]).any():
        problems.append("a series has the same week twice")
    if problems:
        raise ValueError("; ".join(problems))


def main() -> None:
    raw = read_raw(config.RAW_ZIP)
    if config.AS_OF:
        raw = known_at(raw, config.AS_OF)
    lines = clean_lines(raw)
    weekly = to_weekly(lines, raw["date"].min(), raw["date"].max())
    check(raw, lines, weekly)

    with replacing(config.WEEKLY) as tmp:
        weekly.to_parquet(tmp, index=False)
    print(
        f"{len(raw):,} raw lines, {len(lines):,} sales, "
        f"{weekly.groupby(config.SERIES).ngroups:,} series, "
        f"{weekly['week'].min():%Y-%m-%d} to {weekly['week'].max():%Y-%m-%d}"
    )


if __name__ == "__main__":
    main()
