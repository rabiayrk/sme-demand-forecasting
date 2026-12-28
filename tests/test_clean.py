import pandas as pd
import pytest

from sme_forecast import clean


def make_lines(*rows):
    lines = pd.DataFrame(rows, columns=["invoice", "stock_code", "quantity", "date", "customer"])
    return lines.assign(
        date=pd.to_datetime(lines["date"], format="ISO8601"), price=1.0, country="France"
    )


def test_days_in_both_sheets_are_counted_once():
    first = make_lines(("1", "10001", 5, "2010-11-30", 1.0), ("2", "10001", 7, "2010-12-01", 1.0))
    second = make_lines(("2", "10001", 7, "2010-12-01", 1.0), ("3", "10001", 2, "2010-12-10", 1.0))
    assert clean.join_years(first, second)["quantity"].tolist() == [5, 7, 2]


def test_cancellation_removes_the_order_too():
    lines = make_lines(
        ("1", "10001", 6, "2011-01-03 09:00", 1.0),
        ("2", "10001", 80000, "2011-01-03 10:00", 1.0),
        ("C3", "10001", -80000, "2011-01-03 10:12", 1.0),
    )
    assert clean.clean_lines(lines)["invoice"].tolist() == ["1"]


def test_partial_return_keeps_the_order():
    lines = make_lines(
        ("1", "10001", 10, "2011-01-03", 1.0),
        ("C2", "10001", -3, "2011-01-05", 1.0),
    )
    assert clean.clean_lines(lines)["quantity"].tolist() == [10]


def test_cancellation_does_not_touch_other_customers_or_later_orders():
    lines = make_lines(
        ("1", "10001", 10, "2011-01-03", 2.0),
        ("C2", "10001", -10, "2011-01-05", 1.0),
        ("3", "10001", 10, "2011-01-06", 1.0),
    )
    assert clean.clean_lines(lines)["invoice"].tolist() == ["1", "3"]


def test_only_products_are_kept():
    lines = make_lines(
        ("1", "POST", 1, "2011-01-03", 1.0),
        ("1", "85123a", 1, "2011-01-03", 1.0),
        ("1", "gift_0001_20", 1, "2011-01-03", 1.0),
    )
    assert clean.clean_lines(lines)["stock_code"].tolist() == ["85123A"]


def test_weekly_fills_gaps_and_drops_incomplete_weeks():
    # 2011-01-03 is a Monday
    lines = make_lines(
        ("1", "10001", 9, "2010-12-31", 1.0),
        ("2", "10001", 4, "2011-01-09 18:00", 1.0),
        ("3", "10001", 5, "2011-01-17", 1.0),
        ("4", "20002", 1, "2011-01-10", 1.0),
        ("5", "10001", 9, "2011-01-25", 1.0),
    )
    weekly = clean.to_weekly(lines, lines["date"].min(), lines["date"].max())

    first = weekly[weekly["stock_code"] == "10001"].set_index("week")["units"]
    assert first.to_dict() == {
        pd.Timestamp("2011-01-03"): 4,
        pd.Timestamp("2011-01-10"): 0,
        pd.Timestamp("2011-01-17"): 5,
    }
    second = weekly[weekly["stock_code"] == "20002"]
    assert second["week"].min() == pd.Timestamp("2011-01-10")


def test_known_at_includes_the_whole_day():
    lines = make_lines(
        ("1", "10001", 1, "2011-06-05 17:00", 1.0),
        ("2", "10001", 1, "2011-06-06 08:00", 1.0),
    )
    assert clean.known_at(lines, "2011-06-05")["invoice"].tolist() == ["1"]


def test_check_stops_when_cleaning_drops_too_much():
    raw = make_lines(*[("1", "10001", 1, "2011-01-03", 1.0)] * 10)
    weekly = pd.DataFrame(
        {"country": ["France"], "stock_code": ["10001"], "week": ["2011-01-03"], "units": [1]}
    )
    clean.check(raw, raw, weekly)
    with pytest.raises(ValueError, match="kept only 50%"):
        clean.check(raw, raw.head(5), weekly)
