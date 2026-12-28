import pandas as pd

from sme_forecast import config
from sme_forecast.features import FEATURES, build

KEYS = [*config.SERIES, "origin", "horizon"]


def row(rows, origin, horizon, stock_code="10001"):
    match = (
        (rows["stock_code"] == stock_code)
        & (rows["origin"] == origin)
        & (rows["horizon"] == horizon)
    )
    return rows[match].squeeze()


def test_values_for_a_known_series(weekly):
    # units are 1, 2, 3... so week 60 sold 60
    origin = weekly["week"].unique()[59]
    r = row(build(weekly), origin, horizon=2)

    assert r["week"] == origin + pd.Timedelta("14D")
    assert r["units"] == 62
    assert r["lag_0"] == 60
    assert r["lag_7"] == 53
    assert r["mean_4"] == (57 + 58 + 59 + 60) / 4
    assert r["last_year"] == 10


def test_future_sales_do_not_change_the_features(weekly):
    origin = weekly["week"].unique()[59]
    changed = weekly.assign(units=weekly["units"].where(weekly["week"] <= origin, 9999))

    def known(rows):
        rows = rows[rows["origin"] <= origin]
        return rows.set_index(KEYS)[FEATURES[1:]].sort_index()

    pd.testing.assert_frame_equal(known(build(weekly)), known(build(changed)))


def test_features_do_not_mix_products(weekly):
    first_origin = weekly["week"].unique()[config.MIN_ACTIVE_WEEKS - 1]
    r = row(build(weekly), first_origin, horizon=1, stock_code="20002")
    assert pd.isna(r["lag_7"])
    assert r["mean_12"] == 5


def test_products_that_stopped_selling_are_left_out(weekly):
    rows = build(weekly)
    last = rows[rows["origin"] == weekly["week"].max()]
    assert set(last["stock_code"]) == {"10001"}


def test_latest_origin_has_rows_without_a_target(weekly):
    rows = build(weekly)
    last = rows[rows["origin"] == weekly["week"].max()]
    assert last["horizon"].tolist() == [1, 2, 3, 4]
    assert last["units"].isna().all()
