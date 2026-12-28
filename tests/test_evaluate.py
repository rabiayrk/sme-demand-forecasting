import numpy as np
import pandas as pd
import pytest

from sme_forecast import config
from sme_forecast.evaluate import folds, score
from sme_forecast.features import build
from sme_forecast.train import check_quality


def test_training_rows_never_reach_into_the_test_weeks(weekly):
    cutoffs = []
    for cutoff, train, test in folds(build(weekly)):
        cutoffs.append(cutoff)
        assert train["week"].max() <= cutoff < test["week"].min()
        assert test["units"].notna().all()

    assert len(cutoffs) == config.N_FOLDS
    assert set(np.diff(cutoffs)) == {pd.Timedelta("28D")}  # test weeks do not overlap


def test_score():
    result = score(np.array([10, 0, 20]), np.array([5, 3, 20]))
    assert result["wape"] == pytest.approx(8 / 30)
    assert result["mape"] == pytest.approx(0.25)  # the week without sales is skipped
    assert result["bias"] == pytest.approx(-2 / 30)


def test_model_must_beat_the_moving_average():
    check_quality({"lightgbm": {"wape": 0.70}, "moving_average": {"wape": 0.74}})
    with pytest.raises(RuntimeError, match="keeping the old model"):
        check_quality({"lightgbm": {"wape": 0.75}, "moving_average": {"wape": 0.74}})
