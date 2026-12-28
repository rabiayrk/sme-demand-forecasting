import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from sme_forecast.features import FEATURES

PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "random_state": 0,
    "n_jobs": 2,
    "verbose": -1,
}


def seasonal_naive(rows: pd.DataFrame) -> np.ndarray:
    """Same week last year, or the recent average for products without that history."""
    return rows["last_year"].fillna(rows["mean_4"]).to_numpy()


def moving_average(rows: pd.DataFrame) -> np.ndarray:
    return rows["mean_12"].to_numpy()


class DemandModel:
    """Predicts the expected units and a P90, the level that covers 9 weeks out of 10."""

    def __init__(self):
        # Tweedie fits sales well: many zeros, a long tail, and it predicts the mean
        self.mean = LGBMRegressor(objective="tweedie", **PARAMS)
        self.p90 = LGBMRegressor(objective="quantile", alpha=0.9, **PARAMS)

    def fit(self, rows: pd.DataFrame) -> "DemandModel":
        self.mean.fit(rows[FEATURES], rows["units"])
        self.p90.fit(rows[FEATURES], rows["units"])
        self.trained_until = rows["week"].max()
        return self

    def predict(self, rows: pd.DataFrame) -> pd.DataFrame:
        units = self.mean.predict(rows[FEATURES])
        # the two models are trained separately, so P90 can end up below the mean
        p90 = np.maximum(self.p90.predict(rows[FEATURES]), units)
        return pd.DataFrame({"units": units, "units_p90": p90}, index=rows.index)
