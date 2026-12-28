import json
from collections.abc import Iterator

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from sme_forecast import config
from sme_forecast.features import FEATURES
from sme_forecast.files import replacing
from sme_forecast.models import PARAMS, DemandModel, moving_average, seasonal_naive

MIN_TRAIN_WEEKS = 26


def folds(rows: pd.DataFrame) -> Iterator[tuple[pd.Timestamp, pd.DataFrame, pd.DataFrame]]:
    """Walk forward through time: train up to a cutoff, test on the next HORIZON weeks."""
    first, last = rows["origin"].min(), rows["origin"].max()
    for i in range(config.N_FOLDS, 0, -1):
        cutoff = last - pd.Timedelta(f"{7 * config.HORIZON * i}D")
        if cutoff < first + pd.Timedelta(f"{7 * MIN_TRAIN_WEEKS}D"):
            continue
        # filter on the target week, not the origin: a row's target must be known at the cutoff
        yield cutoff, rows[rows["week"] <= cutoff], rows[rows["origin"] == cutoff]


def score(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    error = np.abs(actual - predicted)
    sold = actual > 0
    return {
        "wape": error.sum() / actual.sum(),
        "mape": (error[sold] / actual[sold]).mean(),  # not defined for weeks without sales
        "bias": predicted.sum() / actual.sum() - 1,
    }


def evaluate(rows: pd.DataFrame) -> pd.DataFrame:
    results = []
    for cutoff, train, test in folds(rows):
        actual = test["units"].to_numpy()
        demand = DemandModel().fit(train).predict(test)
        median = LGBMRegressor(objective="l1", **PARAMS).fit(train[FEATURES], train["units"])

        predictions = {
            "seasonal_naive": seasonal_naive(test),
            "moving_average": moving_average(test),
            "lightgbm_median": median.predict(test[FEATURES]),
            "lightgbm": demand["units"].to_numpy(),
        }
        for name, predicted in predictions.items():
            results.append({"model": name, "cutoff": cutoff, **score(actual, predicted)})
        results[-1]["p90_coverage"] = (actual <= demand["units_p90"]).mean()

    if not results:
        raise ValueError("not enough history to evaluate a model")
    return pd.DataFrame(results)


def main() -> None:
    results = evaluate(pd.read_parquet(config.FEATURES))
    summary = results.drop(columns="cutoff").groupby("model", sort=False).mean()

    by_fold = results.assign(cutoff=results["cutoff"].dt.strftime("%Y-%m-%d"))
    metrics = {
        "average": json.loads(summary.to_json(orient="index")),
        "folds": json.loads(by_fold.to_json(orient="records")),
    }
    with replacing(config.METRICS) as tmp:
        tmp.write_text(json.dumps(metrics, indent=2))

    print(by_fold.pivot(index="cutoff", columns="model", values="wape").round(3).to_string())
    print()
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
