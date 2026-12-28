import json

import joblib
import pandas as pd

from sme_forecast import config
from sme_forecast.files import replacing
from sme_forecast.models import DemandModel


def check_quality(average: dict) -> None:
    """Refuse to release a model that a simple moving average can beat."""
    model, baseline = average["lightgbm"]["wape"], average["moving_average"]["wape"]
    if model >= baseline:
        raise RuntimeError(
            f"WAPE is {model:.3f} and the moving average gets {baseline:.3f}, keeping the old model"
        )


def main() -> None:
    check_quality(json.loads(config.METRICS.read_text())["average"])

    rows = pd.read_parquet(config.FEATURES)
    model = DemandModel().fit(rows[rows["units"].notna()])
    with replacing(config.MODEL) as tmp:
        joblib.dump(model, tmp)
    print(f"trained on sales until the week of {model.trained_until:%Y-%m-%d}")


if __name__ == "__main__":
    main()
