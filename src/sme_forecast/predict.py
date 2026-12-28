import joblib
import pandas as pd

from sme_forecast import config
from sme_forecast.files import replacing
from sme_forecast.models import DemandModel


def forecast(model: DemandModel, rows: pd.DataFrame) -> pd.DataFrame:
    latest = rows[rows["origin"] == rows["origin"].max()]
    result = latest[[*config.SERIES, "week"]].join(model.predict(latest).round(1))
    return result.sort_values([*config.SERIES, "week"], ignore_index=True)


def main() -> None:
    result = forecast(joblib.load(config.MODEL), pd.read_parquet(config.FEATURES))
    with replacing(config.FORECASTS) as tmp:
        result.to_csv(tmp, index=False)
    print(f"{result.groupby(config.SERIES).ngroups:,} products, first weeks:")
    print(result.groupby("week")[["units", "units_p90"]].sum().round().to_string())


if __name__ == "__main__":
    main()
