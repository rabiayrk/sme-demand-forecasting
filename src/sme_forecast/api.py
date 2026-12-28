from datetime import date
from typing import Annotated

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query
from pydantic import BaseModel

from sme_forecast import config
from sme_forecast.features import build
from sme_forecast.models import DemandModel
from sme_forecast.predict import forecast

app = FastAPI(title="SME demand forecast")


class Week(BaseModel):
    week: date
    units: float
    units_p90: float


class Forecast(BaseModel):
    country: str
    stock_code: str
    last_known_week: date
    forecast: list[Week]


class Store:
    """Keeps the model and sales in memory, and reloads them after a new pipeline run."""

    def __init__(self):
        self.version = None
        self.data = None

    def load(self) -> tuple[DemandModel, pd.DataFrame]:
        version = (config.MODEL.stat().st_mtime_ns, config.WEEKLY.stat().st_mtime_ns)
        if version != self.version:
            weekly = pd.read_parquet(config.WEEKLY).set_index(config.SERIES).sort_index()
            self.data = joblib.load(config.MODEL), weekly
            self.version = version
        return self.data


store = Store()


def current_data() -> tuple[DemandModel, pd.DataFrame]:
    try:
        return store.load()
    except FileNotFoundError:
        raise HTTPException(503, "No model yet, run the pipeline first") from None


@app.get("/health")
def health(data: Annotated[tuple, Depends(current_data)]) -> dict[str, str]:
    model, _ = data
    return {"status": "ok", "trained_until": f"{model.trained_until:%Y-%m-%d}"}


@app.get("/forecast")
def get_forecast(
    data: Annotated[tuple, Depends(current_data)],
    country: str,
    stock_code: str,
    weeks: Annotated[int, Query(ge=1, le=config.HORIZON)] = config.HORIZON,
) -> Forecast:
    model, weekly = data
    key = (country, stock_code.strip().upper())
    if key not in weekly.index:
        raise HTTPException(404, f"No sales found for {key[1]} in {country}")

    series = weekly.loc[[key]].reset_index()
    last_week = series["week"].max()
    rows = build(series)
    rows = rows[rows["origin"] == last_week]
    if rows.empty:
        raise HTTPException(404, f"{key[1]} sold too rarely in {country} lately to forecast")

    result = forecast(model, rows).head(weeks)
    return Forecast(
        country=key[0],
        stock_code=key[1],
        last_known_week=last_week.date(),
        forecast=[Week(**row) for row in result.drop(columns=config.SERIES).to_dict("records")],
    )
