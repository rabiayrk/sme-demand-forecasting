import os

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from sme_forecast import api, config
from sme_forecast.features import build
from sme_forecast.models import DemandModel


@pytest.fixture
def client(tmp_path, monkeypatch, weekly):
    monkeypatch.setattr(config, "WEEKLY", tmp_path / "weekly.parquet")
    monkeypatch.setattr(config, "MODEL", tmp_path / "model.joblib")
    monkeypatch.setattr(api, "store", api.Store())

    rows = build(weekly)
    weekly.to_parquet(config.WEEKLY)
    joblib.dump(DemandModel().fit(rows[rows["units"].notna()]), config.MODEL)
    return TestClient(api.app)


def test_forecast(client, weekly):
    response = client.get("/forecast", params={"country": "France", "stock_code": "10001"})
    assert response.status_code == 200

    body = response.json()
    last_week = weekly["week"].max()
    expected = [f"{last_week + pd.Timedelta(f'{7 * n}D'):%Y-%m-%d}" for n in range(1, 5)]
    assert body["last_known_week"] == f"{last_week:%Y-%m-%d}"
    assert [w["week"] for w in body["forecast"]] == expected
    assert all(w["units_p90"] >= w["units"] >= 0 for w in body["forecast"])


def test_weeks_limits_the_answer(client):
    params = {"country": "France", "stock_code": "10001", "weeks": 2}
    assert len(client.get("/forecast", params=params).json()["forecast"]) == 2


@pytest.mark.parametrize("weeks", [0, 5])
def test_weeks_out_of_range(client, weeks):
    params = {"country": "France", "stock_code": "10001", "weeks": weeks}
    assert client.get("/forecast", params=params).status_code == 422


@pytest.mark.parametrize(
    ("stock_code", "message"), [("99999", "No sales found"), ("20002", "too rarely")]
)
def test_products_we_cannot_forecast(client, stock_code, message):
    response = client.get("/forecast", params={"country": "France", "stock_code": stock_code})
    assert response.status_code == 404
    assert message in response.json()["detail"]


def test_no_model_yet(client):
    config.MODEL.unlink()
    assert client.get("/health").status_code == 503


def test_new_model_is_picked_up_without_a_restart(client):
    before = client.get("/health").json()["trained_until"]
    model = joblib.load(config.MODEL)
    model.trained_until += pd.Timedelta("7D")
    joblib.dump(model, config.MODEL)
    os.utime(config.MODEL, ns=(1, 1))
    assert client.get("/health").json()["trained_until"] > before
