import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def weekly():
    """Two products over 70 weeks: one sells every week, the other stops after week 40."""
    weeks = pd.date_range("2010-01-04", periods=70, freq="7D")
    steady = pd.DataFrame({"stock_code": "10001", "week": weeks, "units": np.arange(1, 71)})
    stopped = pd.DataFrame({"stock_code": "20002", "week": weeks, "units": [5] * 40 + [0] * 30})
    return pd.concat([steady, stopped], ignore_index=True).assign(country="France")
