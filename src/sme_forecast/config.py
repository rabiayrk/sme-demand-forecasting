import os
from pathlib import Path

ROOT = Path(os.environ.get("SME_HOME", Path(__file__).resolve().parents[2]))

RAW_ZIP = ROOT / "data" / "online_retail_ii.zip"
WEEKLY = ROOT / "data" / "weekly.parquet"
FEATURES = ROOT / "data" / "features.parquet"

MODEL = ROOT / "artifacts" / "model.joblib"
METRICS = ROOT / "artifacts" / "metrics.json"
FORECASTS = ROOT / "artifacts" / "forecasts.csv"

DATA_URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
DATA_SHA256 = "572e36277c2390fbfde10664750731e0a86f55e33470d91919085f0408e67bfb"

# Set this to a date (2011-06-05) to run the pipeline as if it was that day.
AS_OF = os.environ.get("SME_AS_OF") or None

SERIES = ["country", "stock_code"]

HORIZON = 4  # weeks ahead
N_FOLDS = 6

# only forecast products sold in at least 6 of the last 12 weeks
ACTIVE_WINDOW = 12
MIN_ACTIVE_WEEKS = 6
