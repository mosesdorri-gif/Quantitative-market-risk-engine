from pathlib import Path

import pandas as pd

TICKERS = ["SPY", "QQQ", "TLT", "GLD", "XLE"]

DEFAULT_WEIGHTS = pd.Series(
    {"SPY": 0.30, "QQQ": 0.20, "TLT": 0.20, "GLD": 0.15, "XLE": 0.15},
    name="weight",
)

START_DATE = "2015-01-01"
END_DATE = "2026-01-01"

PORTFOLIO_VALUE = 100_000.0

ROLLING_WINDOW = 250

CONFIDENCE_LEVELS = (0.95, 0.975, 0.99)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "prices.csv"
