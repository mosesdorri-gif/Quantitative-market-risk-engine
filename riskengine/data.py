from pathlib import Path

import pandas as pd

from riskengine.config import DATA_PATH, END_DATE, START_DATE, TICKERS


def download_prices(tickers=TICKERS, start=START_DATE, end=END_DATE):
    import yfinance as yf

    raw = yf.download(
        list(tickers),
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
    )["Close"]
    prices = raw[list(tickers)].dropna(how="any")
    prices.index = pd.to_datetime(prices.index)
    prices.index.name = "Date"
    prices.columns.name = None
    return prices


def save_prices(prices, path=DATA_PATH):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(path, float_format="%.6f")


def read_prices(path=DATA_PATH):
    prices = pd.read_csv(path, index_col=0, parse_dates=True)
    prices.index.name = "Date"
    return prices


def load_prices(path=DATA_PATH, refresh=False, tickers=TICKERS, start=START_DATE, end=END_DATE):
    path = Path(path)
    if path.exists() and not refresh:
        return read_prices(path)[list(tickers)]
    prices = download_prices(tickers, start, end)
    save_prices(prices, path)
    return prices
