
import yfinance as yf
import pandas as pd
from pathlib import Path

stocks = {
    "Tech": ["AAPL", "MSFT", "NVDA", "AVGO", "ORCL"],
    "Financial": ["JPM", "BAC", "GS", "MS", "C"],
    "Healthcare": ["JNJ", "PFE", "MRK", "ABBV", "UNH"],
    "Consumer Staples": ["WMT", "COST", "PG", "KO", "PEP"],
    "Consumer Discretionary": ["AMZN", "HD", "MCD", "NKE", "SBUX"],
    "Industrials": ["CAT", "GE", "HON", "UPS", "RTX"],
    "Energy": ["XOM", "CVX", "COP", "SLB", "EOG"],
    "Communication Services": ["GOOGL", "META", "NFLX", "DIS", "T"],
}

tickers = [
    ticker
    for sector in stocks.values()
    for ticker in sector
]

def download_prices():
    prices = yf.download(
        tickers,
        start="2016-01-01",
        end="2026-01-01",
        auto_adjust=True,
        progress=False,
        group_by="column"
    )

    prices = prices["Close"].sort_index()

    project_root = Path(__file__).resolve().parent.parent

    data_dir = project_root / "data"
    data_dir.mkdir(exist_ok=True)
    prices.to_csv(data_dir / "adjusted_prices.csv")

    return prices


if __name__ == "__main__":
    prices = download_prices()

    print("\nDataset dimensions:", prices.shape)
    print("\nDataset example:")
    print(prices.head())

    print("\nMissing values:")
    print(prices.isna().sum())
