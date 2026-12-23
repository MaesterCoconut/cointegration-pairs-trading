from statsmodels.tsa.stattools import coint
from yfinance import download
import numpy as np

import cointegration as co
import data as d

prices = d.download_prices()

log_prices = np.log(prices)

log_returns = log_prices.diff().dropna()

pair_data = log_prices.loc["2016-01-01":"2021-12-31", ["AAPL", "MSFT"]].dropna()

y = pair_data["AAPL"].to_numpy()
x = pair_data["MSFT"].to_numpy()

alpha, beta, residuals = co.estimate_cointegrating_relationship(y, x)

custom_result = co.test_cointegration(y, x)

stat, p_value, critical_values = coint(y, x, trend="c", autolag="aic")

print("Custom implementation:")
print(custom_result)

print("\nStatsmodels:")
print("Statistic:", stat)
print("P-value:", p_value)
print("Critical values:", critical_values)