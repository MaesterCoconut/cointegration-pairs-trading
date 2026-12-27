import numpy as np
import pandas as pd
from itertools import combinations
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.adfvalues import mackinnonp, mackinnoncrit

def estimate_cointegrating_relationship(y, x):
    beta = np.cov(x, y, ddof=1)[0, 1] / np.var(x, ddof=1)
    alpha = np.mean(y) - beta * np.mean(x)

    residuals = y - alpha - beta * x

    return alpha, beta, residuals

def engle_granger_residual_test(residuals):

    residuals = np.asarray(residuals, dtype=float)

    if not np.all(np.isfinite(residuals)):
        raise ValueError("Residuals contain NaN or infinite values.")

    if len(residuals) < 20:
        raise ValueError("Insufficient observations for the test.")

    #ADF regression without a constant or trend - should be centered around 0.
    adf_result = adfuller(residuals, maxlag=None, regression="n", autolag="AIC", result_object=False)

    test_statistic = adf_result[0]
    selected_lags = adf_result[2]
    nobs = adf_result[3]

    #Engle-Granger critical values for two I(1) series.
    p_value = mackinnonp(test_statistic, regression="c", N=2)

    critical_values = mackinnoncrit(N=2, regression="c", nobs=len(residuals) - 1)

    output = {"test_statistic": test_statistic, "p_value": p_value,
            "critical_values": {
            "1%": critical_values[0],
            "5%": critical_values[1],
            "10%": critical_values[2]
        },
        "selected_lags": selected_lags, "nobs": nobs}

    return output

def cointegration_res(y, x):
    alpha, beta, residuals = estimate_cointegrating_relationship(y, x)

    test_result = engle_granger_residual_test(residuals)

    output = {"alpha": alpha, "beta": beta, "test_statistic": test_result["test_statistic"],
              "p_value": test_result["p_value"], "critical_values": test_result["critical_values"],
              "selected_lags": test_result["selected_lags"], "nobs": test_result["nobs"]}

    return output

def test_all_pairs(log_prices, tickers=None):
    if tickers is None:
        tickers = log_prices.columns
    pairs = combinations(tickers, 2)

    index = pd.MultiIndex.from_tuples(pairs, names=["ticker1", "ticker2"])
    columns = ["alpha", "beta", "test_statistic", "p_value"]
    results = pd.DataFrame(index=index, columns=columns, dtype=float)

    for ticker_y, ticker_x in results.index:

        y = log_prices[ticker_y]
        x = log_prices[ticker_x]

        result = cointegration_res(y, x)
        results.loc[(ticker_y, ticker_x), "p_value"] = result["p_value"]
        results.loc[(ticker_y, ticker_x), "alpha"] = result["alpha"]
        results.loc[(ticker_y, ticker_x), "beta"] = result["beta"]
        results.loc[(ticker_y, ticker_x), "test_statistic"] = result["test_statistic"]

    return results.sort_values(by="p_value")