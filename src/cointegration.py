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

def all_pairs(log_prices, tickers=None):
    if tickers is None:
        tickers = log_prices.columns
    pairs = combinations(tickers, 2)

    index = pd.MultiIndex.from_tuples(pairs, names=["ticker1", "ticker2"])
    columns = ["alpha", "beta", "test_statistic", "p_value"]
    results = pd.DataFrame(index=index, columns=columns, dtype=float)
    results["dependent"] = ""

    for ticker_y, ticker_x in results.index:

        y = log_prices[ticker_y]
        x = log_prices[ticker_x]

        result_1 = cointegration_res(y, x)
        result_2 = cointegration_res(x, y)
        if result_1["p_value"] <= result_2["p_value"]:
            best, dependent = result_1, ticker_y
        else:
            best, dependent = result_2, ticker_x

        # Bonferroni correction for trying two directions
        p_pair = min(1.0, 2 * best["p_value"])

        pair = (ticker_y, ticker_x)
        results.loc[pair, "alpha"] = best["alpha"]
        results.loc[pair, "beta"] = best["beta"]
        results.loc[pair, "test_statistic"] = best["test_statistic"]
        results.loc[pair, "p_value"] = p_pair
        results.loc[pair, "dependent"] = dependent

    results = results.sort_values(by="p_value")

    return results

def add_bh_adjustment(results):
    results = results.copy()

    p_values = results["p_value"].to_numpy(dtype=float)
    m = len(p_values)
    k = np.arange(1, m + 1)

    order = np.argsort(p_values)

    raw = m * p_values[order] / k
    monotone = np.minimum.accumulate(raw[::-1])[::-1]

    adjusted = np.empty(m)
    adjusted[order] = np.minimum(monotone, 1.0)

    results["p_adjusted"] = adjusted
    return results