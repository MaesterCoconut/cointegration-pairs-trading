from statsmodels.tsa.stattools import coint
from cointegration import *
from data import *

prices = download_prices()

log_prices = np.log(prices)

log_returns = log_prices.diff().dropna()

def AAPL_MSFT_test(log_returns):
    pair_data = log_prices.loc["2016-01-01":"2021-12-31", ["AAPL", "MSFT"]].dropna()

    y = pair_data["AAPL"].to_numpy()
    x = pair_data["MSFT"].to_numpy()

    alpha, beta, residuals = estimate_cointegrating_relationship(y, x)

    custom_result = cointegration_res(y, x)

    stat, p_value, critical_values = coint(y, x, trend="c", autolag="aic")

    print("Custom implementation:")
    print("Statistic:", custom_result["test_statistic"])
    print("P-value:", custom_result["p_value"])
    print("Critical values:", custom_result["critical_values"])

    print("\nStatsmodels:")
    print("Statistic:", stat)
    print("P-value:", p_value)
    print("Critical values:", critical_values)

def test_all_pairs_on_real_data():
    prices = download_prices()
    log_prices = np.log(prices)
    log_returns = log_prices.diff().dropna()

    # Use formation period only
    log_returns = log_returns.loc["2016-01-01":"2021-12-31"]

    results = test_all_pairs(log_prices)

    # Check number of unique pairs
    assert len(results) == 780

    # Check index structure
    assert isinstance(results.index, pd.MultiIndex)
    assert results.index.names == ["ticker1", "ticker2"]

    # Check that all pairs are unique
    assert results.index.is_unique

    # Check expected output columns
    expected_columns = {"alpha", "beta", "test_statistic", "p_value"}
    assert expected_columns.issubset(results.columns)

    # Check that numerical results are valid
    numeric_columns = list(expected_columns)
    assert np.isfinite(results[numeric_columns].to_numpy()).all()

    # Check p-values are within valid range
    assert results["p_value"].between(0, 1).all()

    # Check that results are sorted by p-value
    assert results["p_value"].is_monotonic_increasing

    # Check that no stock is paired with itself
    assert all(ticker1 != ticker2 for ticker1, ticker2 in results.index)

    print("All tests passed!")

    pd.set_option("display.max_rows", None)
    print(results)

test_all_pairs_on_real_data()