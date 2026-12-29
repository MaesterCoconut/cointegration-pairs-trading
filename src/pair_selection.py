import numpy as np
import pandas as pd
from itertools import combinations
from cointegration import cointegration_res, frozen_spread_test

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

def select_candidates(results, cutoff=0.05):
    keep = (results["p_value"] < cutoff) & (results["beta"] > 0)
    return results.loc[keep, ["alpha", "beta", "dependent"]]

def confirm_candidates(candidates, log_prices):
    rows = []
    for (ticker1, ticker2), row in candidates.iterrows():
        dependent = row["dependent"]
        other = ticker2 if dependent == ticker1 else ticker1

        pair_prices = log_prices[[dependent, other]].dropna()
        rows.append(frozen_spread_test(pair_prices[dependent], pair_prices[other],
                                       row["alpha"], row["beta"]))

    out = pd.DataFrame(rows, index=candidates.index)
    return add_bh_adjustment(out).sort_values("p_value")