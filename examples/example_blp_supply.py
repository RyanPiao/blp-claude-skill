#!/usr/bin/env python
"""Demand + supply on the BLP automobile data, then a merger simulation.

This is the full empirical-IO workflow: estimate random-coefficients demand jointly
with a supply (pricing) model, recover marginal costs and markups, then simulate the
price and welfare effects of a merger. Run:

    python examples/example_blp_supply.py

Verified (pyblp 1.2.0): converges in a few seconds; mean own-price elasticity ~ -2.6,
mean markup ~ 0.46. Merging the two largest firms raises prices ~7% and lowers
consumer surplus.
"""
import pyblp
import numpy as np
import pandas as pd

pyblp.options.verbose = True


def main() -> None:
    products = pd.read_csv(pyblp.data.BLP_PRODUCTS_LOCATION)
    agents = pd.read_csv(pyblp.data.BLP_AGENTS_LOCATION)

    # X1 linear chars; X2 random coefficients (incl. prices); X3 cost shifters (supply).
    product_formulations = (
        pyblp.Formulation("1 + hpwt + air + mpd + space"),
        pyblp.Formulation("1 + prices + hpwt + air + mpd + space"),
        pyblp.Formulation("1 + log(hpwt) + air + log(mpg) + log(space) + trend"),
    )
    # Price sensitivity comes from income: alpha_i = alpha / income_i.
    agent_formulation = pyblp.Formulation("0 + I(1 / income)")

    problem = pyblp.Problem(
        product_formulations, products, agent_formulation, agents,
        costs_type="log",   # log-linear marginal costs
    )
    print(problem)

    # Starting values from the BLP tutorial. Note sigma's *prices* entry is 0: price
    # has no random coefficient here — its heterogeneity is the income interaction (pi).
    initial_sigma = np.diag([3.612, 0, 4.628, 1.818, 1.050, 2.056])
    initial_pi = np.c_[[0, -43.501, 0, 0, 0, 0]]

    results = problem.solve(
        initial_sigma,
        initial_pi,
        optimization=pyblp.Optimization("bfgs", {"gtol": 1e-4}),
        costs_bounds=(0.001, None),   # keep implied marginal costs positive
        method="1s",
    )
    print("\n" + "=" * 64)
    print("ESTIMATES (demand betas/sigma/pi + supply gamma)")
    print("=" * 64)
    print(results)
    print(f"\nconverged: {results.converged}")
    # In this BLP setup prices live in X2 (not X1), so the price effect is the income
    # interaction (pi), NOT a linear beta. Read price sensitivity from pi / elasticities.

    # ---- Market power: elasticities, marginal costs, markups ----
    print("\n" + "=" * 64)
    print("MARKET POWER")
    print("=" * 64)
    own = results.extract_diagonal_means(results.compute_elasticities())
    print(f"mean own-price elasticity: {own.mean():.4f}")
    costs = results.compute_costs()
    markups = results.compute_markups(costs=costs)
    print(f"mean marginal cost: {np.nanmean(costs):.4f}")
    print(f"mean markup (Lerner index): {np.nanmean(markups):.4f}")

    # ---- Merger simulation ----
    print("\n" + "=" * 64)
    print("MERGER SIMULATION")
    print("=" * 64)
    firm_a, firm_b = products["firm_ids"].value_counts().index[:2].tolist()
    print(f"merging the two largest firms: {firm_b} -> {firm_a}")
    merger_ids = products["firm_ids"].replace({firm_b: firm_a})

    new_prices = results.compute_prices(firm_ids=merger_ids, costs=costs)
    new_shares = results.compute_shares(new_prices)
    price_change = (new_prices - products[["prices"]].values) / products[["prices"]].values
    print(f"mean price change: {np.nanmean(price_change) * 100:+.2f}%")

    cs_before = results.compute_consumer_surpluses()
    cs_after = results.compute_consumer_surpluses(prices=new_prices)
    print(f"mean consumer surplus: {np.nanmean(cs_before):.4f} -> "
          f"{np.nanmean(cs_after):.4f} (delta {np.nanmean(cs_after - cs_before):+.4f})")
    print("\nNegative delta = consumers worse off after the merger, as expected.")


if __name__ == "__main__":
    main()
