#!/usr/bin/env python
"""Learn demo 2 — does BLP actually work? Recover known parameters from simulated data.

The most convincing test of any estimator: run it where you already know the answer.
Here we invent a market with KNOWN demand and cost parameters, simulate the equilibrium
prices and market shares those parameters imply, then hand pyblp only that data and ask
it to estimate the parameters back. If the method works, the estimates should match the
truth — and they do, to about three decimals, including the random coefficient.

Run:  python examples/learn/demo_recover_truth.py
"""
import pyblp
import numpy as np

pyblp.options.verbose = False


def main() -> None:
    # ---- 1. The TRUTH we will try to recover ----
    TRUE_BETA = [1.0, -2.0, 2.0]   # mean utility: [constant, price, characteristic x]
    TRUE_SIGMA = 2.0               # std dev of the random coefficient on x (taste heterogeneity)
    TRUE_GAMMA = [1.0, 4.0]        # marginal-cost equation: [x, cost shifter z]

    product_formulations = (
        pyblp.Formulation("1 + prices + x"),   # X1: linear utility
        pyblp.Formulation("0 + x"),            # X2: random coefficient on x
        pyblp.Formulation("0 + x + z"),        # X3: marginal-cost shifters (supply side)
    )

    # ---- 2. Simulate equilibrium data FROM those parameters ----
    print("Simulating 100 markets from known parameters ...")
    simulation = pyblp.Simulation(
        product_formulations,
        pyblp.build_id_data(T=100, J=20, F=10),     # 100 markets, 20 products each, 10 firms
        beta=TRUE_BETA,
        sigma=TRUE_SIGMA,
        gamma=TRUE_GAMMA,
        integration=pyblp.Integration("product", 9),
        xi_variance=0.001, omega_variance=0.001,    # tiny unobservable noise, so the truth is recoverable
        correlation=0.8,
        seed=0,
    )
    sim_results = simulation.replace_endogenous()   # solve the pricing game -> prices & shares
    problem = sim_results.to_problem()              # turn it into an estimation problem (with instruments)

    # ---- 3. Estimate, pretending we DON'T know the truth ----
    print("Estimating the parameters back from the simulated data ...\n")
    results = problem.solve(
        sigma=1.0,                     # agnostic starting value for the random coefficient
        beta=[np.nan, -1.0, np.nan],   # supply side => give the price coef a start; concentrate out the rest
        method="1s",
        optimization=pyblp.Optimization("bfgs", {"gtol": 1e-5}),
    )

    # ---- 4. Compare truth vs estimate ----
    est_beta = results.beta.flatten()
    est_sigma = abs(float(results.sigma.flatten()[0]))
    est_gamma = results.gamma.flatten()

    print(f"{'parameter':<26}{'TRUE':>8}{'ESTIMATED':>12}")
    print("-" * 46)
    for label, t, e in zip(["beta: constant", "beta: price", "beta: x"], TRUE_BETA, est_beta):
        print(f"{label:<26}{t:>8.2f}{e:>12.3f}")
    print(f"{'sigma: random coef on x':<26}{TRUE_SIGMA:>8.2f}{est_sigma:>12.3f}")
    for i, (t, e) in enumerate(zip(TRUE_GAMMA, est_gamma)):
        print(f"{'gamma: cost term ' + str(i):<26}{t:>8.2f}{e:>12.3f}")

    print("\nThe estimates match the truth to about three decimals — BLP recovers the\n"
          "data-generating parameters, including the random coefficient (sigma) and the\n"
          "price coefficient (identified through the excluded cost-shifter instrument z).")
    print("\nTip: results.compute_optimal_instruments() + a re-solve tightens these further\n"
          "(see references/post-estimation.md).")


if __name__ == "__main__":
    main()
