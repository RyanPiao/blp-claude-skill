#!/usr/bin/env python
"""Random coefficients logit (the "BLP model") on the Nevo cereal data.

This is the canonical demand estimation: heterogeneous consumer tastes (random
coefficients) plus demographic interactions, giving realistic substitution patterns.
Run:

    python examples/example_rc_logit.py

Verified output (pyblp 1.2.0): mean price coefficient ~ -62.7, mean own-price
elasticity ~ -3.6. Reproduces the pyblp Nevo tutorial.
"""
import pyblp
import numpy as np
import pandas as pd

pyblp.options.verbose = True   # show solver progress; set False to quiet it


def main() -> None:
    products = pd.read_csv(pyblp.data.NEVO_PRODUCTS_LOCATION)
    agents = pd.read_csv(pyblp.data.NEVO_AGENTS_LOCATION)

    # X1: mean price coefficient, with brand fixed effects absorbed.
    # X2: four random coefficients (intercept + prices + sugar + mushy) -> matches the
    #     four node columns (nodes0..3) in the agent file.
    product_formulations = (
        pyblp.Formulation("0 + prices", absorb="C(product_ids)"),
        pyblp.Formulation("1 + prices + sugar + mushy"),
    )
    # Demographics that shift tastes: income, income^2, age, and having a child.
    agent_formulation = pyblp.Formulation("0 + income + income_squared + age + child")

    problem = pyblp.Problem(product_formulations, products, agent_formulation, agents)
    print(problem)

    # Starting values from the Nevo tutorial.
    initial_sigma = np.diag([0.3302, 2.4526, 0.0163, 0.2441])
    initial_pi = np.array([
        [5.4819,  0,       0.2037,  0],
        [15.8935, -1.2000, 0,       2.6342],
        [-0.2506, 0,       0.0511,  0],
        [1.2650,  0,       -0.8091, 0],
    ])

    results = problem.solve(
        initial_sigma,
        initial_pi,
        optimization=pyblp.Optimization("bfgs", {"gtol": 1e-4}),
        method="1s",   # one-step GMM, matching Nevo's published results
    )
    print("\n" + "=" * 64)
    print("ESTIMATES")
    print("=" * 64)
    print(results)
    print(f"\nconverged: {results.converged}")
    print(f"mean price coefficient (beta): {results.beta[0, 0]:.4f} "
          f"(se {results.beta_se[0, 0]:.4f})")

    # ---- Post-estimation: this is where the economics lives ----
    print("\n" + "=" * 64)
    print("POST-ESTIMATION")
    print("=" * 64)
    elasticities = results.compute_elasticities()
    own = results.extract_diagonal_means(elasticities)
    print(f"mean own-price elasticity: {own.mean():.4f}   [expected ~ -3.6]")

    # Diversion ratios: the diagonal of pyblp's matrix is diversion to the outside good
    # (the share of demand lost by a product that leaves the category entirely).
    diversion = results.compute_diversion_ratios()
    print(f"mean diversion to the outside good: "
          f"{results.extract_diagonal_means(diversion).mean():.4f}")

    print("\nNext: examples/example_blp_supply.py for demand + supply and a merger.")


if __name__ == "__main__":
    main()
