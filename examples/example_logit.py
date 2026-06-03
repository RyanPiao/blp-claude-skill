#!/usr/bin/env python
"""Plain logit and nested logit on the Nevo cereal data.

These are the simplest demand models — good baselines and sanity checks before
moving to random coefficients. Run:

    python examples/example_logit.py

Plain logit imposes IIA (unrealistic substitution); nested logit relaxes it within
nests. For realistic substitution, use random coefficients (example_rc_logit.py).
"""
import pyblp
import pandas as pd

pyblp.options.verbose = False


def plain_logit(products: pd.DataFrame) -> None:
    print("=" * 64)
    print("PLAIN LOGIT")
    print("=" * 64)
    # One linear formulation (X1) for price, with brand fixed effects absorbed.
    # Prices are endogenous; the demand_instruments* columns identify the coefficient.
    formulation = pyblp.Formulation("prices", absorb="C(product_ids)")
    problem = pyblp.Problem(formulation, products)
    results = problem.solve()
    print(results)
    print(f"\nprice coefficient: {results.beta[0, 0]:.4f} "
          f"(se {results.beta_se[0, 0]:.4f})   [expected ~ -30.0]")

    # Quick elasticity read: logit forces all products to share the same own-price
    # elasticity pattern (that's the IIA limitation we relax below).
    own = results.extract_diagonal_means(results.compute_elasticities())
    print(f"mean own-price elasticity: {own.mean():.4f}")


def nested_logit(products: pd.DataFrame) -> None:
    print("\n" + "=" * 64)
    print("NESTED LOGIT")
    print("=" * 64)
    # Define nests. Here: 'mushy' cereals vs the rest (two nests). In real work the
    # nesting structure should come from your theory of which products compete closely.
    products = products.copy()
    products["nesting_ids"] = products["mushy"]

    formulation = pyblp.Formulation("prices", absorb="C(product_ids)")
    problem = pyblp.Problem(formulation, products)
    # rho is the within-nest correlation (0 = plain logit, ->1 = strong within-nest substitution).
    results = problem.solve(rho=0.7)
    print(results)
    print(f"\nprice coefficient: {results.beta[0, 0]:.4f} (se {results.beta_se[0, 0]:.4f})")
    print(f"rho (within-nest correlation): {results.rho[0, 0]:.4f} (se {results.rho_se[0, 0]:.4f})")


def main() -> None:
    products = pd.read_csv(pyblp.data.NEVO_PRODUCTS_LOCATION)
    plain_logit(products)
    nested_logit(products)
    print("\nNext: examples/example_rc_logit.py for random coefficients.")


if __name__ == "__main__":
    main()
