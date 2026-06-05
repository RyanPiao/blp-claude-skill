#!/usr/bin/env python
"""Learn demo 1 — why random coefficients? The IIA problem, made visible.

Plain logit forces substitution to follow market share (the classic "red bus / blue
bus" problem): when a product's price rises, its lost demand flows to every other
product *in proportion to that product's market share* — no matter how different those
products are. Random coefficients fix this: demand flows to genuinely *similar*
products.

This script estimates both models on the Nevo cereal data and shows, for the
best-selling cereal, where its customers go under each model. Watch the `sugar` column:
plain logit sends them to whatever cereals are popular; random coefficients send them
to cereals with *similar sugar content*. That contrast is the whole reason BLP exists.

Run:  python examples/learn/demo_iia_vs_rc.py
"""
import pyblp
import numpy as np
import pandas as pd

pyblp.options.verbose = False


def main() -> None:
    products = pd.read_csv(pyblp.data.NEVO_PRODUCTS_LOCATION)
    agents = pd.read_csv(pyblp.data.NEVO_AGENTS_LOCATION)

    print("Estimating plain logit ...")
    logit = pyblp.Problem(
        pyblp.Formulation("prices", absorb="C(product_ids)"), products
    ).solve()

    print("Estimating random coefficients (a few seconds) ...")
    product_formulations = (
        pyblp.Formulation("0 + prices", absorb="C(product_ids)"),
        pyblp.Formulation("1 + prices + sugar + mushy"),
    )
    agent_formulation = pyblp.Formulation("0 + income + income_squared + age + child")
    rc = pyblp.Problem(product_formulations, products, agent_formulation, agents).solve(
        np.diag([0.3302, 2.4526, 0.0163, 0.2441]),
        np.array([
            [5.4819, 0, 0.2037, 0],
            [15.8935, -1.2, 0, 2.6342],
            [-0.2506, 0, 0.0511, 0],
            [1.2650, 0, -0.8091, 0],
        ]),
        optimization=pyblp.Optimization("bfgs", {"gtol": 1e-4}),
        method="1s",
    )

    # Focus on one market and its best-selling cereal.
    market = products["market_ids"].iloc[0]
    sub = products[products["market_ids"] == market].reset_index(drop=True)
    j = int(sub["shares"].idxmax())
    focal_sugar = int(sub["sugar"][j])
    print(f"\nMarket {market}: focal cereal = brand {int(sub['brand_ids'][j])} "
          f"(sugar={focal_sugar}, market share={sub['shares'][j]:.1%})")

    # Diversion ratios: row j shows where product j's demand goes if its price rises.
    # The diagonal (j, j) is diversion to the outside good, so we skip it.
    div_logit = logit.compute_diversion_ratios(market_id=market)
    div_rc = rc.compute_diversion_ratios(market_id=market)

    def top_substitutes(div_matrix, k=5):
        row = div_matrix[j].astype(float).copy()
        row[j] = np.nan
        order = [o for o in np.argsort(-np.nan_to_num(row, nan=-1)) if o != j][:k]
        return order, row

    def show(title, div_matrix):
        order, row = top_substitutes(div_matrix)
        print(f"\n{title}")
        print(f"  {'brand':>6}{'sugar':>7}{'share':>8}{'diversion':>11}")
        for o in order:
            print(f"  {int(sub['brand_ids'][o]):>6}{int(sub['sugar'][o]):>7}"
                  f"{sub['shares'][o]:>7.1%}{row[o]:>11.1%}")
        avg_sugar = np.mean([sub["sugar"][o] for o in order])
        print(f"  -> average sugar of these substitutes: {avg_sugar:.1f}")
        return avg_sugar

    print("\nWhere do this cereal's customers go if its price rises? (top 5 substitutes)")
    s_logit = show("PLAIN LOGIT  — substitutes are just the popular cereals (any sugar):", div_logit)
    s_rc = show("RANDOM COEFFICIENTS — substitutes have SIMILAR sugar to the focal cereal:", div_rc)

    print(f"\nThe focal cereal has sugar = {focal_sugar}.")
    print(f"  Plain logit's substitutes average sugar {s_logit:.1f} (it ignores similarity — "
          f"it just follows market share).")
    print(f"  Random coefficients' substitutes average sugar {s_rc:.1f} (much closer to "
          f"{focal_sugar} — realistic, similarity-based substitution).")
    print("\nThat difference is why BLP uses random coefficients instead of plain logit.")


if __name__ == "__main__":
    main()
