# Bundled demo datasets

`pyblp` ships two classic datasets — no downloads needed. Load them by path with
pandas. Column lists below are exact (verified on pyblp 1.2.0).

```python
import pyblp, pandas as pd
nevo_products = pd.read_csv(pyblp.data.NEVO_PRODUCTS_LOCATION)
nevo_agents   = pd.read_csv(pyblp.data.NEVO_AGENTS_LOCATION)
blp_products  = pd.read_csv(pyblp.data.BLP_PRODUCTS_LOCATION)
blp_agents    = pd.read_csv(pyblp.data.BLP_AGENTS_LOCATION)
```

---

## Nevo fake cereal data

Simulated ready-to-eat cereal data from Nevo (2000), "A Practitioner's Guide to
Estimation of Random-Coefficients Logit Models of Demand." The canonical teaching
example for **random coefficients with demographics**.

- **products**: 2256 rows, **94 markets** (city × quarter), 25 brands per market.
- **agents**: 1880 rows = 20 simulated consumers per market.

`NEVO_PRODUCTS_LOCATION` columns:
```
market_ids, city_ids, quarter, product_ids, firm_ids, brand_ids,
shares, prices, sugar, mushy,
demand_instruments0 … demand_instruments19
```
- Demand characteristics: `prices`, `sugar` (sugar content), `mushy` (gets soggy in milk).
- 20 pre-built excluded instruments (`demand_instruments0…19`).

`NEVO_AGENTS_LOCATION` columns:
```
market_ids, city_ids, quarter, weights, nodes0 … nodes3,
income, income_squared, age, child
```
- 4 integration nodes ⇒ up to 4 random coefficients.
- 4 demographics: `income`, `income_squared`, `age`, `child` (has a child: 0/1).

**Illustrates:** how heterogeneous tastes for sugar/price (and how those tastes vary
with income, age, and having children) shape realistic substitution. See
`examples/example_logit.py` (logit/nested) and `examples/example_rc_logit.py` (RC).

---

## BLP automobile data

The Berry, Levinsohn & Pakes (1995) US automobile data, as extracted by Andrews,
Gentzkow & Shapiro (2017). The canonical example for **demand + supply** and
**merger simulation**.

- **products**: 2217 rows, **20 markets** (years 1971–1990).
- **agents**: 4000 rows = 200 simulated consumers per market.

`BLP_PRODUCTS_LOCATION` columns:
```
market_ids, clustering_ids, car_ids, firm_ids, region,
shares, prices, hpwt, air, mpd, mpg, space, trend,
demand_instruments0 … demand_instruments7,
supply_instruments0 … supply_instruments11
```
- Characteristics: `hpwt` (horsepower/weight), `air` (A/C standard), `mpd` (miles per
  dollar), `mpg` (miles per gallon), `space`, `trend`.
- `firm_ids` enables ownership/markups/mergers; `clustering_ids` enables clustered SEs.
- 8 demand instruments + 12 supply instruments, pre-built.

`BLP_AGENTS_LOCATION` columns:
```
market_ids, weights, nodes0 … nodes4, income
```
- 5 integration nodes; `income` drives the price/income effect (`I(1/income)`).

**Illustrates:** oligopoly pricing, recovering marginal costs and markups, and
simulating the price/welfare effects of a merger. See `examples/example_blp_supply.py`.

---

## Which dataset for which question?

| If the user wants… | Use | Example |
|---|---|---|
| A teaching example of logit vs nested logit | Nevo | `example_logit.py` |
| "Estimate a BLP / random-coefficients demand model" | Nevo | `example_rc_logit.py` |
| Markups, marginal costs, market power | BLP autos | `example_blp_supply.py` |
| Merger / counterfactual simulation | BLP autos | `example_blp_supply.py` |

Both are templates: once a workflow runs on the demo data, swapping in the user's own
CSV (with the right column names — see `data-requirements.md`) is usually a small edit.

## Official tutorials (deeper dives)

The pyblp docs include notebook tutorials worth pointing users to:
logit/nested logit, random coefficients (Nevo), supply side (BLP autos), micro moments
(Petrin 2002), post-estimation, and problem simulation —
https://pyblp.readthedocs.io/en/stable/tutorial.html
