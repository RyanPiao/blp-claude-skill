# The pyblp estimation workflow

This is the full pipeline, from plain logit up to demand-and-supply, with complete
code for each model. Every model shares the same shape:
**Formulation(s) → Problem → solve() → ProblemResults**. The differences are which
formulations you supply, whether you need agent data, and which parameters you
estimate.

All code below is verified against `pyblp 1.2.0` using the bundled demo data.

## Table of contents
1. [Background: what BLP estimates](#1-background)
2. [Plain logit](#2-plain-logit)
3. [Nested logit](#3-nested-logit)
4. [Random coefficients logit (the "BLP model")](#4-random-coefficients-logit)
5. [Adding the supply side](#5-adding-the-supply-side)
6. [Two-step GMM, optimization, and integration choices](#6-estimation-knobs)

---

## 1. Background

We observe market **shares** of differentiated products and want the demand
parameters — especially how substitutable products are. Utility of consumer *i*
for product *j* in market *t*:

```
u_ijt = x_jt·β_i − α_i·p_jt + ξ_jt + ε_ijt
```

`ξ_jt` is an unobserved product/market demand shock that is **correlated with
price** → prices are endogenous → we need instruments. With random coefficients
(`β_i`, `α_i` varying over consumers), substitution patterns are realistic rather
than IIA. pyblp estimates the parameters by GMM, using a nested fixed-point
("contraction") to invert shares into mean utilities `δ_jt`.

pyblp splits product characteristics into formulations:
- **X1** — characteristics with only a *mean* coefficient (the linear part, `β`).
- **X2** — characteristics with *random* coefficients (`sigma`) and/or *demographic*
  interactions (`pi`). Prices usually live here.
- **X3** — *supply-side* cost shifters (only when estimating the supply side, `gamma`).

---

## 2. Plain logit

No random coefficients, no agent data. Imposes IIA, so use it only as a baseline.
Price is still endogenous, so we instrument it; absorbing product fixed effects
with `absorb='C(product_ids)'` soaks up time-invariant quality.

```python
import pyblp, pandas as pd
pyblp.options.verbose = True

product_data = pd.read_csv(pyblp.data.NEVO_PRODUCTS_LOCATION)

logit_formulation = pyblp.Formulation('prices', absorb='C(product_ids)')
problem = pyblp.Problem(logit_formulation, product_data)
results = problem.solve()
print(results)            # price coefficient ≈ -30.0 (se ≈ 1.0)
```

A single `Formulation` (just X1) and no agent data ⇒ pyblp recognizes a logit and
solves it directly (no contraction needed). The excluded instruments
(`demand_instruments0…`) already in the data identify the price coefficient.

---

## 3. Nested logit

Relaxes IIA *across* nests: products in the same nest substitute more. You must
define `nesting_ids` (which nest each product is in) and estimate the within-nest
correlation `rho`.

```python
import pyblp, pandas as pd

product_data = pd.read_csv(pyblp.data.NEVO_PRODUCTS_LOCATION)
# Define nests however your theory says; here: "mushy" cereals vs the rest.
product_data['nesting_ids'] = product_data['mushy']

nl_formulation = pyblp.Formulation('prices', absorb='C(product_ids)')
problem = pyblp.Problem(nl_formulation, product_data)
results = problem.solve(rho=0.7)       # initial guess for the nesting parameter
print(results)                         # reports rho with a standard error
```

`rho` between 0 and 1; closer to 1 ⇒ much stronger within-nest substitution. Pass a
scalar to share one `rho` across nests, or estimate nest-specific `rho` values.

---

## 4. Random coefficients logit

The real BLP model. Add a second formulation (X2) for the random coefficients and
supply agent data with integration `nodes` and `weights`. Demographics enter via an
`agent_formulation` and the `pi` matrix.

Using the Nevo cereal data (verified output shown):

```python
import pyblp, numpy as np, pandas as pd
pyblp.options.verbose = True

product_data = pd.read_csv(pyblp.data.NEVO_PRODUCTS_LOCATION)
agent_data   = pd.read_csv(pyblp.data.NEVO_AGENTS_LOCATION)

product_formulations = (
    pyblp.Formulation('0 + prices', absorb='C(product_ids)'),   # X1: mean price coef, brand FE
    pyblp.Formulation('1 + prices + sugar + mushy'),            # X2: 4 random coefficients
)
agent_formulation = pyblp.Formulation('0 + income + income_squared + age + child')

problem = pyblp.Problem(product_formulations, product_data, agent_formulation, agent_data)
# problem.K2 == 4  (matches the 4 node columns nodes0..3 in the agent file)

initial_sigma = np.diag([0.3302, 2.4526, 0.0163, 0.2441])      # std devs of random coefs
initial_pi = np.array([                                         # demographic interactions (K2 x D)
    [ 5.4819,  0,      0.2037,  0     ],
    [15.8935, -1.2000, 0,       2.6342],
    [-0.2506,  0,      0.0511,  0     ],
    [ 1.2650,  0,     -0.8091,  0     ],
])

results = problem.solve(
    initial_sigma,
    initial_pi,
    optimization=pyblp.Optimization('bfgs', {'gtol': 1e-4}),
    method='1s',                          # one-step GMM (matches Nevo's published results)
)
print(results)
# Verified: mean price coefficient (beta) ≈ -62.7, mean own-price elasticity ≈ -3.6
```

Key points:
- **`sigma`** is `K2 × K2` (lower-triangular Cholesky factor of the random-coefficient
  covariance). A diagonal `sigma` means independent random coefficients; a zero on
  the diagonal fixes that coefficient to be non-random.
- **`pi`** is `K2 × D` (rows = X2 characteristics, columns = demographics). Zeros are
  fixed (not estimated); nonzeros are free parameters.
- The number of `nodes` columns in `agent_data` must cover the random coefficients
  you actually estimate. (In the Nevo data there are 4 nodes for 4 random coefs.)

---

## 5. Adding the supply side

Estimating supply jointly recovers marginal costs and improves efficiency. Add a
third formulation (X3, cost shifters), supply instruments, `firm_ids`, and a
`costs_type`. Using the BLP automobile data (verified to converge):

```python
import pyblp, numpy as np, pandas as pd
pyblp.options.verbose = True

product_data = pd.read_csv(pyblp.data.BLP_PRODUCTS_LOCATION)
agent_data   = pd.read_csv(pyblp.data.BLP_AGENTS_LOCATION)

product_formulations = (
    pyblp.Formulation('1 + hpwt + air + mpd + space'),                       # X1
    pyblp.Formulation('1 + prices + hpwt + air + mpd + space'),              # X2 (K2 = 6)
    pyblp.Formulation('1 + log(hpwt) + air + log(mpg) + log(space) + trend'),# X3 (costs)
)
agent_formulation = pyblp.Formulation('0 + I(1 / income)')                   # price/income effect

problem = pyblp.Problem(
    product_formulations, product_data, agent_formulation, agent_data,
    costs_type='log',                     # log-linear marginal costs
)

initial_sigma = np.diag([3.612, 0, 4.628, 1.818, 1.050, 2.056])   # note: prices row = 0
initial_pi    = np.c_[[0, -43.501, 0, 0, 0, 0]]                    # income interacts with prices

results = problem.solve(
    initial_sigma, initial_pi,
    optimization=pyblp.Optimization('bfgs', {'gtol': 1e-4}),
    costs_bounds=(0.001, None),           # keep implied marginal costs positive
    method='1s',
)
print(results)
```

Why `sigma`'s prices row is **zero**: in the classic BLP setup price sensitivity is
driven entirely by income (`α_i = α / income_i`), captured by the `pi` interaction
`I(1/income)` — not by a random node. So price has a demographic interaction but no
random coefficient. That is why K2 = 6 works with only 5 node columns in the file.

`costs_bounds=(0.001, None)` prevents the optimizer from wandering into regions with
negative implied marginal costs (which would crash the log-cost specification).

See `references/post-estimation.md` for elasticities, markups, and merger simulation
on these results, and `examples/example_blp_supply.py` for the full runnable script
including a merger.

---

## 6. Estimation knobs

- **GMM steps** — `method='1s'` (one-step, faster) or `'2s'` (two-step, the default;
  re-weights using first-step residuals, more efficient). Use `'2s'` for final
  results once a model converges.
- **Outer optimizer** — `pyblp.Optimization('bfgs', {'gtol': 1e-4})` is a good
  default; `'trust-constr'`, `'l-bfgs-b'`, and `'slsqp'` support parameter bounds;
  `'return'` evaluates at the starting values without optimizing (great for fast
  sanity checks). If you have Artelys Knitro installed, `'knitro'` is excellent.
- **Inner fixed point** — `pyblp.Iteration('squarem')` (default and fast) accelerates
  the share-inversion contraction; `'simple'` is the plain contraction; `'lm'`/`'hybr'`
  use the analytic Jacobian.
- **Integration** (only when you don't already have `nodes`/`weights`) —
  `pyblp.Integration('monte_carlo', size=1000, specification_options={'seed': 0})`,
  or `'halton'` / `'grid'` (sparse quadrature) for better coverage at low dimension.
  Pass it to `Problem(...)`; pyblp then builds agents for you.
- **Standard errors** — `solve(..., se_type='clustered')` with a `clustering_ids`
  column for clustered SEs; `'robust'` (default) otherwise.
