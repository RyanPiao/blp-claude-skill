# pyblp API cheat-sheet

Concise signatures and the arguments you actually use. Full docs:
https://pyblp.readthedocs.io/en/stable/api.html

## Global options

```python
import pyblp
pyblp.options.verbose = True        # print solver progress (recommended while iterating)
pyblp.options.digits = 3            # rounding in printed tables
pyblp.__version__                   # verified against 1.2.0
```

## Formulation

```python
pyblp.Formulation(formula, absorb=None)
```
- `formula` — patsy/R-style: `'1 + prices + sugar'`. `1` adds an intercept; `0`/`-1`
  removes it. `C(x)` = categorical, `log(x)`, `I(1/income)` for inline math, `a:b`
  interaction, `a*b` = `a + b + a:b`.
- `absorb='C(product_ids)'` — absorb fixed effects (de-means by group; faster and
  avoids huge dummy matrices). Combine multiple with `+`: `'C(market_ids) + C(firm_ids)'`.

Product formulations are passed as a tuple: `(X1,)` logit, `(X1, X2)` random
coefficients, `(X1, X2, X3)` with supply. The agent (demographics) formulation is a
single `Formulation` passed separately to `Problem`.

## Integration  (only if agent_data lacks nodes/weights)

```python
pyblp.Integration(specification, size, specification_options={'seed': 0})
```
- `specification`: `'monte_carlo'`, `'halton'`, `'lhs'`, `'mlhs'` (sampling) or
  `'product'`, `'grid'`, `'nested_grid'` (Gauss–Hermite quadrature).
- `size`: number of draws (sampling) or quadrature level (rules).
- Guidance: `'product'` for ≤3 random coefficients; `'grid'`/`'halton'` for more.

## Problem

```python
pyblp.Problem(
    product_formulations,        # Formulation or tuple of 2–3
    product_data,                # DataFrame: market_ids, shares, prices, demand_instruments*, chars
    agent_formulation=None,      # demographics Formulation (RC models)
    agent_data=None,             # DataFrame: market_ids, weights, nodes*, demographics
    integration=None,            # Integration, if agent_data has no nodes/weights
    costs_type='linear',         # or 'log' for log-linear marginal costs (supply side)
)
```
Useful attributes after construction: `problem.N` (obs), `problem.T` (markets),
`problem.K1`, `problem.K2`, `problem.K3`, `problem.D` (dimensions). Check these match
your intent before solving.

## Problem.solve

```python
problem.solve(
    sigma=None,        # K2 x K2 lower-triangular; random-coefficient std devs. Zeros are fixed.
    pi=None,           # K2 x D; demographic interactions. Zeros are fixed.
    beta=None,         # optional starting values for linear coefficients
    rho=None,          # nested logit: within-nest correlation (scalar or per-nest)
    method='2s',       # GMM steps: '1s' or '2s'
    optimization=pyblp.Optimization('bfgs', {'gtol': 1e-4}),
    iteration=pyblp.Iteration('squarem'),
    se_type='robust',  # 'robust' | 'clustered' (needs clustering_ids) | 'unadjusted'
    costs_bounds=None, # e.g. (0.001, None) to keep marginal costs positive (supply side)
)
```
Returns a `ProblemResults`.

## Optimization / Iteration

```python
pyblp.Optimization('bfgs', {'gtol': 1e-4})     # default-ish; no bounds
pyblp.Optimization('trust-constr', {'gtol': 1e-5})  # supports bounds
pyblp.Optimization('return')                    # evaluate at start values, no optimization (fast check)

pyblp.Iteration('squarem')                      # fast accelerated contraction (default)
pyblp.Iteration('simple', {'atol': 1e-14})      # plain contraction
```

## ProblemResults — estimates and diagnostics

| Attribute | Meaning |
|---|---|
| `results.beta`, `results.beta_se` | linear (X1) coefficients + SEs |
| `results.sigma`, `results.sigma_se` | random-coefficient Cholesky factor + SEs |
| `results.pi`, `results.pi_se` | demographic interactions + SEs |
| `results.gamma`, `results.gamma_se` | supply-side (X3) coefficients + SEs |
| `results.rho`, `results.rho_se` | nesting parameter(s) (nested logit) |
| `results.beta`/etc. are **2-D column vectors** | index with `[i, 0]`, or use `.flatten()` / `.item()` (numpy 2 rejects `float(arr[i])`) |
| `results.delta`, `results.xi`, `results.omega` | mean utilities, demand shocks, supply shocks |
| `results.objective`, `results.converged` | GMM objective value, convergence flag |
| `print(results)` | formatted table of all estimates with SEs |

## ProblemResults — post-estimation (see post-estimation.md)

```python
results.compute_elasticities(name='prices')        # own/cross price elasticities
results.compute_aggregate_elasticities(factor=0.1)
results.compute_diversion_ratios(name='prices')
results.compute_costs()                            # marginal costs (needs supply or ownership)
results.compute_markups(costs=...)
results.compute_consumer_surpluses(prices=...)
results.compute_prices(firm_ids=..., costs=...)    # equilibrium prices under new ownership (merger)
results.compute_shares(prices=...)
results.compute_optimal_instruments()              # -> OptimalInstrumentResults; .to_problem() to re-solve
results.bootstrap(draws=100, seed=0)               # -> BootstrappedResults for inference
results.extract_diagonal_means(matrix)             # per-market mean of a stacked matrix's diagonal
```

## Data-building helpers

```python
pyblp.build_blp_instruments(formulation, product_data)            # classic BLP sums-of-characteristics IVs
pyblp.build_differentiation_instruments(formulation, product_data)# Gandhi–Houde differentiation IVs
pyblp.build_ownership(product_data, kappa_specification=None)     # ownership matrices from firm_ids
pyblp.build_integration(integration, dimensions)                 # nodes/weights you can attach to agent_data
pyblp.data.NEVO_PRODUCTS_LOCATION / NEVO_AGENTS_LOCATION          # demo data paths (read with pandas)
pyblp.data.BLP_PRODUCTS_LOCATION  / BLP_AGENTS_LOCATION
```

## Simulation (synthetic data / advanced counterfactuals)

```python
sim = pyblp.Simulation(product_formulations, product_data, beta=..., sigma=..., ...)
sim_results = sim.replace_endogenous()   # solve for equilibrium prices & shares from known params
```
Use for Monte Carlo ("can BLP recover the truth?") and counterfactuals beyond simple
ownership relabeling.
