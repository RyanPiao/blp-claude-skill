# Post-estimation & counterfactuals

After `results = problem.solve(...)`, the `ProblemResults` object turns parameter
estimates into the objects economists care about. All snippets assume a solved
`results`. Numbers shown were verified on the BLP automobile data.

## Elasticities

```python
elasticities = results.compute_elasticities()        # w.r.t. prices by default
# Stacked block-diagonal across markets: diagonal = own-price, off-diagonal = cross-price.
own_means = results.extract_diagonal_means(elasticities)   # one mean per market
print("mean own-price elasticity:", own_means.mean())      # autos demo ≈ -2.59

# Elasticity w.r.t. a non-price characteristic:
hpwt_elas = results.compute_elasticities(name='hpwt')

# Market-level response to a proportional price change of all goods:
agg = results.compute_aggregate_elasticities(factor=0.1)
```
Sanity check: own-price elasticities should be **negative**; magnitudes typically
exceed 1 in differentiated-product markets. Show one representative market's matrix
rather than dumping the full stack.

## Diversion ratios (substitution)

```python
diversion = results.compute_diversion_ratios()       # where demand goes if a price rises
quality_div = results.compute_diversion_ratios(name=None)   # diversion to the outside good
```
Row *j* gives the fraction of demand leaving product *j* that is captured by each
other product (and the outside option). Useful for defining markets and for merger
analysis.

## Marginal costs and markups (needs supply side or assumed ownership)

```python
costs   = results.compute_costs()                    # implied marginal costs; autos demo mean ≈ 6.23
markups = results.compute_markups(costs=costs)       # (price - mc)/price; autos demo mean ≈ 0.46
```
If you estimated only demand but have `firm_ids`, pyblp recovers costs from the
Bertrand–Nash first-order conditions. Implied marginal costs should be **positive** —
if not, revisit the model or use `costs_bounds` during estimation.

## Consumer surplus / welfare

```python
cs = results.compute_consumer_surpluses()            # per-capita CS at estimated prices
```
Compare CS across scenarios (e.g., before vs after a merger or a tax) to quantify
welfare effects.

## Merger simulation (verified workflow)

Relabel ownership, solve for the new Bertrand–Nash equilibrium prices, and compare.

```python
import numpy as np
costs = results.compute_costs()

# Merge two firms: everything owned by firm B is now owned by firm A.
product_data['merger_ids'] = product_data['firm_ids'].replace({FIRM_B: FIRM_A})

new_prices = results.compute_prices(firm_ids=product_data['merger_ids'], costs=costs)
new_shares = results.compute_shares(new_prices)

price_rise = (new_prices - product_data[['prices']].values) / product_data[['prices']].values
print("mean price change %:", float(np.nanmean(price_rise) * 100))     # autos firms 19+16 ≈ +6.9%

cs_before = results.compute_consumer_surpluses()
cs_after  = results.compute_consumer_surpluses(prices=new_prices)
print("ΔCS:", float(np.nanmean(cs_after - cs_before)))                  # negative: consumers worse off
```
Verified on the autos data (merging the two largest firms): prices rise ~6.9% and
mean consumer surplus falls (3.10 → 3.06) — the expected direction. `examples/example_blp_supply.py`
runs this end to end.

Other counterfactuals follow the same pattern: change the relevant input
(`costs` for a cost shock, `firm_ids` for ownership, the data for product entry/exit)
and recompute prices, shares, surplus, and profits with
`results.compute_prices(...)`, `compute_shares(...)`, `compute_profits(...)`.

## Optimal instruments (efficiency)

```python
oi = results.compute_optimal_instruments()           # Chamberlain optimal IVs
updated_problem = oi.to_problem()                     # new Problem with the optimal instruments
efficient_results = updated_problem.solve(results.sigma, results.pi,
                                          optimization=pyblp.Optimization('bfgs', {'gtol': 1e-4}))
```
Re-estimating with optimal instruments reduces variance and is standard practice for
final published estimates.

## Inference: the bootstrap

```python
bootstrapped = results.bootstrap(draws=100, seed=0)
boot_elas = bootstrapped.compute_elasticities()      # distribution -> CIs for any post-estimation object
```
Bootstrapping is slow (each draw re-does post-estimation); say so before launching and
keep draws modest while iterating.

## Specification tests

`print(results)` reports the GMM objective and, for over-identified two-step GMM, the
Hansen *J* statistic. pyblp also exposes Wald/distance tests for restrictions. Report
these alongside estimates so referees can judge fit and instrument validity.
