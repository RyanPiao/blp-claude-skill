# Data requirements & preparation

pyblp is **strict about column names**. Most first-time failures are a missing or
misnamed column, or instruments stored the wrong way. Validate any dataset before
estimating: `python scripts/inspect_data.py products.csv [agents.csv]`.

## product_data

One row per product-market observation.

### Always required
| Column | Notes |
|---|---|
| `market_ids` | Market identifier. Groups products that compete. Can be strings or ints. |
| `shares` | Observed market share, strictly between 0 and 1. **Per market they must sum to < 1** — the leftover is the outside option (not buying). |
| `prices` | Treated as **endogenous** in demand estimation; needs instruments. |
| characteristics | Any variable named in your formulations (e.g. `sugar`, `hpwt`). |

### Excluded instruments — the naming gotcha
A DataFrame cell can't hold a matrix, so excluded instruments are spread across
**numbered columns starting at 0**:

```
demand_instruments0, demand_instruments1, demand_instruments2, ...
supply_instruments0, supply_instruments1, ...      # only if estimating supply
```

pyblp automatically stacks every `demand_instruments*` column into the demand IV
matrix (and likewise for supply). You do **not** list them in a formulation. If you
have one instrument, it's still `demand_instruments0`.

### Conditionally required
| Column | When |
|---|---|
| `firm_ids` | Supply-side estimation, markups, merger simulation (ownership). |
| `nesting_ids` | Nested logit (which nest each product belongs to). |
| `clustering_ids` | Clustered standard errors (`se_type='clustered'`). |
| `product_ids` | If you absorb product fixed effects via `absorb='C(product_ids)'`. |

## agent_data  (random-coefficient models only)

One row per simulated consumer (agent) per market — these are the integration points
used to average over consumer heterogeneity.

| Column | Notes |
|---|---|
| `market_ids` | Must match the markets in `product_data`. |
| `weights` | Integration weights; per market they should sum to ~1. |
| `nodes0, nodes1, …` | Standard-normal draws, **one column per random coefficient** you estimate. |
| demographics | Any variable named in `agent_formulation` (e.g. `income`, `age`). |

If you don't have `nodes`/`weights`, **don't build them by hand** — pass a
`pyblp.Integration` to `Problem(...)` and pyblp generates agents (drawing nodes and,
if you supply demographic data, resampling it). Example:

```python
problem = pyblp.Problem(
    product_formulations, product_data, agent_formulation, agent_data,
    integration=pyblp.Integration('monte_carlo', 1000, {'seed': 0}),
)
```

## The shares / outside-good rule (most common data error)

Within each market, `shares` must sum to **strictly less than 1**. The complement is
the share of consumers who chose the outside option. If your shares sum to ~1, you
have almost certainly omitted the outside good — compute market size correctly
(e.g. shares = units / potential market) so there is room for "no purchase". Don't
silently rescale; fix the market-size definition.

## Building instruments when you have none

Prices are endogenous, so you need excluded instruments. pyblp ships helpers:

```python
# Classic BLP instruments: sums of characteristics of other products (own-firm and rival).
blp_iv = pyblp.build_blp_instruments(
    pyblp.Formulation('1 + hpwt + air + mpd + space'), product_data)

# Gandhi–Houde differentiation instruments (often stronger).
diff_iv = pyblp.build_differentiation_instruments(
    pyblp.Formulation('0 + hpwt + air + mpd + space'), product_data)

# Attach them with the required names:
for i in range(blp_iv.shape[1]):
    product_data[f'demand_instruments{i}'] = blp_iv[:, i]
```

Cost shifters, Hausman instruments (prices of the same product in other markets), and
input-cost variables are other common excluded-instrument strategies. Discuss
identification with the user before estimating — instruments are an economic choice,
not a mechanical step.

## Quick self-check before solving

- [ ] `market_ids`, `shares`, `prices` present
- [ ] shares strictly in (0, 1) and sum to < 1 within every market
- [ ] at least one `demand_instruments0` column (and `supply_instruments0` if supply)
- [ ] `firm_ids` present if you want costs/markups/mergers
- [ ] agent `nodes*` count covers the random coefficients; `weights` sum to ~1 per market
- [ ] `problem.K1/K2/K3/D` print the dimensions you expect
