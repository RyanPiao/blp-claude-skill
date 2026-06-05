---
name: blp-claude-skill
description: Estimate demand for differentiated products with BLP-style random coefficients logit models using the pyblp library, end to end — environment setup, data prep, model formulation, GMM estimation, and post-estimation analysis. Use this skill whenever the user wants to estimate demand, run a logit / nested logit / random-coefficients (BLP) demand model, work with market-share data, compute price elasticities, diversion ratios, markups, marginal costs or consumer surplus, simulate a merger or other counterfactual, recover optimal instruments, or analyze market power in empirical industrial organization — including when they merely mention pyblp, BLP, Berry–Levinsohn–Pakes, random coefficients logit, mixed logit demand, or the Nevo cereal / automobile demo datasets. Also use it to set up a reproducible pyblp environment or to validate that a dataset is ready for BLP estimation.
---

# BLP Demand Estimation with pyblp

This skill helps you run **demand estimation for differentiated products** using
[`pyblp`](https://pyblp.readthedocs.io) — the standard Python implementation of
Berry–Levinsohn–Pakes (BLP) random coefficients logit demand, plus plain logit,
nested logit, supply-side estimation, merger simulation, and welfare analysis.

The goal is to let a researcher describe what they want in plain language
("estimate a random-coefficients demand model on my cereal data and give me the
own- and cross-price elasticities") and get a correct, reproducible pyblp
workflow with results they can put in a paper.

## How to use this skill (orchestration)

Work through the pipeline below. Most detail lives in `references/` — read the
relevant file *when you reach that step* rather than loading everything up front.

1. **Set up the environment** (see "Environment" — do this first; it is the #1 source of friction).
2. **Understand the goal and pick a model** — logit, nested logit, random coefficients, or +supply (`references/workflow.md`).
3. **Get the data ready** — required columns and instrument naming (`references/data-requirements.md`). Run `scripts/inspect_data.py` on the user's file to validate it.
4. **Build formulations, the Problem, and solve** (`references/workflow.md`, `references/api-cheatsheet.md`).
5. **Post-estimation & counterfactuals** — elasticities, markups, merger simulation, welfare (`references/post-estimation.md`).
6. **Report results** clearly (see "Reporting").

If the user just wants to see it work, run a bundled example end-to-end on the
demo data (see "Quick starts") and adapt from there.

## Teaching mode — help someone learn BLP

When the user wants to *understand* BLP rather than run it — prompts like *"what is
BLP?"*, *"teach me how this works,"* *"explain random coefficients,"* *"I'm new to
demand estimation,"* *"why do we need instruments?"*, or *"walk me through it step by
step"* — switch into tutor mode instead of jumping to estimation.

How to tutor well:
- **Lead with intuition, not equations.** Explain the idea in plain language first; add
  the math only when the learner wants it (or signals they're advanced). The primer
  `references/learn-blp.md` is written this way, with optional `[DEPTH]` blocks — use it
  as your script and match the learner's level.
- **Make it concrete by running the demos.** Two short scripts turn abstract ideas into
  numbers the learner can see:
  - `examples/learn/demo_iia_vs_rc.py` — shows *why* plain logit fails (IIA) and how
    random coefficients fix substitution, using real cereal data. Run this when teaching
    sections 3–4 (logit's flaw → random coefficients).
  - `examples/learn/demo_recover_truth.py` — simulates data from known parameters and
    shows BLP recovers them, building trust in the method. Run this for "does it actually
    work?" / estimation mechanics.
- **Go one concept at a time and check understanding** before moving on. A good arc:
  what the data is → logit → the IIA problem (run demo 1) → random coefficients →
  endogeneity & instruments → how estimation works (run demo 2) → reading output →
  elasticities/markups/mergers.
- **Then bridge to doing.** Once the idea lands, run a real estimation
  (`examples/example_rc_logit.py`) and read its output together, or help them start on
  their own data. Learning and doing use the same skill.

Full teaching content, glossary, and FAQ live in `references/learn-blp.md`.

## Environment

`pyblp` is a scientific-Python package; getting a clean environment is the first
thing to do. It is most reliable on **Python 3.9–3.12**. On very new interpreters
(3.13/3.14) or with numpy 2.x, installation or estimation can fail — create an
isolated environment on a supported Python.

Preferred (fast, auto-downloads Python 3.12 if missing — `uv` is widely installed):

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.txt        # pyblp + pandas
source .venv/bin/activate
```

Plain `venv` fallback:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Then confirm everything imports and the demo data is reachable:

```bash
python scripts/setup_check.py
```

If install or import fails, read `references/troubleshooting.md` before improvising.

## Pick a model (decision guide)

Ask what data and question the user has, then choose the simplest model that fits.
Full details and code in `references/workflow.md`.

| Situation | Model | Needs agent data? | Key extras |
|---|---|---|---|
| Quick baseline; only product-level shares | **Plain logit** | No | IV for price endogeneity |
| Products fall into known groups (e.g. segments) | **Nested logit** | No | `nesting_ids`; estimate `rho` |
| Realistic substitution / heterogeneous tastes | **Random coefficients (BLP)** | Yes | `sigma` (and `pi` for demographics), integration |
| Also want markups / marginal costs / pass-through | **RC + supply side** | Yes | `firm_ids`, supply instruments, third formulation |

Heuristics:
- Plain logit imposes IIA (independence of irrelevant alternatives) → unrealistic
  substitution. It is a fine starting point and sanity check, not a final model.
- Random coefficients are what make BLP worthwhile: they let substitution depend
  on product similarity. This is almost always the intended "BLP model."
- Add the supply side only when the user wants cost/markup objects or efficiency
  gains in estimation — it requires more assumptions (functional form of costs,
  conduct).

## The core pyblp pipeline

Every estimation, regardless of model, follows the same shape. Skeleton:

```python
import pyblp, numpy as np, pandas as pd
pyblp.options.verbose = True   # show progress

product_data = pd.read_csv(...)            # market_ids, shares, prices, demand_instruments0..., chars
agent_data   = pd.read_csv(...)            # market_ids, weights, nodes0..., demographics  (RC models only)

# 1) Formulations: X1 (linear), X2 (random coefficients), optional X3 (supply), agent demographics
product_formulations = (
    pyblp.Formulation('1 + prices + x', absorb='C(product_ids)'),   # X1
    pyblp.Formulation('1 + prices + x'),                            # X2  (random coefficients)
)
agent_formulation = pyblp.Formulation('0 + income')                 # demographics (optional)

# 2) Problem: bind formulations to data (+ integration if agent_data has no nodes)
problem = pyblp.Problem(product_formulations, product_data, agent_formulation, agent_data)

# 3) Solve: GMM. sigma = random-coeff std devs (K2xK2), pi = demographic interactions (K2xD)
results = problem.solve(
    sigma=np.eye(2),
    pi=...,                                  # if demographics
    optimization=pyblp.Optimization('bfgs', {'gtol': 1e-4}),
    iteration=pyblp.Iteration('squarem'),
)

# 4) Inspect & analyze
print(results)
elasticities = results.compute_elasticities()
```

Key objects (full signatures in `references/api-cheatsheet.md`):
- **`pyblp.Formulation`** — R/patsy-style formula for characteristics; `absorb='C(...)'` for fixed effects.
- **`pyblp.Problem`** — binds formulations to `product_data` (and `agent_data`).
- **`pyblp.Integration`** — how to integrate over consumer heterogeneity (`'monte_carlo'`, `'halton'`, `'grid'`, `'product'`). Only needed if `agent_data` does not already contain `nodes`/`weights`.
- **`pyblp.Optimization` / `pyblp.Iteration`** — outer GMM optimizer and inner contraction (fixed-point) solver.
- **`Problem.solve(...)`** — runs estimation, returns `ProblemResults`.
- **`ProblemResults`** — holds estimates (`beta`, `sigma`, `pi`, `gamma`, with `*_se`) and all the `compute_*` post-estimation methods.

## Data requirements (read before touching the user's data)

`pyblp` is strict about column names. The most common failures are missing or
misnamed columns. Essentials (full list and rules in `references/data-requirements.md`):

- **`product_data` always needs:** `market_ids`, `shares` (0–1; per market they must sum to **less than 1** — the remainder is the outside option), `prices`, and any characteristics used in formulas.
- **Instruments are split across numbered columns:** a DataFrame can't hold a matrix in one cell, so excluded instruments are `demand_instruments0`, `demand_instruments1`, … (and `supply_instruments0`, … for supply). This trips up almost everyone.
- **Supply side / mergers also need:** `firm_ids` (ownership).
- **Nested logit also needs:** `nesting_ids`.
- **`agent_data` (RC models) needs:** `market_ids`, integration `weights`, `nodes0`, `nodes1`, … (one node column per random coefficient), plus any demographics referenced in `agent_formulation`. If you don't have nodes/weights, pass a `pyblp.Integration` to `Problem` and pyblp builds them.

Always validate first: `python scripts/inspect_data.py path/to/products.csv [path/to/agents.csv]`.
It reports which required columns are present/missing, checks the shares-sum-to-<1
rule, counts markets/products, and flags a missing-instruments problem.

## Quick starts (bundled demo data)

`pyblp` ships two classic datasets — no downloads needed. Use them to demonstrate,
to teach, or as a template the user adapts to their own data. Details in
`references/datasets.md`.

- **Nevo fake cereal** (`pyblp.data.NEVO_PRODUCTS_LOCATION`, `…NEVO_AGENTS_LOCATION`) — the canonical random-coefficients-with-demographics example.
- **BLP automobiles** (`pyblp.data.BLP_PRODUCTS_LOCATION`, `…BLP_AGENTS_LOCATION`) — the canonical demand **and supply** example, good for merger simulation.

Runnable, commented walkthroughs (run after activating the venv):

```bash
python examples/example_logit.py        # plain + nested logit on the cereal data
python examples/example_rc_logit.py     # random coefficients + demographics (Nevo) + elasticities
python examples/example_blp_supply.py   # demand + supply on autos, then a merger simulation
```

When a user says "estimate a BLP model," `example_rc_logit.py` is the best
starting template; for cost/markup/merger questions, use `example_blp_supply.py`.

## Post-estimation & counterfactuals

This is where the economics happens. After `results = problem.solve(...)`, the
`ProblemResults` object computes (see `references/post-estimation.md` for the full
menu and code):

- **Elasticities** — `results.compute_elasticities()` (own/cross price by default), `compute_aggregate_elasticities()`.
- **Substitution** — `results.compute_diversion_ratios()` (where demand goes if a product's price rises / it exits).
- **Costs & market power** — `results.compute_costs()`, `results.compute_markups()` (supply side or assumed ownership required).
- **Welfare** — `results.compute_consumer_surpluses()`.
- **Merger simulation** — change ownership in `firm_ids`, then `results.compute_prices(firm_ids=new_ids)` and `results.compute_shares(new_prices)`; compare markups/surplus before vs after.
- **Efficiency** — `results.compute_optimal_instruments()` → `.to_problem()` → re-`solve()` for the optimal-IV estimates.
- **Inference** — `results.bootstrap()` for simulation-based standard errors / CIs.

## Reporting results

- Print the `results` object first — it gives a formatted table of estimates,
  standard errors, and the GMM objective / diagnostics. Quote the price
  coefficient and the random-coefficient (`sigma`) estimates with their SEs.
- Elasticity output is a stacked matrix across markets; summarize with
  `results.extract_diagonal_means(elasticities)` for mean own-price elasticities,
  and show a representative single-market matrix rather than dumping everything.
- State the model, the instruments used, the integration method, and the
  optimization settings — these are needed for reproducibility and are what
  referees ask about.
- Sanity checks to mention: own-price elasticities should be **negative**; implied
  marginal costs should be **positive**; mean own-price elasticity magnitudes
  typically exceed 1 in differentiated-product markets.

## Guardrails / common mistakes

- **Don't fabricate numbers.** Run the code and report what pyblp returns. If the
  environment isn't set up, set it up first.
- **Shares must sum to < 1 per market.** If they sum to ~1, the user likely forgot
  the outside option — flag it; don't silently rescale.
- **Prices are endogenous.** Demand estimation needs excluded instruments
  (`demand_instruments*`). If the user has none, discuss instrument strategies
  (BLP "sums of rival characteristics," cost shifters, Hausman, differentiation
  IVs via `pyblp.build_differentiation_instruments`) before estimating — don't just
  run OLS logit and call it demand.
- **Starting values matter** for random coefficients. Use the documented tutorial
  starting values for the demo data; for new data, start small (e.g. identity or
  modest `sigma`) and check convergence and the GMM objective.
- **Big jobs are slow.** The autos example and bootstraps can take minutes. Say so
  before launching long runs, and keep `pyblp.options.verbose = True`.

## Reference files

Read these as needed:

- `references/workflow.md` — the full estimation pipeline with complete code for each model (logit → nested → RC → +supply).
- `references/api-cheatsheet.md` — concise signatures for `Formulation`, `Problem`, `Integration`, `Optimization`, `Iteration`, `solve`, and `ProblemResults`.
- `references/data-requirements.md` — every required/optional column, instrument naming, the shares/outside-good rule, and how to build instruments.
- `references/post-estimation.md` — elasticities, diversion, costs, markups, welfare, merger simulation, optimal instruments, bootstrap — with code.
- `references/datasets.md` — what's in the Nevo and BLP demo datasets, column by column, and which tutorial each supports.
- `references/troubleshooting.md` — install/version problems, convergence failures, and cryptic-error fixes.
- `references/learn-blp.md` — **teaching mode** primer: what BLP is and why it works, intuition-first with optional `[DEPTH]` math, plus a glossary and FAQ.

Scripts:

- `scripts/setup_check.py` — verify the install and locate the demo data.
- `scripts/inspect_data.py` — validate a product/agent dataset for BLP-readiness.

Examples (`examples/`): `example_logit.py`, `example_rc_logit.py`, `example_blp_supply.py`.
Learning demos (`examples/learn/`): `demo_iia_vs_rc.py` (why random coefficients — the IIA problem made visible), `demo_recover_truth.py` (does BLP work? — recover known parameters from simulated data).
