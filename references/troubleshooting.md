# Troubleshooting

Real fixes for the problems you'll actually hit. The first two were encountered while
building and testing this skill.

## Install / import

**`ModuleNotFoundError: No module named 'packaging'`** (raised from `patsy`).
`patsy` imports `packaging` at runtime but a minimal environment may not include it.
Fix: `pip install packaging` (it's already listed in `requirements.txt`).

**`pip install pyblp` fails, or it imports but estimation errors on a brand-new Python.**
pyblp targets the scientific stack and is most reliable on **Python 3.9–3.12**. On a
very new interpreter, build an isolated env on a supported version:
```bash
uv venv --python 3.12 .venv && source .venv/bin/activate && uv pip install -r requirements.txt
```
(Verified working: pyblp 1.2.0 on Python 3.12 with numpy 2.4 and pandas 3.0.)

**`TypeError: only 0-dimensional arrays can be converted to Python scalars`** when
printing an estimate. pyblp returns 2-D column vectors and numpy 2 forbids
`float(arr[i])` on a size-1 array. Index both axes — `results.beta[0, 0]` — or use
`results.beta.item(0)` / `results.beta.flatten()[0]`.

## Data

**`shares` warnings / nonsensical estimates.** Within each market, shares must be in
(0, 1) and sum to **strictly less than 1**. If they sum to ~1 you've omitted the
outside good — fix the market-size definition (see `data-requirements.md`); don't
rescale.

**"`demand_instruments` not found" / under-identification.** Excluded instruments must
be in numbered columns `demand_instruments0`, `demand_instruments1`, … (not a single
column, not listed in a formulation). You need at least as many excluded instruments
as endogenous nonlinear parameters.

**Integration weights … differ from 1 by more than options.weights_tol.** Usually
**benign** — it's expected when agent weights come from importance sampling (as in the
BLP automobile data) and appears even on the demo data without affecting results. It
only signals a problem if you built `agent_data` yourself and the per-market weights
genuinely don't sum to ~1.

**Node/dimension mismatch.** The number of `nodes*` columns must cover the random
coefficients you estimate (K2), *except* coefficients whose `sigma` row is fixed to 0
(those have no random component — e.g. price in the classic BLP setup, where price
heterogeneity comes from the `I(1/income)` demographic interaction instead). Check
`problem.K2` and `problem.agents.nodes.shape` if confused.

## Estimation / convergence

**Doesn't converge / `results.converged` is False.** 
- Set `pyblp.options.verbose = True` to watch the objective and gradient.
- Start from sensible values: for the demo data use the documented tutorial starts;
  for new data start with a small/identity `sigma` and few free `pi` entries, then add
  complexity.
- Try a different optimizer (`'trust-constr'`, `'l-bfgs-b'`) or loosen `gtol`.
- Use `pyblp.Optimization('return')` to confirm the objective is finite at the start
  values before launching a long optimization.

**Negative implied marginal costs** (supply side). Add `costs_bounds=(0.001, None)` to
`solve(...)`, or use `costs_type='log'`, or reconsider the cost specification.

**It's very slow.** Two-step GMM, bootstraps, and large integration sizes multiply
work. While iterating, use `method='1s'`, a moderate integration `size`, and the
`'squarem'` iteration. Switch to `method='2s'` and optimal instruments only for final
results. Warn the user before launching multi-minute runs.

## Reproducibility

Always set seeds for sampling integration
(`pyblp.Integration('monte_carlo', n, {'seed': 0})`) and bootstraps
(`results.bootstrap(draws=..., seed=0)`), and record the integration method,
instruments, optimizer, and GMM step count alongside results.

## Where to look next
- API details: https://pyblp.readthedocs.io/en/stable/api.html
- Tutorials: https://pyblp.readthedocs.io/en/stable/tutorial.html
- Background & FAQ: https://pyblp.readthedocs.io/en/stable/background.html
