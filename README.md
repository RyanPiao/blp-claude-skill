# BLP Demand Estimation — a Claude Skill for `pyblp`

Estimate **demand for differentiated products** (BLP / random-coefficients logit) by
just describing what you want, in plain language, to Claude. This is a
[Claude Skill](https://docs.claude.com/en/docs/claude-code/skills) that wraps
[`pyblp`](https://github.com/jeffgortmaker/pyblp) — Jeff Gortmaker's reference
implementation of Berry–Levinsohn–Pakes demand estimation — and turns it into a
guided, natural-language research workflow.

Say things like *"estimate a random-coefficients demand model on the cereal data and
give me the price elasticities"* or *"simulate a merger between the two largest
automakers and report the price and welfare effects,"* and the skill walks Claude
through environment setup, data validation, model formulation, GMM estimation, and
post-estimation — using correct, tested `pyblp` code.

> Built for empirical IO economists, grad students, and anyone doing applied demand
> estimation who would rather think about economics than memorize the pyblp API.

---

## What it can do

- **Models:** plain logit, nested logit, random-coefficients logit (the "BLP model"),
  and joint demand **+ supply** estimation.
- **Post-estimation:** own/cross-price elasticities, diversion ratios, marginal costs,
  markups (Lerner index), consumer surplus.
- **Counterfactuals:** merger simulation and other ownership/cost counterfactuals.
- **Efficiency & inference:** optimal instruments, bootstrap standard errors.
- **Your data or the demo data:** ships with `pyblp`'s two classic datasets (Nevo fake
  cereal; Berry–Levinsohn–Pakes automobiles) as ready-to-run examples and templates,
  plus a validator that tells you whether your own dataset is BLP-ready.
- **Learn it, don't just run it:** a built-in **teaching mode** explains what BLP is and
  *why* it works — intuition-first, with optional math for advanced students — backed by
  two live demos (see [Learning BLP from scratch](#learning-blp-from-scratch)). Ask
  Claude *"teach me how BLP works"* and it tutors you using the demo data.

All example code in this repo is **verified against `pyblp` 1.2.0** (Python 3.12,
numpy 2.4, pandas 3.0). For instance, the cereal random-coefficients example
reproduces the published mean own-price elasticity of ≈ **−3.6**, and the automobile
merger example raises prices ≈ **+6.9%** and lowers consumer surplus — the expected
directions.

---

## 🎓 Quick start for students — just talk to Claude

You don't need to know Python or the `pyblp` API. Once the skill is installed, you
**describe what you want in plain English** and Claude Code writes the code, runs it,
and explains the results.

**Before you start:** install [Claude Code](https://docs.claude.com/en/docs/claude-code)
and open it in a terminal (or your editor). When Claude proposes running a command,
approve it — that's how it does the work for you.

**Step 1 — set it up (once per computer).** Paste this to Claude Code:

> Clone https://github.com/RyanPiao/blp-claude-skill into my Claude skills folder, set up its Python 3.12 environment, and run the setup check.

Claude clones the repo, builds the Python environment, and confirms it works (a quick
logit test whose price coefficient should be about −30).

**Step 2 — run an example.** Just ask, for example:

> Run the random-coefficients cereal example and explain the price elasticities like I'm new to BLP.

> Run the BLP car estimation from start to finish and simulate a merger between the two biggest firms.

> Estimate a plain logit and a nested logit on the cereal data and compare them.

**New to BLP?** Ask Claude to teach you before you run anything:

> Teach me how BLP works, step by step, using the demo data. I'm new to demand estimation.

**Step 3 — use your own data.** Point Claude at your files:

> I have product data at ~/Downloads/products.csv and consumer data at ~/Downloads/agents.csv. Check whether it's ready for BLP, then estimate a random-coefficients demand model and report the markups.

Claude validates your columns first, tells you if anything is missing, then runs the
estimation and walks you through the output.

**That's it** — after the one-time setup, everything is just conversation. No commands
to memorize. If you *prefer* the terminal, the manual steps are below.

---

## Installation

### 1. Install the skill

Clone this repo into your Claude skills directory so Claude Code can find it:

```bash
git clone https://github.com/RyanPiao/blp-claude-skill.git \
  ~/.claude/skills/blp-claude-skill
```

(For a single project instead of globally, clone into `<your-project>/.claude/skills/`.)
Claude will now consult the skill automatically whenever you ask about demand
estimation, BLP, elasticities, mergers, and the like.

### 2. Set up the pyblp environment

`pyblp` is most reliable on **Python 3.9–3.12**. The easiest path uses
[`uv`](https://github.com/astral-sh/uv) (it can auto-download a compatible Python):

```bash
cd ~/.claude/skills/blp-claude-skill
uv venv --python 3.12 .venv
uv pip install -r requirements.txt
source .venv/bin/activate
```

Plain `venv` works too:

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Verify everything:

```bash
python scripts/setup_check.py
# -> prints versions, finds the demo data, runs a logit smoke test (price coef ~ -30)
```

---

## Usage

### With Claude (the point of the skill)

Just ask. Examples of prompts that trigger the skill:

- *"Estimate a random coefficients logit demand model on the pyblp cereal demo data and report the mean own-price elasticity."*
- *"I have product-level data in `data/products.csv` with market_ids, shares, prices, and a few characteristics. Help me set up and estimate a BLP demand model and recover markups."*
- *"Check whether my dataset is ready for BLP estimation."*
- *"Using the BLP automobile data, simulate a merger between the two largest firms and tell me the effect on prices and consumer surplus."*
- *"Run a nested logit on my data with two segments and report rho."*

Claude will set up the environment if needed, validate the data, choose and specify
the model, run the estimation, and explain the results.

### Run the examples directly

Each example is a self-contained, commented script (great as a template to adapt):

```bash
python examples/example_logit.py        # plain + nested logit on the cereal data
python examples/example_rc_logit.py     # random coefficients + demographics (Nevo), with elasticities
python examples/example_blp_supply.py   # demand + supply on automobiles, then a merger simulation
```

### Validate your own data

```bash
python scripts/inspect_data.py path/to/products.csv path/to/agents.csv
```

It checks the required columns, the shares/outside-good rule, instrument naming, and
the agent integration setup, then prints a readiness report.

---

## Learning BLP from scratch

New to BLP? The skill has a **teaching mode** that explains the method instead of just
running it — intuition-first, with optional math for advanced students. Just ask Claude:

> *"Teach me how BLP works, step by step, using the demo data — I'm new to demand estimation."*

It tutors you one concept at a time (logit → why it fails → random coefficients →
instruments → estimation → interpretation), running short demos so the ideas are concrete.

**The two learning demos** (also runnable on their own):

```bash
python examples/learn/demo_iia_vs_rc.py      # WHY random coefficients?
python examples/learn/demo_recover_truth.py  # does BLP actually WORK?
```

- **`demo_iia_vs_rc.py`** makes plain logit's flaw visible: for the best-selling cereal
  (sugar = 13), plain logit says its closest substitutes average sugar ≈ 4 (it just
  chases market share — the "red bus / blue bus" problem), while random coefficients pick
  substitutes averaging sugar ≈ 15 — genuinely *similar* products. That contrast is why
  BLP exists.
- **`demo_recover_truth.py`** invents a market with *known* parameters, simulates the data
  they imply, and shows BLP recovers them to ~3 decimals (e.g. a true random-coefficient
  of 2.00 estimated as 1.999) — the cleanest way to trust an estimator.

The full written primer — concepts, a glossary, and an FAQ — is in
[`references/learn-blp.md`](references/learn-blp.md), with `[DEPTH]` blocks that add the
math for graduate courses.

---

## What's in the repo

```
blp-claude-skill/
├── SKILL.md                  # the skill: how Claude drives the whole workflow
├── README.md                 # this file
├── requirements.txt          # pyblp + pandas (+ packaging)
├── references/               # detailed docs Claude reads as needed
│   ├── workflow.md           #   full pipeline, complete code per model
│   ├── api-cheatsheet.md     #   pyblp class/method signatures
│   ├── data-requirements.md  #   required columns, instrument naming, the shares rule
│   ├── post-estimation.md    #   elasticities, markups, mergers, welfare, bootstrap
│   ├── datasets.md           #   the Nevo & BLP demo datasets, column by column
│   ├── troubleshooting.md    #   install/version/convergence fixes
│   └── learn-blp.md          #   teaching primer: what BLP is & why it works
├── scripts/
│   ├── setup_check.py        # verify the environment + locate demo data
│   └── inspect_data.py       # validate a dataset for BLP-readiness
└── examples/
    ├── example_logit.py      # logit & nested logit
    ├── example_rc_logit.py   # random coefficients (the BLP model)
    ├── example_blp_supply.py # demand + supply + merger simulation
    └── learn/                # teaching demos
        ├── demo_iia_vs_rc.py     # why random coefficients (IIA made visible)
        └── demo_recover_truth.py # does BLP work? recover known parameters
```

---

## The demo datasets (bundled with pyblp)

| Dataset | Markets | What it illustrates |
|---|---|---|
| **Nevo fake cereal** | 94 (city × quarter) | Random coefficients with demographic interactions |
| **BLP automobiles** | 20 (years 1971–1990) | Demand **and supply**, markups, merger simulation |

No downloads needed — they're shipped inside `pyblp` and loaded by path
(`pyblp.data.NEVO_PRODUCTS_LOCATION`, etc.). See [`references/datasets.md`](references/datasets.md).

---

## A taste of the output

`python examples/example_blp_supply.py` (abridged):

```
mean own-price elasticity: -2.5874
mean marginal cost: 6.2341
mean markup (Lerner index): 0.4563

MERGER SIMULATION
merging the two largest firms: 16 -> 19
mean price change: +6.89%
mean consumer surplus: 3.1031 -> 3.0587 (delta -0.0444)
```

---

## Requirements

- Python 3.9–3.12 (3.12 recommended)
- `pyblp` ≥ 1.1, `pandas`, `numpy`, `scipy`, `sympy`, `patsy`, `pyhdfe`, `packaging`
  (all installed via `requirements.txt`)
- [Claude Code](https://docs.claude.com/en/docs/claude-code) to use it as a skill
  (the scripts also run standalone with plain Python)

## Troubleshooting

See [`references/troubleshooting.md`](references/troubleshooting.md) for the common
issues: install failures on very new Python versions, the `packaging`/`patsy` import
quirk, the numpy-2 scalar-extraction gotcha, the shares/outside-good rule, and
convergence tips.

## Credits & license

This skill is an independent wrapper; it does **not** redistribute pyblp's source code
(it's installed via pip). All credit for the estimator goes to the `pyblp` author and
the underlying research.

- `pyblp` — Jeff Gortmaker — https://github.com/jeffgortmaker/pyblp · https://pyblp.readthedocs.io
- Method — Berry, Levinsohn & Pakes (1995); practitioner's guide — Nevo (2000)
- Automobile data extraction — Andrews, Gentzkow & Shapiro (2017)

Released under the [MIT License](LICENSE). `pyblp` and the demo datasets are
distributed under their own licenses.

---

If this is useful, please ⭐ the repo and open an issue or PR with improvements.
