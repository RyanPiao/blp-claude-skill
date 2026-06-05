# Learn BLP — from intuition to the math

A from-scratch guide to what BLP demand estimation *is* and *why it works*, for someone
meeting it for the first time. It builds in plain language and uses the bundled demo
data to make every idea concrete.

**How to read this:** the main text is intuition-first and assumes no econometrics.
Blocks marked **`[DEPTH]`** add the formal math and are aimed at graduate / advanced-IO
students — skip them on a first pass; the intuition stands on its own.

Two runnable demos go with this guide:
- `examples/learn/demo_iia_vs_rc.py` — *sees* the problem logit has and how BLP fixes it.
- `examples/learn/demo_recover_truth.py` — *proves* the estimator works by recovering known parameters.

## Table of contents
1. [The question: demand from market shares](#1-the-question)
2. [Discrete choice and the logit model](#2-discrete-choice-and-logit)
3. [Why plain logit fails: IIA](#3-why-plain-logit-fails-iia)
4. [The fix: random coefficients](#4-the-fix-random-coefficients)
5. [Why price needs instruments](#5-why-price-needs-instruments)
6. [How the estimation actually works](#6-how-estimation-works)
7. [Reading the results](#7-reading-the-results)
8. [What you get out: elasticities, markups, mergers](#8-what-you-get-out)
9. [Glossary](#glossary) · [FAQ](#faq) · [A suggested path](#a-suggested-learning-path)

---

## 1. The question

You're an economist looking at a market — say, cars or breakfast cereal. You can see
each product's **price**, some **characteristics** (horsepower, sugar content…), and its
**market share** (what fraction of buyers chose it). You want to answer questions like:
*if this product's price rose 10%, how many buyers would leave, and where would they
go?* Those answers drive everything downstream — markups, merger effects, the value of a
new product.

The challenge: you don't see individual choices, only aggregate shares. BLP is the
method for backing out a realistic model of demand from exactly this kind of data.

> **The data, concretely.** In the Nevo cereal demo data, each row is a cereal in a
> market (a city-quarter), with its `shares`, `prices`, `sugar`, and `mushy`. Shares in
> a market sum to *less than 1* — the rest is the "outside option" of not buying. That
> outside option is what makes shares informative about willingness to pay.

---

## 2. Discrete choice and logit

We model each consumer as picking the single option that gives them the most
**utility** — each product, or the outside option. A product's utility is higher if it
has good characteristics and a low price. We never see utility directly; we see the
shares it produces.

The **logit** model is the simplest version: it assumes the random, person-specific part
of utility follows a particular bell-shaped distribution. That assumption gives a famously
clean formula: a product's share is its "attractiveness" divided by the total
attractiveness of all options.

> **`[DEPTH]` The logit shares.** Consumer *i*'s utility for product *j* in market *t* is
> `u_ijt = δ_jt + ε_ijt`, where `δ_jt = x_jt·β − α·p_jt + ξ_jt` is the *mean* utility
> (common to everyone) and `ε_ijt` is an i.i.d. Type-I Extreme Value shock. Integrating
> out `ε` gives the share
>
> `s_jt = exp(δ_jt) / (1 + Σ_k exp(δ_kt))`,
>
> with the `1` representing the outside good (`δ_0t = 0`). Inverting is trivial here:
> `ln(s_jt) − ln(s_0t) = δ_jt`, a linear equation you could almost run as a regression.

---

## 3. Why plain logit fails: IIA

Logit has a fatal flaw for substitution questions, called **IIA** (Independence of
Irrelevant Alternatives). It forces this rule: if a product gets more expensive, its lost
customers spread to all other products *in proportion to their market share* — never mind
whether those products are actually similar.

The textbook absurdity is the **"red bus / blue bus"** problem: if half of commuters take
a car and half take a red bus, logit predicts that introducing an identical *blue* bus
steals equally from the car and the red bus — even though everyone knows the blue bus
should poach almost entirely from the red one.

On real data this means a price hike on a sugary kids' cereal "diverts" demand to bran
flakes just because bran flakes are popular. That's wrong, and it makes logit useless for
mergers and counterfactuals.

> **Run it:** `python examples/learn/demo_iia_vs_rc.py`. For the best-selling cereal
> (sugar = 13), plain logit says its closest substitutes average sugar ≈ 4 (it just
> chases market share). That's the IIA problem you can see in numbers.

> **`[DEPTH]` Why.** Under logit the odds ratio `s_jt / s_kt = exp(δ_jt − δ_kt)` does not
> depend on any other product — adding or repricing product *m* leaves it unchanged. The
> cross-price elasticity `∂ ln s_jt / ∂ p_kt = α p_kt s_kt` depends only on *k*, so every
> rival *j* loses the *same percentage* of demand. Substitution is governed by share, not
> similarity.

---

## 4. The fix: random coefficients

BLP's idea: **people differ in what they care about.** Some buyers are very price
sensitive; some love horsepower; some want low-sugar cereal. Instead of one taste for the
whole population, each characteristic gets a *distribution* of tastes across consumers.

Now substitution becomes realistic automatically. A health-conscious cereal buyer, if her
brand gets pricey, switches to *another low-sugar cereal* — because that's what she
values — not to whatever happens to be popular. Aggregate substitution reflects which
products are *similar in the characteristics consumers care about*. That's the whole game.

The price you pay is computational: there's no longer a clean share formula, because you
have to average over the whole distribution of consumer tastes. That average is done
numerically, using a set of simulated consumers ("agents").

> **Run it:** the same demo shows random coefficients send the sugar-13 cereal's customers
> to substitutes averaging sugar ≈ 15 — *similar* products. Problem solved.

> **`[DEPTH]` The model.** Utility becomes `u_ijt = δ_jt + μ_ijt + ε_ijt`, where
> `μ_ijt = Σ_k x_jt^(k) (σ_k ν_ik + π_k d_i)` lets consumer *i*'s taste for characteristic
> *k* vary with an unobserved draw `ν_ik` (scaled by `σ_k`) and observed demographics `d_i`
> (loaded by `π_k`). The share is an integral over the taste distribution,
> `s_jt = ∫ [exp(δ_jt+μ_ijt) / (1 + Σ_k exp(δ_kt+μ_ikt))] dF(ν, d)`,
> approximated by averaging over simulated agents (the `nodes`/`weights` in the agent
> data). `σ` (pyblp's `sigma`) governs unobserved taste spread; `π` (`pi`) ties tastes to
> demographics like income.

---

## 5. Why price needs instruments

Here's the subtlety that makes demand estimation hard. Firms set high prices precisely for
products that have some desirable quality you, the analyst, *can't see* (brand cachet,
shelf position, styling). That unseen quality both **raises price** and **raises demand**.
So a naive look at the data sees high-price products selling well and concludes "people
barely mind price" — exactly backwards. Price is **endogenous**.

The cure is **instruments**: variables that shift a product's price but are unrelated to
its unobserved quality — for example, the product's production costs, or characteristics of
*rival* products (which affect markups but not your product's own quality). Instruments
let us isolate the part of price variation that's "as good as random" and recover the true
price sensitivity.

> **`[DEPTH]` Formally.** The mean utility carries an unobserved demand shock `ξ_jt`, and
> `Cov(p_jt, ξ_jt) ≠ 0`. We need instruments `Z` with `E[ξ_jt | Z_jt] = 0`. Classic
> choices: BLP instruments (sums of rival products' characteristics), Gandhi–Houde
> differentiation instruments, cost shifters, and Hausman instruments (the same product's
> price in other markets). In pyblp these go in `demand_instruments0`, `demand_instruments1`,
> …. `demo_recover_truth.py` identifies the price coefficient off a simulated cost shifter `z`.

---

## 6. How estimation works

Two nested loops. **Inner loop:** for a given guess of the taste-spread parameters, find
the mean-utility level of each product that makes the model's predicted shares exactly
match the observed shares. There's a simple updating rule that's guaranteed to converge to
the answer. **Outer loop:** search over the taste-spread parameters to make the leftover
unexplained demand uncorrelated with the instruments (that's the GMM criterion). When it
can't do better, you've got your estimates.

That's it conceptually: *invert shares → form moments with instruments → minimize → repeat.*

> **`[DEPTH]` The two loops.**
> - **Contraction (inner):** for fixed `(σ, π)`, solve `s(δ; σ, π) = S^observed` for `δ`
>   via the BLP fixed point `δ ← δ + ln S^observed − ln s(δ)`, which is a contraction
>   mapping (guaranteed convergence). pyblp accelerates it with SQUAREM.
> - **GMM (outer):** given `δ`, the structural error is `ξ = δ − (x·β − α p)` (with `β, α`
>   recovered by linear IV). Choose `(σ, π)` to minimize `g(θ)' W g(θ)` where
>   `g(θ) = (1/N) Σ Z_jt ξ_jt(θ)`. Two-step GMM updates the weight matrix `W` for
>   efficiency; optimal instruments push variance toward the efficiency bound.

---

## 7. Reading the results

When you `print(results)`, pyblp shows several blocks. In words:

- **Beta (β)** — average tastes for characteristics and the mean price coefficient. The
  price coefficient should be **negative**.
- **Sigma (σ)** — how much tastes *vary* across consumers. A big sigma on a characteristic
  means people disagree strongly about it — and that's what drives realistic substitution.
- **Pi (π)** — how tastes depend on **demographics** (e.g., price sensitivity falling with
  income). In the car demo, the `1/income` term on price is large and negative: poorer
  buyers are far more price-sensitive.
- **Gamma (γ)** — if you estimated supply, the **marginal-cost** equation.
- Each comes with standard errors; the summary also reports the GMM objective and whether
  the optimizer converged.

> **`[DEPTH]`** `delta` is the vector of mean utilities; `xi` and `omega` are the recovered
> demand- and supply-side structural errors. `sigma` is reported as the Cholesky factor of
> the random-coefficient covariance, so a diagonal `sigma` means independent random
> coefficients.

---

## 8. What you get out

Estimated demand is the means to an end. With `results` you can compute:

- **Elasticities** — how sharply each product's demand responds to its own and rivals'
  prices (`compute_elasticities`).
- **Diversion ratios** — where customers go when a product is removed or repriced
  (`compute_diversion_ratios`) — the heart of merger review.
- **Markups & marginal costs** — implied market power (`compute_markups`, `compute_costs`).
- **Merger / counterfactual simulation** — re-solve for equilibrium prices under new
  ownership and measure the price and **consumer-surplus** effects (`compute_prices`,
  `compute_consumer_surpluses`).

See `references/post-estimation.md` for the code, and `examples/example_blp_supply.py` for
a full demand-and-supply estimation ending in a merger simulation.

---

## Glossary

| Term | Plain meaning |
|---|---|
| **market (`market_ids`)** | A set of products competing for the same buyers (e.g., a city-quarter, or a year). |
| **share (`shares`)** | Fraction of the potential market choosing a product; per market they sum to < 1. |
| **outside good** | The "don't buy / buy something else" option; its share is `1 − Σ inside shares`. |
| **characteristic** | An observed product attribute (price, sugar, horsepower). |
| **logit** | Simplest discrete-choice model; clean but imposes IIA. |
| **IIA** | The unrealistic "substitution follows market share" property of plain logit. |
| **random coefficient (σ, `sigma`)** | Consumer-to-consumer variation in a taste; the core of BLP. |
| **demographic interaction (π, `pi`)** | How tastes depend on observed consumer traits (income, age…). |
| **mean utility (δ, `delta`)** | The part of utility common to all consumers for a product. |
| **structural error (ξ, `xi`)** | Unobserved product quality; the thing that makes price endogenous. |
| **instrument** | A variable that shifts price but is unrelated to ξ; identifies price sensitivity. |
| **agents / nodes / weights** | Simulated consumers used to average over the taste distribution. |
| **contraction mapping** | The inner-loop rule that inverts observed shares into mean utilities. |
| **GMM** | The estimation criterion: make unexplained demand uncorrelated with the instruments. |
| **elasticity** | % change in demand from a 1% price change (own- or cross-price). |
| **markup / Lerner index** | `(price − marginal cost) / price`; a measure of market power. |

---

## FAQ

**Why must shares sum to less than 1 in a market?** Because some consumers buy nothing (the
outside good). If your shares sum to ~1 you've forgotten the outside option — fix the
market-size definition, don't rescale. (See `data-requirements.md`.)

**What does a large `sigma` mean?** Consumers disagree a lot about that characteristic.
That disagreement is exactly what produces realistic, similarity-based substitution. A
`sigma` of zero collapses the model back toward logit.

**Why is the price coefficient sometimes huge (e.g., −30 or −60)?** It depends on the units
of price and shares and on the model; what matters economically is the **elasticities** it
implies (typically own-price elasticities below −1 for differentiated products), not the
raw coefficient.

**Do I always need the supply side?** No. Estimate demand alone unless you want marginal
costs, markups, or efficiency gains — supply adds assumptions (cost form, firm conduct).

**Is BLP just logit with extra steps?** The "extra step" — letting tastes vary across people
— is the entire point: it's what makes substitution realistic and the method worth using.

---

## A suggested learning path

1. Read sections 1–4 above (skip the `[DEPTH]` blocks).
2. Run `python examples/learn/demo_iia_vs_rc.py` and connect it to section 3–4.
3. Read sections 5–6, then run `python examples/learn/demo_recover_truth.py`.
4. Run `python examples/example_rc_logit.py` (a real estimation) and read its output with
   section 7 in hand.
5. Finish with `python examples/example_blp_supply.py` and section 8 (markups + mergers).
6. Curious about the math? Re-read with the `[DEPTH]` blocks, then open
   `references/workflow.md` and `references/api-cheatsheet.md`.

You can also just ask Claude: *"teach me BLP step by step using the demo data,"* and it
will walk you through this with live examples.
