#!/usr/bin/env python
"""Validate a dataset for BLP estimation before you build a Problem.

Usage:
    python scripts/inspect_data.py PRODUCTS.csv [AGENTS.csv]

Checks the required columns, the shares/outside-good rule, instrument naming, and
(optionally) the agent data, then prints a readiness report. It does not estimate
anything — it just tells you whether pyblp will accept the data and what's missing.
"""
import sys
import pandas as pd


def _count_prefixed(columns, prefix: str) -> int:
    return sum(str(c).startswith(prefix) and str(c)[len(prefix):].isdigit() for c in columns)


def check_products(path: str) -> bool:
    print(f"\n=== product data: {path} ===")
    df = pd.read_csv(path)
    cols = list(df.columns)
    print(f"rows: {len(df)}   columns: {len(cols)}")
    ok = True

    # Required columns
    for col in ("market_ids", "shares", "prices"):
        if col in cols:
            print(f"  [ok]  {col}")
        else:
            print(f"  [!!]  MISSING required column: {col}")
            ok = False

    # Shares rule: in (0,1) and sum to < 1 per market
    if {"market_ids", "shares"} <= set(cols):
        s = df["shares"]
        if s.min() <= 0 or s.max() >= 1:
            print(f"  [!!]  shares out of (0,1): min={s.min():.4g}, max={s.max():.4g}")
            ok = False
        sums = df.groupby("market_ids")["shares"].sum()
        n_bad = int((sums >= 1).sum())
        if n_bad:
            print(f"  [!!]  {n_bad} market(s) have shares summing to >= 1 "
                  f"(max {sums.max():.4f}). Did you omit the outside good?")
            ok = False
        else:
            print(f"  [ok]  shares sum to < 1 in all {sums.size} markets "
                  f"(max {sums.max():.4f}); outside-good share present")
        print(f"        markets: {df['market_ids'].nunique()}, "
              f"avg products/market: {len(df) / df['market_ids'].nunique():.1f}")

    # Instruments
    n_demand_iv = _count_prefixed(cols, "demand_instruments")
    n_supply_iv = _count_prefixed(cols, "supply_instruments")
    if n_demand_iv:
        print(f"  [ok]  {n_demand_iv} demand_instruments* column(s)")
    else:
        print("  [!!]  no demand_instruments0.. columns — prices are endogenous and need IVs "
              "(see references/data-requirements.md)")
        ok = False
    print(f"  [..]  {n_supply_iv} supply_instruments* column(s) "
          f"({'supply side possible' if n_supply_iv else 'demand only'})")

    # Optional but useful
    for col, why in (("firm_ids", "costs/markups/mergers"),
                     ("nesting_ids", "nested logit"),
                     ("clustering_ids", "clustered SEs"),
                     ("product_ids", "product fixed effects")):
        print(f"  [..]  {col}: {'present' if col in cols else 'absent'}  ({why})")

    return ok


def check_agents(path: str) -> bool:
    print(f"\n=== agent data: {path} ===")
    df = pd.read_csv(path)
    cols = list(df.columns)
    print(f"rows: {len(df)}   columns: {len(cols)}")
    ok = True

    if "market_ids" in cols:
        print(f"  [ok]  market_ids ({df['market_ids'].nunique()} markets)")
    else:
        print("  [!!]  MISSING market_ids")
        ok = False

    n_nodes = _count_prefixed(cols, "nodes")
    if n_nodes:
        print(f"  [ok]  {n_nodes} integration node column(s) -> up to {n_nodes} random coefficients")
    else:
        print("  [..]  no nodes* columns — pass a pyblp.Integration to Problem() to build them")

    if "weights" in cols:
        sums = df.groupby("market_ids")["weights"].sum() if "market_ids" in cols else None
        note = f" (per-market sums ~{sums.mean():.3f})" if sums is not None else ""
        print(f"  [ok]  weights present{note}")
    else:
        print("  [..]  no weights column — required alongside manual nodes")

    demographics = [c for c in cols if c not in {"market_ids", "weights"} and not str(c).startswith("nodes")]
    print(f"  [..]  candidate demographics: {demographics if demographics else 'none'}")
    return ok


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    ok = check_products(sys.argv[1])
    if len(sys.argv) >= 3:
        ok = check_agents(sys.argv[2]) and ok
    print("\n" + ("READY: pyblp should accept this data." if ok
                  else "NOT READY: fix the [!!] items above first."))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
