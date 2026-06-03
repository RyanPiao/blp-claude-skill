#!/usr/bin/env python
"""Verify the pyblp environment and locate the bundled demo data.

Run this first, after installing requirements:

    python scripts/setup_check.py

It confirms imports work, prints versions, checks that the demo datasets are
reachable, and runs a tiny plain-logit estimation as a smoke test.
"""
import sys


def main() -> int:
    print("BLP skill — environment check")
    print("-" * 40)

    # 1) Python version (pyblp is most reliable on 3.9–3.12)
    v = sys.version_info
    print(f"Python: {v.major}.{v.minor}.{v.micro}")
    if v < (3, 9):
        print("  ! pyblp needs Python >= 3.9.")
    elif v >= (3, 13):
        print("  ! Python >= 3.13 is newer than pyblp targets; if anything fails, "
              "use a 3.12 venv (see references/troubleshooting.md).")

    # 2) Imports
    try:
        import numpy as np
        import pandas as pd
        import pyblp
    except Exception as exc:  # pragma: no cover - environment dependent
        print(f"\nFAIL: could not import a dependency: {exc}")
        print("Fix: pip install -r requirements.txt   (and see references/troubleshooting.md)")
        return 1
    print(f"pyblp:  {pyblp.__version__}")
    print(f"numpy:  {np.__version__}")
    print(f"pandas: {pd.__version__}")

    # 3) Demo data reachable
    print("\nDemo data:")
    locations = {
        "Nevo products": pyblp.data.NEVO_PRODUCTS_LOCATION,
        "Nevo agents":   pyblp.data.NEVO_AGENTS_LOCATION,
        "BLP products":  pyblp.data.BLP_PRODUCTS_LOCATION,
        "BLP agents":    pyblp.data.BLP_AGENTS_LOCATION,
    }
    try:
        for name, loc in locations.items():
            df = pd.read_csv(loc)
            print(f"  {name:14s} {df.shape[0]:>5d} rows  x {df.shape[1]:>2d} cols")
    except Exception as exc:  # pragma: no cover
        print(f"\nFAIL: could not read demo data: {exc}")
        return 1

    # 4) Smoke test: plain logit on the Nevo data (price coef should be ~ -30)
    print("\nSmoke test (plain logit on Nevo cereal data):")
    pyblp.options.verbose = False
    try:
        products = pd.read_csv(pyblp.data.NEVO_PRODUCTS_LOCATION)
        results = pyblp.Problem(
            pyblp.Formulation("prices", absorb="C(product_ids)"), products
        ).solve()
        coef = results.beta[0, 0]
        se = results.beta_se[0, 0]
        print(f"  price coefficient = {coef:.4f} (se {se:.4f})  [expected ~ -30.0]")
    except Exception as exc:  # pragma: no cover
        print(f"\nFAIL: estimation errored: {exc}")
        return 1

    print("\nPASS — environment is ready. Try:")
    print("  python examples/example_rc_logit.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
