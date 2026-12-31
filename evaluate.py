"""Run all test requests once and save the results.

    python evaluate.py

It saves after every request. If it stops halfway (for example at the daily limit), run it again to continue.
"""
import json
import time
from pathlib import Path

import pandas as pd
from openai import RateLimitError

from stylist import make_outfit

HERE = Path(__file__).parent
FULL_RESULTS = HERE / "data" / "evaluation.json"  # everything, also used for the example outfits in the app
TABLE = HERE / "evaluation.csv"
TOKENS_PER_MINUTE = 8000  # Groq's free limit


def run_all():
    """Run every request that has no saved result yet."""
    done = json.loads(FULL_RESULTS.read_text()) if FULL_RESULTS.exists() else {}
    for row in pd.read_csv(HERE / "requests.csv").itertuples():
        if row.request in done:
            continue
        start = time.time()
        try:
            result = make_outfit(row.request)
        except RateLimitError as error:
            print("Stopped at the Groq limit. Run this again later to continue.", error)
            break
        done[row.request] = result.model_dump()
        FULL_RESULTS.write_text(json.dumps(done, indent=1, ensure_ascii=False))
        print(f"{row.id:>2} tries: {len(result.tries)}  problems left: {len(result.tries[-1].problems)}  {row.request}",
              flush=True)
        time.sleep(max(0, result.tokens / TOKENS_PER_MINUTE * 60 - (time.time() - start)))
    return done


def make_table(done):
    """One row per request: what happened on the first try and at the end."""
    rows = []
    for row in pd.read_csv(HERE / "requests.csv").itertuples():
        if row.request not in done:
            continue
        result = done[row.request]
        first, last = result["tries"][0], result["tries"][-1]
        rows.append({"id": row.id, "kind": row.kind, "request": row.request,
                     "first_try_ok": not first["problems"], "final_ok": not last["problems"],
                     "tries": len(result["tries"]), "calls": result["calls"], "tokens": result["tokens"],
                     "first_problems": " ".join(first["problems"]), "final_problems": " ".join(last["problems"])})
    return pd.DataFrame(rows)


def print_summary(table):
    print(f"\nRequests: {len(table)}")
    print(f"Broke at least one rule on the first try: {(~table.first_try_ok).sum()}")
    print(f"Still broke a rule at the end:            {(~table.final_ok).sum()}")
    print(f"Average number of tries:                  {table.tries.mean():.2f}")
    print(f"AI calls: {table.calls.sum()}, tokens: {table.tokens.sum()}, cost: 0 (free Groq plan)")
    by_kind = table.groupby("kind", sort=False).agg(requests=("id", "size"), first_try_ok=("first_try_ok", "sum"),
                                                    final_ok=("final_ok", "sum"), average_tries=("tries", "mean"))
    print("\n" + by_kind.round(2).to_string())


if __name__ == "__main__":
    results = make_table(run_all())
    results.to_csv(TABLE, index=False)
    print_summary(results)
