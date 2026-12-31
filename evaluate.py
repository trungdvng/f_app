"""Run all test requests once and save the results.

    python evaluate.py            all requests
    python evaluate.py 2 7 14     only the requests with these ids

It saves after every request. If it stops halfway (for example at the daily limit), run it again to continue.
"""
import json
import sys
import time
from pathlib import Path

import pandas as pd
from openai import RateLimitError

from stylist import make_outfits

HERE = Path(__file__).parent
FULL_RESULTS = HERE / "data" / "evaluation.json"  # everything, also used for the example outfits in the app
TABLE = HERE / "evaluation.csv"
TOKENS_PER_MINUTE = 8000  # Groq's free limit


def run(ids):
    """Run the requests with these ids that have no saved result yet. No ids means all requests."""
    done = json.loads(FULL_RESULTS.read_text()) if FULL_RESULTS.exists() else {}
    for row in pd.read_csv(HERE / "requests.csv").itertuples():
        if row.request in done or (ids and row.id not in ids):
            continue
        start = time.time()
        try:
            result = make_outfits(row.request)
        except RateLimitError as error:
            print("Stopped at the Groq limit. Run this again later to continue.", error)
            break
        done[row.request] = result.model_dump()
        FULL_RESULTS.write_text(json.dumps(done, indent=1, ensure_ascii=False))
        print(f"{row.id:>2} tries: {[len(tries) for tries in result.outfits]}  "
              f"problems left: {sum(len(tries[-1].problems) for tries in result.outfits)}  {row.request}", flush=True)
        time.sleep(max(0, result.tokens / TOKENS_PER_MINUTE * 60 - (time.time() - start)))
    return done


def make_table(done):
    """One row per outfit: what happened on the first try and at the end."""
    rows = []
    for row in pd.read_csv(HERE / "requests.csv").itertuples():
        if row.request not in done:
            continue
        result = done[row.request]
        for number, tries in enumerate(result["outfits"], 1):
            first, last = tries[0], tries[-1]
            rows.append({"id": row.id, "kind": row.kind, "request": row.request, "outfit": number,
                         "first_try_ok": not first["problems"], "final_ok": not last["problems"], "tries": len(tries),
                         "calls_for_request": result["calls"], "tokens_for_request": result["tokens"],
                         "style_model": result["style_model"],
                         "first_problems": " ".join(first["problems"]), "final_problems": " ".join(last["problems"])})
    return pd.DataFrame(rows)


def print_summary(table):
    requests = table.drop_duplicates("id")
    print(f"\nRequests: {len(requests)}, outfits: {len(table)}")
    print(f"Outfits that broke a rule on the first try: {(~table.first_try_ok).sum()}")
    print(f"Outfits that still broke a rule at the end: {(~table.final_ok).sum()}")
    print(f"Average number of tries per outfit:         {table.tries.mean():.2f}")
    print(f"AI calls: {requests.calls_for_request.sum()}, tokens: {requests.tokens_for_request.sum()}, "
          "cost: 0 (free Groq plan)")
    by_kind = table.groupby("kind", sort=False).agg(outfits=("id", "size"), first_try_ok=("first_try_ok", "sum"),
                                                    final_ok=("final_ok", "sum"), average_tries=("tries", "mean"))
    print("\n" + by_kind.round(2).to_string())


if __name__ == "__main__":
    results = make_table(run([int(number) for number in sys.argv[1:]]))
    results.to_csv(TABLE, index=False)
    print_summary(results)
