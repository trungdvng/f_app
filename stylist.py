"""The whole journey: plan (AI) -> search -> style (AI) -> check (my rules) -> try again if needed.

Try it:  python stylist.py "Summer wedding, no black, I like light colours"
"""
import os
import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import BadRequestError, OpenAI
from pydantic import BaseModel

from checks import ALSO_AVOID, MAX_COLOURS, NEEDED_SLOTS, NOT_FORMAL, SLOT_TYPES, check_outfit
from search import search

HERE = Path(__file__).parent
load_dotenv(HERE / ".env", override=True)

# Two models, because the free limit of 100 calls a day is counted per model.
PLAN_MODEL = os.getenv("LLM_PLAN_MODEL", "openai/gpt-oss-20b")
STYLE_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"  # must be the same model as in prepare_data.py
PRODUCTS_PER_SLOT = 10
MAX_RETRIES = 2

Slot = Literal["top", "bottom", "shoes", "layer", "belt", "watch", "tie"]
Colour = Literal["black", "white", "grey", "brown", "navy", "burgundy", "blue", "silver"]
ProductType = Literal["Shirts", "Tshirts", "Sweaters", "Sweatshirts", "Jackets", "Blazers", "Trousers", "Jeans",
                      "Shorts", "Formal Shoes", "Casual Shoes", "Sports Shoes", "Belts", "Watches", "Ties"]


# ---------- The exact shape of every AI answer ----------
class SlotSearch(BaseModel):
    slot: Slot
    search_text: str


class Plan(BaseModel):
    occasion: str
    formal: bool
    slots: list[SlotSearch]
    avoid_colours: list[Colour]
    avoid_types: list[ProductType]


class Pick(BaseModel):
    slot: Slot
    product_id: int


class Outfit(BaseModel):
    picks: list[Pick]
    reason: str


# ---------- What we keep, for the app and the evaluation ----------
class Try(BaseModel):
    picks: dict[str, int]
    reason: str
    rules: dict[str, str | None]  # every rule, with its problem or None
    problems: list[str]


class Result(BaseModel):
    request: str
    plan: Plan
    tries: list[Try]
    calls: int
    tokens: int


PLAN_PROMPT = """You plan menswear outfits. Read the request and fill in the fields.
- occasion: a few words.
- formal: true for weddings, galas, funerals, ceremonies and formal job interviews. Otherwise false.
- slots: always top, bottom and shoes. Add layer, belt, watch or tie only when it suits the occasion.
- search_text: 3 to 8 words that describe one product for that slot, with a colour and a style.
  Describe what to look for, never what to avoid: write "grey cotton trousers", not "no black trousers".
  The wardrobe has only these colours: black, white, grey, brown, navy, burgundy, and blue shirts and jeans.
  Never use a colour in search_text that the user wants to avoid. Navy counts as blue.
- avoid_colours: only colours the user does not want. "Only dark colours" means avoid white.
  The wardrobe has no bright colours, so "no bright colours" means avoid nothing.
- avoid_types: only product types the user does not want. Always fill this in when they say "no" to a type:
  "no tie" means Ties, "no jeans" means Jeans.
Leave the avoid lists empty when the user excludes nothing."""

STYLE_PROMPT = f"""You are a menswear stylist. Choose one product for every slot in the list.
Use only product ids from the list of that slot, and fill only slots that have a list. Follow the request and these rules:
- Formal event: nothing from {", ".join(NOT_FORMAL)}, and no big logos or text.
- At most {MAX_COLOURS} main colours in the whole outfit. Every item counts, also the belt, tie and watch.
- Black shoes need a black belt. Brown shoes need a brown belt.
- No colours or product types that the user wants to avoid.
You may leave out a layer, belt, watch or tie when it would break a rule.
Always choose a top, a bottom and shoes, and never refuse. When the request and the rules cannot both be followed,
still give the best outfit you can, break as few rules as possible, and say in the reason what could not be done.
reason: explain the outfit to the user in exactly two short sentences, in British English, without product ids."""


@lru_cache
def get_client():
    return OpenAI(api_key=os.environ["LLM_API_KEY"], timeout=60, max_retries=4,
                  base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"))


@lru_cache
def get_embedder():
    from fastembed import TextEmbedding
    return TextEmbedding(EMBEDDING_MODEL)


@lru_cache
def get_wardrobe():
    """The products and their embeddings, made by prepare_data.py. Row 5 in one is row 5 in the other."""
    return pd.read_csv(HERE / "data" / "products.csv"), np.load(HERE / "data" / "embeddings.npy")


def ask(model, messages, answer_shape):
    """Send one question to the AI. Returns the answer in the given shape, and the number of tokens used."""
    for attempt in range(2):
        try:
            reply = get_client().chat.completions.parse(
                model=model, messages=messages, response_format=answer_shape, reasoning_effort="low")
            return reply.choices[0].message.parsed, reply.usage.total_tokens
        except BadRequestError:  # sometimes the answer does not fit the shape: ask once more
            if attempt == 1:
                raise


def make_plan(request):
    """AI step 1: turn the request into an occasion, slots with a search text, and things to avoid."""
    plan, tokens = ask(PLAN_MODEL, [{"role": "system", "content": PLAN_PROMPT},
                                    {"role": "user", "content": request}], Plan)
    slots = {s.slot: s for s in plan.slots}  # one search per slot
    for slot in NEEDED_SLOTS:
        if slot not in slots:
            slots[slot] = SlotSearch(slot=slot, search_text=f"{slot} for {plan.occasion}")
    plan.slots = list(slots.values())
    avoid = [main for colour in plan.avoid_colours for main in ALSO_AVOID.get(colour, [colour])]
    plan.avoid_colours = list(dict.fromkeys(avoid))  # "blue" becomes "blue, navy", without doubles
    return plan, tokens


def find_products(plan, only_allowed=False):
    """For every slot, find the closest products of the right type. Returns slot -> list of products.

    only_allowed: leave out everything that the occasion or the user does not allow. Used after a broken rule.
    """
    products, vectors = get_wardrobe()
    banned_types = plan.avoid_types + (NOT_FORMAL if plan.formal else [])
    allowed = ~products.type.isin(banned_types) & ~products.main_colour.isin(plan.avoid_colours)
    queries = list(get_embedder().embed([s.search_text for s in plan.slots]))
    found = {}
    for wanted, query in zip(plan.slots, queries):
        right_type = products.type.isin(SLOT_TYPES[wanted.slot])
        rows = np.flatnonzero(right_type & allowed) if only_allowed else np.flatnonzero(right_type)
        if len(rows) == 0:  # the request contradicts the rules, so nothing is allowed: show the normal results
            rows = np.flatnonzero(right_type)
        best, _ = search(query, vectors[rows], PRODUCTS_PER_SLOT)
        found[wanted.slot] = products.iloc[rows[best]].to_dict("records")
    return found


def describe(request, plan, found):
    """Write the request and the found products as text for the AI."""
    lines = [f"Request: {request}", f"Occasion: {plan.occasion}. Formal event: {'yes' if plan.formal else 'no'}.",
             f"Avoid colours: {', '.join(plan.avoid_colours) or 'none'}. "
             f"Avoid types: {', '.join(plan.avoid_types) or 'none'}."]
    for slot, items in found.items():
        lines.append(f"\n{slot.upper()} (id | name | type | main colour)")
        lines += [f"{p['id']} | {p['name']} | {p['type']} | {p['main_colour']}" for p in items]
    return "\n".join(lines)


def make_outfit(request):
    """Run all steps. When a rule fails, tell the AI exactly what is wrong and search again. At most two retries."""
    plan, tokens = make_plan(request)
    found = find_products(plan)
    found_by_id = {p["id"]: p for items in found.values() for p in items}
    messages = [{"role": "system", "content": STYLE_PROMPT},
                {"role": "user", "content": describe(request, plan, found)}]
    tries = []
    for _ in range(1 + MAX_RETRIES):
        outfit, used = ask(STYLE_MODEL, messages, Outfit)
        tokens += used
        picks = {p.slot: p.product_id for p in outfit.picks}
        rules = check_outfit(picks, found_by_id, plan.formal, plan.avoid_colours, plan.avoid_types)
        problems = [problem for problem in rules.values() if problem]
        tries.append(Try(picks=picks, reason=outfit.reason, rules=rules, problems=problems))
        if not problems:
            break
        found = find_products(plan, only_allowed=True)
        found_by_id.update({p["id"]: p for items in found.values() for p in items})
        messages = [{"role": "system", "content": STYLE_PROMPT},
                    {"role": "user", "content": describe(request, plan, found)},
                    {"role": "assistant", "content": outfit.model_dump_json()},
                    {"role": "user", "content": "The checker found these problems:\n- " + "\n- ".join(problems)
                     + "\nFix them with products from the new lists above. Keep the items that are fine."}]
    return Result(request=request, plan=plan, tries=tries, calls=1 + len(tries), tokens=tokens)


if __name__ == "__main__":
    result = make_outfit(" ".join(sys.argv[1:]) or "Summer wedding, no black, I like light colours")
    names = get_wardrobe()[0].set_index("id")
    print("PLAN:", result.plan.model_dump())
    for number, attempt in enumerate(result.tries, 1):
        print(f"\nTRY {number}")
        for slot, product_id in attempt.picks.items():
            known = product_id in names.index
            print(f"  {slot:7}", f"{names.name[product_id]} [{names.main_colour[product_id]}]" if known else product_id)
        print("  reason:", attempt.reason, "\n  problems:", attempt.problems or "none")
    print(f"\n{result.calls} calls, {result.tokens} tokens")
