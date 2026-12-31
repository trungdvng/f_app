"""The whole journey: plan (AI) -> search -> three outfits (AI) -> check (my rules) -> try again if needed.

Try it:  python stylist.py "Summer wedding, no black, I like light colours"
"""
import os
import re
import sys
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from openai import BadRequestError, OpenAI, RateLimitError
from pydantic import BaseModel, ValidationError

from checks import ALSO_AVOID, MAX_COLOURS, NEEDED_SLOTS, NOT_FORMAL, SLOT_TYPES, check_outfit
from search import search

HERE = Path(__file__).parent
load_dotenv(HERE / ".env", override=True)

# Two models, because the free limit of 100 calls a day is counted per model.
PLAN_MODEL = os.getenv("LLM_PLAN_MODEL", "openai/gpt-oss-20b")
STYLE_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"  # must be the same model as in prepare_data.py
PRODUCTS_PER_SEARCH = 4  # with three searches per slot, the AI can choose from about 12 products
MAX_RETRIES = 2
NAMES = ["First", "Second", "Third"]

Slot = Literal["top", "bottom", "shoes", "layer", "belt", "watch", "tie"]
Colour = Literal["black", "white", "grey", "brown", "navy", "burgundy", "blue", "silver"]
ProductType = Literal["Shirts", "Tshirts", "Sweaters", "Sweatshirts", "Jackets", "Blazers", "Trousers", "Jeans",
                      "Shorts", "Formal Shoes", "Casual Shoes", "Sports Shoes", "Belts", "Watches", "Ties"]


# ---------- The exact shape of every AI answer ----------
class SlotSearch(BaseModel):
    slot: Slot
    search_texts: list[str]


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
    style: str
    picks: list[Pick]
    reason: str


class ThreeOutfits(BaseModel):
    first: Outfit
    second: Outfit
    third: Outfit


# ---------- What we keep, for the app and the evaluation ----------
class Try(BaseModel):
    style: str
    picks: dict[str, int]
    reason: str
    rules: dict[str, str | None]  # every rule, with its problem or None
    problems: list[str]


class Result(BaseModel):
    request: str
    plan: Plan
    outfits: list[list[Try]]  # three outfits, each with all its tries: the last try is the one we show
    calls: int
    tokens: int
    missing_colours: list[str] = []  # colours the user asked for that are not in the wardrobe
    style_model: str = STYLE_MODEL


PLAN_PROMPT = """You plan menswear outfits. Read the request and fill in the fields.
- occasion: a few words.
- formal: true for weddings, galas, funerals, ceremonies and formal job interviews. Otherwise false.
- slots: always top, bottom and shoes. Add layer, belt, watch or tie only when it suits the occasion.
- search_texts: exactly three texts for every slot, because we make three different outfits. Each text has 3 to 8 words
  and describes one product for that slot, with a colour and a style. Use a different colour or style in each text.
  Describe what to look for, never what to avoid: write "grey cotton trousers", not "no black trousers".
  The wardrobe has only these colours: black, white, grey, brown, navy, burgundy, and blue shirts and jeans.
  Never use a colour in search_texts that the user wants to avoid. Navy counts as blue.
- avoid_colours: only colours the user does not want. "Only dark colours" means avoid white.
  The wardrobe has no bright colours, so "no bright colours" means avoid nothing.
- avoid_types: only product types the user does not want. Always fill this in when they say "no" to a type:
  "no tie" means Ties, "no jeans" means Jeans.
Leave the avoid lists empty when the user excludes nothing."""

STYLE_PROMPT = f"""You are a menswear stylist. Make three outfits for the request: first, second and third.
The outfits must be clearly different. Never use the same product id in two outfits, also not for shoes or belts,
and vary the colours.
In each outfit, choose one product for every slot in the list. Use only product ids from the list of that slot, and fill only slots that have a list. Follow the request and these rules:
- Formal event: nothing from {", ".join(NOT_FORMAL)}, and no big logos or text.
- At most {MAX_COLOURS} main colours in one outfit. Every item counts, also the belt, tie and watch.
- Black shoes need a black belt. Brown shoes need a brown belt.
- No colours or product types that the user wants to avoid.
You may leave out a layer, belt, watch or tie when it would break a rule.
Always choose a top, a bottom and shoes, and never refuse. When the request and the rules cannot both be followed,
still give the best outfit you can, break as few rules as possible, and say in the reason what could not be done.
style: one or two words for the look, such as Classic or Relaxed, different for each outfit.
reason: explain the outfit to the user in one sentence of at most 25 words, in British English, without product ids."""

# Colours that are not in my wardrobe, with the closest colour that is.
CLOSEST_COLOUR = {
    "pink": "burgundy", "red": "burgundy", "purple": "burgundy", "violet": "burgundy", "lilac": "burgundy",
    "lavender": "burgundy", "magenta": "burgundy", "fuchsia": "burgundy", "coral": "burgundy", "salmon": "burgundy",
    "orange": "brown", "mustard": "brown", "olive": "brown", "beige": "brown", "tan": "brown", "camel": "brown",
    "khaki": "brown", "yellow": "white", "cream": "white", "ivory": "white", "green": "navy", "teal": "navy",
    "turquoise": "blue", "gold": "silver",
}
NOT_A_WISH = r"\bred (?:carpet|wine)\b"  # "red carpet event" does not ask for red clothes
NO_WORDS = ["no", "not", "without", "avoid", "never", "hate", "dislike", "don't"]
SKIP_WORDS = ["any", "or", "and", "too", "much", "bright", "light", "dark", "wear", "like", "love", "want",
              "black", "white", "grey", "gray", "brown", "navy", "burgundy", "blue", "silver", *CLOSEST_COLOUR]


def find_missing_colours(request):
    """Colours the user wants that I do not have. "Picnic, pink" gives pink, "no pink" gives nothing."""
    text = re.sub(NOT_A_WISH, " ", request.lower().replace("’", "'"))
    words = re.findall(r"[a-z']+", text)
    missing = []
    for position, word in enumerate(words):
        if word not in CLOSEST_COLOUR or word in missing:
            continue
        before = [w for w in words[:position] if w not in SKIP_WORDS]
        if not before or before[-1] not in NO_WORDS:  # the last real word before the colour
            missing.append(word)
    return missing


def with_closest_colours(request, missing):
    """Tell the AI which colour to use instead. A request without missing colours stays exactly the same."""
    notes = [f"There is no {colour} in the wardrobe: use {CLOSEST_COLOUR[colour]} for one item instead."
             for colour in missing]
    return " ".join([request, *notes])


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
        except (BadRequestError, ValidationError):  # sometimes the answer does not fit the shape: ask once more
            if attempt == 1:
                raise


def make_plan(request):
    """AI step 1: turn the request into an occasion, slots with a search text, and things to avoid."""
    plan, tokens = ask(PLAN_MODEL, [{"role": "system", "content": PLAN_PROMPT},
                                    {"role": "user", "content": request}], Plan)
    slots = {s.slot: s for s in plan.slots}  # one search per slot
    for slot in NEEDED_SLOTS:
        if slot not in slots:
            slots[slot] = SlotSearch(slot=slot, search_texts=[f"{slot} for {plan.occasion}"])
    plan.slots = list(slots.values())
    avoid = [main for colour in plan.avoid_colours for main in ALSO_AVOID.get(colour, [colour])]
    plan.avoid_colours = list(dict.fromkeys(avoid))  # "blue" becomes "blue, navy", without doubles
    if plan.formal:  # "only sports shoes" may not forbid every shoe that my rules allow: then my rules win
        for slot in NEEDED_SLOTS:
            formal_types = set(SLOT_TYPES[slot]) - set(NOT_FORMAL)
            if formal_types <= set(plan.avoid_types):
                plan.avoid_types = [t for t in plan.avoid_types if t not in formal_types]
    return plan, tokens


def find_products(plan, only_allowed=False):
    """For every search text, find the closest products of the right type. Returns slot -> list of products.

    only_allowed: leave out everything that the occasion or the user does not allow. Used after a broken rule.
    """
    products, vectors = get_wardrobe()
    banned_types = plan.avoid_types + (NOT_FORMAL if plan.formal else [])
    allowed = ~products.type.isin(banned_types) & ~products.main_colour.isin(plan.avoid_colours)
    found = {}
    for wanted in plan.slots:
        right_type = products.type.isin(SLOT_TYPES[wanted.slot])
        rows = np.flatnonzero(right_type & allowed) if only_allowed else np.flatnonzero(right_type)
        if len(rows) == 0:  # the request contradicts the rules, so nothing is allowed: show the normal results
            rows = np.flatnonzero(right_type)
        best = []
        for query in get_embedder().embed(wanted.search_texts):
            best += [row for row in rows[search(query, vectors[rows], PRODUCTS_PER_SEARCH)[0]] if row not in best]
        found[wanted.slot] = products.iloc[best].to_dict("records")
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


def make_outfits(request):
    """Run all steps and make three outfits. When an outfit breaks a rule, tell the AI exactly what is wrong,
    search again and replace only that outfit. At most two retries."""
    missing = find_missing_colours(request)
    question = with_closest_colours(request, missing)
    plan, tokens = make_plan(question)
    found = find_products(plan)
    found_by_id = {p["id"]: p for items in found.values() for p in items}
    messages = [{"role": "system", "content": STYLE_PROMPT},
                {"role": "user", "content": describe(question, plan, found)}]
    outfits = [[], [], []]  # the tries of the first, second and third outfit
    broken = [0, 1, 2]  # the outfits that still need a good try
    calls, model = 1, STYLE_MODEL
    for _ in range(1 + MAX_RETRIES):
        try:
            answer, used = ask(model, messages, ThreeOutfits)
        except RateLimitError:  # no free calls left today for the big model: the small one has its own limit
            model = PLAN_MODEL
            answer, used = ask(model, messages, ThreeOutfits)
        calls, tokens = calls + 1, tokens + used
        new = [answer.first, answer.second, answer.third]
        for number in broken:
            picks = {p.slot: p.product_id for p in new[number].picks}
            used = {i for n, tries in enumerate(outfits) if n != number and tries for i in tries[-1].picks.values()}
            rules = check_outfit(picks, found_by_id, plan.formal, plan.avoid_colours, plan.avoid_types, used)
            problems = [problem for problem in rules.values() if problem]
            outfits[number].append(Try(style=new[number].style, picks=picks, reason=new[number].reason,
                                       rules=rules, problems=problems))
        broken = [number for number in broken if outfits[number][-1].problems]
        if not broken:
            break
        found = find_products(plan, only_allowed=True)
        found_by_id.update({p["id"]: p for items in found.values() for p in items})
        problems = [f"- {NAMES[number]} outfit: {problem}"
                    for number in broken for problem in outfits[number][-1].problems]
        messages = [{"role": "system", "content": STYLE_PROMPT},
                    {"role": "user", "content": describe(question, plan, found)},
                    {"role": "assistant", "content": answer.model_dump_json()},
                    {"role": "user", "content": "The checker found these problems:\n" + "\n".join(problems)
                     + "\nFix them with other products from the new lists above, keep the other products the same, "
                     "and write a new reason that fits the new products."}]
    return Result(request=request, plan=plan, outfits=outfits, calls=calls, tokens=tokens, missing_colours=missing,
                  style_model=model)


if __name__ == "__main__":
    result = make_outfits(" ".join(sys.argv[1:]) or "Summer wedding, no black, I like light colours")
    names = get_wardrobe()[0].set_index("id")
    print("PLAN:", result.plan.model_dump())
    for name, tries in zip(NAMES, result.outfits):
        for number, attempt in enumerate(tries, 1):
            print(f"\n{name.upper()} OUTFIT, {attempt.style}, try {number}")
            for slot, product_id in attempt.picks.items():
                known = product_id in names.index
                text = f"{names.name[product_id]} [{names.main_colour[product_id]}]" if known else product_id
                print(f"  {slot:7}", text)
            print("  reason:", attempt.reason, "\n  problems:", attempt.problems or "none")
    print(f"\n{result.calls} calls, {result.tokens} tokens")
