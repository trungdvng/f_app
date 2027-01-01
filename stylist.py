"""The whole journey: plan (AI) -> search -> two outfits (AI) -> check (my rules) -> try again if needed.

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

from checks import (ALSO_AVOID, EVERYDAY, FORMAL_EVENT, MAX_COLOURS, NEEDED_SLOTS, NOT_FORMAL, SLOT_TYPES, STYLES,
                    WEDDING_COLOURS, check_outfit, easiest_swap)
from search import search

HERE = Path(__file__).parent
load_dotenv(HERE / ".env", override=True)

# All free. The limit of 100 calls a day is counted per model, so when one is used up, the next one takes over.
MODELS = ["qwen/qwen3.8-27b", "openai/gpt-oss-120b", "openai/gpt-oss-20b"]
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"  # must be the same model as in prepare_data.py
PRODUCTS_PER_SEARCH = 8
MAX_RETRIES = 4

Slot = Literal["top", "bottom", "shoes", "layer", "belt", "watch", "tie"]
Colour = Literal["black", "white", "grey", "brown", "navy", "burgundy", "blue", "silver"]
ProductType = Literal["Shirts", "Tshirts", "Sweaters", "Sweatshirts", "Jackets", "Blazers", "Trousers", "Jeans",
                      "Shorts", "Formal Shoes", "Casual Shoes", "Sports Shoes", "Belts", "Watches", "Ties"]


# ---------- The exact shape of every AI answer ----------
class SearchTexts(BaseModel):
    """What to search for in each slot. An empty text means: not needed."""
    top: str
    bottom: str
    shoes: str
    layer: str
    belt: str
    watch: str
    tie: str


class Plan(BaseModel):
    occasion: str
    formal: bool
    smart: SearchTexts
    casual: SearchTexts
    wanted_colours: list[Colour]
    wanted_types: list[ProductType]
    avoid_colours: list[Colour]
    avoid_types: list[ProductType]


class Pick(BaseModel):
    slot: Slot
    product_id: int


class Outfit(BaseModel):
    picks: list[Pick]
    reason: str


class TwoOutfits(BaseModel):
    smart: Outfit
    casual: Outfit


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
    outfits: list[list[Try]]  # smart and casual, each with all its tries: the last try is the one we show
    calls: int
    tokens: int
    missing_colours: list[str] = []  # colours the user asked for that are not in the wardrobe
    refused_types: list[str] = []  # types the user asked for that my rules do not allow at a formal event
    models: list[str] = []


PLAN_PROMPT = """You plan menswear outfits. Read the request and fill in the fields. We make two outfits: smart and casual.
- occasion: a few words.
- formal: true for weddings, galas, funerals, ceremonies and formal job interviews. Otherwise false.
- smart: what to search for, one search text for each slot. Normally: top (a shirt), bottom (trousers), shoes (leather),
  belt. When formal is true: layer (a blazer), top (a shirt), tie, bottom (trousers), shoes (leather).
- casual: the same, but the top must have another colour than the smart top. Normally: top (always a T-shirt, polo,
  sweater or sweatshirt, never a shirt), bottom (jeans, or shorts
  in hot weather), shoes (sneakers or casual shoes), watch. When formal is true: top (a shirt), bottom (trousers),
  shoes (leather), watch.
- Fill in layer also for cold or rainy weather, and any other slot when the user asks for it. Leave the rest empty: "".
- A search text has 3 to 8 words and describes one product, with a colour and a style that suit the occasion.
  Describe what to look for, never what to avoid: write "grey cotton trousers",
  not "no black trousers". The wardrobe has only these colours: black, white, grey, brown, navy, burgundy, and blue
  shirts and jeans. For a wedding use only black, grey and navy, unless the user asks for other colours.
  Never use a colour that the user wants to avoid. Navy counts as blue.
- wanted_colours: only colours the user clearly asks for. "Light colours" means white, grey, blue and silver.
- wanted_types: only product types the user clearly asks to wear. "I want to wear sports shoes" means Sports Shoes.
  For sport, fill in Tshirts, Shorts and Sports Shoes.
- avoid_colours: only colours the user does not want. "Only dark colours" means avoid white.
  The wardrobe has no bright colours, so "no bright colours" means avoid nothing.
- avoid_types: only product types the user does not want. Always fill this in when they say "no" to a type:
  "no tie" means Ties, "no jeans" means Jeans.
Leave the wanted and avoid lists empty when the user does not mention any colour or type."""

STYLE_PROMPT = f"""You are a menswear stylist. Make two outfits for the request: one smart and one casual.
A person must see the difference at once: never use a product in both outfits, and never give both tops the same colour.
In each outfit, choose one product for every slot in its list. Use only product ids from the list of that slot,
and fill only slots that have a list. Follow the request and these rules:
- Formal event: nothing from {", ".join(NOT_FORMAL)}, and no big logos or text.
- Wedding: only the allowed colours, for every item.
- At most {MAX_COLOURS} main colours in one outfit. Every item counts, also the belt, tie and watch.
- Black shoes need a black belt. Brown shoes need a brown belt.
- No colours or product types that the user wants to avoid.
You may leave out a belt or watch when it would break a rule. A blazer and tie in the list must be used.
Always choose a top, a bottom and shoes, and never refuse.
reason: explain the outfit to the user in one sentence of at most 25 words, in British English, without product ids.
Describe only the products you chose, and only the occasion of the request."""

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


def wants_colourful(request):
    """True for "something colourful", False for "not too colourful"."""
    parts = re.split(r"\bcolou?rful\b", request.lower().replace("’", "'"))
    if len(parts) == 1:
        return False
    same_part = re.split(r"[,.;:!?]", parts[0])[-1]  # in "no black, colourful please" the "no" is about black
    before = [w for w in re.findall(r"[a-z']+", same_part) if w not in SKIP_WORDS + ["very", "so", "anything"]]
    return not before or before[-1] not in NO_WORDS + ["nothing", "less"]


def with_closest_colours(request, missing):
    """Tell the AI which colour to use instead. A request without missing colours stays exactly the same."""
    notes = [f"There is no {colour} in the wardrobe: use {CLOSEST_COLOUR[colour]} for one item instead."
             for colour in missing]
    return " ".join([request, *notes])


@lru_cache
def get_client():
    return OpenAI(api_key=os.environ["LLM_API_KEY"], timeout=60, max_retries=1,
                  base_url=os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1"))


@lru_cache
def get_embedder():
    from fastembed import TextEmbedding
    return TextEmbedding(EMBEDDING_MODEL)


@lru_cache
def get_wardrobe():
    """The products and their embeddings, made by prepare_data.py. Row 5 in one is row 5 in the other."""
    return pd.read_csv(HERE / "data" / "products.csv"), np.load(HERE / "data" / "embeddings.npy")


def is_busy(error):
    """True for the limit per minute, which is over soon. False for the limit per day and for all other errors."""
    return isinstance(error, RateLimitError) and "per day" not in str(error)


def ask(messages, answer_shape):
    """Send one question to the AI. Returns the answer in the given shape, the number of tokens and the model."""
    problem = None
    for model in MODELS:
        for _ in range(2):  # sometimes the answer does not fit the shape: then ask once more
            try:
                reply = get_client().chat.completions.parse(
                    model=model, messages=messages, response_format=answer_shape,
                    reasoning_effort="none" if model.startswith("qwen") else "low")
                return reply.choices[0].message.parsed, reply.usage.total_tokens, model
            except (BadRequestError, ValidationError) as error:
                problem = error
            except RateLimitError as error:  # no free calls left: try the next model
                if not is_busy(problem):  # when one model is only busy, that is the best news to report
                    problem = error
                break
    raise problem


def make_plan(request):
    """AI step 1: turn the request into an occasion, search texts for both styles, and what to use or avoid."""
    plan, tokens, model = ask([{"role": "system", "content": PLAN_PROMPT}, {"role": "user", "content": request}], Plan)
    avoid = [main for colour in plan.avoid_colours for main in ALSO_AVOID.get(colour, [colour])]
    plan.avoid_colours = list(dict.fromkeys(avoid))  # "blue" becomes "blue, navy", without doubles
    if not set(re.findall(r"[a-z']+", request.lower().replace("’", "'"))) & set(NO_WORDS):
        plan.avoid_types = []  # the user did not say "no" to anything
    if plan.formal:  # "only sports shoes" may not forbid every shoe that my rules allow: then my rules win
        for slot in NEEDED_SLOTS:
            formal_types = set(SLOT_TYPES[slot]) - set(NOT_FORMAL)
            if formal_types <= set(plan.avoid_types):
                plan.avoid_types = [t for t in plan.avoid_types if t not in formal_types]
    return plan, tokens, model


def types_for(style, plan):
    """Slot -> product types for one style. What the user asks for comes first, then my own style."""
    look = (FORMAL_EVENT if plan.formal else EVERYDAY)[style]
    banned = plan.avoid_types + (NOT_FORMAL if plan.formal else [])
    planned = [slot for slot, text in getattr(plan, style.lower()) if text]
    types = {}
    for slot, every_type in SLOT_TYPES.items():
        allowed = [t for t in every_type if t not in banned]
        wanted = [t for t in allowed if t in plan.wanted_types]
        mine = look.get(slot, [])
        if (style, slot) == ("Casual", "bottom") and "shorts" in plan.casual.bottom.lower() and "Shorts" in allowed:
            mine = ["Shorts"]
        if slot in NEEDED_SLOTS:
            types[slot] = wanted or (mine if not set(mine) & set(banned) else allowed) or mine
        else:
            wanted = [t for t in wanted if t not in SLOT_TYPES["top"]]  # one sweater is enough
            mine = [t for t in mine if t in allowed and (slot != "layer" or plan.formal or "layer" in planned)]
            if wanted or mine:
                types[slot] = wanted or mine
    return types


def colours_for_wedding(request, plan):
    """My wedding colours plus the colours the user asks for, or None when it is not a wedding."""
    if not re.search(r"\bweddings?\b", request.lower()):
        return None
    colours = [c for c in dict.fromkeys(WEDDING_COLOURS + plan.wanted_colours) if c not in plan.avoid_colours]
    for style in STYLES:
        for slot in NEEDED_SLOTS:  # formal shoes are black or brown, so with "no black" brown must be fine
            types = types_for(style, plan)[slot]
            if colours and not right_and_allowed(plan, style, slot, types, colours)[1].any():
                colours += sorted(set(get_wardrobe()[0].main_colour[right_and_allowed(plan, style, slot, types)[1]]))
    return colours or None


def right_and_allowed(plan, style, slot, types, wedding=None):
    """Two lists of yes or no for all products: is it right for this slot, and does it also have an allowed colour?"""
    products = get_wardrobe()[0]
    good_colour = ~products.main_colour.isin(plan.avoid_colours)
    if wedding:
        good_colour &= products.main_colour.isin(wedding)
    right = products.type.isin(types)
    dressy = right & (products.usage == "Formal")  # the shop's own label for shirts and trousers
    if (style == "Smart" or plan.formal) and slot in ["top", "bottom"] and (dressy & good_colour).any():
        right = dressy
    return right, right & good_colour


def other_top_colour(plan, style, other_top, wedding=None):
    """The colour of the other top, or None when this outfit may or must have the same one."""
    allowed = right_and_allowed(plan, style, "top", types_for(style, plan)["top"], wedding)[1]
    has_choice = set(get_wardrobe()[0].main_colour[allowed]) - {other_top}
    return other_top if has_choice and other_top not in plan.wanted_colours else None


def find_products(plan, wedding=None, only_allowed=False, fitting=None):
    """For both styles, find the closest products for every slot. Returns style -> slot -> list of products.

    only_allowed: leave out every colour that is not allowed. Used after a broken rule.
    fitting: (style, slot) -> the colours that fit the rest of the outfit, for the item that must change.
    The smart tops all have one colour and the casual tops have other colours, so the two outfits look different.
    """
    products, vectors = get_wardrobe()
    found = {}
    for style in STYLES:
        found[style] = {}
        texts = dict(getattr(plan, style.lower()))
        for slot, types in types_for(style, plan).items():
            right, allowed = right_and_allowed(plan, style, slot, types, wedding)
            if slot == "top":
                if style == "Casual" and other_top_colour(plan, style, smart_colour, wedding):
                    allowed &= products.main_colour != smart_colour
                right = allowed if allowed.any() else right
            if slot not in NEEDED_SLOTS and not allowed.any():
                continue  # for example no blazer when the user does not want black
            choice = allowed if (only_allowed or wedding) and allowed.any() else right
            fits = choice & products.main_colour.isin((fitting or {}).get((style, slot), []))
            rows = np.flatnonzero(fits if fits.any() else choice)
            text = texts[slot] or f"{style} {slot} for {plan.occasion}"
            if fits.any():  # the old text may ask for the wrong colour, such as "black leather watch"
                text = f"{' or '.join(fitting[style, slot])} {slot}"
            query = next(iter(get_embedder().embed([text])))
            best = rows[search(query, vectors[rows], PRODUCTS_PER_SEARCH)[0]]
            if (style, slot) == ("Smart", "top"):
                smart_colour = products.main_colour.iloc[best[0]]
                best = [row for row in best if products.main_colour.iloc[row] == smart_colour]
            found[style][slot] = products.iloc[best].to_dict("records")
    share_products(found["Smart"], found["Casual"])
    return found


def share_products(smart, casual):
    """When both styles found the same products, give them to smart and casual in turn, so each has its own."""
    for slot in set(smart) & set(casual):
        ids = {p["id"] for p in smart[slot]}
        for number, item in enumerate([p for p in casual[slot] if p["id"] in ids]):
            loser = (casual if number % 2 == 0 else smart)[slot]
            if len(loser) > 1:
                loser.remove(item)


def by_id(found):
    return {p["id"]: p for slots in found.values() for items in slots.values() for p in items}


def describe(request, plan, found, wedding=None):
    """Write the request and the found products as text for the AI."""
    lines = [f"Request: {request}", f"Occasion: {plan.occasion}. Formal event: {'yes' if plan.formal else 'no'}.",
             f"Avoid colours: {', '.join(plan.avoid_colours) or 'none'}. "
             f"Avoid types: {', '.join(plan.avoid_types) or 'none'}."]
    if wedding:
        lines.append(f"Wedding: use only {', '.join(wedding)}.")
    for style, slots in found.items():
        for slot, items in slots.items():
            lines.append(f"\n{style.upper()} OUTFIT, {slot} (id | name | type | main colour)")
            lines += [f"{p['id']} | {p['name']} | {p['type']} | {p['main_colour']}" for p in items]
    return "\n".join(lines)


def make_outfits(request):
    """Run all steps and make a smart and a casual outfit. When one breaks a rule, tell the AI exactly what is wrong,
    search again and replace only that outfit. At most four retries."""
    missing = find_missing_colours(request)
    question = with_closest_colours(request, missing)
    plan, tokens, model = make_plan(question)
    wedding = colours_for_wedding(request, plan)
    found = find_products(plan, wedding)
    known = by_id(found)
    messages = [{"role": "system", "content": STYLE_PROMPT},
                {"role": "user", "content": describe(question, plan, found, wedding)}]
    tries = {style: [] for style in STYLES}
    broken, calls, models = list(STYLES), 1, [model]
    for _ in range(1 + MAX_RETRIES):
        answer, used_tokens, model = ask(messages, TwoOutfits)
        calls, tokens, models = calls + 1, tokens + used_tokens, models + [model]
        for style in broken:
            outfit = getattr(answer, style.lower())
            picks = {p.slot: p.product_id for p in outfit.picks}
            if tries[style]:  # a retry: when the AI forgets a needed slot, keep what was there
                before = tries[style][-1].picks
                picks = {**{slot: before[slot] for slot in NEEDED_SLOTS if slot in before}, **picks}
            in_other = {i for other in STYLES if other != style and tries[other] for i in tries[other][-1].picks.values()}
            needed = [slot for slot in ["layer", "tie"] if plan.formal and slot in found[style]]
            other_top = next((known[tries[other][-1].picks["top"]]["main_colour"] for other in STYLES if other != style
                              and tries[other] and tries[other][-1].picks.get("top") in known), None)
            other_top = other_top_colour(plan, style, other_top, wedding)
            rules = check_outfit(picks, known, plan.formal, plan.avoid_colours, plan.avoid_types, in_other,
                                 types_for(style, plan), needed, wedding, other_top, outfit.reason)
            tries[style].append(Try(style=style, picks=picks, reason=outfit.reason, rules=rules,
                                    problems=[problem for problem in rules.values() if problem]))
        broken = [style for style in broken if tries[style][-1].problems]
        if not broken:
            break
        fitting = {}
        for style in broken:  # too many colours? Then search for an item that fits the rest of the outfit
            slot, colours = easiest_swap({s: known[i] for s, i in tries[style][-1].picks.items() if i in known})
            fitting[style, slot] = colours
        found = find_products(plan, wedding, only_allowed=True, fitting=fitting)
        known.update(by_id(found))
        problems = [f"- {style} outfit: {problem}" for style in broken for problem in tries[style][-1].problems]
        messages = [{"role": "system", "content": STYLE_PROMPT},
                    {"role": "user", "content": describe(question, plan, found, wedding)},
                    {"role": "assistant", "content": answer.model_dump_json()},
                    {"role": "user", "content": "The checker found these problems:\n" + "\n".join(problems)
                     + "\nFix them with other products from the new lists above and keep the other products the same. "
                     "When an item has the wrong colour, choose another one. Do not leave it out. "
                     "Give both outfits in full: every slot with a product id from the lists, and a new reason."}]
    return Result(request=request, plan=plan, outfits=list(tries.values()), calls=calls, tokens=tokens,
                  missing_colours=missing, models=list(dict.fromkeys(models)),
                  refused_types=[t for t in plan.wanted_types if plan.formal and t in NOT_FORMAL])


if __name__ == "__main__":
    result = make_outfits(" ".join(sys.argv[1:]) or "Summer wedding, no black, I like light colours")
    names = get_wardrobe()[0].set_index("id")
    print("PLAN:", result.plan.model_dump())
    for tries in result.outfits:
        for number, attempt in enumerate(tries, 1):
            print(f"\n{attempt.style.upper()}, try {number}")
            for slot, product_id in attempt.picks.items():
                known = product_id in names.index
                text = f"{names.name[product_id]} [{names.main_colour[product_id]}]" if known else product_id
                print(f"  {slot:7}", text)
            print("  reason:", attempt.reason, "\n  problems:", attempt.problems or "none")
    print(f"\n{result.calls} calls, {result.tokens} tokens, {result.models}, not allowed: {result.refused_types}")
