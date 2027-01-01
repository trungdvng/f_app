"""My style rules. Normal Python, no AI.

An outfit is a dictionary: slot -> product, for example {"top": {...}, "bottom": {...}, "shoes": {...}}.
A product has: id, name, type, colour (the shop's label) and main_colour (my palette).
Every rule returns a sentence when it is broken, or None when it is fine.
"""

import re

SLOT_TYPES = {
    "top": ["Shirts", "Tshirts", "Sweaters", "Sweatshirts"],
    "bottom": ["Trousers", "Jeans", "Shorts"],
    "shoes": ["Formal Shoes", "Casual Shoes", "Sports Shoes"],
    "layer": ["Jackets", "Blazers", "Sweaters", "Sweatshirts"],
    "belt": ["Belts"],
    "watch": ["Watches"],
    "tie": ["Ties"],
}
NEEDED_SLOTS = ["top", "bottom", "shoes"]

# Caps and track pants are not in my wardrobe today, but the rule should still hold if they are added.
NOT_FORMAL = ["Jeans", "Shorts", "Tshirts", "Sweatshirts", "Sports Shoes", "Casual Shoes", "Caps", "Track Pants"]

# My two styles, with the product types that fit each slot. A jacket is only added when the plan asks for one,
# shorts only when the plan asks for shorts, and sports shoes only for sport or when the user asks for them.
STYLES = ["Smart", "Casual"]
EVERYDAY = {
    "Smart": {"top": ["Shirts"], "bottom": ["Trousers"], "shoes": ["Formal Shoes"], "belt": ["Belts"],
              "layer": ["Blazers"]},
    "Casual": {"top": ["Tshirts", "Sweaters", "Sweatshirts"], "bottom": ["Jeans"],
               "shoes": ["Casual Shoes"], "watch": ["Watches"], "layer": ["Jackets"]},
}
FORMAL_EVENT = {  # here smart means a blazer and a tie, and casual means a shirt without them
    "Smart": {"layer": ["Blazers"], "top": ["Shirts"], "tie": ["Ties"], "bottom": ["Trousers"],
              "shoes": ["Formal Shoes"]},
    "Casual": {"top": ["Shirts"], "bottom": ["Trousers"], "shoes": ["Formal Shoes"], "watch": ["Watches"]},
}
PALETTE = ["black", "white", "grey", "brown", "navy", "burgundy", "blue", "silver"]
WEDDING_COLOURS = ["black", "grey", "navy"]  # unless the user asks for another colour

LOGO_WORDS = ["logo", "graphic", "slogan"]
MAX_COLOURS = 3

# When the user avoids the colour on the left, these main colours are not allowed.
ALSO_AVOID = {"blue": ["blue", "navy"]}


def items_exist(picks, found):
    """Every product id the AI picked must be in the search results."""
    for slot, product_id in picks.items():
        if product_id not in found:
            return f"The {slot} has id {product_id}, which is not in the search results."


def outfit_complete(outfit):
    """There must be a top, a bottom and shoes, and each product must fit its slot."""
    missing = [slot for slot in NEEDED_SLOTS if slot not in outfit]
    if missing:
        return f"The outfit has no {' and no '.join(missing)}."
    for slot, item in outfit.items():
        if item["type"] not in SLOT_TYPES[slot]:
            return f"{item['name']} is from {item['type']}, so it cannot be the {slot}."


def follows_style(outfit, style_types, needed):
    """Smart and casual must look different, so each style has its own product types."""
    wrong = [f"{item['name']} ({item['type']})" for slot, item in outfit.items()
             if item["type"] not in style_types.get(slot, [])]
    missing = [slot for slot in needed if slot not in outfit]
    if wrong:
        return f"This does not belong to this style: {', '.join(wrong)}."
    if missing:
        return f"This style also needs a {' and a '.join(missing)}."


def fits_occasion(outfit, formal):
    """At a formal event, some types and big logos are not allowed."""
    if not formal:
        return None
    wrong = [f"{item['name']} ({item['type']})" for item in outfit.values()
             if item["type"] in NOT_FORMAL or any(word in item["name"].lower() for word in LOGO_WORDS)]
    if wrong:
        return f"Not allowed at a formal event: {', '.join(wrong)}."


def wedding_colours(outfit, colours):
    """At a wedding only black, grey and navy, plus the colours the user asks for. No colours means no wedding."""
    wrong = [f"{item['name']} ({item['main_colour']})" for item in outfit.values()
             if colours and item["main_colour"] not in colours]
    if wrong:
        return f"Not a wedding colour: {', '.join(wrong)}. Allowed: {', '.join(colours)}."


def easiest_swap(outfit):
    """When there are too many colours: the one item to change, and the colours that fit. Otherwise None, [].

    A grey sweater, blue jeans, white shoes and a black watch give "watch", ["blue", "grey", "white"].
    """
    if len({item["main_colour"] for item in outfit.values()}) > MAX_COLOURS:
        for slot in ["watch", "belt"]:
            others = sorted({item["main_colour"] for other, item in outfit.items() if other != slot})
            if slot in outfit and len(others) <= MAX_COLOURS:
                return slot, others
    return None, []


def colours_work(outfit):
    """At most three main colours. Every item counts, also the belt, tie and watch."""
    colours = sorted({item["main_colour"] for item in outfit.values()})
    if len(colours) > MAX_COLOURS:
        problem = f"The outfit has {len(colours)} main colours ({', '.join(colours)}). The maximum is {MAX_COLOURS}."
        slot, fitting = easiest_swap(outfit)  # tell the AI the easiest way out
        return f"{problem} Choose another {slot} in one of these colours: {', '.join(fitting)}." if slot else problem


def belt_matches_shoes(outfit):
    """Black shoes need a black belt and brown shoes a brown belt. Other shoes are free."""
    if "belt" not in outfit or "shoes" not in outfit:
        return None
    belt, shoes = outfit["belt"], outfit["shoes"]
    if shoes["main_colour"] not in ["black", "brown"]:
        return None
    if belt["main_colour"] != shoes["main_colour"]:
        return f"The belt is {belt['main_colour']} but the shoes are {shoes['main_colour']}. They must match."


def respects_request(outfit, avoid_colours, avoid_types):
    """No colours and no product types that the user wants to avoid."""
    banned = {main for colour in avoid_colours for main in ALSO_AVOID.get(colour, [colour])}
    wrong = [f"{item['name']} ({item['main_colour']}, {item['type']})" for item in outfit.values()
             if item["main_colour"] in banned or item["type"] in avoid_types]
    if wrong:
        return f"The user asked to avoid this: {', '.join(wrong)}."


def items_are_new(outfit, used):
    """The two outfits must be different, so no product may be in both."""
    twice = [item["name"] for item in outfit.values() if item["id"] in used]
    if twice:
        return f"The other outfit already has this: {', '.join(twice)}."


def tops_differ(outfit, other_top):
    """You see the top first, so the two tops may not have the same colour. other_top is the colour of the other one."""
    if other_top and outfit["top"]["main_colour"] == other_top:
        return f"Both tops are {other_top}. Choose a top in another colour."


def reason_fits(outfit, reason):
    """The AI may only write about colours that are really in the outfit. Navy may be called blue."""
    colours = {item["main_colour"] for item in outfit.values()}
    if "navy" in colours:
        colours.add("blue")
    wrong = [colour for colour in PALETTE if colour in re.findall("[a-z]+", reason.lower()) and colour not in colours]
    if wrong:
        return f"The reason mentions {' and '.join(wrong)}, but nothing in this outfit has that colour. Correct the reason."


def check_outfit(picks, found, formal, avoid_colours, avoid_types, used=(),
                 style_types=SLOT_TYPES, needed=(), wedding=None, other_top=None, reason=""):
    """Run all rules. Returns rule -> problem, or rule -> None when the rule is fine.

    picks: slot -> product id, chosen by the AI. found: product id -> product, from the search.
    used: the product ids in the other outfit. style_types and needed: the types and slots of this style.
    wedding: the colours that are allowed at a wedding, or None. other_top: the colour of the other top, or None.
    reason: the sentence that the AI wrote about the outfit.
    """
    problem = items_exist(picks, found)
    if problem:
        return {"items_exist": problem}  # we cannot check the colour or type of a product that does not exist
    outfit = {slot: found[product_id] for slot, product_id in picks.items()}
    return {
        "items_exist": None,
        "outfit_complete": outfit_complete(outfit),
        "follows_style": follows_style(outfit, style_types, needed),
        "fits_occasion": fits_occasion(outfit, formal),
        "wedding_colours": wedding_colours(outfit, wedding),
        "colours_work": colours_work(outfit),
        "belt_matches_shoes": belt_matches_shoes(outfit),
        "respects_request": respects_request(outfit, avoid_colours, avoid_types),
        "items_are_new": items_are_new(outfit, used),
        "tops_differ": tops_differ(outfit, other_top) if "top" in outfit else None,
        "reason_fits": reason_fits(outfit, reason),
    }
