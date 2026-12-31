"""My style rules. Normal Python, no AI.

An outfit is a dictionary: slot -> product, for example {"top": {...}, "bottom": {...}, "shoes": {...}}.
A product has: id, name, type, colour (the shop's label) and main_colour (my palette).
Every rule returns a sentence when it is broken, or None when it is fine.
"""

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


def fits_occasion(outfit, formal):
    """At a formal event, some types and big logos are not allowed."""
    if not formal:
        return None
    wrong = [f"{item['name']} ({item['type']})" for item in outfit.values()
             if item["type"] in NOT_FORMAL or any(word in item["name"].lower() for word in LOGO_WORDS)]
    if wrong:
        return f"Not allowed at a formal event: {', '.join(wrong)}."


def colours_work(outfit):
    """At most three main colours. Every item counts, also the belt, tie and watch."""
    colours = sorted({item["main_colour"] for item in outfit.values()})
    if len(colours) > MAX_COLOURS:
        return f"The outfit has {len(colours)} main colours ({', '.join(colours)}). The maximum is {MAX_COLOURS}."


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
    """The three outfits must be different, so no product may be in two of them."""
    twice = [item["name"] for item in outfit.values() if item["id"] in used]
    if twice:
        return f"Another outfit already has this: {', '.join(twice)}."


def check_outfit(picks, found, formal, avoid_colours, avoid_types, used=()):
    """Run all rules. Returns rule -> problem, or rule -> None when the rule is fine.

    picks: slot -> product id, chosen by the AI. found: product id -> product, from the search.
    used: the product ids in the other outfits.
    """
    problem = items_exist(picks, found)
    if problem:
        return {"items_exist": problem}  # we cannot check the colour or type of a product that does not exist
    outfit = {slot: found[product_id] for slot, product_id in picks.items()}
    return {
        "items_exist": None,
        "outfit_complete": outfit_complete(outfit),
        "fits_occasion": fits_occasion(outfit, formal),
        "colours_work": colours_work(outfit),
        "belt_matches_shoes": belt_matches_shoes(outfit),
        "respects_request": respects_request(outfit, avoid_colours, avoid_types),
        "items_are_new": items_are_new(outfit, used),
    }
