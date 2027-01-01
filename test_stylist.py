"""Tests for the plan, the two styles and the retry loop. The AI answers are made up, so no test calls the API."""
from unittest.mock import MagicMock

import pandas as pd
import pytest
from openai import RateLimitError

import stylist
from stylist import Outfit, Pick, Plan, SearchTexts, TwoOutfits


def item(id, type, main_colour):
    return {"id": id, "name": f"{main_colour.title()} {type}", "type": type, "colour": main_colour.title(),
            "main_colour": main_colour}


BLAZER, TIE, WATCH = item(5, "Blazers", "black"), item(6, "Ties", "navy"), item(7, "Watches", "black")
SHIRTS = [item(1, "Shirts", "white"), item(11, "Shirts", "grey")]
TROUSERS = [item(2, "Trousers", "navy"), item(21, "Trousers", "grey")]
SHOES = [item(3, "Formal Shoes", "black"), item(31, "Formal Shoes", "black")]
BROWN_SHOES = item(4, "Formal Shoes", "brown")
SMART = {"layer": 5, "top": 1, "tie": 6, "bottom": 2, "shoes": 3}
CASUAL = {"top": 11, "bottom": 21, "shoes": 31, "watch": 7}


def make_plan(**changes):
    texts = SearchTexts(top="shirt", bottom="trousers", shoes="shoes", layer="", belt="", watch="", tie="")
    return Plan(**{"occasion": "wedding", "formal": True, "smart": texts, "casual": texts, "wanted_colours": [],
                   "wanted_types": [], "avoid_colours": [], "avoid_types": [], **changes})


def outfits(smart=None, casual=None):
    """A ready answer of the AI. smart and casual change some products."""
    both = [Outfit(reason="Because.", picks=[Pick(slot=slot, product_id=i) for slot, i in {**look, **(new or {})}.items()])
            for look, new in [(SMART, smart), (CASUAL, casual)]]
    return TwoOutfits(smart=both[0], casual=both[1])


@pytest.fixture
def fake_ai(monkeypatch):
    """Replace the AI with a list of ready answers, and remember what the AI was asked."""
    def start(*answers, **plan):
        ready, asked = [make_plan(**plan), *answers], []

        def ask(messages, shape):
            asked.append(list(messages))
            return ready.pop(0), 100, "test-model"

        def find_products(plan, wedding=None, only_allowed=False, fitting=None):
            shoes = SHOES if only_allowed else [*SHOES, BROWN_SHOES]
            return {"Smart": {"layer": [BLAZER], "top": SHIRTS, "tie": [TIE], "bottom": TROUSERS, "shoes": shoes},
                    "Casual": {"top": SHIRTS, "bottom": TROUSERS, "shoes": shoes, "watch": [WATCH]}}
        monkeypatch.setattr(stylist, "ask", ask)
        monkeypatch.setattr(stylist, "find_products", find_products)
        return asked
    return start


def problems(result):
    return [[bool(attempt.problems) for attempt in tries] for tries in result.outfits]


def test_two_good_outfits_need_one_try(fake_ai):
    fake_ai(outfits())
    result = stylist.make_outfits("gala")
    assert problems(result) == [[False], [False]]
    assert [tries[0].style for tries in result.outfits] == ["Smart", "Casual"]
    assert (result.calls, result.tokens) == (2, 200)


def test_only_the_broken_outfit_is_replaced(fake_ai):
    asked = fake_ai(outfits(smart={"top": 11}, casual={"top": 1, "shoes": 4}), outfits(smart={"top": 1}, casual={"top": 1}),
            wanted_colours=["white"])
    result = stylist.make_outfits("wedding, white shirt")
    assert problems(result) == [[False], [True, False]]
    assert result.outfits[0][-1].picks["top"] == 11  # a good outfit stays, also when the AI changes it
    assert "Casual outfit: Not a wedding colour: Brown Formal Shoes" in asked[-1][-1]["content"]
    assert "Brown Formal Shoes" in asked[1][1]["content"] and "Brown Formal Shoes" not in asked[2][1]["content"]


def test_same_product_in_both_outfits_is_not_allowed(fake_ai):
    fake_ai(outfits(casual={"shoes": 3}), outfits())
    result = stylist.make_outfits("gala")
    assert problems(result) == [[False], [True, False]]
    assert "The other outfit already has this: Black Formal Shoes" in result.outfits[1][0].problems[0]


def test_smart_at_a_formal_event_needs_a_blazer_and_a_tie(fake_ai):
    without = outfits()
    without.smart.picks = [pick for pick in without.smart.picks if pick.slot != "tie"]
    fake_ai(without, outfits())
    result = stylist.make_outfits("gala")
    assert result.outfits[0][0].problems == ["This style also needs a tie."] and not result.outfits[0][1].problems


def test_stops_after_four_retries_and_keeps_the_problem(fake_ai):
    fake_ai(*[outfits(casual={"shoes": 3})] * 5)
    result = stylist.make_outfits("gala")
    assert problems(result) == [[False], [True] * 5] and result.calls == 6


def test_a_retry_offers_a_watch_that_fits_the_outfit(fake_ai, monkeypatch):
    """This went wrong before: the checker asked for a grey watch, but the search gave only black watches."""
    fake_ai(outfits(casual={"top": 1, "bottom": 2, "shoes": 4}, smart={"top": 11}), outfits(smart={"top": 11}, casual={"top": 1}))
    searches, search = [], stylist.find_products

    def remember(*args, fitting=None, **more):
        searches.append(fitting)
        return search(*args, **more)
    monkeypatch.setattr(stylist, "find_products", remember)
    stylist.make_outfits("dinner")
    assert searches[1][("Casual", "watch")] == ["brown", "navy", "white"]


def test_invented_product_is_caught(fake_ai):
    fake_ai(outfits(casual={"bottom": 999}), outfits())
    result = stylist.make_outfits("gala")
    assert "999" in result.outfits[1][0].problems[0] and not result.outfits[1][1].problems


def test_plan_without_blue_is_also_without_navy(monkeypatch):
    monkeypatch.setattr(stylist, "ask", lambda *_: (make_plan(avoid_colours=["blue"]), 100, "test-model"))
    assert stylist.make_plan("no blue")[0].avoid_colours == ["blue", "navy"]


def test_my_rules_win_when_the_wishes_forbid_every_formal_shoe(monkeypatch):
    plan = make_plan(avoid_types=["Formal Shoes", "Casual Shoes", "Ties"])
    monkeypatch.setattr(stylist, "ask", lambda *_: (plan, 100, "test-model"))
    assert stylist.make_plan("wedding in sports shoes, no tie")[0].avoid_types == ["Casual Shoes", "Ties"]


def test_nothing_is_avoided_when_the_user_never_says_no(monkeypatch):
    monkeypatch.setattr(stylist, "ask", lambda *_: (make_plan(avoid_types=["Ties"]), 100, "test-model"))
    assert stylist.make_plan("A formal wedding")[0].avoid_types == []


def test_a_retry_keeps_the_products_that_the_ai_forgets(fake_ai):
    half = outfits()
    half.casual.picks = [Pick(slot="shoes", product_id=31)]
    fake_ai(outfits(casual={"shoes": 3}), half)
    result = stylist.make_outfits("gala")
    assert result.outfits[1][-1].picks == {"top": 11, "bottom": 21, "shoes": 31} and not result.outfits[1][-1].problems


def test_sports_shoes_at_a_wedding_are_refused(fake_ai):
    fake_ai(outfits(smart={"top": 11}, casual={"top": 1}), wanted_types=["Sports Shoes"], wanted_colours=["white"])
    assert stylist.make_outfits("wedding in sports shoes").refused_types == ["Sports Shoes"]
    assert stylist.types_for("Smart", make_plan(wanted_types=["Sports Shoes"]))["shoes"] == ["Formal Shoes"]


def test_smart_and_casual_get_different_types():
    plan = make_plan(formal=False)
    smart, casual = stylist.types_for("Smart", plan), stylist.types_for("Casual", plan)
    assert not any(set(smart[slot]) & set(casual[slot]) for slot in ["top", "bottom", "shoes"])
    assert "layer" not in smart and "layer" not in casual  # only when the plan asks for it


def test_wishes_come_before_my_style():
    assert stylist.types_for("Smart", make_plan(formal=False, wanted_types=["Jeans"]))["bottom"] == ["Jeans"]
    assert "Jeans" not in stylist.types_for("Casual", make_plan(formal=False, avoid_types=["Jeans"]))["bottom"]
    assert "tie" not in stylist.types_for("Smart", make_plan(avoid_types=["Ties"]))


def test_both_tops_may_not_have_the_same_colour(fake_ai, monkeypatch):
    monkeypatch.setattr("test_stylist.SHIRTS", [*SHIRTS, item(12, "Shirts", "white")])
    fake_ai(outfits(casual={"top": 12}), outfits())
    result = stylist.make_outfits("gala")
    assert result.outfits[1][0].problems == ["Both tops are white. Choose a top in another colour."]
    assert not result.outfits[1][1].problems
    assert stylist.other_top_colour(make_plan(wanted_colours=["white"]), "Casual", "white") is None  # the user asked
    only_burgundy = make_plan(avoid_colours=["black", "white", "grey", "blue", "navy", "brown", "silver"])
    assert stylist.other_top_colour(only_burgundy, "Casual", "burgundy") is None  # there is nothing else


def test_shorts_only_when_the_plan_asks_for_shorts():
    plan = make_plan(formal=False)
    assert stylist.types_for("Casual", plan)["bottom"] == ["Jeans"]
    plan.casual.bottom = "navy cotton shorts"
    assert stylist.types_for("Casual", plan)["bottom"] == ["Shorts"]
    assert stylist.types_for("Smart", plan)["bottom"] == ["Trousers"]


def test_wedding_colours():
    assert stylist.colours_for_wedding("Summer wedding", make_plan()) == ["black", "grey", "navy"]
    assert stylist.colours_for_wedding("A wedding", make_plan(wanted_colours=["burgundy"])) == [
        "black", "grey", "navy", "burgundy"]
    no_black = stylist.colours_for_wedding("A wedding", make_plan(avoid_colours=["black"]))
    assert no_black == ["grey", "navy", "brown"]  # without black shoes, only brown ones are left
    assert stylist.colours_for_wedding("A gala", make_plan()) is None


def test_second_search_offers_only_allowed_colours(monkeypatch):
    monkeypatch.setattr(stylist, "get_embedder", lambda: MagicMock(embed=lambda texts: iter([stylist.get_wardrobe()[1][0]])))
    found = stylist.find_products(make_plan(), ["black", "grey", "navy"], only_allowed=True)
    assert {p["main_colour"] for p in stylist.by_id(found).values()} <= {"black", "grey", "navy"}
    smart, casual = [{p["main_colour"] for p in found[style]["top"]} for style in ["Smart", "Casual"]]
    assert len(smart) == 1 and casual and not smart & casual  # the two tops can never have the same colour
    assert "layer" in found["Smart"] and "layer" not in found["Casual"]
    no_black = stylist.find_products(make_plan(avoid_colours=["black"]))
    assert "layer" not in no_black["Smart"]  # both blazers are black


def test_colourful_is_a_wish_or_not():
    for text in ["Something colourful", "a COLORFUL party", "Picnic, no black, colourful please"]:
        assert stylist.wants_colourful(text)
    for text in ["A normal day", "Not too colourful", "nothing very colorful", "I don't want colourful clothes"]:
        assert not stylist.wants_colourful(text)


def test_search_keeps_to_the_colours_that_fit():
    plan = make_plan(formal=False, casual=SearchTexts(top="white T-shirt", bottom="blue jeans", shoes="white sneakers",
                                                      layer="", belt="", watch="black leather watch", tie=""))
    colours = {("Casual", "watch"): ["grey", "white"]}
    watches = stylist.find_products(plan, only_allowed=True, fitting=colours)["Casual"]["watch"]
    assert watches and {watch["main_colour"] for watch in watches} <= {"grey", "white"}


def test_both_styles_get_their_own_products():
    smart, casual = {"top": SHIRTS[:], "shoes": SHOES[:1]}, {"top": SHIRTS[:], "shoes": SHOES[:1]}
    stylist.share_products(smart, casual)
    assert (smart["top"], casual["top"]) == ([SHIRTS[0]], [SHIRTS[1]])
    assert smart["shoes"] and casual["shoes"]  # with only one pair, both keep it and the checker decides


def test_next_model_takes_over_at_the_daily_limit(monkeypatch):
    used = []

    def parse(model, **_):
        used.append(model)
        if model == stylist.MODELS[0]:
            raise RateLimitError("limit", response=MagicMock(), body=None)
        return MagicMock()
    client = MagicMock()
    client.chat.completions.parse = parse
    monkeypatch.setattr(stylist, "get_client", lambda: client)
    assert stylist.ask([], Plan)[2] == stylist.MODELS[1] and used == stylist.MODELS[:2]


@pytest.mark.parametrize("request_text, missing", [
    ("picnic, pink", ["pink"]), ("A pink shirt and green shoes", ["pink", "green"]), ("I like PINK", ["pink"]),
    ("no tie, but something red", ["red"]), ("Dinner, no pink", []), ("no black or pink, please", []),
    ("I don’t like pink", []), ("a navy suit", []), ("A red carpet event", []), ("I am tired and bored", []),
])
def test_missing_colours(request_text, missing):
    assert stylist.find_missing_colours(request_text) == missing


def test_every_replacement_colour_is_in_the_wardrobe():
    in_wardrobe = set(stylist.get_wardrobe()[0].main_colour)
    assert set(stylist.CLOSEST_COLOUR.values()) <= in_wardrobe and not set(stylist.CLOSEST_COLOUR) & in_wardrobe


def test_the_ai_gets_the_closest_colour(fake_ai):
    asked = fake_ai(outfits())
    result = stylist.make_outfits("gala, pink")
    assert "use burgundy" in asked[0][1]["content"] and "use burgundy" in asked[1][1]["content"]
    assert (result.request, result.missing_colours) == ("gala, pink", ["pink"])


def test_my_20_requests_are_not_changed():
    for request in pd.read_csv(stylist.HERE / "requests.csv").request:
        assert stylist.with_closest_colours(request, stylist.find_missing_colours(request)) == request


def test_a_busy_model_is_reported_before_a_used_up_day(monkeypatch):
    texts = iter(["tokens per minute (TPM)", "requests per day (RPD)", "requests per day (RPD)"])

    def parse(**settings):
        raise RateLimitError(next(texts), response=MagicMock(), body=None)
    client = MagicMock()
    client.chat.completions.parse = parse
    monkeypatch.setattr(stylist, "get_client", lambda: client)
    with pytest.raises(RateLimitError, match="per minute"):
        stylist.ask([], Plan)
