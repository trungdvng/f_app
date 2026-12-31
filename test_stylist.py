"""Tests for the retry loop. The AI answers are made up, so no test calls the API."""
from unittest.mock import MagicMock

import pandas as pd
import pytest
from openai import RateLimitError

import stylist
from stylist import Outfit, Pick, Plan, SlotSearch, ThreeOutfits

SHIRT = {"id": 1, "name": "White Shirt", "type": "Shirts", "colour": "White", "main_colour": "white"}
TROUSERS = {"id": 2, "name": "Navy Trousers", "type": "Trousers", "colour": "Navy Blue", "main_colour": "navy"}
SHOES = {"id": 3, "name": "Brown Shoes", "type": "Formal Shoes", "colour": "Brown", "main_colour": "brown"}
JEANS = {"id": 4, "name": "Blue Jeans", "type": "Jeans", "colour": "Blue", "main_colour": "blue"}


TROUSERS_2 = {**TROUSERS, "id": 21, "name": "Grey Trousers", "colour": "Grey", "main_colour": "grey"}
TROUSERS_3 = {**TROUSERS, "id": 22, "name": "Black Trousers", "colour": "Black", "main_colour": "black"}
SHOES_2 = {**SHOES, "id": 31, "name": "Black Shoes", "colour": "Black", "main_colour": "black"}
SHOES_3 = {**SHOES, "id": 32, "name": "Dark Brown Shoes"}
SHIRT_2 = {**SHIRT, "id": 11, "name": "Grey Shirt", "colour": "Grey", "main_colour": "grey"}
SHIRT_3 = {**SHIRT, "id": 12, "name": "Navy Shirt", "colour": "Navy Blue", "main_colour": "navy"}


def outfits(tops=(1, 11, 12), bottoms=(2, 21, 22), shoes=(3, 31, 32)):
    """A ready answer of the AI: three outfits with these products."""
    three = [Outfit(style="Classic", reason="Because.", picks=[
        Pick(slot=slot, product_id=i) for slot, i in zip(("top", "bottom", "shoes"), ids)])
        for ids in zip(tops, bottoms, shoes)]
    return ThreeOutfits(first=three[0], second=three[1], third=three[2])


@pytest.fixture
def fake_ai(monkeypatch):
    """Replace the AI with a list of ready answers, and remember what the AI was asked."""
    def start(*answers, slots=("top", "bottom", "shoes")):
        plan = Plan(occasion="wedding", formal=True, avoid_colours=[], avoid_types=[],
                    slots=[SlotSearch(slot=s, search_texts=[s]) for s in slots])
        ready, asked = [plan, *answers], []

        def ask(model, messages, shape):
            asked.append(list(messages))
            return ready.pop(0), 100
        monkeypatch.setattr(stylist, "ask", ask)
        monkeypatch.setattr(stylist, "find_products", lambda plan, only_allowed=False: {
            "top": [SHIRT, SHIRT_2, SHIRT_3], "shoes": [SHOES, SHOES_2, SHOES_3],
            "bottom": [TROUSERS, TROUSERS_2, TROUSERS_3] + ([] if only_allowed else [JEANS])})
        return asked
    return start


def problems(result):
    return [[bool(attempt.problems) for attempt in tries] for tries in result.outfits]


def test_three_good_outfits_need_one_try(fake_ai):
    fake_ai(outfits())
    result = stylist.make_outfits("wedding")
    assert problems(result) == [[False], [False], [False]]
    assert (result.calls, result.tokens) == (2, 200)


def test_only_the_broken_outfit_is_replaced(fake_ai):
    asked = fake_ai(outfits(bottoms=(2, 4, 22)), outfits(tops=(12, 11, 1)))
    result = stylist.make_outfits("wedding")
    assert problems(result) == [[False], [True, False], [False]]
    assert result.outfits[0][-1].picks["top"] == 1  # a good outfit stays, also when the AI changes it
    assert "Second outfit: Not allowed at a formal event: Blue Jeans" in asked[-1][-1]["content"]
    assert "Blue Jeans" in asked[1][1]["content"] and "Blue Jeans" not in asked[2][1]["content"]  # a new search


def test_same_shoes_twice_is_not_allowed(fake_ai):
    fake_ai(outfits(shoes=(3, 3, 32)), outfits())
    result = stylist.make_outfits("wedding")
    assert problems(result) == [[False], [True, False], [False]]
    assert "Another outfit already has this: Brown Shoes" in result.outfits[1][0].problems[0]


def test_stops_after_two_retries_and_keeps_the_problem(fake_ai):
    bad = outfits(bottoms=(4, 21, 22))
    fake_ai(bad, bad, bad, outfits())
    result = stylist.make_outfits("wedding")
    assert problems(result) == [[True, True, True], [False], [False]] and result.calls == 4


def test_invented_product_is_caught(fake_ai):
    fake_ai(outfits(bottoms=(999, 21, 22)), outfits())
    result = stylist.make_outfits("wedding")
    assert "999" in result.outfits[0][0].problems[0] and problems(result)[0] == [True, False]


def test_plan_always_has_top_bottom_and_shoes(fake_ai):
    fake_ai(slots=("top",))
    plan, _ = stylist.make_plan("wedding")
    assert {s.slot for s in plan.slots} == {"top", "bottom", "shoes"}


def test_plan_without_blue_is_also_without_navy(fake_ai, monkeypatch):
    fake_ai()
    plan = Plan(occasion="office", formal=False, slots=[], avoid_colours=["blue"], avoid_types=[])
    monkeypatch.setattr(stylist, "ask", lambda *args: (plan, 100))
    assert stylist.make_plan("no blue")[0].avoid_colours == ["blue", "navy"]


class FakeEmbedder:
    def embed(self, texts):
        return [[1.0] * 384 for _ in texts]


def test_my_rules_win_when_the_wishes_forbid_every_formal_shoe(monkeypatch):
    plan = Plan(occasion="wedding", formal=True, avoid_colours=[], slots=[],
                avoid_types=["Formal Shoes", "Casual Shoes", "Ties"])
    monkeypatch.setattr(stylist, "ask", lambda *_: (plan, 100))
    assert stylist.make_plan("wedding in sports shoes, no tie")[0].avoid_types == ["Casual Shoes", "Ties"]


def test_small_model_takes_over_at_the_daily_limit(fake_ai, monkeypatch):
    fake_ai(outfits())
    normal_ask = stylist.ask

    def ask(model, messages, shape):
        if model == stylist.STYLE_MODEL:
            raise RateLimitError("limit", response=MagicMock(), body=None)
        return normal_ask(model, messages, shape)
    monkeypatch.setattr(stylist, "ask", ask)
    result = stylist.make_outfits("wedding")
    assert problems(result) == [[False], [False], [False]] and result.style_model == stylist.PLAN_MODEL


def test_second_search_offers_only_allowed_products(monkeypatch):
    monkeypatch.setattr(stylist, "get_embedder", FakeEmbedder)
    plan = Plan(occasion="wedding", formal=True, avoid_colours=["black"], avoid_types=[],
                slots=[SlotSearch(slot="shoes", search_texts=["white loafers"])])
    shoes = stylist.find_products(plan, only_allowed=True)["shoes"]
    assert len(shoes) == stylist.PRODUCTS_PER_SEARCH
    assert {p["type"] for p in shoes} == {"Formal Shoes"} and "black" not in {p["main_colour"] for p in shoes}


def test_second_search_still_offers_something_when_nothing_is_allowed(monkeypatch):
    monkeypatch.setattr(stylist, "get_embedder", FakeEmbedder)
    plan = Plan(occasion="wedding", formal=True, avoid_colours=[], avoid_types=["Formal Shoes"],
                slots=[SlotSearch(slot="shoes", search_texts=["sports shoes"])])
    assert stylist.find_products(plan, only_allowed=True)["shoes"]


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
    result = stylist.make_outfits("wedding, pink")
    assert "use burgundy" in asked[0][1]["content"] and "use burgundy" in asked[1][1]["content"]
    assert (result.request, result.missing_colours) == ("wedding, pink", ["pink"])


def test_my_20_requests_are_not_changed():
    for request in pd.read_csv(stylist.HERE / "requests.csv").request:
        assert stylist.with_closest_colours(request, stylist.find_missing_colours(request)) == request
