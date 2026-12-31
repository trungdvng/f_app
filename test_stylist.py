"""Tests for the retry loop. The AI answers are made up, so no test calls the API."""
import pytest

import stylist
from stylist import Outfit, Pick, Plan, SlotSearch

SHIRT = {"id": 1, "name": "White Shirt", "type": "Shirts", "colour": "White", "main_colour": "white"}
TROUSERS = {"id": 2, "name": "Navy Trousers", "type": "Trousers", "colour": "Navy Blue", "main_colour": "navy"}
SHOES = {"id": 3, "name": "Brown Shoes", "type": "Formal Shoes", "colour": "Brown", "main_colour": "brown"}
JEANS = {"id": 4, "name": "Blue Jeans", "type": "Jeans", "colour": "Blue", "main_colour": "blue"}


def outfit(bottom):
    picks = [Pick(slot="top", product_id=1), Pick(slot="bottom", product_id=bottom), Pick(slot="shoes", product_id=3)]
    return Outfit(picks=picks, reason="Because.")


@pytest.fixture
def fake_ai(monkeypatch):
    """Replace the AI with a list of ready answers, and remember what the AI was asked."""
    def start(*outfits, slots=("top", "bottom", "shoes")):
        plan = Plan(occasion="wedding", formal=True, avoid_colours=[], avoid_types=[],
                    slots=[SlotSearch(slot=s, search_text=s) for s in slots])
        answers, asked = [plan, *outfits], []

        def ask(model, messages, shape):
            asked.append(list(messages))
            return answers.pop(0), 100
        monkeypatch.setattr(stylist, "ask", ask)
        monkeypatch.setattr(stylist, "find_products",
                            lambda plan, only_allowed=False:
                            {"top": [SHIRT], "bottom": [TROUSERS] if only_allowed else [JEANS], "shoes": [SHOES]})
        return asked
    return start


def test_good_outfit_needs_one_try(fake_ai, monkeypatch):
    fake_ai(outfit(bottom=2))
    monkeypatch.setattr(stylist, "find_products", lambda plan: {"top": [SHIRT], "bottom": [TROUSERS], "shoes": [SHOES]})
    result = stylist.make_outfit("wedding")
    assert [t.problems for t in result.tries] == [[]]
    assert (result.calls, result.tokens) == (2, 200)


def test_problem_goes_back_to_the_ai_with_a_new_search(fake_ai):
    asked = fake_ai(outfit(bottom=4), outfit(bottom=2))
    result = stylist.make_outfit("wedding")
    assert len(result.tries) == 2 and result.tries[1].problems == []
    assert "Blue Jeans" in result.tries[0].problems[0]
    assert result.tries[0].problems[0] in asked[-1][-1]["content"]
    assert "Navy Trousers" not in asked[1][1]["content"] and "Navy Trousers" in asked[2][1]["content"]


def test_stops_after_two_retries_and_keeps_the_problem(fake_ai):
    fake_ai(outfit(bottom=4), outfit(bottom=4), outfit(bottom=4), outfit(bottom=2))
    result = stylist.make_outfit("wedding")
    assert len(result.tries) == 3 and result.tries[-1].problems


def test_invented_product_is_caught(fake_ai):
    fake_ai(outfit(bottom=999), outfit(bottom=2))
    assert "999" in stylist.make_outfit("wedding").tries[0].problems[0]


def test_plan_always_has_top_bottom_and_shoes(fake_ai):
    fake_ai(outfit(bottom=2), slots=("top",))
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


def test_second_search_offers_only_allowed_products(monkeypatch):
    monkeypatch.setattr(stylist, "get_embedder", FakeEmbedder)
    plan = Plan(occasion="wedding", formal=True, avoid_colours=["black"], avoid_types=[],
                slots=[SlotSearch(slot="shoes", search_text="white loafers")])
    shoes = stylist.find_products(plan, only_allowed=True)["shoes"]
    assert len(shoes) == stylist.PRODUCTS_PER_SLOT
    assert {p["type"] for p in shoes} == {"Formal Shoes"} and "black" not in {p["main_colour"] for p in shoes}


def test_second_search_still_offers_something_when_nothing_is_allowed(monkeypatch):
    monkeypatch.setattr(stylist, "get_embedder", FakeEmbedder)
    plan = Plan(occasion="wedding", formal=True, avoid_colours=[], avoid_types=["Formal Shoes"],
                slots=[SlotSearch(slot="shoes", search_text="sports shoes")])
    assert stylist.find_products(plan, only_allowed=True)["shoes"]
