"""One passing and one failing made-up outfit for every rule, and one test for search. No API calls."""
import numpy as np

import checks
from search import search


def item(id, type, main_colour, name=None, colour=None):
    return {"id": id, "name": name or f"Test {type}", "type": type,
            "main_colour": main_colour, "colour": colour or main_colour.title()}


def smart_outfit(**changes):
    outfit = {"top": item(1, "Shirts", "white"), "bottom": item(2, "Trousers", "navy"),
              "shoes": item(3, "Formal Shoes", "brown"), "belt": item(4, "Belts", "brown")}
    return {**outfit, **changes}


def test_items_exist():
    found = {1: item(1, "Shirts", "white")}
    assert checks.items_exist({"top": 1}, found) is None
    assert "999" in checks.items_exist({"top": 999}, found)


def test_outfit_complete():
    assert checks.outfit_complete(smart_outfit()) is None
    without_shoes = smart_outfit()
    del without_shoes["shoes"]
    assert "shoes" in checks.outfit_complete(without_shoes)


def test_outfit_complete_wrong_slot():
    assert "cannot be the top" in checks.outfit_complete(smart_outfit(top=item(5, "Belts", "black")))


def test_fits_occasion():
    assert checks.fits_occasion(smart_outfit(), formal=True) is None
    jeans = smart_outfit(bottom=item(5, "Jeans", "blue"))
    assert "Jeans" in checks.fits_occasion(jeans, formal=True)
    assert checks.fits_occasion(jeans, formal=False) is None
    both = smart_outfit(bottom=item(5, "Jeans", "blue"), top=item(6, "Tshirts", "white"))
    problem = checks.fits_occasion(both, formal=True)
    assert "Jeans" in problem and "Tshirts" in problem  # the AI must hear about both at once


def test_fits_occasion_logo():
    logo = smart_outfit(top=item(5, "Shirts", "white", name="White Shirt With Big Logo"))
    assert "Big Logo" in checks.fits_occasion(logo, formal=True)


def test_colours_work():
    assert checks.colours_work(smart_outfit()) is None  # white, navy, brown
    problem = checks.colours_work(smart_outfit(watch=item(5, "Watches", "silver")))
    assert "4 main colours" in problem and "Choose another watch" in problem and "brown, navy, white" in problem


def test_belt_matches_shoes():
    assert checks.belt_matches_shoes(smart_outfit()) is None
    assert "must match" in checks.belt_matches_shoes(smart_outfit(belt=item(5, "Belts", "black")))


def test_belt_is_free_with_white_shoes():
    black_belt = item(5, "Belts", "black")
    white = item(7, "Sports Shoes", "white")
    assert checks.belt_matches_shoes(smart_outfit(belt=black_belt, shoes=white)) is None


def test_respects_request_colours():
    assert checks.respects_request(smart_outfit(), ["black"], []) is None
    assert "white" in checks.respects_request(smart_outfit(), ["white"], [])
    assert "navy" in checks.respects_request(smart_outfit(), ["blue"], [])  # no blue also means no navy


def test_respects_request_types():
    with_tie = smart_outfit(tie=item(5, "Ties", "navy"))
    assert checks.respects_request(smart_outfit(), [], ["Ties"]) is None
    assert "Ties" in checks.respects_request(with_tie, [], ["Ties"])


def test_check_outfit():
    outfit = smart_outfit()
    found = {product["id"]: product for product in outfit.values()}
    picks = {slot: product["id"] for slot, product in outfit.items()}
    good = checks.check_outfit(picks, found, True, ["black"], [])
    assert len(good) == 11 and not any(good.values())
    bad = checks.check_outfit(picks, found, True, ["white"], ["Belts"])
    assert [rule for rule, problem in bad.items() if problem] == ["respects_request"]
    invented = checks.check_outfit({**picks, "top": 999}, found, True, [], [])
    assert list(invented) == ["items_exist"] and "999" in invented["items_exist"]


def test_search():
    items = np.array([[0.0, 1.0], [2.0, 0.0], [1.0, 1.0]])
    best, scores = search(np.array([1.0, 0.0]), items, k=2)
    assert best.tolist() == [1, 2]  # same direction first, then the one halfway
    assert np.allclose(scores, [1.0, 0.7071], atol=0.001)


def test_no_product_in_both_outfits():
    outfit = {"top": item(1, "Shirts", "white"), "shoes": item(2, "Formal Shoes", "black")}
    assert checks.items_are_new(outfit, {3, 4}) is None
    assert "The other outfit already has this: Test Formal Shoes" in checks.items_are_new(outfit, {2, 4})


def test_follows_style():
    smart = checks.EVERYDAY["Smart"]
    assert checks.follows_style(smart_outfit(), smart, []) is None
    assert "Jeans" in checks.follows_style(smart_outfit(bottom=item(5, "Jeans", "blue")), smart, [])
    assert checks.follows_style(smart_outfit(), smart, ["tie"]) == "This style also needs a tie."


def test_wedding_colours():
    allowed = checks.WEDDING_COLOURS
    good = smart_outfit(top=item(5, "Shirts", "grey"), shoes=item(6, "Formal Shoes", "black"), belt=item(7, "Belts", "black"))
    assert checks.wedding_colours(good, allowed) is None
    assert "white" in checks.wedding_colours(smart_outfit(), allowed)
    assert checks.wedding_colours(smart_outfit(), None) is None  # not a wedding


def test_reason_fits():
    assert checks.reason_fits(smart_outfit(), "A white shirt with blue trousers and brown shoes.") is None  # navy is blue
    assert "mentions burgundy" in checks.reason_fits(smart_outfit(), "Navy trousers, a shirt in burgundy, and more.")
