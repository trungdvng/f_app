"""Tests for the page and its limits. The AI is replaced, so no test calls the API."""
import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import stylist

SAVED = json.loads((Path(__file__).parent / "data" / "evaluation.json").read_text())
GALA = "A formal gala, but no black, no white, no blue and no grey"


@pytest.fixture
def app(monkeypatch):
    calls = []

    def fake_outfit(request):
        calls.append(request)
        return stylist.Result(**{**SAVED[GALA], "request": request})
    monkeypatch.setattr(stylist, "make_outfit", fake_outfit)
    page = AppTest.from_file("app.py", default_timeout=20).run()
    page.calls = calls
    return page


def send(app, text):
    app.text_input[0].set_value(text)
    return app.button[0].click().run()


def test_page_opens_without_calling_the_ai(app):
    assert app.title[0].value == "Outfit inspiration" and not app.exception and app.calls == []


def test_every_example_opens_without_calling_the_ai(app):
    for number in range(1, 6):
        app.button[number].click().run()
        assert not app.exception and [s.value for s in app.subheader] == ["Your outfit", "How this outfit was checked"]
    assert app.calls == []


def test_the_page_explains_every_rule(app):
    app.button[4].click().run()  # the gala
    page = " ".join(block.proto.body for block in app.get("html"))
    assert set(SAVED[GALA]["tries"][-1]["rules"]) == {"items_exist", "outfit_complete", "fits_occasion", "colours_work",
                                                      "belt_matches_shoes", "respects_request"}
    broken = len(SAVED[GALA]["tries"][-1]["problems"])
    assert page.count("✓") == 6 - broken and page.count("✗") == broken


def test_a_request_shows_an_outfit(app):
    send(app, "Dinner in town")
    assert app.calls == ["Dinner in town"] and not app.exception
    assert any("Dinner in town" in c.value for c in app.caption)


def test_sixth_request_shows_a_saved_example(app):
    for number in range(6):
        send(app, f"Request {number}")
    assert len(app.calls) == 5
    assert "saved example" in app.info[0].value
