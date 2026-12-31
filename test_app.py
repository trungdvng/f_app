"""Tests for the page and its limits. The AI is replaced, so no test calls the API."""
import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
from openai import RateLimitError
from streamlit.testing.v1 import AppTest

import stylist

SAVED = json.loads((Path(__file__).parent / "data" / "evaluation.json").read_text())
WEDDING = "A formal wedding, but I only want to wear sports shoes"


@pytest.fixture
def app(monkeypatch):
    calls = []

    def fake_outfit(request):
        calls.append(request)
        return stylist.Result(**{**SAVED[WEDDING], "request": request})
    monkeypatch.setattr(stylist, "make_outfits", fake_outfit)
    page = AppTest.from_file("app.py", default_timeout=20).run()
    page.calls = calls
    return page


def html_of(app):
    return " ".join(block.proto.body for block in app.get("html"))


def send(app, text):
    app.text_input[0].set_value(text)
    return app.button[0].click().run()


def test_page_opens_without_calling_the_ai(app):
    assert "inspiration" in html_of(app) and "Your outfits" not in html_of(app)
    assert not app.exception and app.calls == []


def test_every_example_opens_without_calling_the_ai(app):
    for number in range(1, len(app.button)):
        app.button[number].click().run()
        assert not app.exception
        assert "Your outfits" in html_of(app) and "How the outfits were checked" in html_of(app)
        assert html_of(app).count('class="look"') == 2
    assert app.calls == []


def test_the_page_explains_every_rule(app):
    app.button[-1].click().run()  # the wedding in sports shoes
    page = html_of(app)
    last_tries = [tries[-1] for tries in SAVED[WEDDING]["outfits"]]
    assert set(last_tries[0]["rules"]) == {"items_exist", "outfit_complete", "fits_occasion", "colours_work",
                                           "belt_matches_shoes", "respects_request", "items_are_new",
                                           "follows_style", "wedding_colours", "tops_differ", "reason_fits"}
    broken = sum(len(attempt["problems"]) for attempt in last_tries)
    assert page.count("✓") == 22 - broken and page.count("✗") == broken
    assert "sports shoes are not allowed at a formal event" in app.info[0].value


def test_when_the_ai_fails_the_page_shows_a_saved_example(app, monkeypatch):
    def fail(request):
        raise ValueError("no answer")
    monkeypatch.setattr(stylist, "make_outfits", fail)
    send(app, "Dinner in town")
    assert not app.exception and "saved example" in app.info[0].value


@pytest.mark.parametrize("error, reason", [
    (RateLimitError("Limit reached on requests per day (RPD)", response=MagicMock(), body=None),
     "Today's free AI limit is used up."),
    (RateLimitError("Limit reached on tokens per minute (TPM)", response=MagicMock(), body=None), "in a minute"),
    (ValueError("no answer"), "The AI is not available right now."),
])
def test_the_page_says_why_the_ai_gave_no_answer(app, monkeypatch, error, reason):
    monkeypatch.setattr(stylist, "make_outfits", MagicMock(side_effect=error))
    send(app, "Dinner in town")
    assert not app.exception and reason in app.info[0].value and "saved example" in app.info[0].value


def test_a_request_shows_an_outfit(app):
    send(app, "Dinner in town")
    assert app.calls == ["Dinner in town"] and not app.exception
    assert "(Dinner in town)" in html_of(app)


def test_html_in_a_request_is_shown_as_text(app):
    send(app, "<img src=x>")
    assert "&lt;img src=x&gt;" in html_of(app) and "<img src=x>" not in html_of(app)


def test_missing_colour_shows_a_message(app, monkeypatch):
    monkeypatch.setattr(stylist, "make_outfits", lambda request: stylist.Result(
        **{**SAVED[WEDDING], "request": request, "missing_colours": stylist.find_missing_colours(request)}))
    send(app, "Picnic, pink")
    assert any("pink is not available" in info.value for info in app.info)
    send(app, "Picnic, navy")
    assert not any("not available" in info.value for info in app.info)


def test_colourful_shows_a_message(app):
    def messages():
        return " ".join(info.value for info in app.info)
    next(button for button in app.button if button.label == "Colourful gala").click().run()
    assert "only has neutral tones" in messages()
    next(button for button in app.button if button.label == "No black, please").click().run()
    assert "neutral tones" not in messages()  # the message goes away with the next outfit
    send(app, "A colorful birthday party")
    assert "only has neutral tones" in messages()
    send(app, "Dinner, not too colourful")
    assert "neutral tones" not in messages()


def test_eleventh_request_shows_a_saved_example(app):
    for number in range(11):
        send(app, f"Request {number}")
    assert len(app.calls) == 10
    assert "saved example" in app.info[0].value
