"""The web page. Run it with:  streamlit run app.py"""
import base64
import datetime
import html
import json
import os
from pathlib import Path

import streamlit as st
from openai import OpenAIError

st.set_page_config(page_title="Outfit inspiration", page_icon="👔", layout="centered")

# Online, the key comes from Streamlit secrets. On my computer, it comes from .env.
try:
    for name in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        if name in st.secrets:
            os.environ[name] = st.secrets[name]
except FileNotFoundError:
    pass

import stylist  # noqa: E402  (after the key is ready)

DATA = Path(__file__).parent / "data"
PER_VISITOR = 5
PER_DAY = 25  # Groq gives 100 free calls a day per model, and one outfit needs up to 3
EXAMPLES = {
    "Day at the office": "Something smart for a normal day at the office",
    "Lunch with the parents": "Sunday lunch with my partner's parents",
    "No blue, please": "Office outfit without blue, I wear blue every day",
    "Colourful gala": "A formal gala, but no black, no white, no blue and no grey",
    "Wedding in sports shoes": "A formal wedding, but I only want to wear sports shoes",
}
# My rules from checks.py, in words for the visitor.
RULES = {
    "items_exist": "Every item is a real product from the wardrobe",
    "outfit_complete": "There is a top, a bottom and a pair of shoes",
    "fits_occasion": "Nothing too casual for a formal event",
    "colours_work": "No more than three main colours",
    "belt_matches_shoes": "A belt has the same colour as black or brown shoes",
    "respects_request": "Nothing you asked to avoid",
}
SLOT_ORDER = ["layer", "top", "tie", "bottom", "belt", "shoes", "watch"]

STYLE = """<style>
.block-container {max-width: 820px; padding-top: 3.5rem;}
.outfit {display: grid; grid-template-columns: repeat(auto-fill, minmax(148px, 1fr)); gap: 22px 18px; margin: 10px 0 18px;}
.card img {width: 100%; aspect-ratio: 3/4; object-fit: contain; background: #fff; border: 1px solid #ecebe7; border-radius: 10px;}
.card .slot {font-size: .72rem; letter-spacing: .08em; text-transform: uppercase; color: #6b6b6b; margin-top: 8px;}
.card .name {font-size: .92rem; font-weight: 600; line-height: 1.3;}
.card .info {font-size: .84rem; color: #5a5a5a;}
.rules {list-style: none; padding: 0 !important; margin: 4px 0 18px !important;}
.rules li {padding: 7px 0 !important; margin: 0 !important; border-bottom: 1px solid #ecebe7;}
.rules span {display: inline-block; width: 1.7em; font-weight: 700; color: #6b6b6b;}
.rules .good span {color: #3d7a57;} .rules .bad span {color: #b3472f;}
.step {border-left: 3px solid #d9d7d0; padding: 2px 0 2px 14px; margin: 0 0 14px;}
.step.bad {border-color: #b3472f;} .step.good {border-color: #3d7a57;}
.step b {display: block; margin-bottom: 2px;}
.foot {font-size: .8rem; color: #6b6b6b; margin-top: 3rem; border-top: 1px solid #ecebe7; padding-top: 14px;}
</style>"""


@st.cache_data
def read_results(path, changed):
    """changed is the time of the last change, so a new file is never mixed up with an old one in memory."""
    return json.loads(Path(path).read_text())


def saved_results():
    """The outfits from my evaluation, used as examples."""
    path = DATA / "evaluation.json"
    return read_results(str(path), path.stat().st_mtime)


@st.cache_resource
def day_counter():
    """One counter for all visitors. It starts again when the app restarts."""
    return {"day": None, "used": 0}


def limit_reached():
    """Return a message when the visitor or the whole app has no requests left today."""
    counter = day_counter()
    today = datetime.date.today()
    if counter["day"] != today:
        counter.update(day=today, used=0)
    if st.session_state.get("used", 0) >= PER_VISITOR:
        return f"You have used your {PER_VISITOR} free requests."
    if counter["used"] >= PER_DAY:
        return "The free requests for today are used up."


def answer(request):
    """Make a new outfit, or show a saved example when that is not possible."""
    problem = limit_reached()
    if not problem:
        st.session_state.used = st.session_state.get("used", 0) + 1
        day_counter()["used"] += 1
        try:
            with st.spinner("Planning, searching and checking your outfit…"):
                return {"result": stylist.make_outfit(request).model_dump(), "note": None}
        except (OpenAIError, KeyError):
            problem = "The AI is not available right now."
    example = list(EXAMPLES.values())[0]
    return {"result": saved_results()[example], "note": f"{problem} Here is a saved example instead."}


def product(product_id):
    """Look up one product. Returns None when the AI invented the id."""
    products = stylist.get_wardrobe()[0]
    match = products[products.id == product_id]
    return None if match.empty else match.iloc[0]


def product_name(product_id):
    item = product(product_id)
    return "nothing" if product_id is None else f"unknown product {product_id}" if item is None else item["name"]


def show_outfit(picks):
    cards = []
    for slot in SLOT_ORDER:
        item = product(picks[slot]) if slot in picks else None
        if item is None:
            continue
        photo = base64.b64encode((DATA / "images" / f"{item['id']}.jpg").read_bytes()).decode()
        name = html.escape(item["name"])
        cards.append(f'<div class="card"><img alt="{name}" src="data:image/jpeg;base64,{photo}">'
                     f'<div class="slot">{slot}</div><div class="name">{name}</div>'
                     f'<div class="info">{html.escape(item["colour"])} · {html.escape(item["type"])}</div></div>')
    st.html(f'<div class="outfit">{"".join(cards)}</div>')


def show_checker(tries):
    """Every rule with a tick or a cross, and what the AI changed when a rule was broken."""
    st.subheader("How this outfit was checked")
    st.caption("The AI picks the outfit. Then normal code, not AI, tests it against my own style rules. "
               "If a rule is broken, the AI gets the exact problem and must try again, at most twice.")
    rows = []
    for rule, text in RULES.items():
        if rule not in tries[-1]["rules"]:  # an invented product stops the check
            rows.append(f'<li><span>–</span>{text} (not checked)</li>')
        elif tries[-1]["rules"][rule]:
            rows.append(f'<li class="bad"><span>✗</span>{text}</li>')
        else:
            rows.append(f'<li class="good"><span>✓</span>{text}</li>')
    st.html(f'<ul class="rules">{"".join(rows)}</ul>')

    if len(tries) == 1:
        return
    st.markdown("**What happened on the way**")
    for number, attempt in enumerate(tries, 1):
        lines = []
        if number > 1:
            before, now = tries[number - 2]["picks"], attempt["picks"]
            for slot in SLOT_ORDER:
                if before.get(slot) != now.get(slot):
                    lines.append(f"Changed {slot}: {product_name(before.get(slot))} → {product_name(now.get(slot))}")
        lines += [f"Problem: {problem}" for problem in attempt["problems"]] or ["All rules passed."]
        kind = "bad" if attempt["problems"] else "good"
        title = "First try" if number == 1 else f"Try {number}"
        st.html(f'<div class="step {kind}"><b>{title}</b>{"<br>".join(html.escape(line) for line in lines)}</div>')


st.html(STYLE)
st.title("Outfit inspiration")
st.markdown("From your AI stylist.")

with st.form("request", border=False):
    text = st.text_input("What's the occasion?", max_chars=200,
                         placeholder="Summer wedding, no black, I like light colours")
    if st.form_submit_button("Inspire me", type="primary") and text.strip():
        st.session_state.shown = answer(text.strip())

st.caption("Or see a saved example:")
with st.container(horizontal=True):
    for label, example in EXAMPLES.items():
        if st.button(label):
            st.session_state.shown = {"result": saved_results()[example], "note": None}

if "shown" in st.session_state:
    result, note = st.session_state.shown["result"], st.session_state.shown["note"]
    last = result["tries"][-1]
    if note:
        st.info(note)
    st.subheader("Your outfit")
    st.caption(f"For: {result['request']}")
    show_outfit(last["picks"])
    st.write(last["reason"])
    if last["problems"]:
        st.warning("This outfit still breaks a rule. " + " ".join(last["problems"]))
    show_checker(result["tries"])

st.html('<div class="foot">Personal project, not connected to any brand. Products and photos: '
        '<a href="https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset">'
        'Fashion Product Images</a> by Param Aggarwal on Kaggle.</div>')
