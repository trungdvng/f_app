"""The web page. Run it with:  streamlit run app.py"""
import base64
import datetime
import html
import json
import os
from pathlib import Path

import streamlit as st
from openai import RateLimitError

st.set_page_config(page_title="Outfit inspiration", page_icon="👔", layout="wide")

# Online, the key comes from Streamlit secrets. On my computer, it comes from .env.
try:
    for name in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        if name in st.secrets:
            os.environ[name] = st.secrets[name]
except FileNotFoundError:
    pass

import stylist  # noqa: E402  (after the key is ready)

DATA = Path(__file__).parent / "data"
PER_VISITOR = 10
PER_DAY = 25  # Groq gives 100 free calls a day per model, and one request needs 2 to 6
EXAMPLES = {
    "Day at the office": "Something smart for a normal day at the office",
    "Lunch with the parents": "Sunday lunch with my partner's parents",
    "No black, please": "Summer wedding, no black, I like light colours",
    "Colourful gala": "A formal gala, but no black, no white, no blue and no grey",
    "Wedding in sports shoes": "A formal wedding, but I only want to wear sports shoes",
}
# My rules from checks.py, in words for the visitor.
RULES = {
    "items_exist": "Every item is a real product from the wardrobe",
    "outfit_complete": "There is a top, a bottom and a pair of shoes",
    "follows_style": "Smart looks smart, casual looks casual",
    "fits_occasion": "Nothing too casual for a formal event",
    "wedding_colours": "Wedding: only black, grey and navy, unless you ask for a colour",
    "colours_work": "No more than three main colours",
    "belt_matches_shoes": "A belt has the same colour as black or brown shoes",
    "respects_request": "Nothing you asked to avoid",
    "items_are_new": "No product in both outfits",
    "tops_differ": "Two tops in different colours, when there is a choice",
    "reason_fits": "The text only names colours that are in the outfit",
}
SLOT_ORDER = ["layer", "top", "tie", "bottom", "belt", "shoes", "watch"]

# Products in the moving row of photos on the first screen.
SHOWCASE = [43481, 21103, 27158, 36852, 51485]

STYLE = """<style>
.block-container {max-width: 1240px; padding-top: 4rem;}
.hero h1 {font-size: clamp(2.5rem, 12.6vw, 7rem); font-weight: 900; line-height: .9; letter-spacing: -.035em;
  text-transform: uppercase; margin: 0 0 1.4rem; padding: 0; color: #121212;}
.hero h1 span {color: #ff4901; display: block;}
.hero p {font-size: clamp(1.25rem, 2.4vw, 1.75rem); letter-spacing: -.025em; margin: 0 0 1.2rem;}
h2.big {font-size: clamp(1.9rem, 5.2vw, 3.6rem); font-weight: 900; line-height: .95; letter-spacing: -.03em;
  text-transform: uppercase; margin: 0; padding: 0; color: #121212;}

[data-testid="stForm"] label p {font-size: 1.05rem; font-weight: 600;}
[data-testid="stTextInputRootElement"] {height: 60px; border: 2px solid #121212; border-radius: 999px; background: #fff;}
[data-testid="stTextInputRootElement"]:focus-within {border-color: #ff4901;}
[data-testid="stForm"] input {font-size: 1.1rem; padding: 0 24px; height: 100%;}
[data-testid="stForm"] [data-testid="stFormSubmitButton"] button {height: 60px; border-radius: 999px; background: #ff4901;
  border: 2px solid #ff4901; color: #121212;}
[data-testid="stForm"] [data-testid="stFormSubmitButton"] button:hover {background: #121212; border-color: #121212; color: #fff;}
[data-testid="stFormSubmitButton"] button p {font-weight: 800; text-transform: uppercase; letter-spacing: .01em;}
[data-testid="InputInstructions"] {display: none;}
[data-testid="stButton"] button {border: 1px solid #c93a00; color: #c93a00; background: #fff; padding: 9px 20px;}
[data-testid="stButton"] button:hover {background: #c93a00; color: #fff;}
[data-testid="stButton"] button p {font-size: .84rem; font-weight: 500; text-transform: uppercase; letter-spacing: .015em;}

.row {overflow: hidden; margin-top: 1.2rem;}
.row div {display: flex; gap: 14px; width: max-content; animation: slide 45s linear infinite;}
.row img {height: clamp(210px, 30vw, 330px); aspect-ratio: 3/4; object-fit: contain; background: #fff; border: 1px solid #e6e6e6;}
@keyframes slide {to {transform: translateX(calc(-50% - 7px));}}
@media (prefers-reduced-motion: reduce) {.row div {animation: none;}}

.head {display: flex; flex-wrap: wrap; justify-content: space-between; align-items: end; gap: 8px 24px; margin: 2.2rem 0 1.4rem;}
.soft {color: #5c5c5c; font-size: .92rem;}
.looks {display: grid; gap: 40px;}
.look {border-top: 6px solid #121212; padding-top: 16px; display: grid; grid-template-columns: 240px 1fr; gap: 28px;}
.look h3 {font-size: 2.3rem; font-weight: 900; line-height: 1; letter-spacing: -.03em; text-transform: uppercase;
  margin: 0 0 14px; padding: 0; color: #121212;}
.look h3 span {color: #ff4901; margin-right: .25em;}
.outfit {display: grid; grid-template-columns: repeat(5, 1fr); gap: 18px 14px;}
.card img {width: 100%; aspect-ratio: 3/4; object-fit: contain; background: #fff; border: 1px solid #e6e6e6;}
.card .slot {color: #c93a00; font-weight: 900; text-transform: uppercase; font-size: .95rem; letter-spacing: -.01em;
  margin-top: 8px;}
.card .name {font-weight: 600; font-size: .9rem; line-height: 1.3; margin: 2px 0 3px;}
.card .soft {font-size: .82rem;} .card .soft span {white-space: nowrap;}
.reason {font-size: 1.08rem; line-height: 1.4; letter-spacing: -.01em; margin: 0;}
.broken {background: #ffe3d6; padding: 10px 14px; margin: 14px 0 0; font-size: .92rem; line-height: 1.4;}

.checked {background: #d6eaff; padding: clamp(24px, 4.5vw, 56px); margin-top: 2.4rem;
  display: grid; grid-template-columns: 1fr 1fr; gap: 28px 48px;}
.checked p {line-height: 1.45; margin: 1.1rem 0 0;}
.checked ul {list-style: none; padding: 0; margin: 0;}
.checked li {display: flex; align-items: baseline; gap: 14px; padding: 11px 0; margin: 0; border-bottom: 1px solid #121212;
  font-weight: 500;}
.checked li div {flex: 1;}
.checked li:first-child {padding-top: 0;}
.checked li span {flex: 0 0 1.2em; text-align: center; font-weight: 900;}
.checked .bad {color: #b02a00;}
.steps {grid-column: 1 / -1; display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 14px;}
.step {background: #fff; padding: 18px 20px; line-height: 1.45; border-top: 6px solid #121212;}
.step.bad {border-color: #ff4901;}
.step b {display: block; font-weight: 900; text-transform: uppercase; letter-spacing: -.01em; margin-bottom: 4px;}
.note {font-size: .86rem; line-height: 1.45; color: #5c5c5c; border-bottom: 1px solid #121212; padding-bottom: 14px;}
.note a {color: #121212;}
@media (max-width: 860px) {
  .look {grid-template-columns: 1fr; gap: 18px;}
  .outfit {grid-template-columns: repeat(auto-fill, minmax(140px, 1fr));}
  .checked {grid-template-columns: 1fr;}
}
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
        return "Today's free AI limit is used up."


def reason_of(error):
    """Tell the visitor why the AI gave no answer."""
    if stylist.is_busy(error):
        return "The free AI is busy right now, so please try again in a minute."
    if isinstance(error, RateLimitError):
        return "Today's free AI limit is used up."
    return "The AI is not available right now."


def answer(request):
    """Make a new outfit, or show a saved example when that is not possible."""
    problem = limit_reached()
    if not problem:
        st.session_state.used = st.session_state.get("used", 0) + 1
        day_counter()["used"] += 1
        try:
            with st.spinner("Planning, searching and checking your outfits…"):
                return {"result": stylist.make_outfits(request).model_dump(), "note": None}
        except Exception as error:  # whatever goes wrong, the visitor still sees an outfit
            print("The AI step failed:", repr(error))
            problem = reason_of(error)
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


def photo(product_id):
    """The photo as text, so it can go straight into the page."""
    data = base64.b64encode((DATA / "images" / f"{product_id}.jpg").read_bytes()).decode()
    return f"data:image/jpeg;base64,{data}"


def show_row():
    """A slow row of photos. The photos are in it twice, so the row can go round without a gap."""
    photos = "".join(f'<img alt="" src="{photo(product_id)}">' for product_id in SHOWCASE)
    st.html(f'<div class="row"><div>{photos * 2}</div></div>')


def outfit_cards(picks):
    """One card with a photo for every product in the outfit."""
    cards = []
    for slot in SLOT_ORDER:
        item = product(picks[slot]) if slot in picks else None
        if item is None:
            continue
        name = html.escape(item["name"])
        cards.append(f'<div class="card"><img alt="{name}" src="{photo(item["id"])}">'
                     f'<div class="slot">{slot}</div><div class="name">{name}</div>'
                     f'<div class="soft"><span>({html.escape(item["colour"])})</span> '
                     f'<span>({html.escape(item["type"])})</span></div></div>')
    return "".join(cards)


def show_outfits(request, outfits):
    """The last try of the smart and the casual outfit."""
    looks = []
    for number, tries in enumerate(outfits, 1):
        last = tries[-1]
        problem = ""
        if last["problems"]:
            problem = f'<p class="broken">Still breaks a rule: {html.escape(" ".join(last["problems"]))}</p>'
        looks.append(f'<div class="look"><div><h3><span>{number}</span>{html.escape(last["style"])}</h3>'
                     f'<p class="reason">{html.escape(last["reason"])}</p>{problem}</div>'
                     f'<div class="outfit">{outfit_cards(last["picks"])}</div></div>')
    st.html(f'<div class="head"><h2 class="big">Your outfits</h2><div class="soft">({html.escape(request)})</div></div>'
            f'<div class="looks">{"".join(looks)}</div>')


def mark(rules, rule):
    """A tick, a cross, or a dash when an invented product stopped the check."""
    if rule not in rules:
        return '<span title="not checked">–</span>'
    return '<span class="bad" title="broken">✗</span>' if rules[rule] else '<span class="good" title="passed">✓</span>'


def rule_lines(outfits):
    """Every rule, with a tick or a cross for each outfit."""
    lines = ['<li><div>Outfit</div><span>1</span><span>2</span></li>']
    for rule, text in RULES.items():
        lines.append(f'<li><div>{text}</div>{"".join(mark(tries[-1]["rules"], rule) for tries in outfits)}</li>')
    return "".join(lines)


def step_cards(outfits):
    """For every outfit that needed a new try: what was wrong, and what the AI changed."""
    cards = []
    for tries in outfits:
        if len(tries) == 1:
            continue
        for number, attempt in enumerate(tries, 1):
            lines = []
            if number > 1:
                before, now = tries[number - 2]["picks"], attempt["picks"]
                for slot in SLOT_ORDER:
                    if before.get(slot) != now.get(slot):
                        lines.append(f"Changed {slot}: {product_name(before.get(slot))} → {product_name(now.get(slot))}")
            lines += [f"Problem: {problem}" for problem in attempt["problems"]] or ["All rules passed."]
            kind = "bad" if attempt["problems"] else "good"
            cards.append(f'<div class="step {kind}"><b>{html.escape(attempt["style"])}, try {number}</b>'
                         f'{"<br>".join(html.escape(line) for line in lines)}</div>')
    return "".join(cards)


def show_checker(outfits):
    """The rules, and the steps on the way when the AI had to try again."""
    cards = step_cards(outfits)
    steps = f'<div class="steps">{cards}</div>' if cards else ""
    st.html('<div class="checked"><div><h2 class="big">How the outfits were checked</h2>'
            "<p>The AI makes the outfits. Then normal code, not AI, tests both outfits against my own style rules. "
            "If a rule is broken, the AI gets the exact problem and must try again, at most four times.</p></div>"
            f'<ul>{rule_lines(outfits)}</ul>{steps}</div>')


st.html(STYLE)
st.html('<div class="note">A personal project to learn how to build an AI app, not connected to any brand. '
        'Products and photos: '
        '<a href="https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset">'
        'Fashion Product Images</a> by Param Aggarwal on Kaggle, from 2018, '
        'so please excuse the out-of-date styles 😅</div>')
st.html('<div class="hero"><h1>Outfit <span>inspiration</span></h1><p>From your AI stylist.</p></div>')

with st.form("request", border=False):
    box, button = st.columns([4, 1], vertical_alignment="bottom")
    text = box.text_input("What's the occasion?", max_chars=200,
                          placeholder="Summer wedding, no black, I like light colours")
    if button.form_submit_button("Inspire me", type="primary", width="stretch") and text.strip():
        st.session_state.shown = answer(text.strip())

st.caption("Or see a saved example:")
with st.container(horizontal=True):
    for label, example in EXAMPLES.items():
        if example in saved_results() and st.button(label):
            st.session_state.shown = {"result": saved_results()[example], "note": None, "label": label}

if "shown" in st.session_state:
    result, note = st.session_state.shown["result"], st.session_state.shown["note"]
    if note:
        st.info(note)
    if stylist.wants_colourful(f"{st.session_state.shown.get('label', '')}, {result['request']}"):
        st.info("Sorry, this wardrobe only has neutral tones, because that is what the builder of this app prefers. "
                "This is as far as I can go.")
    missing = result.get("missing_colours")
    if missing:
        st.info(f"Sorry, {' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} not available in my wardrobe, "
                "but here are my suggestions.")
    refused = result.get("refused_types")
    if refused:
        st.info(f"Sorry, {' and '.join(t.lower() for t in refused)} are not allowed at a formal event, "
                "but here are my suggestions.")
    show_outfits(result["request"], result["outfits"])
    show_checker(result["outfits"])
else:
    show_row()
