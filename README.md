# Outfit inspiration

An AI stylist for menswear. You type an occasion, and you get two outfits made of real products: one **smart** and one **casual**. My own style rules check every outfit. When a rule is broken, the AI hears exactly what is wrong and tries again.

**Live app: https://fit-check-stylist.streamlit.app** (a free app: it may need a minute to wake up)

![The app with a smart and a casual outfit](screenshot.jpg)

## How it works

1. **Plan (AI).** The request becomes a plan: the occasion, formal or not, what to search for, and what you want or want to avoid.
2. **Search.** Each search text is compared with the text of 1,348 products (embeddings and cosine similarity in NumPy).
3. **Style (AI).** The AI picks products from the search results only, and explains each outfit in one sentence.
4. **Check (no AI).** Eleven rules in plain Python test both outfits.
5. **Try again.** Only the broken outfit is replaced, at most four times. The AI gets the exact problem and new search results with colours that fit.
6. **Show.** The page shows both outfits, every rule with a tick or a cross, and what was changed on the way.

Why rules in code and not in the prompt? A prompt is a request, code is a guarantee. The AI often forgets a rule. The code does not.

## My style rules

- Smart is a shirt, trousers and leather shoes. Casual is a T-shirt or sweater, jeans and casual shoes.
- The two tops have different colours, when there is a choice.
- Formal event: no jeans, T-shirts, shorts, sweatshirts, sports shoes or big logos.
- Wedding: only black, grey and navy, unless you ask for a colour or nothing else is left.
- At most three main colours. Everything counts, also the belt and the watch.
- A brown belt with brown shoes, a black belt with black shoes.
- "No blue" means no blue. Navy counts as blue.
- The text may only name colours that are really in the outfit.
- Only plain clothes, no patterns.
- Only neutral tones, no bright colours. When you ask for something colourful, the page tells you this.

## Results

Tested with 20 requests: easy ones, ones with a limit ("no blue"), and difficult ones. Every request gives two outfits, so 40 outfits.

| | Result |
|---|---|
| Passed every rule on the first try | 26 of 40 outfits |
| Passed every rule after the retries | 40 of 40 outfits |
| Average number of tries for one outfit | 1.4 |
| Average number of AI calls for one request | 2.6 |
| Cost | 0 (free Groq plan) |

**A mistake I found with this test:** one outfit failed three times because of a black watch. The checker asked for a white or grey one, but the search kept offering only black watches, so the AI had nothing better to choose. Now the search only offers colours that fit the rest of the outfit, and the AI may try more often. I then ran the retries again for the six requests with this kind of problem. Their first tries stayed the same.

**Not a clean test:** I improved the code during the test, and ran some requests again after a fix. I had also seen all 20 requests with older versions. After the test I took one shirt out of the wardrobe: the shop calls it blue, but it is turquoise.

The full table is in `evaluation.csv`. Two older runs with one outfit for each request are in `evaluation_first_run.csv` and `evaluation_second_run.csv`.

## Limits

- Passing the rules does not prove that an outfit looks good. The rules test what to avoid, not taste.
- The checker and the score use the same rules, and after a mistake the AI only sees products with allowed colours. So a high score at the end is expected. The first try says more about the AI.
- I improved the prompts and the code while looking at these requests, so new requests can do worse.
- The app reads the shop's text labels, not the photos. A wrong label gives a wrong outfit.
- The clothes are from an old dataset, mostly 2011 to 2018. There are only 2 blazers and 7 ties.
- For some requests, such as the gym, a smart outfit makes little sense, but you still get one.
- The free AI plan has daily limits. A visitor gets 10 requests. When the limit is reached, the page shows a saved example.

## Run it yourself

You need Python 3.13 and a free key from [Groq](https://console.groq.com).

```bash
pip install -r requirements.txt
echo "LLM_API_KEY=your-key" > .env
streamlit run app.py
```

`pytest` runs the tests. They never call the AI. `python evaluate.py` runs the 20 test requests.

| File | What it does |
|---|---|
| `app.py` | The page |
| `stylist.py` | Plan, search, style and the retry loop |
| `checks.py` | My style rules |
| `search.py` | Finds the closest products |
| `prepare_data.py` | Chooses the products and makes the embeddings |
| `evaluate.py` | Runs the 20 requests and saves `evaluation.csv` |

## How I used Claude Code

I wrote the plan and most of the style rules in plain words, gave the direction for the design, and checked the results. For example, I rejected a version with three outfits, because they all looked the same, and chose two clear styles instead. Claude Code wrote the code and the tests, suggested a few extra rules (different tops, a text that fits the outfit), and drafted the 20 test requests and this README.

## Data

Products and photos: [Fashion Product Images](https://www.kaggle.com/datasets/paramaggarwal/fashion-product-images-dataset) by Param Aggarwal on Kaggle (listed there under the MIT licence). This is a personal project to learn how to build an AI app. It is not connected to any brand.
